use super::*;

#[test]
fn compact_host_accumulation_slice_selects_only_compact_host_views() {
    let mut compact_data = [0.0_f64; 4];
    let mut compact = TypedTensorViewMut::from_slice([2, 2], [1, 2], 0, &mut compact_data).unwrap();
    assert_eq!(
        compact_host_accumulation_slice(&mut compact, 4)
            .unwrap()
            .unwrap()
            .len(),
        4
    );

    let mut strided_data = [0.0_f64; 3];
    let mut strided = TypedTensorViewMut::from_slice([2], [2], 0, &mut strided_data).unwrap();
    assert!(compact_host_accumulation_slice(&mut strided, 2)
        .unwrap()
        .is_none());
}

#[test]
fn contraction_scalar_identity_errors_name_the_public_constructor() {
    let one_error = ContractionScalar::one(DType::I32).unwrap_err();
    assert!(matches!(
        one_error,
        Error::Validation {
            op: "ContractionScalar::one",
            source: ValidationError::DTypeMismatch { .. },
        }
    ));

    let zero_error = ContractionScalar::zero(DType::Bool).unwrap_err();
    assert!(matches!(
        zero_error,
        Error::Validation {
            op: "ContractionScalar::zero",
            source: ValidationError::DTypeMismatch { .. },
        }
    ));

    let overwrite_error = DotGeneralAccumulation::overwrite(DType::I32).unwrap_err();
    assert!(matches!(
        overwrite_error,
        Error::Validation {
            op: "DotGeneralAccumulation::overwrite",
            source: ValidationError::DTypeMismatch { .. },
        }
    ));

    let add_to_error = DotGeneralAccumulation::add_to(DType::Bool).unwrap_err();
    assert!(matches!(
        add_to_error,
        Error::Validation {
            op: "DotGeneralAccumulation::add_to",
            source: ValidationError::DTypeMismatch { .. },
        }
    ));

    let scaled_error =
        DotGeneralAccumulation::scaled(ContractionScalar::F32(1.0), ContractionScalar::F64(1.0))
            .unwrap_err();
    assert!(matches!(
        scaled_error,
        Error::Validation {
            op: "DotGeneralAccumulation::scaled",
            source: ValidationError::DTypeMismatch { .. },
        }
    ));
}

#[test]
fn destination_overlap_compares_borrowed_host_byte_ranges() {
    // Shared reads cover the same address arithmetic as the read/write gate
    // without forming overlapping Rust references with write authority.
    let data = [1.0_f64; 8];
    fn read(slice: &[f64]) -> TensorRead<'_> {
        TensorRead::from_view(TensorView::F64(
            TypedTensorView::from_slice([slice.len()], [1], 0, slice).unwrap(),
        ))
    }
    let inputs = [read(&data[1..4])];
    let error = validate_read_destination_storage("test", &inputs, &read(&data[3..6])).unwrap_err();
    assert!(matches!(
        error,
        crate::Error::Validation {
            source: tenferro_tensor_core::ValidationError::InvalidArgument {
                argument: "out",
                ..
            },
            ..
        }
    ));
    validate_read_destination_storage("test", &inputs, &read(&data[4..7])).unwrap();
}

#[derive(Debug)]
struct TestDestinationBackendStorage {
    domain: AllocationDomainId,
    allocation: AllocationId,
    len: usize,
    read_only: bool,
}

impl crate::BackendStorage<f64> for TestDestinationBackendStorage {
    fn len(&self) -> usize {
        self.len
    }

    fn backend_family(&self) -> &'static str {
        "test-destination"
    }

    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain)
    }

    fn allocation_id(&self) -> Option<AllocationId> {
        Some(self.allocation)
    }

    fn is_read_only(&self) -> bool {
        self.read_only
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn backend_destination_tensor(
    shape: Vec<usize>,
    domain: AllocationDomainId,
    allocation: AllocationId,
    read_only: bool,
) -> Tensor {
    let len = shape.iter().product();
    let placement = crate::Placement {
        memory_kind: crate::MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    };
    Tensor::from_typed(
        TypedTensor::<f64>::from_buffer_col_major(
            shape,
            crate::StorageBuffer::Backend(Box::new(TestDestinationBackendStorage {
                domain,
                allocation,
                len,
                read_only,
            })),
            placement,
        )
        .unwrap(),
    )
}

#[test]
fn validate_single_destination_accepts_compact_offset_transposed_empty_and_signed_stride_writers() {
    use crate::{Repr, TensorViewMut, Typed, TypedTensorWrite};

    let input = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    let inputs = [TensorRead::from_tensor(&input)];

    // Compact owned typed and erased writers.
    let mut owned_typed = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![0.0; 6]).unwrap();
    let erased_from_typed =
        <Typed<f64> as Repr>::erase_write(TypedTensorWrite::from_tensor(&mut owned_typed));
    validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::CompactColMajor,
        &erased_from_typed,
    )
    .unwrap();

    let mut owned_erased = Tensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6]).unwrap();
    validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::CompactColMajor,
        &TensorWrite::from_tensor(&mut owned_erased),
    )
    .unwrap();

    // Offset compact view with surrounding guards (accepted by both CompactColMajor and AnyStrided).
    let mut offset_buf = [99.0_f64; 10];
    let offset_view = TypedTensorViewMut::from_slice([2, 3], [1, 2], 2, &mut offset_buf).unwrap();
    let offset_write = <Typed<f64> as Repr>::erase_write(TypedTensorWrite::from_view(offset_view));
    validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::CompactColMajor,
        &offset_write,
    )
    .unwrap();

    // Transposed view (row-major strides [3, 1]).
    let mut transposed_buf = [99.0_f64; 8];
    let transposed_view =
        TypedTensorViewMut::from_slice([2, 3], [3, 1], 1, &mut transposed_buf).unwrap();
    let transposed_write = TensorWrite::from_view(TensorViewMut::F64(transposed_view));
    validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::AnyStrided,
        &transposed_write,
    )
    .unwrap();
    let compact_err = validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::CompactColMajor,
        &transposed_write,
    )
    .unwrap_err();
    assert_eq!(compact_err.kind(), crate::ErrorKind::Unsupported);

    // Supported signed-stride view (negative stride on both axes inside padded storage).
    let mut signed_buf = [99.0_f64; 10];
    let signed_view = TypedTensorViewMut::from_slice([2, 3], [-1, -2], 7, &mut signed_buf).unwrap();
    let signed_write = <Typed<f64> as Repr>::erase_write(TypedTensorWrite::from_view(signed_view));
    validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::AnyStrided,
        &signed_write,
    )
    .unwrap();

    // Empty destination (owned and offset view over guarded storage).
    let empty_input = Tensor::from_vec_col_major(vec![0, 3], Vec::<f64>::new()).unwrap();
    let empty_inputs = [TensorRead::from_tensor(&empty_input)];
    let mut empty_buf = [42.0_f64; 4];
    let empty_view = TypedTensorViewMut::from_slice([0, 3], [1, 0], 2, &mut empty_buf).unwrap();
    let empty_write = TensorWrite::from_view(TensorViewMut::F64(empty_view));
    validate_single_destination(
        "test_op",
        &empty_inputs,
        DType::F64,
        &[0, 3],
        DestinationLayout::CompactColMajor,
        &empty_write,
    )
    .unwrap();

    // Disjoint host slices carved safely from one backing buffer via split_at_mut.
    let mut shared = [1.0_f64; 12];
    let (lhs_slice, out_slice) = shared.split_at_mut(6);
    let lhs_view = TensorRead::from_view(TensorView::F64(
        TypedTensorView::from_slice([2, 3], [1, 2], 0, lhs_slice).unwrap(),
    ));
    let out_view = TensorWrite::from_view(TensorViewMut::F64(
        TypedTensorViewMut::from_slice([2, 3], [1, 2], 0, out_slice).unwrap(),
    ));
    validate_single_destination(
        "test_op",
        &[lhs_view],
        DType::F64,
        &[2, 3],
        DestinationLayout::AnyStrided,
        &out_view,
    )
    .unwrap();
}

#[test]
fn validate_single_destination_rejects_invalid_metadata_placement_readonly_and_overlap() {
    let input = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    let inputs = [TensorRead::from_tensor(&input)];

    // Dtype mismatch.
    let mut wrong_dtype = Tensor::from_vec_col_major(vec![2, 3], vec![7.0_f32; 6]).unwrap();
    let err = validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::AnyStrided,
        &TensorWrite::from_tensor(&mut wrong_dtype),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "test_op",
            source: ValidationError::DTypeMismatch {
                expected: DType::F64,
                actual: DType::F32,
            },
        }
    ));
    assert_eq!(wrong_dtype.as_slice::<f32>().unwrap(), &[7.0_f32; 6]);

    // Shape mismatch.
    let mut wrong_shape = Tensor::from_vec_col_major(vec![3, 2], vec![5.0_f64; 6]).unwrap();
    let err = validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::AnyStrided,
        &TensorWrite::from_tensor(&mut wrong_shape),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "test_op",
            source: ValidationError::ShapeMismatch(_),
        }
    ));
    assert_eq!(wrong_shape.as_slice::<f64>().unwrap(), &[5.0_f64; 6]);

    // Placement mismatch (PinnedHost vs default UnpinnedHost).
    let mut pinned = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![3.0; 6]).unwrap();
    pinned
        .set_placement(crate::Placement {
            memory_kind: crate::MemoryKind::PinnedHost,
            device: None,
            cpu_affinity: None,
        })
        .unwrap();
    let mut pinned = Tensor::from_typed(pinned);
    let err = validate_single_destination(
        "test_op",
        &inputs,
        DType::F64,
        &[2, 3],
        DestinationLayout::AnyStrided,
        &TensorWrite::from_tensor(&mut pinned),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "test_op",
            source: ValidationError::InvalidArgument {
                argument: "placement",
                ..
            },
        }
    ));

    // Read-only destination storage.
    let domain = AllocationDomainId::fresh();
    let dev_in =
        backend_destination_tensor(vec![2, 3], domain, AllocationId::from_backend_id(1), false);
    let mut dev_ro =
        backend_destination_tensor(vec![2, 3], domain, AllocationId::from_backend_id(2), true);
    let err = validate_single_destination(
        "test_op",
        &[TensorRead::from_tensor(&dev_in)],
        DType::F64,
        &[2, 3],
        DestinationLayout::AnyStrided,
        &TensorWrite::from_tensor(&mut dev_ro),
    )
    .unwrap_err();
    assert!(matches!(err, Error::ReadOnlyStorage { op: "test_op" }));

    // Detectable backend storage overlap without aliased Rust references.
    let shared_id = AllocationId::from_backend_id(77);
    let dev_src = backend_destination_tensor(vec![2, 3], domain, shared_id, false);
    let mut dev_alias = backend_destination_tensor(vec![2, 3], domain, shared_id, false);
    let err = validate_single_destination(
        "test_op",
        &[TensorRead::from_tensor(&dev_src)],
        DType::F64,
        &[2, 3],
        DestinationLayout::AnyStrided,
        &TensorWrite::from_tensor(&mut dev_alias),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            op: "test_op",
            source: ValidationError::InvalidArgument {
                argument: "out",
                ..
            },
        }
    ));
}

#[test]
fn destination_constructors_and_range_validator_reject_invalid_layouts() {
    let mut data = [1.0_f64; 6];

    // Out-of-bounds positive offset / span.
    let err = TypedTensorViewMut::from_slice([2, 3], [1, 2], 1, &mut data).unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            source: ValidationError::ViewOutOfBounds,
            ..
        }
    ));

    // Negative reachable offset from negative stride.
    let err = TypedTensorViewMut::from_slice([3], [-1], 1, &mut data).unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            source: ValidationError::ViewOutOfBounds,
            ..
        }
    ));

    // Rank mismatch between shape and strides.
    let err = TypedTensorViewMut::from_slice([2, 3], [1], 0, &mut data).unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            source: ValidationError::RankMismatch {
                expected: 2,
                actual: 1,
            },
            ..
        }
    ));

    // Zero stride on non-singleton axis aliases logical elements.
    let err = TypedTensorViewMut::from_slice([2, 2], [0, 1], 0, &mut data).unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            source: ValidationError::OverlappingMutableLayout,
            ..
        }
    ));

    // Colliding signed strides alias logical elements without any zero stride.
    let err = TypedTensorViewMut::from_slice([3, 2], [1, -1], 1, &mut data).unwrap_err();
    assert!(matches!(
        err,
        Error::Validation {
            source: ValidationError::OverlappingMutableLayout,
            ..
        }
    ));

    // Direct reachable-range checks (defense in depth).
    assert!(matches!(
        validate_reachable_range("test_op", &[2], &[1], 5, 6),
        Err(Error::Validation {
            source: ValidationError::ViewOutOfBounds,
            ..
        })
    ));
    assert!(matches!(
        validate_reachable_range("test_op", &[3], &[-1], 1, 6),
        Err(Error::Validation {
            source: ValidationError::ViewOutOfBounds,
            ..
        })
    ));
    assert!(matches!(
        validate_reachable_range("test_op", &[0, 3], &[1, 0], -1, 6),
        Err(Error::Validation {
            source: ValidationError::ViewOutOfBounds,
            ..
        })
    ));
    assert!(matches!(
        validate_reachable_range("test_op", &[2], &[isize::MAX], 1, 6),
        Err(Error::Validation {
            source: ValidationError::IntegerOverflow,
            ..
        })
    ));
}
