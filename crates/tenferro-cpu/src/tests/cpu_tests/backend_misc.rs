use super::*;
use tenferro_tensor::{
    BackendStorageHandle, MemoryKind, Rank, StorageBuffer, TensorRead, TensorViewCanonicalization,
    TypedTensorView, TypedTensorViewMut,
};

/// The Rust scalar type behind a preset variant name a macro received.
macro_rules! preset_scalar {
    (F32) => {
        f32
    };
    (F64) => {
        f64
    };
    (I32) => {
        i32
    };
    (I64) => {
        i64
    };
    (Bool) => {
        bool
    };
    (C32) => {
        num_complex::Complex32
    };
    (C64) => {
        num_complex::Complex64
    };
}

#[test]
fn cpu_runtime_materialization_dispatches_all_dtypes_with_backend_session_parity() {
    macro_rules! assert_materialized {
        ($variant:ident, $ty:ty, $values:expr) => {{
            let values: [$ty; 2] = $values;
            let view = TensorView::$variant(
                TypedTensorView::from_slice(vec![2], vec![-1], 1, &values).unwrap(),
            );
            let read = TensorRead::from_view(view);
            let mut backend = crate::test_support::cpu_engine(2).unwrap();

            let direct = crate::test_support::on_engine(&mut backend, |__s| {
                __s.to_contiguous_read(read.clone())
            })
            .unwrap()
            .unwrap();
            let session =
                crate::test_support::on_engine(&mut backend, |exec| exec.to_contiguous_read(read))
                    .unwrap()
                    .unwrap();

            let expected = [values[1], values[0]];
            assert_eq!(direct.as_slice::<$ty>().unwrap(), &expected);
            assert_eq!(session.as_slice::<$ty>().unwrap(), &expected);
        }};
    }

    assert_materialized!(F32, f32, [1.25, -2.5]);
    assert_materialized!(F64, f64, [3.5, -4.75]);
    assert_materialized!(I32, i32, [5, -6]);
    assert_materialized!(I64, i64, [7, -8]);
    assert_materialized!(Bool, bool, [true, false]);
    assert_materialized!(
        C32,
        Complex32,
        [Complex32::new(1.0, -2.0), Complex32::new(-3.0, 4.0)]
    );
    assert_materialized!(
        C64,
        Complex64,
        [Complex64::new(5.0, -6.0), Complex64::new(-7.0, 8.0)]
    );
}

#[test]
fn cpu_runtime_materialization_rejects_owned_backend_buffer() {
    let input = Tensor::from_typed::<f64>(backend_buffer_tensor::<f64>(vec![2], 31));
    let mut backend = crate::CpuEngine::serial();

    let err = crate::test_support::on_engine(&mut backend, |__s| {
        __s.to_contiguous_read(TensorRead::from_tensor(&input))
    })
    .unwrap()
    .unwrap_err();

    assert!(matches!(
        err,
        Error::RuntimeState {
            op: "CpuEngine::to_contiguous_read",
            ref message,
        } if message.contains("source host placement") && message.contains("download to host")
    ));
}

/// A relabelled host tensor stays host memory: the payload decides, so CPU and
/// linalg accept the same tensor and `set_placement` cannot create the lie.
#[test]
fn host_payload_keeps_a_host_verdict_when_a_device_label_is_requested() {
    let mut input = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap();
    let err = input
        .set_placement(opaque_backend_placement())
        .expect_err("a device label contradicts a plain host payload");
    assert!(matches!(
        err,
        Error::RuntimeState {
            op: "TypedTensor::set_placement",
            ref message,
        } if message.contains("Device") && message.contains("plain host memory")
    ));
    // The refused write left the tensor untouched and host-addressable.
    assert_eq!(input.placement().memory_kind, MemoryKind::UnpinnedHost);
    assert!(TensorRead::from_tensor(&Tensor::from_typed::<f64>(input)).is_host_memory());
}

#[test]
fn cpu_runtime_materialization_rejects_backend_buffer_view() {
    let input = backend_buffer_tensor::<f64>(vec![2], 32);
    let view = input.backend_region_view(vec![2], vec![1], 0).unwrap();
    let mut backend = crate::CpuEngine::serial();

    let err = crate::test_support::on_engine(&mut backend, |__s| {
        __s.to_contiguous_read(TensorRead::from_view(TensorView::F64(view)))
    })
    .unwrap()
    .unwrap_err();

    assert!(matches!(
        err,
        Error::RuntimeState {
            op: "CpuEngine::to_contiguous_read",
            ref message,
        } if message.contains("source host placement") && message.contains("download to host")
    ));
}

#[test]
fn cpu_runtime_copy_dispatches_all_dtypes_with_backend_session_parity() {
    macro_rules! assert_copied {
        ($variant:ident, $ty:ty, $values:expr, $zeros:expr) => {{
            let values: Vec<$ty> = $values;
            let src = Tensor::from_typed::<preset_scalar!($variant)>(
                TypedTensor::from_vec_col_major(vec![2], values.clone()).unwrap(),
            );
            let mut direct_dst = Tensor::from_typed::<preset_scalar!($variant)>(
                TypedTensor::from_vec_col_major(vec![2], $zeros).unwrap(),
            );
            let mut session_dst = Tensor::from_typed::<preset_scalar!($variant)>(
                TypedTensor::from_vec_col_major(vec![2], $zeros).unwrap(),
            );
            let mut backend = crate::test_support::cpu_engine(2).unwrap();

            crate::test_support::on_engine(&mut backend, |__s| {
                __s.copy_read_into(
                    TensorRead::from_tensor(&src),
                    TensorWrite::from_tensor(&mut direct_dst),
                )
            })
            .unwrap()
            .unwrap();
            crate::test_support::on_engine(&mut backend, |exec| {
                exec.copy_read_into(
                    TensorRead::from_tensor(&src),
                    TensorWrite::from_tensor(&mut session_dst),
                )
            })
            .unwrap()
            .unwrap();

            assert_eq!(direct_dst.as_slice::<$ty>().unwrap(), values.as_slice());
            assert_eq!(session_dst.as_slice::<$ty>().unwrap(), values.as_slice());
        }};
    }

    assert_copied!(F32, f32, vec![1.25, -2.5], vec![0.0; 2]);
    assert_copied!(F64, f64, vec![3.5, -4.75], vec![0.0; 2]);
    assert_copied!(I32, i32, vec![5, -6], vec![0; 2]);
    assert_copied!(I64, i64, vec![7, -8], vec![0; 2]);
    assert_copied!(Bool, bool, vec![true, false], vec![false; 2]);
    assert_copied!(
        C32,
        Complex32,
        vec![Complex32::new(1.0, -2.0), Complex32::new(-3.0, 4.0)],
        vec![Complex32::new(0.0, 0.0); 2]
    );
    assert_copied!(
        C64,
        Complex64,
        vec![Complex64::new(5.0, -6.0), Complex64::new(-7.0, 8.0)],
        vec![Complex64::new(0.0, 0.0); 2]
    );
}

#[test]
fn cpu_session_copy_accepts_ranked_borrow_without_group_promotion() {
    let source = [1.0_f64, 2.0, 3.0, 4.0];
    let view =
        TypedTensorView::<_, Rank<2>>::from_slice_ranked([2, 2], [1, 2], 0, &source).unwrap();
    let read = view.into_tensor_read().unwrap();
    let mut destination = [-1.0_f64; 4];
    let write = TensorWrite::from_view(TensorViewMut::F64(
        TypedTensorViewMut::from_slice([2, 2], [1, 2], 0, &mut destination).unwrap(),
    ));
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |session| session.copy_read_into(read, write))
        .unwrap()
        .unwrap();
    assert_eq!(destination, source);
}

#[test]
fn cpu_session_copy_reads_plain_owner_into_plain_owner() {
    let source =
        TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let mut destination = Tensor::from_typed(
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![-1.0; 4]).unwrap(),
    );
    let destination_ptr = destination.as_slice::<f64>().unwrap().as_ptr();
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    crate::test_support::on_engine(&mut backend, |session| {
        session.copy_read_into(
            source.as_view().into_tensor_read()?,
            TensorWrite::from_tensor(&mut destination),
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(
        destination.as_slice::<f64>().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        destination.as_slice::<f64>().unwrap().as_ptr(),
        destination_ptr
    );
}

#[test]
fn cpu_session_materializes_plain_borrow_into_recyclable_plain_output() {
    let source =
        TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let source_ptr = source.as_slice().unwrap().as_ptr();
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    let retained_before = backend.buffer_pool_len();
    let read = source.as_view().into_tensor_read().unwrap();

    let copied = crate::test_support::on_engine(&mut backend, |session| {
        session.to_contiguous_read(read.clone())
    })
    .unwrap()
    .unwrap();
    let copied_ptr = copied.as_slice::<f64>().unwrap().as_ptr();
    assert_ne!(copied_ptr, source_ptr);
    assert_eq!(copied.as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(source.as_slice().unwrap().as_ptr(), source_ptr);
    assert_eq!(backend.buffer_pool_len(), retained_before);
    drop(copied);
    assert_eq!(backend.buffer_pool_len(), retained_before + 1);

    let reused =
        crate::test_support::on_engine(&mut backend, |session| session.to_contiguous_read(read))
            .unwrap()
            .unwrap();
    assert_eq!(reused.as_slice::<f64>().unwrap().as_ptr(), copied_ptr);
    drop(reused);
    assert_eq!(backend.buffer_pool_len(), retained_before + 1);
}

#[test]
fn cpu_session_materialization_rejects_a_backend_buffer_without_pool_checkout() {
    let source = TypedTensor::<f64, Rank<1>>::from_buffer_col_major(
        [2],
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(33, 2))),
        opaque_backend_placement(),
    )
    .unwrap();
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    let retained_before = backend.buffer_pool_len();
    let read = source.as_view().into_tensor_read().unwrap();
    assert!(matches!(
        crate::test_support::on_engine(&mut backend, |session| session.to_contiguous_read(read))
            .unwrap(),
        Err(Error::RuntimeState {
            op: "CpuEngine::to_contiguous_read",
            ..
        })
    ));
    assert_eq!(backend.buffer_pool_len(), retained_before);
}

#[test]
fn cpu_runtime_copy_handles_strided_source_and_destination_without_allocation() {
    let mut backend = crate::test_support::cpu_engine(2).unwrap();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<i32>(
            TypedTensor::from_vec_col_major(vec![4], vec![0_i32; 4]).unwrap(),
        ))
    })
    .unwrap();
    let retained_before = backend.buffer_pool_len();
    let src_data = [0_i32, 1, 2, 3, 4, 5, 6, 7];
    let src = TypedTensorView::from_slice(vec![2, 2], vec![2, 4], 1, &src_data).unwrap();
    let mut dst_data = [-1_i32; 8];
    let dst = TypedTensorViewMut::from_slice(vec![2, 2], vec![3, 1], 1, &mut dst_data).unwrap();

    crate::test_support::on_engine(&mut backend, |__s| {
        __s.copy_read_into(
            TensorRead::from_view(TensorView::I32(src)),
            TensorWrite::from_view(TensorViewMut::I32(dst)),
        )
    })
    .unwrap()
    .unwrap();

    assert_eq!(dst_data, [-1, 1, 5, -1, 3, 7, -1, -1]);
    assert_eq!(backend.buffer_pool_len(), retained_before);
}

#[test]
fn cpu_runtime_copy_reports_dtype_shape_and_placement_errors() {
    let mut backend = crate::CpuEngine::serial();

    let src = Tensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap();
    let mut wrong_dtype = Tensor::from_vec_col_major(vec![2], vec![0_i64, 0]).unwrap();
    assert!(matches!(
        crate::test_support::on_engine(&mut backend, |__s| __s.copy_read_into(
            TensorRead::from_tensor(&src),
            TensorWrite::from_tensor(&mut wrong_dtype),
        ))
        .unwrap(),
        Err(Error::Validation {
            op: "CpuEngine::copy_read_into",
            source: tenferro_tensor::ValidationError::DTypeMismatch { .. },
        })
    ));

    let mut wrong_shape = Tensor::from_vec_col_major(vec![3], vec![0_i32; 3]).unwrap();
    assert!(matches!(
        crate::test_support::on_engine(&mut backend, |__s| __s.copy_read_into(
            TensorRead::from_tensor(&src),
            TensorWrite::from_tensor(&mut wrong_shape),
        ))
        .unwrap(),
        Err(Error::Validation {
            op: "CpuEngine::copy_read_into",
            source: tenferro_tensor::ValidationError::ShapeMismatch(_),
        })
    ));

    let mut misplaced = Tensor::from_typed::<i32>(backend_buffer_tensor::<i32>(vec![2], 34));
    assert!(matches!(
        crate::test_support::on_engine(&mut backend, |__s| __s.copy_read_into(
            TensorRead::from_tensor(&src),
            TensorWrite::from_tensor(&mut misplaced),
        )).unwrap(),
        Err(Error::RuntimeState {
            op: "CpuEngine::copy_read_into",
            ref message,
        }) if message.contains("destination") && message.contains("host placement")
            && message.contains("download to host")
    ));
}

#[test]
fn cpu_copy_into_copies_exactly_between_strided_host_views() {
    let mut backend = crate::test_support::cpu_engine(2).unwrap();
    let src_data = [0_i32, 1, 2, 3, 4, 5, 6, 7];
    let src = TypedTensorView::from_slice(vec![2, 2], vec![2, 4], 1, &src_data).unwrap();
    let mut dst_data = [-1_i32; 8];
    let mut dst = TypedTensorViewMut::from_slice(vec![2, 2], vec![3, 1], 1, &mut dst_data).unwrap();

    with_cpu_session(&mut backend, |cpu| cpu.copy_into(&src, &mut dst)).unwrap();

    assert_eq!(dst_data, [-1, 1, 5, -1, 3, 7, -1, -1]);
}

#[test]
fn cpu_copy_into_reports_shape_mismatch_with_canonical_op_name() {
    let mut backend = crate::CpuEngine::serial();
    let src = TypedTensor::<i32>::from_vec_col_major(vec![2], vec![1, 2]).unwrap();
    let mut dst = TypedTensor::<i32>::from_vec_col_major(vec![3], vec![0, 0, 0]).unwrap();

    let err = with_cpu_session(&mut backend, |cpu| {
        cpu.copy_into(&src.as_view(), &mut dst.as_view_mut())
    })
    .unwrap_err();

    assert!(matches!(
        err,
        Error::Validation {
            op: "CpuEngine::copy_into",
            source: tenferro_tensor::ValidationError::ShapeMismatch(_),
        }
    ));
}

#[test]
fn cpu_copy_into_rejects_backend_source_without_download() {
    let mut backend = crate::CpuEngine::serial();
    let src = TypedTensor::<f64>::from_buffer_col_major(
        vec![2],
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(9, 2))),
        opaque_backend_placement(),
    )
    .unwrap();
    let mut dst = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![0.0, 0.0]).unwrap();

    let err = with_cpu_session(&mut backend, |cpu| {
        cpu.copy_into(&src.as_view(), &mut dst.as_view_mut())
    })
    .unwrap_err();

    assert!(matches!(
        err,
        Error::RuntimeState {
            op: "CpuEngine::copy_into",
            ref message,
        } if message.contains("download")
    ));
}

#[test]
fn cpu_copy_into_rejects_backend_destination_without_download() {
    let mut backend = crate::CpuEngine::serial();
    let src = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap();
    let mut dst = TypedTensor::<f64>::from_buffer_col_major(
        vec![2],
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(8, 2))),
        opaque_backend_placement(),
    )
    .unwrap();

    let err = with_cpu_session(&mut backend, |cpu| {
        cpu.copy_into(&src.as_view(), &mut dst.as_view_mut())
    })
    .unwrap_err();

    assert!(matches!(
        err,
        Error::RuntimeState {
            op: "CpuEngine::copy_into",
            ref message,
        } if message.contains("download")
    ));
}

#[test]
fn cpu_copy_into_rejects_backend_source_buffer() {
    let mut backend = crate::CpuEngine::serial();
    let src = backend_buffer_tensor::<f64>(vec![2], 35);
    let mut dst = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![0.0, 0.0]).unwrap();

    let err = with_cpu_session(&mut backend, |cpu| {
        cpu.copy_into(&src.as_view(), &mut dst.as_view_mut())
    })
    .unwrap_err();

    assert!(matches!(
        err,
        Error::RuntimeState {
            op: "CpuEngine::copy_into",
            ref message,
        } if message.contains("source") && message.contains("host placement")
    ));
}

#[test]
fn cpu_copy_into_rejects_backend_destination_buffer() {
    let mut backend = crate::CpuEngine::serial();
    let src = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap();
    let mut dst = backend_buffer_tensor::<f64>(vec![2], 36);

    let err = with_cpu_session(&mut backend, |cpu| {
        cpu.copy_into(&src.as_view(), &mut dst.as_view_mut())
    })
    .unwrap_err();

    assert!(matches!(
        err,
        Error::RuntimeState {
            op: "CpuEngine::copy_into",
            ref message,
        } if message.contains("destination") && message.contains("host placement")
    ));
}

#[test]
fn test_reclaim_buffer_returns_host_buffer_to_pool() {
    let mut backend = crate::CpuEngine::serial();
    assert_eq!(backend.buffer_pool_len(), 0);
    let t = crate::test_support::on_engine(&mut backend, |__s| {
        __s.add_read(
            TensorRead::from_tensor(&Tensor::from_typed::<f64>(
                TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
            )),
            TensorRead::from_tensor(&Tensor::from_typed::<f64>(
                TypedTensor::from_vec_col_major(vec![2], vec![3.0, 4.0]).unwrap(),
            )),
        )
    })
    .unwrap()
    .unwrap();
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(t)).unwrap();
    assert!(backend.buffer_pool_len() > 0);
}

#[test]
fn test_elementwise_add_acquires_output_from_pool() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![4], vec![0.0; 4]).unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);

    let lhs = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
    );
    let rhs = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![4], vec![4.0, 3.0, 2.0, 1.0]).unwrap(),
    );
    let out = crate::test_support::on_engine(&mut backend, |__s| {
        __s.add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
    })
    .unwrap()
    .unwrap();

    assert_eq!(backend.buffer_pool_len(), 0);
    assert_eq!(get_f64(&out, &[0]), 5.0);
    assert_eq!(get_f64(&out, &[3]), 5.0);
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(out)).unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);
}

#[test]
fn test_broadcast_multiply_fusion_computes_outer_product_without_materialized_inputs() {
    let mut backend = crate::CpuEngine::serial();
    let lhs = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![3], vec![2.0, 3.0, 5.0]).unwrap(),
    );
    let rhs = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![7.0, 11.0]).unwrap(),
    );

    let out = crate::test_support::on_engine(&mut backend, |__s| {
        __s.execute_broadcast_multiply(
            TensorRead::from_tensor(&lhs),
            &[3, 2],
            &[0],
            TensorRead::from_tensor(&rhs),
            &[3, 2],
            &[1],
        )
    })
    .unwrap()
    .unwrap()
    .expect("CPU backend should execute broadcast multiply directly");

    assert_eq!(out.shape(), &[3, 2]);
    assert_eq!(
        out.as_slice::<f64>().unwrap(),
        &[14.0, 21.0, 35.0, 22.0, 33.0, 55.0]
    );
}

#[cfg(feature = "fused")]
#[test]
fn test_cpu_elementwise_fusion_executes_add_mul_plan() {
    // Exercise the executor's plan shapes directly; the session reaches the same
    // `elementwise_fusion_with_pool` entry point when it selects a region.
    let n = 65_536usize;
    let lhs_data = (0..n).map(|i| i as f64 + 1.0).collect::<Vec<_>>();
    let rhs_data = (0..n).map(|i| (i as f64 + 1.0) * 10.0).collect::<Vec<_>>();
    let lhs =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![n], lhs_data).unwrap());
    let rhs =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![n], rhs_data).unwrap());
    let fusion_plan = tenferro_tensor::backend::ElementwiseFusionPlan::new(
        DType::F64,
        2,
        vec![3],
        vec![
            tenferro_tensor::backend::ElementwiseFusionInst::new(
                tenferro_tensor::backend::ElementwiseFusionOp::Add,
                vec![0, 1],
            ),
            tenferro_tensor::backend::ElementwiseFusionInst::new(
                tenferro_tensor::backend::ElementwiseFusionOp::Multiply,
                vec![2, 0],
            ),
        ],
    );

    let mut buffers = crate::buffer_pool::BufferPool::default();
    let outputs = tenferro_cpu_fused::elementwise_fusion_with_pool(
        &mut buffers,
        &[&lhs, &rhs],
        &fusion_plan,
        threadteam::Exec::serial(),
    )
    .unwrap()
    .expect("the CPU fused executor should execute supported plans");

    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[n]);
    let actual = outputs[0].as_slice::<f64>().unwrap();
    assert_eq!(actual[0], 11.0);
    assert_eq!(actual[1], 44.0);
    assert_eq!(actual[n - 1], 11.0 * (n as f64).powi(2));
}

#[cfg(feature = "fused")]
#[test]
fn test_cpu_elementwise_fusion_executes_broadcast_chain_plan() {
    let n = 8_192usize;
    let lhs_data = (0..n).map(|i| i as f64 + 1.0).collect::<Vec<_>>();
    let lhs =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![n], lhs_data).unwrap());
    let rhs = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![7.0, 11.0]).unwrap(),
    );
    let output_shape = vec![n, 2];
    let fusion_plan = tenferro_tensor::backend::ElementwiseFusionPlan::with_input_views(
        DType::F64,
        vec![
            tenferro_tensor::backend::ElementwiseFusionInputView::broadcast_in_dim(
                output_shape.clone(),
                vec![0],
            ),
            tenferro_tensor::backend::ElementwiseFusionInputView::broadcast_in_dim(
                output_shape,
                vec![1],
            ),
        ],
        vec![3],
        vec![
            tenferro_tensor::backend::ElementwiseFusionInst::new(
                tenferro_tensor::backend::ElementwiseFusionOp::Multiply,
                vec![0, 1],
            ),
            tenferro_tensor::backend::ElementwiseFusionInst::new(
                tenferro_tensor::backend::ElementwiseFusionOp::Add,
                vec![2, 0],
            ),
        ],
    );

    let mut buffers = crate::buffer_pool::BufferPool::default();
    let outputs = tenferro_cpu_fused::elementwise_fusion_with_pool(
        &mut buffers,
        &[&lhs, &rhs],
        &fusion_plan,
        threadteam::Exec::serial(),
    )
    .unwrap()
    .expect("the CPU fused executor should execute broadcast input views");

    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[n, 2]);
    let actual = outputs[0].as_slice::<f64>().unwrap();
    assert_eq!(actual[0], 8.0);
    assert_eq!(actual[n - 1], n as f64 * 8.0);
    assert_eq!(actual[n], 12.0);
    assert_eq!(actual[2 * n - 1], n as f64 * 12.0);
}

#[cfg(feature = "fused")]
#[test]
fn test_cpu_elementwise_fusion_broadcasts_mapped_unit_axes() {
    let n = 16_384usize;
    let lhs =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![1], vec![3.0]).unwrap());
    let rhs_data = (0..n).map(|i| i as f64 + 1.0).collect::<Vec<_>>();
    let rhs =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![n], rhs_data).unwrap());
    let fusion_plan = tenferro_tensor::backend::ElementwiseFusionPlan::with_input_views(
        DType::F64,
        vec![
            tenferro_tensor::backend::ElementwiseFusionInputView::broadcast_in_dim(
                vec![n],
                vec![0],
            ),
            tenferro_tensor::backend::ElementwiseFusionInputView::Identity,
        ],
        vec![3],
        vec![
            tenferro_tensor::backend::ElementwiseFusionInst::new(
                tenferro_tensor::backend::ElementwiseFusionOp::Multiply,
                vec![0, 1],
            ),
            tenferro_tensor::backend::ElementwiseFusionInst::new(
                tenferro_tensor::backend::ElementwiseFusionOp::Add,
                vec![2, 0],
            ),
        ],
    );

    let mut buffers = crate::buffer_pool::BufferPool::default();
    let outputs = tenferro_cpu_fused::elementwise_fusion_with_pool(
        &mut buffers,
        &[&lhs, &rhs],
        &fusion_plan,
        threadteam::Exec::serial(),
    )
    .unwrap()
    .expect("the CPU fused executor should broadcast mapped unit axes");

    assert_eq!(outputs[0].shape(), &[n]);
    let actual = outputs[0].as_slice::<f64>().unwrap();
    assert_eq!(actual[0], 6.0);
    assert_eq!(actual[n - 1], 3.0 * n as f64 + 3.0);
}

#[test]
fn test_materialize_tensor_read_covers_host_tensor_and_view_variants() {
    let mut buffers = crate::buffer_pool::BufferPool::new();
    let tensors = [
        Tensor::from_typed::<f32>(TypedTensor::from_vec_col_major(vec![1], vec![1.0_f32]).unwrap()),
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap()),
        Tensor::from_typed::<i32>(TypedTensor::from_vec_col_major(vec![1], vec![1_i32]).unwrap()),
        Tensor::from_typed::<i64>(TypedTensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap()),
        Tensor::from_typed::<bool>(TypedTensor::from_vec_col_major(vec![1], vec![true]).unwrap()),
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(vec![1], vec![Complex32::new(1.0, 0.0)]).unwrap(),
        ),
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(vec![1], vec![Complex64::new(1.0, 0.0)]).unwrap(),
        ),
    ];

    for tensor in &tensors {
        let materialized = crate::materialize_tensor_read(
            &mut buffers,
            "dot_general",
            TensorRead::from_tensor(tensor),
            Exec::serial(),
        )
        .unwrap();
        assert_eq!(materialized.dtype(), tensor.dtype());
        assert_eq!(materialized.shape(), tensor.shape());
    }

    macro_rules! assert_materialized_view {
        ($view:expr, $ty:ty, $expected:expr) => {{
            let materialized = crate::materialize_tensor_read(
                &mut buffers,
                "dot_general",
                TensorRead::from_view($view),
                Exec::serial(),
            )
            .unwrap();
            assert_eq!(materialized.shape(), &[2]);
            assert_eq!(materialized.as_slice::<$ty>().unwrap(), $expected);
        }};
    }

    let shape = [2usize];
    let f32s = [1.25_f32, -2.5];
    let f64s = [3.5_f64, -4.75];
    let i32s = [5_i32, -6];
    let i64s = [7_i64, -8];
    let bools = [true, false];
    let c32s = [Complex32::new(1.0, -2.0), Complex32::new(-3.0, 4.0)];
    let c64s = [Complex64::new(5.0, -6.0), Complex64::new(-7.0, 8.0)];
    assert_materialized_view!(TensorView::f32(&shape, &f32s).unwrap(), f32, &f32s);
    assert_materialized_view!(TensorView::f64(&shape, &f64s).unwrap(), f64, &f64s);
    assert_materialized_view!(TensorView::i32(&shape, &i32s).unwrap(), i32, &i32s);
    assert_materialized_view!(TensorView::i64(&shape, &i64s).unwrap(), i64, &i64s);
    assert_materialized_view!(TensorView::bool(&shape, &bools).unwrap(), bool, &bools);
    assert_materialized_view!(TensorView::c32(&shape, &c32s).unwrap(), Complex32, &c32s);
    assert_materialized_view!(TensorView::c64(&shape, &c64s).unwrap(), Complex64, &c64s);
}

#[test]
fn cpu_view_materialization_uses_pool_aware_strided_copy() {
    let cpu_lib = include_str!("../../lib.rs");
    let dispatcher = cpu_lib
        .split_once("fn materialize_tensor_view")
        .unwrap()
        .1
        .split_once("#[cfg(test)]")
        .unwrap()
        .0;
    let structural = include_str!("../../structural.rs");
    let helper = structural
        .split_once("pub(crate) fn typed_materialize_view_with_pool")
        .unwrap()
        .1
        .split_once("pub(crate) fn typed_copy_view_into")
        .unwrap()
        .0;

    assert!(
        dispatcher.contains("structural::typed_materialize_view_with_pool"),
        "CPU TensorView materialization must dispatch through the pool-aware strided helper"
    );
    assert!(
        !dispatcher.contains("to_contiguous"),
        "CPU TensorView materialization must not bypass the CPU pool with TypedTensorView::to_contiguous"
    );
    assert!(helper.contains("StridedView::new"));
    assert!(helper.contains("copy_into_uninit("));
    assert!(helper.contains("PooledUninitOutput"));
    assert!(helper.contains("// SAFETY:"));
    assert!(
        helper.contains("let mut out = PooledUninitOutput"),
        "full-overwrite pooled allocation requires the repository invariant marker"
    );
    for forbidden in [
        "for ",
        "flat_to_multi",
        "to_contiguous",
        "materialize_view_buffer_col_major",
        "zeroed_tensor_from_pool",
        "filled_tensor_from_pool",
        "TypedTensor::zeros",
        "vec![",
    ] {
        assert!(
            !helper.contains(forbidden),
            "typed materialization helper must not contain `{forbidden}`"
        );
    }
}

#[test]
fn reshape_read_external_payload_reports_unsupported_in_parallel_session() {
    use tenferro_tensor::{DynRank, ErasedHostTensor, Host, TypedTensor};

    // Above the serial threshold the parallel route is selected, but a
    // caller-owned payload has no preset view, so the reshape must keep the
    // typed refusal instead of reaching the view conversion.
    let n = 256 * 256;
    let payload = ErasedHostTensor::new(
        TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(
            vec![256, 256],
            vec![0.0_f64; n],
        )
        .unwrap(),
    );
    let input = Tensor::external(payload);
    let mut backend = crate::test_support::cpu_engine(2).unwrap();
    assert_eq!(backend.num_threads(), 2);
    let err = crate::test_support::on_engine(&mut backend, |session| {
        session.reshape_read(TensorRead::from_tensor(&input), &[512, 128])
    })
    .unwrap()
    .unwrap_err();
    assert!(matches!(
        err,
        tenferro_tensor::Error::UnsupportedDType { .. }
    ));
}

#[test]
fn host_transfers_of_an_external_payload_report_unsupported_dtype() {
    use tenferro_tensor::{
        DType, DynRank, ErasedHostTensor, Host, TensorDeviceTransfer, TypedTensor,
    };

    // #2486: both transfers copied through the preset-scalar view and aborted
    // for a caller-owned payload; they now refuse it with a typed error.
    let input = Tensor::external(ErasedHostTensor::new(
        TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1.0_f64, 2.0])
            .unwrap(),
    ));
    let mut backend = crate::CpuEngine::serial();
    for (op, result) in [
        (
            "CpuEngine::download_to_host",
            backend.download_to_host(TensorRead::from_tensor(&input)),
        ),
        (
            "CpuEngine::upload_host_tensor",
            backend.upload_host_tensor(TensorRead::from_tensor(&input)),
        ),
    ] {
        let error = result.unwrap_err();
        assert!(
            matches!(
                error,
                tenferro_tensor::Error::UnsupportedDType {
                    op: actual,
                    dtype: DType::External(_),
                    ..
                } if actual == op
            ),
            "{op}: {error:?}"
        );
    }
}

#[test]
fn cpu_view_materialization_preserves_transposed_and_scattered_values() {
    let mut backend = crate::CpuEngine::serial();

    let transposed_storage = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let transposed = tenferro_tensor::TypedTensorView::from_col_major(&[2, 3], &transposed_storage)
        .unwrap()
        .transpose_view([1, 0])
        .unwrap();
    let transposed = crate::test_support::on_engine(&mut backend, |__s| {
        __s.reshape_read(TensorRead::from_view(TensorView::F64(transposed)), &[3, 2])
    })
    .unwrap()
    .unwrap();
    assert_eq!(transposed.shape(), &[3, 2]);
    assert_eq!(
        transposed.as_slice::<f64>().unwrap(),
        &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );

    let scattered_storage = (0..20).map(|value| value as f64 * 10.0).collect::<Vec<_>>();
    let mut scattered_shape = vec![1; 24];
    scattered_shape[0] = 2;
    scattered_shape[11] = 2;
    let mut scattered_strides = vec![19; 24];
    scattered_strides[0] = 3;
    scattered_strides[11] = 11;
    let scattered = tenferro_tensor::TypedTensorView::from_slice(
        scattered_shape,
        scattered_strides,
        2,
        &scattered_storage,
    )
    .unwrap();
    let scattered = crate::test_support::on_engine(&mut backend, |__s| {
        __s.reshape_read(TensorRead::from_view(TensorView::F64(scattered)), &[4])
    })
    .unwrap()
    .unwrap();
    assert_eq!(scattered.shape(), &[4]);
    assert_eq!(
        scattered.as_slice::<f64>().unwrap(),
        &[20.0, 50.0, 130.0, 160.0]
    );
}

#[test]
fn cpu_structural_read_transpose_explicit_stride_exact_output() {
    let mut backend = crate::CpuEngine::serial();
    let storage = (0..16).map(|value| value as f64 * 10.0).collect::<Vec<_>>();
    let view = tenferro_tensor::TypedTensorView::from_slice([2, 3], [2, 5], 1, &storage).unwrap();

    let output = crate::test_support::on_engine(&mut backend, |__s| {
        __s.transpose_read(TensorRead::from_view(TensorView::F64(view)), &[1, 0])
    })
    .unwrap()
    .unwrap();

    assert_eq!(output.shape(), &[3, 2]);
    assert_eq!(
        output.as_slice::<f64>().unwrap(),
        &[10.0, 60.0, 110.0, 30.0, 80.0, 130.0]
    );
}

#[test]
fn cpu_structural_read_reshape_explicit_stride_exact_output() {
    let mut backend = crate::CpuEngine::serial();
    let storage = (0..10).collect::<Vec<i32>>();
    let view = tenferro_tensor::TypedTensorView::from_slice([2, 2], [3, -1], 5, &storage).unwrap();

    let output = crate::test_support::on_engine(&mut backend, |__s| {
        __s.reshape_read(TensorRead::from_view(TensorView::I32(view)), &[4])
    })
    .unwrap()
    .unwrap();

    assert_eq!(output.shape(), &[4]);
    assert_eq!(output.as_slice::<i32>().unwrap(), &[5, 8, 4, 7]);
}

#[test]
fn cpu_structural_read_broadcast_in_dim_explicit_stride_exact_output() {
    let mut backend = crate::CpuEngine::serial();
    let storage = [0_i64, 10, 20, 30, 40];
    let view = tenferro_tensor::TypedTensorView::from_slice([2, 1], [-2, 7], 4, &storage).unwrap();

    let output = crate::test_support::on_engine(&mut backend, |__s| {
        __s.broadcast_in_dim_read(
            TensorRead::from_view(TensorView::I64(view)),
            &[2, 3],
            &[0, 1],
        )
    })
    .unwrap()
    .unwrap();

    assert_eq!(output.shape(), &[2, 3]);
    assert_eq!(output.as_slice::<i64>().unwrap(), &[40, 20, 40, 20, 40, 20]);
}

#[test]
fn cpu_structural_read_direct_helpers_preserve_view_placement() {
    let mut buffers = crate::buffer_pool::BufferPool::new();
    let mut input = TypedTensor::<i64>::from_vec_col_major(vec![2], vec![9, 13]).unwrap();
    input
        .set_placement(tenferro_tensor::Placement {
            memory_kind: tenferro_tensor::MemoryKind::PinnedHost,
            device: None,
            cpu_affinity: None,
        })
        .unwrap();

    let transpose = crate::structural::transpose_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::I64(input.as_view())),
        &[0],
        Exec::serial(),
    )
    .unwrap();
    let reshape = crate::structural::reshape_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::I64(input.as_view())),
        &[1, 2],
        Exec::serial(),
    )
    .unwrap();
    let broadcast = crate::structural::broadcast_in_dim_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::I64(input.as_view())),
        &[2, 2],
        &[0],
        Exec::serial(),
    )
    .unwrap();

    for output in [transpose, reshape, broadcast] {
        assert_eq!(
            output.placement().memory_kind,
            tenferro_tensor::MemoryKind::PinnedHost
        );
        assert_eq!(output.placement().device, None);
    }
}

#[test]
fn cpu_structural_read_direct_helpers_cover_all_dtypes() {
    let mut buffers = crate::buffer_pool::BufferPool::new();

    macro_rules! assert_dtype_dispatch {
        ($variant:ident, $dtype:expr, $storage:expr) => {{
            let storage = $storage;
            let view = tenferro_tensor::TypedTensorView::from_slice([2], [1], 0, &storage).unwrap();
            let transpose = crate::structural::transpose_read_with_pool(
                &mut buffers,
                TensorRead::from_view(TensorView::$variant(view)),
                &[0],
                Exec::serial(),
            )
            .unwrap();

            let view = tenferro_tensor::TypedTensorView::from_slice([2], [1], 0, &storage).unwrap();
            let reshape = crate::structural::reshape_read_with_pool(
                &mut buffers,
                TensorRead::from_view(TensorView::$variant(view)),
                &[1, 2],
                Exec::serial(),
            )
            .unwrap();

            let view = tenferro_tensor::TypedTensorView::from_slice([2], [1], 0, &storage).unwrap();
            let broadcast = crate::structural::broadcast_in_dim_read_with_pool(
                &mut buffers,
                TensorRead::from_view(TensorView::$variant(view)),
                &[2, 2],
                &[0],
                Exec::serial(),
            )
            .unwrap();

            assert_eq!(transpose.dtype(), $dtype);
            assert_eq!(reshape.dtype(), $dtype);
            assert_eq!(broadcast.dtype(), $dtype);
        }};
    }

    assert_dtype_dispatch!(F32, DType::F32, [1.0_f32, 2.0]);
    assert_dtype_dispatch!(F64, DType::F64, [1.0_f64, 2.0]);
    assert_dtype_dispatch!(I32, DType::I32, [1_i32, 2]);
    assert_dtype_dispatch!(I64, DType::I64, [1_i64, 2]);
    assert_dtype_dispatch!(Bool, DType::Bool, [true, false]);
    assert_dtype_dispatch!(
        C32,
        DType::C32,
        [Complex32::new(1.0, 2.0), Complex32::new(3.0, 4.0)]
    );
    assert_dtype_dispatch!(
        C64,
        DType::C64,
        [Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)]
    );
}

#[test]
fn cpu_structural_read_direct_helpers_cover_zero_stride_empty_and_rank_zero() {
    let mut buffers = crate::buffer_pool::BufferPool::new();

    let repeated_storage = [7_i32, 11];
    let repeated =
        tenferro_tensor::TypedTensorView::from_slice([2, 3], [1, 0], 0, &repeated_storage).unwrap();
    let repeated = crate::structural::transpose_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::I32(repeated)),
        &[1, 0],
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(repeated.shape(), &[3, 2]);
    assert_eq!(repeated.as_slice::<i32>().unwrap(), &[7, 7, 7, 11, 11, 11]);

    let empty_storage: [f64; 0] = [];
    let empty =
        tenferro_tensor::TypedTensorView::from_slice([0, 3], [5, -2], 0, &empty_storage).unwrap();
    let empty = crate::structural::broadcast_in_dim_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::F64(empty)),
        &[0, 3, 2],
        &[0, 1],
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(empty.shape(), &[0, 3, 2]);
    assert_eq!(empty.as_slice::<f64>().unwrap(), &[] as &[f64]);

    let scalar_storage = [42.5_f64];
    let scalar = tenferro_tensor::TypedTensorView::from_slice([], [], 0, &scalar_storage).unwrap();
    let scalar = crate::structural::reshape_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::F64(scalar)),
        &[],
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.as_slice::<f64>().unwrap(), &[42.5]);
}

#[test]
fn cpu_structural_read_direct_helpers_match_owned_validation_errors() {
    let mut buffers = crate::buffer_pool::BufferPool::new();
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
    );

    let owned_transpose =
        crate::structural::transpose_with_pool(&mut buffers, &input, &[1], Exec::serial())
            .unwrap_err();
    let view_transpose = crate::structural::transpose_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::F64(
            input.as_typed::<f64>().expect("an f64 tensor").as_view(),
        )),
        &[1],
        Exec::serial(),
    )
    .unwrap_err();
    assert_eq!(view_transpose.kind(), owned_transpose.kind());
    assert_eq!(view_transpose.to_string(), owned_transpose.to_string());

    let owned_reshape = crate::structural::reshape(&input, &[3]).unwrap_err();
    let view_reshape = crate::structural::reshape_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::F64(
            input.as_typed::<f64>().expect("an f64 tensor").as_view(),
        )),
        &[3],
        Exec::serial(),
    )
    .unwrap_err();
    assert_eq!(view_reshape.kind(), owned_reshape.kind());
    assert_eq!(view_reshape.to_string(), owned_reshape.to_string());

    let owned_broadcast = crate::structural::broadcast_in_dim_with_pool(
        &mut buffers,
        &input,
        &[3],
        &[0],
        Exec::serial(),
    )
    .unwrap_err();
    let view_broadcast = crate::structural::broadcast_in_dim_read_with_pool(
        &mut buffers,
        TensorRead::from_view(TensorView::F64(
            input.as_typed::<f64>().expect("an f64 tensor").as_view(),
        )),
        &[3],
        &[0],
        Exec::serial(),
    )
    .unwrap_err();
    assert_eq!(view_broadcast.kind(), owned_broadcast.kind());
    assert_eq!(view_broadcast.to_string(), owned_broadcast.to_string());
}

#[test]
fn cpu_structural_read_empty_pathological_layout_returns_typed_errors_without_panicking() {
    let empty_storage: [f64; 0] = [];

    let transpose = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let mut buffers = crate::buffer_pool::BufferPool::new();
        let view = tenferro_tensor::TypedTensorView::from_slice(
            [0, usize::MAX],
            [0, 0],
            0,
            &empty_storage,
        )
        .unwrap();
        crate::structural::transpose_read_with_pool(
            &mut buffers,
            TensorRead::from_view(TensorView::F64(view)),
            &[0, 1],
            Exec::serial(),
        )
    }));
    let transpose = transpose
        .expect("transpose_read must not panic")
        .unwrap_err();
    assert!(matches!(transpose, crate::Error::Validation { .. }));

    let broadcast = std::panic::catch_unwind(AssertUnwindSafe(|| {
        let mut buffers = crate::buffer_pool::BufferPool::new();
        let view =
            tenferro_tensor::TypedTensorView::from_slice([0], [0], 0, &empty_storage).unwrap();
        crate::structural::broadcast_in_dim_read_with_pool(
            &mut buffers,
            TensorRead::from_view(TensorView::F64(view)),
            &[0, usize::MAX],
            &[0],
            Exec::serial(),
        )
    }));
    let broadcast = broadcast
        .expect("broadcast_in_dim_read must not panic")
        .unwrap_err();
    assert!(matches!(broadcast, crate::Error::Validation { .. }));
}

#[test]
fn cpu_structural_read_backend_and_exec_session_outputs_match() {
    let storage = [0.0_f64, 10.0, 20.0, 30.0, 40.0, 50.0];
    let mut backend = crate::CpuEngine::serial();

    let backend_outputs = {
        let transpose_view =
            tenferro_tensor::TypedTensorView::from_slice([2, 2], [2, -1], 3, &storage).unwrap();
        let reshape_view =
            tenferro_tensor::TypedTensorView::from_slice([2, 2], [2, -1], 3, &storage).unwrap();
        let broadcast_view =
            tenferro_tensor::TypedTensorView::from_slice([2, 1], [2, 0], 1, &storage).unwrap();
        [
            crate::test_support::on_engine(&mut backend, |__s| {
                __s.transpose_read(
                    TensorRead::from_view(TensorView::F64(transpose_view)),
                    &[1, 0],
                )
            })
            .unwrap()
            .unwrap(),
            crate::test_support::on_engine(&mut backend, |__s| {
                __s.reshape_read(TensorRead::from_view(TensorView::F64(reshape_view)), &[4])
            })
            .unwrap()
            .unwrap(),
            crate::test_support::on_engine(&mut backend, |__s| {
                __s.broadcast_in_dim_read(
                    TensorRead::from_view(TensorView::F64(broadcast_view)),
                    &[2, 3],
                    &[0, 1],
                )
            })
            .unwrap()
            .unwrap(),
        ]
    };

    let session_outputs = crate::test_support::on_engine(&mut backend, |session| {
        let transpose_view =
            tenferro_tensor::TypedTensorView::from_slice([2, 2], [2, -1], 3, &storage).unwrap();
        let reshape_view =
            tenferro_tensor::TypedTensorView::from_slice([2, 2], [2, -1], 3, &storage).unwrap();
        let broadcast_view =
            tenferro_tensor::TypedTensorView::from_slice([2, 1], [2, 0], 1, &storage).unwrap();
        [
            session
                .transpose_read(
                    TensorRead::from_view(TensorView::F64(transpose_view)),
                    &[1, 0],
                )
                .unwrap(),
            session
                .reshape_read(TensorRead::from_view(TensorView::F64(reshape_view)), &[4])
                .unwrap(),
            session
                .broadcast_in_dim_read(
                    TensorRead::from_view(TensorView::F64(broadcast_view)),
                    &[2, 3],
                    &[0, 1],
                )
                .unwrap(),
        ]
    })
    .unwrap();

    for (backend_output, session_output) in backend_outputs.iter().zip(&session_outputs) {
        assert_eq!(backend_output.shape(), session_output.shape());
        assert_eq!(
            backend_output.as_slice::<f64>().unwrap(),
            session_output.as_slice::<f64>().unwrap()
        );
    }
}

#[test]
fn cpu_view_materialization_handles_negative_and_zero_strides() {
    let mut buffers = crate::buffer_pool::BufferPool::new();

    let reversed_storage = [0_i32, 10, 20, 30, 40, 50];
    let reversed =
        tenferro_tensor::TypedTensorView::from_slice([3], [-2], 5, &reversed_storage).unwrap();
    let reversed = crate::structural::typed_materialize_view_with_pool(
        &mut buffers,
        &reversed,
        "negative_stride_materialize",
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(reversed.as_slice().unwrap(), &[50, 30, 10]);

    let broadcast_storage = [7_i32, 11];
    let broadcast =
        tenferro_tensor::TypedTensorView::from_slice([2, 3], [1, 0], 0, &broadcast_storage)
            .unwrap();
    let broadcast = crate::structural::typed_materialize_view_with_pool(
        &mut buffers,
        &broadcast,
        "zero_stride_materialize",
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(broadcast.shape(), &[2, 3]);
    assert_eq!(broadcast.as_slice().unwrap(), &[7, 11, 7, 11, 7, 11]);
}

#[test]
fn cpu_view_materialization_handles_empty_and_rank_zero_views() {
    let mut buffers = crate::buffer_pool::BufferPool::new();

    let empty_storage: [f64; 0] = [];
    let empty = tenferro_tensor::TypedTensorView::from_col_major(&[0, 3], &empty_storage).unwrap();
    let empty = crate::structural::typed_materialize_view_with_pool(
        &mut buffers,
        &empty,
        "empty_materialize",
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(empty.shape(), &[0, 3]);
    assert_eq!(empty.as_slice().unwrap(), &[] as &[f64]);

    let scalar_storage = [42.5_f64];
    let scalar = tenferro_tensor::TypedTensorView::from_col_major(&[], &scalar_storage).unwrap();
    let scalar = crate::structural::typed_materialize_view_with_pool(
        &mut buffers,
        &scalar,
        "rank_zero_materialize",
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.as_slice().unwrap(), &[42.5]);
}

#[test]
fn cpu_view_materialization_preserves_static_rank_and_placement() {
    let mut buffers = crate::buffer_pool::BufferPool::new();
    let storage = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let ranked =
        tenferro_tensor::TypedTensorView::<_, tenferro_tensor::Rank<2>>::from_slice_ranked(
            [3, 2],
            [2, 1],
            0,
            &storage,
        )
        .unwrap();
    let ranked: TypedTensor<f64, tenferro_tensor::Rank<2>> =
        crate::structural::typed_materialize_view_with_pool(
            &mut buffers,
            &ranked,
            "static_rank_materialize",
            Exec::serial(),
        )
        .unwrap();
    assert_eq!(ranked.shape(), &[3, 2]);
    assert_eq!(ranked.as_slice().unwrap(), &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);

    let mut placed = TypedTensor::<i64>::from_vec_col_major(vec![2], vec![9_i64, 13]).unwrap();
    placed
        .set_placement(tenferro_tensor::Placement {
            memory_kind: tenferro_tensor::MemoryKind::PinnedHost,
            device: None,
            cpu_affinity: None,
        })
        .unwrap();
    let placed = crate::structural::typed_materialize_view_with_pool(
        &mut buffers,
        &placed.as_view(),
        "placement_materialize",
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(
        placed.placement().memory_kind,
        tenferro_tensor::MemoryKind::PinnedHost
    );
    assert_eq!(placed.as_slice().unwrap(), &[9, 13]);
}

#[test]
fn cpu_view_materialization_rejects_backend_buffer_with_caller_operation_name() {
    let backend_tensor = TypedTensor::<f64>::from_buffer_col_major(
        vec![2],
        tenferro_tensor::StorageBuffer::Backend(Box::new(tenferro_tensor::BackendStorageHandle::<
            f64,
        >::new_with_len(17, 2))),
        tenferro_tensor::Placement {
            memory_kind: tenferro_tensor::MemoryKind::Device,
            device: Some(tenferro_tensor::DeviceId {
                kind: tenferro_tensor::DeviceKind::Gpu(tenferro_tensor::GpuBackendKind::Cuda),
                ordinal: 0,
            }),
            cpu_affinity: None,
        },
    )
    .unwrap();
    let view = backend_tensor
        .backend_region_view(vec![2], vec![1], 0)
        .unwrap();
    let mut buffers = crate::buffer_pool::BufferPool::new();
    let error = crate::structural::typed_materialize_view_with_pool(
        &mut buffers,
        &view,
        "review_materialize_op",
        Exec::serial(),
    )
    .unwrap_err();

    assert!(matches!(
        error,
        crate::Error::RuntimeState {
            op: "review_materialize_op",
            ref message,
        } if message.contains("download to host")
    ));
}

#[test]
fn test_structural_transpose_acquires_output_from_pool() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![4], vec![0.0; 4]).unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);

    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
    );
    let out = crate::test_support::on_engine(&mut backend, |__s| {
        __s.transpose_read(TensorRead::from_tensor(&input), &[1, 0])
    })
    .unwrap()
    .unwrap();

    assert_eq!(backend.buffer_pool_len(), 0);
    assert_eq!(get_f64(&out, &[0, 0]), 1.0);
    assert_eq!(get_f64(&out, &[1, 0]), 3.0);
    assert_eq!(get_f64(&out, &[0, 1]), 2.0);
    assert_eq!(get_f64(&out, &[1, 1]), 4.0);
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(out)).unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);
}

#[test]
fn test_cast_acquires_output_from_dtype_pool() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<f32>(
            TypedTensor::from_vec_col_major(vec![4], vec![0.0; 4]).unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);

    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![4], vec![1.25, 2.5, 3.75, 4.0]).unwrap(),
    );
    let out = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&input), DType::F32)
    })
    .unwrap()
    .unwrap();

    assert_eq!(backend.buffer_pool_len(), 0);
    assert_eq!(get_f32(&out, &[0]), 1.25);
    assert_eq!(get_f32(&out, &[3]), 4.0);
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(out)).unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);
}

#[test]
fn test_clone_host_tensor_read_acquires_and_recycles_from_pool() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<f32>(
            TypedTensor::from_vec_col_major(vec![4], vec![0.0_f32; 4]).unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);

    let mut typed =
        TypedTensor::<f32>::from_vec_col_major(vec![4], vec![1.25_f32, -0.0, f32::NAN, 7.5])
            .unwrap();
    typed
        .set_placement(tenferro_tensor::Placement {
            memory_kind: tenferro_tensor::MemoryKind::PinnedHost,
            device: None,
            cpu_affinity: None,
        })
        .unwrap();
    let input = Tensor::from_typed::<f32>(typed);

    let cloned = crate::test_support::on_engine(&mut backend, |__s| {
        __s.to_contiguous_read(TensorRead::from_tensor(&input))
    })
    .unwrap()
    .unwrap();

    // Checked out the pre-populated 4-element f32 buffer from the pool.
    assert_eq!(backend.buffer_pool_len(), 0);
    assert_eq!(
        cloned.placement().memory_kind,
        tenferro_tensor::MemoryKind::PinnedHost
    );
    let in_bits: Vec<u32> = input
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let out_bits: Vec<u32> = cloned
        .as_slice::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(out_bits, in_bits);

    // Dropping the cloned tensor returns its pooled buffer automatically.
    drop(cloned);
    assert_eq!(backend.buffer_pool_len(), 1);

    // Cover every remaining preset scalar plus empty and scalar shapes.
    let mut buffers = crate::buffer_pool::BufferPool::new();
    let cases = [
        Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![2], vec![1.5_f64, -2.25]).unwrap(),
        ),
        Tensor::from_typed::<i32>(
            TypedTensor::from_vec_col_major(vec![2], vec![3_i32, -4]).unwrap(),
        ),
        Tensor::from_typed::<i64>(
            TypedTensor::from_vec_col_major(vec![2], vec![5_i64, -6]).unwrap(),
        ),
        Tensor::from_typed::<bool>(
            TypedTensor::from_vec_col_major(vec![2], vec![true, false]).unwrap(),
        ),
        Tensor::from_typed::<Complex32>(
            TypedTensor::from_vec_col_major(
                vec![2],
                vec![Complex32::new(1.0, -2.0), Complex32::new(-3.0, 4.0)],
            )
            .unwrap(),
        ),
        Tensor::from_typed::<Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2],
                vec![Complex64::new(5.0, -6.0), Complex64::new(-7.0, 8.0)],
            )
            .unwrap(),
        ),
    ];
    for tensor in &cases {
        let before = buffers.cache_stats();
        let copy = crate::materialize_tensor_read(
            &mut buffers,
            "clone_host_pool_test",
            TensorRead::from_tensor(tensor),
            Exec::serial(),
        )
        .unwrap();
        assert_eq!(copy.dtype(), tensor.dtype());
        assert_eq!(copy.shape(), tensor.shape());
        let during = buffers.cache_stats();
        drop(copy);
        let after = buffers.cache_stats();
        if during.hits > before.hits {
            // A compatible retained block served this dtype; its return restores
            // the same pool entry.
            assert_eq!(
                after.entries,
                before.entries,
                "cloned {:?} tensor must recycle its reused buffer into the pool on drop",
                tensor.dtype()
            );
        } else {
            assert_eq!(
                after.entries,
                before.entries + 1,
                "cloned {:?} tensor must recycle its buffer into the pool on drop",
                tensor.dtype()
            );
        }
    }

    let empty =
        Tensor::from_typed::<f32>(TypedTensor::from_vec_col_major(vec![0, 3], Vec::new()).unwrap());
    let empty_copy = crate::materialize_tensor_read(
        &mut buffers,
        "clone_host_pool_test",
        TensorRead::from_tensor(&empty),
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(empty_copy.shape(), &[0, 3]);
    assert_eq!(empty_copy.as_slice::<f32>().unwrap(), &[] as &[f32]);

    let scalar =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![], vec![42.5_f64]).unwrap());
    let scalar_copy = crate::materialize_tensor_read(
        &mut buffers,
        "clone_host_pool_test",
        TensorRead::from_tensor(&scalar),
        Exec::serial(),
    )
    .unwrap();
    assert_eq!(scalar_copy.shape(), &[] as &[usize]);
    assert_eq!(scalar_copy.as_slice::<f64>().unwrap(), &[42.5_f64]);
}

#[test]
fn test_slice_acquires_output_from_pool() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![2], vec![0.0; 2]).unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);

    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![4], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
    );
    let config = SliceConfig {
        starts: vec![1],
        limits: vec![3],
        strides: vec![1],
    };
    let out = crate::test_support::on_engine(&mut backend, |__s| {
        __s.slice_read(TensorRead::from_tensor(&input), &config)
    })
    .unwrap()
    .unwrap();

    assert_eq!(backend.buffer_pool_len(), 0);
    assert_eq!(get_f64(&out, &[0]), 2.0);
    assert_eq!(get_f64(&out, &[1]), 3.0);
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(out)).unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);
}

#[test]
fn test_pad_acquires_and_zeroes_output_from_pool() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![4], vec![9.0; 4]).unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);

    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
    );
    let config = PadConfig {
        edge_padding_low: vec![1],
        edge_padding_high: vec![1],
        interior_padding: vec![0],
    };
    let out = crate::test_support::on_engine(&mut backend, |__s| {
        __s.pad_read(TensorRead::from_tensor(&input), &config)
    })
    .unwrap()
    .unwrap();

    assert_eq!(backend.buffer_pool_len(), 0);
    assert_eq!(get_f64(&out, &[0]), 0.0);
    assert_eq!(get_f64(&out, &[1]), 1.0);
    assert_eq!(get_f64(&out, &[2]), 2.0);
    assert_eq!(get_f64(&out, &[3]), 0.0);
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(out)).unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);
}

#[test]
fn test_dynamic_update_slice_acquires_clone_from_pool() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![4], vec![9.0; 4]).unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);

    let operand = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![4], vec![0.0, 1.0, 2.0, 3.0]).unwrap(),
    );
    let update = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![7.0, 8.0]).unwrap(),
    );
    let starts =
        Tensor::from_typed::<i64>(TypedTensor::from_vec_col_major(vec![1], vec![1]).unwrap());
    let out = crate::test_support::on_engine(&mut backend, |__s| {
        __s.dynamic_update_slice_read(
            TensorRead::from_tensor(&operand),
            TensorRead::from_tensor(&update),
            TensorRead::from_tensor(&starts),
        )
    })
    .unwrap()
    .unwrap();

    assert_eq!(backend.buffer_pool_len(), 0);
    assert_eq!(get_f64(&out, &[0]), 0.0);
    assert_eq!(get_f64(&out, &[1]), 7.0);
    assert_eq!(get_f64(&out, &[2]), 8.0);
    assert_eq!(get_f64(&out, &[3]), 3.0);
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(out)).unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);
}

#[test]
fn test_reclaim_buffer_covers_all_dtypes() {
    let mut backend = crate::CpuEngine::serial();
    let f32_t = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2], vec![1.0f32, 2.0]).unwrap(),
    );
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(f32_t)).unwrap();
    let c32_t = Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex32::new(1.0, 0.0), Complex32::new(2.0, 0.0)],
        )
        .unwrap(),
    );
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(c32_t)).unwrap();
    let c64_t = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        )
        .unwrap(),
    );
    crate::test_support::on_engine(&mut backend, |__s| __s.reclaim_buffer(c64_t)).unwrap();
    assert!(backend.buffer_pool_len() >= 3);
}

#[test]
fn test_session_linalg_pool_preserves_buffers() {
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    let t = crate::test_support::on_engine(&mut backend, |__s| {
        __s.add_read(
            TensorRead::from_tensor(&Tensor::from_typed::<f64>(
                TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
            )),
            TensorRead::from_tensor(&Tensor::from_typed::<f64>(
                TypedTensor::from_vec_col_major(vec![2], vec![3.0, 4.0]).unwrap(),
            )),
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(get_f64(&t, &[0]), 4.0);
    assert_eq!(get_f64(&t, &[1]), 6.0);
    assert_eq!(backend.buffer_pool_len(), 0);
}

#[test]
fn test_with_linalg_pool_keeps_buffers_and_breaks_engine_after_panic() {
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    crate::test_support::on_engine(&mut backend, |__s| {
        __s.reclaim_buffer(Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(backend.buffer_pool_len(), 1);

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = with_cpu_session(&mut backend, |cpu| {
            cpu.with_linalg_pool::<()>(|_, _| panic!("forced linalg panic"))
        });
    }));

    assert!(result.is_err());
    // Unwinding keeps the pool's buffers and breaks the engine, which then
    // refuses further work.
    assert_eq!(backend.buffer_pool_len(), 1);
    assert!(backend.is_broken());
    let refused = backend.add_read(
        TensorRead::from_tensor(&Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap()),
        TensorRead::from_tensor(&Tensor::from_vec_col_major(vec![1], vec![5.0_f64]).unwrap()),
    );
    assert!(refused.is_err());
}

#[test]
fn test_exec_session_read_reductions_and_reclaim_cover_typed_paths() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |exec| {
        let lhs = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
        let rhs = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap();
        let added = exec
            .add_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
            .unwrap();
        assert_eq!(added.as_slice::<f64>().unwrap(), &[4.0, 6.0]);

        let view_data = [2.0_f64, 3.0];
        let view_shape = [2usize];
        assert_eq!(
            exec.reduce_sum_read(
                TensorRead::from_view(TensorView::f64(&view_shape, &view_data).unwrap()),
                &[0],
            )
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
            &[5.0]
        );
        assert_eq!(
            exec.reduce_prod_read(TensorRead::from_tensor(&lhs), &[0])
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            &[2.0]
        );
        assert_eq!(
            exec.reduce_max_read(TensorRead::from_tensor(&rhs), &[0])
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            &[4.0]
        );
        assert_eq!(
            exec.reduce_min_read(TensorRead::from_tensor(&rhs), &[0])
                .unwrap()
                .as_slice::<f64>()
                .unwrap(),
            &[3.0]
        );

        // Two elements each: a one-element buffer is scalar scratch and is
        // deliberately not retained (#2759), so it would not exercise the
        // typed reclaim paths this covers.
        exec.reclaim_buffer(Tensor::from_typed::<f32>(
            TypedTensor::from_vec_col_major(vec![2], vec![0.0_f32, 1.0]).unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0]).unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<i32>(
            TypedTensor::from_vec_col_major(vec![2], vec![0_i32, 1]).unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<i64>(
            TypedTensor::from_vec_col_major(vec![2], vec![0_i64, 1]).unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<bool>(
            TypedTensor::from_vec_col_major(vec![2], vec![false, true]).unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(
                vec![2],
                vec![Complex32::new(0.0, 0.0), Complex32::new(1.0, 0.0)],
            )
            .unwrap(),
        ));
        exec.reclaim_buffer(Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2],
                vec![Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
            )
            .unwrap(),
        ));
    })
    .unwrap();

    assert!(backend.buffer_pool_len() >= 7);
}

#[test]
fn test_pool_backed_elementwise_public_paths_cover_dtypes_and_scalars() {
    let f32_scalar =
        Tensor::from_typed::<f32>(TypedTensor::from_vec_col_major(vec![], vec![2.0]).unwrap());
    let c32_vec = Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex32::new(1.0, 1.0), Complex32::new(-3.0, 0.5)],
        )
        .unwrap(),
    );
    assert_eq!(
        add(&f32_scalar, &c32_vec)
            .unwrap()
            .as_slice::<Complex32>()
            .unwrap()[0],
        Complex32::new(3.0, 1.0)
    );
    assert_eq!(
        add(&c32_vec, &f32_scalar)
            .unwrap()
            .as_slice::<Complex32>()
            .unwrap()[1],
        Complex32::new(-1.0, 0.5)
    );
    assert_eq!(
        div(&f32_scalar, &c32_vec)
            .unwrap()
            .as_slice::<Complex32>()
            .unwrap()[0],
        Complex32::new(1.0, -1.0)
    );
    assert_eq!(
        mul(&c32_vec, &f32_scalar)
            .unwrap()
            .as_slice::<Complex32>()
            .unwrap()[0],
        Complex32::new(2.0, 2.0)
    );

    let f64_scalar =
        Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![], vec![4.0]).unwrap());
    let c64_vec = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex64::new(1.0, -1.0), Complex64::new(0.0, 2.0)],
        )
        .unwrap(),
    );
    assert_c64_close(
        div(&c64_vec, &f64_scalar)
            .unwrap()
            .as_slice::<Complex64>()
            .unwrap()[1],
        Complex64::new(0.0, 0.5),
    );

    assert_eq!(
        neg(&Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap())
            .unwrap()
            .as_slice::<i64>()
            .unwrap(),
        &[-1]
    );
    assert!(conj(&Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap()).is_err());
    assert_eq!(
        abs(&Tensor::from_vec_col_major(vec![1], vec![-1_i64]).unwrap())
            .unwrap()
            .as_slice::<i64>()
            .unwrap(),
        &[1]
    );
    assert_eq!(
        sign(&Tensor::from_vec_col_major(vec![1], vec![-1_i64]).unwrap())
            .unwrap()
            .as_slice::<i64>()
            .unwrap(),
        &[-1]
    );

    let a = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex64::new(3.0, 4.0), Complex64::new(1.0, 0.0)],
        )
        .unwrap(),
    );
    let b = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2],
            vec![Complex64::new(0.0, 2.0), Complex64::new(5.0, 0.0)],
        )
        .unwrap(),
    );
    assert!(matches!(
        maximum(&a, &b),
        Err(crate::Error::Unsupported {
            op: "maximum",
            message,
        }) if message.contains("total order")
    ));
    assert!(matches!(
        minimum(&a, &b),
        Err(crate::Error::Unsupported {
            op: "minimum",
            message,
        }) if message.contains("total order")
    ));
    assert!(matches!(
        compare(&a, &b, &CompareDir::Ge),
        Err(crate::Error::Unsupported {
            op: "compare",
            message,
        }) if message.contains("total order")
    ));
    let pred = Tensor::from_typed::<bool>(
        TypedTensor::from_vec_col_major(vec![2], vec![true, true]).unwrap(),
    );
    assert_c64_close(
        get_c64(&select(&pred, &a, &b).unwrap(), &[1]),
        Complex64::new(1.0, 0.0),
    );
    assert!(matches!(
        clamp(&a, &b, &a),
        Err(crate::Error::Unsupported {
            op: "clamp",
            message,
        }) if message.contains("total order")
    ));
}

#[test]
fn test_pool_backed_analytic_public_paths_cover_supported_dtypes() {
    let real = Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 4.0]).unwrap();
    assert_f64_close(
        crate::analytic::exp(&real)
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[0],
        1.0,
    );
    assert_f64_close(
        crate::analytic::sqrt(&real)
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[1],
        2.0,
    );
    assert_f64_close(
        crate::analytic::rsqrt(&real)
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[1],
        0.5,
    );
    assert_f64_close(
        crate::analytic::log1p(&real)
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[0],
        0.0,
    );
    assert_f64_close(
        crate::analytic::expm1(&real)
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[0],
        0.0,
    );

    let complex = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(vec![1], vec![Complex64::new(1.0, 0.0)]).unwrap(),
    );
    assert_c64_close(
        crate::analytic::log(&complex)
            .unwrap()
            .as_slice::<Complex64>()
            .unwrap()[0],
        Complex64::new(0.0, 0.0),
    );
    assert!(crate::analytic::sin(&complex).is_ok());
    assert!(crate::analytic::cos(&complex).is_ok());
    assert!(crate::analytic::tanh(&complex).is_ok());

    let base = Tensor::from_vec_col_major(vec![2], vec![2.0_f32, 3.0]).unwrap();
    let exponent = Tensor::from_vec_col_major(vec![2], vec![3.0_f32, 2.0]).unwrap();
    assert_eq!(
        crate::analytic::pow(&base, &exponent)
            .unwrap()
            .as_slice::<f32>()
            .unwrap(),
        &[8.0, 9.0]
    );
    let int_tensor = Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap();
    assert!(matches!(
        crate::analytic::exp(&int_tensor),
        Err(crate::Error::UnsupportedDType {
            op: "exp",
            dtype: DType::I64,
            message,
        }) if message == "CPU backend does not support this operation for I64; supported dtypes: F32/F64/C32/C64; convert to F64 before this operation"
    ));
    assert!(matches!(
        crate::analytic::exp_read_with_pool(
            &mut crate::buffer_pool::BufferPool::new(),
            TensorRead::from_tensor(&int_tensor),
            Exec::serial(),
        ),
        Err(crate::Error::UnsupportedDType {
            op: "exp",
            dtype: DType::I64,
            message,
        }) if message == "CPU backend does not support this operation for I64; supported dtypes: F32/F64/C32/C64; convert to F64 before this operation"
    ));
    assert!(crate::analytic::pow(&real, &base).is_err());
}

#[test]
fn contraction_unsupported_dtype_message_lists_recovery() {
    assert_eq!(
        crate::cpu_contraction_unsupported_dtype_message(DType::I64),
        "CPU contraction providers support F32/F64/C32/C64; convert I64 to F64 before contraction"
    );
    assert_eq!(
        crate::cpu_contraction_unsupported_dtype_message(DType::Bool),
        "CPU contraction providers support F32/F64/C32/C64"
    );
}

#[test]
fn test_pool_backed_structural_public_paths_cover_dispatch_and_helpers() {
    let matrix = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let transposed = transpose(&matrix, &[1, 0]).unwrap();
    assert_eq!(transposed.shape(), &[2, 2]);
    assert_eq!(transposed.as_slice::<f64>().unwrap(), &[1.0, 3.0, 2.0, 4.0]);

    let typed = TypedTensor::from_vec_col_major(vec![2, 2], vec![1_i64, 2, 3, 4]).unwrap();
    let typed_t = crate::structural::typed_transpose(&typed, &[1, 0]).unwrap();
    assert_eq!(typed_t.host_data().unwrap(), &[1, 3, 2, 4]);

    let row = TypedTensor::from_vec_col_major(vec![1, 2], vec![5.0_f32, 6.0]).unwrap();
    let typed_b = crate::structural::typed_broadcast_in_dim(&row, &[2, 2], &[0, 1]).unwrap();
    assert_eq!(typed_b.host_data().unwrap(), &[5.0, 5.0, 6.0, 6.0]);

    let scalar = Tensor::from_vec_col_major(vec![], vec![7.0_f64]).unwrap();
    let broadcasted = broadcast_in_dim(&scalar, &[2, 2], &[]).unwrap();
    assert_eq!(
        broadcasted.as_slice::<f64>().unwrap(),
        &[7.0, 7.0, 7.0, 7.0]
    );

    let mut backend = crate::CpuEngine::serial();
    let i64_matrix = Tensor::from_vec_col_major(vec![2, 2], vec![1_i64, 2, 3, 4]).unwrap();
    let as_c64 = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&i64_matrix), DType::C64)
    })
    .unwrap()
    .unwrap();
    assert_eq!(as_c64.dtype(), DType::C64);
    let as_f32 = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&as_c64), DType::F32)
    })
    .unwrap()
    .unwrap();
    assert_eq!(as_f32.dtype(), DType::F32);
    let as_c32 = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&matrix), DType::C32)
    })
    .unwrap()
    .unwrap();
    assert_eq!(as_c32.dtype(), DType::C32);
    let as_i64 = crate::test_support::on_engine(&mut backend, |__s| {
        __s.cast_read(TensorRead::from_tensor(&as_c32), DType::I64)
    })
    .unwrap()
    .unwrap();
    assert_eq!(as_i64.as_slice::<i64>().unwrap(), &[1, 2, 3, 4]);

    let diag = extract_diagonal(&matrix, 0, 1).unwrap();
    assert_eq!(diag.as_slice::<f64>().unwrap(), &[1.0, 4.0]);
    let embedded = embed_diagonal(&diag, 0, 1).unwrap();
    assert_eq!(embedded.shape(), &[2, 2]);
    assert_eq!(embedded.as_slice::<f64>().unwrap(), &[1.0, 0.0, 0.0, 4.0]);

    let typed_diag = crate::structural::typed_extract_diagonal(
        &TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap(),
        0,
        1,
    )
    .unwrap();
    assert_eq!(typed_diag.host_data().unwrap(), &[1.0, 4.0]);
    let typed_embedded = crate::structural::typed_embed_diagonal(&typed_diag, 0, 1).unwrap();
    assert_eq!(typed_embedded.host_data().unwrap(), &[1.0, 0.0, 0.0, 4.0]);

    let lower = tril(&matrix, 0).unwrap();
    assert_eq!(lower.as_slice::<f64>().unwrap(), &[1.0, 2.0, 0.0, 4.0]);
    let upper = triu(&matrix, 0).unwrap();
    assert_eq!(upper.as_slice::<f64>().unwrap(), &[1.0, 0.0, 3.0, 4.0]);
    let typed_lower = crate::structural::typed_tril(
        &TypedTensor::from_vec_col_major(vec![2, 2], vec![1_i64, 2, 3, 4]).unwrap(),
        0,
    )
    .unwrap();
    assert_eq!(typed_lower.host_data().unwrap(), &[1, 2, 0, 4]);
    let typed_upper = crate::structural::typed_triu(
        &TypedTensor::from_vec_col_major(vec![2, 2], vec![1_i64, 2, 3, 4]).unwrap(),
        0,
    )
    .unwrap();
    assert_eq!(typed_upper.host_data().unwrap(), &[1, 0, 3, 4]);
    assert!(crate::structural::typed_tril(
        &TypedTensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap(),
        0
    )
    .is_err());

    let c32_matrix = Tensor::from_typed::<tenferro_tensor::Complex32>(
        TypedTensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex32::new(1.0, 0.0),
                Complex32::new(2.0, 0.0),
                Complex32::new(3.0, 0.0),
                Complex32::new(4.0, 0.0),
            ],
        )
        .unwrap(),
    );
    assert_eq!(transpose(&c32_matrix, &[1, 0]).unwrap().dtype(), DType::C32);
    assert_eq!(tril(&c32_matrix, 0).unwrap().dtype(), DType::C32);
}

fn assert_f64_slice_eq(tensor: &Tensor, expected: &[f64]) {
    assert_eq!(tensor.as_slice::<f64>().unwrap(), expected);
}

fn exercise_read_delegate_ops<B>(backend: &mut B)
where
    B: TensorElementwise + TensorAnalytic + TensorStructural + TensorDot + ?Sized,
{
    let lhs = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 4.0]).unwrap();
    let rhs = Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 8.0]).unwrap();
    let pred = Tensor::from_typed::<bool>(
        TypedTensor::from_vec_col_major(vec![2], vec![true, false]).unwrap(),
    );
    let lower = Tensor::from_vec_col_major(vec![2], vec![1.5_f64, 3.0]).unwrap();
    let upper = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 6.0]).unwrap();
    let view = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 4.0]).unwrap();
    let matrix =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();

    assert_f64_slice_eq(
        &backend
            .mul_read(
                TensorRead::from_view(TensorView::F64(view.as_view())),
                TensorRead::from_tensor(&rhs),
            )
            .unwrap(),
        &[2.0, 32.0],
    );
    assert_f64_slice_eq(
        &backend
            .neg_read(TensorRead::from_view(TensorView::F64(view.as_view())))
            .unwrap(),
        &[-1.0, -4.0],
    );
    assert_f64_slice_eq(
        &backend
            .div_read(TensorRead::from_tensor(&rhs), TensorRead::from_tensor(&lhs))
            .unwrap(),
        &[2.0, 2.0],
    );
    assert_f64_slice_eq(
        &backend
            .abs_read(TensorRead::from_view(TensorView::F64(view.as_view())))
            .unwrap(),
        &[1.0, 4.0],
    );
    assert_f64_slice_eq(
        &backend.sign_read(TensorRead::from_tensor(&lhs)).unwrap(),
        &[1.0, 1.0],
    );
    assert_f64_slice_eq(
        &backend
            .maximum_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
            .unwrap(),
        &[2.0, 8.0],
    );
    assert_f64_slice_eq(
        &backend
            .minimum_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
            .unwrap(),
        &[1.0, 4.0],
    );
    assert_eq!(
        backend
            .compare_read(
                TensorRead::from_tensor(&lhs),
                TensorRead::from_tensor(&rhs),
                &CompareDir::Lt,
            )
            .unwrap()
            .as_slice::<bool>()
            .unwrap(),
        &[true, true]
    );
    assert_f64_slice_eq(
        &backend
            .select_read(
                TensorRead::from_tensor(&pred),
                TensorRead::from_tensor(&lhs),
                TensorRead::from_tensor(&rhs),
            )
            .unwrap(),
        &[1.0, 8.0],
    );
    assert_f64_slice_eq(
        &backend
            .clamp_read(
                TensorRead::from_tensor(&lhs),
                TensorRead::from_tensor(&lower),
                TensorRead::from_tensor(&upper),
            )
            .unwrap(),
        &[1.5, 4.0],
    );

    assert_f64_close(
        backend
            .exp_read(TensorRead::from_tensor(&lhs))
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[0],
        1.0_f64.exp(),
    );
    assert_f64_slice_eq(
        &backend.log_read(TensorRead::from_tensor(&lhs)).unwrap(),
        &[0.0, 4.0_f64.ln()],
    );
    assert_eq!(
        backend
            .sin_read(TensorRead::from_tensor(&lhs))
            .unwrap()
            .shape(),
        &[2]
    );
    assert_eq!(
        backend
            .cos_read(TensorRead::from_tensor(&lhs))
            .unwrap()
            .shape(),
        &[2]
    );
    assert_eq!(
        backend
            .tanh_read(TensorRead::from_tensor(&lhs))
            .unwrap()
            .shape(),
        &[2]
    );
    assert_f64_slice_eq(
        &backend.sqrt_read(TensorRead::from_tensor(&lhs)).unwrap(),
        &[1.0, 2.0],
    );
    assert_f64_slice_eq(
        &backend.rsqrt_read(TensorRead::from_tensor(&lhs)).unwrap(),
        &[1.0, 0.5],
    );
    assert_f64_slice_eq(
        &backend
            .pow_read(TensorRead::from_tensor(&lhs), TensorRead::from_tensor(&rhs))
            .unwrap(),
        &[1.0, 65536.0],
    );
    assert_eq!(
        backend
            .expm1_read(TensorRead::from_tensor(&lhs))
            .unwrap()
            .shape(),
        &[2]
    );
    assert_eq!(
        backend
            .log1p_read(TensorRead::from_tensor(&lhs))
            .unwrap()
            .shape(),
        &[2]
    );

    assert_f64_slice_eq(
        &backend
            .reshape_read(
                TensorRead::from_view(TensorView::F64(matrix.as_view())),
                &[4],
            )
            .unwrap(),
        &[1.0, 2.0, 3.0, 4.0],
    );
    assert_f64_slice_eq(
        &backend
            .broadcast_in_dim_read(
                TensorRead::from_view(TensorView::F64(view.as_view())),
                &[2, 2],
                &[0],
            )
            .unwrap(),
        &[1.0, 4.0, 1.0, 4.0],
    );

    let cfg = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    let rhs_matrix = Tensor::from_vec_col_major(vec![2, 2], vec![5.0_f64, 6.0, 7.0, 8.0]).unwrap();
    assert_eq!(
        backend
            .dot_general_read(
                TensorRead::from_view(TensorView::F64(matrix.as_view())),
                TensorRead::from_tensor(&rhs_matrix),
                &cfg,
            )
            .unwrap()
            .shape(),
        &[2, 2]
    );
}

#[test]
fn session_read_delegates_cover_non_add_ops() {
    let mut backend = crate::CpuEngine::serial();
    crate::test_support::on_engine(&mut backend, |exec| exercise_read_delegate_ops(exec)).unwrap();
}

#[test]
fn activation_read_refuses_dtypes_other_than_real_floats() {
    use tenferro_tensor::ActivationOp;

    let complex =
        Tensor::from_vec_col_major(vec![1], vec![num_complex::Complex64::new(1.0, 2.0)]).unwrap();
    let integer = Tensor::from_vec_col_major(vec![1], vec![3_i32]).unwrap();
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    for input in [&complex, &integer] {
        let refused = crate::test_support::on_engine(&mut backend, |session| {
            session.activation_read(ActivationOp::Sigmoid, TensorRead::from_tensor(input))
        })
        .unwrap()
        .unwrap_err();
        assert!(
            matches!(refused, tenferro_tensor::Error::UnsupportedDType { .. }),
            "{:?} must be refused: {refused:?}",
            input.dtype()
        );
    }
}

#[test]
fn softmax_read_matches_a_scalar_oracle() {
    let xs: Vec<f32> = (0..12).map(|i| i as f32 * 0.75 - 4.0).collect();
    let input = Tensor::from_vec_col_major(vec![4, 3], xs.clone()).unwrap();
    let mut backend = crate::test_support::cpu_engine(2).unwrap();
    let out = crate::test_support::on_engine(&mut backend, |session| {
        session.softmax_read(TensorRead::from_tensor(&input), 0)
    })
    .unwrap()
    .unwrap()
    .expect("axis 0 has a fused kernel");
    let got = out.as_slice::<f32>().unwrap();
    for j in 0..3 {
        let column: Vec<f64> = (0..4).map(|i| xs[i + j * 4] as f64).collect();
        let max = column.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let denominator: f64 = column.iter().map(|value| (value - max).exp()).sum();
        for (i, &value) in column.iter().enumerate() {
            let expected = (value - max).exp() / denominator;
            assert!(
                (got[i + j * 4] as f64 - expected).abs() < 1e-6,
                "column {j} row {i}: got {}, expected {expected}",
                got[i + j * 4]
            );
        }
    }
}

#[test]
fn softmax_read_preserves_masked_and_nan_semantics() {
    let masked =
        Tensor::from_vec_col_major(vec![2], vec![f64::NEG_INFINITY, f64::NEG_INFINITY]).unwrap();
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    let out = crate::test_support::on_engine(&mut backend, |session| {
        session.softmax_read(TensorRead::from_tensor(&masked), 0)
    })
    .unwrap()
    .unwrap()
    .expect("f64 has a fused kernel");
    assert_eq!(out.as_slice::<f64>().unwrap(), &[0.0, 0.0]);

    let nan = Tensor::from_vec_col_major(vec![2], vec![f64::NAN, 1.0]).unwrap();
    let out = crate::test_support::on_engine(&mut backend, |session| {
        session.softmax_read(TensorRead::from_tensor(&nan), 0)
    })
    .unwrap()
    .unwrap()
    .expect("f64 has a fused kernel");
    assert!(out.as_slice::<f64>().unwrap().iter().all(|v| v.is_nan()));
}

#[test]
fn softmax_read_declines_other_axes_and_dtypes() {
    let input = Tensor::from_vec_col_major(vec![2, 2], vec![1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let mut backend = crate::test_support::cpu_engine(1).unwrap();
    let out = crate::test_support::on_engine(&mut backend, |session| {
        session.softmax_read(TensorRead::from_tensor(&input), 1)
    })
    .unwrap()
    .unwrap();
    assert!(out.is_none(), "axis 1 falls back to the composite");

    let integer = Tensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap();
    let out = crate::test_support::on_engine(&mut backend, |session| {
        session.softmax_read(TensorRead::from_tensor(&integer), 0)
    })
    .unwrap()
    .unwrap();
    assert!(out.is_none(), "integers fall back to the composite");
}
