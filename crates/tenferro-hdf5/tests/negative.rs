//! Refusals: nothing is transferred, compacted, converted or overwritten silently.

use hdf5_rt::types::VarLenUnicode;
use hdf5_rt::{Dataset, Group};
use tenferro_hdf5::hdf5;
use tenferro_hdf5::{
    read_info, read_tensor, read_typed, write_tensor, write_typed, Error, ReadOptions,
    SchemaViolation,
};
use tenferro_tensor::{
    BackendStorageHandle, DynRank, Dynamic, ErasedHostTensor, Gpu, Host, Placement, Rank,
    StorageBuffer, Tensor, TypedTensor, TypedTensorView,
};

fn fixture() -> (tempfile::TempDir, hdf5::File, hdf5::Group) {
    let dir = tempfile::tempdir().unwrap();
    let file = hdf5::File::create(dir.path().join("tensors.h5")).unwrap();
    let group = file.create_group("tensors").unwrap();
    (dir, file, group)
}

fn f64_tensor(shape: Vec<usize>, len: usize) -> TypedTensor<f64, DynRank, Host> {
    TypedTensor::from_host_vec_col_major(shape, vec![1.5; len]).unwrap()
}

fn write_text(dataset: &Dataset, name: &'static str, value: &str) {
    let attr = dataset
        .new_attr::<VarLenUnicode>()
        .shape(())
        .create(name)
        .unwrap();
    let value: VarLenUnicode = value.parse().unwrap();
    attr.write_scalar(&value).unwrap();
}

/// A tenferro-shaped dataset whose attributes the caller can corrupt.
fn fake_dataset(
    group: &Group,
    name: &str,
    type_name: &str,
    dtype_name: &str,
    version: i64,
) -> Dataset {
    let dataset = group
        .new_dataset::<f64>()
        .shape(vec![2_usize])
        .create(name)
        .unwrap();
    write_text(&dataset, "type", type_name);
    let version_attr = dataset
        .new_attr::<i64>()
        .shape(())
        .create("version")
        .unwrap();
    version_attr.write_scalar(&version).unwrap();
    write_text(&dataset, "dtype", dtype_name);
    dataset
}

#[test]
fn external_dtype_is_rejected() {
    let (_dir, _file, group) = fixture();
    let typed =
        TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![0.0; 2]).unwrap();
    let external = Tensor::external(ErasedHostTensor::new(typed));
    let error = write_tensor(&group, "a", &external).unwrap_err();
    assert!(matches!(error, Error::UnsupportedDType { .. }), "{error:?}");
    assert!(!group.link_exists("a"));
}

#[test]
fn backend_resident_tensor_is_rejected() {
    let (_dir, _file, group) = fixture();
    let handle = BackendStorageHandle::<f64>::new_with_len(1, 2);
    let device = TypedTensor::<f64, DynRank, Gpu>::from_backend_buffer_col_major(
        vec![2],
        StorageBuffer::Backend(Box::new(handle)),
        Placement::default(),
    )
    .unwrap();
    let converted: TypedTensor<f64, DynRank, Dynamic> = device.into_dynamic();
    let error = write_typed(&group, "a", converted.as_view()).unwrap_err();
    assert!(matches!(error, Error::NotHostResident { .. }), "{error:?}");
    assert!(!group.link_exists("a"));
}

#[test]
fn non_compact_view_is_rejected() {
    let (_dir, _file, group) = fixture();
    let storage: Vec<f64> = (0..6).map(f64::from).collect();
    let view: TypedTensorView<'_, f64, DynRank, Dynamic> =
        TypedTensorView::from_slice(vec![3, 2], vec![2, 1], 0, &storage).unwrap();
    let error = write_typed(&group, "a", view).unwrap_err();
    assert!(matches!(error, Error::NotCompact { .. }), "{error:?}");
    assert!(!group.link_exists("a"));
}

#[test]
fn rank_above_hdf5_limit_is_rejected() {
    let (_dir, _file, group) = fixture();
    let storage = [1.0_f64];
    let view: TypedTensorView<'_, f64, DynRank, Dynamic> =
        TypedTensorView::from_slice(vec![1; 33], vec![1; 33], 0, &storage).unwrap();
    let error = write_typed(&group, "a", view).unwrap_err();
    assert!(
        matches!(error, Error::RankTooLarge { rank: 33 }),
        "{error:?}"
    );
}

#[test]
fn existing_link_is_not_overwritten() {
    let (_dir, _file, group) = fixture();
    let tensor = f64_tensor(vec![2], 2);
    write_typed(&group, "a", tensor.as_view()).unwrap();
    let error = write_typed(&group, "a", tensor.as_view()).unwrap_err();
    assert!(matches!(error, Error::AlreadyExists { .. }), "{error:?}");

    group.unlink("a").unwrap();
    write_typed(&group, "a", tensor.as_view()).unwrap();
    let back: TypedTensor<f64, DynRank, Host> = read_typed(&group, "a").unwrap();
    assert_eq!(back.as_slice(), tensor.as_slice());
}

#[test]
fn invalid_names_are_rejected() {
    let (_dir, _file, group) = fixture();
    let tensor = f64_tensor(vec![2], 2);
    for name in ["", ".", "..", "nested/a"] {
        let error = write_typed(&group, name, tensor.as_view()).unwrap_err();
        assert!(matches!(error, Error::InvalidName { .. }), "{name:?}");
    }
}

#[test]
fn typed_dtype_mismatch_is_rejected() {
    let (_dir, _file, group) = fixture();
    let tensor = f64_tensor(vec![2], 2);
    write_typed(&group, "a", tensor.as_view()).unwrap();
    let error = read_typed::<i64, DynRank>(&group, "a").unwrap_err();
    assert!(
        matches!(
            error,
            Error::DTypeMismatch {
                expected: tenferro_tensor::DType::I64,
                found: tenferro_tensor::DType::F64
            }
        ),
        "{error:?}"
    );
}

#[test]
fn static_rank_mismatch_is_rejected() {
    let (_dir, _file, group) = fixture();
    let tensor = f64_tensor(vec![2, 3], 6);
    write_typed(&group, "a", tensor.as_view()).unwrap();
    let error = read_typed::<f64, Rank<3>>(&group, "a").unwrap_err();
    assert!(
        matches!(
            error,
            Error::RankMismatch {
                expected: 3,
                found: 2
            }
        ),
        "{error:?}"
    );
}

#[test]
fn missing_and_wrong_attributes_are_rejected() {
    let (_dir, _file, group) = fixture();

    let plain = group
        .new_dataset::<f64>()
        .shape(vec![2_usize])
        .create("plain")
        .unwrap();
    let error = read_info(&group, "plain").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::MissingAttribute("type"),
                ..
            }
        ),
        "{error:?}"
    );
    drop(plain);

    fake_dataset(&group, "foreign", "idx_tensor.ITensor", "f64", 1);
    let error = read_info(&group, "foreign").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::NotTenferroTensor { .. },
                ..
            }
        ),
        "{error:?}"
    );

    fake_dataset(&group, "unknown", "tenferro.Tensor", "f128", 1);
    let error = read_info(&group, "unknown").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::UnknownDTypeName(_),
                ..
            }
        ),
        "{error:?}"
    );

    fake_dataset(&group, "future", "tenferro.Tensor", "f64", 2);
    let error = read_info(&group, "future").unwrap_err();
    assert!(
        matches!(error, Error::UnsupportedVersion { found: 2, .. }),
        "{error:?}"
    );
}

#[test]
fn attributes_with_a_null_dataspace_are_rejected() {
    let (_dir, _file, group) = fixture();
    // A null dataspace has rank zero too, so it must be refused before the
    // binding reads a scalar out of it.
    let null = |dataset: &Dataset, name: &'static str| {
        dataset
            .new_attr::<i64>()
            .shape(hdf5_rt::Extents::Null)
            .create(name)
            .unwrap();
    };

    let dataset = group
        .new_dataset::<f64>()
        .shape(vec![2_usize])
        .create("null_type")
        .unwrap();
    null(&dataset, "type");
    let error = read_info(&group, "null_type").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::AttributeNotScalar("type"),
                ..
            }
        ),
        "{error:?}"
    );

    let dataset = group
        .new_dataset::<f64>()
        .shape(vec![2_usize])
        .create("null_version")
        .unwrap();
    write_text(&dataset, "type", "tenferro.Tensor");
    null(&dataset, "version");
    let error = read_info(&group, "null_version").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::AttributeNotScalar("version"),
                ..
            }
        ),
        "{error:?}"
    );

    let dataset = group
        .new_dataset::<f64>()
        .shape(vec![2_usize])
        .create("null_dtype")
        .unwrap();
    write_text(&dataset, "type", "tenferro.Tensor");
    let version = dataset
        .new_attr::<i64>()
        .shape(())
        .create("version")
        .unwrap();
    version.write_scalar(&1_i64).unwrap();
    null(&dataset, "dtype");
    let error = read_info(&group, "null_dtype").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::AttributeNotScalar("dtype"),
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn non_integer_version_attribute_is_rejected() {
    let (_dir, _file, group) = fixture();
    let dataset = group
        .new_dataset::<f64>()
        .shape(vec![2_usize])
        .create("float_version")
        .unwrap();
    write_text(&dataset, "type", "tenferro.Tensor");
    // 1.5 would convert to 1 without a datatype check.
    let version = dataset
        .new_attr::<f64>()
        .shape(())
        .create("version")
        .unwrap();
    version.write_scalar(&1.5_f64).unwrap();
    write_text(&dataset, "dtype", "f64");

    let error = read_info(&group, "float_version").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::AttributeNotInteger {
                    name: "version",
                    ..
                },
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn datatype_disagreeing_with_dtype_attribute_is_rejected() {
    let (_dir, _file, group) = fixture();
    // f64 datatype, but the schema claims f32.
    fake_dataset(&group, "a", "tenferro.Tensor", "f32", 1);
    let error = read_info(&group, "a").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::DatatypeMismatch { .. },
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn null_dataspace_is_rejected() {
    let (_dir, _file, group) = fixture();
    let dataset = group
        .new_dataset::<f64>()
        .shape(hdf5_rt::Extents::Null)
        .create("a")
        .unwrap();
    write_text(&dataset, "type", "tenferro.Tensor");
    let version_attr = dataset
        .new_attr::<i64>()
        .shape(())
        .create("version")
        .unwrap();
    version_attr.write_scalar(&1_i64).unwrap();
    write_text(&dataset, "dtype", "f64");
    let error = read_info(&group, "a").unwrap_err();
    assert!(
        matches!(
            error,
            Error::Schema {
                violation: SchemaViolation::NullDataspace,
                ..
            }
        ),
        "{error:?}"
    );
}

#[test]
fn overflowing_shape_is_rejected_before_allocation() {
    let (_dir, _file, group) = fixture();
    // 2^60 elements fit `usize`, 8 bytes each do not fit `isize`.
    let dataset = group
        .new_dataset::<f64>()
        .shape(vec![1_usize << 40, 1_usize << 20])
        .create("a")
        .unwrap();
    write_text(&dataset, "type", "tenferro.Tensor");
    let version_attr = dataset
        .new_attr::<i64>()
        .shape(())
        .create("version")
        .unwrap();
    version_attr.write_scalar(&1_i64).unwrap();
    write_text(&dataset, "dtype", "f64");
    let error = read_typed::<f64, DynRank>(&group, "a").unwrap_err();
    assert!(matches!(error, Error::ShapeOverflow { .. }), "{error:?}");
    let error = read_tensor(&group, "a").unwrap_err();
    assert!(matches!(error, Error::ShapeOverflow { .. }), "{error:?}");
}

#[test]
fn write_into_a_read_only_file_leaves_no_link() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tensors.h5");
    {
        let file = hdf5::File::create(&path).unwrap();
        file.create_group("tensors").unwrap();
    }
    let reopened = hdf5::File::open(&path).unwrap();
    assert!(reopened.is_read_only());
    let readonly = reopened.group("tensors").unwrap();
    let tensor = f64_tensor(vec![2], 2);
    let error = write_typed(&readonly, "a", tensor.as_view()).unwrap_err();
    assert!(matches!(error, Error::Hdf5 { .. }), "{error:?}");
    assert!(!readonly.link_exists("a"));
}

#[test]
fn element_limit_applies_to_dtype_erased_reads() {
    let (_dir, _file, group) = fixture();
    let tensor = Tensor::from_vec_col_major(vec![4], vec![1.0_f64; 4]).unwrap();
    write_tensor(&group, "a", &tensor).unwrap();
    let error =
        tenferro_hdf5::read_tensor_with(&group, "a", &ReadOptions::default().max_elements(3))
            .unwrap_err();
    assert!(
        matches!(
            error,
            Error::ElementLimit {
                elements: 4,
                limit: 3
            }
        ),
        "{error:?}"
    );
}

#[test]
fn missing_dataset_reports_the_hdf5_error() {
    let (_dir, _file, group) = fixture();
    let error = read_info(&group, "absent").unwrap_err();
    assert!(matches!(error, Error::Hdf5 { .. }), "{error:?}");
}

mod hyperslab {
    use super::*;
    use tenferro_hdf5::{
        create_dataset, create_dataset_dtype, read_hyperslab, read_hyperslab_into,
        read_hyperslab_tensor, write_hyperslab, write_hyperslab_tensor, CreateOptions,
    };
    use tenferro_tensor::{DType, TypedTensorViewMut};

    const BEFORE: [f64; 6] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5];

    /// A 3 x 2 f64 dataset holding `BEFORE`, created through `create_dataset`.
    fn seeded(group: &Group) {
        create_dataset::<f64>(group, "a", &[3, 2], &CreateOptions::default()).unwrap();
        let whole =
            TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![3, 2], BEFORE.to_vec())
                .unwrap();
        write_hyperslab(group, "a", &[0, 0], whole.as_view()).unwrap();
    }

    fn assert_unchanged(group: &Group) {
        let whole: TypedTensor<f64, DynRank, Host> = read_typed(group, "a").unwrap();
        assert_eq!(whole.as_slice(), &BEFORE);
    }

    fn write_box(group: &Group, offset: &[usize], shape: Vec<usize>) -> Error {
        let len = shape.iter().product();
        write_hyperslab(group, "a", offset, f64_tensor(shape, len).as_view()).unwrap_err()
    }

    #[test]
    fn out_of_range_and_overflowing_boxes_are_rejected() {
        let (_dir, _file, group) = fixture();
        seeded(&group);
        for (offset, shape) in [
            (vec![2, 0], vec![2, 1]),
            (vec![0, 2], vec![1, 1]),
            (vec![3, 0], vec![1, 1]),
            (vec![usize::MAX, 0], vec![1, 1]),
        ] {
            let error = write_box(&group, &offset, shape.clone());
            assert!(
                matches!(&error, Error::HyperslabOutOfBounds { offset: o, count, shape: s }
                    if *o == offset && *count == shape && *s == vec![3, 2]),
                "{error:?}"
            );
            let error = read_hyperslab::<f64, DynRank>(
                &group,
                "a",
                &offset,
                &shape,
                &ReadOptions::default(),
            )
            .unwrap_err();
            assert!(
                matches!(error, Error::HyperslabOutOfBounds { .. }),
                "{error:?}"
            );
        }
        // `usize::MAX` in the count overflows `offset + count`.
        let error = read_hyperslab_tensor(
            &group,
            "a",
            &[1, 0],
            &[usize::MAX, 1],
            &ReadOptions::default(),
        )
        .unwrap_err();
        assert!(
            matches!(error, Error::HyperslabOutOfBounds { .. }),
            "{error:?}"
        );
        assert_unchanged(&group);
    }

    #[test]
    fn rank_mismatches_are_rejected() {
        let (_dir, _file, group) = fixture();
        seeded(&group);
        let error = write_box(&group, &[0], vec![1, 1]);
        assert!(
            matches!(
                error,
                Error::HyperslabRankMismatch {
                    expected: 2,
                    actual: 1
                }
            ),
            "{error:?}"
        );
        let error = write_box(&group, &[0, 0], vec![1, 1, 1]);
        assert!(
            matches!(
                error,
                Error::HyperslabRankMismatch {
                    expected: 2,
                    actual: 3
                }
            ),
            "{error:?}"
        );
        let error =
            read_hyperslab::<f64, DynRank>(&group, "a", &[0, 0], &[1], &ReadOptions::default())
                .unwrap_err();
        assert!(
            matches!(error, Error::HyperslabRankMismatch { actual: 1, .. }),
            "{error:?}"
        );
        assert_unchanged(&group);
    }

    #[test]
    fn read_into_refuses_out_of_range_and_rank_mismatched_boxes() {
        let (_dir, _file, group) = fixture();
        seeded(&group);
        let mut storage = [-1.0_f64; 4];
        let mut destination = TypedTensorViewMut::from_col_major(&[2, 2], &mut storage).unwrap();
        for offset in [vec![2, 0], vec![0, 1], vec![usize::MAX, 0]] {
            let error = read_hyperslab_into(&group, "a", &offset, &mut destination).unwrap_err();
            assert!(
                matches!(&error, Error::HyperslabOutOfBounds { offset: o, count, shape }
                    if *o == offset && *count == vec![2, 2] && *shape == vec![3, 2]),
                "{error:?}"
            );
        }
        let error = read_hyperslab_into(&group, "a", &[0], &mut destination).unwrap_err();
        assert!(
            matches!(
                error,
                Error::HyperslabRankMismatch {
                    expected: 2,
                    actual: 1
                }
            ),
            "{error:?}"
        );
        let mut storage3 = [-1.0_f64; 1];
        let mut rank3 = TypedTensorViewMut::from_col_major(&[1, 1, 1], &mut storage3).unwrap();
        let error = read_hyperslab_into(&group, "a", &[0, 0], &mut rank3).unwrap_err();
        assert!(
            matches!(
                error,
                Error::HyperslabRankMismatch {
                    expected: 2,
                    actual: 3
                }
            ),
            "{error:?}"
        );
        assert_eq!(storage, [-1.0; 4], "a rejected read wrote the destination");
        assert_eq!(storage3, [-1.0; 1], "a rejected read wrote the destination");
    }

    #[test]
    fn rank_zero_boxes_take_an_empty_offset_only() {
        let (_dir, _file, group) = fixture();
        create_dataset::<f64>(&group, "s", &[], &CreateOptions::default()).unwrap();
        let scalar =
            TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![], vec![7.5]).unwrap();
        write_hyperslab(&group, "s", &[], scalar.as_view()).unwrap();

        let mut storage = [0.0_f64; 1];
        let mut destination = TypedTensorViewMut::from_col_major(&[], &mut storage).unwrap();
        read_hyperslab_into(&group, "s", &[], &mut destination).unwrap();
        assert_eq!(storage, [7.5]);

        let mut storage = [0.0_f64; 1];
        let mut destination = TypedTensorViewMut::from_col_major(&[], &mut storage).unwrap();
        let error = read_hyperslab_into(&group, "s", &[0], &mut destination).unwrap_err();
        assert!(
            matches!(
                error,
                Error::HyperslabRankMismatch {
                    expected: 0,
                    actual: 1
                }
            ),
            "{error:?}"
        );
        assert_eq!(storage, [0.0]);
        let error = write_hyperslab(&group, "s", &[0], scalar.as_view()).unwrap_err();
        assert!(
            matches!(error, Error::HyperslabRankMismatch { expected: 0, .. }),
            "{error:?}"
        );
    }

    #[test]
    fn empty_boxes_may_touch_the_edge_but_not_pass_it() {
        let (_dir, _file, group) = fixture();
        seeded(&group);
        // Inside: an empty box whose offset equals the extent, and one with a
        // zero count in only one axis.
        for (offset, count) in [(vec![3, 0], vec![0, 0]), (vec![0, 2], vec![1, 0])] {
            write_hyperslab(&group, "a", &offset, f64_tensor(count.clone(), 0).as_view()).unwrap();
            let read: TypedTensor<f64, DynRank, Host> =
                read_hyperslab(&group, "a", &offset, &count, &ReadOptions::default()).unwrap();
            assert_eq!(read.shape(), count.as_slice());
            let mut storage: [f64; 0] = [];
            let mut destination = TypedTensorViewMut::from_col_major(&count, &mut storage).unwrap();
            read_hyperslab_into(&group, "a", &offset, &mut destination).unwrap();
        }
        // Past the edge: still refused although nothing would be transferred.
        for (offset, count) in [(vec![4, 0], vec![0, 0]), (vec![0, 3], vec![1, 0])] {
            let error = write_box(&group, &offset, count.clone());
            assert!(
                matches!(&error, Error::HyperslabOutOfBounds { offset: o, .. } if *o == offset),
                "{error:?}"
            );
            let error = read_hyperslab::<f64, DynRank>(
                &group,
                "a",
                &offset,
                &count,
                &ReadOptions::default(),
            )
            .unwrap_err();
            assert!(
                matches!(error, Error::HyperslabOutOfBounds { .. }),
                "{error:?}"
            );
            let mut storage: [f64; 0] = [];
            let mut destination = TypedTensorViewMut::from_col_major(&count, &mut storage).unwrap();
            let error = read_hyperslab_into(&group, "a", &offset, &mut destination).unwrap_err();
            assert!(
                matches!(error, Error::HyperslabOutOfBounds { .. }),
                "{error:?}"
            );
        }
        assert_unchanged(&group);
    }

    /// An HDF5 failure part-way through a `bool` read must not leave the bytes of
    /// the chunks read before it in the caller's storage: the whole region is
    /// reset to `false`, as for a rejected byte.
    #[test]
    fn a_bool_read_failing_part_way_resets_the_destination() {
        use std::io::{Seek, SeekFrom, Write};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tensors.h5");
        let addr = {
            let file = hdf5::File::create(&path).unwrap();
            let group = file.create_group("tensors").unwrap();
            let options = CreateOptions::default().chunk(vec![4]).deflate(6);
            let dataset = create_dataset::<bool>(&group, "b", &[8], &options).unwrap();
            let ones =
                TypedTensor::<bool, DynRank, Host>::from_host_vec_col_major(vec![8], vec![true; 8])
                    .unwrap();
            write_hyperslab(&group, "b", &[0], ones.as_view()).unwrap();
            let chunks = dataset.num_chunks().unwrap();
            let last = (0..chunks)
                .map(|index| dataset.chunk_info(index).unwrap())
                .find(|info| info.offset == [4])
                .unwrap();
            (last.addr, last.size)
        };
        // Overwrite the compressed second chunk, so inflating it fails after
        // the first chunk has already been delivered.
        let mut raw = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        raw.seek(SeekFrom::Start(addr.0)).unwrap();
        raw.write_all(&vec![0xFF; addr.1 as usize]).unwrap();
        drop(raw);

        let file = hdf5::File::open(&path).unwrap();
        let group = file.group("tensors").unwrap();
        let mut storage = [false; 8];
        let mut destination = TypedTensorViewMut::from_col_major(&[8], &mut storage).unwrap();
        let error = read_hyperslab_into(&group, "b", &[0], &mut destination).unwrap_err();
        assert!(matches!(error, Error::Hdf5 { .. }), "{error:?}");
        assert_eq!(storage, [false; 8], "bytes of the failed read survived");
    }

    #[test]
    fn dtype_mismatches_are_rejected() {
        let (_dir, _file, group) = fixture();
        seeded(&group);
        let ints = TypedTensor::<i64, DynRank, Host>::from_host_vec_col_major(vec![1, 1], vec![9])
            .unwrap();
        let error = write_hyperslab(&group, "a", &[0, 0], ints.as_view()).unwrap_err();
        assert!(
            matches!(
                error,
                Error::DTypeMismatch {
                    expected: DType::I64,
                    found: DType::F64
                }
            ),
            "{error:?}"
        );
        let erased = Tensor::from_vec_col_major(vec![1, 1], vec![9_i32]).unwrap();
        let error = write_hyperslab_tensor(&group, "a", &[0, 0], &erased).unwrap_err();
        assert!(matches!(error, Error::DTypeMismatch { .. }), "{error:?}");
        let error =
            read_hyperslab::<f32, DynRank>(&group, "a", &[0, 0], &[1, 1], &ReadOptions::default())
                .unwrap_err();
        assert!(matches!(error, Error::DTypeMismatch { .. }), "{error:?}");
        let mut storage = [0_i64; 1];
        let mut destination = TypedTensorViewMut::from_col_major(&[1, 1], &mut storage).unwrap();
        let error = read_hyperslab_into(&group, "a", &[0, 0], &mut destination).unwrap_err();
        assert!(matches!(error, Error::DTypeMismatch { .. }), "{error:?}");
        assert_unchanged(&group);
    }

    #[test]
    fn non_compact_source_and_destination_are_rejected() {
        let (_dir, _file, group) = fixture();
        seeded(&group);
        let storage: Vec<f64> = (0..6).map(f64::from).collect();
        let view: TypedTensorView<'_, f64, DynRank, Dynamic> =
            TypedTensorView::from_slice(vec![3, 2], vec![2, 1], 0, &storage).unwrap();
        let error = write_hyperslab(&group, "a", &[0, 0], view).unwrap_err();
        assert!(matches!(error, Error::NotCompact { .. }), "{error:?}");
        assert_unchanged(&group);

        let mut storage = [-1.0_f64; 6];
        let mut destination =
            TypedTensorViewMut::from_slice(vec![3, 2], vec![2, 1], 0, &mut storage).unwrap();
        let error = read_hyperslab_into(&group, "a", &[0, 0], &mut destination).unwrap_err();
        assert!(matches!(error, Error::NotCompact { .. }), "{error:?}");
        assert_eq!(storage, [-1.0; 6], "a rejected read wrote the destination");
    }

    #[test]
    fn backend_resident_source_and_destination_are_rejected() {
        let (_dir, _file, group) = fixture();
        seeded(&group);
        let device = || {
            let handle = BackendStorageHandle::<f64>::new_with_len(1, 2);
            TypedTensor::<f64, DynRank, Gpu>::from_backend_buffer_col_major(
                vec![2, 1],
                StorageBuffer::Backend(Box::new(handle)),
                Placement::default(),
            )
            .unwrap()
            .into_dynamic()
        };
        let source: TypedTensor<f64, DynRank, Dynamic> = device();
        let error = write_hyperslab(&group, "a", &[0, 0], source.as_view()).unwrap_err();
        assert!(matches!(error, Error::NotHostResident { .. }), "{error:?}");
        assert_unchanged(&group);

        let mut destination: TypedTensor<f64, DynRank, Dynamic> = device();
        let error =
            read_hyperslab_into(&group, "a", &[0, 0], &mut destination.as_view_mut()).unwrap_err();
        assert!(matches!(error, Error::NotHostResident { .. }), "{error:?}");
    }

    #[test]
    fn hyperslab_on_a_non_tenferro_dataset_is_rejected() {
        let (_dir, _file, group) = fixture();
        fake_dataset(&group, "a", "something.else", "f64", 1);
        let error = write_box(&group, &[0], vec![1]);
        assert!(
            matches!(
                error,
                Error::Schema {
                    violation: SchemaViolation::NotTenferroTensor { .. },
                    ..
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn create_dataset_refusals_leave_no_link() {
        let (_dir, _file, group) = fixture();
        seeded(&group);
        let error =
            create_dataset::<f64>(&group, "a", &[1], &CreateOptions::default()).unwrap_err();
        assert!(matches!(error, Error::AlreadyExists { .. }), "{error:?}");
        assert_unchanged(&group);

        let error =
            create_dataset::<f64>(&group, "x/y", &[1], &CreateOptions::default()).unwrap_err();
        assert!(matches!(error, Error::InvalidName { .. }), "{error:?}");

        let error =
            create_dataset::<f64>(&group, "b", &[1; 33], &CreateOptions::default()).unwrap_err();
        assert!(
            matches!(error, Error::RankTooLarge { rank: 33 }),
            "{error:?}"
        );

        let error = create_dataset::<f64>(&group, "b", &[usize::MAX, 2], &CreateOptions::default())
            .unwrap_err();
        assert!(matches!(error, Error::ShapeOverflow { .. }), "{error:?}");

        let typed =
            TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![0.0]).unwrap();
        let external = Tensor::external(ErasedHostTensor::new(typed)).dtype();
        let error = create_dataset_dtype(&group, "b", external, &[1], &CreateOptions::default())
            .unwrap_err();
        assert!(matches!(error, Error::UnsupportedDType { .. }), "{error:?}");

        // HDF5 refuses a chunk shape of another rank; nothing is left behind.
        let error = create_dataset::<f64>(
            &group,
            "b",
            &[4, 4],
            &CreateOptions::default().chunk(vec![2]),
        )
        .unwrap_err();
        assert!(matches!(error, Error::Hdf5 { .. }), "{error:?}");
        assert!(!group.link_exists("b"));
    }
}
