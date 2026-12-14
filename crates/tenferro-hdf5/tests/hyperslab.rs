//! Hyperslab round trips: datasets assembled from disjoint boxes, for every
//! supported dtype, ranks 0 to 3, partial last blocks and empty counts.

use num_complex::{Complex32, Complex64};
use tenferro_hdf5::hdf5;
use tenferro_hdf5::{
    create_dataset, create_dataset_dtype, read_hyperslab, read_hyperslab_into,
    read_hyperslab_tensor, read_info, read_typed, write_hyperslab, write_hyperslab_tensor,
    CreateOptions, Error, ReadOptions,
};
use tenferro_tensor::{DynRank, Host, Rank, Tensor, TensorScalar, TypedTensor};

fn fixture() -> (tempfile::TempDir, hdf5::File, hdf5::Group) {
    let dir = tempfile::tempdir().unwrap();
    let file = hdf5::File::create(dir.path().join("tensors.h5")).unwrap();
    let group = file.create_group("tensors").unwrap();
    (dir, file, group)
}

/// Column-major flat index of `index` in `shape`.
fn flat(shape: &[usize], index: &[usize]) -> usize {
    index
        .iter()
        .zip(shape)
        .rev()
        .fold(0, |acc, (&i, &extent)| acc * extent + i)
}

/// The column-major box `offset`/`count` of a column-major array of `shape`.
fn sub_box<T: Copy>(values: &[T], shape: &[usize], offset: &[usize], count: &[usize]) -> Vec<T> {
    let total: usize = count.iter().product();
    let mut index = vec![0; count.len()];
    let mut out = Vec::with_capacity(total);
    for _ in 0..total {
        let absolute: Vec<usize> = index.iter().zip(offset).map(|(i, o)| i + o).collect();
        out.push(values[flat(shape, &absolute)]);
        for (axis, slot) in index.iter_mut().enumerate() {
            *slot += 1;
            if *slot < count[axis] {
                break;
            }
            *slot = 0;
        }
    }
    out
}

/// Every box of a tiling of `shape` by `block` (the last block of an axis may be partial).
fn tiles(shape: &[usize], block: &[usize]) -> Vec<(Vec<usize>, Vec<usize>)> {
    let mut boxes = vec![(Vec::new(), Vec::new())];
    for (&extent, &step) in shape.iter().zip(block) {
        let mut next = Vec::new();
        for (offset, count) in &boxes {
            let mut start = 0;
            while start < extent {
                let len = step.min(extent - start);
                let mut offset = offset.clone();
                let mut count = count.clone();
                offset.push(start);
                count.push(len);
                next.push((offset, count));
                start += len;
            }
        }
        boxes = next;
    }
    boxes
}

fn assemble_and_read_back<T>(values: impl Fn(usize) -> Vec<T>)
where
    T: TensorScalar + hdf5::H5Type + PartialEq + core::fmt::Debug,
{
    // (shape, tiling block): ranks 1 to 3, every one with a partial last block.
    let cases: [(&[usize], &[usize]); 4] = [
        (&[7], &[3]),
        (&[5, 4], &[2, 3]),
        (&[3, 4, 2], &[2, 3, 2]),
        (&[4, 3], &[4, 3]),
    ];
    for (case, &(shape, block)) in cases.iter().enumerate() {
        let (_dir, _file, group) = fixture();
        let total: usize = shape.iter().product();
        let whole = values(total);
        // Alternate the typed and the dtype-erased entry points.
        if case % 2 == 0 {
            create_dataset::<T>(&group, "a", shape, &CreateOptions::default()).unwrap();
        } else {
            create_dataset_dtype(&group, "a", T::dtype(), shape, &CreateOptions::default())
                .unwrap();
        }
        let boxes = tiles(shape, block);
        for (index, (offset, count)) in boxes.iter().enumerate() {
            let part = TypedTensor::<T, DynRank, Host>::from_host_vec_col_major(
                count.clone(),
                sub_box(&whole, shape, offset, count),
            )
            .unwrap();
            if index % 2 == 0 {
                write_hyperslab(&group, "a", offset, part.as_view()).unwrap();
            } else {
                let erased = Tensor::from_typed(part.into_dynamic());
                write_hyperslab_tensor(&group, "a", offset, &erased).unwrap();
            }
        }

        let back: TypedTensor<T, DynRank, Host> = read_typed(&group, "a").unwrap();
        assert_eq!(back.shape(), shape);
        assert_eq!(back.as_slice(), whole.as_slice(), "shape {shape:?}");

        let mut reads = boxes.clone();
        reads.push((vec![0; shape.len()], shape.to_vec()));
        for (offset, count) in &reads {
            let want = sub_box(&whole, shape, offset, count);
            let part: TypedTensor<T, DynRank, Host> =
                read_hyperslab(&group, "a", offset, count, &ReadOptions::default()).unwrap();
            assert_eq!(part.shape(), count.as_slice());
            assert_eq!(part.as_slice(), want.as_slice(), "{offset:?} {count:?}");

            let erased =
                read_hyperslab_tensor(&group, "a", offset, count, &ReadOptions::default()).unwrap();
            assert_eq!(erased.dtype(), T::dtype());
            assert_eq!(erased.as_slice::<T>().unwrap(), want.as_slice());

            let mut into = TypedTensor::<T, DynRank, Host>::from_host_vec_col_major(
                count.clone(),
                values(want.len()).into_iter().rev().collect(),
            )
            .unwrap();
            read_hyperslab_into(&group, "a", offset, &mut into.as_view_mut()).unwrap();
            assert_eq!(into.as_slice(), want.as_slice(), "{offset:?} {count:?}");
        }

        // Empty counts at the far edge: validated, nothing read or written.
        let edge: Vec<usize> = shape.to_vec();
        let empty_count = vec![0; shape.len()];
        let empty: TypedTensor<T, DynRank, Host> =
            read_hyperslab(&group, "a", &edge, &empty_count, &ReadOptions::default()).unwrap();
        assert_eq!(empty.shape(), empty_count.as_slice());
        let nothing =
            TypedTensor::<T, DynRank, Host>::from_host_vec_col_major(empty_count.clone(), vec![])
                .unwrap();
        write_hyperslab(&group, "a", &edge, nothing.as_view()).unwrap();
        let back: TypedTensor<T, DynRank, Host> = read_typed(&group, "a").unwrap();
        assert_eq!(back.as_slice(), whole.as_slice());
    }

    // Rank 0: the whole scalar is the only box.
    let (_dir, _file, group) = fixture();
    create_dataset::<T>(&group, "s", &[], &CreateOptions::default()).unwrap();
    let scalar = values(1);
    let tensor =
        TypedTensor::<T, DynRank, Host>::from_host_vec_col_major(vec![], scalar.clone()).unwrap();
    write_hyperslab(&group, "s", &[], tensor.as_view()).unwrap();
    let back: TypedTensor<T, DynRank, Host> =
        read_hyperslab(&group, "s", &[], &[], &ReadOptions::default()).unwrap();
    assert_eq!(back.shape(), &[] as &[usize]);
    assert_eq!(back.as_slice(), scalar.as_slice());
}

macro_rules! dtype_cases {
    ($test:ident, $ty:ty, $gen:expr) => {
        #[test]
        fn $test() {
            assemble_and_read_back::<$ty>($gen);
        }
    };
}

dtype_cases!(hyperslab_f32, f32, |n| (0..n)
    .map(|i| i as f32 * 0.25 - 1.5)
    .collect());
dtype_cases!(hyperslab_f64, f64, |n| (0..n)
    .map(|i| i as f64 * -0.5 + 3.25)
    .collect());
dtype_cases!(hyperslab_i32, i32, |n| (0..n)
    .map(|i| i as i32 * 7 - 11)
    .collect());
dtype_cases!(hyperslab_i64, i64, |n| (0..n)
    .map(|i| i as i64 * 1_000_003 - 5)
    .collect());
dtype_cases!(hyperslab_bool, bool, |n| (0..n)
    .map(|i| i % 3 == 1)
    .collect());
dtype_cases!(hyperslab_c32, Complex32, |n| (0..n)
    .map(|i| Complex32::new(i as f32 * 0.5, -(i as f32)))
    .collect());
dtype_cases!(hyperslab_c64, Complex64, |n| (0..n)
    .map(|i| Complex64::new(i as f64 * 0.25, 1.0 - i as f64))
    .collect());

#[test]
fn created_dataset_has_the_schema_and_reads_as_the_fill_value() {
    let (_dir, _file, group) = fixture();
    create_dataset::<f64>(&group, "a", &[3, 2], &CreateOptions::default()).unwrap();
    let info = read_info(&group, "a").unwrap();
    assert_eq!(info.shape, vec![3, 2]);
    assert_eq!(info.version, 1);

    let part =
        TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1, 2], vec![5.0, 6.0])
            .unwrap();
    write_hyperslab(&group, "a", &[1, 0], part.as_view()).unwrap();
    let whole: TypedTensor<f64, DynRank, Host> = read_typed(&group, "a").unwrap();
    // Column-major 3 x 2: only row 1 was written.
    assert_eq!(whole.as_slice(), &[0.0, 5.0, 0.0, 0.0, 6.0, 0.0]);

    create_dataset::<bool>(&group, "b", &[4], &CreateOptions::default()).unwrap();
    let flags: TypedTensor<bool, DynRank, Host> = read_typed(&group, "b").unwrap();
    assert_eq!(flags.as_slice(), &[false; 4]);
}

#[test]
fn chunking_and_filters_are_stored_reversed_and_round_trip() {
    let (_dir, _file, group) = fixture();
    let options = CreateOptions::default()
        .chunk(vec![4, 2])
        .shuffle(true)
        .deflate(4);
    let dataset = create_dataset::<f64>(&group, "a", &[6, 5], &options).unwrap();
    assert_eq!(dataset.chunk(), Some(vec![2, 4]));
    // Shuffle must run before deflate: it groups the bytes that deflate then
    // compresses, so the pipeline order is part of the contract.
    let filters = dataset.filters();
    let position = |wanted: fn(&hdf5::filters::Filter) -> bool| {
        filters
            .iter()
            .position(wanted)
            .unwrap_or_else(|| panic!("{filters:?}"))
    };
    let shuffle = position(|filter| matches!(filter, hdf5::filters::Filter::Shuffle));
    let deflate = position(|filter| matches!(filter, hdf5::filters::Filter::Deflate(4)));
    assert!(shuffle < deflate, "{filters:?}");

    let values: Vec<f64> = (0..30).map(|i| i as f64 * 0.5).collect();
    for (offset, count) in tiles(&[6, 5], &[4, 2]) {
        let part = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(
            count.clone(),
            sub_box(&values, &[6, 5], &offset, &count),
        )
        .unwrap();
        write_hyperslab(&group, "a", &offset, part.as_view()).unwrap();
    }
    let whole: TypedTensor<f64, DynRank, Host> = read_typed(&group, "a").unwrap();
    assert_eq!(whole.as_slice(), values.as_slice());
}

#[test]
fn statically_ranked_reads_check_the_count_rank() {
    let (_dir, _file, group) = fixture();
    create_dataset::<i32>(&group, "a", &[3, 3], &CreateOptions::default()).unwrap();
    let part: TypedTensor<i32, Rank<2>, Host> =
        read_hyperslab(&group, "a", &[1, 1], &[2, 2], &ReadOptions::default()).unwrap();
    assert_eq!(part.shape(), &[2, 2]);
    let error =
        read_hyperslab::<i32, Rank<1>>(&group, "a", &[1, 1], &[2, 2], &ReadOptions::default())
            .unwrap_err();
    assert!(
        matches!(
            error,
            Error::RankMismatch {
                expected: 1,
                found: 2
            }
        ),
        "{error:?}"
    );
}

#[test]
fn element_limit_applies_to_the_box() {
    let (_dir, _file, group) = fixture();
    create_dataset::<f64>(&group, "a", &[100], &CreateOptions::default()).unwrap();
    let limited = ReadOptions::default().max_elements(4);
    let part: TypedTensor<f64, DynRank, Host> =
        read_hyperslab(&group, "a", &[10], &[4], &limited).unwrap();
    assert_eq!(part.shape(), &[4]);
    let error = read_hyperslab::<f64, DynRank>(&group, "a", &[10], &[5], &limited).unwrap_err();
    assert!(
        matches!(
            error,
            Error::ElementLimit {
                elements: 5,
                limit: 4
            }
        ),
        "{error:?}"
    );
    let error = read_hyperslab_tensor(&group, "a", &[0], &[5], &limited).unwrap_err();
    assert!(matches!(error, Error::ElementLimit { .. }), "{error:?}");
}

#[test]
fn reading_into_a_sub_view_fills_only_that_region() {
    let (_dir, _file, group) = fixture();
    let whole =
        TypedTensor::<i64, DynRank, Host>::from_host_vec_col_major(vec![6], (10..16).collect())
            .unwrap();
    tenferro_hdf5::write_typed(&group, "a", whole.as_view()).unwrap();
    // A compact view at a non-zero offset of a larger buffer.
    let mut storage = vec![-1_i64; 8];
    let mut view =
        tenferro_tensor::TypedTensorViewMut::from_slice(vec![3], vec![1], 4, &mut storage).unwrap();
    read_hyperslab_into(&group, "a", &[2], &mut view).unwrap();
    assert_eq!(storage, vec![-1, -1, -1, -1, 12, 13, 14, -1]);
}
