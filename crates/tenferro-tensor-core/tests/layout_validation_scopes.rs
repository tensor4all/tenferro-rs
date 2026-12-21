//! Targeted validation contracts for layout helpers enforced under clippy::deny (#3242).

use tenferro_tensor_core::{
    col_major_strides, DynRank, ShapeVec, StrideVec, TensorLayout, ValidationError,
};

fn shape(extents: &[usize]) -> ShapeVec {
    extents.iter().copied().collect()
}

fn layout(extents: &[usize]) -> TensorLayout<DynRank> {
    TensorLayout::<DynRank>::compact(shape(extents)).expect("a compact layout for the fixture")
}

fn permutation_errors(rank: usize) {
    let source = layout(&vec![1; rank]);

    let reversed: Vec<usize> = (0..rank).rev().collect();
    let transposed = source
        .transpose_view(&reversed)
        .expect("a valid permutation compiles and validates");
    assert_eq!(transposed.shape(), &vec![1; rank]);
    assert_eq!(transposed.strides(), &vec![1; rank]);

    let short: Vec<usize> = (0..rank.saturating_sub(1)).collect();
    assert_eq!(
        source.transpose_view(&short).unwrap_err(),
        ValidationError::InvalidPermutationLength {
            expected: rank,
            actual: short.len(),
        }
    );

    let long: Vec<usize> = (0..=rank).collect();
    assert_eq!(
        source.transpose_view(&long).unwrap_err(),
        ValidationError::InvalidPermutationLength {
            expected: rank,
            actual: long.len(),
        }
    );

    let mut duplicate: Vec<usize> = (0..rank).collect();
    if rank > 1 {
        duplicate[1] = 0;
    } else {
        duplicate = vec![0, 0];
    }
    let duplicate_rank = duplicate.len();
    let duplicate_layout = layout(&vec![1; duplicate_rank]);
    assert_eq!(
        duplicate_layout.transpose_view(&duplicate).unwrap_err(),
        ValidationError::DuplicateAxis {
            axis: 0,
            role: "permutation",
        }
    );

    let mut out_of_range: Vec<usize> = (0..rank).collect();
    out_of_range[rank - 1] = rank;
    assert_eq!(
        source.transpose_view(&out_of_range).unwrap_err(),
        ValidationError::AxisOutOfBounds {
            axis: rank as isize,
            rank,
        }
    );
}

#[test]
fn permutations_and_errors_at_rank_128_and_129() {
    permutation_errors(128);
    permutation_errors(129);
}

#[test]
fn scalar_zero_extents_and_checked_arithmetic() {
    let scalar = TensorLayout::<DynRank>::compact(shape(&[])).unwrap();
    assert_eq!(scalar.shape(), &[]);
    assert_eq!(scalar.transpose_view([]).unwrap().shape(), &[]);
    assert_eq!(
        scalar.transpose_view([0]).unwrap_err(),
        ValidationError::InvalidPermutationLength {
            expected: 0,
            actual: 1,
        }
    );

    let with_zero = TensorLayout::<DynRank>::from_parts(
        shape(&[0, 3, usize::MAX]),
        [1isize, 1, 1].into_iter().collect::<StrideVec>(),
        0,
        0,
    )
    .unwrap();
    assert_eq!(with_zero.shape(), &[0, 3, usize::MAX]);
    assert!(with_zero.transpose_view([2, 0, 1]).is_ok());

    assert_eq!(
        col_major_strides(&[usize::MAX, 2]).unwrap_err(),
        ValidationError::IntegerOverflow
    );
    assert_eq!(
        col_major_strides(&[usize::MAX, 0]).unwrap_err(),
        ValidationError::IntegerOverflow
    );

    assert_eq!(
        TensorLayout::<DynRank>::from_parts(
            shape(&[usize::MAX, usize::MAX]),
            [1isize, 1].into_iter().collect::<StrideVec>(),
            0,
            0,
        )
        .unwrap_err(),
        ValidationError::IntegerOverflow
    );
    assert_eq!(
        TensorLayout::<DynRank>::from_parts(
            shape(&[2, 2]),
            [isize::MAX, isize::MAX].into_iter().collect::<StrideVec>(),
            1,
            0,
        )
        .unwrap_err(),
        ValidationError::IntegerOverflow
    );

    let overflow_axis = TensorLayout::<DynRank>::from_parts(
        shape(&[2, 3]),
        [1isize, 2].into_iter().collect::<StrideVec>(),
        0,
        6,
    )
    .unwrap();
    assert_eq!(overflow_axis.shape(), &[2, 3]);
    assert_eq!(
        overflow_axis.transpose_view([0, 2]).unwrap_err(),
        ValidationError::AxisOutOfBounds { axis: 2, rank: 2 }
    );
}
