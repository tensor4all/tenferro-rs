//! Ordinary tests of the reachable-offset arithmetic and its layout adapters
//! (#3482 part 2). Only metadata is passed: no tensor of these shapes is
//! allocated.

use super::{layout, reachable, DynRank, StrideVec, TensorLayout, ValidationError};

const MAX_ISIZE: usize = isize::MAX as usize;

fn helper(
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Option<Option<(isize, isize)>> {
    reachable::reachable_offset_range(shape, strides, offset)
}

fn wrapper(
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Result<Option<(isize, isize)>, ValidationError> {
    layout::reachable_offset_range(shape, strides, offset)
}

/// Enumerate every valid index vector of a small layout and return its exact
/// reachable offset interval, or `None` for an empty view.
fn enumerate_reachable(
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Option<(isize, isize)> {
    assert_eq!(shape.len(), strides.len());
    if shape.contains(&0) {
        return None;
    }
    fn visit(
        shape: &[usize],
        strides: &[isize],
        axis: usize,
        sum: i128,
        min: &mut i128,
        max: &mut i128,
    ) {
        if axis == shape.len() {
            *min = (*min).min(sum);
            *max = (*max).max(sum);
            return;
        }
        for index in 0..shape[axis] {
            visit(
                shape,
                strides,
                axis + 1,
                sum + index as i128 * strides[axis] as i128,
                min,
                max,
            );
        }
    }
    let mut min = i128::MAX;
    let mut max = i128::MIN;
    visit(shape, strides, 0, offset as i128, &mut min, &mut max);
    Some((
        isize::try_from(min).expect("small fixture minimum fits isize"),
        isize::try_from(max).expect("small fixture maximum fits isize"),
    ))
}

#[test]
fn small_layouts_match_exhaustive_index_enumeration() {
    let cases: &[(&[usize], &[isize], isize)] = &[
        (&[], &[], 0),
        (&[], &[], -7),
        (&[1], &[5], 3),
        (&[4], &[1], 0),
        (&[4], &[1], -2),
        (&[4], &[-1], 10),
        (&[4], &[0], 2),
        (&[4], &[-3], -5),
        (&[2, 3], &[1, 2], 0),
        (&[2, 3], &[2, 1], -1),
        (&[3, 2], &[-1, 2], 4),
        (&[3, 2], &[2, -3], 4),
        (&[3, 1, 2], &[2, 99, -1], 1),
        (&[2, 2, 2], &[0, 0, 0], 5),
        (&[0], &[7], 0),
        (&[3, 0, 2], &[1, 2, 3], -4),
    ];
    for &(shape, strides, offset) in cases {
        let expected = enumerate_reachable(shape, strides, offset);
        assert_eq!(helper(shape, strides, offset), Some(expected), "{shape:?}/{strides:?} offset {offset}");
        assert_eq!(
            wrapper(shape, strides, offset),
            Ok(expected),
            "{shape:?}/{strides:?} offset {offset}"
        );
    }
}

#[test]
fn overflow_is_reported_for_conversion_product_and_additions() {
    // `extent - 1` no longer fits in isize.
    assert_eq!(helper(&[MAX_ISIZE + 2], &[1], 0), None);
    // `extent - 1 == isize::MAX` fits; the product fits for stride 1.
    assert_eq!(
        helper(&[MAX_ISIZE + 1], &[1], 0),
        Some(Some((0, isize::MAX)))
    );
    // Adding the final positive delta overflows.
    assert_eq!(helper(&[MAX_ISIZE + 1], &[1], 1), None);
    // Product overflow for positive and negative strides.
    assert_eq!(helper(&[3], &[isize::MAX], 0), None);
    assert_eq!(helper(&[3], &[isize::MIN], 0), None);
    // `isize::MIN` itself is representable when the multiplier is one.
    assert_eq!(
        helper(&[2], &[isize::MIN], 0),
        Some(Some((isize::MIN, 0)))
    );
    // Adding a negative delta below isize::MIN overflows.
    assert_eq!(helper(&[2], &[isize::MIN], -1), None);
    assert_eq!(helper(&[2], &[-1], isize::MIN), None);
    // Adding a positive delta above isize::MAX overflows.
    assert_eq!(helper(&[2], &[1], isize::MAX), None);
    for &(shape, strides, offset) in &[
        (&[MAX_ISIZE + 2][..], &[1][..], 0),
        (&[MAX_ISIZE + 1][..], &[1][..], 1),
        (&[3][..], &[isize::MAX][..], 0),
        (&[3][..], &[isize::MIN][..], 0),
        (&[2][..], &[isize::MIN][..], -1),
        (&[2][..], &[-1][..], isize::MIN),
        (&[2][..], &[1][..], isize::MAX),
    ] {
        assert_eq!(helper(shape, strides, offset), None, "{shape:?}/{strides:?} offset {offset}");
        assert_eq!(
            wrapper(shape, strides, offset),
            Err(ValidationError::IntegerOverflow),
            "{shape:?}/{strides:?} offset {offset}"
        );
    }
}

#[test]
fn empty_views_return_no_range_before_any_checked_arithmetic() {
    // A zero extent anywhere suppresses conversion, product and addition
    // overflow, including overflows before the zero and unrepresentable later
    // extents.
    for &(shape, strides, offset) in &[
        (&[0, usize::MAX][..], &[1, isize::MAX][..], 0),
        (&[usize::MAX, 0][..], &[isize::MAX, 1][..], 0),
        (&[MAX_ISIZE + 2, 0][..], &[1, 1][..], 0),
        (&[3, 0, 2][..], &[isize::MAX, isize::MAX, isize::MAX][..], isize::MIN),
    ] {
        assert_eq!(helper(shape, strides, offset), Some(None));
        assert_eq!(wrapper(shape, strides, offset), Ok(None));
    }
}

#[test]
fn validate_reachable_bounds_enforces_the_rank_check_and_exact_bounds() {
    // Rank mismatch wins over arithmetic that would overflow or zip.
    assert_eq!(
        layout::validate_reachable_bounds(&[usize::MAX, usize::MAX], &[1], 0, 0),
        Err(ValidationError::RankMismatch {
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        layout::validate_reachable_bounds(&[2], &[1, 2], 0, 2),
        Err(ValidationError::RankMismatch {
            expected: 1,
            actual: 2,
        })
    );

    // Nonempty view: `max < buffer_len`, so max == buffer_len is rejected.
    assert_eq!(
        layout::validate_reachable_bounds(&[2, 3], &[1, 2], 0, 5),
        Err(ValidationError::ViewOutOfBounds)
    );
    assert_eq!(
        layout::validate_reachable_bounds(&[2, 3], &[1, 2], 0, 6),
        Ok(())
    );
    // Negative minimum is out of bounds, not an overflow.
    assert_eq!(
        layout::validate_reachable_bounds(&[2], &[1], -1, 4),
        Err(ValidationError::ViewOutOfBounds)
    );
    // Rank zero has one reachable offset, which still needs room in the buffer.
    assert_eq!(layout::validate_reachable_bounds(&[], &[], 0, 0), Err(ValidationError::ViewOutOfBounds));
    assert_eq!(layout::validate_reachable_bounds(&[], &[], 0, 1), Ok(()));
    assert_eq!(layout::validate_reachable_bounds(&[], &[], -1, 1), Err(ValidationError::ViewOutOfBounds));

    // Empty view: `0 <= offset <= buffer_len`, so offset == buffer_len is valid.
    assert_eq!(layout::validate_reachable_bounds(&[0, 3], &[1, 1], 0, 0), Ok(()));
    assert_eq!(layout::validate_reachable_bounds(&[0, 3], &[1, 1], 4, 4), Ok(()));
    assert_eq!(layout::validate_reachable_bounds(&[0, 3], &[1, 1], 5, 4), Err(ValidationError::ViewOutOfBounds));
    assert_eq!(layout::validate_reachable_bounds(&[0, 3], &[1, 1], -1, 4), Err(ValidationError::ViewOutOfBounds));
    // Empty views skip arithmetic overflow entirely.
    assert_eq!(
        layout::validate_reachable_bounds(&[usize::MAX, 0], &[isize::MAX, isize::MAX], 4, 4),
        Ok(())
    );

    // Arithmetic overflow is mapped to IntegerOverflow.
    assert_eq!(
        layout::validate_reachable_bounds(&[MAX_ISIZE + 2], &[1], 0, 0),
        Err(ValidationError::IntegerOverflow)
    );
    assert_eq!(
        layout::validate_reachable_bounds(&[3], &[isize::MAX], 0, 0),
        Err(ValidationError::IntegerOverflow)
    );
    assert_eq!(
        layout::validate_reachable_bounds(&[2], &[1], isize::MAX, 0),
        Err(ValidationError::IntegerOverflow)
    );
}

#[test]
fn public_layout_validation_matches_exhaustive_enumeration() {
    for shape in [vec![], vec![0], vec![1], vec![2], vec![3], vec![0, 2], vec![2, 0], vec![2, 2], vec![2, 3]] {
        let stride_options: Vec<Vec<isize>> = match shape.len() {
            0 => vec![vec![]],
            1 => (-2isize..=2).map(|s| vec![s]).collect(),
            2 => (-2isize..=2)
                .flat_map(|a| (-2isize..=2).map(move |b| vec![a, b]))
                .collect(),
            _ => unreachable!(),
        };
        for strides in &stride_options {
            for offset in -2isize..=2 {
                let expected_range = enumerate_reachable(&shape, strides, offset);
                let expected_ok = match expected_range {
                    None => offset >= 0 && (offset as usize) <= 5,
                    Some((min, max)) => min >= 0 && max >= 0 && (max as usize) < 5,
                };
                let actual = TensorLayout::<DynRank>::from_parts(
                    shape.iter().copied().collect(),
                    strides.iter().copied().collect::<StrideVec>(),
                    offset,
                    5,
                );
                assert_eq!(
                    actual.is_ok(),
                    expected_ok,
                    "{shape:?}/{strides:?} offset {offset}: {actual:?}"
                );
                if !expected_ok && expected_range.is_some() {
                    assert_eq!(actual.unwrap_err(), ValidationError::ViewOutOfBounds);
                }
            }
        }
    }
}
