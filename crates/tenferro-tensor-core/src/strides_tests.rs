//! Ordinary tests of the stride arithmetic and its public adapter (#3482 part 1).
//! Only metadata is passed: no tensor of these shapes is allocated.

use super::{col_major_strides, strides, ValidationError};

const MAX_ISIZE: usize = isize::MAX as usize;
const UNREPRESENTABLE: usize = MAX_ISIZE + 1;

fn helper_result(shape: &[usize]) -> Option<Vec<isize>> {
    let mut strides = vec![0isize; shape.len()];
    strides::checked_col_major_strides(shape, &mut strides).map(|()| strides)
}

#[test]
fn helper_writes_exact_prefix_products_or_reports_overflow() {
    // Scalar: no entries and no multiplications; the empty product is one.
    assert_eq!(helper_result(&[]), Some(vec![]));
    // Zero extents: the stride after a zero is zero, but every extent is still
    // converted and every running product is still checked.
    assert_eq!(helper_result(&[0]), Some(vec![1]));
    assert_eq!(helper_result(&[0, 3]), Some(vec![1, 0]));
    assert_eq!(helper_result(&[3, 0, 2]), Some(vec![1, 3, 0]));
    // Ordinary prefixes.
    assert_eq!(helper_result(&[2, 3, 4]), Some(vec![1, 2, 6]));
    // The largest representable extent fits when its products fit.
    assert_eq!(helper_result(&[MAX_ISIZE]), Some(vec![1]));
    assert_eq!(
        helper_result(&[MAX_ISIZE, 1, 0]),
        Some(vec![1, MAX_ISIZE as isize, MAX_ISIZE as isize])
    );
    // An unrepresentable extent fails even after a zero.
    assert_eq!(helper_result(&[UNREPRESENTABLE]), None);
    assert_eq!(helper_result(&[0, UNREPRESENTABLE]), None);
    assert_eq!(helper_result(&[usize::MAX, 0]), None);
    // A running-product overflow fails even before a later zero.
    assert_eq!(helper_result(&[MAX_ISIZE, 2]), None);
    assert_eq!(helper_result(&[MAX_ISIZE, 2, 0]), None);
    // The final multiplication is checked too.
    assert_eq!(helper_result(&[2, MAX_ISIZE]), None);
}

#[test]
fn public_wrapper_returns_rank_length_strides_for_successes() {
    let cases: &[(&[usize], &[isize])] = &[
        (&[], &[]),
        (&[0], &[1]),
        (&[0, 3], &[1, 0]),
        (&[3, 0, 2], &[1, 3, 0]),
        (&[2, 3, 4], &[1, 2, 6]),
        (&[MAX_ISIZE], &[1]),
        (
            &[MAX_ISIZE, 1, 0],
            &[1, MAX_ISIZE as isize, MAX_ISIZE as isize],
        ),
    ];
    for &(shape, expected) in cases {
        let actual = col_major_strides(shape).unwrap();
        assert_eq!(actual.len(), shape.len(), "{shape:?}");
        assert_eq!(actual.as_slice(), expected, "{shape:?}");
    }
    // Rank above the inline capacity exercises the heap-backed StrideVec.
    let wide = [1usize; 10];
    let wide_strides = col_major_strides(&wide).unwrap();
    assert_eq!(wide_strides.len(), wide.len());
    assert_eq!(wide_strides.as_slice(), &[1isize; 10]);
}

#[test]
fn public_wrapper_reports_every_checked_failure_as_integer_overflow() {
    for shape in [
        &[UNREPRESENTABLE][..],
        &[0, UNREPRESENTABLE][..],
        &[usize::MAX, 0][..],
        &[MAX_ISIZE, 2][..],
        &[MAX_ISIZE, 2, 0][..],
        &[2, MAX_ISIZE][..],
    ] {
        assert_eq!(helper_result(shape), None, "{shape:?}");
        assert_eq!(
            col_major_strides(shape).unwrap_err(),
            ValidationError::IntegerOverflow,
            "{shape:?}"
        );
    }
}
