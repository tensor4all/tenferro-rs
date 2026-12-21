//! Ordinary tests of the count adapters over the proved `shape_count` module
//! (#3244). Only metadata is passed: no tensor of these shapes is allocated.

use super::{checked_logical_element_count, checked_product, shape_count, ValidationError};

const MAX: usize = usize::MAX;

/// Each shape with the expected prefix-product and logical-count results;
/// `None` is an overflow.
const CASES: &[(&[usize], Option<usize>, Option<usize>)] = &[
    (&[], Some(1), Some(1)),
    (&[0], Some(0), Some(0)),
    (&[2, 3, 4], Some(24), Some(24)),
    (&[MAX, 1], Some(MAX), Some(MAX)),
    (&[MAX, 2], None, None),
    (&[0, MAX, 2], Some(0), Some(0)),
    // A prefix overflows before the zero extent: the left-to-right product
    // fails, the logical count is zero.
    (&[MAX, 2, 0], None, Some(0)),
];

fn adapter_result(expected: Option<usize>) -> Result<usize, ValidationError> {
    expected.ok_or(ValidationError::IntegerOverflow)
}

#[test]
fn checked_product_adapter_maps_overflow_to_integer_overflow() {
    for &(shape, product, _) in CASES {
        assert_eq!(shape_count::checked_product(shape), product, "{shape:?}");
        let actual = checked_product(shape);
        assert_eq!(actual, adapter_result(product), "{shape:?}");
        if product.is_none() {
            assert!(
                matches!(actual, Err(ValidationError::IntegerOverflow)),
                "{shape:?}: {actual:?}"
            );
        }
    }
}

#[test]
fn logical_element_count_adapter_is_zero_for_any_zero_extent() {
    for &(shape, _, count) in CASES {
        assert_eq!(
            shape_count::checked_logical_element_count(shape),
            count,
            "{shape:?}"
        );
        let actual = checked_logical_element_count(shape);
        assert_eq!(actual, adapter_result(count), "{shape:?}");
        if count.is_none() {
            assert!(
                matches!(actual, Err(ValidationError::IntegerOverflow)),
                "{shape:?}: {actual:?}"
            );
        }
    }
}
