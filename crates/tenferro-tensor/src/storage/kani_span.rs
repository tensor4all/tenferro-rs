//! Optional Kani trial for `ByteRange::checked_end` and `ByteRange::overlaps`
//! (#3482 part 3).
//!
//! Run from the repository root with `cargo kani -p tenferro-tensor --harness
//! kani_span` (Kani 0.69.0, target `x86_64-unknown-linux-gnu`). This module is
//! compiled only under `cfg(kani)`, so ordinary builds and tests do not depend
//! on Kani. The reference arithmetic is independent of the production code and
//! uses `u128` on this 64-bit target, so it covers the full `usize` range.

use super::span::{ByteRange, SpanValidationError};

fn range_overflow(offset: usize, len: usize) -> SpanValidationError {
    SpanValidationError::RangeOverflow {
        byte_offset: offset,
        byte_len: len,
    }
}

#[kani::proof]
fn checked_end_matches_u128_reference() {
    let offset: usize = kani::any();
    let len: usize = kani::any();
    let range = ByteRange::new(offset, len);
    let reference_end = offset as u128 + len as u128;
    let representable = reference_end <= usize::MAX as u128;

    match range.checked_end() {
        Ok(end) => {
            assert!(representable);
            assert_eq!(end as u128, reference_end);
        }
        Err(err) => {
            assert!(!representable);
            assert_eq!(err, range_overflow(offset, len));
        }
    }
    assert_eq!(range.byte_offset(), offset);
    assert_eq!(range.byte_len(), len);
    assert_eq!(range.is_empty(), len == 0);
}

#[kani::proof]
fn overlaps_matches_u128_reference_across_full_width() {
    let left_offset: usize = kani::any();
    let left_len: usize = kani::any();
    let right_offset: usize = kani::any();
    let right_len: usize = kani::any();

    let left = ByteRange::new(left_offset, left_len);
    let right = ByteRange::new(right_offset, right_len);

    let left_end = left_offset as u128 + left_len as u128;
    let right_end = right_offset as u128 + right_len as u128;
    let left_overflow = left_end > usize::MAX as u128;
    let right_overflow = right_end > usize::MAX as u128;

    match left.overlaps(right) {
        Ok(overlaps) => {
            // An overflow in either end is reported before the empty shortcut.
            assert!(!left_overflow);
            assert!(!right_overflow);

            let start = (left_offset as u128).max(right_offset as u128);
            let end = left_end.min(right_end);
            let positive_intersection = end > start;
            let empty = left_len == 0 || right_len == 0;
            assert_eq!(overlaps, positive_intersection);
            assert_eq!(overlaps, !empty && positive_intersection);

            // Empty and touching ranges are disjoint.
            if empty || left_end == right_offset as u128 || right_end == left_offset as u128 {
                assert!(!overlaps);
            }

            // Representable ends are symmetric.
            assert_eq!(right.overlaps(left), Ok(overlaps));
        }
        Err(err) => {
            assert!(left_overflow || right_overflow);
            if left_overflow {
                assert_eq!(err, range_overflow(left_offset, left_len));
            } else {
                assert_eq!(err, range_overflow(right_offset, right_len));
            }
        }
    }
}

#[kani::proof]
fn overlaps_reports_overflow_even_when_the_other_range_is_empty() {
    let left_offset: usize = kani::any();
    let left_len: usize = kani::any();
    let right_offset: usize = kani::any();
    let right_len: usize = kani::any();
    kani::assume(left_len == 0 || right_len == 0);

    let left = ByteRange::new(left_offset, left_len);
    let right = ByteRange::new(right_offset, right_len);
    let left_overflow = left_offset as u128 + left_len as u128 > usize::MAX as u128;
    let right_overflow = right_offset as u128 + right_len as u128 > usize::MAX as u128;

    let result = left.overlaps(right);
    if left_overflow {
        assert_eq!(result, Err(range_overflow(left_offset, left_len)));
    } else if right_overflow {
        assert_eq!(result, Err(range_overflow(right_offset, right_len)));
    } else {
        assert_eq!(result, Ok(false));
    }
}
