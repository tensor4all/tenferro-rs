//! Allocation-free reachable-offset and storage-bound arithmetic (#3482 part 2).
//!
//! [`reachable_offset_range`] computes the exact reachable element interval of
//! a strided layout. [`validate_reachable_bounds`] applies the storage-bound
//! rule to that interval. The crate's `layout` module wraps both and maps the
//! arithmetic outcomes to [`crate::ValidationError`]; this module is
//! self-contained so `ext/proofs/split-ranges` can compile and prove it with
//! Creusot.
//!
//! # Model
//!
//! A shape is the sequence `shape@` of its extents as mathematical integers,
//! and `strides@` the matching signed strides. For a nonempty shape (no zero
//! extent) the reachable offsets are
//!
//! ```text
//! offset + Σ_{0 <= i < rank} index[i] * stride[i],  0 <= index[i] < shape[i].
//! ```
//!
//! Each axis contributes independently, so the exact minimum and maximum are
//! the sums of the per-axis extrema:
//!
//! ```text
//! min = offset + Σ min(0, (shape[i] - 1) * stride[i])
//! max = offset + Σ max(0, (shape[i] - 1) * stride[i]).
//! ```
//!
//! The arithmetic converts `shape[i] - 1` to `isize`, multiplies it by
//! `stride[i]` with checked arithmetic, and adds each signed delta to the
//! corresponding endpoint with checked arithmetic. An empty view (some zero
//! extent) returns `None` for the range before any conversion or product is
//! checked, exactly like the original implementation.
//!
//! # Standalone compilation
//!
//! `ext/proofs/split-ranges` compiles this file on its own (`#[path = ...]`)
//! and proves the contracts with Creusot. Keep this module self-contained: no
//! `crate::` items, no allocation, and only the `creusot` cfg for the
//! specifications.

#[cfg(creusot)]
use creusot_std::prelude::*;

/// Exact per-axis minimum contribution for a nonempty axis.
#[cfg(creusot)]
#[logic(open(self))]
fn axis_min_delta(extent: Int, stride: Int) -> Int {
    pearlite! {
        if (extent - 1) * stride < 0 { (extent - 1) * stride } else { 0 }
    }
}

/// Exact per-axis maximum contribution for a nonempty axis.
#[cfg(creusot)]
#[logic(open(self))]
fn axis_max_delta(extent: Int, stride: Int) -> Int {
    pearlite! {
        if (extent - 1) * stride < 0 { 0 } else { (extent - 1) * stride }
    }
}

/// Exact minimum reachable offset over the first `n` axes.
#[cfg(creusot)]
#[logic(open(self))]
#[variant(n)]
fn reachable_min(shape: Seq<usize>, strides: Seq<isize>, offset: Int, n: Int) -> Int {
    pearlite! {
        if n <= 0 {
            offset
        } else {
            reachable_min(shape, strides, offset, n - 1)
                + axis_min_delta(shape[n - 1]@, strides[n - 1]@)
        }
    }
}

/// Exact maximum reachable offset over the first `n` axes.
#[cfg(creusot)]
#[logic(open(self))]
#[variant(n)]
fn reachable_max(shape: Seq<usize>, strides: Seq<isize>, offset: Int, n: Int) -> Int {
    pearlite! {
        if n <= 0 {
            offset
        } else {
            reachable_max(shape, strides, offset, n - 1)
                + axis_max_delta(shape[n - 1]@, strides[n - 1]@)
        }
    }
}

/// All checked conversions, products and additions for the first `n` axes fit
/// in `isize`, and every axis is nonempty.
///
/// Because every added delta has a single sign (negative deltas only go to the
/// minimum, nonnegative deltas only go to the maximum), the partial sums are
/// monotone: if all deltas are representable, no addition can overflow iff the
/// final endpoints fit in `isize`.
#[cfg(creusot)]
#[logic(open(self))]
fn representable_bounds(shape: Seq<usize>, strides: Seq<isize>, offset: Int, n: Int) -> bool {
    pearlite! {
        (forall<i> 0 <= i && i < n ==> shape[i]@ >= 1)
        && (forall<i> 0 <= i && i < n ==> shape[i]@ - 1 <= isize::MAX@)
        && (forall<i> 0 <= i && i < n ==>
            isize::MIN@ <= (shape[i]@ - 1) * strides[i]@
            && (shape[i]@ - 1) * strides[i]@ <= isize::MAX@)
        && isize::MIN@ <= reachable_min(shape, strides, offset, n)
        && reachable_min(shape, strides, offset, n) <= reachable_max(shape, strides, offset, n)
        && reachable_max(shape, strides, offset, n) <= isize::MAX@
    }
}

/// A shape has no zero extent.
#[cfg(creusot)]
#[logic(open(self))]
fn all_nonzero(shape: Seq<usize>) -> bool {
    pearlite! {
        forall<i> 0 <= i && i < shape.len() ==> shape[i]@ >= 1
    }
}

/// A sequence is a complete valid index vector for `shape`.
#[cfg(creusot)]
#[logic(open(self))]
fn valid_indices(shape: Seq<usize>, indices: Seq<Int>) -> bool {
    pearlite! {
        indices.len() == shape.len()
        && forall<i> 0 <= i && i < shape.len() ==> 0 <= indices[i] && indices[i] < shape[i]@
    }
}

/// A sequence is a valid index prefix of length `n`.
#[cfg(creusot)]
#[logic(open(self))]
fn valid_prefix(shape: Seq<usize>, indices: Seq<Int>, n: Int) -> bool {
    pearlite! {
        n <= indices.len()
        && forall<i> 0 <= i && i < n ==> 0 <= indices[i] && indices[i] < shape[i]@
    }
}

/// Mathematical offset reached by an index vector over the first `n` axes.
#[cfg(creusot)]
#[logic(open(self))]
#[variant(n)]
fn index_offset(strides: Seq<isize>, indices: Seq<Int>, offset: Int, n: Int) -> Int {
    pearlite! {
        if n <= 0 {
            offset
        } else {
            index_offset(strides, indices, offset, n - 1)
                + indices[n - 1] * strides[n - 1]@
        }
    }
}

/// Index vector choosing the minimizing endpoint on every axis.
#[cfg(creusot)]
#[logic(open(self))]
fn min_indices(shape: Seq<usize>, strides: Seq<isize>) -> Seq<Int> {
    pearlite! {
        Seq::create(shape.len(), |i: Int|
            if strides[i]@ < 0 { shape[i]@ - 1 } else { 0 })
    }
}

/// Index vector choosing the maximizing endpoint on every axis.
#[cfg(creusot)]
#[logic(open(self))]
fn max_indices(shape: Seq<usize>, strides: Seq<isize>) -> Seq<Int> {
    pearlite! {
        Seq::create(shape.len(), |i: Int|
            if strides[i]@ > 0 { shape[i]@ - 1 } else { 0 })
    }
}

/// Lemma: the reachable minimum is non-increasing as more axes are added.
#[cfg(creusot)]
#[logic]
#[requires(0 <= k && k <= n && n <= shape.len())]
#[requires(all_nonzero(shape))]
#[ensures(reachable_min(shape, strides, offset, n) <= reachable_min(shape, strides, offset, k))]
#[variant(n - k)]
fn reachable_min_monotone(shape: Seq<usize>, strides: Seq<isize>, offset: Int, k: Int, n: Int) {
    pearlite! {
        if k < n {
            reachable_min_monotone(shape, strides, offset, k, n - 1);
            // axis_min_delta(shape[n-1], strides[n-1]) <= 0
        }
    }
}

/// Lemma: the reachable maximum is non-decreasing as more axes are added.
#[cfg(creusot)]
#[logic]
#[requires(0 <= k && k <= n && n <= shape.len())]
#[requires(all_nonzero(shape))]
#[ensures(reachable_max(shape, strides, offset, n) >= reachable_max(shape, strides, offset, k))]
#[variant(n - k)]
fn reachable_max_monotone(shape: Seq<usize>, strides: Seq<isize>, offset: Int, k: Int, n: Int) {
    pearlite! {
        if k < n {
            reachable_max_monotone(shape, strides, offset, k, n - 1);
            // axis_max_delta(shape[n-1], strides[n-1]) >= 0
        }
    }
}

/// Lemma: the minimizing index vector attains `reachable_min`.
#[cfg(creusot)]
#[logic]
#[requires(0 <= n && n <= shape.len())]
#[requires(all_nonzero(shape))]
#[ensures(index_offset(strides, min_indices(shape, strides), offset, n)
    == reachable_min(shape, strides, offset, n))]
#[variant(n)]
fn min_indices_attain(shape: Seq<usize>, strides: Seq<isize>, offset: Int, n: Int) {
    pearlite! {
        if n > 0 {
            min_indices_attain(shape, strides, offset, n - 1);
        }
    }
}

/// Lemma: the maximizing index vector attains `reachable_max`.
#[cfg(creusot)]
#[logic]
#[requires(0 <= n && n <= shape.len())]
#[requires(all_nonzero(shape))]
#[ensures(index_offset(strides, max_indices(shape, strides), offset, n)
    == reachable_max(shape, strides, offset, n))]
#[variant(n)]
fn max_indices_attain(shape: Seq<usize>, strides: Seq<isize>, offset: Int, n: Int) {
    pearlite! {
        if n > 0 {
            max_indices_attain(shape, strides, offset, n - 1);
        }
    }
}

/// Lemma: every valid index vector stays between `reachable_min` and
/// `reachable_max`.
#[cfg(creusot)]
#[logic]
#[requires(0 <= n && n <= shape.len())]
#[requires(all_nonzero(shape))]
#[ensures(forall<indices: Seq<Int>> valid_prefix(shape, indices, n)
    ==> reachable_min(shape, strides, offset, n)
            <= index_offset(strides, indices, offset, n)
        && index_offset(strides, indices, offset, n)
            <= reachable_max(shape, strides, offset, n))]
#[variant(n)]
fn index_offset_bounded(shape: Seq<usize>, strides: Seq<isize>, offset: Int, n: Int) {
    pearlite! {
        if n > 0 {
            index_offset_bounded(shape, strides, offset, n - 1);
        }
    }
}

/// Full success condition: representable checked arithmetic and exact minimum
/// and maximum reachable offsets over every valid index vector.
#[cfg(creusot)]
#[logic(open(self))]
fn exact_reachable_bounds(
    shape: Seq<usize>,
    strides: Seq<isize>,
    offset: Int,
    min: Int,
    max: Int,
) -> bool {
    pearlite! {
        all_nonzero(shape)
        && representable_bounds(shape, strides, offset, shape.len())
        && min == reachable_min(shape, strides, offset, shape.len())
        && max == reachable_max(shape, strides, offset, shape.len())
        && valid_indices(shape, min_indices(shape, strides))
        && valid_indices(shape, max_indices(shape, strides))
        && index_offset(strides, min_indices(shape, strides), offset, shape.len()) == min
        && index_offset(strides, max_indices(shape, strides), offset, shape.len()) == max
        && forall<indices: Seq<Int>> valid_indices(shape, indices)
            ==> min <= index_offset(strides, indices, offset, shape.len())
                && index_offset(strides, indices, offset, shape.len()) <= max
    }
}

/// Whether `shape` contains a zero extent.
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures(result == (exists<i> 0 <= i && i < shape@.len() && shape@[i]@ == 0))
)]
fn has_zero(shape: &[usize]) -> bool {
    let mut index: usize = 0;
    #[cfg_attr(creusot, creusot_std::macros::invariant(index@ <= shape@.len()))]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(forall<i> 0 <= i && i < index@ ==> shape@[i]@ != 0)
    )]
    while index < shape.len() {
        #[expect(
            clippy::indexing_slicing,
            reason = "index < shape.len() is the loop condition; the Creusot proof discharges the bound"
        )]
        if shape[index] == 0 {
            return true;
        }
        index += 1;
    }
    false
}

/// Exact reachable offset interval for `shape` and `strides`.
///
/// Outer `None` is checked-arithmetic overflow, `Some(None)` is an empty view
/// (some zero extent, checked before any arithmetic), and `Some(Some((min,
/// max)))` is the exact closed interval of reachable offsets.
#[cfg_attr(creusot, creusot_std::macros::requires(shape@.len() == strides@.len()))]
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures(match result {
        Some(None) => exists<i> 0 <= i && i < shape@.len() && shape@[i]@ == 0,
        Some(Some((min, max))) => exact_reachable_bounds(
            shape@, strides@, offset@, min@, max@),
        None => all_nonzero(shape@)
            && !representable_bounds(shape@, strides@, offset@, shape@.len()),
    })
)]
#[deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::indexing_slicing
)]
pub(crate) fn reachable_offset_range(
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Option<Option<(isize, isize)>> {
    if has_zero(shape) {
        return Some(None);
    }

    // Match the historical `zip` behaviour when callers pass unequal slices;
    // the proof requires equal lengths and the production wrapper checks rank
    // before reaching this module.
    let len = if shape.len() < strides.len() {
        shape.len()
    } else {
        strides.len()
    };

    let mut min = offset;
    let mut max = offset;
    let mut index: usize = 0;
    #[cfg_attr(creusot, creusot_std::macros::invariant(index@ <= len@))]
    #[cfg_attr(creusot, creusot_std::macros::invariant(len@ == shape@.len()))]
    #[cfg_attr(creusot, creusot_std::macros::invariant(len@ == strides@.len()))]
    #[cfg_attr(creusot, creusot_std::macros::invariant(all_nonzero(shape@)))]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(min@ == reachable_min(shape@, strides@, offset@, index@))
    )]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(max@ == reachable_max(shape@, strides@, offset@, index@))
    )]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(representable_bounds(shape@, strides@, offset@, index@))
    )]
    while index < len {
        #[expect(
            clippy::indexing_slicing,
            reason = "index < len <= shape.len(); the Creusot proof discharges the bound"
        )]
        let extent = shape[index];
        #[expect(
            clippy::indexing_slicing,
            reason = "index < len <= strides.len(); the Creusot proof discharges the bound"
        )]
        let stride = strides[index];
        let last_usize = extent.saturating_sub(1);
        let last = match isize::try_from(last_usize) {
            Ok(last) => {
                #[cfg(creusot)]
                proof_assert!(last@ == shape@[index@]@ - 1);
                last
            }
            Err(_) => {
                #[cfg(creusot)]
                proof_assert!(shape@[index@]@ - 1 > isize::MAX@);
                return None;
            }
        };
        let delta = match last.checked_mul(stride) {
            Some(delta) => {
                #[cfg(creusot)]
                proof_assert!(delta@ == (shape@[index@]@ - 1) * strides@[index@]@);
                delta
            }
            None => {
                #[cfg(creusot)]
                proof_assert!((shape@[index@]@ - 1) * strides@[index@]@ < isize::MIN@
                    || (shape@[index@]@ - 1) * strides@[index@]@ > isize::MAX@);
                return None;
            }
        };
        if delta < 0 {
            match min.checked_add(delta) {
                Some(next) => {
                    min = next;
                    #[cfg(creusot)]
                    proof_assert!(min@ == reachable_min(shape@, strides@, offset@, index@ + 1));
                }
                None => {
                    #[cfg(creusot)]
                    {
                        proof_assert!(min@ + delta@ < isize::MIN@);
                        proof_assert!(reachable_min(shape@, strides@, offset@, index@ + 1)
                            == min@ + delta@);
                        proof_assert! {
                            reachable_min_monotone(
                                shape@, strides@, offset@, index@ + 1, shape@.len());
                            reachable_min(shape@, strides@, offset@, shape@.len()) < isize::MIN@
                        };
                    }
                    return None;
                }
            }
        } else {
            match max.checked_add(delta) {
                Some(next) => {
                    max = next;
                    #[cfg(creusot)]
                    proof_assert!(max@ == reachable_max(shape@, strides@, offset@, index@ + 1));
                }
                None => {
                    #[cfg(creusot)]
                    {
                        proof_assert!(max@ + delta@ > isize::MAX@);
                        proof_assert!(reachable_max(shape@, strides@, offset@, index@ + 1)
                            == max@ + delta@);
                        proof_assert! {
                            reachable_max_monotone(
                                shape@, strides@, offset@, index@ + 1, shape@.len());
                            reachable_max(shape@, strides@, offset@, shape@.len()) > isize::MAX@
                        };
                    }
                    return None;
                }
            }
        }
        #[cfg(creusot)]
        proof_assert!(representable_bounds(
            shape@, strides@, offset@, index@ + 1));
        index += 1;
    }
    #[cfg(creusot)]
    proof_assert! {
        valid_indices(shape@, min_indices(shape@, strides@));
        valid_indices(shape@, max_indices(shape@, strides@));
        min_indices_attain(shape@, strides@, offset@, shape@.len());
        max_indices_attain(shape@, strides@, offset@, shape@.len());
        index_offset_bounded(shape@, strides@, offset@, shape@.len());
        exact_reachable_bounds(shape@, strides@, offset@, min@, max@)
    };
    Some(Some((min, max)))
}

/// Apply the storage-bound rule to equal-length shape and stride slices.
///
/// Returns `None` for arithmetic overflow, `Some(true)` when the view is in
/// bounds, and `Some(false)` when it is out of bounds. For an empty view the
/// rule is `0 <= offset <= buffer_len`; for a nonempty view it is
/// `0 <= min <= max < buffer_len`.
#[cfg_attr(creusot, creusot_std::macros::requires(shape@.len() == strides@.len()))]
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures(match result {
        Some(true) => ((exists<i> 0 <= i && i < shape@.len() && shape@[i]@ == 0)
                && offset@ >= 0 && offset@ <= buffer_len@)
            || (all_nonzero(shape@)
                && representable_bounds(shape@, strides@, offset@, shape@.len())
                && reachable_min(shape@, strides@, offset@, shape@.len()) >= 0
                && reachable_max(shape@, strides@, offset@, shape@.len()) < buffer_len@),
        Some(false) => ((exists<i> 0 <= i && i < shape@.len() && shape@[i]@ == 0)
                && (offset@ < 0 || offset@ > buffer_len@))
            || (all_nonzero(shape@)
                && representable_bounds(shape@, strides@, offset@, shape@.len())
                && (reachable_min(shape@, strides@, offset@, shape@.len()) < 0
                    || reachable_max(shape@, strides@, offset@, shape@.len()) >= buffer_len@)),
        None => all_nonzero(shape@)
            && !representable_bounds(shape@, strides@, offset@, shape@.len()),
    })
)]
#[deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::indexing_slicing
)]
pub(crate) fn validate_reachable_bounds(
    shape: &[usize],
    strides: &[isize],
    offset: isize,
    buffer_len: usize,
) -> Option<bool> {
    match reachable_offset_range(shape, strides, offset) {
        None => None,
        Some(None) => {
            if offset < 0 {
                Some(false)
            } else {
                match usize::try_from(offset) {
                    Ok(offset) => Some(offset <= buffer_len),
                    Err(_) => None,
                }
            }
        }
        Some(Some((min, max))) => {
            if min < 0 {
                Some(false)
            } else {
                match usize::try_from(max) {
                    Ok(max) => Some(max < buffer_len),
                    Err(_) => None,
                }
            }
        }
    }
}

/// Proof client that re-states the full contract of
/// [`reachable_offset_range`]. Deleting or weakening the callee contract makes
/// this client unprovable.
#[cfg(creusot)]
#[cfg_attr(creusot, creusot_std::macros::requires(shape@.len() == strides@.len()))]
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures(match result {
        Some(None) => exists<i> 0 <= i && i < shape@.len() && shape@[i]@ == 0,
        Some(Some((min, max))) => exact_reachable_bounds(
            shape@, strides@, offset@, min@, max@),
        None => all_nonzero(shape@)
            && !representable_bounds(shape@, strides@, offset@, shape@.len()),
    })
)]
#[allow(dead_code)]
fn reachable_offset_range_contract_client(
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Option<Option<(isize, isize)>> {
    reachable_offset_range(shape, strides, offset)
}

/// Proof client that re-states the full contract of
/// [`validate_reachable_bounds`]. A mutant that lets a nonempty view reach
/// exactly `buffer_len` fails to establish this client's postcondition.
#[cfg(creusot)]
#[cfg_attr(creusot, creusot_std::macros::requires(shape@.len() == strides@.len()))]
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures(match result {
        Some(true) => ((exists<i> 0 <= i && i < shape@.len() && shape@[i]@ == 0)
                && offset@ >= 0 && offset@ <= buffer_len@)
            || (all_nonzero(shape@)
                && representable_bounds(shape@, strides@, offset@, shape@.len())
                && reachable_min(shape@, strides@, offset@, shape@.len()) >= 0
                && reachable_max(shape@, strides@, offset@, shape@.len()) < buffer_len@),
        Some(false) => ((exists<i> 0 <= i && i < shape@.len() && shape@[i]@ == 0)
                && (offset@ < 0 || offset@ > buffer_len@))
            || (all_nonzero(shape@)
                && representable_bounds(shape@, strides@, offset@, shape@.len())
                && (reachable_min(shape@, strides@, offset@, shape@.len()) < 0
                    || reachable_max(shape@, strides@, offset@, shape@.len()) >= buffer_len@)),
        None => all_nonzero(shape@)
            && !representable_bounds(shape@, strides@, offset@, shape@.len()),
    })
)]
#[allow(dead_code)]
fn validate_reachable_bounds_contract_client(
    shape: &[usize],
    strides: &[isize],
    offset: isize,
    buffer_len: usize,
) -> Option<bool> {
    validate_reachable_bounds(shape, strides, offset, buffer_len)
}
