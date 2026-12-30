//! Allocation-free compact column-major stride arithmetic (#3482 part 1).
//!
//! [`checked_col_major_strides`] writes the compact column-major stride of
//! every axis into a caller-provided slice. It returns `Some(())` exactly when
//! every extent fits in `isize` and every left-to-right running product fits in
//! `isize`; otherwise it returns `None`. The crate's public `col_major_strides`
//! in `lib.rs` is a thin adapter that sizes a `StrideVec` and maps `None` to
//! `ValidationError::IntegerOverflow`.
//!
//! # Model
//!
//! A shape is the sequence `shape@` of its extents read as mathematical
//! integers. `stride_prefix_product(shape@, n)` is the exact (unbounded)
//! product of its first `n` extents, with the empty product equal to one. The
//! contract below is stated against that model, so a wrapped or saturated
//! stride cannot satisfy it:
//!
//! - On success, the caller's buffer holds `stride_prefix_product(shape@, i)`
//!   at index `i` for every `0 <= i < shape@.len()`, and every extent and
//!   running product is at most `isize::MAX`. In particular entry zero is one.
//! - Failure is reported exactly when some extent exceeds `isize::MAX` (even
//!   after an earlier zero extent) or some non-empty prefix product exceeds
//!   `isize::MAX` (including the final multiplication, and before a later zero
//!   extent).
//!
//! # Standalone compilation
//!
//! `ext/proofs/split-ranges` compiles this file on its own (`#[path = ...]`)
//! and proves the contract with Creusot. Keep this module self-contained: no
//! `crate::` items, no allocation, and only the `creusot` cfg for the
//! specifications.

#[cfg(creusot)]
use creusot_std::prelude::*;

/// Exact product of the first `n` entries of `shape`; one for `n <= 0`.
#[cfg(creusot)]
#[logic(open(self))]
#[variant(n)]
#[ensures(result >= 0)]
fn stride_prefix_product(shape: Seq<usize>, n: Int) -> Int {
    pearlite! {
        if n <= 0 {
            1
        } else {
            stride_prefix_product(shape, n - 1) * shape[n - 1]@
        }
    }
}

/// Write compact column-major strides for `shape` into `strides`.
///
/// Requires `strides.len() >= shape.len()`. On `Some(())`, entry `i` is the
/// exact product of the extents before `i` (one for `i == 0`) and every extent
/// and running product fits in `isize`. Returns `None` exactly when some extent
/// is greater than `isize::MAX`, or some non-empty prefix product is greater
/// than `isize::MAX` (including the product after the last extent).
#[cfg_attr(creusot, creusot_std::macros::requires(shape@.len() <= strides@.len()))]
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures(match result {
        Some(()) => (forall<i> 0 <= i && i < shape@.len()
                ==> shape@[i]@ <= isize::MAX@)
            && (forall<k> 1 <= k && k <= shape@.len()
                ==> stride_prefix_product(shape@, k) <= isize::MAX@)
            && (forall<i> 0 <= i && i < shape@.len()
                ==> (^strides)@[i]@ == stride_prefix_product(shape@, i)),
        None => (exists<i> 0 <= i && i < shape@.len()
                && shape@[i]@ > isize::MAX@)
            || (exists<k> 1 <= k && k <= shape@.len()
                && stride_prefix_product(shape@, k) > isize::MAX@),
    })
)]
#[deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::indexing_slicing
)]
pub(crate) fn checked_col_major_strides(shape: &[usize], strides: &mut [isize]) -> Option<()> {
    let mut stride: isize = 1;
    let mut index: usize = 0;
    #[cfg_attr(creusot, creusot_std::macros::invariant(index@ <= shape@.len()))]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(shape@.len() <= strides@.len())
    )]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(stride@ == stride_prefix_product(shape@, index@))
    )]
    #[cfg_attr(creusot, creusot_std::macros::invariant(stride@ >= 0))]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(forall<k> 0 <= k && k < index@
            ==> shape@[k]@ <= isize::MAX@)
    )]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(forall<k> 0 <= k && k <= index@
            ==> stride_prefix_product(shape@, k) <= isize::MAX@)
    )]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(forall<k> 0 <= k && k < index@
            ==> strides@[k]@ == stride_prefix_product(shape@, k))
    )]
    while index < shape.len() {
        #[expect(
            clippy::indexing_slicing,
            reason = "index < shape.len() is the loop condition; the Creusot proof discharges the bound"
        )]
        let extent_usize = shape[index];
        #[expect(
            clippy::indexing_slicing,
            reason = "index < shape.len() <= strides.len(); the Creusot proof discharges the bound"
        )]
        {
            strides[index] = stride;
        }
        #[cfg(creusot)]
        proof_assert!(strides@[index@]@ == stride_prefix_product(shape@, index@));
        #[cfg(creusot)]
        proof_assert!(forall<k> 0 <= k && k < index@
            ==> strides@[k]@ == stride_prefix_product(shape@, k));
        let extent = match isize::try_from(extent_usize) {
            Ok(extent) => {
                #[cfg(creusot)]
                proof_assert!(shape@[index@]@ <= isize::MAX@);
                extent
            }
            Err(_) => {
                #[cfg(creusot)]
                proof_assert!(shape@[index@]@ > isize::MAX@);
                return None;
            }
        };
        match stride.checked_mul(extent) {
            Some(next) => {
                stride = next;
                #[cfg(creusot)]
                proof_assert!(stride@ == stride_prefix_product(shape@, index@ + 1));
            }
            None => {
                #[cfg(creusot)]
                proof_assert!(stride_prefix_product(shape@, index@ + 1) > isize::MAX@);
                return None;
            }
        }
        index += 1;
    }
    Some(())
}

/// Proof client that re-states the full contract of
/// [`checked_col_major_strides`]. Deleting or weakening either the success or
/// the failure guarantee in the callee makes this client unprovable, so
/// `cargo creusot` itself catches a missing postcondition.
#[cfg(creusot)]
#[cfg_attr(creusot, creusot_std::macros::requires(shape@.len() <= strides@.len()))]
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures(match result {
        Some(()) => (forall<i> 0 <= i && i < shape@.len()
                ==> shape@[i]@ <= isize::MAX@)
            && (forall<k> 1 <= k && k <= shape@.len()
                ==> stride_prefix_product(shape@, k) <= isize::MAX@)
            && (forall<i> 0 <= i && i < shape@.len()
                ==> (^strides)@[i]@ == stride_prefix_product(shape@, i)),
        None => (exists<i> 0 <= i && i < shape@.len()
                && shape@[i]@ > isize::MAX@)
            || (exists<k> 1 <= k && k <= shape@.len()
                && stride_prefix_product(shape@, k) > isize::MAX@),
    })
)]
#[allow(dead_code)]
pub(crate) fn checked_col_major_strides_contract_client(
    shape: &[usize],
    strides: &mut [isize],
) -> Option<()> {
    checked_col_major_strides(shape, strides)
}
