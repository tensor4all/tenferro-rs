//! Allocation-free element-count arithmetic for shapes (#3244).
//!
//! Both helpers return `Some(count)` when the count is representable in
//! `usize` and `None` on overflow. The crate's `Result` helpers in `lib.rs`
//! are thin adapters that map `None` to `ValidationError::IntegerOverflow`.
//!
//! # Model
//!
//! A shape is the sequence `shape@` of its extents read as mathematical
//! integers. `prefix_product(shape@, n)` is the exact (unbounded) product of
//! its first `n` extents, with the empty product equal to one. The contracts
//! below are stated against that model, so a wrapped or saturated count cannot
//! satisfy them:
//!
//! - [`checked_product`] multiplies left to right. It returns the exact
//!   product when every prefix product fits in `usize`, and `None` exactly
//!   when some prefix product exceeds `usize::MAX`. This order-sensitive
//!   behavior is what existing callers rely on: `[usize::MAX, 2, 0]` fails.
//! - [`checked_logical_element_count`] is zero when any extent is zero (so
//!   `[usize::MAX, 2, 0]` counts zero elements). Otherwise it is the exact
//!   product when that is at most `usize::MAX`, and `None` when it is not. No
//!   precondition assumes the product fits.
//!
//! # Standalone compilation
//!
//! `ext/proofs/split-ranges` compiles this file on its own (`#[path = ...]`)
//! and proves the contracts with Creusot. Keep this module self-contained: no
//! `crate::` items, no allocation, and only the `creusot` cfg for the
//! specifications. Compact strides live in `strides.rs` (#3482 part 1); offsets
//! and storage bounds are outside this proof.

#[cfg(creusot)]
use creusot_std::prelude::*;

/// Exact product of the first `n` entries of `shape`; one for `n <= 0`.
#[cfg(creusot)]
#[logic(open(self))]
#[variant(n)]
#[ensures(result >= 0)]
fn prefix_product(shape: Seq<usize>, n: Int) -> Int {
    pearlite! {
        if n <= 0 {
            1
        } else {
            prefix_product(shape, n - 1) * shape[n - 1]@
        }
    }
}

/// Lemma: with every extent at least one, prefix products never decrease, so
/// the whole product bounds every prefix product.
#[cfg(creusot)]
#[logic]
#[requires(0 <= n && n <= shape.len())]
#[requires(forall<k> 0 <= k && k < shape.len() ==> shape[k]@ >= 1)]
#[ensures(forall<k> 0 <= k && k <= n ==> prefix_product(shape, k) <= prefix_product(shape, n))]
#[variant(n)]
fn prefix_product_monotone(shape: Seq<usize>, n: Int) {
    pearlite! {
        if n > 0 {
            prefix_product_monotone(shape, n - 1);
        }
    }
}

/// Left-to-right checked product of `shape`.
///
/// Returns `None` exactly when some prefix product exceeds `usize::MAX`;
/// otherwise the exact product. The empty product is one.
#[cfg_attr(creusot, creusot_std::macros::ensures(shape@.len() == 0 ==> result == Some(1usize)))]
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures(match result {
        Some(count) => count@ == prefix_product(shape@, shape@.len())
            && forall<k> 0 <= k && k <= shape@.len()
                ==> prefix_product(shape@, k) <= usize::MAX@,
        None => exists<k> 0 <= k && k <= shape@.len()
            && prefix_product(shape@, k) > usize::MAX@,
    })
)]
#[deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
pub(crate) fn checked_product(shape: &[usize]) -> Option<usize> {
    let mut product: usize = 1;
    let mut index: usize = 0;
    #[cfg_attr(creusot, creusot_std::macros::invariant(index@ <= shape@.len()))]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(product@ == prefix_product(shape@, index@))
    )]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(forall<k> 0 <= k && k <= index@
            ==> prefix_product(shape@, k) <= usize::MAX@)
    )]
    while index < shape.len() {
        #[expect(
            clippy::indexing_slicing,
            reason = "index < shape.len() is the loop condition; the Creusot proof discharges the bound"
        )]
        let extent = shape[index];
        match product.checked_mul(extent) {
            Some(next) => product = next,
            None => {
                #[cfg(creusot)]
                proof_assert!(prefix_product(shape@, index@ + 1) > usize::MAX@);
                return None;
            }
        }
        index += 1;
    }
    Some(product)
}

/// Number of elements of a tensor with this shape.
///
/// Zero when any extent is zero, whatever the other extents are; otherwise the
/// exact product, or `None` when it exceeds `usize::MAX`.
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures((exists<k> 0 <= k && k < shape@.len() && shape@[k]@ == 0)
        ==> result == Some(0usize))
)]
#[cfg_attr(
    creusot,
    creusot_std::macros::ensures((forall<k> 0 <= k && k < shape@.len() ==> shape@[k]@ != 0)
        ==> match result {
            Some(count) => count@ == prefix_product(shape@, shape@.len()),
            None => prefix_product(shape@, shape@.len()) > usize::MAX@,
        })
)]
#[deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
pub(crate) fn checked_logical_element_count(shape: &[usize]) -> Option<usize> {
    let mut index: usize = 0;
    #[cfg_attr(creusot, creusot_std::macros::invariant(index@ <= shape@.len()))]
    #[cfg_attr(
        creusot,
        creusot_std::macros::invariant(forall<k> 0 <= k && k < index@ ==> shape@[k]@ != 0)
    )]
    while index < shape.len() {
        #[expect(
            clippy::indexing_slicing,
            reason = "index < shape.len() is the loop condition; the Creusot proof discharges the bound"
        )]
        let extent = shape[index];
        if extent == 0 {
            return Some(0);
        }
        index += 1;
    }
    #[cfg(creusot)]
    proof_assert!(
        prefix_product_monotone(shape@, shape@.len());
        forall<k> 0 <= k && k <= shape@.len()
            ==> prefix_product(shape@, k) <= prefix_product(shape@, shape@.len())
    );
    checked_product(shape)
}
