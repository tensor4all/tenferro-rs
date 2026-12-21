//! Creusot proof harness for `tenferro_tensor`'s contiguous mutable split
//! (#2682) and `tenferro_tensor_core`'s shape count arithmetic (#3244).
//!
//! The verified code is not a copy: this crate compiles the shipped modules
//! `crates/tenferro-tensor/src/types/split_ranges.rs` and
//! `crates/tenferro-tensor-core/src/shape_count.rs` directly, so the proved
//! contracts are the ones the kernels run against. Proving the whole
//! `tenferro-tensor` crate is not an option today because its derived
//! `PartialEq`/`Debug` impls need `DeepModel` under `cfg(creusot)`, which is
//! outside this change's scope.
//!
//! Run `cargo creusot` from this directory (Creusot 0.15, toolchain pinned in
//! `.github/workflows/creusot-proof.yml`); every obligation must be discharged.
//!
//! # Verified boundary of the count proof (#3244)
//!
//! Proved: `shape_count::checked_product` returns the exact product iff every
//! left-to-right prefix product fits in `usize` (else `None`; the empty
//! product is one), and `shape_count::checked_logical_element_count` returns
//! zero for any zero extent, otherwise the exact product or `None` when it
//! exceeds `usize::MAX`, with no precondition that it fits. Indexing and
//! arithmetic in both are proved panic-free. The workflow also checks that a
//! mutant without the zero precheck is rejected.
//!
//! Not proved: the `Result` adapters (ordinary tests in
//! `crates/tenferro-tensor-core/src/shape_count_tests.rs`), strides, offsets
//! and storage bounds. Next candidate: stride representability in
//! `col_major_strides`.

// The included module's specifications only name `creusot_std` under
// `cfg(creusot)`; this keeps the dependency used in a plain `cargo build`.
use creusot_std as _;

// The included module has no callers here: Creusot emits a verification
// condition per contract, so the functions need not be reachable.
#[allow(dead_code)]
#[path = "../../../../crates/tenferro-tensor/src/types/split_ranges.rs"]
mod split_ranges;

// Exact element counts: the left-to-right checked product and the logical
// count (zero for any zero extent). The crate's `Result` adapters in
// `crates/tenferro-tensor-core/src/lib.rs` only map `None` to
// `ValidationError::IntegerOverflow` and are covered by ordinary tests.
#[allow(dead_code)]
#[path = "../../../../crates/tenferro-tensor-core/src/shape_count.rs"]
mod shape_count;
