//! Creusot proof harness for `tenferro_tensor`'s contiguous mutable split
//! (#2682), `tenferro_tensor_core`'s shape count arithmetic (#3244), its
//! compact column-major stride arithmetic (#3482 part 1), and its reachable
//! offset and storage-bound arithmetic (#3482 part 2).
//!
//! The verified code is not a copy: this crate compiles the shipped modules
//! `crates/tenferro-tensor/src/types/split_ranges.rs`,
//! `crates/tenferro-tensor-core/src/shape_count.rs`,
//! `crates/tenferro-tensor-core/src/strides.rs`, and
//! `crates/tenferro-tensor-core/src/reachable.rs` directly, so the proved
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
//! `crates/tenferro-tensor-core/src/shape_count_tests.rs`), offsets and storage
//! bounds.
//!
//! # Verified boundary of the stride proof (#3482 part 1)
//!
//! Proved: `strides::checked_col_major_strides` writes `stride_prefix_product(shape, i)`
//! at each axis and returns `Some(())` iff every extent and every left-to-right
//! running product fits in `isize`. It returns `None` iff some extent exceeds
//! `isize::MAX` or some non-empty prefix product exceeds `isize::MAX`, including
//! an unrepresentable extent after a zero and an overflow before a later zero.
//! The public `col_major_strides` adapter (`StrideVec` sizing and error mapping)
//! is covered by ordinary tests in
//! `crates/tenferro-tensor-core/src/strides_tests.rs`.
//!
//! # Verified boundary of the reachable-bounds proof (#3482 part 2)
//!
//! Proved: `reachable::reachable_offset_range` returns no range for an empty
//! view (checked before any arithmetic), otherwise on success its endpoints
//! are the exact minimum and maximum of
//! `offset + Σ index[i] * stride[i]` over valid index vectors (attained by the
//! per-axis endpoint choices and bounding every valid index vector), and
//! failure is reported exactly when a checked conversion, product or addition
//! cannot be represented in `isize`. `reachable::validate_reachable_bounds`
//! requires `0 <= offset <= buffer_len` for empty views and
//! `0 <= min <= max < buffer_len` for nonempty views, with overflow reported
//! before the bound decision. Both functions have contract clients so a
//! deleted or weakened contract fails `cargo creusot`.
//!
//! Not proved: the `Result` adapters and the rank check before zipping in
//! `layout.rs` (ordinary tests in
//! `crates/tenferro-tensor-core/src/reachable_tests.rs`), and byte-range
//! overlap (#3482 part 3).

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

// Compact column-major strides: the arithmetic behind `col_major_strides`.
#[allow(dead_code)]
#[path = "../../../../crates/tenferro-tensor-core/src/strides.rs"]
mod strides;

// Reachable offsets and storage bounds: the arithmetic behind layout
// validation.
#[allow(dead_code)]
#[path = "../../../../crates/tenferro-tensor-core/src/reachable.rs"]
mod reachable;
