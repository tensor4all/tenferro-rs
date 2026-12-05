//! High-level einsum with N-ary contraction tree optimization.
//!
//! This crate provides:
//!
//! - **String notation**: `"ij,jk->ik"` (NumPy/PyTorch compatible)
//! - **Ellipsis notation**: `"...ij,...jk->...ik"` with right-aligned
//!   equal-or-one broadcasting, plus programmatic [`EinsumNotation`]
//! - **Parenthesized notation**: `"ij,(jk,kl)->il"` respects user-specified
//!   contraction order via [`NestedEinsum`]
//! - **Integer label notation**: using `u32` labels
//! - **Repeated labels**: `"ii->i"` extracts diagonals, `"ii->"` traces, and
//!   `"i->ii"` embeds a vector on a diagonal
//! - **N-ary contraction**: Automatic or manual optimization of pairwise
//!   contraction order via [`ContractionTree`]
//! - **Tensordot sugar**: NumPy-style axis-pair contraction, implemented as
//!   contraction sugar rather than as a linear algebra API.
//! - **One call grammar (#2552)** on three layers, declared once in the
//!   operation registry (`docs/spec/generated/api-ops.md`):
//!
//!   | Layer | Traits | Spellings |
//!   |---|---|---|
//!   | concrete | [`EinsumOps`] on a slice/array/`Vec` of `AsView` inputs, [`TensordotOps`] | `[&a, &b].einsum(spec, exec)`, `.einsum_with(spec, &opts, exec)`, `.einsum_into(spec, &opts, exec, dest)` |
//!   | traced | [`TracedEinsumOps`] on `TraceContext`, [`TracedTensordotOps`] | `trace.einsum(&[&t1, &t2], spec)`, `t.tensordot(&u, axes)` |
//!   | eager (`autodiff`) | `EagerEinsumOps` on `EagerSession` | `sess.einsum(&[&x, &y], spec)` |
//!
//!   The spec is text, [`EinsumNotation`] or [`EinsumSubscripts`]; options
//!   ([`EinsumOptions`]) select the contraction order and per-operand
//!   conjugation. [`ConcreteEinsumPlan`] plans once and executes repeatedly.
//! - **Sliced einsum (#2676)**: [`SlicedEinsumPlan`] plans under a memory
//!   target ([`SliceOptions`]), using omeco's slicer, and runs one prepared
//!   tree per slice into an accumulator; an unmet target fails at planning.
//! - **Extension runtime**: traced einsum lowers to a registered tenferro
//!   extension runtime, keeping core op definitions small.
//!
//! # Cargo features
//!
//! | Feature | Enables |
//! |---|---|
//! | `autodiff` | The eager layer (`EagerEinsumOps`) and AD rules. Adds the `tenferro-ad` dependency. |
//! | `cuda` | CUDA execution through `tenferro-gpu`. |
//! | `full` (default) | Every kernel below: the union of the `dtype-*` and op-family features. |
//! | `dtype-f64`, `dtype-f32` | Real kernels. |
//! | `dtype-c64`, `dtype-c32` | Complex kernels; each turns on the real dtype of the same precision (`dtype-c64` turns on `dtype-f64`, `dtype-c32` turns on `dtype-f32`), because complex `abs`, `eigh` eigenvalues and `svd` singular values are real. |
//! | `dtype-i32`, `dtype-i64`, `dtype-bool` | Integer and boolean kernels. |
//! | `fused` | The fused elementwise executor (`tenferro-cpu-fused`). |
//! | `nn` | Softmax and fused-activation kernels. |
//! | `simd-math` | The vectorised `exp`/`log`/... kernels; off, the same op runs the scalar `libm` path (a performance trade, not a fallback). |
//!
//! The `dtype-*`, `fused`, `nn`, `simd-math` and `full` features have the same names as
//! `tenferro-cpu`'s and forward to it, so a consumer names the dtype, not the crate that owns the
//! kernel. This crate adds no kernels of its own: contraction runs in `tenferro-cpu`.
//! The kernel features only choose which kernels are compiled; they never touch the CPU
//! instruction set (SIMD is picked at run time). Tensor types and signatures do not depend on
//! them: creating a `c64` tensor always succeeds. Running a kernel that was compiled out returns
//! `Error::Unsupported` naming the missing feature; it never casts to another dtype and never
//! falls back to a slower path. A smaller build is explicit:
//! `default-features = false, features = ["dtype-f64"]`. `ledger` and `route-report` are not part
//! of `full`.
//!
//! For contractions without AD, use the concrete [`EinsumOps`] or
//! [`ConcreteEinsumPlan`] with an engine; they need no `autodiff`.
//!
//! # Examples
//!
//! ```
//! use tenferro_einsum::{ContractionTree, Subscripts};
//!
//! let subs = Subscripts::parse("ij,jk->ik").unwrap();
//! let tree = ContractionTree::optimize(&subs, &[&[2, 3], &[3, 4]]).unwrap();
//! assert_eq!(tree.step_count(), 1);
//! ```
//!
//! ```
//! use tenferro_cpu::CpuEngine;
//! use tenferro_einsum::EinsumOps;
//! use tenferro_tensor::Tensor;
//!
//! let a = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6])?;
//! let b = Tensor::from_vec_col_major(vec![3, 4], vec![1.0_f64; 12])?;
//! let mut backend = CpuEngine::serial();
//!
//! let out = [&a, &b].einsum("ij,jk->ik", &mut backend)?;
//! assert_eq!(out.shape(), &[2, 4]);
//! # Ok::<(), tenferro_tensor::Error>(())
//! ```
//!
//! ```
//! use tenferro_einsum::Subscripts;
//!
//! let trace = Subscripts::parse("ii->").unwrap();
//! let diagonal = Subscripts::parse("ii->i").unwrap();
//! let embedded = Subscripts::parse("i->ii").unwrap();
//! let higher_rank = Subscripts::parse("iij->ij").unwrap();
//!
//! assert!(trace.output.is_empty());
//! assert_eq!(diagonal.output, vec![b'i' as u32]);
//! assert_eq!(embedded.output, vec![b'i' as u32, b'i' as u32]);
//! assert_eq!(higher_rank.inputs[0], vec![b'i' as u32, b'i' as u32, b'j' as u32]);
//! ```
#![cfg_attr(docsrs, feature(doc_cfg))]
mod api;
mod binary_dot;
mod broadcast;
mod builder;
mod cache;
mod chunked;
mod concrete;
mod cpu_concrete;
mod eager;
#[cfg(feature = "autodiff")]
mod eager_ad;
mod ellipsis;
mod error;
mod extension;
mod family;
pub mod lowering;
mod optimize;
mod options;
mod planning;
pub mod prelude;
mod sampled;
mod sliced;
mod subscripts;
mod syntax;
mod tensordot;
mod traced;
#[cfg(test)]
mod typed_eager;
pub(crate) mod util;

#[cfg(feature = "autodiff")]
#[cfg_attr(docsrs, doc(cfg(feature = "autodiff")))]
pub use api::EagerEinsumOps;
pub use api::{EinsumOps, TensordotOps, TracedEinsumOps, TracedTensordotOps};
pub use concrete::ConcreteEinsumPlan;
pub use error::{Error, PlanningError, Result};
pub use extension::extension_module;
#[cfg(feature = "autodiff")]
pub use extension::semantic_ad_rules;
pub use family::EINSUM_EXTENSION_FAMILY_ID;
pub use optimize::EinsumOptimize;
pub use options::{ConjMask, EinsumInputs, EinsumOptions, EinsumSpec, Spec};
pub use planning::tree::{ContractionOptimizerOptions, ContractionTree};
pub use sampled::{
    SampleOptions, SampledEinsumPlan, SampledEinsumReport, SampledExecStats, SampledStepKind,
    SampledStepReport, Samples,
};
pub use sliced::{SliceOptions, SlicedEinsumPlan, SlicedEinsumReport};
pub use subscripts::{
    parse_einsum_notation, parse_einsum_subscripts, EinsumAxis, EinsumNotation, EinsumSubscripts,
};
pub use syntax::nested::NestedEinsum;
pub use syntax::subscripts::Subscripts;
pub use tensordot::TensorDotAxes;

#[cfg(test)]
mod concrete_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod typed_eager_tests;
