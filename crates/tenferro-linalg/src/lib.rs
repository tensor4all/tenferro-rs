//! Linear algebra operations for tenferro.
//!
//! This crate owns the graph-facing linalg op payloads, their runtime
//! registration, the CPU linalg kernels and the public linalg grammar
//! (#2552). Every operation is declared once in the operation registry and
//! offered on three layers with the same three spellings:
//!
//! | Layer | Trait | Receiver | Spellings |
//! |---|---|---|---|
//! | concrete | [`LinalgOps`] | anything that implements [`AsView`](tenferro_tensor::AsView): `Tensor`, `TensorRead`, `TypedTensor<T>`, `TypedTensorView<T>` | `a.svd(exec)`, `a.svd_with(&opts, exec)`, `a.solve_into(&b, exec, dest)` |
//! | traced | [`TracedLinalgOps`] | [`TracedTensor`](tenferro_runtime::TracedTensor) | `t.svd()`, `t.svd_with(&opts)` |
//! | eager (`autodiff`) | `EagerLinalgOps` | `EagerSession` | `sess.svd(&x)`, `sess.svd_with(&x, &opts)` |
//!
//! An operation has an options type (`SvdOptions`, `PinvOptions`, ...) only
//! when it has semantic options; `solve`, `lstsq`, `lu`, `eig`, `det`, `inv`
//! and the other operations without settings have neither an options type nor
//! a `_with` form;
//! factorizations return named structs ([`Svd`], [`Qr`], [`Lu`], ...) that are
//! destructured by field. The generated registry page
//! (`docs/spec/generated/api-ops.md`) lists the operations, their layout
//! handling, errors and omissions.
//!
//! An operation without options has no `_with` form and no options type:
//!
//! ```compile_fail,E0599
//! use tenferro_cpu::CpuEngine;
//! use tenferro_linalg::LinalgOps;
//! use tenferro_tensor::Tensor;
//!
//! let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0]).unwrap();
//! let _ = a.solve_with(&a, &mut CpuEngine::serial());
//! ```
//!
//! ```compile_fail,E0432
//! use tenferro_linalg::SolveOptions;
//! ```
//!
//! # Examples
//!
//! Traced: record, compile, run.
//!
//! ```
//! use tenferro_cpu::CpuEngine;
//! use tenferro_linalg::TracedLinalgOps;
//! use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};
//!
//! let trace = TraceContext::new();
//! let a = trace.from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
//! let l = a.cholesky()?;
//!
//! let program = GraphCompiler::new().compile(&l)?;
//! let mut backend = CpuEngine::serial();
//! let engine_id = tenferro_cpu::runtime_engine_id()?;
//! let mut builder = Runtime::builder();
//! builder.register_engine(tenferro_cpu::runtime_engine_registration(&backend)?)?;
//! builder.install_extension_module(tenferro_linalg::extension_module::<CpuEngine>(engine_id)?)?;
//! let runtime = builder.build()?;
//! let prepared = runtime.prepare(&program, &[], &[backend.target()])?;
//! let out = {
//!     let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut backend];
//!     runtime.run(&mut engines, &prepared, &[])?.pop().ok_or("no output")?
//! }
//! .into_tensor(&mut backend)?;
//! assert_eq!(out.shape(), &[2, 2]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Concrete, on a typed tensor; the result is typed too:
//!
//! ```
//! use tenferro_cpu::CpuEngine;
//! use tenferro_linalg::{LinalgOps, Svd, TriangularSolveOptions};
//! use tenferro_tensor::TypedTensor;
//!
//! let mut engine = CpuEngine::serial();
//! // Lower-triangular [[2, 0], [1, 1]] (column-major) and right-hand side.
//! let l = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![2.0, 1.0, 0.0, 1.0])?;
//! let b = TypedTensor::<f64>::from_vec_col_major(vec![2, 1], vec![4.0, 5.0])?;
//! let x = l.triangular_solve_with(&b, &TriangularSolveOptions::default(), &mut engine)?;
//! assert_eq!(x.host_data()?, &[2.0, 3.0]);
//!
//! let Svd { s, .. } = l.svd(&mut engine)?;
//! assert_eq!(s.shape(), &[2]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Cargo features
//!
//! | Feature | Enables |
//! |---|---|
//! | `autodiff` | The eager layer (`EagerLinalgOps`) and AD rules. Adds the `tenferro-ad` dependency. |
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
//! kernel. In this crate they gate the faer dispatch tables and the gauge canonicalisation.
//! The kernel features only choose which kernels are compiled; they never touch the CPU
//! instruction set (SIMD is picked at run time). Tensor types and signatures do not depend on
//! them: creating a `c64` tensor always succeeds. Running a kernel that was compiled out returns
//! `Error::Unsupported` naming the missing feature; it never casts to another dtype and never
//! falls back to a slower path. A smaller build is explicit:
//! `default-features = false, features = ["dtype-f64"]`. `ledger` and `route-report` are not part
//! of `full`.
//!
//! `autodiff` is not a heavy dependency switch: `tenferro-ad` is the crate that
//! owns `EagerSession`/`EagerTensor`, so an eager linalg surface without it
//! would save nothing and would only produce eager tensors whose linalg ops
//! fail on backward (#1972). For inference without AD, call the same
//! operations on concrete tensors through [`LinalgOps`], which needs no
//! `autodiff`.
//!
//! # Lanes
//!
//! A caller that splits one engine's threads into lanes and runs a different
//! factorization in each uses `CpuEngine::with_lanes`: every lane receives a
//! `&mut dyn Engine` that the ordinary grammar accepts, so the lane call is
//! `view.svd_with(&opts, lane)`. Each lane runs on its share of the engine's
//! thread budget and draws every output, workspace and gather buffer from the
//! caller's pool for that lane, so a lane that keeps its pool reaches zero
//! steady-state allocation for inputs without negative strides (a
//! negative-stride input is gathered once into the lane's pool). The dims and
//! strides of an operand of rank 9 or more are heap metadata, so such an
//! operand makes a few small allocations outside the pool per call.
//!
//! Only svd, svdvals, qr, eigh, eigvalsh and eigvals run in a lane; every other
//! operation returns `Unsupported` there (see the "Lanes" section of
//! `docs/guides/cpu-execution.md`).
//!
//! ```rust
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use tenferro_cpu::{linalg_interop::BufferPool, CpuEngine, Pool};
//! use tenferro_linalg::LinalgOps;
//! use tenferro_tensor::TypedTensor;
//!
//! let a = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![4.0, 0.0, 0.0, 9.0])?;
//! let b = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![3.0, 0.0, 0.0, 2.0])?;
//! let mut engine = CpuEngine::new(Pool::builder().threads(2).build()?);
//! let mut pools = [BufferPool::new(), BufferPool::new()];
//! let out = engine.with_lanes(&[1, 1], &mut pools, |lane_index, lane| {
//!     let input = if lane_index == 0 { &a } else { &b };
//!     input.eigvalsh(lane).and_then(|w| Ok(w.host_data()?.to_vec()))
//! })?;
//! assert_eq!(out[0].as_ref().ok(), Some(&vec![4.0, 9.0]));
//! assert_eq!(out[1].as_ref().ok(), Some(&vec![2.0, 3.0]));
//! # Ok(())
//! # }
//! ```

// A misaligned pointer handed to a CUDA library is undefined behaviour and
// fails only on some library versions: `cuDoubleComplex` is `double2`, which
// CUDA declares `__align__(16)`, while `num_complex::Complex64` is 8-aligned,
// so casting `&Complex64` to `*const cuDoubleComplex` produced a pointer
// cuBLAS >= 12.9 faults on (issue #1870). Deny the whole cast class at this
// FFI boundary rather than re-auditing it by hand.
#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(clippy::cast_ptr_alignment)]

// Every linalg kernel is a float or complex kernel (`dtype-c64` implies `dtype-f64`, `dtype-c32`
// implies `dtype-f32`). With neither float feature selected every dispatch arm is compiled out
// and the dispatch code has no type to infer (#2915), so say so instead of failing inside it.
#[cfg(not(any(feature = "dtype-f32", feature = "dtype-f64")))]
compile_error!(
    "tenferro-linalg needs at least one of the `dtype-f32` / `dtype-f64` features \
     (`dtype-c32` / `dtype-c64` imply them): every linalg kernel is a float or complex kernel"
);

#[cfg(feature = "autodiff")]
mod ad;
mod api;
pub mod backend;
mod cpu;
mod dtype;
#[cfg(feature = "autodiff")]
mod eager_composites;
#[cfg(feature = "autodiff")]
mod eager_ext;
mod eig_normalize;
pub mod error;
mod extension;
mod flags;
mod full_piv_lu;
#[cfg(feature = "cuda")]
mod gpu;
#[cfg(any(feature = "cuda", feature = "rocm"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "cuda", feature = "rocm"))))]
pub mod gpu_provider;
mod householder;
mod lane;
mod options;
pub mod prelude;
mod rank_revealing_qr;
mod results;
/// Binary einsum contraction on ROCm through rocBLAS GEMM (#2489 M4).
#[cfg(feature = "rocm")]
pub mod rocm_contract;
/// Complex FFT on ROCm through rocFFT (#2489 M5).
#[cfg(feature = "rocm")]
pub mod rocm_fft;
mod scalar;
mod tensor_ext;
mod traced;
mod validation;

#[cfg(feature = "autodiff")]
pub use ad::semantic_ad_rules;
#[cfg(feature = "autodiff")]
pub use ad::support::{
    all_linalg_ad_support, linalg_ad_support, LinalgAdModeSupport, LinalgAdOpKind,
    LinalgAdOutputSupport, LinalgAdRoute, LinalgAdRuleSupport, LinalgAdSupport,
};
#[cfg(feature = "autodiff")]
#[cfg_attr(docsrs, doc(cfg(feature = "autodiff")))]
pub use api::EagerLinalgOps;
pub use api::{LinalgOps, LinalgRepr, TracedLinalgOps};
pub use backend::LinalgBackend;
pub use eig_normalize::normalize_eig_vectors;
pub use error::{Error, Result};
pub use extension::{extension_module, LINALG_EXTENSION_FAMILY_ID};

/// Whether the loaded cuSOLVER can diagonalise a whole batch of Hermitian
/// matrices in one launch.
///
/// This is the capability [`EighBatchPolicy::RequireBatched`] needs, exposed so
/// a caller can branch before the call instead of catching the error. `Ok(true)`
/// means `cusolverDnXsyevBatched` is callable for
/// [`EighDriver::Auto`]/[`EighDriver::DivideAndConquer`] on a batch of more than
/// one matrix; `Ok(false)` means the loaded cuSOLVER lacks it, and `eigh` keeps
/// today's per-matrix loop unless the caller asks for
/// [`EighBatchPolicy::RequireBatched`].
///
/// The answer follows the process-wide cuSOLVER library, which is loaded once
/// and never reloaded, so the same value is reported for the life of the
/// process.
///
/// # Examples
///
/// ```rust
/// # #[cfg(feature = "cuda")] {
/// use tenferro_linalg::{cuda_batched_eigh_available, EighBatchPolicy, EighOptions};
///
/// // Branch ahead of the call: promise one launch per batch only when the
/// // capability is really there.
/// let policy = match cuda_batched_eigh_available() {
///     Ok(true) => EighBatchPolicy::RequireBatched,
///     // A loaded library without the entry point, or no cuSOLVER at all.
///     Ok(false) | Err(_) => EighBatchPolicy::AllowPerMatrixFallback,
/// };
/// let options = EighOptions::default().batch_policy(policy);
/// assert_eq!(options.batch_policy, policy);
/// # }
/// ```
///
/// # Errors
///
/// Returns [`tenferro_tensor::Error::IoSource`] (with the typed
/// `CudaLibraryLoadError`) when the cuSOLVER shared library, or a symbol this
/// crate requires from it, cannot be loaded, and
/// [`tenferro_tensor::Error::BackendFailure`] when the loaded library cannot
/// create its handle — `cusolverDnCreate`, or the parameter object
/// `cusolverDnCreateParams` — so a driver that is present but unusable is
/// reported, not hidden behind a capability answer. A missing batched entry
/// point is not an error: it is the `Ok(false)` answer.
#[cfg(feature = "cuda")]
#[cfg_attr(docsrs, doc(cfg(feature = "cuda")))]
pub fn cuda_batched_eigh_available() -> tenferro_tensor::Result<bool> {
    gpu::batched_eigh_available()
}
pub use flags::{Diag, KeepDims, MatOp, Side, SvdShape, Uplo};
pub use full_piv_lu::{FullPivLuTruncated, FullPivLuTruncation};
pub use householder::HouseholderQr;
pub use options::{
    CholeskyOptions, EighBatchPolicy, EighDriver, EighGauge, EighOptions, EigvalshOptions,
    NormOptions, NormOrd, PinvOptions, QrGauge, QrOptions, SvdDriver, SvdGauge, SvdOptions,
    SvdvalsOptions, TriangularSolveOptions, DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
};
pub use rank_revealing_qr::{RankRevealingQrOptions, RankRevealingQrResult};
pub use results::{Eig, Eigh, FullPivLu, Lu, LuFactor, LuFactorSolve, Qr, Slogdet, Svd};
pub use scalar::LinalgScalar;
pub(crate) use tensor_ext::{OwnedLinalg, ReadLinalg};
