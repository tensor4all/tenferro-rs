//! FFT extension operations for tenferro.
//!
//! This crate is an out-of-tree `ExtensionOp` package with an explicit
//! [`FftBackend`] capability. [`tenferro_cpu::CpuEngine`] implements the
//! capability through RustFFT. With the `cuda` feature,
//! `tenferro_gpu::cuda::CudaEngine` executes the
//! supported F32/F64/C32/C64 operations through dynamically loaded cuFFT
//! without implicit transfers or CPU fallback. The vendor call synchronizes at
//! the cuFFT FFI boundary; subsequent CUDA postprocessing and explicit download
//! remain stream-managed. Backend choice remains explicit.
//!
//! Every operation is declared once in the operation registry (#2552) and
//! offered on three layers; concrete calls also accept caller-owned destinations:
//!
//! | Layer | Trait | Receiver | Spellings |
//! |---|---|---|---|
//! | concrete | [`FftOps`] | anything that implements [`AsView`] | `x.fft(exec)`, `x.fft_with(&opts, exec)`, `x.fft_into(&opts, exec, dest)` |
//! | traced | [`TracedFftOps`] | [`TracedTensor`] | `t.fft()`, `t.fft_with(&opts)` |
//! | eager (`autodiff`) | `EagerFftOps` | `EagerSession` | `sess.fft(&x)`, `sess.fft_with(&x, &opts)` |
//!
//! The operations are `fft`, `ifft`, `rfft`, `irfft` ([`FftOptions`]: `n`,
//! `axis`, `norm`) and `fftn`, `ifftn`, `rfftn`, `irfftn` ([`FftnOptions`]:
//! `shape`, `axes`, `norm`). Two exceptions keep their own shape: the
//! consuming eager transforms `sess.fft_in_place(x, &opts)` /
//! `sess.ifft_in_place(x, &opts)` (E01) and the plan-cache owner
//! [`FftExecutor`] (`executor.fft_with(&x, &opts, exec)` and
//! `executor.fft_into(&x, &opts, exec, dest)`, E02). Only
//! `Dest::Overwrite` is supported. Reusing an executor and engine avoids Rust
//! heap allocation for warmed compact tensors in plain host storage while the
//! plans, scratch and multi-axis intermediates fit their cache/pool limits.
//! The generated
//! page `docs/spec/generated/api-ops.md` lists layout handling, errors and
//! omissions per operation.
//!
//! # Cargo features
//!
//! | Feature | Enables |
//! |---|---|
//! | `autodiff` | The eager layer (`EagerFftOps`) and AD rules. Adds the `tenferro-ad` dependency. |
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
//! kernel. The FFT kernels of this crate are not gated in this phase; the features select the CPU engine's kernels.
//! The kernel features only choose which kernels are compiled; they never touch the CPU
//! instruction set (SIMD is picked at run time). Tensor types and signatures do not depend on
//! them: creating a `c64` tensor always succeeds. Running a kernel that was compiled out returns
//! `Error::Unsupported` naming the missing feature; it never casts to another dtype and never
//! falls back to a slower path. A smaller build is explicit:
//! `default-features = false, features = ["dtype-f64"]`. `ledger` and `route-report` are not part
//! of `full`.
//!
//! For transforms without AD, use [`FftOps`] on concrete tensors; it needs no
//! `autodiff`.
//!
//! # N-dimensional transforms
//!
//! `fftn`, `ifftn`, `rfftn` and `irfftn` transform every axis in
//! [`FftnOptions::axes`] (empty selects them as NumPy does). One declared
//! axis is the ordinary one-axis transform: it runs the same single backend
//! call, so `fftn` over `[axis]` equals `fft` along `axis`.
//!
//! The normalization of [`FftNorm`] is applied once to the whole transform, not
//! once per axis: the transform over axes with `P = prod(shape over axes)` is
//! scaled by `1 / P` in the direction that `Backward`/`Forward` selects, and by
//! `1 / sqrt(P)` on both sides for `Ortho`. That is also the composition of the
//! one-axis transforms, whose per-axis factors multiply to the same single
//! factor.
//!
//! With the `cuda` feature, each axis is one `cufftPlanMany` transform of that
//! one-dimensional length, run over the resident tensor; an n-dimensional
//! request therefore uses one cuFFT plan per axis and never transfers the
//! intermediate spectra. A single multi-dimensional cuFFT plan is not used yet.
//!
//! # Examples
//!
//! Traced: record, compile, run.
//!
//! ```
//! use num_complex::Complex64;
//! use tenferro_cpu::CpuEngine;
//! use tenferro_fft::TracedFftOps;
//! use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};
//!
//! let trace = TraceContext::new();
//! let x = trace.from_vec_col_major(
//!     vec![4],
//!     vec![
//!         Complex64::new(1.0, 0.0),
//!         Complex64::new(2.0, 0.0),
//!         Complex64::new(3.0, 0.0),
//!         Complex64::new(4.0, 0.0),
//!     ],
//! )?;
//! let y = x.fft()?;
//!
//! let program = GraphCompiler::new().compile(&[&y], &[])?;
//! let mut engine = CpuEngine::serial();
//! let engine_id = tenferro_cpu::runtime_engine_id()?;
//! let mut builder = Runtime::builder();
//! builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
//! builder.install_extension_module(tenferro_fft::extension_module::<CpuEngine>(engine_id)?)?;
//! let runtime = builder.build()?;
//! let prepared = runtime.prepare(&program, &[], &[engine.target()])?;
//! let out = {
//!     let mut engines: [&mut dyn ExecutionEngine; 1] = [&mut engine];
//!     runtime.run(&mut engines, &prepared, &[])?.pop().ok_or("no output")?
//! }
//! .into_tensor(&mut engine)?;
//! assert_eq!(out.shape(), &[4]);
//! assert_eq!(out.as_slice::<Complex64>()?[0], Complex64::new(10.0, 0.0));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Concrete, with options and a caller-owned destination:
//!
//! ```
//! use num_complex::Complex64;
//! use tenferro_cpu::CpuEngine;
//! use tenferro_fft::{FftNorm, FftOps, FftOptions};
//! use tenferro_tensor::{Dest, Tensor};
//!
//! let x = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0])?;
//! let mut engine = CpuEngine::serial();
//! let mut out = x.fft(&mut engine)?;
//! assert_eq!(out.as_slice::<Complex64>()?[0], Complex64::new(10.0, 0.0));
//!
//! let ortho = x.fft_with(&FftOptions::default().norm(FftNorm::Ortho), &mut engine)?;
//! assert_eq!(ortho.as_slice::<Complex64>()?[0], Complex64::new(5.0, 0.0));
//! x.fft_into(&FftOptions::default().norm(FftNorm::Ortho), &mut engine, Dest::overwrite(&mut out))?;
//! assert_eq!(out.as_slice::<Complex64>()?[0], Complex64::new(5.0, 0.0));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Optional FFTW provider
//!
//! With the off-by-default `fftw` feature, load the separately installed FFTW
//! runtime with [`Fftw::load`](https://docs.rs/tenferro-fft/latest/tenferro_fft/struct.Fftw.html)
//! and install it on the CPU engine that will execute the FFT. FFTW is licensed
//! under GPL-2.0-or-later, with commercial licenses available. Runtime loading
//! does not by itself exempt a combined work from the GPL. Evaluate FFTW's
//! license terms before distributing software that enables the FFTW provider.
#![cfg_attr(docsrs, feature(doc_cfg))]

use std::any::Any;
use std::hash::Hasher;
use std::num::NonZeroUsize;
use std::sync::Arc;

#[cfg(feature = "autodiff")]
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticExtensionRegistryError,
    SemanticExtensionRuleSet, SemanticLinearTransposeRequest, SemanticLinearTransposeRule,
    SemanticLinearizeRequest, SemanticLinearizeResult, SemanticLinearizeRule,
    SemanticPrimalVjpRequest, SemanticPrimalVjpRule,
};
use tenferro_cpu::with_cpu_engine;
use tenferro_extension_macros::define_extension_runtime;
#[cfg(feature = "cuda")]
use tenferro_gpu::cuda::raw::with_cuda_engine;
#[cfg(feature = "cuda")]
use tenferro_gpu::cuda::CudaEngine;
use tenferro_runtime::extension::{
    apply, ExtensionCacheStore, ExtensionExecutionContext, ExtensionOp,
};
#[cfg(feature = "autodiff")]
use tenferro_runtime::program::{CoreSemanticOp, ProgramValue, SemanticProgramBuilder};
use tenferro_runtime::SymDim;
use tenferro_runtime::{Error, ErrorPhase, Result, TracedTensor};
use tenferro_tensor::{AsView, CacheStats, DType, Engine, ErrorKind, Tensor, TensorRead};
#[cfg(feature = "autodiff")]
use tenferro_tensor::{PadConfig, SliceConfig};

mod api;
mod cache;
#[cfg(feature = "fftw")]
mod fftw;
#[cfg(feature = "fftw")]
#[cfg_attr(docsrs, doc(cfg(feature = "fftw")))]
pub use fftw::{Fftw, FftwError, FftwPlanning};
mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "autodiff")]
mod eager_ext;
#[cfg(feature = "autodiff")]
mod eager_in_place;
mod executor_into;
mod options;
pub mod prelude;
pub mod provider;
mod spec;

#[cfg(feature = "autodiff")]
#[cfg_attr(docsrs, doc(cfg(feature = "autodiff")))]
pub use api::EagerFftOps;
pub use api::{FftOps, FftRepr, FftScalar, TracedFftOps};
pub use cache::{
    fft_plan_cache_selector, FftPlanCache, DEFAULT_FFT_PLAN_CACHE_CAPACITY, FFT_PLAN_CACHE_NAME,
};
#[cfg(feature = "autodiff")]
#[cfg_attr(docsrs, doc(cfg(feature = "autodiff")))]
pub use eager_in_place::EagerFftInPlaceError;
pub use options::{DhtOptions, DhtnOptions, FftOptions, FftnOptions, R2rOptions, R2rnOptions};
use provider::{FftBackend, FftExecutionCache};
pub use spec::{FftNorm, FftOperation, FftPlanSpec, R2rKind, R2rNorm};

/// Extension family id used by the tenferro FFT extension.
///
/// # Examples
///
/// ```
/// assert_eq!(
///     tenferro_fft::FFT_EXTENSION_FAMILY_ID,
///     "tenferro-fft.fft.v1"
/// );
/// ```
pub const FFT_EXTENSION_FAMILY_ID: &str = "tenferro-fft.fft.v1";

/// Reusable concrete FFT executor with an explicitly owned backend-neutral cache.
///
/// Use this executor for repeated concrete FFT calls that should reuse backend
/// plans (exception E02). The [`FftOps`] methods stay
/// one-shot and do not retain hidden process-global, thread-local, or
/// backend-owned plan state between calls.
///
/// Every allocating transform takes the same input as its `_into` twin: any
/// [`AsView`], so an owned [`Tensor`], a borrowed [`TensorRead`], a
/// `TypedTensor<T>`/`TypedTensorView<T>` or a reference to any of them. A
/// borrowed view that is not compact column-major is staged once into compact
/// storage before the backend call, as the `_into` forms do. No plan key holds
/// an input stride, so a staged view reuses the plan of the compact tensor it
/// stages to.
#[derive(Default)]
pub struct FftExecutor {
    plans: FftPlanCache,
}

impl FftExecutor {
    /// Create an executor from a caller-configured FFT execution cache.
    pub fn new(plans: FftPlanCache) -> Self {
        Self { plans }
    }

    /// Inspect the owned backend-neutral FFT cache.
    pub const fn plan_cache(&self) -> &FftPlanCache {
        &self.plans
    }

    /// Mutably inspect or configure the owned backend-neutral FFT cache.
    pub fn plan_cache_mut(&mut self) -> &mut FftPlanCache {
        &mut self.plans
    }

    /// Snapshot aggregate statistics for every backend cache namespace.
    pub fn cache_stats(&self) -> CacheStats {
        self.plans.stats()
    }

    /// Remove every retained backend plan or workspace from this executor.
    pub fn clear_cache(&mut self) {
        self.plans.clear();
    }

    fn one_axis_with<X: AsView + ?Sized>(
        &mut self,
        op: &'static str,
        operation_of: fn(&'static str, DType) -> tenferro_tensor::Result<FftOperation>,
        input: &X,
        opts: &FftOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        let input = input.as_read();
        let lengths = opts.n.map(|n| [n]);
        self.execute_nd(
            op,
            operation_of(op, input.dtype())?,
            input,
            lengths.as_ref().map(<[usize; 1]>::as_slice),
            &[opts.axis],
            "n",
            opts.norm,
            exec,
        )
    }

    fn n_axes_with<X: AsView + ?Sized>(
        &mut self,
        op: &'static str,
        operation_of: fn(&'static str, DType) -> tenferro_tensor::Result<FftOperation>,
        input: &X,
        opts: &FftnOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        let input = input.as_read();
        let axes = opts.resolved_axes(input.shape().len());
        self.execute_nd(
            op,
            operation_of(op, input.dtype())?,
            input,
            opts.shape.as_deref(),
            &axes,
            "shape",
            opts.norm,
            exec,
        )
    }

    /// [`FftOps::fft`] (complex, or full spectrum of a real input) reusing this
    /// executor's plans. Bit-identical to `FftOps::fft_with` on the same input.
    ///
    /// # Errors
    ///
    /// As [`FftOps::fft`]: `Validation` for an invalid `axis`/`n`,
    /// `Unsupported` for an unsupported dtype or an engine without an FFT
    /// capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftOptions};
    /// use tenferro_tensor::{Tensor, TypedTensor};
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = executor.fft_with(&x, &FftOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<Complex64>()?[0], Complex64::new(10.0, 0.0));
    /// assert!(executor.cache_stats().entries > 0);
    /// // A typed input takes the same call and reuses the same plan.
    /// let typed = TypedTensor::<f64>::from_vec_col_major(vec![4], vec![1.0, 2.0, 3.0, 4.0])?;
    /// let entries = executor.cache_stats().entries;
    /// let z = executor.fft_with(&typed, &FftOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(z.as_slice::<Complex64>()?, y.as_slice::<Complex64>()?);
    /// assert_eq!(executor.cache_stats().entries, entries);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn fft_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &FftOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        self.one_axis_with(
            "FftExecutor::fft_with",
            concrete_fft_operation,
            input,
            opts,
            exec,
        )
    }

    /// [`FftOps::ifft`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::ifft`]: `Validation` for an invalid `axis`/`n`,
    /// `Unsupported` for an unsupported dtype or an engine without an FFT
    /// capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(
    ///     vec![2],
    ///     vec![Complex64::new(3.0, 0.0), Complex64::new(-1.0, 0.0)],
    /// )?;
    /// let y = executor.ifft_with(&x, &FftOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<Complex64>()?[1], Complex64::new(2.0, 0.0));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn ifft_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &FftOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        self.one_axis_with(
            "FftExecutor::ifft_with",
            concrete_ifft_operation,
            input,
            opts,
            exec,
        )
    }

    /// [`FftOps::rfft`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::rfft`]: `Validation` for an invalid `axis`/`n` or a
    /// non-real input, `Unsupported` for an unsupported dtype or an engine
    /// without an FFT capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = executor.rfft_with(&x, &FftOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.shape(), &[3]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn rfft_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &FftOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        self.one_axis_with(
            "FftExecutor::rfft_with",
            concrete_rfft_operation,
            input,
            opts,
            exec,
        )
    }

    /// [`FftOps::irfft`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::irfft`]: `Validation` for an invalid `axis`/`n` or a
    /// complex input, `Unsupported` for an unsupported dtype or an engine
    /// without an FFT capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(
    ///     vec![3],
    ///     vec![Complex64::new(10.0, 0.0), Complex64::new(0.0, 0.0), Complex64::new(-2.0, 0.0)],
    /// )?;
    /// let y = executor.irfft_with(&x, &FftOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.shape(), &[4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn irfft_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &FftOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        self.one_axis_with(
            "FftExecutor::irfft_with",
            concrete_irfft_operation,
            input,
            opts,
            exec,
        )
    }

    /// [`FftOps::fftn`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::fftn`]: `Validation` for an invalid `axes`/`shape`/`n`,
    /// `Unsupported` for an unsupported dtype or an engine without an N-d FFT
    /// capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftnOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = executor.fftn_with(&x, &FftnOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<Complex64>()?[0], Complex64::new(10.0, 0.0));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn fftn_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &FftnOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        self.n_axes_with(
            "FftExecutor::fftn_with",
            concrete_fft_operation,
            input,
            opts,
            exec,
        )
    }

    /// [`FftOps::ifftn`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::ifftn`]: `Validation` for an invalid `axes`/`shape`/`n`,
    /// `Unsupported` for an unsupported dtype or an engine without an N-d FFT
    /// capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftnOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![1, 2], vec![Complex64::new(3.0, 0.0), Complex64::new(-1.0, 0.0)])?;
    /// let y = executor.ifftn_with(&x, &FftnOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<Complex64>()?[1], Complex64::new(2.0, 0.0));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn ifftn_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &FftnOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        self.n_axes_with(
            "FftExecutor::ifftn_with",
            concrete_ifft_operation,
            input,
            opts,
            exec,
        )
    }

    /// [`FftOps::rfftn`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::rfftn`]: `Validation` for an invalid `axes`/`shape`/`n` or a
    /// non-real input, `Unsupported` for an unsupported dtype or an engine
    /// without an N-d FFT capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftnOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![2, 4], vec![1.0_f64; 8])?;
    /// let y = executor.rfftn_with(&x, &FftnOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.shape(), &[2, 3]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn rfftn_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &FftnOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        self.n_axes_with(
            "FftExecutor::rfftn_with",
            concrete_rfft_operation,
            input,
            opts,
            exec,
        )
    }

    /// [`FftOps::irfftn`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::irfftn`]: `Validation` for an invalid `axes`/`shape`/`n` or a
    /// complex input, `Unsupported` for an unsupported dtype or an engine
    /// without an N-d FFT capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, FftnOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let mut spectrum = vec![Complex64::new(0.0, 0.0); 6];
    /// spectrum[0] = Complex64::new(8.0, 0.0);
    /// let x = Tensor::from_vec_col_major(vec![2, 3], spectrum)?;
    /// let y = executor.irfftn_with(&x, &FftnOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<f64>()?, &[1.0; 8]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn irfftn_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &FftnOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        self.n_axes_with(
            "FftExecutor::irfftn_with",
            concrete_irfft_operation,
            input,
            opts,
            exec,
        )
    }

    /// [`FftOps::r2r`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::r2r`]: `Validation` for an invalid `axis`/`n` (including
    /// `DctI` with length `< 2`), `Unsupported` for an unsupported dtype or an
    /// engine without R2R capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, R2rKind, R2rOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0])?;
    /// let y = executor.r2r_with(&x, &R2rOptions::default().kind(R2rKind::DctI), &mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<f64>()?, &[4.0, -2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn r2r_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &R2rOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        let input = input.as_read();
        let lengths = opts.n.map(|n| [n]);
        let fft_op = validated_r2r_op(
            "FftExecutor::r2r_with",
            &[opts.kind],
            Some(input.dtype()),
            input.shape().len(),
            Some(input.shape()),
            lengths.as_ref().map(<[usize; 1]>::as_slice),
            "n",
            &[opts.axis],
            opts.norm,
        )?;
        with_fft_exec_session(exec, "FftExecutor::r2r_with", |backend| {
            execute_fft_op(
                &fft_op,
                &input,
                backend,
                FftExecutionCache::caller_owned(&mut self.plans),
            )
        })
    }

    /// [`FftOps::r2rn`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::r2rn`]: `Validation` for invalid `kinds`/`axes`/`shape`,
    /// `Unsupported` for an unsupported dtype or an engine without R2R
    /// capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{FftExecutor, R2rKind, R2rnOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 1.0, 1.0, 1.0])?;
    /// let y = executor.r2rn_with(
    ///     &x,
    ///     &R2rnOptions::default().kinds(vec![R2rKind::DctI]),
    ///     &mut CpuEngine::serial(),
    /// )?;
    /// assert_eq!(y.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn r2rn_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &R2rnOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        let input = input.as_read();
        let axes = opts.resolved_axes(input.shape().len());
        let fft_op = validated_r2r_op(
            "FftExecutor::r2rn_with",
            &opts.kinds,
            Some(input.dtype()),
            input.shape().len(),
            Some(input.shape()),
            opts.shape.as_deref(),
            "shape",
            &axes,
            opts.norm,
        )?;
        with_fft_exec_session(exec, "FftExecutor::r2rn_with", |backend| {
            execute_fft_op(
                &fft_op,
                &input,
                backend,
                FftExecutionCache::caller_owned(&mut self.plans),
            )
        })
    }

    /// [`FftOps::dht`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::dht`]: `Validation` for an invalid `axis`/`n`,
    /// `Unsupported` for an unsupported dtype or an engine without DHT
    /// capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{DhtOptions, FftExecutor};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0])?;
    /// let y = executor.dht_with(&x, &DhtOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<f64>()?, &[4.0, -2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dht_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &DhtOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        let input = input.as_read();
        let lengths = opts.n.map(|n| [n]);
        let fft_op = validated_dht_op(
            "FftExecutor::dht_with",
            Some(input.dtype()),
            input.shape().len(),
            Some(input.shape()),
            lengths.as_ref().map(<[usize; 1]>::as_slice),
            "n",
            &[opts.axis],
            opts.norm,
        )?;
        with_fft_exec_session(exec, "FftExecutor::dht_with", |backend| {
            execute_fft_op(
                &fft_op,
                &input,
                backend,
                FftExecutionCache::caller_owned(&mut self.plans),
            )
        })
    }

    /// [`FftOps::dhtn`] reusing this executor's plans.
    ///
    /// # Errors
    ///
    /// As [`FftOps::dhtn`]: `Validation` for an invalid `axes`/`shape`,
    /// `Unsupported` for an unsupported dtype or an engine without DHT
    /// capability, or the backend's typed error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{DhtnOptions, FftExecutor};
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut executor = FftExecutor::default();
    /// let x = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 1.0, 1.0, 1.0])?;
    /// let y = executor.dhtn_with(&x, &DhtnOptions::default(), &mut CpuEngine::serial())?;
    /// assert_eq!(y.as_slice::<f64>()?, &[4.0, 0.0, 0.0, 0.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dhtn_with<X: AsView + ?Sized>(
        &mut self,
        input: &X,
        opts: &DhtnOptions,
        exec: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        let input = input.as_read();
        let axes = opts.resolved_axes(input.shape().len());
        let fft_op = validated_dht_op(
            "FftExecutor::dhtn_with",
            Some(input.dtype()),
            input.shape().len(),
            Some(input.shape()),
            opts.shape.as_deref(),
            "shape",
            &axes,
            opts.norm,
        )?;
        with_fft_exec_session(exec, "FftExecutor::dhtn_with", |backend| {
            execute_fft_op(
                &fft_op,
                &input,
                backend,
                FftExecutionCache::caller_owned(&mut self.plans),
            )
        })
    }

    /// Validate one transform request and run it through the shared extension
    /// execution path, which owns the axis loop and the plan cache.
    #[allow(clippy::too_many_arguments)]
    fn execute_nd(
        &mut self,
        op_name: &'static str,
        operation: FftOperation,
        input: TensorRead<'_>,
        shape: Option<&[usize]>,
        axes: &[isize],
        length_argument: &'static str,
        norm: FftNorm,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        let fft_op = validated_fft_op(
            op_name,
            operation,
            Some(input.dtype()),
            input.shape().len(),
            Some(input.shape()),
            shape,
            length_argument,
            axes,
            norm,
        )?;
        with_fft_exec_session(session, op_name, |backend| {
            execute_fft_op(
                &fft_op,
                &input,
                backend,
                FftExecutionCache::caller_owned(&mut self.plans),
            )
        })
    }
}

#[derive(Debug, thiserror::Error)]
enum FftError {
    #[error("{op} does not support dtype {dtype:?}; expected {expected}")]
    UnsupportedDType {
        op: &'static str,
        dtype: DType,
        expected: &'static str,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct FftOp {
    operation: FftOperation,
    /// Per-axis R2R kinds when `operation` is `FftOperation::R2r(_)`, empty
    /// otherwise. When non-empty, `r2r_kinds.len() == axes.len()`.
    r2r_kinds: Vec<R2rKind>,
    /// Validated, non-empty, duplicate-free axes. The last axis is the real
    /// transform axis of `R2cFull`/`R2cOnesided`/`C2r`, as in NumPy `rfftn`.
    axes: Vec<usize>,
    /// One requested length per axis, when the caller supplied them.
    lengths: Option<Vec<usize>>,
    norm: FftNorm,
    r2r_norm: Option<R2rNorm>,
}

impl FftOp {
    fn new(
        operation: FftOperation,
        axes: Vec<usize>,
        lengths: Option<Vec<usize>>,
        norm: FftNorm,
    ) -> Self {
        Self {
            operation,
            r2r_kinds: Vec::new(),
            axes,
            lengths,
            norm,
            r2r_norm: None,
        }
    }

    fn new_r2r(
        r2r_kinds: Vec<R2rKind>,
        axes: Vec<usize>,
        lengths: Option<Vec<usize>>,
        norm: R2rNorm,
    ) -> Self {
        let operation = FftOperation::R2r(r2r_kinds.last().copied().unwrap_or(R2rKind::DctII));
        Self {
            operation,
            r2r_kinds,
            axes,
            lengths,
            norm: FftNorm::default(),
            r2r_norm: Some(norm),
        }
    }

    fn new_dht(axes: Vec<usize>, lengths: Option<Vec<usize>>, norm: R2rNorm) -> Self {
        Self {
            operation: FftOperation::Dht,
            r2r_kinds: Vec::new(),
            axes,
            lengths,
            norm: FftNorm::default(),
            r2r_norm: Some(norm),
        }
    }

    fn step_operation(&self, index: usize) -> FftOperation {
        if !self.r2r_kinds.is_empty() {
            FftOperation::R2r(self.r2r_kinds[index])
        } else {
            self.operation.step_operation(index, self.axes.len())
        }
    }

    /// Single spec for the whole request, used by concrete single-axis backends.
    fn spec(&self, dtype: DType, shape: &[usize]) -> FftPlanSpec {
        FftPlanSpec::new(
            self.operation,
            self.axes.clone(),
            self.lengths.clone(),
            self.norm,
            self.r2r_norm,
            dtype,
            shape.to_vec(),
        )
    }

    /// Single-axis spec for the `index`-th declared axis against `shape`.
    fn step_spec(&self, index: usize, dtype: DType, shape: &[usize]) -> FftPlanSpec {
        FftPlanSpec::new(
            self.step_operation(index),
            vec![self.axes[index]],
            self.lengths.as_ref().map(|lengths| vec![lengths[index]]),
            self.norm,
            self.r2r_norm,
            dtype,
            shape.to_vec(),
        )
    }

    /// Axis application order for the successive one-dimensional transforms.
    ///
    /// Complex, R2R, and DHT transforms commute across distinct axes, so they
    /// keep the declared order. A real forward transform must consume the real
    /// input first, and a complex-to-real inverse must produce real output
    /// last; both name their real axis last, so only the forward case needs the
    /// rotation.
    fn execution_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.axes.len()).collect();
        if matches!(
            self.operation,
            FftOperation::R2cFull | FftOperation::R2cOnesided
        ) {
            order.rotate_right(1);
        }
        order
    }

    #[cfg(feature = "autodiff")]
    fn c2c_adjoint(&self) -> Option<Self> {
        let operation = match self.operation {
            FftOperation::C2cForward => FftOperation::C2cInverse,
            FftOperation::C2cInverse => FftOperation::C2cForward,
            FftOperation::R2cFull
            | FftOperation::R2cOnesided
            | FftOperation::C2r
            | FftOperation::R2r(_)
            | FftOperation::Dht => return None,
        };
        Some(Self {
            operation,
            r2r_kinds: Vec::new(),
            axes: self.axes.clone(),
            lengths: self.lengths.clone(),
            norm: self.norm.c2c_adjoint(),
            r2r_norm: None,
        })
    }
}

fn r2r_kind_tag(kind: R2rKind) -> u8 {
    match kind {
        R2rKind::DctI => 0,
        R2rKind::DctII => 1,
        R2rKind::DctIII => 2,
        R2rKind::DctIV => 3,
        R2rKind::DstI => 4,
        R2rKind::DstII => 5,
        R2rKind::DstIII => 6,
        R2rKind::DstIV => 7,
    }
}

impl ExtensionOp for FftOp {
    fn family_id(&self) -> &'static str {
        FFT_EXTENSION_FAMILY_ID
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        let operation = match self.operation {
            FftOperation::C2cForward => 0,
            FftOperation::C2cInverse => 1,
            FftOperation::R2cOnesided => 2,
            FftOperation::R2cFull => 3,
            FftOperation::C2r => 4,
            FftOperation::Dht => 5,
            FftOperation::R2r(kind) => 6 + r2r_kind_tag(kind),
        };
        hasher.write_u8(operation);
        hasher.write_usize(self.r2r_kinds.len());
        for &kind in &self.r2r_kinds {
            hasher.write_u8(r2r_kind_tag(kind));
        }
        hasher.write_usize(self.axes.len());
        for axis in &self.axes {
            hasher.write_usize(*axis);
        }
        match &self.lengths {
            Some(lengths) => {
                hasher.write_u8(1);
                for len in lengths {
                    hasher.write_usize(*len);
                }
            }
            None => hasher.write_u8(0),
        }
        let norm = match self.norm {
            FftNorm::Backward => 0,
            FftNorm::Forward => 1,
            FftNorm::Ortho => 2,
        };
        hasher.write_u8(norm);
        match self.r2r_norm {
            None => hasher.write_u8(0),
            Some(R2rNorm::None) => hasher.write_u8(1),
            Some(R2rNorm::Inverse) => hasher.write_u8(2),
        }
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<FftOp>()
            .is_some_and(|that| self == that)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> tenferro_runtime::extension::ExtensionEffectDeclaration<'_> {
        tenferro_runtime::extension::ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> tenferro_runtime::extension::ExtensionAliasDeclaration<'_> {
        tenferro_runtime::extension::ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_runtime::extension::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let input_dtype = ctx.input_dtype(0)?;
        let input_shape = ctx.input_shape(0)?;
        let output_dtype = match self.operation {
            FftOperation::C2cForward | FftOperation::C2cInverse => {
                if !matches!(input_dtype, DType::C32 | DType::C64) {
                    return Err(tensor_unsupported_dtype(
                        "tenferro-fft",
                        input_dtype,
                        "C32 or C64",
                    ));
                }
                input_dtype
            }
            FftOperation::R2cFull | FftOperation::R2cOnesided => match input_dtype {
                DType::F32 => DType::C32,
                DType::F64 => DType::C64,
                _ => {
                    return Err(tensor_unsupported_dtype(
                        "tenferro-fft",
                        input_dtype,
                        "F32 or F64",
                    ));
                }
            },
            FftOperation::C2r => match input_dtype {
                DType::C32 => DType::F32,
                DType::C64 => DType::F64,
                _ => {
                    return Err(tensor_unsupported_dtype(
                        "tenferro-fft",
                        input_dtype,
                        "C32 or C64",
                    ));
                }
            },
            FftOperation::R2r(_) | FftOperation::Dht => {
                if !matches!(
                    input_dtype,
                    DType::F32 | DType::F64 | DType::C32 | DType::C64
                ) {
                    return Err(tensor_unsupported_dtype(
                        "tenferro-fft",
                        input_dtype,
                        "F32, F64, C32, or C64",
                    ));
                }
                input_dtype
            }
        };

        let mut out_shape = input_shape.to_vec();
        for (index, &axis) in self.axes.iter().enumerate() {
            if axis >= input_shape.len() {
                return Err(tenferro_tensor::Error::axis_out_of_bounds(
                    "tenferro-fft",
                    axis,
                    input_shape.len(),
                ));
            }
            let len = self.lengths.as_ref().map(|lengths| lengths[index]);
            let step_op = self.step_operation(index);
            out_shape[axis] = match step_op {
                FftOperation::C2cForward | FftOperation::C2cInverse => {
                    transform_len_dim(len, &input_shape[axis])?
                }
                FftOperation::R2cFull | FftOperation::R2cOnesided => {
                    let len = transform_len_dim(len, &input_shape[axis])?;
                    if self.operation.is_onesided() {
                        len / 2usize + 1usize
                    } else {
                        len
                    }
                }
                FftOperation::C2r => output_dim_c2r(&input_shape[axis], len)?,
                FftOperation::R2r(_) | FftOperation::Dht => {
                    transform_len_dim_r2r_or_dht(len, &input_shape[axis], step_op)?
                }
            };
        }

        Ok(vec![(output_dtype, out_shape)])
    }
}

/// Run a concrete FFT body against the built-in FFT execution sessions
/// carried by `session` (CPU/CUDA/WebGPU), returning a typed capability error
/// when the session does not expose an FFT execution capability.
///
/// This is the built-in dispatch shared by the concrete FFT surface; callers
/// never downcast themselves (issue #1680 Phase 3). Third-party
/// [`FftBackend`] implementations remain supported through the SPI trait, but
/// the concrete op path is built-in-session only.
fn with_fft_exec_session<X>(
    session: &mut dyn Engine,
    op: &'static str,
    f: impl FnOnce(&mut dyn FftBackend) -> tenferro_tensor::Result<X>,
) -> tenferro_tensor::Result<X> {
    // The capability branches are mutually exclusive, so `f` runs exactly
    // once. Probe the marker first, then re-extract the same exec session and
    // run the concrete body on it (FnOnce cannot be captured by several
    // branch closures).
    if with_cpu_engine(session, |_| ()).is_some() {
        return with_cpu_engine(session, |exec| f(exec as &mut dyn FftBackend))
            .expect("marker probe matched a CPU execution session");
    }
    #[cfg(feature = "cuda")]
    if with_cuda_engine(session, |_| ()).is_some() {
        return with_cuda_engine(session, |exec| f(exec as &mut dyn FftBackend))
            .expect("marker probe matched a CUDA execution session");
    }
    Err(tenferro_tensor::Error::unsupported(
        op,
        "selected backend session does not expose an FFT execution capability",
    ))
}

fn execute_concrete_fft_op(
    input: &Tensor,
    spec: &FftPlanSpec,
    backend: &mut dyn FftBackend,
) -> tenferro_tensor::Result<Tensor> {
    let mut plans = FftPlanCache::with_capacity(NonZeroUsize::MIN);
    backend.execute_fft(input, spec, FftExecutionCache::caller_owned(&mut plans))
}

#[allow(clippy::too_many_arguments)]
fn execute_concrete_fft_read_op(
    input: &TensorRead<'_>,
    operation: FftOperation,
    op_name: &'static str,
    n: Option<usize>,
    axis: isize,
    norm: FftNorm,
    backend: &mut dyn FftBackend,
) -> tenferro_tensor::Result<Tensor> {
    let spec = concrete_fft_spec(
        op_name,
        operation,
        input.dtype(),
        input.shape(),
        n,
        axis,
        norm,
    )?;
    let mut plans = FftPlanCache::with_capacity(NonZeroUsize::MIN);
    backend.execute_fft_read(
        input.clone(),
        &spec,
        FftExecutionCache::caller_owned(&mut plans),
    )
}

#[allow(clippy::too_many_arguments)]
fn concrete_fft_spec(
    op: &'static str,
    operation: FftOperation,
    input_dtype: DType,
    input_shape: &[usize],
    n: Option<usize>,
    axis: isize,
    norm: FftNorm,
) -> tenferro_tensor::Result<FftPlanSpec> {
    validated_fft_plan_spec(
        op,
        operation,
        input_dtype,
        input_shape,
        n.map(|n| [n]).as_ref().map(<[usize; 1]>::as_slice),
        &[axis],
        norm,
    )
}

/// Validate one FFT request over one or more axes and build its descriptor.
///
/// This is the only place that normalizes and de-duplicates axes, checks that
/// exactly one requested length is supplied per axis, and validates the dtype
/// and the concrete per-axis transform shapes. The eager executor, the traced
/// builder, and the extension execution path all reach it, so 1-D and n-D
/// requests cannot drift apart.
#[allow(clippy::too_many_arguments)]
fn validated_fft_op(
    op: &'static str,
    operation: FftOperation,
    dtype: Option<DType>,
    input_rank: usize,
    input_shape: Option<&[usize]>,
    lengths: Option<&[usize]>,
    length_argument: &'static str,
    axes: &[isize],
    norm: FftNorm,
) -> tenferro_tensor::Result<FftOp> {
    if input_rank == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "rank",
            "FFT requires rank >= 1",
        ));
    }
    if axes.is_empty() {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "axes",
            "FFT requires at least one axis",
        ));
    }
    let mut normalized = Vec::with_capacity(axes.len());
    for &axis in axes {
        let axis = normalize_axis(op, axis, input_rank)?;
        if normalized.contains(&axis) {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                "axes",
                format!("axis {axis} is repeated"),
            ));
        }
        normalized.push(axis);
    }
    if let Some(lengths) = lengths {
        if lengths.len() != normalized.len() {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                length_argument,
                format!(
                    "expected {} requested lengths for {} axes, got {}",
                    normalized.len(),
                    normalized.len(),
                    lengths.len()
                ),
            ));
        }
        if lengths.contains(&0) {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                length_argument,
                "transform length must be positive",
            ));
        }
    }
    if let Some(dtype) = dtype {
        validate_operation_dtype(op, operation, dtype)?;
    }
    let count = normalized.len();
    if let Some(shape) = input_shape {
        for (index, &axis) in normalized.iter().enumerate() {
            let len = lengths.map(|lengths| lengths[index]);
            if len.is_none() && shape[axis] == 0 {
                return Err(tenferro_tensor::Error::invalid_argument(
                    op,
                    length_argument,
                    "transform length must be positive",
                ));
            }
            match operation.step_operation(index, count) {
                FftOperation::C2cForward | FftOperation::C2cInverse => {
                    transform_len(shape, axis, len)?;
                }
                FftOperation::R2cFull | FftOperation::R2cOnesided => {
                    transform_len(shape, axis, len)?;
                }
                FftOperation::C2r => {
                    output_shape_c2r(shape, axis, len)?;
                }
                FftOperation::R2r(_) | FftOperation::Dht => {
                    let step_op = operation.step_operation(index, count);
                    output_shape_r2r_or_dht(shape, axis, len, step_op)?;
                }
            }
        }
    }
    Ok(FftOp::new(
        operation,
        normalized,
        lengths.map(<[usize]>::to_vec),
        norm,
    ))
}

#[allow(clippy::too_many_arguments)]
fn validated_r2r_op(
    op: &'static str,
    kinds: &[R2rKind],
    dtype: Option<DType>,
    input_rank: usize,
    input_shape: Option<&[usize]>,
    lengths: Option<&[usize]>,
    length_argument: &'static str,
    axes: &[isize],
    norm: R2rNorm,
) -> tenferro_tensor::Result<FftOp> {
    let normalized = validate_axes(op, input_rank, axes)?;
    if kinds.is_empty() {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "kinds",
            "R2R transform requires at least one R2rKind",
        ));
    }
    let resolved_kinds = if kinds.len() == 1 {
        vec![kinds[0]; normalized.len()]
    } else if kinds.len() == normalized.len() {
        kinds.to_vec()
    } else {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "kinds",
            format!(
                "expected 1 or {} R2rKind values for {} axes, got {}",
                normalized.len(),
                normalized.len(),
                kinds.len()
            ),
        ));
    };
    if let Some(dtype) = dtype {
        validate_operation_dtype(op, FftOperation::R2r(resolved_kinds[0]), dtype)?;
    }
    if let Some(lengths) = lengths {
        if lengths.len() != normalized.len() {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                length_argument,
                format!(
                    "expected {} requested lengths for {} axes, got {}",
                    normalized.len(),
                    normalized.len(),
                    lengths.len()
                ),
            ));
        }
        for (&len, &kind) in lengths.iter().zip(&resolved_kinds) {
            validate_r2r_or_dht_len(op, length_argument, FftOperation::R2r(kind), len)?;
        }
    }
    if let Some(shape) = input_shape {
        for (index, &axis) in normalized.iter().enumerate() {
            let len = lengths.map(|lengths| lengths[index]);
            let step_op = FftOperation::R2r(resolved_kinds[index]);
            let n_eff = len.unwrap_or(shape[axis]);
            validate_r2r_or_dht_len(op, length_argument, step_op, n_eff)?;
        }
    }
    Ok(FftOp::new_r2r(
        resolved_kinds,
        normalized,
        lengths.map(<[usize]>::to_vec),
        norm,
    ))
}

#[allow(clippy::too_many_arguments)]
fn validated_dht_op(
    op: &'static str,
    dtype: Option<DType>,
    input_rank: usize,
    input_shape: Option<&[usize]>,
    lengths: Option<&[usize]>,
    length_argument: &'static str,
    axes: &[isize],
    norm: R2rNorm,
) -> tenferro_tensor::Result<FftOp> {
    let normalized = validate_axes(op, input_rank, axes)?;
    if let Some(dtype) = dtype {
        validate_operation_dtype(op, FftOperation::Dht, dtype)?;
    }
    if let Some(lengths) = lengths {
        if lengths.len() != normalized.len() {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                length_argument,
                format!(
                    "expected {} requested lengths for {} axes, got {}",
                    normalized.len(),
                    normalized.len(),
                    lengths.len()
                ),
            ));
        }
        for &len in lengths {
            validate_r2r_or_dht_len(op, length_argument, FftOperation::Dht, len)?;
        }
    }
    if let Some(shape) = input_shape {
        for (index, &axis) in normalized.iter().enumerate() {
            let len = lengths.map(|lengths| lengths[index]);
            let n_eff = len.unwrap_or(shape[axis]);
            validate_r2r_or_dht_len(op, length_argument, FftOperation::Dht, n_eff)?;
        }
    }
    Ok(FftOp::new_dht(
        normalized,
        lengths.map(<[usize]>::to_vec),
        norm,
    ))
}

fn validate_axes(
    op: &'static str,
    input_rank: usize,
    axes: &[isize],
) -> tenferro_tensor::Result<Vec<usize>> {
    if input_rank == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "rank",
            "FFT requires rank >= 1",
        ));
    }
    if axes.is_empty() {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "axes",
            "FFT requires at least one axis",
        ));
    }
    let mut normalized = Vec::with_capacity(axes.len());
    for &axis in axes {
        let axis = normalize_axis(op, axis, input_rank)?;
        if normalized.contains(&axis) {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                "axes",
                format!("axis {axis} is repeated"),
            ));
        }
        normalized.push(axis);
    }
    Ok(normalized)
}

fn validate_r2r_or_dht_len(
    op: &'static str,
    argument: &'static str,
    operation: FftOperation,
    len: usize,
) -> tenferro_tensor::Result<()> {
    if len == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            argument,
            "transform length must be positive",
        ));
    }
    if len < operation.min_len() {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            argument,
            "DctI requires transform length >= 2",
        ));
    }
    cpu::r2r::logical_dft_len(operation, len)?;
    cpu::r2r::embedding_len(operation, len)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn concrete_r2r_spec(
    op: &'static str,
    kind: R2rKind,
    input_dtype: DType,
    input_shape: &[usize],
    n: Option<usize>,
    axis: isize,
    norm: R2rNorm,
) -> tenferro_tensor::Result<FftPlanSpec> {
    let lengths = n.map(|n| [n]);
    let fft_op = validated_r2r_op(
        op,
        &[kind],
        Some(input_dtype),
        input_shape.len(),
        Some(input_shape),
        lengths.as_ref().map(<[usize; 1]>::as_slice),
        "n",
        &[axis],
        norm,
    )?;
    Ok(fft_op.spec(input_dtype, input_shape))
}

#[allow(clippy::too_many_arguments)]
fn concrete_dht_spec(
    op: &'static str,
    input_dtype: DType,
    input_shape: &[usize],
    n: Option<usize>,
    axis: isize,
    norm: R2rNorm,
) -> tenferro_tensor::Result<FftPlanSpec> {
    let lengths = n.map(|n| [n]);
    let fft_op = validated_dht_op(
        op,
        Some(input_dtype),
        input_shape.len(),
        Some(input_shape),
        lengths.as_ref().map(<[usize; 1]>::as_slice),
        "n",
        &[axis],
        norm,
    )?;
    Ok(fft_op.spec(input_dtype, input_shape))
}

#[allow(clippy::too_many_arguments)]
fn validated_fft_plan_spec(
    op: &'static str,
    operation: FftOperation,
    input_dtype: DType,
    input_shape: &[usize],
    lengths: Option<&[usize]>,
    axes: &[isize],
    norm: FftNorm,
) -> tenferro_tensor::Result<FftPlanSpec> {
    let fft_op = validated_fft_op(
        op,
        operation,
        Some(input_dtype),
        input_shape.len(),
        Some(input_shape),
        lengths,
        "n",
        axes,
        norm,
    )?;
    Ok(fft_op.spec(input_dtype, input_shape))
}

fn concrete_fft_operation(op: &'static str, dtype: DType) -> tenferro_tensor::Result<FftOperation> {
    match dtype {
        DType::C32 | DType::C64 => Ok(FftOperation::C2cForward),
        DType::F32 | DType::F64 => Ok(FftOperation::R2cFull),
        DType::I32 | DType::I64 | DType::Bool | DType::External(_) => {
            Err(tensor_unsupported_dtype(op, dtype, "F32, F64, C32, or C64"))
        }
    }
}

fn concrete_ifft_operation(
    op: &'static str,
    dtype: DType,
) -> tenferro_tensor::Result<FftOperation> {
    match dtype {
        DType::C32 | DType::C64 => Ok(FftOperation::C2cInverse),
        DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::Bool | DType::External(_) => {
            Err(tensor_unsupported_dtype(op, dtype, "C32 or C64"))
        }
    }
}

fn concrete_rfft_operation(
    op: &'static str,
    dtype: DType,
) -> tenferro_tensor::Result<FftOperation> {
    match dtype {
        DType::F32 | DType::F64 => Ok(FftOperation::R2cOnesided),
        DType::C32 | DType::C64 | DType::I32 | DType::I64 | DType::Bool | DType::External(_) => {
            Err(tensor_unsupported_dtype(op, dtype, "F32 or F64"))
        }
    }
}

fn concrete_irfft_operation(
    op: &'static str,
    dtype: DType,
) -> tenferro_tensor::Result<FftOperation> {
    match dtype {
        DType::C32 | DType::C64 => Ok(FftOperation::C2r),
        DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::Bool | DType::External(_) => {
            Err(tensor_unsupported_dtype(op, dtype, "C32 or C64"))
        }
    }
}

fn validate_operation_dtype(
    op: &'static str,
    operation: FftOperation,
    dtype: DType,
) -> tenferro_tensor::Result<()> {
    let supported = match operation {
        FftOperation::C2cForward | FftOperation::C2cInverse | FftOperation::C2r => {
            matches!(dtype, DType::C32 | DType::C64)
        }
        FftOperation::R2cFull | FftOperation::R2cOnesided => {
            matches!(dtype, DType::F32 | DType::F64)
        }
        FftOperation::R2r(_) | FftOperation::Dht => {
            matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64)
        }
    };
    if supported {
        Ok(())
    } else {
        Err(tensor_unsupported_dtype(
            op,
            dtype,
            expected_dtype_description(operation),
        ))
    }
}

fn tensor_unsupported_dtype(
    op: &'static str,
    dtype: DType,
    expected: &'static str,
) -> tenferro_tensor::Error {
    tenferro_tensor::Error::extension(
        op,
        FFT_EXTENSION_FAMILY_ID,
        ErrorKind::Unsupported,
        FftError::UnsupportedDType {
            op,
            dtype,
            expected,
        },
    )
}

#[cfg(feature = "autodiff")]
#[derive(Debug)]
struct FftAdRule;

#[cfg(feature = "autodiff")]
impl SemanticLinearizeRule for FftAdRule {
    fn family_id(&self) -> &'static str {
        FFT_EXTENSION_FAMILY_ID
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> std::result::Result<SemanticLinearizeResult, SemanticAdError> {
        // Every FFT operation is real-linear, so its tangent is the same transform.
        let fft_op = semantic_fft_payload(request.op(), SemanticAdRuleKind::Linearize)?;
        let tangent = match request.tangent_inputs()[0] {
            AdValue::Absent => AdValue::Absent,
            AdValue::Value(tangent) => {
                AdValue::Value(builder.add_extension(Arc::new(fft_op.clone()), &[tangent])?[0])
            }
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

#[cfg(feature = "autodiff")]
impl SemanticLinearTransposeRule for FftAdRule {
    fn family_id(&self) -> &'static str {
        FFT_EXTENSION_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        // The variable-length adjoint path reads primal input 0 as a tensor
        // (ShapeOf + PadToMatch against the original input).
        ResidualSpec::input(0)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> std::result::Result<Box<[AdValue]>, SemanticAdError> {
        Ok([semantic_fft_adjoint(
            request.op(),
            request.cotangent_outputs()[0],
            request.active_inputs()[0],
            request.primal_input_value(0)?,
            request.residual_mask(),
            builder,
        )?]
        .into())
    }
}

#[cfg(feature = "autodiff")]
impl SemanticPrimalVjpRule for FftAdRule {
    fn family_id(&self) -> &'static str {
        FFT_EXTENSION_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> std::result::Result<Box<[AdValue]>, SemanticAdError> {
        Ok([semantic_fft_adjoint(
            request.op(),
            request.cotangent_outputs()[0],
            request.active_inputs()[0],
            request.primal_input_value(0)?,
            request.residual_mask(),
            builder,
        )?]
        .into())
    }
}

#[cfg(feature = "autodiff")]
#[derive(Clone, Copy)]
enum SemanticAdRuleKind {
    Linearize,
    Transpose,
}

#[cfg(feature = "autodiff")]
fn semantic_fft_payload(
    op: &dyn ExtensionOp,
    role: SemanticAdRuleKind,
) -> std::result::Result<&FftOp, SemanticAdError> {
    op.as_any().downcast_ref::<FftOp>().ok_or_else(|| {
        semantic_fft_unsupported_family(
            FFT_EXTENSION_FAMILY_ID,
            role,
            "FFT semantic AD received an incompatible extension payload",
        )
    })
}

#[cfg(feature = "autodiff")]
fn semantic_fft_adjoint(
    op: &dyn ExtensionOp,
    cotangent: AdValue,
    active: bool,
    primal_input: ProgramValue,
    residual_mask: ResidualSpec,
    builder: &mut SemanticProgramBuilder,
) -> std::result::Result<AdValue, SemanticAdError> {
    if !active {
        return Ok(AdValue::Absent);
    }
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(AdValue::Absent);
    };
    let fft_op = semantic_fft_payload(op, SemanticAdRuleKind::Transpose)?;
    let adjoint = match fft_op.operation {
        FftOperation::C2cForward | FftOperation::C2cInverse => {
            let adjoint_op = fft_op.c2c_adjoint().ok_or_else(|| {
                semantic_fft_unsupported(fft_op.operation, SemanticAdRuleKind::Transpose)
            })?;
            builder.add_extension(Arc::new(adjoint_op), &[cotangent])?[0]
        }
        FftOperation::R2cFull | FftOperation::R2cOnesided => {
            semantic_r2c_adjoint(builder, fft_op, cotangent, primal_input)?
        }
        FftOperation::C2r => {
            // The cotangent already has every transform length as its extent.
            let forward = FftOp::new(
                FftOperation::R2cOnesided,
                fft_op.axes.clone(),
                None,
                fft_op.norm.c2c_adjoint(),
            );
            let spectrum = builder.add_extension(Arc::new(forward), &[cotangent])?[0];
            semantic_double_mirrored_bins(builder, fft_op, spectrum, primal_input)?
        }
        FftOperation::Dht => {
            let r2r_norm = fft_op.r2r_norm.unwrap_or(R2rNorm::None);
            let adjoint_op = FftOp::new_dht(fft_op.axes.clone(), None, r2r_norm);
            builder.add_extension(Arc::new(adjoint_op), &[cotangent])?[0]
        }
        FftOperation::R2r(_) => semantic_r2r_adjoint(builder, fft_op, cotangent)?,
    };
    restore_semantic_adjoint_input_length(builder, adjoint, primal_input, residual_mask, fft_op)
        .map(AdValue::Value)
}

#[cfg(feature = "autodiff")]
#[derive(Clone, Copy)]
enum EndpointScale {
    Double,
    Half,
}

#[cfg(feature = "autodiff")]
fn semantic_scale_endpoint(
    builder: &mut SemanticProgramBuilder,
    value: ProgramValue,
    axis: usize,
    index: usize,
    scale: EndpointScale,
    fft_op: &FftOp,
) -> std::result::Result<ProgramValue, SemanticAdError> {
    let rank = builder.value_metadata(value)?.shape().len();
    let mut extents = Vec::with_capacity(rank);
    for a in 0..rank {
        extents.push(semantic_fft_concrete_extent(builder, value, a, fft_op)?);
    }
    let axis_len = extents[axis];
    let mut starts = vec![0; rank];
    starts[axis] = index;
    let mut endpoint_extents = extents.clone();
    endpoint_extents[axis] = 1;
    let mut limits = extents;
    limits[axis] = index + 1;
    let endpoint = builder.add_op(
        CoreSemanticOp::Slice(SliceConfig {
            starts,
            limits,
            strides: vec![1; rank],
        }),
        &[value],
    )?[0];
    let delta = match scale {
        EndpointScale::Double => endpoint,
        EndpointScale::Half => {
            let dtype = builder.value_metadata(value)?.dtype();
            let bytes = match dtype {
                DType::F32 => 0.5_f32.to_le_bytes().to_vec(),
                DType::F64 => 0.5_f64.to_le_bytes().to_vec(),
                DType::C32 => {
                    let mut b = 0.5_f32.to_le_bytes().to_vec();
                    b.extend_from_slice(&0.0_f32.to_le_bytes());
                    b
                }
                DType::C64 => {
                    let mut b = 0.5_f64.to_le_bytes().to_vec();
                    b.extend_from_slice(&0.0_f64.to_le_bytes());
                    b
                }
                _ => {
                    return Err(semantic_fft_unsupported_family(
                        fft_ad_family_id(fft_op.operation),
                        SemanticAdRuleKind::Transpose,
                        format!("unsupported R2R adjoint dtype {dtype:?}"),
                    ));
                }
            };
            let half_scalar = builder.add_op(CoreSemanticOp::Constant { dtype, bytes }, &[])?[0];
            let endpoint_shape: Vec<tenferro_runtime::DimExpr> = endpoint_extents
                .into_iter()
                .map(tenferro_runtime::DimExpr::from)
                .collect();
            let half = builder.add_op(
                CoreSemanticOp::BroadcastInDim {
                    shape: endpoint_shape,
                    dims: Vec::new(),
                },
                &[half_scalar],
            )?[0];
            builder.add_op(CoreSemanticOp::Mul, &[endpoint, half])?[0]
        }
    };
    let low = i64::try_from(index).map_err(|_| {
        semantic_fft_unsupported_family(
            fft_ad_family_id(fft_op.operation),
            SemanticAdRuleKind::Transpose,
            "R2R endpoint index does not fit in i64",
        )
    })?;
    let high = i64::try_from(axis_len - 1 - index).map_err(|_| {
        semantic_fft_unsupported_family(
            fft_ad_family_id(fft_op.operation),
            SemanticAdRuleKind::Transpose,
            "R2R endpoint padding does not fit in i64",
        )
    })?;
    let mut edge_padding_low = vec![0; rank];
    edge_padding_low[axis] = low;
    let mut edge_padding_high = vec![0; rank];
    edge_padding_high[axis] = high;
    let padded = builder.add_op(
        CoreSemanticOp::Pad(PadConfig {
            edge_padding_low,
            edge_padding_high,
            interior_padding: vec![0; rank],
        }),
        &[delta],
    )?[0];
    let op = match scale {
        EndpointScale::Double => CoreSemanticOp::Add,
        EndpointScale::Half => CoreSemanticOp::Sub,
    };
    Ok(builder.add_op(op, &[value, padded])?[0])
}

/// Adjoint of an R2R (DCT/DST I–IV) transform under `<a, b> = Re(conj(a) * b)`.
///
/// Since `A_K` is real and acts componentwise on complex inputs, `A_K^H = A_K^T`:
/// - `DctI`:   `E_{0,n-1}(1/2) * A_DctI * E_{0,n-1}(2)`
/// - `DctII`:  `A_DctIII * E_{0}(2)`
/// - `DstII`:  `A_DstIII * E_{n-1}(2)`
/// - `DctIII`: `E_{0}(1/2) * A_DctII`
/// - `DstIII`: `E_{n-1}(1/2) * A_DstII`
/// - `DstI`, `DctIV`, `DstIV`: `A_K` (symmetric).
#[cfg(feature = "autodiff")]
fn semantic_r2r_adjoint(
    builder: &mut SemanticProgramBuilder,
    fft_op: &FftOp,
    cotangent: ProgramValue,
) -> std::result::Result<ProgramValue, SemanticAdError> {
    let r2r_norm = fft_op.r2r_norm.unwrap_or(R2rNorm::None);
    let mut cur = cotangent;
    for index in (0..fft_op.axes.len()).rev() {
        let axis = fft_op.axes[index];
        let kind = match fft_op.step_operation(index) {
            FftOperation::R2r(kind) => kind,
            other => {
                return Err(semantic_fft_unsupported(
                    other,
                    SemanticAdRuleKind::Transpose,
                ))
            }
        };
        match kind {
            R2rKind::DctI => {
                let axis_len = semantic_fft_concrete_extent(builder, cur, axis, fft_op)?;
                cur =
                    semantic_scale_endpoint(builder, cur, axis, 0, EndpointScale::Double, fft_op)?;
                cur = semantic_scale_endpoint(
                    builder,
                    cur,
                    axis,
                    axis_len - 1,
                    EndpointScale::Double,
                    fft_op,
                )?;
            }
            R2rKind::DctII => {
                cur =
                    semantic_scale_endpoint(builder, cur, axis, 0, EndpointScale::Double, fft_op)?;
            }
            R2rKind::DstII => {
                let axis_len = semantic_fft_concrete_extent(builder, cur, axis, fft_op)?;
                cur = semantic_scale_endpoint(
                    builder,
                    cur,
                    axis,
                    axis_len - 1,
                    EndpointScale::Double,
                    fft_op,
                )?;
            }
            R2rKind::DctIII | R2rKind::DstIII | R2rKind::DstI | R2rKind::DctIV | R2rKind::DstIV => {
            }
        }
        let step = FftOp::new_r2r(vec![kind.inverse_kind()], vec![axis], None, r2r_norm);
        cur = builder.add_extension(Arc::new(step), &[cur])?[0];
        match kind {
            R2rKind::DctI => {
                let axis_len = semantic_fft_concrete_extent(builder, cur, axis, fft_op)?;
                cur = semantic_scale_endpoint(builder, cur, axis, 0, EndpointScale::Half, fft_op)?;
                cur = semantic_scale_endpoint(
                    builder,
                    cur,
                    axis,
                    axis_len - 1,
                    EndpointScale::Half,
                    fft_op,
                )?;
            }
            R2rKind::DctIII => {
                cur = semantic_scale_endpoint(builder, cur, axis, 0, EndpointScale::Half, fft_op)?;
            }
            R2rKind::DstIII => {
                let axis_len = semantic_fft_concrete_extent(builder, cur, axis, fft_op)?;
                cur = semantic_scale_endpoint(
                    builder,
                    cur,
                    axis,
                    axis_len - 1,
                    EndpointScale::Half,
                    fft_op,
                )?;
            }
            R2rKind::DctII | R2rKind::DstII | R2rKind::DstI | R2rKind::DctIV | R2rKind::DstIV => {}
        }
    }
    Ok(cur)
}

/// Adjoint of a real-to-complex transform under `<a, b> = Re(conj(a) * b)`.
///
/// The forward map is `y = s * F x` restricted to the returned bins, so the
/// adjoint is `x_bar = Re(s * F^H y_bar)` with `y_bar` read as a full spectrum.
/// A one-sided `y_bar` is zero-padded on the real axis to the full transform
/// length: the negative-frequency bins were not returned, so they carry no
/// cotangent.
#[cfg(feature = "autodiff")]
fn semantic_r2c_adjoint(
    builder: &mut SemanticProgramBuilder,
    fft_op: &FftOp,
    cotangent: ProgramValue,
    primal_input: ProgramValue,
) -> std::result::Result<ProgramValue, SemanticAdError> {
    let mut spectrum = cotangent;
    if fft_op.operation.is_onesided() {
        let (index, real_axis) = semantic_fft_real_axis(fft_op);
        let transform_len = match &fft_op.lengths {
            Some(lengths) => lengths[index],
            None => semantic_fft_concrete_extent(builder, primal_input, real_axis, fft_op)?,
        };
        let missing_bins = transform_len - (transform_len / 2 + 1);
        if missing_bins > 0 {
            let rank = builder.value_metadata(cotangent)?.shape().len();
            let mut edge_padding_high = vec![0; rank];
            edge_padding_high[real_axis] = i64::try_from(missing_bins).map_err(|_| {
                semantic_fft_unsupported_family(
                    fft_ad_family_id(fft_op.operation),
                    SemanticAdRuleKind::Transpose,
                    "rfft transform length does not fit in i64",
                )
            })?;
            spectrum = builder.add_op(
                CoreSemanticOp::Pad(PadConfig {
                    edge_padding_low: vec![0; rank],
                    edge_padding_high,
                    interior_padding: vec![0; rank],
                }),
                &[spectrum],
            )?[0];
        }
    }
    // The cotangent already has every transform length as its extent.
    let inverse = FftOp::new(
        FftOperation::C2cInverse,
        fft_op.axes.clone(),
        None,
        fft_op.norm.c2c_adjoint(),
    );
    let complex = builder.add_extension(Arc::new(inverse), &[spectrum])?[0];
    let from = builder.value_metadata(complex)?.dtype();
    let to = builder.value_metadata(primal_input)?.dtype();
    Ok(builder.add_op(CoreSemanticOp::Convert { from, to }, &[complex])?[0])
}

/// Finish the adjoint of a complex-to-real transform under
/// `<a, b> = Re(conj(a) * b)`, given `spectrum = s * rfft(x_bar)`.
///
/// The output is `x = s * Re(sum_k c_k z_k e^{+2 pi i j k / L})` over the
/// one-sided bins, with `c_k = 2` for every bin that stands for itself and its
/// conjugate mirror and `c_k = 1` for DC and, at even `L`, Nyquist (whose
/// imaginary parts the transform ignores). The adjoint is therefore
/// `z_bar = c * spectrum`; the one-sided transform of a real signal is already
/// real at DC and Nyquist.
#[cfg(feature = "autodiff")]
fn semantic_double_mirrored_bins(
    builder: &mut SemanticProgramBuilder,
    fft_op: &FftOp,
    spectrum: ProgramValue,
    primal_input: ProgramValue,
) -> std::result::Result<ProgramValue, SemanticAdError> {
    let (index, real_axis) = semantic_fft_real_axis(fft_op);
    // `spectrum` has the primal input shape except on the resized complex
    // axes; read it from the primal input, whose extents the program binds.
    let rank = builder.value_metadata(primal_input)?.shape().len();
    let mut limits = Vec::with_capacity(rank);
    for axis in 0..rank {
        limits.push(semantic_fft_concrete_extent(
            builder,
            primal_input,
            axis,
            fft_op,
        )?);
    }
    if let Some(lengths) = &fft_op.lengths {
        for (&axis, &len) in fft_op.axes.iter().zip(lengths).take(index) {
            limits[axis] = len;
        }
    }
    let bins = limits[real_axis];
    let transform_len = match &fft_op.lengths {
        Some(lengths) => lengths[index],
        // The default irfft length `2 * (bins - 1)`.
        None => 2 * (bins - 1),
    };
    let mirrored_bins = transform_len - bins;
    if mirrored_bins == 0 {
        return Ok(spectrum);
    }
    // Add the bins 1..=mirrored_bins once more instead of building a weight tensor.
    let mut starts = vec![0; rank];
    starts[real_axis] = 1;
    limits[real_axis] = 1 + mirrored_bins;
    let mirrored = builder.add_op(
        CoreSemanticOp::Slice(SliceConfig {
            starts,
            limits,
            strides: vec![1; rank],
        }),
        &[spectrum],
    )?[0];
    let mut edge_padding_low = vec![0; rank];
    edge_padding_low[real_axis] = 1;
    let mut edge_padding_high = vec![0; rank];
    // One trailing Nyquist bin at even length, none at odd length.
    edge_padding_high[real_axis] = i64::from(transform_len.is_multiple_of(2));
    let mirrored = builder.add_op(
        CoreSemanticOp::Pad(PadConfig {
            edge_padding_low,
            edge_padding_high,
            interior_padding: vec![0; rank],
        }),
        &[mirrored],
    )?[0];
    Ok(builder.add_op(CoreSemanticOp::Add, &[spectrum, mirrored])?[0])
}

/// Index and axis of the real transform: the last declared axis, as in `rfftn`.
#[cfg(feature = "autodiff")]
fn semantic_fft_real_axis(fft_op: &FftOp) -> (usize, usize) {
    let index = fft_op.axes.len() - 1;
    (index, fft_op.axes[index])
}

/// Literal extent of `value` on `axis`, which the real-transform adjoints need
/// because the half-spectrum bin weights depend on the parity of the length.
#[cfg(feature = "autodiff")]
fn semantic_fft_concrete_extent(
    builder: &SemanticProgramBuilder,
    value: ProgramValue,
    axis: usize,
    fft_op: &FftOp,
) -> std::result::Result<usize, SemanticAdError> {
    // A bound extent can still be an unfolded expression such as `8 / 2 + 1`
    // (the extent of an rfft output), so evaluate any input-free expression.
    match builder.resolved_extent(value, axis)? {
        tenferro_runtime::ShapeExtent::Exact(extent) if extent.max_input_idx().is_none() => {
            extent.eval(&[]).map_err(|error| {
                semantic_fft_unsupported_family(
                    fft_ad_family_id(fft_op.operation),
                    SemanticAdRuleKind::Transpose,
                    format!("extent on axis {axis} does not evaluate: {error}"),
                )
            })
        }
        _ => Err(semantic_fft_unsupported_family(
            fft_ad_family_id(fft_op.operation),
            SemanticAdRuleKind::Transpose,
            format!("real FFT adjoint requires a concrete extent on axis {axis}"),
        )),
    }
}

#[cfg(feature = "autodiff")]
fn restore_semantic_adjoint_input_length(
    builder: &mut SemanticProgramBuilder,
    adjoint: ProgramValue,
    primal_input: ProgramValue,
    residual_mask: ResidualSpec,
    fft_op: &FftOp,
) -> std::result::Result<ProgramValue, SemanticAdError> {
    let Some(lengths) = fft_op.lengths.as_ref() else {
        return Ok(adjoint);
    };
    debug_assert!(
        residual_mask.declares_input(0),
        "fft transpose read primal input 0 as a tensor operand but the residual mask does not \
         declare it; declare it in the fft rule's residual mask"
    );
    let mut adjoint = adjoint;
    // The adjoint's literal shape, advanced by every restore step: a slice names a
    // literal limit on every axis, and a pad step changes what the next step sees.
    let mut adjoint_extents = concrete_extents(builder, adjoint)?;
    for (index, (&axis, &transform_len)) in fft_op.axes.iter().zip(lengths).enumerate() {
        // The one-sided spectrum of an irfft already has its input extent.
        if fft_op.operation.step_operation(index, lengths.len()) == FftOperation::C2r {
            continue;
        }
        // A bound extent can still be an unfolded expression such as `8 / 2 + 1`,
        // so resolve it like the real-transform adjoints do.
        let input_len = match builder.resolved_extent(primal_input, axis)? {
            tenferro_runtime::ShapeExtent::Exact(tenferro_runtime::DimExpr::Const(value)) => {
                Some(value)
            }
            _ => None,
        };
        if input_len == Some(transform_len) {
            continue;
        }

        // A zero-padded transform leaves the adjoint longer than the input; one
        // static slice publishes the input extent, where the dynamic pair below
        // publishes `max(n, extent)` (#2648).
        if let Some(input_len) = input_len {
            if transform_len > input_len {
                if let Some(limits) = adjoint_extents.as_mut() {
                    limits[axis] = input_len;
                    let rank = limits.len();
                    adjoint = builder.add_op(
                        CoreSemanticOp::Slice(SliceConfig {
                            starts: vec![0; rank],
                            limits: limits.clone(),
                            strides: vec![1; rank],
                        }),
                        &[adjoint],
                    )?[0];
                    continue;
                }
            }
        }

        let size = builder.add_op(CoreSemanticOp::ShapeOf { axis }, &[primal_input])?[0];
        let truncated =
            builder.add_op(CoreSemanticOp::DynamicTruncate { axis }, &[adjoint, size])?[0];
        adjoint = builder.add_op(
            CoreSemanticOp::PadToMatch { axis },
            &[truncated, primal_input],
        )?[0];
        // The dynamic pair restores the runtime extent, but publishes a bound; keep
        // tracking the literal shape only while the axis length is known.
        match input_len {
            Some(input_len) => {
                if let Some(limits) = adjoint_extents.as_mut() {
                    limits[axis] = input_len;
                }
            }
            None => adjoint_extents = None,
        }
    }
    Ok(adjoint)
}

/// Literal extents of `value`, or `None` when any of them is not a constant.
///
/// A `SliceConfig` names a literal limit for every axis, so a slice-based restore
/// needs the whole shape, not only the resized axis.
#[cfg(feature = "autodiff")]
fn concrete_extents(
    builder: &SemanticProgramBuilder,
    value: ProgramValue,
) -> std::result::Result<Option<Vec<usize>>, SemanticAdError> {
    let mut extents = Vec::new();
    for extent in builder.resolved_extents(value)? {
        match extent {
            tenferro_runtime::ShapeExtent::Exact(tenferro_runtime::DimExpr::Const(value)) => {
                extents.push(value);
            }
            _ => return Ok(None),
        }
    }
    Ok(Some(extents))
}

#[cfg(feature = "autodiff")]
fn semantic_fft_unsupported(operation: FftOperation, role: SemanticAdRuleKind) -> SemanticAdError {
    semantic_fft_unsupported_family(
        fft_ad_family_id(operation),
        role,
        "FFT operation has no semantic AD rule",
    )
}

#[cfg(feature = "autodiff")]
fn semantic_fft_unsupported_family(
    family_id: &'static str,
    role: SemanticAdRuleKind,
    message: impl Into<String>,
) -> SemanticAdError {
    SemanticAdError::Unsupported {
        family_id,
        role: match role {
            SemanticAdRuleKind::Linearize => {
                tenferro_ad::semantic_extension::SemanticAdRuleRole::Linearize
            }
            SemanticAdRuleKind::Transpose => {
                tenferro_ad::semantic_extension::SemanticAdRuleRole::LinearTranspose
            }
        },
        message: message.into(),
    }
}

/// Return the semantic-program FFT extension AD rule set.
#[cfg(feature = "autodiff")]
///
/// # Errors
///
/// Returns [`SemanticExtensionRegistryError::MalformedFamilyId`] if the FFT
/// family identifier is invalid, or
/// [`SemanticExtensionRegistryError::DuplicateRule`] if a rule for the family
/// and role is already registered.
pub fn semantic_ad_rules(
) -> std::result::Result<SemanticExtensionRuleSet, SemanticExtensionRegistryError> {
    SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(FftAdRule))?
        .with_linear_transpose(Arc::new(FftAdRule))?
        .with_primal_vjp(Arc::new(FftAdRule))
}

pub(crate) fn execute_fft_extension_reads_session(
    op: &FftOp,
    inputs: &[TensorRead<'_>],
    ctx: &mut ExtensionExecutionContext<'_, dyn Engine + '_>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let (session, caches) = ctx.parts_mut();
    execute_fft_extension_reads_on_session(op, inputs, session, caches)
}

fn execute_fft_extension_reads_for_capability<B: FftBackend + ?Sized>(
    op: &FftOp,
    inputs: &[TensorRead<'_>],
    session: &mut B,
    caches: &mut ExtensionCacheStore,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if inputs.len() != 1 {
        return Err(tenferro_tensor::Error::invalid_argument(
            "tenferro-fft",
            "inputs",
            format!("expected 1 input, got {}", inputs.len()),
        ));
    }
    Ok(vec![execute_fft_op(
        op,
        &inputs[0],
        session,
        FftExecutionCache::engine_owned(caches),
    )?])
}

/// Execute one validated FFT request as successive one-axis backend calls.
///
/// This is the allocating axis loop: the [`FftExecutor`] transforms, the one-shot
/// n-dimensional [`FftOps`] form and the traced/extension execution path enter
/// here; the `_into` forms run their own schedule (`executor_into::Schedule`).
/// Each iteration hands the backend a single-axis [`FftPlanSpec`], so the
/// backend runs its own plan for that length and dtype (`rustfft`/`realfft` on
/// CPU, a one-dimensional `cufftPlanMany` on CUDA) and reuses it from the shared
/// plan cache. Nothing here computes a transform: this function owns only the
/// axis order, the per-axis operation, and the intermediate shape bookkeeping.
fn execute_fft_op<B: FftBackend + ?Sized>(
    op: &FftOp,
    input: &TensorRead<'_>,
    session: &mut B,
    mut cache: FftExecutionCache<'_>,
) -> tenferro_tensor::Result<Tensor> {
    let mut current: Option<Tensor> = None;
    for index in op.execution_order() {
        let (dtype, shape) = match &current {
            Some(tensor) => (tensor.dtype(), tensor.shape().to_vec()),
            None => (input.dtype(), input.shape().to_vec()),
        };
        let spec = op.step_spec(index, dtype, &shape);
        let step_name = fft_op_name(spec.operation());
        let read = match &current {
            Some(tensor) => TensorRead::Tensor(tensor),
            None => input.clone(),
        };
        // The borrowed-view hook rejects an unusable placement before
        // canonicalization. An owned tensor keeps the backend's own placement
        // contract instead, where a managed CPU tensor is a legal input.
        if matches!(&read, TensorRead::View(_)) {
            session.validate_fft_read_input(step_name, &read)?;
        }
        let output = session.execute_fft_read(
            read,
            &spec,
            FftExecutionCache::with_owner(cache.owner(), cache.store_mut()),
        )?;
        current = Some(output);
    }
    current.ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(
            "tenferro-fft",
            "axes",
            "FFT requires at least one axis",
        )
    })
}

fn execute_fft_extension_reads_on_session(
    op: &FftOp,
    inputs: &[TensorRead<'_>],
    session: &mut dyn Engine,
    caches: &mut ExtensionCacheStore,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if let Some(result) = with_cpu_engine(session, |session| {
        execute_fft_extension_reads_for_capability(op, inputs, session, caches)
    }) {
        return result;
    }
    #[cfg(feature = "cuda")]
    if let Some(result) = with_cuda_engine(session, |session| {
        execute_fft_extension_reads_for_capability(op, inputs, session, caches)
    }) {
        return result;
    }
    Err(tenferro_tensor::Error::unsupported(
        fft_op_name(op.operation),
        "selected backend session does not expose an FFT execution capability",
    ))
}

define_extension_runtime! {
    runtime = FftRuntime,
    family_id = FFT_EXTENSION_FAMILY_ID,
    op_type = FftOp,
    execute_on_borrowed_engine = execute_fft_extension_reads_in_session,
    borrowed_engine_supported = fft_borrowed_engine_supported,
}

/// Adapter from the scheduler/`apply_eager` borrowed-session shape to the
/// existing FFT session executor. Reuses the same forward kernel already shared
/// by the owner and eager paths; do not reimplement it here.
fn execute_fft_extension_reads_in_session(
    op: &FftOp,
    session: &mut dyn Engine,
    caches: &mut ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let mut ctx = ExtensionExecutionContext::new(session, caches);
    execute_fft_extension_reads_session(op, inputs, &mut ctx)
}

fn fft_borrowed_engine_supported<B: Engine + 'static>(_op: &FftOp) -> bool {
    // The session executor routes CPU/CUDA/WebGPU through their FftBackend exec
    // sessions; keep scheduler-session admission consistent with the backends
    // that `execute_fft_extension_reads_on_session` actually handles.
    let type_id = std::any::TypeId::of::<B>();
    type_id == std::any::TypeId::of::<tenferro_cpu::CpuEngine>() || {
        #[cfg(feature = "cuda")]
        {
            type_id == std::any::TypeId::of::<CudaEngine>()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }
}

fn apply_unary_r2rn(
    op_name: &'static str,
    input: &TracedTensor,
    kinds: &[R2rKind],
    lengths: Option<&[usize]>,
    length_argument: &'static str,
    axes: &[isize],
    norm: R2rNorm,
) -> Result<TracedTensor> {
    let concrete_shape = input.try_concrete_shape();
    let op = Arc::new(
        validated_r2r_op(
            op_name,
            kinds,
            Some(input.dtype()),
            input.rank(),
            concrete_shape.as_deref(),
            lengths,
            length_argument,
            axes,
            norm,
        )
        .map_err(graph_build_fft_error)?,
    );
    let mut outputs = apply(op, &[input])?;
    outputs
        .pop()
        .ok_or_else(|| Error::Internal("FFT extension declares exactly one output".into()))
}

fn apply_unary_dhtn(
    op_name: &'static str,
    input: &TracedTensor,
    lengths: Option<&[usize]>,
    length_argument: &'static str,
    axes: &[isize],
    norm: R2rNorm,
) -> Result<TracedTensor> {
    let concrete_shape = input.try_concrete_shape();
    let op = Arc::new(
        validated_dht_op(
            op_name,
            Some(input.dtype()),
            input.rank(),
            concrete_shape.as_deref(),
            lengths,
            length_argument,
            axes,
            norm,
        )
        .map_err(graph_build_fft_error)?,
    );
    let mut outputs = apply(op, &[input])?;
    outputs
        .pop()
        .ok_or_else(|| Error::Internal("FFT extension declares exactly one output".into()))
}

fn apply_unary_fftn(
    op_name: &'static str,
    input: &TracedTensor,
    operation: FftOperation,
    lengths: Option<&[usize]>,
    length_argument: &'static str,
    axes: &[isize],
    norm: FftNorm,
) -> Result<TracedTensor> {
    let concrete_shape = input.try_concrete_shape();
    let op = Arc::new(
        validated_fft_op(
            op_name,
            operation,
            Some(input.dtype()),
            input.rank(),
            concrete_shape.as_deref(),
            lengths,
            length_argument,
            axes,
            norm,
        )
        .map_err(graph_build_fft_error)?,
    );
    let mut outputs = apply(op, &[input])?;
    outputs
        .pop()
        .ok_or_else(|| Error::Internal("FFT extension declares exactly one output".into()))
}

/// Re-raise a rejected traced or eager request as a graph-build validation error.
///
/// The request validator is shared with the concrete path and reports
/// `tenferro_tensor` errors; the graph-building surfaces report the same
/// validation failure at graph-build time.
fn graph_build_fft_error(error: tenferro_tensor::Error) -> Error {
    match error {
        tenferro_tensor::Error::Validation { op, source } => {
            Error::validation(op, ErrorPhase::GraphBuild, source)
        }
        other => Error::from(other),
    }
}

/// Lengths of a one-axis request, so the one-dimensional entry points are the
/// ordinary n-dimensional builder with a single axis.
fn single_axis_lengths(n: Option<usize>) -> Option<[usize; 1]> {
    n.map(|n| [n])
}

fn normalize_axis(op: &'static str, axis: isize, rank: usize) -> tenferro_tensor::Result<usize> {
    if rank == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "rank",
            "FFT requires rank >= 1",
        ));
    }
    // One shared normalization; the error keeps the caller's signed axis.
    tenferro_tensor::normalize_axis(axis, rank)
        .map_err(|source| tenferro_tensor::Error::validation(op, source))
}

/// Build the one-axis operation descriptor used by the eager builder, which
/// validates the dtype itself.
#[cfg(feature = "autodiff")]
#[allow(clippy::too_many_arguments)]
fn prepare_runtime_fft_op(
    op_name: &'static str,
    operation: FftOperation,
    rank: usize,
    concrete_shape: Option<&[usize]>,
    n: Option<usize>,
    axis: isize,
    norm: FftNorm,
) -> Result<FftOp> {
    let lengths = single_axis_lengths(n);
    validated_fft_op(
        op_name,
        operation,
        None,
        rank,
        concrete_shape,
        lengths.as_ref().map(|lengths| lengths.as_slice()),
        "n",
        &[axis],
        norm,
    )
    .map_err(graph_build_fft_error)
}

fn runtime_forward_fft_operation(dtype: DType) -> Result<FftOperation> {
    match dtype {
        DType::C32 | DType::C64 => Ok(FftOperation::C2cForward),
        DType::F32 | DType::F64 => Ok(FftOperation::R2cFull),
        DType::I32 | DType::I64 | DType::Bool | DType::External(_) => Err(
            runtime_unsupported_dtype("fft", dtype, "F32, F64, C32, or C64"),
        ),
    }
}

fn require_runtime_dtype(
    op: &'static str,
    dtype: DType,
    supported: &[DType],
    expected: &'static str,
) -> Result<()> {
    if supported.contains(&dtype) {
        Ok(())
    } else {
        Err(runtime_unsupported_dtype(op, dtype, expected))
    }
}

fn runtime_unsupported_dtype(op: &'static str, dtype: DType, expected: &'static str) -> Error {
    Error::extension(
        op,
        ErrorPhase::GraphBuild,
        FFT_EXTENSION_FAMILY_ID,
        ErrorKind::Unsupported,
        FftError::UnsupportedDType {
            op,
            dtype,
            expected,
        },
    )
}

/// Symbolic companion of [`transform_len`].
///
/// It has to apply the same "transform length must be positive" rule: otherwise
/// compile-time preparation publishes a zero extent for an input that the
/// concrete path rejects.
fn transform_len_dim(n: Option<usize>, input_dim: &SymDim) -> tenferro_tensor::Result<SymDim> {
    let len = n.map(SymDim::from).unwrap_or_else(|| input_dim.clone());
    if len.constant_value() == Some(0) {
        return Err(tenferro_tensor::Error::invalid_argument(
            "fft",
            "transform length",
            "must be positive",
        ));
    }
    Ok(len)
}

fn transform_len_dim_r2r_or_dht(
    n: Option<usize>,
    input_dim: &SymDim,
    operation: FftOperation,
) -> tenferro_tensor::Result<SymDim> {
    let len = n.map(SymDim::from).unwrap_or_else(|| input_dim.clone());
    if let Some(v) = len.constant_value() {
        validate_r2r_or_dht_len(fft_op_name(operation), "transform length", operation, v)?;
    }
    Ok(len)
}

fn expected_dtype_description(operation: FftOperation) -> &'static str {
    match operation {
        FftOperation::C2cForward | FftOperation::C2cInverse | FftOperation::C2r => "C32 or C64",
        FftOperation::R2cFull | FftOperation::R2cOnesided => "F32 or F64",
        FftOperation::R2r(_) | FftOperation::Dht => "F32, F64, C32, or C64",
    }
}

fn fft_op_name(operation: FftOperation) -> &'static str {
    match operation {
        FftOperation::C2cForward => "fft",
        FftOperation::C2cInverse => "ifft",
        FftOperation::R2cFull | FftOperation::R2cOnesided => "rfft",
        FftOperation::C2r => "irfft",
        FftOperation::R2r(_) => "r2r",
        FftOperation::Dht => "dht",
    }
}

#[cfg(feature = "autodiff")]
fn fft_ad_family_id(operation: FftOperation) -> &'static str {
    match operation {
        FftOperation::C2cForward | FftOperation::C2cInverse => FFT_EXTENSION_FAMILY_ID,
        FftOperation::R2cFull | FftOperation::R2cOnesided => "tenferro-fft.rfft.v1",
        FftOperation::C2r => "tenferro-fft.irfft.v1",
        FftOperation::R2r(_) => "tenferro-fft.r2r.v1",
        FftOperation::Dht => "tenferro-fft.dht.v1",
    }
}

fn transform_len_r2r_or_dht(
    shape: &[usize],
    axis: usize,
    n: Option<usize>,
    operation: FftOperation,
) -> tenferro_tensor::Result<usize> {
    let op = fft_op_name(operation);
    validate_axis(op, shape, axis)?;
    let len = n.unwrap_or(shape[axis]);
    validate_r2r_or_dht_len(op, "transform length", operation, len)?;
    Ok(len)
}

fn output_shape_r2r_or_dht(
    shape: &[usize],
    axis: usize,
    n: Option<usize>,
    operation: FftOperation,
) -> tenferro_tensor::Result<Vec<usize>> {
    let len = transform_len_r2r_or_dht(shape, axis, n, operation)?;
    let mut out_shape = shape.to_vec();
    out_shape[axis] = len;
    Ok(out_shape)
}

fn output_shape_c2c(
    shape: &[usize],
    axis: usize,
    n: Option<usize>,
) -> tenferro_tensor::Result<Vec<usize>> {
    let len = transform_len(shape, axis, n)?;
    let mut out_shape = shape.to_vec();
    out_shape[axis] = len;
    Ok(out_shape)
}

fn output_shape_r2c(
    shape: &[usize],
    axis: usize,
    n: Option<usize>,
    onesided: bool,
) -> tenferro_tensor::Result<Vec<usize>> {
    let len = transform_len(shape, axis, n)?;
    let mut out_shape = shape.to_vec();
    out_shape[axis] = if onesided { len / 2 + 1 } else { len };
    Ok(out_shape)
}

fn output_shape_c2r(
    shape: &[usize],
    axis: usize,
    n: Option<usize>,
) -> tenferro_tensor::Result<Vec<usize>> {
    validate_axis("irfft", shape, axis)?;
    let input_len = shape[axis];
    let len = match n {
        Some(len) => len,
        None => default_c2r_output_len(input_len)?,
    };
    if len == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            "irfft",
            "output length",
            "must be positive",
        ));
    }
    validate_c2r_spectrum_len(input_len, len)?;
    let mut out_shape = shape.to_vec();
    out_shape[axis] = len;
    Ok(out_shape)
}

fn output_dim_c2r(input_dim: &SymDim, n: Option<usize>) -> tenferro_tensor::Result<SymDim> {
    match (input_dim.constant_value(), n) {
        (Some(input_len), Some(output_len)) => {
            if output_len == 0 {
                return Err(tenferro_tensor::Error::invalid_argument(
                    "irfft",
                    "output length",
                    "must be positive",
                ));
            }
            validate_c2r_spectrum_len(input_len, output_len)?;
            Ok(SymDim::from(output_len))
        }
        (Some(input_len), None) => {
            let output_len = default_c2r_output_len(input_len)?;
            if output_len == 0 {
                return Err(tenferro_tensor::Error::invalid_argument(
                    "irfft",
                    "output length",
                    "must be positive",
                ));
            }
            Ok(SymDim::from(output_len))
        }
        (None, Some(output_len)) => {
            if output_len == 0 {
                return Err(tenferro_tensor::Error::invalid_argument(
                    "irfft",
                    "output length",
                    "must be positive",
                ));
            }
            Ok(SymDim::from(output_len))
        }
        (None, None) => Ok((input_dim.clone() - 1usize) * 2usize),
    }
}

fn default_c2r_output_len(input_len: usize) -> tenferro_tensor::Result<usize> {
    if input_len == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            "irfft",
            "input spectrum axis length",
            "must be positive",
        ));
    }
    input_len
        .checked_sub(1)
        .and_then(|len| len.checked_mul(2))
        .ok_or_else(|| {
            tenferro_tensor::Error::invalid_argument(
                "irfft",
                "default output length",
                "overflows usize",
            )
        })
}

fn validate_c2r_spectrum_len(
    input_len: usize,
    output_len: usize,
) -> tenferro_tensor::Result<usize> {
    let expected = output_len / 2 + 1;
    if input_len != expected {
        return Err(tenferro_tensor::Error::invalid_argument(
            "irfft",
            "spectrum",
            format!(
                "one-sided spectrum axis length mismatch: expected {expected} for output length {output_len}, got {input_len}"
            ),
        ));
    }
    Ok(expected)
}

fn transform_len(shape: &[usize], axis: usize, n: Option<usize>) -> tenferro_tensor::Result<usize> {
    validate_axis("fft", shape, axis)?;
    let len = n.unwrap_or(shape[axis]);
    if len == 0 {
        return Err(tenferro_tensor::Error::invalid_argument(
            "fft",
            "transform length",
            "must be positive",
        ));
    }
    Ok(len)
}

fn validate_axis(op: &'static str, shape: &[usize], axis: usize) -> tenferro_tensor::Result<()> {
    if axis >= shape.len() {
        return Err(tenferro_tensor::Error::axis_out_of_bounds(
            op,
            axis,
            shape.len(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod concrete_tests;

#[cfg(test)]
mod nd_tests;

#[cfg(test)]
mod lib_tests;
