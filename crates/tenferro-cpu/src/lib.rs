//! CPU execution engine and kernels.
//!
//! There is one CPU backend: faer-backed `tlinalg` for linalg and
//! `cpueinsum`/`tcontract` for contraction, linked unconditionally. The crate has
//! no backend feature. `ledger` and `route-report` are off by default, gate
//! host-check hooks that are `#[doc(hidden)]`, and change no numerical path; the
//! kernel-selection features are listed under [Cargo features](#cargo-features).
//!
//! # Cargo features
//!
//! | Feature | Enables |
//! |---|---|
//! | `full` (default) | Every kernel below: the union of the `dtype-*` and op-family features. `ledger` and `route-report` are not part of it. |
//! | `dtype-f64`, `dtype-f32` | Real kernels. |
//! | `dtype-c64`, `dtype-c32` | Complex kernels; each turns on the real dtype of the same precision (`dtype-c64` turns on `dtype-f64`, `dtype-c32` turns on `dtype-f32`), because complex `abs`, `eigh` eigenvalues and `svd` singular values are real. |
//! | `dtype-i32`, `dtype-i64`, `dtype-bool` | Integer and boolean kernels. |
//! | `fused` | The fused elementwise executor (`tenferro-cpu-fused`). |
//! | `nn` | Softmax and fused-activation kernels (`strided-nn`, `elem-simd-math`). |
//! | `simd-math` | The vectorised `exp`/`log`/... kernels (`elem-simd-math`); off, the same op runs the scalar `libm` path, a performance trade rather than a fallback. |
//! | `ledger`, `route-report` | Host-check hooks, off by default. |
//!
//! The features only choose which kernels are compiled; they never touch the CPU instruction
//! set (SIMD is picked at run time, never at build time). Tensor types and public signatures do
//! not depend on them: creating a `c64` tensor always succeeds. Running a kernel that was
//! compiled out returns `Error::Unsupported` naming the missing feature; it never casts to
//! another dtype and never falls back to a slower path. A smaller build is explicit:
//! `default-features = false, features = ["dtype-f64"]`. `tenferro-linalg`, `tenferro-einsum`
//! and `tenferro-fft` expose the same names and forward them here. The single-precision and
//! complex buffer-pool slots exist in every build (storage, not kernels).
//!
//! # Binary size
//!
//! A downstream release binary shrinks most by setting `lto = "fat"` and
//! `codegen-units = 1` under `[profile.release]` in **its own** manifest (thin LTO does
//! not help; a library's profile does not reach its consumers). The dtype features above
//! are the next step. See the
//! [`Binary size` section of the README](https://github.com/tensor4all/tenferro-rs#binary-size)
//! for the measured effect, the build-time cost, and when the result does not hold.
//!
//! A [`CpuEngine`] owns one [`Pool`] built by the caller (or none) and the
//! workspace its operations write. Every operation takes the engine as `&mut`:
//!
//! ```rust
//! use tenferro_cpu::{Pool, CpuEngine};
//! use tenferro_tensor::{Tensor, TensorElementwise, TensorRead};
//!
//! let a = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
//! let b = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0])?;
//!
//! let mut serial = CpuEngine::serial();
//! let c = serial.add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))?;
//! assert_eq!(c.as_slice::<f64>()?, &[4.0, 6.0]);
//!
//! let mut parallel = CpuEngine::new(Pool::builder().threads(2).build()?);
//! let d = parallel.add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))?;
//! assert_eq!(d.as_slice::<f64>()?, &[4.0, 6.0]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![cfg_attr(docsrs, feature(doc_cfg))]
// A reduced build compiles dispatch arms out, which leaves helpers and imports that only those arms
// used; they are live in the default (`full`) build, where this lint stays on.
#![cfg_attr(
    not(feature = "full"),
    allow(unused_imports, unused_variables, unused_mut, dead_code)
)]
/// The Rust scalar type behind a preset variant name a macro received.
macro_rules! preset_scalar {
    (F32) => {
        f32
    };
    (F64) => {
        f64
    };
    (I32) => {
        i32
    };
    (I64) => {
        i64
    };
    (Bool) => {
        bool
    };
    (C32) => {
        num_complex::Complex32
    };
    (C64) => {
        num_complex::Complex64
    };
}
mod activation;
mod analytic;
pub mod backend;
mod batch_policy;
mod blas1;
mod borrowed_engine;
pub(crate) mod buffer_pool {
    pub use tenferro_cpu_basic::buffer_pool::*;
}
mod capability;
mod dot_runtime;
pub(crate) use tenferro_cpu_basic::PooledUninitOutput;
pub(crate) use tenferro_cpu_basic::{erased_raw_strided_ref, erased_raw_strided_uninit_mut};
pub(crate) use tenferro_internal_cpu_kernels::elementwise;
mod contraction;
mod engine;
mod exec_session;
mod plan_cache;
#[cfg(any(test, feature = "route-report"))]
#[doc(hidden)]
pub use contraction::take_last_plan_route;
pub use contraction::ContractionWorkspaces;
#[cfg(any(test, feature = "route-report"))]
#[doc(hidden)]
pub use contraction::{take_last_dot_route, DotRoute};
pub use contraction::{DotLayout, PreparedDot};

/// CPU capability-table lookups performed by `require_cpu_capability` on the
/// current thread. Test and benchmark instrumentation (tenferro-rs#2874 stage 3);
/// not stable API.
#[doc(hidden)]
#[must_use]
pub fn cpu_capability_lookup_count() -> u64 {
    light_kernel::capability_lookup_count()
}

/// Entries of the CPU activation kernel (`TensorAnalytic::activation_read`, the one
/// CPU implementation of sigmoid, silu, softplus, gelu and gelu_tanh) on the current
/// thread. Test instrumentation for the reachability checks of tenferro-rs#3138: the
/// direct API, the eager session and traced programs must all reach this kernel; not
/// stable API.
#[doc(hidden)]
#[must_use]
pub fn cpu_activation_kernel_count() -> u64 {
    activation::activation_kernel_entry_count()
}

thread_local! {
    /// `SoftmaxRow` kernel entries on this thread (test and benchmark instrumentation).
    static SOFTMAX_ROW_KERNEL_ENTRIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Record one entry of the CPU `SoftmaxRow` kernel on the calling thread.
#[cfg(feature = "nn")]
pub(crate) fn count_softmax_row_kernel_entry() {
    SOFTMAX_ROW_KERNEL_ENTRIES.with(|count| count.set(count.get() + 1));
}

/// Entries of the CPU `SoftmaxRow` kernel (`Engine::softmax_row_read` and
/// `Engine::softmax_row_vjp_read`) on the current thread. Test instrumentation for
/// reachability checks of tenferro-rs#3138; not stable API.
#[doc(hidden)]
#[must_use]
pub fn cpu_softmax_row_kernel_count() -> u64 {
    SOFTMAX_ROW_KERNEL_ENTRIES.with(std::cell::Cell::get)
}

thread_local! {
    /// `NormRow` kernel entries on this thread (test and benchmark instrumentation).
    static NORM_ROW_KERNEL_ENTRIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Record one entry of the CPU `NormRow` kernel on the calling thread.
#[cfg(feature = "nn")]
pub(crate) fn count_norm_row_kernel_entry() {
    NORM_ROW_KERNEL_ENTRIES.with(|count| count.set(count.get() + 1));
}

/// Entries of the CPU `NormRow` kernel (`Engine::norm_row_read` and the two
/// `NormRow` VJP hooks) on the current thread. Test instrumentation for reachability
/// checks of tenferro-rs#3138; not stable API.
///
/// # Examples
///
/// ```
/// let before = tenferro_cpu::cpu_norm_row_kernel_count();
/// assert_eq!(tenferro_cpu::cpu_norm_row_kernel_count(), before);
/// ```
#[doc(hidden)]
#[must_use]
pub fn cpu_norm_row_kernel_count() -> u64 {
    NORM_ROW_KERNEL_ENTRIES.with(std::cell::Cell::get)
}

/// CPU destination-layout injectivity validation passes performed on the
/// current thread. Test and benchmark instrumentation (tenferro-rs#2874 stage 3);
/// not stable API.
#[doc(hidden)]
#[must_use]
pub fn cpu_injectivity_validation_count() -> u64 {
    tenferro_cpu_basic::injectivity_validation_count()
}
mod gemm;
mod indexed_plan_cache;
mod indexing;
mod light_kernel;
#[cfg(feature = "nn")]
mod norm_row;
mod operand;
mod parallel;
mod provider;
mod random;
mod reduction;
mod runtime_adapter;
mod simd_math;
#[cfg(feature = "nn")]
mod softmax;
mod structural;
#[cfg(test)]
pub(crate) mod test_support;
mod uninit_output;

use num_complex::{Complex32, Complex64};
#[cfg(test)]
use strided_kernel::col_major_strides as kernel_col_major_strides;
#[cfg(test)]
use strided_kernel::StridedArray;

pub(crate) use tenferro_tensor::*;
use threadteam::Exec;

/// Stable identity of the CPU backend (there is only faer).
#[doc(hidden)]
pub fn cpu_provider_id() -> &'static str {
    "tenferro.cpu.faer"
}

pub(crate) fn cpu_contraction_unsupported_dtype_message(dtype: DType) -> String {
    let remedy = matches!(dtype, DType::I32 | DType::I64)
        .then_some(format!("; convert {dtype:?} to F64 before contraction"));
    format!(
        "CPU contraction providers support F32/F64/C32/C64{}",
        remedy.unwrap_or_default()
    )
}

pub use batch_policy::{with_batch_policy, CpuBatchPolicy, CpuBatchStrategy, CpuBatchThresholds};
/// The scalar bound of [`UninitOutput`] and [`BufferPool`], re-exported so a signature that
/// names it resolves from the public API; see the trait for the types that satisfy it.
#[doc(inline)]
pub use buffer_pool::PoolScalar;

pub use borrowed_engine::with_borrowed_cpu_engine;
pub use buffer_pool::{BufferPool, BufferPoolStats};
pub use capability::cpu_capabilities;
pub use dot_runtime::{validate_cpu_host_read, validate_cpu_host_write};
pub use engine::{
    CpuEngine, CpuEngineError, PerNumaNodeError, PerNumaNodeOptions, SerialCtx,
    TeamReservationError,
};
#[doc(hidden)]
pub use gemm::GemmAnalysisCache;
pub use indexed_plan_cache::IndexedPlanCacheLimits;
pub use plan_cache::CpuPlanCache;
pub use provider::{reshape_tensor, with_materialized_tensor_read};
pub use runtime_adapter::{
    runtime_engine_id, runtime_engine_registration, runtime_engine_registration_with_id,
    runtime_hardware_class,
};
/// Ordinary CPU entry points that take a caller-provided destination and the
/// caller's own arithmetic instead of the typed pool.
pub use tenferro_internal_cpu_kernels::scalar_ops::{
    scalar_binary_into, scalar_fold, AddOp, BinaryScalarOp, MulOp, SubOp,
};
pub use tenferro_internal_cpu_kernels::{same_variant_pair, same_variant_unary};
/// The placement types of the CPU stack, re-exported so callers need no separate
/// dependency: build a [`Pool`] with [`Pool::builder`] and hand it to
/// [`CpuEngine::new`], or build per-node engines with [`CpuEngine::per_numa_node`]
/// (which returns [`NodeKey`]s, re-exported here and from
/// `tenferro_cpu::threadteam::NodeKey`). The token every fan-out entry takes is
/// `tenferro_cpu::threadteam::Exec`; it is not re-exported at the root because
/// [`CpuEngine::exec`] returns the different `tcontract_exec::Exec` bundle.
pub use threadteam;
pub use threadteam::{NodeKey, Pool, PoolBuilder};
pub use uninit_output::UninitOutput;

/// Visit the [`CpuEngine`] behind a type-erased engine, if it is one.
///
/// This is a backend-leaf capability bridge. The exact engine marker is checked
/// before the erased pointer is reconstructed, and the callback cannot return a
/// borrow of the engine, so the reconstructed reference stays within the
/// caller's borrow of `engine`.
///
/// It is the CPU counterpart of `tenferro_gpu::cuda::raw::with_cuda_engine`: an extension
/// kernel written against a generic `B: Engine` (the `execute_reads` callback of
/// `tenferro_runtime::extension::define_extension_runtime!`) uses it to reach the
/// [`CpuEngine`] and, for example, take a pooled output with [`CpuEngine::uninit_output`].
/// It returns `None` for any other engine, so the kernel keeps its portable path.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::{with_cpu_engine, CpuEngine};
/// use tenferro_tensor::Engine;
///
/// let mut engine = CpuEngine::serial();
/// let erased: &mut dyn Engine = &mut engine;
/// assert_eq!(with_cpu_engine(erased, |cpu| cpu.num_threads()), Some(1));
///
/// // A pooled output through the erased engine.
/// let out = with_cpu_engine(erased, |cpu| cpu.uninit_output::<f64>(vec![4]))
///     .expect("a CpuEngine")?;
/// drop(out);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub fn with_cpu_engine<B, R>(engine: &mut B, f: impl FnOnce(&mut CpuEngine) -> R) -> Option<R>
where
    B: tenferro_tensor::Engine + ?Sized,
{
    let data = engine
        .native_engine()?
        .into_marked_ptr::<exec_session::CpuEngineMarker>()?;
    // SAFETY: only `CpuEngine::native_engine` creates a token with the
    // crate-private `CpuEngineMarker`, and it points that token at a live
    // `CpuEngine`. The token borrowed `*engine` exclusively, and this function
    // keeps holding `engine: &mut B` for the whole visit. `R` is chosen by the
    // caller before the callback's borrow exists, so the reconstructed
    // reference cannot escape the original borrow.
    Some(unsafe { f(data.cast::<CpuEngine>().as_mut()) })
}

/// The faer build this crate links, re-exported for downstream direct calls.
///
/// Direct faer work on tenferro-owned host storage borrows column-major slices
/// and needs no engine handle, so no faer value crosses a tenferro boundary and
/// a separately pinned `faer` cannot meet a confusing type mismatch (#1939).
/// Spelling the call through this path still resolves the exact build tenferro
/// links, which avoids compiling a second faer into one binary; an application
/// that must control the faer version itself can add a direct dependency
/// instead. For work that should use the engine's threads, take the engine's
/// token (`engine.exec()?`): a multi-thread engine's token carries its
/// `threadteam::Team` (`token.carries_team()`), and `token.team(|team| ..)` hands
/// faer `Par::Team(team)`. Keep `Par::Seq` otherwise; `Par::rayon` is never used.
///
/// No tenferro function takes a faer type in its signature; this is a
/// re-export for direct calls, not the shape of the tenferro API. Passing a
/// faer type through a tenferro signature would make faer's version part of
/// this crate's public surface.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu::faer::{linalg::matmul::matmul, Accum, Mat, MatRef, Par};
///
/// let identity = [1.0_f64, 0.0, 0.0, 1.0];
/// let a = [1.0_f64, 3.0, 2.0, 4.0];
/// let mut out = Mat::<f64>::zeros(2, 2);
/// matmul(
///     out.as_mut(),
///     Accum::Replace,
///     MatRef::from_column_major_slice(&identity, 2, 2),
///     MatRef::from_column_major_slice(&a, 2, 2),
///     1.0,
///     Par::Seq,
/// );
/// assert_eq!(*out.as_ref().get(1, 0), 3.0);
/// ```
pub use faer;

// Unit tests exercise the pool-aware kernels through the former convenience
// names without restoring those names to the production crate surface.
#[cfg(test)]
pub(crate) use analytic::pow;
#[cfg(test)]
macro_rules! test_elementwise_wrapper {
    ($name:ident($($arg:ident: $ty:ty),*) => $with_pool:ident) => {
        pub(crate) fn $name($($arg: $ty),*) -> crate::Result<Tensor> {
            let mut buffers = BufferPool::new();
            elementwise::$with_pool(&mut buffers, $($arg),*, Exec::serial())
        }
    };
}
#[cfg(test)]
test_elementwise_wrapper!(abs(input: &Tensor) => abs_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(add(lhs: &Tensor, rhs: &Tensor) => add_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(clamp(input: &Tensor, lower: &Tensor, upper: &Tensor) => clamp_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(compare(lhs: &Tensor, rhs: &Tensor, dir: &CompareDir) => compare_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(conj(input: &Tensor) => conj_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(div(lhs: &Tensor, rhs: &Tensor) => div_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(maximum(lhs: &Tensor, rhs: &Tensor) => maximum_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(minimum(lhs: &Tensor, rhs: &Tensor) => minimum_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(mul(lhs: &Tensor, rhs: &Tensor) => mul_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(neg(input: &Tensor) => neg_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(rem(lhs: &Tensor, rhs: &Tensor) => rem_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(select(pred: &Tensor, on_true: &Tensor, on_false: &Tensor) => select_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(sign(input: &Tensor) => sign_with_pool);
#[cfg(test)]
test_elementwise_wrapper!(sub(lhs: &Tensor, rhs: &Tensor) => sub_with_pool);
#[cfg(test)]
pub(crate) use indexing::{dynamic_slice, dynamic_update_slice, gather, pad, scatter};
#[cfg(test)]
pub(crate) use reduction::{reduce_max, reduce_min, reduce_prod, reduce_sum, reduce_sum_squares};
#[cfg(test)]
pub(crate) use structural::{
    broadcast_in_dim, embed_diagonal, extract_diagonal, reshape, transpose, tril, triu,
};

/// Engine-scoped CPU scratch-pool API for operation-family crates.
///
/// This module is not an application-facing tensor API. It exists so
/// operation crates that implement CPU kernels can share a `CpuEngine`'s
/// allocation pool without exposing the pool as a general public contract.
#[doc(hidden)]
pub mod linalg_interop {
    pub use crate::buffer_pool::{BufferPool, PoolScalar};
    pub use tenferro_cpu_basic::PooledUninitOutput;
    pub use tenferro_cpu_basic::{dtype_disabled, dtype_enabled};
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum CpuNumericalError {
    #[error("{op} received a negative integer exponent for dtype {dtype:?}")]
    NegativeIntegerExponent { op: &'static str, dtype: DType },
}

pub(crate) fn cpu_negative_integer_exponent(op: &'static str, dtype: DType) -> crate::Error {
    crate::Error::extension(
        op,
        "cpu",
        ErrorKind::NumericalFailure,
        CpuNumericalError::NegativeIntegerExponent { op, dtype },
    )
}

pub(crate) use tenferro_cpu_basic::{
    cpu_backend_buffer_error, cpu_non_host_operand_error, shared_view_read_slice, typed_host_data,
    typed_view, typed_view_from_view,
};
pub(crate) fn materialize_tensor_read_in_domain(
    buffers: &mut BufferPool,
    op: &'static str,
    input: TensorRead<'_>,
    domain: Option<&dyn SharedTensorAllocationDomain>,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    if let Some(domain) = domain {
        if input.backend_family().is_some() {
            return materialize_managed_read(op, input, domain);
        }
    }
    materialize_tensor_read(buffers, op, input, exec)
}

pub(crate) fn materialize_tensor_read(
    buffers: &mut BufferPool,
    op: &'static str,
    input: TensorRead<'_>,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    match input {
        TensorRead::Tensor(tensor) => clone_host_tensor_read(buffers, op, tensor),
        TensorRead::View(view) => materialize_tensor_view(buffers, op, view, exec),
    }
}

fn materialize_managed_read(
    op: &'static str,
    input: TensorRead<'_>,
    domain: &dyn SharedTensorAllocationDomain,
) -> crate::Result<Tensor> {
    if input.placement().memory_kind != MemoryKind::Managed {
        return Err(Error::host_access(
            op,
            HostAccessError::Unsupported { backend: "backend" },
        ));
    }
    match input.allocation_domain() {
        Some(actual) if actual == domain.id() => {}
        Some(actual) => {
            return Err(Error::host_access(
                op,
                HostAccessError::ForeignDomain {
                    expected: domain.id(),
                    actual,
                },
            ))
        }
        None => {
            return Err(Error::host_access(
                op,
                HostAccessError::Unsupported { backend: "backend" },
            ))
        }
    }
    fn copy<T: TensorScalar>(
        op: &'static str,
        input: TypedTensorView<'_, T>,
        domain: &dyn SharedTensorAllocationDomain,
    ) -> crate::Result<Tensor> {
        // INVARIANT: semantic snapshots require independent storage, not a new
        // writable alias. Both mappings remain scoped to this same-domain copy.
        input.with_host_read(|source| {
            let mut output = domain.allocate(T::dtype(), input.shape())?;
            if output.shape() != input.shape()
                || output.placement().memory_kind != MemoryKind::Managed
                || TensorRead::from_tensor(&output).allocation_domain() != Some(domain.id())
            {
                return Err(Error::runtime_state(
                    op,
                    "shared allocator returned incompatible output",
                ));
            }
            let typed = output.as_typed_mut::<T>().ok_or_else(|| {
                Error::runtime_state(op, "shared allocator returned the wrong dtype")
            })?;
            if let Some(buffer) = typed.backend_buffer_mut() {
                buffer
                    .map_write()
                    .map_err(|error| Error::host_access(op, error))?
                    .copy_from_slice(source)
                    .map_err(|error| Error::host_access(op, error))?;
            } else {
                typed.with_host_write(|target| target.copy_from_slice(source))?;
            }
            Ok(output)
        })?
    }
    // Compact managed descriptors cover retained eager/traced values. Strided
    // managed canonicalization remains an explicit unsupported boundary.
    match preset_view(op, input)? {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => copy(op, view, domain),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => copy(op, view, domain),
        #[cfg(feature = "dtype-i32")]
        TensorView::I32(view) => copy(op, view, domain),
        #[cfg(feature = "dtype-i64")]
        TensorView::I64(view) => copy(op, view, domain),
        #[cfg(feature = "dtype-bool")]
        TensorView::Bool(view) => copy(op, view, domain),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => copy(op, view, domain),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => copy(op, view, domain),
        #[allow(unreachable_patterns)]
        other => Err(tenferro_cpu_basic::dtype_disabled(op, other.dtype())),
    }
}

/// Borrow `read` as a preset-scalar view, or refuse a caller-owned payload.
///
/// [`TensorRead::tensor_view`] answers `None` for a tensor built with
/// [`Tensor::external`] (#2486); CPU kernels have no implementation for such a
/// payload, so `op` reports it as an unsupported dtype.
pub(crate) fn preset_view<'a>(op: &'static str, read: TensorRead<'a>) -> Result<TensorView<'a>> {
    let dtype = read.dtype();
    // The front door of every view-based kernel: a dtype compiled out of this build is refused
    // here, naming its feature, before any dispatch table is reached.
    tenferro_cpu_basic::check_dtype_enabled(op, dtype)?;
    read.tensor_view().ok_or_else(|| {
        tenferro_cpu_basic::unsupported_dtype_or_disabled(
            op,
            dtype,
            "an externally defined payload has no preset-scalar view on the CPU backend",
        )
    })
}

/// [`preset_view`] by reference: a `View` read is borrowed in place, and an owned
/// tensor read is viewed into `slot`, so nothing is moved or cloned per call (#2769).
pub(crate) fn preset_view_ref<'s, 'a>(
    op: &'static str,
    read: &'s TensorRead<'a>,
    slot: &'s mut Option<TensorView<'a>>,
) -> Result<&'s TensorView<'a>> {
    match read {
        TensorRead::View(view) => Ok(view),
        TensorRead::Tensor(tensor) => {
            let view = TensorRead::Tensor(tensor).tensor_view().ok_or_else(|| {
                Error::unsupported_dtype(
                    op,
                    tensor.dtype(),
                    "an externally defined payload has no preset-scalar view on the CPU backend",
                )
            })?;
            Ok(slot.insert(view))
        }
    }
}

pub(crate) fn copy_tensor_read_into(
    op: &'static str,
    src: TensorRead<'_>,
    dst: TensorWrite<'_>,
    exec: Exec<'_>,
) -> crate::Result<()> {
    let src_dtype = src.dtype();
    let dst_dtype = dst.dtype();
    macro_rules! copy_source {
        ($variant:ident, $src:expr) => {{
            let src = $src;
            match dst {
                TensorWrite::Tensor(dst)
                    if dst.dtype()
                        == <preset_scalar!($variant) as tenferro_tensor::TensorScalar>::dtype() =>
                {
                    let dst = dst
                        .as_typed_mut::<preset_scalar!($variant)>()
                        .expect("the dtype guard selects this arm");
                    let mut dst = dst.as_view_mut();
                    structural::typed_copy_view_into(&src, &mut dst, op, exec)
                }
                TensorWrite::View(TensorViewMut::$variant(mut dst)) => {
                    structural::typed_copy_view_into(&src, &mut dst, op, exec)
                }
                _ => Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
                    op, src_dtype, dst_dtype,
                )),
            }
        }};
    }
    /// The typed tensor behind a read adapter's tensor, or the refusal this adapter reports.
    fn read_refusal(tensor: &Tensor) -> crate::Error {
        tenferro_cpu_basic::unsupported_dtype_or_disabled(
            "copy_tensor_read_into",
            tensor.dtype(),
            "an externally defined payload is not a runtime read",
        )
    }

    match src {
        TensorRead::Tensor(tensor) => match tensor.dtype() {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => copy_source!(
                F32,
                tensor
                    .as_typed::<f32>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-f64")]
            DType::F64 => copy_source!(
                F64,
                tensor
                    .as_typed::<f64>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-i32")]
            DType::I32 => copy_source!(
                I32,
                tensor
                    .as_typed::<i32>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-i64")]
            DType::I64 => copy_source!(
                I64,
                tensor
                    .as_typed::<i64>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-bool")]
            DType::Bool => copy_source!(
                Bool,
                tensor
                    .as_typed::<bool>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-c32")]
            DType::C32 => copy_source!(
                C32,
                tensor
                    .as_typed::<Complex32>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            #[cfg(feature = "dtype-c64")]
            DType::C64 => copy_source!(
                C64,
                tensor
                    .as_typed::<Complex64>()
                    .ok_or_else(|| read_refusal(tensor))?
                    .as_view()
            ),
            // A caller-owned payload has no compact runtime read.
            DType::External(_) => Err(read_refusal(tensor)),
            #[allow(unreachable_patterns)]
            other => Err(tenferro_cpu_basic::dtype_disabled("read_refusal", other)),
        },
        #[cfg(feature = "dtype-f32")]
        TensorRead::View(TensorView::F32(src)) => copy_source!(F32, src),
        #[cfg(feature = "dtype-f64")]
        TensorRead::View(TensorView::F64(src)) => copy_source!(F64, src),
        #[cfg(feature = "dtype-i32")]
        TensorRead::View(TensorView::I32(src)) => copy_source!(I32, src),
        #[cfg(feature = "dtype-i64")]
        TensorRead::View(TensorView::I64(src)) => copy_source!(I64, src),
        #[cfg(feature = "dtype-bool")]
        TensorRead::View(TensorView::Bool(src)) => copy_source!(Bool, src),
        #[cfg(feature = "dtype-c32")]
        TensorRead::View(TensorView::C32(src)) => copy_source!(C32, src),
        #[cfg(feature = "dtype-c64")]
        TensorRead::View(TensorView::C64(src)) => copy_source!(C64, src),
        // A caller-owned payload is opaque here, so it cannot be copied into a
        #[allow(unreachable_patterns)]
        TensorRead::View(other) => Err(tenferro_cpu_basic::dtype_disabled("cpu", other.dtype())),
    }
}

/// Clone one owned host tensor into a fresh pooled allocation.
///
/// The accepted inputs are: host placement and a preset scalar
/// (`validate_cpu_host_view` + `typed_host_data`). `tenferro-ad`'s eager
/// leaf path states the same acceptance in `cpu_host_owned_read` so it can skip
/// the session, and `host_leaf_materialization_matches_the_cpu_backend_acceptance`
/// pins the two against each other. Change both together.
fn clone_host_tensor_read(
    buffers: &mut BufferPool,
    op: &'static str,
    tensor: &Tensor,
) -> crate::Result<Tensor> {
    macro_rules! clone_host {
        ($variant:ident, $tensor:expr) => {{
            structural::validate_cpu_host_view(op, "source", &$tensor.as_view())?;
            let src = typed_host_data(op, $tensor)?;
            let mut out =
                PooledUninitOutput::<preset_scalar!($variant)>::new(buffers, $tensor.shape())?;
            let dst = out.as_uninit_slice_mut();
            if src.len() != dst.len() {
                return Err(Error::validation(
                    op,
                    ValidationError::ShapeDataLengthMismatch {
                        expected: dst.len(),
                        actual: src.len(),
                    },
                ));
            }
            dst.write_copy_of_slice(src);
            // SAFETY: `write_copy_of_slice` initializes every logical destination element.
            let mut out = unsafe { out.assume_init_recycled()? };
            out.set_placement($tensor.placement().clone())?;
            Ok(Tensor::from_typed::<preset_scalar!($variant)>(out))
        }};
    }

    match tensor.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {
            let tensor = host_typed::<f32>(op, tensor)?;
            clone_host!(F32, tensor)
        }
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {
            let tensor = host_typed::<f64>(op, tensor)?;
            clone_host!(F64, tensor)
        }
        #[cfg(feature = "dtype-i32")]
        DType::I32 => {
            let tensor = host_typed::<i32>(op, tensor)?;
            clone_host!(I32, tensor)
        }
        #[cfg(feature = "dtype-i64")]
        DType::I64 => {
            let tensor = host_typed::<i64>(op, tensor)?;
            clone_host!(I64, tensor)
        }
        #[cfg(feature = "dtype-bool")]
        DType::Bool => {
            let tensor = host_typed::<bool>(op, tensor)?;
            clone_host!(Bool, tensor)
        }
        #[cfg(feature = "dtype-c32")]
        DType::C32 => {
            let tensor = host_typed::<Complex32>(op, tensor)?;
            clone_host!(C32, tensor)
        }
        #[cfg(feature = "dtype-c64")]
        DType::C64 => {
            let tensor = host_typed::<Complex64>(op, tensor)?;
            clone_host!(C64, tensor)
        }
        // A caller-owned payload is a compact host tensor, so a contiguous copy is
        // the payload itself, copied into storage this value owns. Sharing the
        // payload would alias the caller's storage instead of copying it.
        DType::External(_) => Ok(Tensor::external_with_placement(
            tensor
                .external_payload()
                .ok_or_else(|| host_typed_error(op, tensor))?
                .duplicate(),
            tensor.placement().clone(),
        )),
        #[allow(unreachable_patterns)]
        other => Err(tenferro_cpu_basic::dtype_disabled(
            "clone_host_tensor_read",
            other,
        )),
    }
}

/// The typed tensor behind `tensor`, or this module's refusal for a dtype it cannot clone.
///
/// Callers reach this from a match on `tensor.dtype()`, so `None` means the tag table and the
/// runtime dtype disagree rather than a caller mistake.
fn host_typed<'a, T: TensorScalar>(
    op: &'static str,
    tensor: &'a Tensor,
) -> crate::Result<&'a TypedTensor<T>> {
    tensor
        .as_typed::<T>()
        .ok_or_else(|| host_typed_error(op, tensor))
}

/// The refusal the accessor reports when the tag and the runtime dtype disagree.
fn host_typed_error(op: &'static str, tensor: &Tensor) -> crate::Error {
    tenferro_cpu_basic::unsupported_dtype_or_disabled(
        op,
        tensor.dtype(),
        "the CPU host clone requires a preset scalar",
    )
}

fn materialize_tensor_view(
    buffers: &mut BufferPool,
    op: &'static str,
    view: TensorView<'_>,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    macro_rules! materialize {
        ($variant:ident, $view:expr) => {{
            Ok(Tensor::from_typed::<preset_scalar!($variant)>(
                structural::typed_materialize_view_with_pool(buffers, &$view, op, exec)?,
            ))
        }};
    }

    match view {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => materialize!(F32, view),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => materialize!(F64, view),
        #[cfg(feature = "dtype-i32")]
        TensorView::I32(view) => materialize!(I32, view),
        #[cfg(feature = "dtype-i64")]
        TensorView::I64(view) => materialize!(I64, view),
        #[cfg(feature = "dtype-bool")]
        TensorView::Bool(view) => materialize!(Bool, view),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => materialize!(C32, view),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => materialize!(C64, view),
        #[allow(unreachable_patterns)]
        other => Err(tenferro_cpu_basic::dtype_disabled(
            "materialize_tensor_view",
            other.dtype(),
        )),
    }
}

/// Create an output array WITHOUT initializing element values.
///
/// # Safety
/// Caller must write every element before reading. The returned array
/// contains uninitialized data.
#[allow(clippy::uninit_vec)]
#[cfg(test)]
pub(crate) unsafe fn typed_array_uninit<T>(shape: &[usize]) -> StridedArray<T> {
    let total: usize = shape.iter().product();
    let strides = kernel_col_major_strides(shape);
    let mut data = Vec::with_capacity(total);
    // SAFETY: test-only helper is used for outputs whose elements are fully overwritten.
    unsafe { data.set_len(total) };
    // Invariant: `kernel_col_major_strides(shape)` and `total` describe the
    // compact column-major array for this validated test output shape.
    StridedArray::from_parts(data, shape, &strides, 0).expect("column-major output array")
}

#[cfg(test)]
pub(crate) fn tensor_from_array<T: Clone + tenferro_tensor::TensorScalar>(
    array: StridedArray<T>,
) -> TypedTensor<T> {
    // Invariant: `StridedArray` owns data whose length matches its validated dimensions.
    TypedTensor::from_vec_col_major(array.dims().to_vec(), array.into_data())
        .expect("strided array dimensions match owned data length")
}

#[cfg(test)]
mod tests;
