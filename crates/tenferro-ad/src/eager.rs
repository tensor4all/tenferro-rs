use std::cell::{Cell, RefCell};
use std::cmp::Reverse;
use std::collections::HashMap;
use std::env;
use std::fmt;
use std::marker::PhantomData;
use std::mem::{size_of, size_of_val};
use std::rc::Rc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};
use std::time::{Duration, Instant};

use lru::LruCache;
use num_complex::Complex64;

#[cfg(test)]
use computegraph::graph::Graph;
use computegraph::ValueKey;
#[cfg(test)]
use computegraph::ValueRef;
use tenferro_ops::dim_expr::DimExpr;
#[cfg(test)]
use tenferro_ops::input_key::TensorInputKey;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_runtime::ad_support::{RetainedIntoError, RetainedValue};
use tenferro_runtime::program::{ProgramValueMetadata, SemanticFingerprint, SemanticProgram};
use tenferro_runtime::{
    CompiledGraph, EngineId, EngineTarget, ErrorPhase, ExecutionEngine, ExtensionModule,
    GraphCompiler, InputSignature, Prepared, Runtime, RuntimeConfigError, RuntimeEpoch,
};
use tenferro_tensor::Engine;
use tenferro_tensor::{
    AllocationDomainId, CacheStats, CompareDir, DType, DotGeneralConfig, DynRank, GatherConfig,
    GroupError, HostBuffer, IntoShapeVec, MemoryKind, PadConfig, ScatterConfig, SliceConfig,
    StorageBuffer, Tensor, TensorLayout, TensorRead, TensorScalar, TensorValue, TensorView,
    TypedTensor, INLINE_RANK,
};

use crate::eager_backend::{
    cpu_host_owned_read, eager_extension_backend_kind, engine_kind_registration,
    unregisterable_engine_error, validate_eager_extension_target, EagerExtensionTarget,
};
#[cfg(test)]
use crate::eager_exec::exec_standard_op_on_tensor_reads_in_session;
use crate::eager_exec::{
    eager_input_promotion_plan, exec_extension_op_on_tensor_reads, run_prepared_on,
};
use crate::error::{ContextId, Error, Result};
use crate::semantic_extension::SemanticExtensionRuleSet;
use crate::transform_cache::{AdTransformCache, AdTransformCacheLimits};
use tenferro_runtime::ad_support::next_input_key;

use crate::AdContext;

pub(crate) type GradSlot = Arc<Mutex<Option<Arc<AdValueRecord>>>>;
pub(crate) type WeakGradSlot = Weak<Mutex<Option<Arc<AdValueRecord>>>>;

mod array_api;
mod composite;
mod ops;
mod residual_audit;
mod residuals;
mod semantic;
mod shape_packing;
mod variants;

pub(crate) use residuals::{finish_residuals, EagerTrace};
use semantic::{replay, SemanticValue};
pub use shape_packing::EagerSliceBuilder;

#[derive(Debug, Default, Clone)]
struct EagerOpProfileEntry {
    calls: usize,
    total_time: Duration,
}

thread_local! {
    static EAGER_OP_PROFILE_STATE: RefCell<HashMap<&'static str, EagerOpProfileEntry>> =
        RefCell::new(HashMap::new());
    static EAGER_NO_GRAD_DEPTH: Cell<usize> = const { Cell::new(0) };
    static EAGER_CAPTURE_DEPTH: Cell<usize> = const { Cell::new(0) };
    #[cfg(test)]
    static EAGER_OP_PROFILE_ENABLED_OVERRIDE: RefCell<Option<bool>> = const { RefCell::new(None) };
    #[cfg(test)]
    static EAGER_OP_PROFILE_PRINT_EVERY_OVERRIDE: RefCell<Option<Option<usize>>> = const { RefCell::new(None) };
}

#[cfg(test)]
pub(crate) static EAGER_SEMANTIC_VJP_EXECUTIONS: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn eager_grad_recording_enabled() -> bool {
    EAGER_NO_GRAD_DEPTH.with(|depth| depth.get() == 0)
}

pub(crate) fn eager_capture_active() -> bool {
    EAGER_CAPTURE_DEPTH.with(|depth| depth.get() > 0)
}

/// Scope guard that temporarily disables eager operation and derivative recording.
///
/// Values computed while this guard is alive are concrete eager tensors with
/// `tracks_grad() == false` and no recorded derivative history. Differentiating
/// a graph built before entering `no_grad` is still permitted: `grad`, `vjp`,
/// `jvp` and their `*_optional` forms return value-only tensors, while
/// `backward` and `backward_with` still accumulate into leaf gradient slots.
/// `no_grad` takes precedence over [`EagerRuntime::capture_trace`] in either
/// nesting order. To differentiate a derivative further, compute the
/// intermediate derivative outside `no_grad` and run only the final pass inside
/// the guard.
///
/// The guard is read from the calling thread at each derivative call, including
/// calls made inside [`EagerRuntime::with_eager_session`] callbacks; a guard on
/// another thread has no effect. Nested guards restore the previous mode only
/// when the outermost guard drops, including on an early error return.
///
/// # Migration from 0.15.0
///
/// In 0.15.0 several derivative calls inside the guard still returned
/// gradient-tracking results (for example `grad(y, x)`, `vjp(y, x, v)`,
/// `jvp(dy, x, v)` on a recorded derivative `dy`, and the identity
/// `jvp(x, x, v)`), so a caller could differentiate them again after leaving
/// the guard. Every present result is now value-only on every route,
/// including identity, tracked seeds, higher-order inputs, cache hits and the
/// whole-journal fallback. Code that differentiated a guarded derivative
/// should compute that intermediate derivative outside `no_grad`:
///
/// ```
/// use tenferro_ad::{EagerRuntime, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64]).unwrap())?;
/// let v = ctx.constant_from(Tensor::from_vec_col_major(vec![], vec![2.0_f64]).unwrap())?;
/// let mut engine = tenferro_cpu::CpuEngine::serial();
/// // Record the intermediate derivative outside the guard ...
/// let dy = ctx.with_eager_session(&mut engine, |s| {
///     let y = s.mul(&x, &x)?;
///     s.grad(&y, &x)
/// })?;
/// // ... and run only the final pass inside it.
/// let hvp = {
///     let _guard = ctx.no_grad();
///     ctx.with_eager_session(&mut engine, |s| s.jvp(&dy, &x, &v))?
/// };
/// assert_eq!(hvp.value()?.as_slice::<f64>()?, &[4.0]);
/// assert!(!hvp.tracks_grad());
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
///
/// # Examples
///
/// ```
/// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap())?;
/// let (untracked, tracked) = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
///     let untracked = {
///         let _guard = ctx.no_grad();
///         s.mul(&x, &x)?
///     };
///     Ok::<_, tenferro_ad::Error>((untracked, s.mul(&x, &x)?))
/// })?;
/// assert!(!untracked.tracks_grad());
/// // After the block the guard has been dropped and gradient recording is restored.
/// assert!(tracked.tracks_grad());
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
///
/// Bind the guard to a named variable, `let _guard = ctx.no_grad();`, for the
/// whole scope that should not record gradients. A bare `ctx.no_grad();` drops
/// the temporary at the semicolon and restores the previous depth immediately;
/// `let _ = ctx.no_grad();` does the same and also suppresses the
/// `unused_must_use` diagnostic, so prefer a named binding or `drop(expr)`.
#[must_use = "dropping the guard restores gradient recording immediately; bind it with `let _guard = ctx.no_grad();` to keep gradient recording disabled"]
#[derive(Debug)]
pub struct EagerNoGradGuard {
    active: bool,
    // Thread-local depth guard: must not be Send so it cannot be moved to and
    // dropped on another thread (which would corrupt the creator's depth).
    _not_send: PhantomData<Rc<()>>,
}

impl Drop for EagerNoGradGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        EAGER_NO_GRAD_DEPTH.with(|depth| {
            depth.set(depth.get().saturating_sub(1));
        });
        self.active = false;
    }
}

/// Scope guard that keeps semantic recording active for untracked
/// intermediates.
///
/// Under active-edge semantics (issue #1665 Def 1), an operation whose inputs
/// are all untracked produces no autograd nodes and drops its semantic value.
/// Inside this guard, such operations still record it, so a later functional
/// JVP/VJP can differentiate with respect to an untracked or detached leaf.
/// This replaces the pre-Def-1 implicit recording.
///
/// # Examples
///
/// ```
/// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())?;
/// let y = {
///     let _capture = ctx.capture_trace();
///     ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))?
/// };
/// // After the block the guard has been dropped and trace capture is restored.
/// let seed = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())?;
/// let dx = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.vjp(&y, &x, &seed))?;
/// assert_eq!(dx.value()?.as_slice::<f64>().unwrap(), &[2.0, 4.0]);
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
///
/// Bind the guard to a named variable, `let _capture = ctx.capture_trace();`,
/// for the whole scope whose untracked intermediates must be recorded. A bare
/// `ctx.capture_trace();` drops the temporary at the semicolon and restores the
/// previous depth immediately; `let _ = ctx.capture_trace();` does the same and
/// also suppresses the `unused_must_use` diagnostic, so prefer a named binding
/// or `drop(expr)`.
#[must_use = "dropping the guard stops trace capture immediately; bind it with `let _capture = ctx.capture_trace();` to keep trace capture active"]
#[derive(Debug)]
pub struct EagerTraceCaptureGuard {
    active: bool,
    // Thread-local depth guard: must not be Send so it cannot be moved to and
    // dropped on another thread (which would corrupt the creator's depth).
    _not_send: PhantomData<Rc<()>>,
}

impl Drop for EagerTraceCaptureGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        EAGER_CAPTURE_DEPTH.with(|depth| {
            depth.set(depth.get().saturating_sub(1));
        });
        self.active = false;
    }
}

pub(crate) fn eager_op_profile_enabled() -> bool {
    #[cfg(test)]
    if let Some(value) = EAGER_OP_PROFILE_ENABLED_OVERRIDE.with(|state| *state.borrow()) {
        return value;
    }

    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env::var("TENFERRO_PROFILE_EAGER_OP_AGG").is_ok())
}

pub(crate) fn eager_op_profile_start() -> Option<Instant> {
    eager_op_profile_enabled().then(Instant::now)
}

pub(crate) fn record_eager_op_profile(section: &'static str, elapsed: Duration) {
    if !eager_op_profile_enabled() {
        return;
    }
    EAGER_OP_PROFILE_STATE.with(|state| {
        let mut state = state.borrow_mut();
        let entry = state.entry(section).or_default();
        entry.calls += 1;
        entry.total_time += elapsed;
    });
}

pub(crate) fn profile_eager_op_section<T>(section: &'static str, f: impl FnOnce() -> T) -> T {
    if !eager_op_profile_enabled() {
        return f();
    }
    let started = Instant::now();
    let result = f();
    record_eager_op_profile(section, started.elapsed());
    result
}

pub(crate) fn maybe_print_eager_op_profile() {
    if !eager_op_profile_enabled() {
        return;
    }
    let Some(print_every) = eager_op_profile_print_every() else {
        return;
    };
    if print_every == 0 {
        return;
    }

    let should_print = EAGER_OP_PROFILE_STATE.with(|state| {
        state
            .borrow()
            .get("nary_op.total")
            .is_some_and(|entry| entry.calls % print_every == 0)
    });
    if should_print {
        print_and_reset_eager_op_profile();
    }
}

fn eager_op_profile_print_every() -> Option<usize> {
    #[cfg(test)]
    if let Some(value) = EAGER_OP_PROFILE_PRINT_EVERY_OVERRIDE.with(|state| *state.borrow()) {
        return value;
    }

    env::var("TENFERRO_PROFILE_EAGER_OP_PRINT_EVERY")
        .ok()?
        .parse()
        .ok()
}

pub(crate) fn print_and_reset_eager_op_profile() {
    EAGER_OP_PROFILE_STATE.with(|state| {
        let mut entries: Vec<_> = state
            .borrow()
            .iter()
            .map(|(section, entry)| (*section, entry.clone()))
            .collect();
        state.borrow_mut().clear();
        entries.sort_by_key(|(_, entry)| Reverse(entry.total_time));

        eprintln!("=== tenferro eager op profile ===");
        for (section, entry) in entries {
            let Some(per_call_us) = eager_op_profile_per_call_us(&entry) else {
                continue;
            };
            eprintln!(
                "{section}: calls={} total={:.6}ms per_call={:.3}us",
                entry.calls,
                entry.total_time.as_secs_f64() * 1.0e3,
                per_call_us,
            );
        }
    });
}

fn eager_op_profile_per_call_us(entry: &EagerOpProfileEntry) -> Option<f64> {
    (entry.calls != 0).then_some(entry.total_time.as_secs_f64() * 1.0e6 / entry.calls as f64)
}

fn runtime_config_error(op: &'static str, source: RuntimeConfigError) -> Error {
    Error::runtime_state_source(op, ErrorPhase::Execution, source)
}

fn runtime_state_source<E>(op: &'static str, source: E) -> Error
where
    E: std::error::Error + Send + Sync + 'static,
{
    Error::runtime_state_source(op, ErrorPhase::Execution, source)
}

/// Run a session-capable prepared extension executor on `engine`, lending it
/// the engine's extension caches for the call.
pub(crate) fn execute_prepared_extension_on(
    engine: &mut dyn ExecutionEngine,
    executor: &dyn tenferro_runtime::PreparedOperationExecutor,
    inputs: &[TensorRead<'_>],
) -> Result<Vec<Tensor>> {
    with_lent_extension_caches(engine, |engine, caches| {
        executor.execute_on_borrowed_engine(engine, caches, inputs)
    })
}

/// Lend `engine`'s extension caches to `callback` and restore them on every
/// exit path, including unwind.
///
/// A callback panic also marks the engine broken before it is resumed: the
/// caches may be half updated, so the engine must not accept more work.
pub(crate) fn with_lent_extension_caches<R>(
    engine: &mut dyn ExecutionEngine,
    callback: impl FnOnce(&mut dyn ExecutionEngine, &mut tenferro_runtime::ExtensionCacheStore) -> R,
) -> R {
    let mut caches = engine.take_extension_caches();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        callback(&mut *engine, &mut caches)
    }));
    engine.restore_extension_caches(caches);
    match result {
        Ok(value) => value,
        Err(payload) => {
            engine.mark_broken();
            std::panic::resume_unwind(payload)
        }
    }
}

/// Stats for caches owned by an [`EagerRuntime`].
///
/// `retained_bytes` fields are logical payload estimates, not process RSS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EagerRuntimeCacheStats {
    /// Eager AD transform memoization cache.
    pub ad_transforms: CacheStats,
    /// Prepared eager derivative program cache, shared by JVP and VJP.
    pub prepared_derivatives: CacheStats,
    /// Prepared eager forward-mode (JVP) derivative program entries in the
    /// shared prepared-derivative cache.
    pub prepared_derivatives_jvp: CacheStats,
    /// Prepared eager reverse-mode (VJP) derivative program entries in the
    /// shared prepared-derivative cache.
    pub prepared_derivatives_vjp: CacheStats,
    /// Per-variant derived backward fragments (tenferro-rs#2797).
    pub variant_fragments: CacheStats,
}

#[cfg(test)]
pub(crate) struct EagerGraphExecution {
    pub(crate) outputs: Vec<Tensor>,
}

/// A read-only value view retained by an eager tensor record.
///
/// The guard borrows the record's allocation group. It never owns a tensor and
/// cannot be converted into a mutable view.
///
/// # Examples
///
/// ```
/// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let value = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
/// let view = value.value()?;
/// assert_eq!(view.shape(), &[2]);
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
#[derive(Debug)]
pub struct ValueGuard<'a> {
    view: TensorView<'a>,
}

impl<'a> ValueGuard<'a> {
    /// Return the scalar dtype of the retained value.
    pub fn dtype(&self) -> DType {
        self.view.dtype()
    }

    /// Return the logical shape of the retained value.
    pub fn shape(&self) -> &[usize] {
        self.view.shape()
    }

    /// Borrow the dtype-erased tensor view.
    pub fn as_tensor_view(&self) -> &TensorView<'_> {
        &self.view
    }

    /// Borrow compact host bytes through the tensor's explicit scalar type.
    ///
    /// Backend-resident values return the backend's typed host-access error;
    /// this method does not download storage implicitly.
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::ValidationError::DTypeMismatch`] when
    /// `T` does not match the view dtype, [`tenferro_tensor::ValidationError::NonContiguousViewAsSlice`]
    /// for a non-contiguous view, or [`tenferro_tensor::Error::HostAccess`]
    /// when backend storage cannot be mapped as a host slice.
    pub fn as_slice<T: TensorScalar>(&self) -> tenferro_tensor::Result<&'a [T]> {
        self.view.as_slice()
    }

    fn duplicate_host_tensor(&self) -> tenferro_tensor::Result<Tensor> {
        match &self.view {
            TensorView::F32(view) => {
                <f32 as TensorScalar>::into_tensor(view.shape().to_vec(), view.as_slice()?.to_vec())
            }
            TensorView::F64(view) => {
                <f64 as TensorScalar>::into_tensor(view.shape().to_vec(), view.as_slice()?.to_vec())
            }
            TensorView::I32(view) => {
                <i32 as TensorScalar>::into_tensor(view.shape().to_vec(), view.as_slice()?.to_vec())
            }
            TensorView::I64(view) => {
                <i64 as TensorScalar>::into_tensor(view.shape().to_vec(), view.as_slice()?.to_vec())
            }
            TensorView::Bool(view) => <bool as TensorScalar>::into_tensor(
                view.shape().to_vec(),
                view.as_slice()?.to_vec(),
            ),
            TensorView::C32(view) => <num_complex::Complex32 as TensorScalar>::into_tensor(
                view.shape().to_vec(),
                view.as_slice()?.to_vec(),
            ),
            TensorView::C64(view) => <num_complex::Complex64 as TensorScalar>::into_tensor(
                view.shape().to_vec(),
                view.as_slice()?.to_vec(),
            ),
        }
    }
}

/// Read-only retained gradient value.
///
/// # Examples
///
/// ```
/// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
/// let loss = x.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
///     let squared = s.mul(&x, &x)?;
///     s.reduce_sum(&squared, Some(&[0]))
/// })?;
/// let _gradients = loss.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.backward(&loss))?;
/// let gradient = x.grad()?.expect("tracked leaf has a gradient");
/// assert_eq!(gradient.shape(), &[2]);
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct GradientValue {
    record: Arc<AdValueRecord>,
}

impl GradientValue {
    /// Return the scalar dtype of the gradient.
    pub fn dtype(&self) -> DType {
        self.record.dtype()
    }

    /// Return the logical shape of the gradient.
    pub fn shape(&self) -> &[usize] {
        self.record.shape()
    }

    /// Borrow the gradient's value guard.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the retained gradient record is
    /// unavailable or its allocation-group descriptor is invalid.
    pub fn value(&self) -> Result<ValueGuard<'_>> {
        Ok(ValueGuard {
            view: self.record.tensor_view()?,
        })
    }

    /// Borrow the gradient as a dtype-erased read target.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the retained gradient record or
    /// its allocation-group descriptor is unavailable.
    pub fn tensor_read(&self) -> Result<TensorRead<'_>> {
        self.record.tensor_read()
    }

    /// Borrow a compact host slice without downloading backend storage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the retained value is unavailable,
    /// [`tenferro_tensor::ValidationError::DTypeMismatch`] when `T` does
    /// not match the gradient dtype, or [`tenferro_tensor::Error::HostAccess`]
    /// when backend storage cannot be mapped as a host slice.
    pub fn as_slice<T: TensorScalar>(&self) -> tenferro_tensor::Result<&[T]> {
        self.record
            .tensor_view()
            .map_err(|error| {
                tenferro_tensor::Error::runtime_state_source("GradientValue::as_slice", error)
            })?
            .as_slice()
    }

    /// Explicitly copy a host-resident gradient into a standalone tensor.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the retained value or execution
    /// session is unavailable, or a typed backend/host-access error when the
    /// gradient cannot be materialized as a contiguous tensor.
    pub fn to_tensor(&self, engine: &mut dyn Engine) -> Result<Tensor> {
        let value = self.record.tensor_view()?;
        match (ValueGuard { view: value }).duplicate_host_tensor() {
            Ok(tensor) => Ok(tensor),
            Err(_) => {
                let read = self.record.tensor_read()?;
                crate::eager_materialization::to_contiguous_read(engine, read).map_err(Error::from)
            }
        }
    }
}

/// Error returned when a value cannot be consumed without changing its owner.
///
/// # Examples
///
/// ```
/// use tenferro_ad::{EagerRuntime, EagerTensor, IntoValueError, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let value = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
/// let _shared = value.clone();
/// assert!(matches!(
///     value.into_value(),
///     Err(IntoValueError::NotUnique(_))
/// ));
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
#[derive(Debug)]
pub enum IntoValueError<H> {
    /// Another eager handle, tape record, or checkpoint retains the value.
    NotUnique(H),
    /// Group extraction failed after the handle was uniquely acquired.
    Extract { value: H, error: GroupError },
}

impl<H> std::fmt::Display for IntoValueError<H> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotUnique(_) => formatter.write_str("eager value is retained by another handle"),
            Self::Extract { error, .. } => {
                write!(formatter, "eager value extraction failed: {error}")
            }
        }
    }
}

impl<H: std::fmt::Debug + Send + Sync + 'static> std::error::Error for IntoValueError<H> {}

/// Read-only retained value used by eager handles and the AD registries.
///
/// The record is [`RetainedValue`] itself: one retention container shared by
/// `Arc`, plus the layout this handle presents over it. An eager value, its
/// semantic leaf and a residual therefore hold `Arc` clones of one container
/// and never copy the payload (tenferro-rs#2779 item 1), and a structural view
/// is a new layout over the same container (item 2).
pub(crate) type AdValueRecord = RetainedValue;

fn retained_record_from_tensor(tensor: Tensor) -> Arc<AdValueRecord> {
    Arc::new(RetainedValue::from_tensor(tensor))
}

/// Retain the engine-session value of a leaf.
///
/// A device or non-compact tensor keeps its descriptor in a pooled allocation
/// group, so an eager read of it is a descriptor view and an in-place or
/// borrowed device read keeps its allocation-group path (tenferro-rs#2779).
fn retained_record_for_session_value(tensor: Tensor) -> Arc<AdValueRecord> {
    if matches!(tensor.dtype(), DType::External(_)) {
        // A caller-owned payload owns no allocation group.
        return retained_record_from_tensor(tensor);
    }
    match RetainedValue::from_tensor_value(TensorValue::from_tensor(tensor)) {
        Ok(retained) => Arc::new(retained),
        Err(error) => unreachable!("a preset tensor transfers into a group: {error}"),
    }
}

/// Shared eager execution context for tensors on a backend.
///
/// Reusing one context lets eager tensors share backend state, extension
/// runtime caches, and gradient storage across a computation.
///
/// # Examples
///
/// ```
/// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap()).unwrap();
/// let y = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap()).unwrap();
/// let z = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.add(&x, &y)).unwrap();
///
/// assert_eq!(z.value().unwrap().as_slice::<f64>().unwrap(), &[3.0]);
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
/// One AD registry entry: the value record of a tracked value together with its
/// gradient slot.
///
/// Both are registered by the same `EagerTensor::from_parts` call, so one map
/// and one lock acquisition serve both (tenferro-rs#2780 item 2). Each side is
/// weak: the registry never keeps a value alive, and a dead entry is pruned
/// where it is found or when the map grows.
#[derive(Debug, Default)]
struct ValueRegistryEntry {
    record: Option<Weak<EagerTensorRecord>>,
    grad_slot: Option<WeakGradSlot>,
}

/// A hasher for `ValueKey`s, whose `Hash` already folds a cached structural
/// fingerprint (or a sequential input id) into 8 bytes.
///
/// SipHash-1-3 then spends its whole per-key setup on 8 bytes that carry no
/// structure; the identity finalizer is enough to scatter them into a growing
/// table. This is not an identity hasher (it does not return the key's bits
/// verbatim) but it costs one multiply instead of two rounds
/// (tenferro-rs#2780 item 3). No dependency is added for it.
#[derive(Clone, Copy, Default)]
struct FingerprintHasher(u64);

impl std::hash::Hasher for FingerprintHasher {
    fn finish(&self) -> u64 {
        // Odd multiplier: a Fibonacci-style spread, cheap and stable.
        self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write(&[value]);
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = self.0.wrapping_add(value).wrapping_mul(0x0100_0000_01b3);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

type FingerprintBuildHasher = std::hash::BuildHasherDefault<FingerprintHasher>;

/// Minimum number of new leaf registrations between dead-entry sweeps.
const VALUE_REGISTRY_MIN_PRUNE_INTERVAL: usize = 32;

/// Weak registry of tracked eager leaves and their gradient slots.
///
/// Sweeping dead weak entries is paced by `inserts_until_prune` rather than
/// `len == capacity`, so each registration is strictly amortized O(1) even when
/// the live set sits right below the map's capacity (`tenferro-rs#3145`).
#[derive(Debug)]
struct ValueRegistry {
    map: HashMap<ValueKey<StdTensorOp>, ValueRegistryEntry, FingerprintBuildHasher>,
    inserts_until_prune: usize,
    #[cfg(test)]
    prune_sweeps: usize,
}

impl Default for ValueRegistry {
    fn default() -> Self {
        Self {
            map: HashMap::default(),
            inserts_until_prune: VALUE_REGISTRY_MIN_PRUNE_INTERVAL,
            #[cfg(test)]
            prune_sweeps: 0,
        }
    }
}

impl ValueRegistry {
    fn len(&self) -> usize {
        self.map.len()
    }

    fn get(&self, key: &ValueKey<StdTensorOp>) -> Option<&ValueRegistryEntry> {
        self.map.get(key)
    }

    fn remove(&mut self, key: &ValueKey<StdTensorOp>) -> Option<ValueRegistryEntry> {
        self.map.remove(key)
    }

    fn retain<F>(&mut self, f: F)
    where
        F: FnMut(&ValueKey<StdTensorOp>, &mut ValueRegistryEntry) -> bool,
    {
        self.map.retain(f);
        self.inserts_until_prune = self.map.len().max(VALUE_REGISTRY_MIN_PRUNE_INTERVAL);
    }

    fn register(
        &mut self,
        key: &ValueKey<StdTensorOp>,
        grad_slot: Option<&GradSlot>,
        record: Option<&Arc<EagerTensorRecord>>,
    ) {
        let mut inserted_new = false;
        let entry = self.map.entry(key.clone()).or_insert_with(|| {
            inserted_new = true;
            ValueRegistryEntry::default()
        });
        if let Some(slot) = grad_slot {
            entry.grad_slot = Some(Arc::downgrade(slot));
        }
        if let Some(record) = record {
            entry.record = Some(Arc::downgrade(record));
        }
        let is_empty = entry.record.is_none() && entry.grad_slot.is_none();
        if is_empty {
            self.map.remove(key);
            return;
        }
        if inserted_new {
            self.inserts_until_prune = self.inserts_until_prune.saturating_sub(1);
            if self.inserts_until_prune == 0 {
                self.prune_dead();
            }
        }
    }

    fn prune_dead(&mut self) {
        #[cfg(test)]
        {
            self.prune_sweeps += 1;
        }
        self.map.retain(|_, entry| {
            entry
                .record
                .as_ref()
                .is_some_and(|record| record.strong_count() > 0)
                || entry
                    .grad_slot
                    .as_ref()
                    .is_some_and(|slot| slot.strong_count() > 0)
        });
        // Amortized O(1): after visiting `<= 2 * live + MIN` entries, do not
        // sweep again until at least `max(live, MIN)` new entries are inserted.
        self.inserts_until_prune = self.map.len().max(VALUE_REGISTRY_MIN_PRUNE_INTERVAL);
    }
}

pub struct EagerRuntime {
    id: ContextId,
    /// Prepared-program runtime. Engine kinds are registered on first use;
    /// the runtime never stores an engine.
    runtime: Runtime,
    /// Serializes runtime reconfiguration (engine-kind registration and
    /// extension-module installation).
    extension_install_lock: Mutex<()>,
    semantic_extension_rules: SemanticExtensionRuleSet,
    /// One registry for both the value record and the gradient slot of tracked
    /// leaves, so leaf registration takes one lock acquisition with amortized
    /// O(1) dead-entry pruning (#2780 item 2, #3145).
    values: Mutex<ValueRegistry>,
    ad_transform_cache: Arc<AdTransformCache>,
    /// S2: prepared derivative programs keyed by semantic structure, wrt input,
    /// and concrete bound input metadata. Avoids re-running freeze+AD
    /// transform+compile_frozen on warm structure hits.
    prepared_derivative_cache: Mutex<PreparedDerivativeCache>,
    /// Prepared immediate extension executors keyed by runtime epoch, engine
    /// identity, op payload, and input signature. Cleared by `clear_caches`
    /// and automatically bypassed when `runtime.epoch()` advances.
    immediate_extension_cache: Mutex<crate::extension::ImmediateExtensionCache>,
    variant_table: variants::VariantTable,
    /// Test-only count of semantic replays performed for this runtime.
    #[cfg(test)]
    semantic_replays: AtomicUsize,
}

/// An eager runtime and its borrowed backend session for one execution boundary.
///
/// Obtain this only through [`EagerRuntime::with_eager_session`]. It rejects
/// tensors from another eager runtime even if both runtimes use the same backend
/// type, and it cannot escape the boundary closure.
///
/// # Examples
///
/// ```rust
/// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64])?)?;
/// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.neg(&x))?;
/// assert_eq!(y.value()?.as_slice::<f64>()?, &[-3.0]);
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
///
/// The borrowed session cannot escape its execution boundary:
///
/// ```compile_fail
/// use tenferro_ad::EagerRuntime;
/// let ctx = EagerRuntime::new().unwrap();
/// let escaped = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session).unwrap();
/// let _ = escaped;
/// ```
pub struct EagerSession<'a> {
    runtime: &'a Arc<EagerRuntime>,
    engine: &'a mut dyn ExecutionEngine,
    /// Rank-0 constants this session already uploaded, reused by later composites.
    constants: SessionConstants,
}

/// Most constants one session keeps; a composite uses a handful, so the bound only
/// stops a caller that sweeps many distinct values from growing the list.
const SESSION_CONSTANT_CAPACITY: usize = 32;

/// The rank-0 constants a session uploaded, keyed by dtype and bit pattern.
///
/// A composite (an activation coefficient, a normalization epsilon, a mean's count,
/// a scale factor) asks for the same few constants on every call. The first call
/// uploads each one; later calls in the same session reuse the uploaded value, so
/// no host-to-device transfer happens per call (#2701). The constants are untracked
/// leaves of this session's engine and die with the session.
#[derive(Default)]
struct SessionConstants {
    entries: Vec<(DType, u128, EagerTensor)>,
}

/// The dtype and bit pattern of a rank-0 host constant, or `None` when it has no
/// exact bit key (an externally defined payload, or not rank 0).
fn constant_key(tensor: &Tensor) -> Option<(DType, u128)> {
    if !tensor.shape().is_empty() {
        return None;
    }
    let bits = match tensor.dtype() {
        DType::F32 => u128::from(tensor.as_slice::<f32>().ok()?[0].to_bits()),
        DType::F64 => u128::from(tensor.as_slice::<f64>().ok()?[0].to_bits()),
        DType::I32 => u128::from(tensor.as_slice::<i32>().ok()?[0] as u32),
        DType::I64 => u128::from(tensor.as_slice::<i64>().ok()?[0] as u64),
        DType::Bool => u128::from(tensor.as_slice::<bool>().ok()?[0]),
        DType::C32 => {
            let value = tensor.as_slice::<num_complex::Complex32>().ok()?[0];
            (u128::from(value.re.to_bits()) << 64) | u128::from(value.im.to_bits())
        }
        DType::C64 => {
            let value = tensor.as_slice::<num_complex::Complex64>().ok()?[0];
            (u128::from(value.re.to_bits()) << 64) | u128::from(value.im.to_bits())
        }
        DType::External(_) => return None,
    };
    Some((tensor.dtype(), bits))
}

impl fmt::Debug for EagerSession<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EagerSession")
            .field("runtime_id", &self.runtime.id())
            .finish_non_exhaustive()
    }
}

impl EagerSession<'_> {
    /// Negate an eager tensor inside the caller's execution boundary.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![4.0_f64])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.neg(&x))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[-4.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a tensor from another runtime,
    /// or a typed eager/backend error from the selected operation.
    pub fn neg(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Neg)
    }

    /// Compute the elementwise exponential inside this eager session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![0.0_f64])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.exp(&x))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// unsupported/backend error for the input dtype.
    pub fn exp(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Exp)
    }

    /// Compute the elementwise absolute value inside this eager session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![-2.0_f64])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.abs(&x))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// unsupported/backend error for the input dtype.
    pub fn abs(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Abs)
    }

    /// Compute the elementwise conjugate inside this eager session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.conj(&x))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// unsupported/backend error for the input dtype.
    pub fn conj(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Conj)
    }

    /// Compute the elementwise sign on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![-2.0_f64])?)?;
    ///     s.sign(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[-1.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn sign(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Sign)
    }

    /// Compute the elementwise natural logarithm on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    ///     s.log(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn log(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Log)
    }

    /// Compute the elementwise square root on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![4.0_f64])?)?;
    ///     s.sqrt(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn sqrt(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Sqrt)
    }

    /// Compute the elementwise reciprocal square root on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![4.0_f64])?)?;
    ///     s.rsqrt(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.5]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn rsqrt(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Rsqrt)
    }

    /// Compute the elementwise sine on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![0.0_f64])?)?;
    ///     s.sin(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn sin(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Sin)
    }

    /// Compute the elementwise cosine on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![0.0_f64])?)?;
    ///     s.cos(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn cos(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Cos)
    }

    /// Compute the elementwise hyperbolic tangent on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![0.0_f64])?)?;
    ///     s.tanh(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn tanh(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Tanh)
    }

    /// Compute `exp(x) - 1` elementwise on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![0.0_f64])?)?;
    ///     s.expm1(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn expm1(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Expm1)
    }

    /// Compute `log(1 + x)` elementwise on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![0.0_f64])?)?;
    ///     s.log1p(&x)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, unsupported-dtype, or backend error.
    pub fn log1p(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Log1p)
    }

    /// Compute the error function `erf(x)` elementwise on this borrowed session.
    ///
    /// Defined for real `F32`/`F64` tensors; `erf(+-0) = +-0`,
    /// `erf(+-inf) = +-1`, and `NaN` stays `NaN`. The derivative is
    /// `2/sqrt(pi) * exp(-x^2)`.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?)?;
    ///     s.erf(&x)
    /// })?;
    /// let y = y.value()?;
    /// let y = y.as_slice::<f64>()?;
    /// assert_eq!(y[0], 0.0);
    /// assert!((y[1] - 0.842_700_792_949_714_9).abs() < 1.0e-15);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime error, a typed unsupported-dtype error
    /// for complex, integer, or `Bool` input, or a backend error.
    pub fn erf(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Erf)
    }

    /// Compute the elementwise complementary error function `erfc(x) = 1 - erf(x)`
    /// for real `F32`/`F64` input.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?)?;
    ///     s.erfc(&x)
    /// })?;
    /// let y = y.value()?;
    /// let y = y.as_slice::<f64>()?;
    /// assert_eq!(y[0], 1.0);
    /// assert!((y[1] - 0.157_299_207_050_285_13).abs() < 1.0e-15);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime error, a typed unsupported-dtype error
    /// for complex, integer, or `Bool` input, or a backend error.
    pub fn erfc(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Erfc)
    }

    /// Convert a tensor under the checked dtype-promotion lattice.
    /// Use [`Self::cast`] for intentional lossy projection.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{DType, EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let converted = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     let x = session.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    ///     session.convert(&x, DType::C64)
    /// })?;
    /// assert_eq!(converted.dtype(), DType::C64);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime or a typed
    /// unsupported dtype conversion/backend error.
    pub fn convert(&mut self, input: &EagerTensor, to: DType) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        tenferro_tensor::validate::validate_convert_dtype(
            "EagerTensor::convert",
            input.dtype(),
            to,
        )
        .map_err(Error::TensorRuntime)?;
        self.cast(input, to)
    }

    /// Cast a tensor to a dtype, permitting explicitly lossy projections.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{DType, EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let casted = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     let x = session.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.8_f64])?)?;
    ///     session.cast(&x, DType::I32)
    /// })?;
    /// assert_eq!(casted.value()?.as_slice::<i32>()?, &[2]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// unsupported projection/backend error.
    pub fn cast(&mut self, input: &EagerTensor, to: DType) -> Result<EagerTensor> {
        self.run_unary(
            input,
            StdTensorOp::Convert {
                from: input.dtype(),
                to,
            },
        )
    }

    /// Permute the axes of an eager tensor while preserving independent ownership.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let copied = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     let x = session.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     let y = session.transpose(&x, &[1, 0])?;
    ///     session.duplicate_value(&y)
    /// })?;
    /// assert_eq!(copied.as_slice::<f64>()?, &[1.0, 3.0, 2.0, 4.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// axis/backend error for an invalid permutation or copy.
    pub fn transpose(&mut self, input: &EagerTensor, perm: &[isize]) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let perm = &crate::axis::normalize_existing_axes(
            "EagerSession::transpose",
            perm,
            input.shape().len(),
        )?[..];
        input.transpose_in_session(perm, &mut *self.engine)
    }

    /// Reshape an eager tensor while retaining a separate result owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.reshape(&x, [1, 2]))?;
    /// assert_eq!(y.shape(), &[1, 2]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// validation/backend error when the target shape is incompatible.
    pub fn reshape(
        &mut self,
        input: &EagerTensor,
        shape: impl IntoShapeVec,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        input.reshape_in_session(&shape.into_shape_vec(), &mut *self.engine)
    }

    /// Slice an eager tensor with explicit start, limit, and stride per axis.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, SliceConfig, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     let x = session.constant_from(Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     session.slice(&x, SliceConfig { starts: vec![1], limits: vec![3], strides: vec![1] })
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[2.0, 3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// axis/stride/backend error for an invalid slice or copy.
    pub fn slice(&mut self, input: &EagerTensor, config: SliceConfig) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        input.slice_in_session(config, &mut *self.engine)
    }

    /// Broadcast an eager tensor into a larger shape on this session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    /// let copy = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     let y = session.broadcast_in_dim(&x, &[2, 2], &[0])?;
    ///     session.duplicate_value(&y)
    /// })?;
    /// assert_eq!(copy.as_slice::<f64>()?, &[1.0, 2.0, 1.0, 2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// validation/backend error for an invalid broadcast mapping.
    pub fn broadcast_in_dim(
        &mut self,
        input: &EagerTensor,
        shape: &[usize],
        dims: &[usize],
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        input.broadcast_in_dim_in_session(shape, dims, &mut *self.engine)
    }

    /// Keep the lower triangle of a matrix on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let lower = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let matrix = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.tril(&matrix, 0)
    /// })?;
    /// assert_eq!(lower.value()?.as_slice::<f64>()?, &[1.0, 2.0, 0.0, 4.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, rank, unsupported-dtype, or backend error.
    pub fn tril(&mut self, input: &EagerTensor, k: i64) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Tril { k })
    }

    /// Keep the upper triangle of a matrix on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let upper = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let matrix = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.triu(&matrix, 0)
    /// })?;
    /// assert_eq!(upper.value()?.as_slice::<f64>()?, &[1.0, 0.0, 3.0, 4.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, rank, unsupported-dtype, or backend error.
    pub fn triu(&mut self, input: &EagerTensor, k: i64) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Triu { k })
    }

    /// Pad an eager tensor with zeros on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, PadConfig, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let padded = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    ///     s.pad(&x, PadConfig {
    ///         edge_padding_low: vec![1],
    ///         edge_padding_high: vec![1],
    ///         interior_padding: vec![1],
    ///     })
    /// })?;
    /// assert_eq!(padded.value()?.as_slice::<f64>()?, &[0.0, 1.0, 0.0, 2.0, 0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::ContextMismatch`] when an input belongs to another eager
    /// runtime, a validation error with
    /// `ValidationError::InvalidArgument` for a padding configuration whose
    /// length or extents do not match the input rank, or
    /// [`Error::TensorRuntime`] for a typed backend failure.
    pub fn pad(&mut self, input: &EagerTensor, config: PadConfig) -> Result<EagerTensor> {
        self.run_unary(input, StdTensorOp::Pad(config))
    }

    /// Reverse the elements along selected axes on this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let reversed = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?)?;
    ///     s.reverse(&x, &[0])
    /// })?;
    /// assert_eq!(reversed.value()?.as_slice::<f64>()?, &[3.0, 2.0, 1.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-axis, or backend error.
    pub fn reverse(&mut self, input: &EagerTensor, axes: &[isize]) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let axes = &crate::axis::normalize_existing_axes(
            "EagerSession::reverse",
            axes,
            input.shape().len(),
        )?[..];
        ops::validate_eager_axes("EagerSession::reverse", input.shape().len(), axes)?;
        self.run_unary(
            input,
            StdTensorOp::Reverse {
                axes: axes.to_vec(),
            },
        )
    }

    /// Slice an eager tensor using runtime start indices in this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let selected = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     let starts = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![1_i64])?)?;
    ///     s.dynamic_slice(&x, &starts, &[2])
    /// })?;
    /// assert_eq!(selected.value()?.as_slice::<f64>()?, &[2.0, 3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-index or slice-shape, or backend error.
    pub fn dynamic_slice(
        &mut self,
        input: &EagerTensor,
        starts: &EagerTensor,
        sizes: &[usize],
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        self.ensure_runtime(starts)?;
        EagerTensor::nary_op_in_session(
            &[input, starts],
            StdTensorOp::DynamicSlice {
                slice_sizes: sizes.to_vec(),
            },
            &mut *self.engine,
        )
    }

    /// Gather elements of an eager tensor in this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, GatherConfig, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![3], vec![10.0_f64, 20.0, 30.0])?)?;
    ///     let indices = s.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![2_i64, 0])?)?;
    ///     s.gather(&x, &indices, GatherConfig {
    ///         offset_dims: vec![], collapsed_slice_dims: vec![0],
    ///         start_index_map: vec![0], index_vector_dim: 1,
    ///         slice_sizes: vec![1],
    ///     })
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[30.0, 10.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-index/configuration, or backend error.
    pub fn gather(
        &mut self,
        input: &EagerTensor,
        indices: &EagerTensor,
        config: GatherConfig,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        self.ensure_runtime(indices)?;
        EagerTensor::nary_op_in_session(
            &[input, indices],
            StdTensorOp::Gather(config),
            &mut *self.engine,
        )
    }

    /// Concatenate eager tensors along one axis in this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let a = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    ///     let b = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    ///     s.concatenate(&[&a, &b], 0)
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed empty-input, foreign-runtime, invalid-axis/shape, or backend error.
    pub fn concatenate(&mut self, inputs: &[&EagerTensor], axis: isize) -> Result<EagerTensor> {
        for input in inputs {
            self.ensure_runtime(input)?;
        }
        // An empty list is reported by the operation itself (as before #2552);
        // only a non-empty list has a rank to normalize the axis against.
        let axis = match inputs.first() {
            Some(first) => crate::axis::normalize_existing_axis(
                "EagerSession::concatenate",
                axis,
                first.shape().len(),
            )?,
            None => 0,
        };
        EagerTensor::nary_op_in_session(
            inputs,
            StdTensorOp::Concatenate {
                axis,
                input_count: inputs.len(),
            },
            &mut *self.engine,
        )
    }

    /// Scatter updates into an eager tensor within this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, ScatterConfig, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let input = s.constant_from(Tensor::from_vec_col_major(vec![4], vec![0.0_f64; 4])?)?;
    ///     let indices = s.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![1_i64, 3])?)?;
    ///     let updates = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![5.0_f64, 7.0])?)?;
    ///     s.scatter(&input, &indices, &updates, ScatterConfig {
    ///         update_window_dims: vec![],
    ///         inserted_window_dims: vec![0],
    ///         scatter_dims_to_operand_dims: vec![0],
    ///         index_vector_dim: 1,
    ///     })
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[0.0, 5.0, 0.0, 7.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-index/configuration, or backend error.
    pub fn scatter(
        &mut self,
        input: &EagerTensor,
        indices: &EagerTensor,
        updates: &EagerTensor,
        config: ScatterConfig,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        self.ensure_runtime(indices)?;
        self.ensure_runtime(updates)?;
        EagerTensor::nary_op_in_session(
            &[input, indices, updates],
            StdTensorOp::Scatter(config),
            &mut *self.engine,
        )
    }

    /// Extract a diagonal along two axes in this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let diagonal = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let matrix = s.constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.extract_diag(&matrix, 0, 1)
    /// })?;
    /// assert_eq!(diagonal.value()?.as_slice::<f64>()?, &[1.0, 4.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-axis, or backend error.
    pub fn extract_diag(
        &mut self,
        input: &EagerTensor,
        axis_a: isize,
        axis_b: isize,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let rank = input.shape().len();
        let axis_a =
            crate::axis::normalize_existing_axis("EagerSession::extract_diag", axis_a, rank)?;
        let axis_b =
            crate::axis::normalize_existing_axis("EagerSession::extract_diag", axis_b, rank)?;
        self.run_unary(input, StdTensorOp::ExtractDiag { axis_a, axis_b })
    }

    /// Embed the input along a diagonal in this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let matrix = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let diagonal = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    ///     s.embed_diag(&diagonal, 0, 1)
    /// })?;
    /// assert_eq!(matrix.value()?.as_slice::<f64>()?, &[1.0, 0.0, 0.0, 2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-axis, or backend error.
    pub fn embed_diag(
        &mut self,
        input: &EagerTensor,
        axis_a: isize,
        axis_b: isize,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let rank = input.shape().len();
        let axis_a =
            crate::axis::normalize_existing_axis("EagerSession::embed_diag", axis_a, rank)?;
        let axis_b = crate::axis::normalize_insert_axis("EagerSession::embed_diag", axis_b, rank)?;
        self.run_unary(input, StdTensorOp::EmbedDiag { axis_a, axis_b })
    }

    /// Reduce an eager tensor over selected axes within this borrowed session.
    /// `None` reduces all axes, while `Some(&[])` retains the input shape.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    /// let sum = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.reduce_sum(&x, None))?;
    /// assert_eq!(sum.value()?.as_slice::<f64>()?, &[3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// validation/backend error for invalid axes or unsupported dtypes.
    pub fn reduce_sum(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let axes = axes
            .map(|axes| {
                crate::axis::normalize_existing_axes(
                    "EagerTensor::reduce_sum",
                    axes,
                    input.shape().len(),
                )
            })
            .transpose()?;
        input.reduce_sum_in_session(axes.as_deref(), &mut *self.engine)
    }

    /// Sum elementwise squares over the selected axes in this borrowed session.
    /// Only `f32` and `f64` are supported. `None` reduces every axis, like the
    /// rest of the reduction family; `Some(&[])` squares each value.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let (sum, all) = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let input = s.constant_from(Tensor::from_vec_col_major([2], vec![3.0_f64, 4.0])?)?;
    ///     Ok::<_, tenferro_ad::Error>((
    ///         s.reduce_sum_squares(&input, Some(&[0]))?,
    ///         s.reduce_sum_squares(&input, None)?,
    ///     ))
    /// })?;
    /// assert_eq!(sum.value()?.as_slice::<f64>()?, &[25.0]);
    /// assert_eq!(all.value()?.as_slice::<f64>()?, &[25.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns typed foreign-runtime, invalid-axis, unsupported-dtype, or backend errors.
    pub fn reduce_sum_squares(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let axes = match axes {
            Some(axes) => crate::axis::normalize_existing_axes(
                "EagerSession::reduce_sum_squares",
                axes,
                input.shape().len(),
            )?,
            None => (0..input.shape().len()).collect(),
        };
        ops::validate_eager_axes(
            "EagerSession::reduce_sum_squares",
            input.shape().len(),
            &axes,
        )?;
        self.run_unary(input, StdTensorOp::ReduceSumSquares { axes })
    }

    /// Reduce the product of selected axes in this borrowed session.
    /// `None` reduces every axis.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    ///     s.reduce_prod(&x, None)
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[6.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-axis, unsupported-dtype, or backend error.
    pub fn reduce_prod(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let axes = match axes {
            Some(axes) => crate::axis::normalize_existing_axes(
                "EagerSession::reduce_prod",
                axes,
                input.shape().len(),
            )?,
            None => (0..input.shape().len()).collect(),
        };
        ops::validate_eager_axes("EagerSession::reduce_prod", input.shape().len(), &axes)?;
        self.run_unary(input, StdTensorOp::ReduceProd { axes })
    }

    /// Reduce the maximum over selected axes in this borrowed session.
    /// `None` reduces every axis.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    ///     s.reduce_max(&x, None)
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-axis, unsupported-dtype, or backend error.
    pub fn reduce_max(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let axes = match axes {
            Some(axes) => crate::axis::normalize_existing_axes(
                "EagerSession::reduce_max",
                axes,
                input.shape().len(),
            )?,
            None => (0..input.shape().len()).collect(),
        };
        ops::validate_eager_axes("EagerSession::reduce_max", input.shape().len(), &axes)?;
        self.run_unary(input, StdTensorOp::ReduceMax { axes })
    }

    /// Reduce the minimum over selected axes in this borrowed session.
    /// `None` reduces every axis.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    ///     s.reduce_min(&x, None)
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-axis, unsupported-dtype, or backend error.
    pub fn reduce_min(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let axes = match axes {
            Some(axes) => crate::axis::normalize_existing_axes(
                "EagerSession::reduce_min",
                axes,
                input.shape().len(),
            )?,
            None => (0..input.shape().len()).collect(),
        };
        ops::validate_eager_axes("EagerSession::reduce_min", input.shape().len(), &axes)?;
        self.run_unary(input, StdTensorOp::ReduceMin { axes })
    }

    /// Duplicate an eager value into an independent tensor within the caller's
    /// borrowed session, preserving its dtype and placement.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    /// let copy = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.duplicate_value(&x))?;
    /// assert_eq!(copy.as_slice::<f64>()?, &[2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// runtime/backend error when the retained value cannot be duplicated.
    pub fn duplicate_value(&mut self, input: &EagerTensor) -> Result<Tensor> {
        self.ensure_runtime(input)?;
        input.duplicate_value_in_session(&mut *self.engine)
    }

    /// Import an untracked leaf within this borrowed session.
    ///
    /// `tensor` must already be usable by this runtime's backend: a host
    /// tensor on a CPU runtime, or a tensor already on the device of a CUDA
    /// or WebGPU runtime. No host/device transfer happens here. To import host
    /// data into a device runtime, use [`Self::constant_from_host`], which
    /// uploads first; on a CPU runtime the two are equivalent.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let c = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)
    /// })?;
    /// assert_eq!(c.value()?.as_slice::<f64>()?, &[2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::TensorRuntime`] for a typed backend failure when the value cannot be
    /// registered in the session, or [`Error::RuntimeState`] when the runtime's
    /// value registry is unavailable.
    pub fn constant_from(&mut self, tensor: Tensor) -> Result<EagerTensor> {
        EagerTensor::new_leaf_in_session(Arc::clone(self.runtime), tensor, false, &mut *self.engine)
    }

    /// Upload a host tensor and import it as an untracked leaf in this session.
    ///
    /// Unlike [`Self::constant_from`], this explicitly crosses the host/device
    /// boundary: the host `tensor` is uploaded to this runtime's backend
    /// (a host copy on a CPU runtime) and the uploaded value becomes the leaf.
    /// Use it whenever the source data lives on the host and the runtime may
    /// be a device runtime; use [`Self::constant_from`] for a tensor that is
    /// already resident on the backend.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let c = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     s.constant_from_host(Tensor::from_vec_col_major([1], vec![2.0_f64])?)
    /// })?;
    /// assert_eq!(c.value()?.as_slice::<f64>()?, &[2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::TensorRuntime`] for a typed backend failure, including a host-tensor
    /// upload failure, or [`Error::RuntimeState`] when the runtime's value
    /// registry is unavailable.
    pub fn constant_from_host(&mut self, tensor: Tensor) -> Result<EagerTensor> {
        let uploaded = self
            .engine
            .upload_host_tensor(TensorRead::from_tensor(&tensor))
            .map_err(Error::from)?;
        self.constant_from(uploaded)
    }

    /// The rank-0 host constant `tensor` as an untracked value of this session, uploaded
    /// on its first use and reused afterwards.
    ///
    /// Composites and the scale entries ask for their constants through this, so a
    /// repeated call in one session transfers nothing to the device (#2701). The reuse
    /// applies only while gradient recording is off; with it on, and for a value without
    /// an exact bit key or past the session's capacity, the value is uploaded as by
    /// [`Self::constant_from_host`].
    pub(crate) fn session_constant(&mut self, tensor: Tensor) -> Result<EagerTensor> {
        // With gradient recording on, every constant keeps its own value identity: a shared one
        // would let a gradient taken with respect to one constant see the other's uses.
        if eager_grad_recording_enabled() {
            return self.constant_from_host(tensor);
        }
        let Some(key) = constant_key(&tensor) else {
            return self.constant_from_host(tensor);
        };
        if let Some((_, _, value)) = self
            .constants
            .entries
            .iter()
            .find(|(dtype, bits, _)| (*dtype, *bits) == key)
        {
            return Ok(value.clone());
        }
        let value = self.constant_from_host(tensor)?;
        if self.constants.entries.len() < SESSION_CONSTANT_CAPACITY {
            self.constants.entries.push((key.0, key.1, value.clone()));
        }
        Ok(value)
    }

    /// A zero-filled untracked tensor of `dtype` and `shape` on this session's backend.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{DType, EagerRuntime};
    /// let ctx = EagerRuntime::new()?;
    /// let z = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let z = s.zeros(DType::F64, [2])?;
    ///     s.duplicate_value(&z)
    /// })?;
    /// assert_eq!(z.as_slice::<f64>()?, &[0.0, 0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::TensorRuntime`] with
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] when the shape
    /// product overflows or `dtype` is an externally defined scalar, or a backend
    /// error from the upload or broadcast.
    pub fn zeros(&mut self, dtype: DType, shape: impl IntoShapeVec) -> Result<EagerTensor> {
        self.full(dtype, shape, 0.0)
    }

    /// A one-filled untracked tensor of `dtype` and `shape` on this session's backend.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{DType, EagerRuntime};
    /// let ctx = EagerRuntime::new()?;
    /// let o = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let o = s.ones(DType::I64, [3])?;
    ///     s.duplicate_value(&o)
    /// })?;
    /// assert_eq!(o.as_slice::<i64>()?, &[1, 1, 1]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::TensorRuntime`] with
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] when the shape
    /// product overflows or `dtype` is an externally defined scalar, or a backend
    /// error from the upload or broadcast.
    pub fn ones(&mut self, dtype: DType, shape: impl IntoShapeVec) -> Result<EagerTensor> {
        self.full(dtype, shape, 1.0)
    }

    /// An untracked tensor of `dtype` and `shape` on this session's backend with every
    /// element `value`.
    ///
    /// While gradient recording is off and `dtype` is float or complex, a rank-0 result is
    /// the session's cached constant (uploaded once per session and value, so a repeated
    /// call transfers nothing and the returned value is shared, not uniquely owned), and a
    /// result of rank > 0 is filled by the engine's [`tenferro_tensor::Engine::fill_scalar`]
    /// with no host-to-device copy (#2701). Otherwise only a rank-0 value crosses the
    /// host/device boundary and the result is a broadcast view of it, like
    /// [`Self::broadcast_in_dim`]; every call then makes a distinct constant.
    /// [`Self::duplicate_value`] returns compact storage.
    /// `value` converts as in [`Tensor::full`].
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{DType, EagerRuntime};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.full(DType::F32, [2, 2], 0.5)?;
    ///     s.duplicate_value(&x)
    /// })?;
    /// assert_eq!(x.as_slice::<f32>()?, &[0.5; 4]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::TensorRuntime`] with
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] when the shape
    /// product overflows, `value` is not representable in `dtype`, or `dtype` is
    /// an externally defined scalar, or a backend error from the upload or
    /// broadcast.
    pub fn full(
        &mut self,
        dtype: DType,
        shape: impl IntoShapeVec,
        value: f64,
    ) -> Result<EagerTensor> {
        let shape = shape.into_shape_vec();
        // The target shape is known here, so an element count that overflows
        // `usize` must fail before the scalar is uploaded or broadcast.
        tenferro_tensor::validate::checked_shape_product("EagerSession::full", "shape", &shape)?;
        if !eager_grad_recording_enabled()
            && matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64)
        {
            // Rank 0 is the session's shared (cached) constant: not uniquely owned. A ranked fill
            // below is the `fill_scalar` result adopted without a copy, so it is uniquely owned.
            if shape.is_empty() {
                return self.session_constant(Tensor::full(dtype, [0_usize; 0], value)?);
            }
            let scalar = tenferro_tensor::ContractionScalar::from_f64(dtype, value)?;
            let filled = self
                .engine
                .fill_scalar(&shape, scalar)
                .map_err(Error::from)?;
            // A constant leaf, adopted without a copy.
            return self.constant_from(filled);
        }
        let scalar = self.constant_from_host(Tensor::full(dtype, [0_usize; 0], value)?)?;
        if shape.is_empty() {
            return Ok(scalar);
        }
        self.broadcast_in_dim(&scalar, &shape, &[])
    }

    /// Import a trainable leaf within this borrowed session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)
    /// })?;
    /// assert!(x.tracks_grad());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::TensorRuntime`] for a typed backend failure when the value cannot be
    /// registered, or [`Error::RuntimeState`] when the runtime's value or
    /// gradient registry is unavailable.
    pub fn variable_from(&mut self, tensor: Tensor) -> Result<EagerTensor> {
        EagerTensor::new_leaf_in_session(Arc::clone(self.runtime), tensor, true, &mut *self.engine)
    }

    /// Detach an eager tensor from the reverse graph within this session.
    ///
    /// The result keeps the concrete value, belongs to the same runtime and
    /// contributes no gradients to the graph that produced `input`. To move a
    /// value into another eager runtime, duplicate it here with
    /// [`Self::duplicate_value`] and import the owned tensor in the target
    /// runtime's session with [`Self::constant_from`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.detach(&x))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0, 2.0]);
    /// assert!(!y.tracks_grad());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a tensor from another runtime,
    /// [`Error::TensorRuntime`] when the engine cannot materialize the
    /// retained value, or [`Error::RuntimeState`] when the value record or its
    /// allocation-group descriptor is unavailable.
    pub fn detach(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        input.detach_in_session(&mut *self.engine)
    }

    /// Gradient of a scalar eager output with respect to an eager tensor.
    ///
    /// Functional eager gradients return ordinary eager tensors and do not
    /// write into `grad()` slots. Outside [`EagerRuntime::no_grad`], the
    /// derivative is recorded as ordinary eager operations so higher-order
    /// `grad`, `vjp`, `jvp` and `backward` calls compose directly. Inside
    /// `no_grad`, the returned tensor is value-only (`tracks_grad() == false`,
    /// no derivative history).
    /// This holds on every route, including identity, tracked seeds,
    /// higher-order inputs, cache hits and whole-journal fallback; it corrects
    /// 0.15.0, where some guarded results still tracked gradients. See
    /// [`EagerNoGradGuard`] for the migration.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;
    /// let dx = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let loss = s.mul(&x, &x)?;
    ///     s.grad(&loss, &x)
    /// })?;
    /// assert_eq!(dx.value()?.as_slice::<f64>()?, &[6.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] when `output` or `wrt` belongs to
    /// another runtime (checked before anything is materialized),
    /// [`Error::NonScalarGrad`] for a non-scalar output,
    /// [`Error::UnsupportedAdRule`] when an AD rule is unavailable, or a typed
    /// validation/backend error from eager execution. An inactive `wrt`
    /// returns [`Error::Validation`] with `argument: "wrt"`; use
    /// [`Self::grad_optional`] to observe that state.
    pub fn grad(&mut self, output: &EagerTensor, wrt: &EagerTensor) -> Result<EagerTensor> {
        self.grad_optional(output, wrt)?
            .ok_or_else(|| crate::error::inactive_wrt_error("grad", &wrt.key))
    }

    /// Gradient that returns `None` when `wrt` is inactive.
    ///
    /// Outside [`EagerRuntime::no_grad`], a present result is recorded for
    /// higher-order AD; inside `no_grad`, it is value-only
    /// (`tracks_grad() == false`, no derivative history).
    /// This holds on every route, including identity, tracked seeds,
    /// higher-order inputs, cache hits and whole-journal fallback; it corrects
    /// 0.15.0, where some guarded results still tracked gradients. See
    /// [`EagerNoGradGuard`] for the migration.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;
    /// let y = ctx.variable_from(Tensor::from_vec_col_major(vec![], vec![4.0_f64])?)?;
    /// let dx = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let loss = s.mul(&y, &y)?;
    ///     s.grad_optional(&loss, &x)
    /// })?;
    /// assert!(dx.is_none());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] when `output` or `wrt` belongs to
    /// another runtime (checked before the seed is built),
    /// [`Error::NonScalarGrad`] for a non-scalar output, or a typed
    /// validation/backend/runtime-state error from eager execution.
    pub fn grad_optional(
        &mut self,
        output: &EagerTensor,
        wrt: &EagerTensor,
    ) -> Result<Option<EagerTensor>> {
        self.ensure_runtime(output)?;
        self.ensure_runtime(wrt)?;
        let seed = self.unit_seed(output)?;
        let seed =
            EagerTensor::new_result(Arc::clone(self.runtime), eager_val_key(), seed, false, None)?;
        self.vjp_optional(output, wrt, &seed)
    }

    /// Reverse-mode vector-Jacobian product for eager tensors.
    ///
    /// Outside [`EagerRuntime::no_grad`], the derivative is recorded as ordinary
    /// eager operations (treating `cotangent` as an independent seed) so
    /// higher-order AD composes directly. Inside `no_grad`, the returned tensor
    /// is value-only (`tracks_grad() == false`, no derivative history).
    /// This holds on every route, including identity, tracked seeds,
    /// higher-order inputs, cache hits and whole-journal fallback; it corrects
    /// 0.15.0, where some guarded results still tracked gradients. See
    /// [`EagerNoGradGuard`] for the migration.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    /// let seed = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?)?;
    /// let dx = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let y = s.mul(&x, &x)?;
    ///     s.vjp(&y, &x, &seed)
    /// })?;
    /// assert_eq!(dx.value()?.as_slice::<f64>()?, &[4.0, 6.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] when `output`, `wrt` or `cotangent`
    /// belongs to another runtime, [`Error::Validation`] when the cotangent
    /// shape or dtype does not match the output, [`Error::UnsupportedAdRule`]
    /// when a rule is not registered, or a typed backend/runtime-state error.
    /// An inactive `wrt` returns [`Error::Validation`] with `argument: "wrt"`;
    /// use [`Self::vjp_optional`] to observe that state.
    pub fn vjp(
        &mut self,
        output: &EagerTensor,
        wrt: &EagerTensor,
        cotangent: &EagerTensor,
    ) -> Result<EagerTensor> {
        self.vjp_optional(output, wrt, cotangent)?
            .ok_or_else(|| crate::error::inactive_wrt_error("vjp", &wrt.key))
    }

    /// Reverse-mode vector-Jacobian product that returns `None` for inactive inputs.
    ///
    /// Outside [`EagerRuntime::no_grad`], a present result is recorded as
    /// ordinary eager operations with `cotangent` treated as an independent
    /// seed; inside `no_grad`, it is value-only (`tracks_grad() == false`, no
    /// derivative history).
    /// This holds on every route, including identity, tracked seeds,
    /// higher-order inputs, cache hits and whole-journal fallback; it corrects
    /// 0.15.0, where some guarded results still tracked gradients. See
    /// [`EagerNoGradGuard`] for the migration.
    ///
    /// `None` means the input is disconnected, its eager computation was not
    /// recorded, or the semantic derivative has no cotangent flow (for example,
    /// real `sign` or an integer conversion). A present numerical zero is still
    /// returned as `Some`. Missing rules and execution failures return errors;
    /// semantic differentiation cannot be disabled by an environment variable.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    /// let y = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![4.0_f64])?)?;
    /// let seed = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let dx = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let loss = s.mul(&y, &y)?;
    ///     s.vjp_optional(&loss, &x, &seed)
    /// })?;
    /// assert!(dx.is_none());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] when `output`, `wrt` or `cotangent`
    /// belongs to another runtime, [`Error::Validation`] when the cotangent
    /// shape or dtype does not match the output, [`Error::UnsupportedAdRule`]
    /// when a rule is not registered, or a typed backend/runtime-state error.
    pub fn vjp_optional(
        &mut self,
        output: &EagerTensor,
        wrt: &EagerTensor,
        cotangent: &EagerTensor,
    ) -> Result<Option<EagerTensor>> {
        self.ensure_runtime(output)?;
        self.ensure_runtime(wrt)?;
        self.ensure_runtime(cotangent)?;
        validate_seed_tensor("vjp", output, cotangent)?;
        if !eager_grad_recording_enabled() {
            match variants::vjp_value_by_variants(
                self.runtime,
                &mut *self.engine,
                output,
                wrt,
                cotangent,
            )? {
                variants::VariantResult::Value(tensor) => {
                    return Ok(Some(EagerTensor::new_result(
                        Arc::clone(self.runtime),
                        eager_val_key(),
                        tensor,
                        false,
                        None,
                    )?));
                }
                variants::VariantResult::Inactive => return Ok(None),
                variants::VariantResult::Unsupported => {}
            }
        } else {
            match variants::vjp_recorded_by_variants(
                self.runtime,
                &mut *self.engine,
                output,
                wrt,
                cotangent,
            )? {
                variants::VariantResult::Value(tensor) => return Ok(Some(tensor)),
                variants::VariantResult::Inactive => return Ok(None),
                variants::VariantResult::Unsupported => {}
            }
        }
        Ok(
            semantic_eager_vjp_many(self.runtime, &mut *self.engine, output, &[wrt], cotangent)?
                .pop()
                .flatten(),
        )
    }

    /// Forward-mode Jacobian-vector product for eager tensors.
    ///
    /// Outside [`EagerRuntime::no_grad`], the derivative is recorded as ordinary
    /// eager operations (treating `tangent` as an independent seed) so
    /// higher-order AD composes directly. Inside `no_grad`, the returned tensor
    /// is value-only (`tracks_grad() == false`, no derivative history).
    /// This holds on every route, including identity, tracked seeds,
    /// higher-order inputs, cache hits and whole-journal fallback; it corrects
    /// 0.15.0, where some guarded results still tracked gradients. See
    /// [`EagerNoGradGuard`] for the migration.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64])?)?;
    /// let tangent = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let dy = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let y = s.mul(&x, &x)?;
    ///     s.jvp(&y, &x, &tangent)
    /// })?;
    /// assert_eq!(dy.value()?.as_slice::<f64>()?, &[6.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] when `output`, `wrt` or `tangent`
    /// belongs to another runtime, [`Error::Validation`] when the tangent
    /// shape or dtype does not match `wrt`, [`Error::UnsupportedAdRule`] when
    /// a rule is unavailable, or a typed backend/runtime-state error. An
    /// inactive `wrt` returns [`Error::Validation`] with `argument: "wrt"`;
    /// use [`Self::jvp_optional`] to observe that state.
    pub fn jvp(
        &mut self,
        output: &EagerTensor,
        wrt: &EagerTensor,
        tangent: &EagerTensor,
    ) -> Result<EagerTensor> {
        self.jvp_optional(output, wrt, tangent)?
            .ok_or_else(|| crate::error::inactive_wrt_error("jvp", &wrt.key))
    }

    /// Forward-mode Jacobian-vector product that returns `None` for inactive outputs.
    ///
    /// Outside [`EagerRuntime::no_grad`], a present result is recorded as
    /// ordinary eager operations with `tangent` treated as an independent seed;
    /// inside `no_grad`, it is value-only (`tracks_grad() == false`, no
    /// derivative history).
    /// This holds on every route, including identity, tracked seeds,
    /// higher-order inputs, cache hits and whole-journal fallback; it corrects
    /// 0.15.0, where some guarded results still tracked gradients. See
    /// [`EagerNoGradGuard`] for the migration.
    ///
    /// `None` means `wrt` is disconnected, its eager computation was not
    /// recorded, or the semantic derivative has no tangent flow (for example,
    /// real `sign` or an integer conversion). A present numerical zero is still
    /// returned as `Some`. Missing rules and execution failures return errors;
    /// semantic differentiation cannot be disabled by an environment variable.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    /// let y = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![4.0_f64])?)?;
    /// let tangent = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let dy = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let loss = s.mul(&y, &y)?;
    ///     s.jvp_optional(&loss, &x, &tangent)
    /// })?;
    /// assert!(dy.is_none());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] when `output`, `wrt` or `tangent`
    /// belongs to another runtime, [`Error::Validation`] when the tangent
    /// shape or dtype does not match `wrt`, [`Error::UnsupportedAdRule`] when
    /// a rule is unavailable, or a typed backend/runtime-state error.
    pub fn jvp_optional(
        &mut self,
        output: &EagerTensor,
        wrt: &EagerTensor,
        tangent: &EagerTensor,
    ) -> Result<Option<EagerTensor>> {
        self.ensure_runtime(output)?;
        self.ensure_runtime(wrt)?;
        self.ensure_runtime(tangent)?;
        validate_seed_tensor("jvp", wrt, tangent)?;
        semantic_eager_jvp_optional(self.runtime, &mut *self.engine, output, wrt, tangent)
    }

    /// Run reverse-mode AD from a scalar eager output.
    ///
    /// Returns the full cotangent map produced by the reverse pass and also
    /// accumulates into `grad()` for tracked eager leaves reachable from
    /// `output`; repeated calls add to the stored gradients until they are
    /// cleared. A pass with no gradients is an error, not an empty successful
    /// bundle. If a reachable leaf has no cotangent flow, the pass fails before
    /// accumulating any gradients; use [`Self::vjp_optional`] to observe absent
    /// flow explicitly.
    ///
    /// For complex scalar outputs, cotangents use tenferro's Hermitian
    /// real-inner-product convention. See
    /// <https://tensor4all.org/tenferro-rs/guides/complex-ad.html>.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?)?;
    /// for _ in 0..2 {
    ///     ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///         let doubled = s.add(&x, &x)?;
    ///         let loss = s.reduce_sum(&doubled, Some(&[0]))?;
    ///         s.backward(&loss)
    ///     })?;
    /// }
    /// assert_eq!(x.grad()?.expect("tracked leaf").as_slice::<f64>()?, &[4.0, 4.0, 4.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] when `output` belongs to another
    /// runtime (checked before any gradient slot is written),
    /// [`Error::NonScalarGrad`] when `output` is not scalar,
    /// [`Error::Validation`] when a reachable tracked leaf has no cotangent,
    /// [`Error::RuntimeState`] when no tracked leaf produces a gradient,
    /// [`Error::UnsupportedAdRule`] when a graph operation lacks a reverse
    /// rule, or a typed validation/backend/runtime-state error during the
    /// reverse pass.
    pub fn backward(&mut self, output: &EagerTensor) -> Result<()> {
        self.ensure_runtime(output)?;
        let seed = self.unit_seed(output)?;
        output.backward_from_seed(&mut *self.engine, BackwardSeed::Unit(seed))
    }

    /// Run reverse-mode AD from an eager output with an explicit cotangent seed.
    ///
    /// The seed is an operand, not an options value: this is the registry's
    /// documented seeded form of [`Self::backward`]. Like `backward`, it
    /// rejects absent cotangents for reachable tracked leaves before
    /// accumulation, accumulates into the reachable leaves' `grad()` slots and
    /// never returns an empty successful bundle. Use [`Self::vjp`] when the
    /// VJP result should be a composable eager tensor that touches no
    /// gradient slot.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    /// let seed = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    /// ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let y = s.mul(&x, &x)?;
    ///     s.backward_with(&y, &seed)
    /// })?;
    /// assert_eq!(x.grad()?.expect("tracked leaf").as_slice::<f64>()?, &[4.0, 12.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] when `output` or `cotangent` belongs
    /// to another runtime (checked before the seed is materialized or any
    /// gradient slot is written), [`Error::Validation`] when the seed's shape
    /// or dtype does not match `output` or a reachable tracked leaf has no
    /// cotangent, [`Error::RuntimeState`] when no tracked leaf produces a
    /// gradient, [`Error::UnsupportedAdRule`] for an unavailable reverse rule,
    /// or a typed backend/runtime-state error during execution.
    pub fn backward_with(&mut self, output: &EagerTensor, cotangent: &EagerTensor) -> Result<()> {
        self.ensure_runtime(output)?;
        self.ensure_runtime(cotangent)?;
        validate_seed_tensor("backward", output, cotangent)?;
        output.backward_from_seed(&mut *self.engine, BackwardSeed::Given(cotangent))
    }

    /// The all-ones seed of a scalar output, after the runtime checks.
    fn unit_seed(&mut self, output: &EagerTensor) -> Result<Tensor> {
        if !output.shape().is_empty() {
            return Err(Error::NonScalarGrad {
                shape: output.shape().to_vec(),
            });
        }
        // Only the output's dtype and shape are needed: no copy of its value
        // (tenferro-rs#2774).
        ones_on_engine(output.dtype(), output.shape(), &mut *self.engine)
    }

    /// Add eager tensors with the same broadcast and AD rules as the eager
    /// operation surface, reusing this borrowed execution session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    /// let scalar = ctx.constant_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.add(&x, &scalar))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[4.0, 5.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a tensor from another runtime,
    /// or a typed broadcast/backend error for the operands.
    pub fn add(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("add", lhs, rhs, StdTensorOp::Add)
    }

    /// Overwrite a caller-provided destination with `lhs + rhs`.
    ///
    /// The output-reuse form of [`add`](Self::add): the operands are read in
    /// place through their retained values (a view-backed eager tensor stays a
    /// view) and the sum is written into `dest` without allocating a result. The
    /// write follows the concrete `add_into` contract: both operands share the
    /// destination's dtype (no promotion), their broadcast shape equals the
    /// destination's shape, and only [`Dest::Overwrite`](tenferro_tensor::Dest::Overwrite) is
    /// declared, so the previous destination contents are never read.
    ///
    /// The destination is a caller-owned tensor, not an eager value, so it has no
    /// place in the reverse graph: while gradient recording is enabled, tracked
    /// operands (or an active trace capture) are rejected instead of silently
    /// dropping the gradient; under `no_grad` they are plain values. Use
    /// [`add`](Self::add) when the result must be differentiable.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_tensor::Dest;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    /// let y = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![10.0_f64, 20.0])?)?;
    /// let mut out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN, f64::NAN])?;
    /// ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.add_into(&x, &y, Dest::overwrite(&mut out))
    /// })?;
    /// assert_eq!(out.as_slice::<f64>()?, &[11.0, 22.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for an operand from another runtime,
    /// an unsupported-operation error for a tracked operand or an active trace
    /// capture while gradient recording is enabled, or for a `Dest::Accumulate` /
    /// `Dest::Scaled` destination, and a typed validation or backend error for
    /// mismatched dtypes, shapes or placement. Every rejection happens before the
    /// destination is written.
    pub fn add_into(
        &mut self,
        lhs: &EagerTensor,
        rhs: &EagerTensor,
        dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>,
    ) -> Result<()> {
        use tenferro_runtime::CoreOps;

        self.check_untracked_into("EagerSession::add_into", "add", &[lhs, rhs])?;
        lhs.tensor_read()
            .add_into(&rhs.tensor_read(), &mut *self.engine, dest)
            .map_err(Error::from)
    }

    /// Overwrite a caller-provided destination with `lhs - rhs`.
    ///
    /// The output-reuse form of [`sub`](Self::sub), with the same contract as
    /// [`add_into`](Self::add_into): operands read in place, shared dtype with
    /// the destination, `Dest::Overwrite` only, tracked operands rejected.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_tensor::Dest;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![5.0_f64, 7.0])?)?;
    /// let y = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    /// let mut out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN, f64::NAN])?;
    /// ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.sub_into(&x, &y, Dest::overwrite(&mut out))
    /// })?;
    /// assert_eq!(out.as_slice::<f64>()?, &[4.0, 5.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for an operand from another runtime,
    /// an unsupported-operation error for a tracked operand or an active trace
    /// capture while gradient recording is enabled, or for a `Dest::Accumulate`
    /// / `Dest::Scaled` destination, and a validation error for an operand
    /// dtype or shape mismatch with the destination. These are raised before
    /// the destination is written.
    pub fn sub_into(
        &mut self,
        lhs: &EagerTensor,
        rhs: &EagerTensor,
        dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>,
    ) -> Result<()> {
        use tenferro_runtime::CoreOps;

        self.check_untracked_into("EagerSession::sub_into", "sub", &[lhs, rhs])?;
        lhs.tensor_read()
            .sub_into(&rhs.tensor_read(), &mut *self.engine, dest)
            .map_err(Error::from)
    }

    /// Overwrite a caller-provided destination with `lhs * rhs`.
    ///
    /// The output-reuse form of [`mul`](Self::mul), with the same contract as
    /// [`add_into`](Self::add_into): operands read in place, shared dtype with
    /// the destination, `Dest::Overwrite` only, tracked operands rejected.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_tensor::Dest;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    /// let y = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![4.0_f64, 5.0])?)?;
    /// let mut out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN, f64::NAN])?;
    /// ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.mul_into(&x, &y, Dest::overwrite(&mut out))
    /// })?;
    /// assert_eq!(out.as_slice::<f64>()?, &[8.0, 15.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for an operand from another runtime,
    /// an unsupported-operation error for a tracked operand or an active trace
    /// capture while gradient recording is enabled, or for a `Dest::Accumulate`
    /// / `Dest::Scaled` destination, and a validation error for an operand
    /// dtype or shape mismatch with the destination. These are raised before
    /// the destination is written.
    pub fn mul_into(
        &mut self,
        lhs: &EagerTensor,
        rhs: &EagerTensor,
        dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>,
    ) -> Result<()> {
        use tenferro_runtime::CoreOps;

        self.check_untracked_into("EagerSession::mul_into", "mul", &[lhs, rhs])?;
        lhs.tensor_read()
            .mul_into(&rhs.tensor_read(), &mut *self.engine, dest)
            .map_err(Error::from)
    }

    /// Overwrite a caller-provided destination with `lhs / rhs`.
    ///
    /// The output-reuse form of [`div`](Self::div), with the same contract as
    /// [`add_into`](Self::add_into): operands read in place, shared dtype with
    /// the destination, `Dest::Overwrite` only, tracked operands rejected.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_tensor::Dest;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![8.0_f64, 9.0])?)?;
    /// let y = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0])?)?;
    /// let mut out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN, f64::NAN])?;
    /// ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.div_into(&x, &y, Dest::overwrite(&mut out))
    /// })?;
    /// assert_eq!(out.as_slice::<f64>()?, &[4.0, 3.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for an operand from another runtime,
    /// an unsupported-operation error for a tracked operand or an active trace
    /// capture while gradient recording is enabled, or for a `Dest::Accumulate`
    /// / `Dest::Scaled` destination, and a validation error for an operand
    /// dtype or shape mismatch with the destination. These are raised before
    /// the destination is written. An integer division by zero is a numerical
    /// failure that a device backend reports after the launch, which leaves the
    /// destination contents unspecified.
    pub fn div_into(
        &mut self,
        lhs: &EagerTensor,
        rhs: &EagerTensor,
        dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>,
    ) -> Result<()> {
        use tenferro_runtime::CoreOps;

        self.check_untracked_into("EagerSession::div_into", "div", &[lhs, rhs])?;
        lhs.tensor_read()
            .div_into(&rhs.tensor_read(), &mut *self.engine, dest)
            .map_err(Error::from)
    }

    /// Overwrite a caller-provided destination with the elementwise negation of
    /// `input`.
    ///
    /// The output-reuse form of [`neg`](Self::neg), with the same contract as
    /// [`add_into`](Self::add_into): the operand is read in place, shares the
    /// destination's dtype, `Dest::Overwrite` only, a tracked operand is rejected.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_tensor::Dest;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.5_f64, -2.0])?)?;
    /// let mut out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN, f64::NAN])?;
    /// ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.neg_into(&x, Dest::overwrite(&mut out))
    /// })?;
    /// assert_eq!(out.as_slice::<f64>()?, &[-1.5, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for an operand from another runtime,
    /// an unsupported-operation error for a tracked operand or an active trace
    /// capture while gradient recording is enabled, or for a `Dest::Accumulate`
    /// / `Dest::Scaled` destination, and a validation error for an operand
    /// dtype or shape mismatch with the destination. These are raised before
    /// the destination is written.
    pub fn neg_into(
        &mut self,
        input: &EagerTensor,
        dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>,
    ) -> Result<()> {
        use tenferro_runtime::CoreOps;

        self.check_untracked_into("EagerSession::neg_into", "neg", &[input])?;
        input
            .tensor_read()
            .neg_into(&mut *self.engine, dest)
            .map_err(Error::from)
    }

    /// Overwrite a caller-provided destination with the elementwise complex conjugate (the identity on real dtypes) of
    /// `input`.
    ///
    /// The output-reuse form of [`conj`](Self::conj), with the same contract as
    /// [`add_into`](Self::add_into): the operand is read in place, shares the
    /// destination's dtype, `Dest::Overwrite` only, a tracked operand is rejected.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_tensor::Dest;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.5_f64, -2.0])?)?;
    /// let mut out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN, f64::NAN])?;
    /// ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.conj_into(&x, Dest::overwrite(&mut out))
    /// })?;
    /// assert_eq!(out.as_slice::<f64>()?, &[1.5, -2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for an operand from another runtime,
    /// an unsupported-operation error for a tracked operand or an active trace
    /// capture while gradient recording is enabled, or for a `Dest::Accumulate`
    /// / `Dest::Scaled` destination, and a validation error for an operand
    /// dtype or shape mismatch with the destination. These are raised before
    /// the destination is written.
    pub fn conj_into(
        &mut self,
        input: &EagerTensor,
        dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>,
    ) -> Result<()> {
        use tenferro_runtime::CoreOps;

        self.check_untracked_into("EagerSession::conj_into", "conj", &[input])?;
        input
            .tensor_read()
            .conj_into(&mut *self.engine, dest)
            .map_err(Error::from)
    }

    /// Check what every eager `_into` needs before touching its destination:
    /// operands of this runtime, and no gradient that a caller-owned
    /// destination would silently drop.
    fn check_untracked_into(
        &self,
        op: &'static str,
        allocating: &'static str,
        operands: &[&EagerTensor],
    ) -> Result<()> {
        for operand in operands {
            self.ensure_runtime(operand)?;
        }
        if !ops::untracked_fast_path_allowed(operands) {
            return Err(Error::unsupported(
                op,
                ErrorPhase::Execution,
                format!(
                    "a caller-owned destination cannot record a gradient; use `{allocating}` \
                     for a differentiable result, or detach the operands or call it under \
                     `no_grad`"
                ),
            ));
        }
        Ok(())
    }

    /// Subtract eager tensors within this borrowed session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.sub(&x, &x))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// broadcast/backend error for the operands.
    pub fn sub(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("sub", lhs, rhs, StdTensorOp::Sub)
    }

    /// Multiply eager tensors within this borrowed session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64])?)?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| session.mul(&x, &x))?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[9.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign runtime, or a typed
    /// broadcast/backend error for the operands.
    pub fn mul(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("mul", lhs, rhs, StdTensorOp::Mul)
    }

    /// Divide eager tensors elementwise with broadcast rules.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![6.0_f64])?)?;
    ///     let divisor = s.constant_from(Tensor::from_vec_col_major(vec![], vec![2.0_f64])?)?;
    ///     s.div(&x, &divisor)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::ContextMismatch`] when an input belongs to another eager
    /// runtime, a validation error with
    /// `ValidationError::ShapeMismatch` when the operands cannot broadcast, or
    /// [`Error::TensorRuntime`] for a typed backend failure (including integer division by
    /// zero).
    pub fn div(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("div", lhs, rhs, StdTensorOp::Div)
    }

    /// Compute the elementwise remainder with broadcast rules.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![5.0_f64])?)?;
    ///     let divisor = s.constant_from(Tensor::from_vec_col_major(vec![], vec![2.0_f64])?)?;
    ///     s.rem(&x, &divisor)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::ContextMismatch`] when an input belongs to another eager
    /// runtime, a validation error with
    /// `ValidationError::ShapeMismatch` when the operands cannot broadcast, or
    /// [`Error::TensorRuntime`] for a typed backend failure (including an integer remainder by
    /// zero).
    pub fn rem(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("rem", lhs, rhs, StdTensorOp::Rem)
    }

    /// Raise eager tensor elements to broadcast exponents.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    ///     let exponent = s.constant_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;
    ///     s.pow(&x, &exponent)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[8.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::ContextMismatch`] when an input belongs to another eager
    /// runtime, a validation error with
    /// `ValidationError::ShapeMismatch` when the operands cannot broadcast, or
    /// [`Error::TensorRuntime`] for a typed backend failure (including a negative integer
    /// exponent).
    pub fn pow(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("pow", lhs, rhs, StdTensorOp::Pow)
    }

    /// Compute elementwise `x * log(y)` with the convention `xlogy(0, y) = 0`
    /// for non-NaN `y`, under broadcast rules.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let a = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 2.0])?)?;
    ///     let b = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 1.0])?)?;
    ///     s.xlogy(&a, &b)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0, 0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::ContextMismatch`] when an input belongs to another eager
    /// runtime, a validation error with
    /// `ValidationError::ShapeMismatch` when the operands cannot broadcast,
    /// an unsupported-dtype error for non-real-float inputs, or
    /// [`Error::TensorRuntime`] for a typed backend failure.
    pub fn xlogy(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("xlogy", lhs, rhs, StdTensorOp::Xlogy)
    }

    /// Compute the elementwise maximum under broadcast rules.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    ///     let bound = s.constant_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;
    ///     s.maximum(&x, &bound)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, broadcast, unsupported-dtype, or backend error.
    pub fn maximum(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("maximum", lhs, rhs, StdTensorOp::Maximum)
    }

    /// Compute the elementwise minimum under broadcast rules.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    ///     let bound = s.constant_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;
    ///     s.minimum(&x, &bound)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, broadcast, unsupported-dtype, or backend error.
    pub fn minimum(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.run_binary("minimum", lhs, rhs, StdTensorOp::Minimum)
    }

    /// Compare eager tensors elementwise under broadcast rules.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{CompareDir, EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    ///     let bound = s.constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64])?)?;
    ///     s.compare(&x, &bound, CompareDir::Gt)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<bool>()?, &[true]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, broadcast, unsupported-dtype, or backend error.
    pub fn compare(
        &mut self,
        lhs: &EagerTensor,
        rhs: &EagerTensor,
        dir: CompareDir,
    ) -> Result<EagerTensor> {
        self.run_binary("compare", lhs, rhs, StdTensorOp::Compare(dir))
    }

    /// Select eager values elementwise using a broadcast boolean condition.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let condition = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![true, false])?)?;
    ///     let yes = s.constant_from(Tensor::from_vec_col_major(vec![], vec![10.0_f64])?)?;
    ///     let no = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    ///     s.where_select(&condition, &yes, &no)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[10.0, 2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, broadcast, unsupported-dtype, or backend error.
    pub fn where_select(
        &mut self,
        condition: &EagerTensor,
        on_true: &EagerTensor,
        on_false: &EagerTensor,
    ) -> Result<EagerTensor> {
        self.run_ternary(
            "where_select",
            condition,
            on_true,
            on_false,
            StdTensorOp::Select,
        )
    }

    /// Alias for [`Self::where_select`] with the same borrowed-session semantics.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let predicate = s.constant_from(Tensor::from_vec_col_major(vec![], vec![true])?)?;
    ///     let yes = s.constant_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64])?)?;
    ///     let no = s.constant_from(Tensor::from_vec_col_major(vec![], vec![4.0_f64])?)?;
    ///     s.select(&predicate, &yes, &no)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, broadcast, unsupported-dtype, or backend error.
    pub fn select(
        &mut self,
        condition: &EagerTensor,
        on_true: &EagerTensor,
        on_false: &EagerTensor,
    ) -> Result<EagerTensor> {
        self.where_select(condition, on_true, on_false)
    }

    /// Clamp eager values elementwise between broadcast lower and upper bounds.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![-2.0_f64, 5.0])?)?;
    ///     let lo = s.constant_from(Tensor::from_vec_col_major(vec![], vec![-1.0_f64])?)?;
    ///     let hi = s.constant_from(Tensor::from_vec_col_major(vec![], vec![4.0_f64])?)?;
    ///     s.clamp(&x, &lo, &hi)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[-1.0, 4.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, broadcast, unsupported-dtype, or backend error.
    pub fn clamp(
        &mut self,
        input: &EagerTensor,
        lower: &EagerTensor,
        upper: &EagerTensor,
    ) -> Result<EagerTensor> {
        self.run_ternary("clamp", input, lower, upper, StdTensorOp::Clamp)
    }

    /// Contract eager tensors according to a dot-general dimension mapping.
    ///
    /// The output layout is `[lhs free..., rhs free..., batch...]`: batch axes
    /// come last (see [`DotGeneralConfig`](tenferro_runtime::DotGeneralConfig)).
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{DotGeneralConfig, EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     let lhs = session.variable_from(Tensor::from_vec_col_major(vec![1, 2], vec![2.0_f64, 3.0])?)?;
    ///     let rhs = session.constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![4.0_f64, 5.0])?)?;
    ///     session.dot_general(&lhs, &rhs, DotGeneralConfig {
    ///         lhs_contracting_dims: [1].as_slice().into(),
    ///         rhs_contracting_dims: [0].as_slice().into(),
    ///         lhs_batch_dims: [].as_slice().into(),
    ///         rhs_batch_dims: [].as_slice().into(),
    ///     })
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[23.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign eager runtime,
    /// a typed validation error for incompatible contraction dimensions,
    /// or the backend's typed execution error.
    pub fn dot_general(
        &mut self,
        lhs: &EagerTensor,
        rhs: &EagerTensor,
        config: DotGeneralConfig,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(lhs)?;
        self.ensure_runtime(rhs)?;
        config
            .validate_dims_with_ranks(lhs.shape().len(), rhs.shape().len())
            .map_err(Error::TensorRuntime)?;
        EagerTensor::nary_op_in_session(
            &[lhs, rhs],
            StdTensorOp::DotGeneral { config },
            &mut *self.engine,
        )
    }

    /// Scale an eager tensor by a real scalar in this borrowed session.
    /// Integer factors are rounded; finite zero maps to `false` for boolean inputs.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let scaled = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    ///     s.scale_real(&x, 2.0)
    /// })?;
    /// assert_eq!(scaled.value()?.as_slice::<f64>()?, &[2.0, 4.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns a typed foreign-runtime, invalid-factor/dtype, or backend error.
    pub fn scale_real(&mut self, input: &EagerTensor, factor: f64) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let scalar = tenferro_runtime::scale::real_scale_scalar(input.dtype(), factor)?;
        let scalar = self.session_constant(scalar)?;
        self.mul(input, &scalar)
    }

    /// Scale a complex eager tensor by a complex scalar in this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use num_complex::Complex64;
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let scaled = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from(Tensor::from_vec_col_major(vec![1], vec![Complex64::new(1.0, 2.0)])?)?;
    ///     s.scale_complex(&x, Complex64::new(0.0, 1.0))
    /// })?;
    /// assert_eq!(scaled.value()?.as_slice::<Complex64>()?, &[Complex64::new(-2.0, 1.0)]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::ContextMismatch`] when an input belongs to another eager
    /// runtime, [`Error::TensorRuntime`] containing
    /// `ValidationError::InvalidArgument` when the input dtype is not complex,
    /// or [`Error::TensorRuntime`] for a typed backend failure.
    pub fn scale_complex(&mut self, input: &EagerTensor, factor: Complex64) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let scalar = tenferro_runtime::scale::complex_scale_scalar(input.dtype(), factor)?;
        let scalar = self.session_constant(scalar)?;
        self.mul(input, &scalar)
    }

    /// Multiply two rank-2 eager tensors in this borrowed session.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let a = s.constant_from(Tensor::from_vec_col_major(vec![1, 1], vec![2.0_f64])?)?;
    ///     let b = s.constant_from(Tensor::from_vec_col_major(vec![1, 1], vec![3.0_f64])?)?;
    ///     s.matmul(&a, &b)
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[6.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    /// Returns [`Error::ContextMismatch`] when an input belongs to another eager
    /// runtime, a validation error with
    /// `ValidationError::RankMismatch` or `ValidationError::ShapeMismatch` when
    /// the operands are not rank-2 with matching inner dimensions, a dtype
    /// mismatch between the operands, or [`Error::TensorRuntime`] for a typed backend failure.
    pub fn matmul(&mut self, lhs: &EagerTensor, rhs: &EagerTensor) -> Result<EagerTensor> {
        self.ensure_runtime(lhs)?;
        self.ensure_runtime(rhs)?;
        let lhs_shape = lhs.shape();
        let rhs_shape = rhs.shape();
        if lhs_shape.len() != 2 {
            return Err(tenferro_tensor::Error::rank_mismatch("matmul", 2, lhs_shape.len()).into());
        }
        if rhs_shape.len() != 2 {
            return Err(tenferro_tensor::Error::rank_mismatch("matmul", 2, rhs_shape.len()).into());
        }
        if lhs_shape[1] != rhs_shape[0] {
            return Err(
                tenferro_tensor::Error::shape_mismatch("matmul", lhs_shape, rhs_shape).into(),
            );
        }
        self.dot_general(
            lhs,
            rhs,
            DotGeneralConfig {
                lhs_contracting_dims: [1].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            },
        )
    }

    /// Contract eagerly with optional conjugation of either operand.
    /// Untracked operands use the backend's conjugating contraction directly;
    /// tracked operands record explicit conjugations for reverse-mode AD.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{DotGeneralConfig, EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let result = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     let lhs = session.constant_from(Tensor::from_vec_col_major(vec![1, 1], vec![2.0_f64])?)?;
    ///     let rhs = session.constant_from(Tensor::from_vec_col_major(vec![1, 1], vec![3.0_f64])?)?;
    ///     let conj_lhs = tenferro_tensor::DotGeneralOptions::default().lhs(tenferro_tensor::Conj::Yes);
    ///     session.dot_general_with(&lhs, &rhs, DotGeneralConfig {
    ///         lhs_contracting_dims: [1].as_slice().into(),
    ///         rhs_contracting_dims: [0].as_slice().into(),
    ///         lhs_batch_dims: [].as_slice().into(),
    ///         rhs_batch_dims: [].as_slice().into(),
    ///     }, &conj_lhs)
    /// })?;
    /// assert_eq!(result.value()?.as_slice::<f64>()?, &[6.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::ContextMismatch`] for a foreign eager runtime,
    /// a typed validation error for invalid dimensions, or a backend error.
    pub fn dot_general_with(
        &mut self,
        lhs: &EagerTensor,
        rhs: &EagerTensor,
        config: DotGeneralConfig,
        options: &tenferro_tensor::DotGeneralOptions,
    ) -> Result<EagerTensor> {
        let (lhs_conj, rhs_conj) = (options.lhs.is_yes(), options.rhs.is_yes());
        self.ensure_runtime(lhs)?;
        self.ensure_runtime(rhs)?;
        config
            .validate_dims_with_ranks(lhs.shape().len(), rhs.shape().len())
            .map_err(Error::TensorRuntime)?;
        if !lhs.requires_grad && !rhs.requires_grad {
            let output = crate::eager_exec::exec_dot_general_with_conj_on_tensor_reads_in_session(
                lhs.tensor_read(),
                rhs.tensor_read(),
                &config,
                lhs_conj,
                rhs_conj,
                &mut *self.engine,
            )?;
            return EagerTensor::new_untracked_result(Arc::clone(self.runtime), output);
        }
        let lhs = if lhs_conj {
            self.conj(lhs)?
        } else {
            lhs.clone()
        };
        let rhs = if rhs_conj {
            self.conj(rhs)?
        } else {
            rhs.clone()
        };
        self.dot_general(&lhs, &rhs, config)
    }

    fn run_binary(
        &mut self,
        name: &'static str,
        lhs: &EagerTensor,
        rhs: &EagerTensor,
        op: StdTensorOp,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(lhs)?;
        self.ensure_runtime(rhs)?;
        if lhs.shape() == rhs.shape() {
            return EagerTensor::nary_op_in_session(&[lhs, rhs], op, &mut *self.engine);
        }
        if let Some(out) = ops::untracked_broadcast_op(name, &[lhs, rhs], &op, &mut *self.engine)? {
            return Ok(out);
        }
        let (lhs, rhs) = ops::broadcast_binary_in_session(name, lhs, rhs, self)?;
        EagerTensor::nary_op_in_session(&[lhs.as_ref(), rhs.as_ref()], op, &mut *self.engine)
    }

    fn run_ternary(
        &mut self,
        name: &'static str,
        first: &EagerTensor,
        second: &EagerTensor,
        third: &EagerTensor,
        op: StdTensorOp,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(first)?;
        self.ensure_runtime(second)?;
        self.ensure_runtime(third)?;
        if first.shape() == second.shape() && first.shape() == third.shape() {
            return EagerTensor::nary_op_in_session(&[first, second, third], op, &mut *self.engine);
        }
        if let Some(out) =
            ops::untracked_broadcast_op(name, &[first, second, third], &op, &mut *self.engine)?
        {
            return Ok(out);
        }
        let (first, second, third) =
            ops::broadcast_ternary_in_session(name, first, second, third, self)?;
        EagerTensor::nary_op_in_session(&[&first, &second, &third], op, &mut *self.engine)
    }

    /// Apply one standard tensor op in this borrowed session and record it
    /// for AD when needed.
    ///
    /// Extension crates use this when an extension-level eager operation
    /// expands into ordinary `StdTensorOp` nodes instead of a custom extension
    /// primitive: all of them run in this one backend session.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_ops::std_tensor_op::StdTensorOp;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    ///     let negated = s.apply_standard_op(StdTensorOp::Neg, &[&x])?;
    ///     s.apply_standard_op(StdTensorOp::Mul, &[&negated, &x])
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[-1.0, -4.0]);
    /// assert!(y.tracks_grad());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::TensorRuntime`] containing
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] for an extension
    /// op, [`Error::ContextMismatch`] for a tensor from another runtime, a
    /// typed input-count error, or the backend's typed execution error.
    pub fn apply_standard_op(
        &mut self,
        op: StdTensorOp,
        inputs: &[&EagerTensor],
    ) -> Result<EagerTensor> {
        if matches!(op, StdTensorOp::Extension(_)) {
            return Err(Error::invalid_argument(
                "EagerSession::apply_standard_op",
                ErrorPhase::Execution,
                "op",
                "Extension ops must be passed to apply_eager",
            ));
        }
        for input in inputs {
            self.ensure_runtime(input)?;
        }
        EagerTensor::nary_op_in_session(inputs, op, &mut *self.engine)
    }

    /// Borrow the engine this eager session runs on.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::EagerRuntime;
    /// use tenferro_cpu::CpuEngine;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let mut engine = CpuEngine::serial();
    /// let id = ctx.with_eager_session(&mut engine, |s| {
    ///     Ok::<_, tenferro_ad::Error>(s.engine().target().engine_id().clone())
    /// })?;
    /// assert_eq!(id, tenferro_cpu::runtime_engine_id()?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn engine(&mut self) -> &mut dyn ExecutionEngine {
        &mut *self.engine
    }

    fn run_unary(&mut self, input: &EagerTensor, op: StdTensorOp) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        EagerTensor::nary_op_in_session(&[input], op, &mut *self.engine)
    }

    pub(crate) fn record_outputs(
        &mut self,
        op: &StdTensorOp,
        outputs: &[&Tensor],
        inputs: &[&EagerTensor],
    ) -> Result<RecordedEagerOutputs> {
        record_eager_outputs_in_session(op, outputs, inputs, &mut *self.engine)
    }

    pub(crate) fn ensure_runtime(&self, input: &EagerTensor) -> Result<()> {
        if !Arc::ptr_eq(self.runtime, &input.ctx) {
            return Err(Error::ContextMismatch {
                lhs: self.runtime.id(),
                rhs: input.ctx_id(),
            });
        }
        Ok(())
    }

    pub(crate) fn runtime(&self) -> &Arc<EagerRuntime> {
        self.runtime
    }

    /// Run `f` on this runtime's extension cache store from inside the
    /// session.
    ///
    /// Operation families use this for their own prepared-plan caches without
    /// reopening the runtime: the eager owner is already locked, and the cache
    /// lock is taken second, as in every extension execution region.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::EagerRuntime;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let entries = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
    ///     session.with_extension_caches(|caches| caches.len())
    /// })?;
    /// assert_eq!(entries, 0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a runtime-state error when the extension cache lock is
    /// poisoned.
    pub fn with_extension_caches<R>(
        &mut self,
        f: impl FnOnce(&mut tenferro_runtime::ExtensionCacheStore) -> R,
    ) -> Result<R> {
        let result = with_lent_extension_caches(self.engine, |_, caches| f(caches));
        Ok(result)
    }
}

impl fmt::Debug for EagerRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("EagerRuntime");
        debug.field("id", &self.id);
        debug.field("runtime_id", &self.runtime.id());
        debug.field("runtime_epoch", &self.runtime.epoch().ok());
        match self.extension_install_lock.try_lock() {
            Ok(_) => {
                debug.field("extension_install_lock", &"<unlocked>");
            }
            Err(_) => {
                debug.field("extension_install_lock", &"<locked>");
            }
        }
        debug.field("semantic_extension_rules", &self.semantic_extension_rules);
        match self.values.try_lock() {
            Ok(values) => {
                debug.field("value_registry_len", &values.len());
            }
            Err(_) => {
                debug.field("value_registry_len", &"<locked>");
            }
        }
        match self.ad_transform_cache.stats() {
            Ok(stats) => {
                debug.field("ad_transform_cache_stats", &stats);
            }
            Err(err) => {
                debug.field("ad_transform_cache_stats", &format_args!("{err}"));
            }
        }
        match self.prepared_derivative_cache.try_lock() {
            Ok(cache) => {
                debug.field("prepared_derivative_cache_stats", &cache.stats());
            }
            Err(_) => {
                debug.field("prepared_derivative_cache_stats", &"<locked>");
            }
        }
        match self.immediate_extension_cache.try_lock() {
            Ok(cache) => {
                debug.field("immediate_extension_cache_len", &cache.len());
            }
            Err(_) => {
                debug.field("immediate_extension_cache_len", &"<locked>");
            }
        }
        debug.finish_non_exhaustive()
    }
}

impl EagerRuntime {
    fn lock_extension_install(&self) -> Result<MutexGuard<'_, ()>> {
        self.extension_install_lock.lock().map_err(|_| {
            Error::runtime_state(
                "eager_extension_install",
                ErrorPhase::Execution,
                "lock poisoned",
            )
        })
    }

    fn lock_prepared_derivative_cache(&self) -> Result<MutexGuard<'_, PreparedDerivativeCache>> {
        self.prepared_derivative_cache.lock().map_err(|_| {
            Error::runtime_state(
                "prepared_derivative_cache",
                ErrorPhase::Execution,
                "lock poisoned",
            )
        })
    }

    fn lock_immediate_extension_cache(
        &self,
    ) -> Result<MutexGuard<'_, crate::extension::ImmediateExtensionCache>> {
        self.immediate_extension_cache.lock().map_err(|_| {
            Error::runtime_state(
                "immediate_extension_cache",
                ErrorPhase::Execution,
                "lock poisoned",
            )
        })
    }

    pub(crate) fn lookup_immediate_extension_executor(
        &self,
        key: &crate::extension::ImmediateExtensionCacheKey,
    ) -> Result<Option<tenferro_runtime::PreparedOperationExecutorHandle>> {
        Ok(self.lock_immediate_extension_cache()?.get(key))
    }

    pub(crate) fn insert_immediate_extension_executor(
        &self,
        key: crate::extension::ImmediateExtensionCacheKey,
        executor: tenferro_runtime::PreparedOperationExecutorHandle,
    ) -> Result<()> {
        self.lock_immediate_extension_cache()?.insert(key, executor);
        Ok(())
    }

    /// Take the one AD registry lock.
    ///
    /// Every path that touches a value record or a gradient slot goes through
    /// here, so one call is one lock acquisition per tracked op
    /// (tenferro-rs#2780 item 2).
    fn lock_values(&self) -> Result<MutexGuard<'_, ValueRegistry>> {
        #[cfg(test)]
        count_eager_registry_lock();
        self.values.lock().map_err(|_| {
            Error::runtime_state(
                "eager_value_registry",
                ErrorPhase::Execution,
                "lock poisoned",
            )
        })
    }

    fn with_rules_and_cache(
        semantic_extension_rules: SemanticExtensionRuleSet,
        ad_transform_cache: Arc<AdTransformCache>,
    ) -> Result<Self> {
        let runtime = Runtime::builder()
            .build()
            .map_err(|source| runtime_config_error("EagerRuntime::new", source))?;
        Ok(Self {
            id: ContextId::fresh(),
            runtime,
            extension_install_lock: Mutex::new(()),
            semantic_extension_rules,
            values: Mutex::new(ValueRegistry::default()),
            ad_transform_cache,
            prepared_derivative_cache: Mutex::new(PreparedDerivativeCache::default()),
            immediate_extension_cache: Mutex::new(
                crate::extension::ImmediateExtensionCache::default(),
            ),
            variant_table: variants::VariantTable::default(),
            #[cfg(test)]
            semantic_replays: AtomicUsize::new(0),
        })
    }

    /// Create a shared eager execution context.
    ///
    /// The context stores no engine: every operation runs on the engine the
    /// caller passes in.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// assert_eq!(std::sync::Arc::strong_count(&ctx), 1);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeStateSource`] when the prepared-program runtime
    /// cannot be configured, preserving the underlying [`RuntimeConfigError`].
    pub fn new() -> Result<Arc<Self>> {
        Ok(Arc::new(Self::with_rules_and_cache(
            SemanticExtensionRuleSet::default(),
            Arc::new(AdTransformCache::new()),
        )?))
    }

    /// Create a shared eager execution context that uses the semantic
    /// extension rules and AD transform cache of `ad`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{AdContext, EagerRuntime};
    ///
    /// let ad = AdContext::builder().build().unwrap();
    /// let ctx = EagerRuntime::with_ad_context(&ad)?;
    /// assert_eq!(std::sync::Arc::strong_count(&ctx), 1);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeStateSource`] when the prepared-program runtime
    /// cannot be configured.
    pub fn with_ad_context(ad: &AdContext) -> Result<Arc<Self>> {
        Ok(Arc::new(Self::with_rules_and_cache(
            ad.semantic_extension_rules().clone(),
            ad.ad_transform_cache(),
        )?))
    }

    /// Register the kind of `engine` with this runtime if it is not registered
    /// yet, and return its target.
    pub(crate) fn ensure_engine(&self, engine: &mut dyn ExecutionEngine) -> Result<EngineTarget> {
        let target = engine.target();
        let snapshot = self
            .runtime
            .snapshot()
            .map_err(|source| runtime_state_source("EagerRuntime::ensure_engine", source))?;
        if let Some(registered) = snapshot.engine(target.engine_id()) {
            if registered.context_identity() != target.context_identity() {
                return Err(Error::unsupported(
                    "EagerRuntime::ensure_engine",
                    ErrorPhase::Execution,
                    format!(
                        "engine id {:?} is registered for a different engine type",
                        target.engine_id()
                    ),
                ));
            }
            return Ok(target);
        }
        let registration = engine_kind_registration(engine)
            .ok_or_else(|| unregisterable_engine_error(target.engine_id()))?;
        let registration = registration
            .map_err(|source| runtime_config_error("EagerRuntime::ensure_engine", source))?;
        let _install_guard = self.lock_extension_install()?;
        let snapshot = self
            .runtime
            .snapshot()
            .map_err(|source| runtime_state_source("EagerRuntime::ensure_engine", source))?;
        if snapshot.engine(target.engine_id()).is_none() {
            self.runtime
                .reconfigure(|edit| {
                    edit.register_engine(registration)?;
                    Ok(())
                })
                .map_err(|source| runtime_state_source("EagerRuntime::ensure_engine", source))?;
        }
        Ok(target)
    }

    /// Return an opaque identifier for this context.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// assert_ne!(ctx.id(), EagerRuntime::new()?.id());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    pub fn id(&self) -> ContextId {
        self.id
    }

    /// Disable eager operation recording on the current thread until the guard is dropped.
    ///
    /// This is useful for optimizer updates, metric calculations, and other
    /// eager computations that should not become part of the AD tape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64]).unwrap())?;
    /// let (untracked, tracked) = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let untracked = {
    ///         let _guard = ctx.no_grad();
    ///         s.mul(&x, &x)?
    ///     };
    ///     Ok::<_, tenferro_ad::Error>((untracked, s.mul(&x, &x)?))
    /// })?;
    /// assert!(!untracked.tracks_grad());
    /// // After the block the guard has been dropped and gradient recording is restored.
    /// assert!(tracked.tracks_grad());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// Bind the guard to a named variable so it lives for the whole scope. A
    /// bare `ctx.no_grad();` or `let _ = ctx.no_grad();` drops it immediately
    /// and restores gradient recording; the latter also suppresses
    /// `unused_must_use`.
    pub fn no_grad(&self) -> EagerNoGradGuard {
        EAGER_NO_GRAD_DEPTH.with(|depth| {
            depth.set(depth.get().saturating_add(1));
        });
        EagerNoGradGuard {
            active: true,
            _not_send: PhantomData,
        }
    }

    /// Keep semantic-trace recording active for untracked intermediates.
    ///
    /// See [`EagerTraceCaptureGuard`] for the full contract and an example.
    /// Bind the returned guard to a named variable for the whole scope:
    /// `let _capture = ctx.capture_trace();`. A bare call or `let _ =` drops it
    /// immediately and restores the previous capture depth; `let _ =` also
    /// suppresses `unused_must_use`.
    pub fn capture_trace(&self) -> EagerTraceCaptureGuard {
        EAGER_CAPTURE_DEPTH.with(|depth| {
            depth.set(depth.get().saturating_add(1));
        });
        EagerTraceCaptureGuard {
            active: true,
            _not_send: PhantomData,
        }
    }

    /// Install or replace one extension module on this eager context's runtime.
    ///
    /// Eager extension wrappers call this as an idempotent "ensure installed"
    /// step. When the exact module instance (same module ID and allocation) is
    /// already installed, this is a read-only no-op that returns the current
    /// runtime epoch without acquiring the install lock or reconfiguring. The
    /// cold or replacement paths keep the transactional install-or-replace
    /// behavior, serialized so parallel first-use of the same extension family
    /// cannot publish over another thread's base snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] when runtime
    /// reconfiguration fails or the extension module transaction is invalid.
    pub fn install_extension_module(
        &self,
        module: Arc<dyn ExtensionModule>,
    ) -> Result<RuntimeEpoch> {
        let snapshot = self.runtime.snapshot().map_err(|source| {
            runtime_state_source("EagerRuntime::install_extension_module", source)
        })?;
        if snapshot.has_extension_module_identical(&module) {
            return Ok(snapshot.epoch());
        }
        let _install_guard = self.lock_extension_install()?;
        self.runtime
            .reconfigure(|edit| {
                edit.replace_extension_module(module)?;
                Ok(())
            })
            .map_err(|source| {
                runtime_state_source("EagerRuntime::install_extension_module", source)
            })
    }

    pub(crate) fn ensure_extension_module_for_engine(
        &self,
        module: Arc<dyn ExtensionModule>,
        family_id: &'static str,
        engine_id: &EngineId,
    ) -> Result<RuntimeEpoch> {
        let snapshot = self.runtime.snapshot().map_err(|source| {
            runtime_state_source("EagerRuntime::ensure_extension_module_for_engine", source)
        })?;
        if snapshot.has_extension_module_engine(module.module_id(), family_id, engine_id) {
            return Ok(snapshot.epoch());
        }
        let _install_guard = self.lock_extension_install()?;
        self.runtime
            .reconfigure(|edit| {
                edit.ensure_extension_module_for_engine(module, family_id, engine_id)?;
                Ok(())
            })
            .map_err(|source| {
                runtime_state_source("EagerRuntime::ensure_extension_module_for_engine", source)
            })
    }

    pub(crate) fn runtime(&self) -> &Runtime {
        &self.runtime
    }

    /// The extension target for `engine`, registering its kind first.
    pub(crate) fn eager_extension_target(
        &self,
        engine: &mut dyn ExecutionEngine,
    ) -> Result<EagerExtensionTarget> {
        let target = self.ensure_engine(engine)?;
        let backend_kind = eager_extension_backend_kind(&target).ok_or_else(|| {
            Error::unsupported(
                "EagerRuntime::eager_extension_target",
                ErrorPhase::Execution,
                "this engine kind has no eager extension target",
            )
        })?;
        let target = EagerExtensionTarget {
            engine_id: target.engine_id().clone(),
            backend_kind,
        };
        validate_eager_extension_target(&self.runtime, &target)?;
        Ok(target)
    }

    /// Clear every cache owned by this eager context.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// ctx.clear_caches()?;
    /// assert_eq!(ctx.cache_stats()?.ad_transforms.entries, 0);
    /// assert_eq!(ctx.cache_stats()?.prepared_derivatives.entries, 0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] when either the
    /// extension cache or AD-transform cache is poisoned.
    pub fn clear_caches(&self) -> Result<()> {
        self.clear_ad_transform_caches()?;
        self.clear_prepared_derivative_cache()?;
        self.lock_immediate_extension_cache()?.clear();
        self.variant_table.clear()?;
        Ok(())
    }

    /// Clear prepared derivative program cache entries.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::EagerRuntime;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// ctx.clear_prepared_derivative_cache()?;
    /// assert_eq!(ctx.cache_stats()?.prepared_derivatives.entries, 0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] if the prepared
    /// derivative cache lock is poisoned.
    pub fn clear_prepared_derivative_cache(&self) -> Result<()> {
        self.lock_prepared_derivative_cache()?.clear();
        Ok(())
    }

    /// Return eager runtime cache-entry and retained-byte stats.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let stats = ctx.cache_stats()?;
    /// assert_eq!(stats.ad_transforms.entries, 0);
    /// assert_eq!(stats.prepared_derivatives.entries, 0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] when a cache or
    /// AD-transform cache lock is poisoned.
    pub fn cache_stats(&self) -> Result<EagerRuntimeCacheStats> {
        let prepared_derivative_cache = self.lock_prepared_derivative_cache()?;
        Ok(EagerRuntimeCacheStats {
            ad_transforms: self.ad_transform_cache.stats()?,
            prepared_derivatives: prepared_derivative_cache.stats(),
            prepared_derivatives_jvp: prepared_derivative_cache.jvp_stats(),
            prepared_derivatives_vjp: prepared_derivative_cache.vjp_stats(),
            variant_fragments: self.variant_table.stats()?,
        })
    }

    /// Return the AD transform cache retention limits.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// assert!(ctx.ad_transform_cache_limits()?.max_entries().get() > 0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] if the AD-transform
    /// cache lock is poisoned.
    pub fn ad_transform_cache_limits(&self) -> Result<AdTransformCacheLimits> {
        self.ad_transform_cache.limits()
    }

    /// Replace AD transform cache retention limits.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_ad::{AdTransformCacheLimits, EagerRuntime};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let limits = AdTransformCacheLimits::new(NonZeroUsize::new(1).unwrap());
    /// ctx.set_ad_transform_cache_limits(limits)?;
    /// assert_eq!(ctx.ad_transform_cache_limits()?, limits);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] if the AD-transform
    /// cache lock is poisoned while updating limits.
    pub fn set_ad_transform_cache_limits(&self, limits: AdTransformCacheLimits) -> Result<()> {
        self.ad_transform_cache.set_limits(limits)
    }

    /// Clear AD transform cache entries visible through this eager runtime.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::EagerRuntime;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// ctx.clear_ad_transform_caches()?;
    /// assert_eq!(ctx.cache_stats()?.ad_transforms.entries, 0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] if the AD-transform
    /// cache lock is poisoned while clearing entries.
    pub fn clear_ad_transform_caches(&self) -> Result<()> {
        self.ad_transform_cache.clear()
    }

    /// Return prepared derivative cache retention limits.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::EagerRuntime;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// assert!(ctx.prepared_derivative_cache_limits()?.max_entries().get() > 0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] if the prepared
    /// derivative cache lock is poisoned.
    pub fn prepared_derivative_cache_limits(&self) -> Result<AdTransformCacheLimits> {
        Ok(self.lock_prepared_derivative_cache()?.limits())
    }

    /// Replace prepared derivative cache retention limits.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use std::num::NonZeroUsize;
    /// use tenferro_ad::{AdTransformCacheLimits, EagerRuntime};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let limits = AdTransformCacheLimits::new(NonZeroUsize::new(1).unwrap());
    /// ctx.set_prepared_derivative_cache_limits(limits)?;
    /// assert_eq!(ctx.prepared_derivative_cache_limits()?, limits);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] if the prepared
    /// derivative cache lock is poisoned.
    pub fn set_prepared_derivative_cache_limits(
        &self,
        limits: AdTransformCacheLimits,
    ) -> Result<()> {
        self.lock_prepared_derivative_cache()?.set_limits(limits);
        Ok(())
    }

    /// Run eager operations on `engine`.
    ///
    /// The callback receives an [`EagerSession`] that pairs this runtime with
    /// the borrowed engine; operations recorded through it are differentiable.
    /// Nothing is entered or locked: the engine is simply borrowed for the
    /// callback.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// use tenferro_cpu::CpuEngine;
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let mut engine = CpuEngine::serial();
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?)?;
    /// let y = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?)?;
    /// let z = ctx.with_eager_session(&mut engine, |s| s.add(&x, &y))?;
    /// assert_eq!(z.value()?.as_slice::<f64>()?, &[3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::Unsupported`] when the engine kind cannot be registered
    /// with this runtime or its context identity conflicts with the existing
    /// registration, [`Error::RuntimeStateSource`] when the runtime snapshot or
    /// engine registration state is unavailable, and the callback's own error
    /// unchanged.
    pub fn with_eager_session<T, E: From<Error>>(
        self: &Arc<Self>,
        engine: &mut dyn ExecutionEngine,
        f: impl FnOnce(&mut EagerSession<'_>) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        self.ensure_engine(engine).map_err(E::from)?;
        self.with_validated_eager_session(engine, f)
    }

    /// Run `f` inside an [`EagerSession`] when `engine` has already been
    /// validated against this runtime at its current epoch.
    pub(crate) fn with_validated_eager_session<T, E: From<Error>>(
        self: &Arc<Self>,
        engine: &mut dyn ExecutionEngine,
        f: impl FnOnce(&mut EagerSession<'_>) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        f(&mut EagerSession {
            runtime: self,
            engine,
            constants: SessionConstants::default(),
        })
    }

    pub(crate) fn exec_extension_outputs_read(
        &self,
        engine: &mut dyn ExecutionEngine,
        op: &Arc<dyn tenferro_ops::ext_op::ExtensionOp>,
        inputs: &[TensorRead<'_>],
    ) -> Result<Vec<Tensor>> {
        self.ensure_engine(engine)?;
        profile_eager_op_section("exec_extension_outputs_read.exec_op", || {
            exec_extension_op_on_tensor_reads(op, inputs, engine, &self.runtime)
        })
    }

    #[cfg(test)]
    pub(crate) fn exec_standard_graph_outputs(
        &self,
        engine: &mut dyn ExecutionEngine,
        graph: &Graph<StdTensorOp>,
        initial_data: HashMap<ValueKey<StdTensorOp>, Tensor>,
    ) -> Result<EagerGraphExecution> {
        let mut all_values = initial_data;

        profile_eager_op_section("exec_graph.run", || {
            let exec: &mut dyn Engine = engine;
            (|| -> Result<()> {
                for op_node in graph.operations() {
                    let outputs = {
                        let input_values = op_node
                            .inputs
                            .iter()
                            .map(|input| {
                                let key = match input {
                                    ValueRef::Local(local_id) => &graph.values()[*local_id].key,
                                    ValueRef::External(key) => key,
                                };
                                all_values.get(key).ok_or_else(|| {
                                    Error::Internal(format!(
                                        "standard graph eager execution missing value for {key:?}"
                                    ))
                                })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let input_reads = input_values
                            .iter()
                            .map(|value| TensorRead::from_tensor(value))
                            .collect::<Vec<_>>();
                        vec![exec_standard_op_on_tensor_reads_in_session(
                            &op_node.operation,
                            &input_reads,
                            exec,
                        )?]
                    };

                    if outputs.len() != op_node.outputs.len() {
                        return Err(Error::Internal(format!(
                            "standard graph eager execution expected {} outputs for {:?}, got {}",
                            op_node.outputs.len(),
                            op_node.operation,
                            outputs.len()
                        )));
                    }

                    for (output_id, output) in op_node.outputs.iter().zip(outputs) {
                        let key = graph.values()[*output_id].key.clone();
                        all_values.insert(key, output);
                    }
                }
                Ok(())
            })()
        })?;

        let outputs = graph
            .outputs()
            .iter()
            .map(|&output_id| {
                let key = &graph.values()[output_id].key;
                all_values
                    .get(key)
                    .ok_or_else(|| {
                        Error::Internal(format!(
                            "standard graph eager execution missing graph output {key:?}"
                        ))
                    })?
                    .duplicate()
                    .map_err(Error::from)
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(EagerGraphExecution { outputs })
    }

    /// Register a tracked value's gradient slot and value record with one lock
    /// acquisition and one map entry (tenferro-rs#2780 item 2).
    ///
    /// Both halves are weak, so the registry never keeps a value alive.
    pub(crate) fn register_tracked_value(
        &self,
        key: &ValueKey<StdTensorOp>,
        grad_slot: Option<&GradSlot>,
        record: Option<&Arc<EagerTensorRecord>>,
    ) -> Result<()> {
        let mut values = self.lock_values()?;
        values.register(key, grad_slot, record);
        Ok(())
    }

    /// Clear all live gradient slots tracked by this context.
    ///
    /// This resets the stored gradients to `None` without unregistering the
    /// tensors, so future `EagerSession::backward` calls can accumulate again.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap()).unwrap();
    /// let y = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).unwrap()).unwrap();
    /// let loss = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let product = s.mul(&x, &y)?;
    ///     s.reduce_sum(&product, Some(&[0]))
    /// })?;
    /// let _ = loss.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.backward(&loss)).unwrap();
    ///
    /// ctx.clear_grads()?;
    ///
    /// assert!(x.grad()?.is_none());
    /// assert!(y.grad()?.is_none());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] if a gradient-slot
    /// lock is poisoned while clearing live gradients.
    pub fn clear_grads(&self) -> Result<()> {
        let live_slots = {
            let mut live_slots = Vec::new();
            let mut values = self.lock_values()?;
            values.retain(|_, entry| {
                let slot = entry.grad_slot.as_ref().and_then(Weak::upgrade);
                entry.grad_slot = slot.as_ref().map(Arc::downgrade);
                if let Some(slot) = slot {
                    live_slots.push(slot);
                }
                entry
                    .record
                    .as_ref()
                    .is_some_and(|record| record.strong_count() > 0)
                    || entry.grad_slot.is_some()
            });
            live_slots
        };

        let mut poisoned_slot = false;
        for slot in live_slots {
            match slot.lock() {
                Ok(mut current) => {
                    *current = None;
                }
                Err(_) => {
                    poisoned_slot = true;
                }
            }
        }
        if poisoned_slot {
            return Err(Error::runtime_state(
                "eager_gradient_slot",
                ErrorPhase::Execution,
                "lock poisoned",
            ));
        }
        Ok(())
    }

    /// Import a concrete tensor into this context as an untracked constant.
    ///
    /// The returned tensor does not participate in gradient tracking.
    /// Use this for fixed masks, quadrature weights, physical constants,
    /// and other data that should not receive gradients. Like
    /// [`EagerSession::constant_from`], it performs no host/device transfer;
    /// use [`EagerSession::constant_from_host`] to upload host data into a
    /// device runtime.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let c = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap())?;
    /// let z = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.add(&x, &c))?;
    ///
    /// assert_eq!(z.value()?.as_slice::<f64>().unwrap(), &[4.0, 6.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] when metadata cannot
    /// be registered or the backend lock is poisoned.
    pub fn constant_from(self: &Arc<Self>, tensor: Tensor) -> Result<EagerTensor> {
        EagerTensor::new_leaf(Arc::clone(self), tensor, false)
    }

    /// Import a concrete tensor into this context as a trainable variable.
    ///
    /// The returned tensor participates in gradient tracking; its gradient
    /// slot is registered in this context.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let p = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())?;
    /// let loss = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let y = s.exp(&p)?;
    ///     s.reduce_sum(&y, Some(&[0]))
    /// })?;
    /// let _ = loss.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.backward(&loss)).unwrap();
    ///
    /// let grad = p.grad().unwrap().unwrap();
    /// assert_eq!(grad.shape(), &[2]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_runtime::Error::RuntimeState`] when gradient metadata
    /// or the eager backend state cannot be registered.
    pub fn variable_from(self: &Arc<Self>, tensor: Tensor) -> Result<EagerTensor> {
        EagerTensor::new_leaf(Arc::clone(self), tensor, true)
    }

    fn store_grads(
        &self,
        mut cotangents: HashMap<ValueKey<StdTensorOp>, Tensor>,
        session: &mut dyn Engine,
    ) -> Result<()> {
        // Look up only the slots of the keys being stored; sweeping every live
        // slot would make the cost grow with unrelated tensors (#2780). Dead
        // entries are pruned when the registry grows (`insert_pruning_dead`).
        let mut updates = Vec::with_capacity(cotangents.len());
        {
            let values = self.lock_values()?;
            for (key, incoming) in cotangents.drain() {
                let slot = values
                    .get(&key)
                    .and_then(|entry| entry.grad_slot.as_ref())
                    .and_then(Weak::upgrade);
                if let Some(slot) = slot {
                    updates.push((slot, incoming));
                }
            }
        }

        for (slot, incoming) in updates {
            let mut current = slot.lock().map_err(|_| {
                Error::runtime_state(
                    "eager_gradient_slot",
                    ErrorPhase::Execution,
                    "lock poisoned",
                )
            })?;
            let next = match current.as_ref() {
                Some(existing) => {
                    let existing_read = existing.tensor_read()?;
                    let incoming_read = TensorRead::from_tensor(&incoming);
                    let tensor = session
                        .add_read(existing_read, incoming_read)
                        .map_err(Error::from)?;
                    retained_record_from_tensor(tensor)
                }
                // First gradient of this leaf: move the owned tensor into the
                // slot. Copy only when it is not a compact column-major tensor.
                None if incoming.is_col_major_contiguous().map_err(Error::from)? => {
                    retained_record_from_tensor(incoming)
                }
                None => {
                    let compact = crate::eager_materialization::to_contiguous_read(
                        session,
                        TensorRead::from_tensor(&incoming),
                    )
                    .map_err(Error::from)?;
                    count_gradient_store_copy(&compact);
                    retained_record_from_tensor(compact)
                }
            };
            *current = Some(next);
        }

        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PreparedDerivativeKind {
    /// Reverse-mode derivative program.
    Vjp,
    /// Forward-mode derivative program.
    Jvp,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PreparedDerivativeCacheKey {
    /// JVP and VJP entries share one cache and one limit, but never collide.
    kind: PreparedDerivativeKind,
    /// Engines with the same target share prepared derivative programs.
    target: EngineTarget,
    semantic_fingerprint: SemanticFingerprint,
    runtime_epoch: RuntimeEpoch,
    active_inputs: Box<[bool]>,
    input_metadata: Box<[ProgramValueMetadata]>,
    /// Signature of the staged inputs, in binding order. A `Prepared` handle is
    /// specialized to the signature it was prepared with, which the value
    /// metadata above does not carry.
    staged_inputs: InputSignature,
}

/// Cached prepared derivative: program + index metadata.
#[derive(Debug)]
struct PreparedDerivative {
    program: Arc<CompiledGraph>,
    execution_program: Arc<CompiledGraph>,
    saved_input_indices: Vec<usize>,
    prepared: Arc<Prepared>,
    seed_input_index: usize,
    derivative_output_indices: Box<[Option<usize>]>,
}

#[derive(Debug)]
struct PreparedDerivativeCache {
    limits: AdTransformCacheLimits,
    entries: LruCache<PreparedDerivativeCacheKey, PreparedDerivativeCacheEntry>,
    stats: CacheStats,
    jvp_stats: CacheStats,
    vjp_stats: CacheStats,
}

impl PreparedDerivativeCache {
    fn limits(&self) -> AdTransformCacheLimits {
        self.limits
    }

    fn set_limits(&mut self, limits: AdTransformCacheLimits) {
        self.limits = limits;
        self.evict_to_limits();
    }

    fn clear(&mut self) {
        let clears = self.stats.clears.saturating_add(1);
        let jvp_clears = self.jvp_stats.clears.saturating_add(1);
        let vjp_clears = self.vjp_stats.clears.saturating_add(1);
        self.entries.clear();
        self.stats = CacheStats {
            clears,
            ..CacheStats::empty()
        };
        self.jvp_stats = CacheStats {
            clears: jvp_clears,
            ..CacheStats::empty()
        };
        self.vjp_stats = CacheStats {
            clears: vjp_clears,
            ..CacheStats::empty()
        };
    }

    fn stats(&self) -> CacheStats {
        self.stats
    }

    fn jvp_stats(&self) -> CacheStats {
        self.jvp_stats
    }

    fn vjp_stats(&self) -> CacheStats {
        self.vjp_stats
    }

    fn kind_stats_mut(&mut self, kind: PreparedDerivativeKind) -> &mut CacheStats {
        match kind {
            PreparedDerivativeKind::Vjp => &mut self.vjp_stats,
            PreparedDerivativeKind::Jvp => &mut self.jvp_stats,
        }
    }

    /// Look up a prepared derivative. The 128-bit fingerprint in the key is only
    /// a pre-filter: a hit is confirmed with exact structural equality against
    /// the program the entry was built from, and a mismatch is a miss.
    fn get(
        &mut self,
        key: &PreparedDerivativeCacheKey,
        source_program: &SemanticProgram,
    ) -> Option<Arc<PreparedDerivative>> {
        let hit = self
            .entries
            .get(key)
            .filter(|entry| entry.source_program.semantic_eq(source_program))
            .map(|entry| Arc::clone(&entry.value));
        if let Some(value) = hit {
            self.stats.hits = self.stats.hits.saturating_add(1);
            let kind_stats = self.kind_stats_mut(key.kind);
            kind_stats.hits = kind_stats.hits.saturating_add(1);
            Some(value)
        } else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            let kind_stats = self.kind_stats_mut(key.kind);
            kind_stats.misses = kind_stats.misses.saturating_add(1);
            None
        }
    }

    fn insert(
        &mut self,
        key: PreparedDerivativeCacheKey,
        source_program: Arc<SemanticProgram>,
        value: Arc<PreparedDerivative>,
    ) {
        let kind = key.kind;
        let mut retained_bytes =
            prepared_derivative_cache_entry_retained_bytes(&key, value.as_ref());
        if !std::ptr::eq(source_program.as_ref(), value.execution_program.program())
            && !std::ptr::eq(source_program.as_ref(), value.program.program())
        {
            retained_bytes =
                retained_bytes.saturating_add(semantic_program_retained_bytes(&source_program));
        }
        let entry = PreparedDerivativeCacheEntry {
            source_program,
            value,
            retained_bytes,
        };
        self.stats.retained_bytes = self.stats.retained_bytes.saturating_add(retained_bytes);
        if let Some((_old_key, old_entry)) = self.entries.push(key, entry) {
            self.stats.retained_bytes = self
                .stats
                .retained_bytes
                .saturating_sub(old_entry.retained_bytes);
            let kind_stats = self.kind_stats_mut(kind);
            kind_stats.retained_bytes = kind_stats
                .retained_bytes
                .saturating_sub(old_entry.retained_bytes);
        } else {
            let kind_stats = self.kind_stats_mut(kind);
            kind_stats.entries = kind_stats.entries.saturating_add(1);
        }
        let kind_stats = self.kind_stats_mut(kind);
        kind_stats.retained_bytes = kind_stats.retained_bytes.saturating_add(retained_bytes);
        self.stats.entries = self.entries.len();
        self.evict_to_limits();
    }

    fn evict_to_limits(&mut self) {
        while self.entries.len() > self.limits.max_entries().get()
            || self
                .limits
                .max_retained_bytes()
                .is_some_and(|limit| self.stats.retained_bytes > limit.get())
        {
            let Some((key, entry)) = self.entries.pop_lru() else {
                break;
            };
            self.stats.retained_bytes = self
                .stats
                .retained_bytes
                .saturating_sub(entry.retained_bytes);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
            let kind_stats = self.kind_stats_mut(key.kind);
            kind_stats.retained_bytes = kind_stats
                .retained_bytes
                .saturating_sub(entry.retained_bytes);
            kind_stats.entries = kind_stats.entries.saturating_sub(1);
            kind_stats.evictions = kind_stats.evictions.saturating_add(1);
        }
        self.stats.entries = self.entries.len();
    }
}

impl Default for PreparedDerivativeCache {
    fn default() -> Self {
        Self {
            limits: AdTransformCacheLimits::default(),
            entries: LruCache::unbounded(),
            stats: CacheStats::empty(),
            jvp_stats: CacheStats::empty(),
            vjp_stats: CacheStats::empty(),
        }
    }
}

#[derive(Debug)]
struct PreparedDerivativeCacheEntry {
    /// Replayed source program the derivative was built from; confirms a
    /// fingerprint hit with `semantic_eq`.
    source_program: Arc<SemanticProgram>,
    value: Arc<PreparedDerivative>,
    retained_bytes: usize,
}

fn prepared_derivative_cache_entry_retained_bytes(
    key: &PreparedDerivativeCacheKey,
    value: &PreparedDerivative,
) -> usize {
    // `value.prepared` was prepared from `value.execution_program`, so
    // `value.prepared.retained_bytes()` already accounts for
    // `value.execution_program.program()`'s `SemanticProgram` once when it
    // shares the cached root's `Arc`, and charges both semantic allocations
    // when preparation hit the runtime cache via a distinct, structurally
    // equal graph—alongside `Prepared`'s own cloned `input_keys` and any
    // lazily built light program. Charge only the `CompiledGraph` shell of
    // `value.execution_program`, and charge `value.program` only when it is a
    // distinct `Arc<CompiledGraph>` (saved residuals split the execution graph
    // from the full derivative graph).
    let mut retained_bytes = size_of::<PreparedDerivativeCacheKey>()
        .saturating_add(size_of_val(key.active_inputs.as_ref()))
        .saturating_add(size_of_val(key.staged_inputs.entries()))
        .saturating_add(
            key.input_metadata
                .len()
                .saturating_mul(size_of::<ProgramValueMetadata>()),
        )
        .saturating_add(size_of::<PreparedDerivative>())
        .saturating_add(size_of_val(value.derivative_output_indices.as_ref()))
        .saturating_add(size_of_val(value.saved_input_indices.as_slice()))
        .saturating_add(value.prepared.retained_bytes())
        .saturating_add(compiled_graph_shell_retained_bytes(
            value.execution_program.as_ref(),
        ));

    if !Arc::ptr_eq(&value.program, &value.execution_program) {
        retained_bytes = retained_bytes
            .saturating_add(compiled_graph_shell_retained_bytes(value.program.as_ref()));
        if !std::ptr::eq(value.program.program(), value.execution_program.program()) {
            retained_bytes = retained_bytes
                .saturating_add(semantic_program_retained_bytes(value.program.program()));
        }
    }

    retained_bytes
}

fn compiled_graph_shell_retained_bytes(program: &CompiledGraph) -> usize {
    size_of::<CompiledGraph>()
        .saturating_add(size_of_val(program.input_keys()))
        .saturating_add(program.bindings().len().saturating_mul(size_of::<usize>()))
}

fn semantic_program_retained_bytes(program: &SemanticProgram) -> usize {
    size_of::<SemanticProgram>()
        .saturating_add(size_of_val(program.inputs()))
        .saturating_add(size_of_val(program.outputs()))
        .saturating_add(
            program
                .operations()
                .len()
                .saturating_mul(size_of::<usize>()),
        )
        .saturating_add(
            program
                .shape_guards()
                .len()
                .saturating_mul(size_of::<usize>()),
        )
}

fn semantic_eager_vjp_many(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    output: &EagerTensor,
    wrts: &[&EagerTensor],
    cotangent: &EagerTensor,
) -> Result<Vec<Option<EagerTensor>>> {
    if wrts.is_empty() {
        return Ok(Vec::new());
    }
    let Some(output_semantic) = output.semantic.as_ref() else {
        return Ok(vec![None; wrts.len()]);
    };
    let saved = output
        .trace
        .as_ref()
        .map(EagerTrace::collect)
        .unwrap_or_default();
    // One replay for this backward pass. Residual roots keep the semantic
    // producers available to differentiation; only the execution-only
    // derivative replaces their numerical values.
    let mut roots = Vec::with_capacity(1 + saved.len());
    roots.push(output_semantic.clone());
    roots.extend(saved.iter().map(|value| value.semantic.clone()));
    let source = replay(&roots)?;
    #[cfg(test)]
    ctx.semantic_replays.fetch_add(1, Ordering::Relaxed);
    if source.outputs().len() != roots.len()
        || source.leaf_data().len() != source.frozen().program.inputs().len()
    {
        return Err(Error::Internal(
            "semantic eager VJP source has inconsistent inputs or outputs".into(),
        ));
    }
    let wrt_input_indices = wrts
        .iter()
        .map(|wrt| {
            wrt.semantic
                .as_ref()
                .and_then(|semantic| source.input_index_of(semantic))
        })
        .collect::<Vec<_>>();
    let mut active_inputs = vec![false; source.leaves().len()];
    for &index in wrt_input_indices.iter().flatten() {
        active_inputs[index] = true;
    }
    if !active_inputs.iter().any(|&active| active) {
        return Ok(vec![None; wrts.len()]);
    }

    // One transform and execution for the complete active set shares primal
    // work and cotangents between leaves instead of replaying them per target.
    // S2: check prepared-derivative cache before AD transform + compile_frozen.
    let mut compiler = GraphCompiler::new();
    let target = ctx.ensure_engine(engine)?;
    let cotangent_tensor = Arc::new(RetainedValue::from_tensor(
        cotangent.duplicate_value_in_session(&mut *engine)?,
    ));
    let cotangent_read = cotangent_tensor.tensor_read().map_err(|error| {
        Error::runtime_state_source("semantic_eager_vjp", ErrorPhase::Execution, error)
    })?;
    // Residuals, primal bindings and the seed are bound on the caller's engine,
    // borrowed when they already have the layout and placement it needs. They
    // are staged in that order, before the lookup, so the key describes exactly
    // what `prepare` sees, copies included.
    let mut staged = StagedInputs::new(
        "semantic eager VJP",
        saved.len() + source.leaf_data().len() + 1,
        engine.target().allocation_domain(),
    );
    (|| -> Result<()> {
        let session: &mut dyn Engine = &mut *engine;
        for (index, value) in saved.iter().enumerate() {
            staged.stage(session, index, "residual", value.value.tensor_read()?)?;
        }
        for (index, data) in (saved.len()..).zip(source.leaf_data()) {
            let read = data.tensor_read().map_err(|error| {
                Error::runtime_state_source("semantic_eager_vjp", ErrorPhase::Execution, error)
            })?;
            staged.stage(session, index, "primal input", read)?;
        }
        let index = saved.len() + source.leaf_data().len();
        staged.stage(session, index, "seed input", cotangent_read)
    })()?;
    let staged_reads = staged.reads()?;
    let cache_key = PreparedDerivativeCacheKey {
        kind: PreparedDerivativeKind::Vjp,
        target: target.clone(),
        semantic_fingerprint: source.frozen().program.semantic_fingerprint(),
        runtime_epoch: ctx.runtime.epoch().map_err(|source| {
            Error::runtime_state_source("semantic_eager_vjp", ErrorPhase::Execution, source)
        })?,
        active_inputs: active_inputs.clone().into_boxed_slice(),
        input_metadata: source.frozen().input_metadata_with_bound_shapes(),
        staged_inputs: staged_input_signature(&staged_reads)?,
    };
    let prepared = {
        ctx.lock_prepared_derivative_cache()?
            .get(&cache_key, &source.frozen().program)
    };
    let (
        seed_input_index,
        derivative_output_indices,
        derivative_program,
        execution_program,
        saved_input_indices,
        prepared_runtime,
    ) = if let Some(prepared) = prepared {
        (
            prepared.seed_input_index,
            prepared.derivative_output_indices.clone(),
            Arc::clone(&prepared.program),
            Arc::clone(&prepared.execution_program),
            prepared.saved_input_indices.clone(),
            Some(Arc::clone(&prepared.prepared)),
        )
    } else {
        let mut active_outputs = vec![false; source.outputs().len()];
        active_outputs[0] = true;
        let derivative = ctx
            .ad_transform_cache
            .vjp_program(
                &ctx.semantic_extension_rules,
                source.frozen(),
                &active_inputs,
                &active_outputs,
            )
            .map_err(|source| {
                Error::runtime_state_source("semantic_eager_vjp", ErrorPhase::GraphBuild, source)
            })?;
        let seed_input_index = derivative
            .derivative_input_indices()
            .first()
            .copied()
            .flatten();
        let Some(seed_input_index) = seed_input_index else {
            return Ok(vec![None; wrts.len()]);
        };
        let derivative_output_indices = derivative
            .derivative_output_indices()
            .to_vec()
            .into_boxed_slice();
        let program = Arc::new(compiler.compile_frozen_program(derivative.frozen())?);
        let (execution_program, saved_input_indices) = if saved.is_empty() {
            (Arc::clone(&program), Vec::new())
        } else {
            let (execution, indices) = crate::semantic_transform::semantic_vjp_with_saved_outputs(
                source.frozen(),
                &active_inputs,
                &active_outputs,
                &ctx.semantic_extension_rules,
                &(1..source.outputs().len()).collect::<Vec<_>>(),
            )
            .map_err(|source| {
                Error::runtime_state_source("semantic_eager_vjp", ErrorPhase::GraphBuild, source)
            })?;
            (
                Arc::new(compiler.compile_frozen_program(execution.frozen())?),
                indices,
            )
        };
        (
            seed_input_index,
            derivative_output_indices,
            program,
            execution_program,
            saved_input_indices,
            None,
        )
    };

    let input_reads = reads_in_program_order(
        "semantic eager VJP",
        execution_program.input_count(),
        saved_input_indices
            .iter()
            .copied()
            .chain(0..source.leaf_data().len())
            .chain(std::iter::once(seed_input_index)),
        &staged_reads,
    )?;
    let cache_hit = prepared_runtime.is_some();
    let prepared_runtime = if let Some(prepared_runtime) = prepared_runtime {
        prepared_runtime
    } else {
        Arc::new(ctx.runtime.prepare(
            &execution_program,
            &input_reads,
            std::slice::from_ref(&target),
        )?)
    };
    let mut outputs = run_prepared_on(&ctx.runtime, engine, &prepared_runtime, &input_reads)?
        .into_iter()
        .map(Some)
        .collect::<Vec<_>>();
    if !cache_hit {
        let entry = Arc::new(PreparedDerivative {
            program: Arc::clone(&derivative_program),
            execution_program: Arc::clone(&execution_program),
            saved_input_indices: saved_input_indices.clone(),
            prepared: Arc::clone(&prepared_runtime),
            seed_input_index,
            derivative_output_indices: derivative_output_indices.clone(),
        });
        ctx.lock_prepared_derivative_cache()?.insert(
            cache_key,
            Arc::clone(&source.frozen().program),
            entry,
        );
    }
    let record = eager_grad_recording_enabled();
    let cotangent_semantic = record.then(|| {
        SemanticValue::leaf(
            next_input_key(),
            cotangent_tensor.dtype(),
            cotangent_tensor.shape().len(),
            Arc::clone(&cotangent_tensor),
        )
    });
    let derivative_frozen = record.then(|| Arc::new(derivative_program.frozen_program().clone()));

    #[cfg(test)]
    EAGER_SEMANTIC_VJP_EXECUTIONS.fetch_add(1, Ordering::Relaxed);

    wrts.iter()
        .zip(wrt_input_indices)
        .map(|(_wrt, input_index)| {
            let Some(derivative_output_index) = input_index
                .and_then(|index| derivative_output_indices.get(index).copied().flatten())
            else {
                return Ok(None);
            };
            let result = outputs
                .get_mut(derivative_output_index)
                .and_then(Option::take)
                .ok_or_else(|| {
                    Error::Internal(format!(
                "semantic eager VJP derivative output {derivative_output_index} unavailable"
            ))
                })?;
            if !record {
                return Ok(Some(EagerTensor::new_result(
                    Arc::clone(ctx),
                    eager_val_key(),
                    result,
                    false,
                    None,
                )?));
            }
            let semantic = derivative_semantic(
                derivative_frozen
                    .as_ref()
                    .expect("recorded VJP built derivative_frozen"),
                &source,
                &[(
                    seed_input_index,
                    cotangent_semantic
                        .as_ref()
                        .expect("recorded VJP built cotangent_semantic")
                        .clone(),
                )],
                derivative_output_index,
                output.trace.clone(),
                "semantic_eager_vjp",
            )?;
            Ok(Some(EagerTensor::new_result_with_semantic(
                Arc::clone(ctx),
                eager_val_key(),
                result,
                true,
                output.trace.clone(),
                Some(semantic),
            )?))
        })
        .collect()
}

fn semantic_eager_jvp_optional(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    output: &EagerTensor,
    wrt: &EagerTensor,
    tangent: &EagerTensor,
) -> Result<Option<EagerTensor>> {
    let (Some(output_semantic), Some(wrt_semantic)) =
        (output.semantic.as_ref(), wrt.semantic.as_ref())
    else {
        return Ok(None);
    };
    if !wrt_semantic.is_leaf() {
        return Ok(None);
    }

    // Without grad recording the result is a plain value, so the per-variant
    // optimized forward walk applies (tenferro-rs#2786). With recording on,
    // each variant's derived semantic ops execute and record as ordinary eager
    // nodes so higher-order forward/reverse passes reuse the per-variant path
    // (tenferro-rs#3235). Uncovered cases fall back to the whole-journal path.
    if !eager_grad_recording_enabled() {
        match variants::jvp_by_variants(ctx, engine, output, wrt, tangent)? {
            variants::VariantResult::Value(tensor) => {
                return Ok(Some(EagerTensor::new_result(
                    Arc::clone(ctx),
                    eager_val_key(),
                    tensor,
                    false,
                    None,
                )?));
            }
            variants::VariantResult::Inactive => return Ok(None),
            variants::VariantResult::Unsupported => {}
        }
    } else {
        match variants::jvp_recorded_by_variants(ctx, engine, output, wrt, tangent)? {
            variants::VariantResult::Value(tensor) => return Ok(Some(tensor)),
            variants::VariantResult::Inactive => return Ok(None),
            variants::VariantResult::Unsupported => {}
        }
    }

    semantic_eager_jvp_whole_journal(ctx, engine, output_semantic, wrt_semantic, tangent)
}

fn semantic_eager_jvp_whole_journal(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    output_semantic: &SemanticValue,
    wrt_semantic: &SemanticValue,
    tangent: &EagerTensor,
) -> Result<Option<EagerTensor>> {
    // One replay for this forward-mode pass; it also answers whether `wrt` is an
    // input of the output's program.
    let source = replay(std::slice::from_ref(output_semantic))?;
    #[cfg(test)]
    ctx.semantic_replays.fetch_add(1, Ordering::Relaxed);
    if source.outputs().len() != 1
        || source.leaf_data().len() != source.frozen().program.inputs().len()
    {
        return Err(Error::Internal(
            "semantic eager JVP source has inconsistent inputs or outputs".into(),
        ));
    }
    let Some(wrt_input_index) = source.input_index_of(wrt_semantic) else {
        return Ok(None);
    };

    let mut active_inputs = vec![false; source.leaves().len()];
    if let Some(active) = active_inputs.get_mut(wrt_input_index) {
        *active = true;
    } else {
        return Err(Error::Internal(
            "semantic eager JVP input index is outside the source inputs".into(),
        ));
    }
    let target = ctx.ensure_engine(engine)?;
    let tangent_tensor = Arc::new(RetainedValue::from_tensor(
        tangent.duplicate_value_in_session(&mut *engine)?,
    ));
    let tangent_read = tangent_tensor.tensor_read().map_err(|error| {
        Error::runtime_state_source("semantic_eager_jvp", ErrorPhase::Execution, error)
    })?;
    // Primal bindings and the seed are bound on the caller's engine, borrowed
    // when they already have the layout and placement it needs. They are staged
    // before the lookup, so the key describes exactly what `prepare` sees.
    let mut staged = StagedInputs::new(
        "semantic eager JVP",
        source.leaf_data().len() + 1,
        engine.target().allocation_domain(),
    );
    (|| -> Result<()> {
        let session: &mut dyn Engine = &mut *engine;
        for (index, data) in source.leaf_data().iter().enumerate() {
            let read = data.tensor_read().map_err(|error| {
                Error::runtime_state_source("semantic_eager_jvp", ErrorPhase::Execution, error)
            })?;
            staged.stage(session, index, "primal input", read)?;
        }
        staged.stage(
            session,
            source.leaf_data().len(),
            "seed input",
            tangent_read,
        )
    })()?;
    let staged_reads = staged.reads()?;
    let cache_key = PreparedDerivativeCacheKey {
        kind: PreparedDerivativeKind::Jvp,
        target: target.clone(),
        semantic_fingerprint: source.frozen().program.semantic_fingerprint(),
        runtime_epoch: ctx.runtime.epoch().map_err(|source| {
            Error::runtime_state_source("semantic_eager_jvp", ErrorPhase::Execution, source)
        })?,
        active_inputs: active_inputs.clone().into_boxed_slice(),
        input_metadata: source.frozen().input_metadata_with_bound_shapes(),
        staged_inputs: staged_input_signature(&staged_reads)?,
    };
    let prepared = {
        ctx.lock_prepared_derivative_cache()?
            .get(&cache_key, &source.frozen().program)
    };
    let (seed_input_index, derivative_output_indices, derivative_program, prepared_runtime) =
        if let Some(prepared) = prepared {
            (
                prepared.seed_input_index,
                prepared.derivative_output_indices.clone(),
                Arc::clone(&prepared.program),
                Some(Arc::clone(&prepared.prepared)),
            )
        } else {
            let derivative = ctx
                .ad_transform_cache
                .jvp_program(
                    &ctx.semantic_extension_rules,
                    source.frozen(),
                    &active_inputs,
                )
                .map_err(|source| {
                    Error::runtime_state_source(
                        "semantic_eager_jvp",
                        ErrorPhase::GraphBuild,
                        source,
                    )
                })?;
            // derivative_input_indices maps source input → derivative seed input.
            let Some(seed_input_index) = derivative
                .derivative_input_indices()
                .get(wrt_input_index)
                .copied()
                .flatten()
            else {
                return Ok(None);
            };
            let derivative_output_indices = derivative
                .derivative_output_indices()
                .to_vec()
                .into_boxed_slice();
            let mut compiler = GraphCompiler::new();
            let derivative_program =
                Arc::new(compiler.compile_frozen_program(derivative.frozen())?);
            (
                seed_input_index,
                derivative_output_indices,
                derivative_program,
                None,
            )
        };
    // derivative_output_indices maps source output → derivative output.
    // There is always exactly one source output (guarded above).
    let Some(derivative_output_index) = derivative_output_indices.first().copied().flatten() else {
        return Ok(None);
    };

    let input_reads = reads_in_program_order(
        "semantic eager JVP",
        derivative_program.input_count(),
        (0..source.leaf_data().len()).chain(std::iter::once(seed_input_index)),
        &staged_reads,
    )?;
    let cache_hit = prepared_runtime.is_some();
    let prepared_runtime = if let Some(prepared_runtime) = prepared_runtime {
        prepared_runtime
    } else {
        Arc::new(ctx.runtime.prepare(
            &derivative_program,
            &input_reads,
            std::slice::from_ref(&target),
        )?)
    };
    let outputs = run_prepared_on(&ctx.runtime, engine, &prepared_runtime, &input_reads)?;
    // Inserted after execution so `Prepared::retained_bytes` includes what the
    // first run built, as the VJP path does.
    if !cache_hit {
        let entry = Arc::new(PreparedDerivative {
            program: Arc::clone(&derivative_program),
            execution_program: Arc::clone(&derivative_program),
            saved_input_indices: Vec::new(),
            prepared: Arc::clone(&prepared_runtime),
            seed_input_index,
            derivative_output_indices: derivative_output_indices.clone(),
        });
        ctx.lock_prepared_derivative_cache()?.insert(
            cache_key,
            Arc::clone(&source.frozen().program),
            entry,
        );
    }
    let output_count = outputs.len();
    let Some(result) = outputs.into_iter().nth(derivative_output_index) else {
        return Err(Error::Internal(format!(
            "semantic eager JVP derivative output index {derivative_output_index} is outside {} outputs",
            output_count
        )));
    };
    // With recording on, the whole recorded derivative program still runs and
    // is recorded as one semantic value (the deliberate deviation from #2786,
    // kept for tenferro-rs#3230): only its lookup, compile and prepare are
    // cached here.
    if !eager_grad_recording_enabled() {
        return Ok(Some(EagerTensor::new_result(
            Arc::clone(ctx),
            eager_val_key(),
            result,
            false,
            None,
        )?));
    }
    let tangent_semantic = SemanticValue::leaf(
        next_input_key(),
        tangent_tensor.dtype(),
        tangent_tensor.shape().len(),
        Arc::clone(&tangent_tensor),
    );
    let derivative_frozen = Arc::new(derivative_program.frozen_program().clone());
    let semantic = derivative_semantic(
        &derivative_frozen,
        &source,
        &[(seed_input_index, tangent_semantic)],
        derivative_output_index,
        None,
        "semantic_eager_jvp",
    )?;

    Ok(Some(EagerTensor::new_result_with_semantic(
        Arc::clone(ctx),
        eager_val_key(),
        result,
        true,
        None,
        Some(semantic),
    )?))
}

/// Record a derivative value over a frozen derivative program.
///
/// The derivative program's inputs are the source program's inputs followed by
/// the seed inputs the transform introduced, so the recorded edges are the
/// replayed leaves plus the seed values.
fn derivative_semantic(
    derivative_frozen: &Arc<tenferro_runtime::program::FrozenProgram>,
    source: &crate::eager::semantic::ReplayedProgram,
    seeds: &[(usize, SemanticValue)],
    derivative_output_index: usize,
    primal_trace: Option<EagerTrace>,
    transform: &'static str,
) -> Result<SemanticValue> {
    let input_count = derivative_frozen.program.inputs().len();
    let source_input_count = source.leaves().len();
    let mut inputs: Vec<Option<SemanticValue>> = vec![None; input_count];
    for (index, leaf) in source.leaves().iter().enumerate() {
        if let Some(slot) = inputs.get_mut(index) {
            *slot = Some(leaf.clone());
        }
    }
    for (seed_input_index, seed) in seeds {
        if *seed_input_index < source_input_count {
            return Err(Error::Internal(format!(
                "{transform} derivative seed input {seed_input_index} overlaps the {source_input_count} source inputs"
            )));
        }
        let Some(slot) = inputs.get_mut(*seed_input_index) else {
            return Err(Error::Internal(format!(
                "{transform} derivative seed input {seed_input_index} is outside {input_count} inputs"
            )));
        };
        *slot = Some(seed.clone());
    }
    let inputs = inputs
        .into_iter()
        .enumerate()
        .map(|(index, value)| {
            value.ok_or_else(|| {
                Error::Internal(format!(
                    "{transform} derivative input {index} has no recorded semantic edge"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if derivative_output_index >= derivative_frozen.program.outputs().len() {
        return Err(Error::Internal(format!(
            "{transform} derivative output index {derivative_output_index} is outside {} outputs",
            derivative_frozen.program.outputs().len()
        )));
    }
    Ok(SemanticValue::program(
        Arc::clone(derivative_frozen),
        derivative_output_index,
        inputs.into_boxed_slice(),
        primal_trace,
    ))
}

/// Whether `read` can be bound to a program on an engine with `engine_domain`
/// as it is.
///
/// A compact column-major preset-dtype read is exactly what the engine's
/// contiguous copy would produce, so it is borrowed instead of copied. On a
/// host engine (`engine_domain == None`) that is a host-resident,
/// backend-family-free read (tenferro-rs#2774). On a device engine
/// (`Some(domain)`) it is any compact read whose storage belongs to that
/// engine's allocation domain, including a foreign borrowed allocation or a
/// compact view of one (tenferro-rs#2815 phase 0). Everything else keeps the
/// engine path, which validates and materializes it.
fn read_is_engine_ready(read: &TensorRead<'_>, engine_domain: Option<AllocationDomainId>) -> bool {
    if !matches!(read.is_col_major_contiguous(), Ok(true))
        || matches!(read.dtype(), DType::External(_))
    {
        return false;
    }
    match engine_domain {
        None => {
            read.backend_family().is_none()
                && matches!(
                    read.placement().memory_kind,
                    MemoryKind::PinnedHost | MemoryKind::UnpinnedHost
                )
        }
        Some(domain) => read.allocation_domain() == Some(domain),
    }
}

/// Program inputs of a whole-journal derivative run.
///
/// Each input is borrowed from its retained value when that value is already
/// what the engine would make of it ([`read_is_engine_ready`]), and is a
/// contiguous copy on the engine otherwise. Leaves, residuals and the seed were
/// all copied before tenferro-rs#2774.
struct StagedInputs<'v> {
    label: &'static str,
    borrowed: Vec<Option<TensorRead<'v>>>,
    owned: Vec<Option<Tensor>>,
    engine_domain: Option<AllocationDomainId>,
}

impl<'v> StagedInputs<'v> {
    fn new(label: &'static str, count: usize, engine_domain: Option<AllocationDomainId>) -> Self {
        Self {
            label,
            borrowed: (0..count).map(|_| None).collect(),
            owned: (0..count).map(|_| None).collect(),
            engine_domain,
        }
    }

    /// Bind program input `index` to `read`, borrowing it when possible.
    fn stage(
        &mut self,
        session: &mut dyn Engine,
        index: usize,
        what: &str,
        read: TensorRead<'v>,
    ) -> Result<()> {
        let count = self.owned.len();
        if index >= count {
            return Err(Error::Internal(format!(
                "{} {what} index {index} is outside {count} inputs",
                self.label
            )));
        }
        if read_is_engine_ready(&read, self.engine_domain) {
            self.borrowed[index] = Some(read);
            self.owned[index] = None;
        } else {
            self.owned[index] = Some(
                crate::eager_materialization::to_contiguous_read(session, read)
                    .map_err(Error::from)?,
            );
            self.borrowed[index] = None;
        }
        Ok(())
    }

    /// The reads of every input, in program order.
    fn reads(&self) -> Result<Vec<TensorRead<'_>>> {
        self.borrowed
            .iter()
            .zip(&self.owned)
            .enumerate()
            .map(|(index, (borrowed, owned))| match (borrowed, owned) {
                (Some(read), _) => Ok(read.clone()),
                (None, Some(tensor)) => Ok(TensorRead::from_tensor(tensor)),
                (None, None) => Err(Error::Internal(format!(
                    "{} derivative input {index} was not populated",
                    self.label
                ))),
            })
            .collect()
    }
}

/// The cache-key signature of staged derivative inputs.
fn staged_input_signature(reads: &[TensorRead<'_>]) -> Result<InputSignature> {
    InputSignature::from_reads(reads).map_err(|source| {
        Error::runtime_state_source("semantic eager derivative", ErrorPhase::Execution, source)
    })
}

/// Arrange staged reads, listed in binding order, into program input order.
/// `indices` names each read's program input; a later read replaces an earlier
/// one bound to the same input.
fn reads_in_program_order<'r>(
    label: &str,
    count: usize,
    indices: impl Iterator<Item = usize>,
    reads: &[TensorRead<'r>],
) -> Result<Vec<TensorRead<'r>>> {
    let mut ordered: Vec<Option<TensorRead<'r>>> = vec![None; count];
    for (index, read) in indices.zip(reads) {
        let slot = ordered.get_mut(index).ok_or_else(|| {
            Error::Internal(format!(
                "{label} input index {index} is outside {count} inputs"
            ))
        })?;
        *slot = Some(read.clone());
    }
    ordered
        .into_iter()
        .enumerate()
        .map(|(index, read)| {
            read.ok_or_else(|| {
                Error::Internal(format!(
                    "{label} derivative input {index} was not populated"
                ))
            })
        })
        .collect()
}

/// The cotangent a backward pass starts from.
///
/// One value per `backward` call, moved once: the size difference between the
/// variants costs nothing worth a box.
#[allow(clippy::large_enum_variant)]
enum BackwardSeed<'a> {
    /// The all-ones seed of a scalar output, made on the engine.
    Unit(Tensor),
    /// A caller-given cotangent, already checked against the output.
    Given(&'a EagerTensor),
}

fn validate_seed_tensor(op: &'static str, primal: &EagerTensor, seed: &EagerTensor) -> Result<()> {
    if primal.dtype() != seed.dtype() {
        return Err(
            tenferro_tensor::Error::dtype_mismatch(op, primal.dtype(), seed.dtype()).into(),
        );
    }
    if primal.shape() != seed.shape() {
        return Err(
            tenferro_tensor::Error::shape_mismatch(op, primal.shape(), seed.shape()).into(),
        );
    }
    Ok(())
}

/// Sole owner of the storage of an inline host tensor until promotion.
///
/// The inline shadow holds the metadata and a non-owning host pointer for
/// reads; this enum holds the actual [`HostBuffer`] owner, so promotion moves
/// the single owner into the retained container without copying any header or
/// leaving a second owning copy behind.
enum InlineOwner {
    F32(HostBuffer<f32>),
    F64(HostBuffer<f64>),
    I32(HostBuffer<i32>),
    I64(HostBuffer<i64>),
    Bool(HostBuffer<bool>),
    C32(HostBuffer<tenferro_tensor::Complex32>),
    C64(HostBuffer<tenferro_tensor::Complex64>),
}

impl InlineOwner {
    fn into_tensor(self, shadow: &Tensor) -> Tensor {
        macro_rules! rebuild {
            ($ty:ty, $buffer:expr) => {{
                let shape = tenferro_tensor::shape_vec(shadow.shape());
                let placement = shadow.placement().clone();
                let typed = TypedTensor::<$ty>::from_buffer_col_major(
                    shape,
                    StorageBuffer::Host($buffer),
                    placement,
                )
                .unwrap_or_else(|err| unreachable!("validated inline owner: {err}"));
                Tensor::from_typed(typed)
            }};
        }
        match self {
            Self::F32(buffer) => rebuild!(f32, buffer),
            Self::F64(buffer) => rebuild!(f64, buffer),
            Self::I32(buffer) => rebuild!(i32, buffer),
            Self::I64(buffer) => rebuild!(i64, buffer),
            Self::Bool(buffer) => rebuild!(bool, buffer),
            Self::C32(buffer) => rebuild!(tenferro_tensor::Complex32, buffer),
            Self::C64(buffer) => rebuild!(tenferro_tensor::Complex64, buffer),
        }
    }
}

/// An untracked tensor stored inline until it first needs a shared retained
/// container.
///
/// The inline representation has two parts:
///
/// * `shadow` is an immutable, non-owning host tensor header over the same
///   allocation. Reads and outstanding borrows (`TensorRead`, `TensorView`,
///   `shape`) point at this stable header, so they stay valid across promotion
///   without moving any `Box` or `Unique` owner out from under them.
/// * `owner` is the sole owning [`HostBuffer`]. Promotion takes it out and
///   moves it into the retained container; the shadow's release action is a
///   no-op and never frees the allocation. Once promotion starts the owner slot
///   is already empty, so an unwind while building the retained container drops
///   the moved tensor once and `InlineTensor::drop` cannot drop it again.
struct InlineTensor {
    shadow: Tensor,
    owner: Mutex<Option<InlineOwner>>,
    promoted: OnceLock<Arc<AdValueRecord>>,
}

impl InlineTensor {
    /// Store `tensor` inline when its representation is a preset host tensor of
    /// inline rank; otherwise return it unchanged for [`EagerValue::Direct`].
    // The unchanged tensor is the ownership-preserving fallback carrier.
    #[allow(clippy::result_large_err)]
    fn try_new(tensor: Tensor) -> std::result::Result<Self, Tensor> {
        if tensor.external_payload().is_some()
            || tensor.is_backend_buffer()
            || tensor.shape().len() > INLINE_RANK
        {
            return Err(tensor);
        }
        macro_rules! inline {
            ($ty:ty, $variant:ident) => {{
                let typed = match tensor.into_typed::<$ty>() {
                    Ok(typed) => typed,
                    Err(failure) => return Err(failure.into_owner()),
                };
                let (buffer, layout, placement) = match typed.into_parts() {
                    Ok((StorageBuffer::Host(buffer), layout, placement)) => {
                        (buffer, layout, placement)
                    }
                    Ok((StorageBuffer::Backend(buffer), layout, placement)) => {
                        let rebuilt = TypedTensor::<$ty>::from_buffer_col_major(
                            tenferro_tensor::shape_vec(layout.shape()),
                            StorageBuffer::Backend(buffer),
                            placement,
                        )
                        .unwrap_or_else(|err| unreachable!("validated host tensor: {err}"));
                        return Err(Tensor::from_typed(rebuilt));
                    }
                    Err(failure) => {
                        let typed = failure.into_owner();
                        return Err(Tensor::from_typed(typed));
                    }
                };
                let data = buffer.as_slice();
                let pointer = data.as_ptr().cast_mut();
                let len = data.len();
                // SAFETY: the shadow never owns or releases the allocation; the
                // release action is a zero-sized no-op. `owner` keeps the real
                // buffer alive until promotion transfers it to the retained
                // container, which then keeps the allocation alive for the
                // shadow's lifetime.
                let shadow_buffer = match unsafe { HostBuffer::from_foreign(pointer, len, || {}) } {
                    Ok(buffer) => buffer,
                    Err((_, release)) => {
                        let _ = release;
                        let rebuilt = TypedTensor::<$ty>::from_buffer_col_major(
                            tenferro_tensor::shape_vec(layout.shape()),
                            StorageBuffer::Host(buffer),
                            placement,
                        )
                        .unwrap_or_else(|err| unreachable!("validated host tensor: {err}"));
                        return Err(Tensor::from_typed(rebuilt));
                    }
                };
                let shadow = TypedTensor::<$ty>::from_buffer_col_major(
                    tenferro_tensor::shape_vec(layout.shape()),
                    StorageBuffer::Host(shadow_buffer),
                    placement,
                )
                .unwrap_or_else(|err| unreachable!("validated inline shadow: {err}"));
                return Ok(Self {
                    shadow: Tensor::from_typed(shadow),
                    owner: Mutex::new(Some(InlineOwner::$variant(buffer))),
                    promoted: OnceLock::new(),
                });
            }};
        }
        match tensor.dtype() {
            DType::F32 => inline!(f32, F32),
            DType::F64 => inline!(f64, F64),
            DType::I32 => inline!(i32, I32),
            DType::I64 => inline!(i64, I64),
            DType::Bool => inline!(bool, Bool),
            DType::C32 => inline!(tenferro_tensor::Complex32, C32),
            DType::C64 => inline!(tenferro_tensor::Complex64, C64),
            _ => Err(tensor),
        }
    }

    #[cfg(test)]
    fn is_promoted(&self) -> bool {
        self.promoted.get().is_some()
    }

    fn promote(&self) -> &Arc<AdValueRecord> {
        self.promoted.get_or_init(|| {
            // The owner is taken before any potentially unwinding step. The
            // shadow never owns the allocation, so an unwind while building the
            // retained container drops the moved owner exactly once and leaves
            // nothing for a later read or drop to touch. A retry after such an
            // unwind finds the slot empty and panics without reading freed
            // memory.
            let owner = self
                .owner
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
                .expect("InlineTensor owner present before promotion");
            let tensor = owner.into_tensor(&self.shadow);
            Arc::new(RetainedValue::from_tensor(tensor))
        })
    }

    fn into_inner(self) -> std::result::Result<Tensor, Arc<AdValueRecord>> {
        let Self {
            shadow,
            owner,
            promoted,
        } = self;
        match promoted.into_inner() {
            Some(promoted) => Err(promoted),
            None => {
                let owner = owner
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take()
                    .expect("InlineTensor owner present before extraction");
                Ok(owner.into_tensor(&shadow))
            }
        }
    }

    fn tensor_read(&self) -> Result<TensorRead<'_>> {
        if let Some(promoted) = self.promoted.get() {
            return promoted.tensor_read();
        }
        Ok(TensorRead::from_tensor(&self.shadow))
    }

    fn tensor_view(&self) -> Result<TensorView<'_>> {
        if let Some(promoted) = self.promoted.get() {
            return promoted.tensor_view();
        }
        TensorRead::from_tensor(&self.shadow)
            .tensor_view()
            .ok_or_else(|| {
                Error::runtime_state(
                    "RetainedValue::tensor_view",
                    ErrorPhase::Execution,
                    "a retained caller-owned payload has no preset scalar view",
                )
            })
    }

    fn dtype(&self) -> DType {
        if let Some(promoted) = self.promoted.get() {
            return promoted.dtype();
        }
        self.shadow.dtype()
    }

    fn shape(&self) -> &[usize] {
        if let Some(promoted) = self.promoted.get() {
            return promoted.shape();
        }
        self.shadow.shape()
    }
}

/// Retained value backing an [`EagerTensor`].
///
/// Untracked op results keep their tensor inline in `Inline` and promote to a
/// shared `RetainedValue` only when a clone, structural view, or trace capture
/// needs a container (tenferro-rs#3451), so the untracked hot path allocates no
/// `Arc<RetentionContainer>` and moves no tensor into one. Tracked values,
/// leaves, and detached handles share an `Arc<AdValueRecord>` with the semantic
/// graph and residuals.
// `Inline` stores an untracked tensor whole so the hot path allocates no
// retained container; boxing it would put an allocation back on that path.
#[allow(clippy::large_enum_variant)]
enum EagerValue {
    Inline(InlineTensor),
    Direct(AdValueRecord),
    Shared(Arc<AdValueRecord>),
}

impl Clone for EagerValue {
    fn clone(&self) -> Self {
        match self {
            Self::Inline(value) => Self::Shared(Arc::clone(value.promote())),
            Self::Direct(value) => Self::Direct(value.clone()),
            Self::Shared(value) => Self::Shared(Arc::clone(value)),
        }
    }
}

impl EagerValue {
    fn as_retained(&self) -> &AdValueRecord {
        match self {
            Self::Inline(value) => value.promote(),
            Self::Direct(value) => value,
            Self::Shared(value) => value,
        }
    }

    fn to_arc(&self) -> Arc<AdValueRecord> {
        match self {
            Self::Inline(value) => Arc::clone(value.promote()),
            Self::Direct(value) => Arc::new(value.clone()),
            Self::Shared(value) => Arc::clone(value),
        }
    }

    fn tensor_read(&self) -> Result<TensorRead<'_>> {
        match self {
            Self::Inline(value) => value.tensor_read(),
            Self::Direct(value) => value.tensor_read(),
            Self::Shared(value) => value.tensor_read(),
        }
    }

    fn tensor_view(&self) -> Result<TensorView<'_>> {
        match self {
            Self::Inline(value) => value.tensor_view(),
            Self::Direct(value) => value.tensor_view(),
            Self::Shared(value) => value.tensor_view(),
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Self::Inline(value) => value.dtype(),
            Self::Direct(value) => value.dtype(),
            Self::Shared(value) => value.dtype(),
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Inline(value) => value.shape(),
            Self::Direct(value) => value.shape(),
            Self::Shared(value) => value.shape(),
        }
    }
}

/// Eager tensor with reverse-mode autodiff over concrete tensor values.
///
/// This executes each primitive immediately and records a lightweight reverse
/// DAG for `EagerSession::backward`. Gradients accumulate across repeated `EagerSession::backward`
/// calls until they are cleared explicitly.
///
/// # Examples
///
/// ```
/// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
///
/// let ctx = EagerRuntime::new()?;
/// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap())?;
/// for _ in 0..2 {
///     let loss = x.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
///         let squared = s.mul(&x, &x)?;
///         s.reduce_sum(&squared, Some(&[0]))
///     })?;
///     loss.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.backward(&loss))?;
/// }
///
/// assert_eq!(x.grad()?.unwrap().as_slice::<f64>().unwrap(), &[4.0, 8.0, 12.0]);
/// x.clear_grad()?;
///
/// assert!(x.grad().unwrap().is_none());
/// # Ok::<(), tenferro_ad::Error>(())
/// ```
#[derive(Clone)]
pub struct EagerTensor {
    pub(crate) key: ValueKey<StdTensorOp>,
    pub(crate) trace: Option<EagerTrace>,
    pub(crate) semantic: Option<SemanticValue>,
    pub(crate) requires_grad: bool,
    grad_slot: Option<GradSlot>,
    pub(crate) ctx: Arc<EagerRuntime>,
    value: EagerValue,
    _record: Option<Arc<EagerTensorRecord>>,
}

impl EagerTensor {
    /// Borrow this value's retained container record.
    ///
    /// Structural ops build a new layout over this record instead of copying
    /// the payload (tenferro-rs#2779 item 2).
    pub(crate) fn retained_record(&self) -> &AdValueRecord {
        self.value.as_retained()
    }

    /// Share this value's retained container record.
    pub(crate) fn retained_record_arc(&self) -> Arc<AdValueRecord> {
        self.value.to_arc()
    }
}

pub(crate) struct EagerTensorRecord {
    value: Arc<AdValueRecord>,
    key: ValueKey<StdTensorOp>,
    trace: Option<EagerTrace>,
    semantic: Option<SemanticValue>,
    requires_grad: bool,
    grad_slot: Option<GradSlot>,
    ctx: Arc<EagerRuntime>,
}

enum StashedSemantic {
    Leaf(semantic::LeafParts),
    Node {
        node: Box<semantic::SemanticNode>,
        output_idx: u8,
        concrete: bool,
        trace_shares_semantic: bool,
        saved_backup: Option<Vec<(semantic::SavedTarget, Option<RetainedValue>)>>,
    },
}

struct EagerTensorParts {
    ctx: Arc<EagerRuntime>,
    key: ValueKey<StdTensorOp>,
    requires_grad: bool,
    trace: Option<EagerTrace>,
    semantic: Option<SemanticValue>,
    value: Arc<AdValueRecord>,
    register_value: bool,
}

impl fmt::Debug for EagerTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EagerTensor")
            .field("dtype", &self.dtype())
            .field("shape", &self.shape())
            .field("key", &self.key)
            .field("requires_grad", &self.requires_grad)
            .field("has_trace", &self.trace.is_some())
            .field("has_semantic", &self.semantic.is_some())
            .field("ctx_id", &self.ctx_id())
            .finish_non_exhaustive()
    }
}

/// Whether leaf construction can retain `tensor` without materializing a copy.
///
/// The owned path moves a compact host tensor (on a host engine) or a compact
/// same-domain device tensor (on a device engine) into the one retained
/// allocation shared by the leaf value and its semantic input. Non-compact
/// views, host backend-family buffers, device tensors outside the session's
/// allocation domain, and caller-owned payloads keep the existing engine path,
/// which validates and materializes them.
///
/// The test is layout-only: compact strides say nothing about which allocation
/// the descriptor covers, so a tensor that starts at a non-zero offset of a
/// larger root, or describes fewer elements than the root holds, is accepted
/// here too. Such a leaf keeps the parent allocation alive, and that is not a
/// regression from the engine path (`tenferro-rs#2864`): the leaf's concrete
/// value adopts the tensor's own descriptor and root on both paths
/// (`AdValueRecord::from_tensor` moves them into a group without copying), so
/// the pre-`#2771` engine path retained the parent as well and only
/// materialized a trimmed copy of the *semantic* input. Moving the tensor here
/// shares one allocation between the value and the semantic input instead of
/// adding that copy, so a sub-slice leaf retains no more than before. A gate on
/// offset zero plus full backing length would therefore save no memory; it would
/// only bring the extra copy back.
fn leaf_can_move_owned_tensor(tensor: &Tensor, engine_domain: Option<AllocationDomainId>) -> bool {
    read_is_engine_ready(&TensorRead::from_tensor(tensor), engine_domain)
}

impl EagerTensor {
    pub(crate) fn new_leaf(
        ctx: Arc<EagerRuntime>,
        tensor: Tensor,
        requires_grad: bool,
    ) -> Result<Self> {
        Self::new_leaf_with_session(ctx, tensor, requires_grad, None)
    }

    pub(crate) fn new_leaf_in_session(
        ctx: Arc<EagerRuntime>,
        tensor: Tensor,
        requires_grad: bool,
        session: &mut dyn ExecutionEngine,
    ) -> Result<Self> {
        Self::new_leaf_with_session(ctx, tensor, requires_grad, Some(session))
    }

    fn new_leaf_with_session(
        ctx: Arc<EagerRuntime>,
        tensor: Tensor,
        requires_grad: bool,
        session: Option<&mut dyn ExecutionEngine>,
    ) -> Result<Self> {
        let key = eager_val_key();
        // A host-placement tensor needs no backend session: the CPU backend only
        // copies the host buffer for it, so entering a session would add
        // admission, provider exclusion, and session construction without doing
        // any provider work (#1704). Non-compact views, host backend-family
        // reads, and device reads outside the session's allocation domain keep
        // the session path, while compact same-domain device tensors can be
        // retained or borrowed directly without materializing a copy.
        //
        // A compact host tensor (on a host engine) or a compact same-domain
        // device tensor already has the layout and placement the engine would
        // produce, so retain it directly instead of copying it for the semantic
        // leaf (#2771, #2815).
        let session_borrow = session.as_deref();
        let engine_domain = session_borrow.and_then(|session| session.target().allocation_domain());
        if leaf_can_move_owned_tensor(&tensor, engine_domain) {
            // A host leaf keeps the owned tensor without building a group
            // (#2780 item 1). A device leaf already holds an allocation group,
            // so moving it into a pooled `RetainedValue` keeps its descriptor
            // view (`TensorRead::View`) without allocating or copying (#2779,
            // #2815).
            let semantic_value = if engine_domain.is_some() {
                retained_record_for_session_value(tensor)
            } else {
                Arc::new(RetainedValue::from_tensor(tensor))
            };
            let semantic = SemanticValue::leaf_for_value(
                next_input_key(),
                semantic_value.dtype(),
                semantic_value.shape().len(),
                Arc::clone(&semantic_value),
                key.clone(),
            );
            let value = Arc::clone(&semantic_value);
            return Self::from_parts(EagerTensorParts {
                ctx,
                key,
                requires_grad,
                trace: None,
                semantic: Some(semantic),
                value,
                register_value: true,
            });
        }
        let read = TensorRead::from_tensor(&tensor);
        let semantic_tensor =
            match session {
                Some(session) => crate::eager_materialization::to_contiguous_read(session, read)
                    .map_err(Error::from)?,
                None => match cpu_host_owned_read(&read) {
                    Some(materialized) => materialized.map_err(Error::from)?,
                    None => return Err(Error::unsupported(
                        "EagerTensor::new_leaf",
                        ErrorPhase::Execution,
                        "this tensor needs an engine to become an eager leaf; create it through \
                         EagerSession::constant_from or EagerSession::variable_from",
                    )),
                },
            };
        let semantic_value = Arc::new(RetainedValue::from_tensor(semantic_tensor));
        let semantic = SemanticValue::leaf_for_value(
            next_input_key(),
            semantic_value.dtype(),
            semantic_value.shape().len(),
            semantic_value,
            key.clone(),
        );
        let value = retained_record_for_session_value(tensor);
        Self::from_parts(EagerTensorParts {
            ctx,
            key,
            requires_grad,
            trace: None,
            semantic: Some(semantic),
            value,
            register_value: true,
        })
    }

    pub(crate) fn new_result(
        ctx: Arc<EagerRuntime>,
        key: ValueKey<StdTensorOp>,
        tensor: Tensor,
        requires_grad: bool,
        trace: Option<EagerTrace>,
    ) -> Result<Self> {
        Self::new_result_with_semantic(ctx, key, tensor, requires_grad, trace, None)
    }

    /// Construct a non-leaf eager operation result without allocating an outer
    /// `Arc<RetainedValue>`, a `GradSlot` mutex, or an `EagerTensorRecord`, and
    /// without taking the leaf registry lock (`tenferro-rs#3145`).
    ///
    /// Only leaves (`new_leaf_with_session`) own gradient slots in `ctx.values`;
    /// `backward` walks reachable leaves and never looks up op results in the
    /// registry.
    pub(crate) fn new_result_with_semantic(
        ctx: Arc<EagerRuntime>,
        key: ValueKey<StdTensorOp>,
        tensor: Tensor,
        requires_grad: bool,
        trace: Option<EagerTrace>,
        semantic: Option<SemanticValue>,
    ) -> Result<Self> {
        Ok(Self {
            key,
            trace,
            semantic,
            requires_grad,
            grad_slot: None,
            ctx,
            value: EagerValue::Direct(RetainedValue::from_tensor(tensor)),
            _record: None,
        })
    }

    /// Wrap an already-retained container as this operation's tracked result.
    ///
    /// A structural op copies no elements, so its output shares the input's
    /// `Arc` container; only the node identity and the trace are new
    /// (tenferro-rs#2779 item 2, #3145).
    pub(crate) fn new_result_retained(
        ctx: Arc<EagerRuntime>,
        key: ValueKey<StdTensorOp>,
        value: RetainedValue,
        requires_grad: bool,
        trace: Option<EagerTrace>,
        semantic: Option<SemanticValue>,
    ) -> Result<Self> {
        Ok(Self {
            key,
            trace,
            semantic,
            requires_grad,
            grad_slot: None,
            ctx,
            value: EagerValue::Direct(value),
            _record: None,
        })
    }

    pub(crate) fn new_unregistered_result_with_semantic(
        ctx: Arc<EagerRuntime>,
        key: ValueKey<StdTensorOp>,
        tensor: Tensor,
        requires_grad: bool,
        trace: Option<EagerTrace>,
        semantic: Option<SemanticValue>,
    ) -> Result<Self> {
        Self::new_result_with_semantic(ctx, key, tensor, requires_grad, trace, semantic)
    }

    fn from_parts(parts: EagerTensorParts) -> Result<Self> {
        let EagerTensorParts {
            ctx,
            key,
            requires_grad,
            trace,
            semantic,
            value,
            register_value,
        } = parts;
        let grad_slot = requires_grad.then(|| Arc::new(Mutex::new(None)));
        let record = register_value.then(|| {
            Arc::new(EagerTensorRecord {
                value: Arc::clone(&value),
                key: key.clone(),
                trace: trace.clone(),
                semantic: semantic.clone(),
                requires_grad,
                grad_slot: grad_slot.clone(),
                ctx: Arc::clone(&ctx),
            })
        });
        // One registration and one lock acquisition for the slot and the
        // record of this value (tenferro-rs#2780 item 2).
        ctx.register_tracked_value(&key, grad_slot.as_ref(), record.as_ref())?;

        Ok(Self {
            key,
            trace,
            semantic,
            requires_grad,
            grad_slot,
            ctx,
            value: EagerValue::Shared(value),
            _record: record,
        })
    }

    pub(crate) fn new_untracked_result(ctx: Arc<EagerRuntime>, tensor: Tensor) -> Result<Self> {
        let value = match InlineTensor::try_new(tensor) {
            Ok(inline) => EagerValue::Inline(inline),
            Err(tensor) => EagerValue::Direct(RetainedValue::from_tensor(tensor)),
        };
        Ok(Self {
            key: eager_val_key(),
            trace: None,
            semantic: None,
            requires_grad: false,
            grad_slot: None,
            ctx,
            value,
            _record: None,
        })
    }

    /// Wrap an already-retained container as an untracked result.
    ///
    /// Used by the structural ops, whose output shares the input's container
    /// instead of holding a fresh allocation (tenferro-rs#2779 item 2).
    pub(crate) fn new_untracked_retained_result(
        ctx: Arc<EagerRuntime>,
        value: AdValueRecord,
    ) -> Self {
        Self::new_untracked_direct_record(ctx, value, None)
    }

    pub(crate) fn new_untracked_value_result(
        ctx: Arc<EagerRuntime>,
        value: TensorValue,
    ) -> Result<Self> {
        Self::new_untracked_value_result_with_semantic(ctx, value, None)
    }

    pub(crate) fn new_untracked_value_result_with_semantic(
        ctx: Arc<EagerRuntime>,
        value: TensorValue,
        semantic: Option<SemanticValue>,
    ) -> Result<Self> {
        let (group, slot, dtype, _shape) = value.try_into_group_parts().map_err(|_| {
            Error::runtime_state(
                "EagerTensor::new_untracked_value_result",
                ErrorPhase::Execution,
                "a TensorValue could not be transferred into its allocation group",
            )
        })?;
        let value = RetainedValue::from_group_parts(group, slot, dtype);
        Ok(Self::new_untracked_direct_record(ctx, value, semantic))
    }

    fn new_untracked_direct_record(
        ctx: Arc<EagerRuntime>,
        value: AdValueRecord,
        semantic: Option<SemanticValue>,
    ) -> Self {
        let key = eager_val_key();
        Self {
            key,
            trace: None,
            semantic,
            requires_grad: false,
            grad_slot: None,
            ctx,
            value: EagerValue::Direct(value),
            _record: None,
        }
    }

    fn new_untracked_value_record(
        ctx: Arc<EagerRuntime>,
        value: Arc<AdValueRecord>,
        semantic: Option<SemanticValue>,
    ) -> Self {
        let key = eager_val_key();
        Self {
            key,
            trace: None,
            semantic,
            requires_grad: false,
            grad_slot: None,
            ctx,
            value: EagerValue::Shared(value),
            _record: None,
        }
    }

    /// Wrap a record rebuilt by a refused `into_value` and re-register it.
    ///
    /// The original record was consumed, so its weak `value_records` entry is
    /// dead; without re-registering, a loss recorded before the refusal could
    /// no longer resolve this leaf in `backward`. The key is unchanged, so the
    /// entry only replaces the dead one and holds no strong reference.
    fn from_rebuilt_record(record: Arc<EagerTensorRecord>) -> Self {
        // A poisoned lock leaves `backward` unable to run anyway; the refusal
        // must still hand the value back, so the error is not propagated.
        drop(
            record
                .ctx
                .register_tracked_value(&record.key, None, Some(&record)),
        );
        Self::from_record(record)
    }

    pub(crate) fn from_record(record: Arc<EagerTensorRecord>) -> Self {
        Self {
            key: record.key.clone(),
            trace: record.trace.clone(),
            semantic: record.semantic.clone(),
            requires_grad: record.requires_grad,
            grad_slot: record.grad_slot.clone(),
            ctx: Arc::clone(&record.ctx),
            value: EagerValue::Shared(Arc::clone(&record.value)),
            _record: Some(record),
        }
    }

    /// Borrow the retained value without creating an owner or copy.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] when the retained allocation-group
    /// descriptor is unavailable or invalid.
    pub fn value(&self) -> Result<ValueGuard<'_>> {
        Ok(ValueGuard {
            view: self.value.tensor_view()?,
        })
    }

    fn duplicate_host_value(&self) -> Option<Tensor> {
        // A pooled value duplicates through its descriptor view; a caller-owned
        // payload has no such view and duplicates through its own read path, which
        // copies the value while keeping its element type.
        self.value().ok()?.duplicate_host_tensor().ok()
    }

    /// Detach this value from its graph: same value and runtime, a fresh
    /// untracked semantic leaf. The caller has checked the runtime.
    fn detach_in_session(&self, _session: &mut dyn Engine) -> Result<Self> {
        // Detaching only severs the graph, and eager values are immutable, so
        // the detached handle shares the same retained container instead of
        // copying it (tenferro-rs#2779).
        let data = self.retained_record_arc();
        let semantic = SemanticValue::leaf(
            next_input_key(),
            data.dtype(),
            data.shape().len(),
            Arc::clone(&data),
        );
        Ok(Self::new_untracked_value_record(
            self.ctx.clone(),
            data,
            Some(semantic),
        ))
    }

    pub(crate) fn duplicate_value_in_session(&self, session: &mut dyn Engine) -> Result<Tensor> {
        let tensor = if let Some(tensor) = self.duplicate_host_value() {
            crate::eager_materialization::count_duplicate_value_in_session(&tensor);
            tensor
        } else {
            let read = self.value.tensor_read()?;
            crate::eager_materialization::to_contiguous_read(session, read)?
        };
        Ok(tensor)
    }

    // INVARIANT: the error variants return the unchanged eager handle so a
    // caller can retry ownership extraction without an implicit copy.
    #[allow(clippy::result_large_err)]
    /// Consume this handle and structurally extract its retained allocation.
    ///
    /// A shared handle is returned unchanged as [`IntoValueError::NotUnique`].
    /// Group extraction failures return the unchanged handle and typed group
    /// error; no copy or fallback materialization is attempted.
    ///
    /// # Behaviour change (tenferro-rs#2779)
    ///
    /// An eager value is now a retained container plus a layout, so a structural
    /// operation (`transpose`, a compatible `reshape`, `slice`,
    /// `broadcast_in_dim`) presents a *view* of its input's container rather
    /// than a copy. What `into_value` does with such a handle depends on the
    /// layout:
    ///
    /// - a *compact* view (for example a compact `slice`) of a uniquely held
    ///   root extracts with no copy; the returned tensor still presents the
    ///   slice layout over the whole retained root;
    /// - a strided (non-compact) view such as a `transpose`, a view over a
    ///   caller-owned payload, is refused with [`IntoValueError::Extract`]
    ///   wrapping [`tenferro_tensor::GroupError::NonCompactDescriptor`], because
    ///   handing the owner back would silently drop the layout;
    /// - a compact view whose root is still shared returns
    ///   [`IntoValueError::NotUnique`].
    ///
    /// Materialize a refused value explicitly instead
    /// ([`EagerSession::duplicate_value`], or `ValueGuard::as_slice` for a
    /// compact view). A leaf whose layout *is* its owner's layout still extracts
    /// with no copy.
    ///
    /// A tracked leaf whose recorded graph is still alive also returns
    /// [`IntoValueError::NotUnique`], because the graph retains the same node;
    /// this is the D2 rule of
    /// `docs/design/tensor-session-redesign-1938.md`.
    ///
    /// # Errors
    ///
    /// Returns [`IntoValueError::NotUnique`] when another handle or a live graph
    /// retains the value, or [`IntoValueError::Extract`] when structural
    /// extraction fails because the retained layout is not its owner's compact
    /// layout.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let value = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64])?)?;
    /// let owner = value
    ///     .into_value()
    ///     .expect("a uniquely owned value should be extractable");
    /// assert_eq!(owner.as_slice::<f64>()?, &[3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    pub fn into_value(self) -> std::result::Result<Tensor, IntoValueError<Self>> {
        if let Some(record) = &self._record
            && Arc::strong_count(record) != 1
        {
            return Err(IntoValueError::NotUnique(self));
        }
        let Self {
            key,
            mut trace,
            semantic,
            requires_grad,
            grad_slot,
            ctx,
            value,
            _record,
        } = self;

        if let Some(record) = _record {
            drop(value);
            drop(semantic);
            drop(trace);
            drop(grad_slot);
            drop(ctx);
            drop(key);
            let record = match Arc::try_unwrap(record) {
                Ok(record) => record,
                Err(record) => return Err(IntoValueError::NotUnique(Self::from_record(record))),
            };
            let EagerTensorRecord {
                value,
                key,
                trace,
                semantic,
                requires_grad,
                grad_slot,
                ctx,
            } = record;
            // The semantic leaf holds a clone of the same retained container, so
            // the state that forces a refusal comes first: a recorded operation
            // holds this leaf's node, and a loss recorded before the refusal
            // identifies its leaf by node. A rebuilt node would cut `backward` off
            // from it.
            if semantic.as_ref().is_some_and(SemanticValue::node_is_shared) {
                let record = Arc::new(EagerTensorRecord {
                    value,
                    key,
                    trace,
                    semantic,
                    requires_grad,
                    grad_slot,
                    ctx,
                });
                return Err(IntoValueError::NotUnique(Self::from_rebuilt_record(record)));
            }
            // Drop the leaf's own share of the container before asking for unique
            // ownership; the rebuilt handle keeps the same node identity.
            let leaf_parts = semantic.as_ref().and_then(SemanticValue::leaf_parts);
            drop(semantic);
            let rebuild = |retained: Arc<RetainedValue>| {
                let semantic = leaf_parts
                    .map(|parts| SemanticValue::leaf_from_parts(parts, Arc::clone(&retained)));
                Arc::new(EagerTensorRecord {
                    value: retained,
                    key,
                    trace,
                    semantic,
                    requires_grad,
                    grad_slot,
                    ctx,
                })
            };
            let retained = match Arc::try_unwrap(value) {
                Ok(retained) => retained,
                Err(retained) => {
                    return Err(IntoValueError::NotUnique(Self::from_rebuilt_record(
                        rebuild(retained),
                    )));
                }
            };
            return match retained.try_into_tensor() {
                Ok(tensor) => Ok(tensor),
                Err(RetainedIntoError::Shared(retained)) => Err(IntoValueError::NotUnique(
                    Self::from_rebuilt_record(rebuild(Arc::new(retained))),
                )),
                Err(RetainedIntoError::Extract {
                    value: retained,
                    error,
                }) => Err(IntoValueError::Extract {
                    value: Self::from_rebuilt_record(rebuild(Arc::new(retained))),
                    error,
                }),
            };
        }

        let trace_shares_semantic = match (&semantic, &trace) {
            (Some(s), Some(t)) => t.points_to_node(s.node_arc()),
            _ => false,
        };
        let self_node_refs = if trace_shares_semantic { 2 } else { 1 };
        if semantic
            .as_ref()
            .is_some_and(|s| s.node_strong_count() > self_node_refs)
        {
            return Err(IntoValueError::NotUnique(Self {
                key,
                trace,
                semantic,
                requires_grad,
                grad_slot,
                ctx,
                value,
                _record: None,
            }));
        }
        // Temporarily release the handle's own `SemanticNode` (and any residual
        // stored inside it for this op's output) before asking `RetainedValue`
        // for unique ownership of the backing `RetentionContainer`. If another
        // handle (e.g. a structural view) still shares the container, restore
        // `semantic` and `trace` cleanly on the error path.
        let owned_semantic = if let Some(sem) = semantic {
            if trace_shares_semantic {
                drop(trace);
                trace = None;
            }
            let (node_arc, output_idx, concrete) = sem.into_node_parts();
            match Arc::try_unwrap(node_arc) {
                Ok(mut node) => {
                    let stashed_saved = match &mut node {
                        semantic::SemanticNode::Op { saved, .. } => saved.take(),
                        _ => None,
                    };
                    // Extract any leaf parts / stashed node so we can drop
                    // the saved residuals before `try_into_tensor` while still
                    // restoring `node` on error.
                    match node {
                        semantic::SemanticNode::Leaf {
                            key: lkey,
                            dtype,
                            rank,
                            owner,
                            ..
                        } => Some(StashedSemantic::Leaf((lkey, dtype, rank, owner))),
                        mut other => {
                            // Drop any `Output` saved residual clone of our own
                            // container; remember which targets pointed to our
                            // container so we can re-attach them on error.
                            let saved_backup = stashed_saved.map(|sv| {
                                let entries: Vec<_> = match sv {
                                    semantic::NodeSavedValues::Empty => Vec::new(),
                                    semantic::NodeSavedValues::One(a) => vec![a],
                                    semantic::NodeSavedValues::Two([a, b]) => vec![a, b],
                                    semantic::NodeSavedValues::Many(many) => many.into_vec(),
                                };
                                entries
                                    .into_iter()
                                    .map(|e| match e.target {
                                        semantic::SavedTarget::Output(idx) if idx == output_idx => {
                                            (e.target, None)
                                        }
                                        target => (target, Some(e.value)),
                                    })
                                    .collect::<Vec<_>>()
                            });
                            let _ = &mut other;
                            Some(StashedSemantic::Node {
                                node: Box::new(other),
                                output_idx,
                                concrete,
                                trace_shares_semantic,
                                saved_backup,
                            })
                        }
                    }
                }
                Err(node_arc) => {
                    let sem = SemanticValue::from_node(node_arc, output_idx, concrete);
                    let restored_trace = if trace_shares_semantic {
                        Some(EagerTrace::from_semantic(&sem))
                    } else {
                        trace
                    };
                    return Err(IntoValueError::NotUnique(Self {
                        key,
                        trace: restored_trace,
                        semantic: Some(sem),
                        requires_grad,
                        grad_slot,
                        ctx,
                        value,
                        _record: None,
                    }));
                }
            }
        } else {
            None
        };
        let rebuild = |value: EagerValue| {
            let (semantic, trace) = match owned_semantic {
                None => (None, trace),
                Some(StashedSemantic::Leaf(parts)) => (
                    Some(SemanticValue::leaf_from_parts(parts, value.to_arc())),
                    trace,
                ),
                Some(StashedSemantic::Node {
                    mut node,
                    output_idx,
                    concrete,
                    trace_shares_semantic,
                    saved_backup,
                }) => {
                    if let (semantic::SemanticNode::Op { saved, .. }, Some(entries)) =
                        (&mut *node, saved_backup)
                    {
                        let mut restored: Vec<semantic::NodeSavedValue> =
                            Vec::with_capacity(entries.len());
                        for (target, maybe_val) in entries {
                            let val = maybe_val.unwrap_or_else(|| value.as_retained().clone());
                            restored.push(semantic::NodeSavedValue { target, value: val });
                        }
                        let restored_vals = match restored.len() {
                            0 => semantic::NodeSavedValues::Empty,
                            1 => {
                                let mut it = restored.into_iter();
                                if let Some(a) = it.next() {
                                    semantic::NodeSavedValues::One(a)
                                } else {
                                    semantic::NodeSavedValues::Empty
                                }
                            }
                            2 => {
                                let mut it = restored.into_iter();
                                match (it.next(), it.next()) {
                                    (Some(a), Some(b)) => semantic::NodeSavedValues::Two([a, b]),
                                    _ => semantic::NodeSavedValues::Empty,
                                }
                            }
                            _ => semantic::NodeSavedValues::Many(restored.into_boxed_slice()),
                        };
                        drop(saved.set(restored_vals));
                    }
                    let sem = SemanticValue::from_node(Arc::new(*node), output_idx, concrete);
                    let trace = if trace_shares_semantic {
                        Some(EagerTrace::from_semantic(&sem))
                    } else {
                        trace
                    };
                    (Some(sem), trace)
                }
            };
            Self {
                key,
                trace,
                semantic,
                requires_grad,
                grad_slot,
                ctx,
                value,
                _record: None,
            }
        };
        let (retained, was_shared) = match value {
            EagerValue::Inline(inline) => match inline.into_inner() {
                Ok(tensor) => return Ok(tensor),
                Err(arc) => match Arc::try_unwrap(arc) {
                    Ok(retained) => (retained, true),
                    Err(arc) => {
                        return Err(IntoValueError::NotUnique(rebuild(EagerValue::Shared(arc))))
                    }
                },
            },
            EagerValue::Direct(retained) => (retained, false),
            EagerValue::Shared(arc) => match Arc::try_unwrap(arc) {
                Ok(retained) => (retained, true),
                Err(arc) => {
                    return Err(IntoValueError::NotUnique(rebuild(EagerValue::Shared(arc))))
                }
            },
        };
        let wrap = |retained: RetainedValue| {
            if was_shared {
                EagerValue::Shared(Arc::new(retained))
            } else {
                EagerValue::Direct(retained)
            }
        };
        match retained.try_into_tensor() {
            Ok(tensor) => Ok(tensor),
            Err(RetainedIntoError::Shared(retained)) => {
                Err(IntoValueError::NotUnique(rebuild(wrap(retained))))
            }
            Err(RetainedIntoError::Extract {
                value: retained,
                error,
            }) => Err(IntoValueError::Extract {
                value: rebuild(wrap(retained)),
                error,
            }),
        }
    }

    /// Return this tensor's scalar dtype without materializing through
    /// [`value`](Self::value).
    pub fn dtype(&self) -> DType {
        self.value.dtype()
    }

    /// Return this tensor's logical shape without materializing through
    /// [`value`](Self::value).
    pub fn shape(&self) -> &[usize] {
        self.value.shape()
    }

    /// Borrow this tensor value as a [`TensorRead`].
    ///
    /// This is the preferred borrowed input boundary for executor calls. It
    /// preserves the option to replace eager storage with non-contiguous views
    /// without forcing callers through [`value`](Self::value).
    ///
    /// # Panics
    ///
    /// Panics if a validated eager value record becomes unavailable, which
    /// indicates an internal invariant violation.
    pub fn tensor_read(&self) -> TensorRead<'_> {
        self.value
            .tensor_read()
            .expect("validated eager value record")
    }

    /// Return the accumulated gradient currently stored for this tensor.
    ///
    /// The stored gradient accumulates across repeated `EagerSession::backward` calls
    /// until it is cleared explicitly.
    ///
    /// For complex scalar losses, stored gradients use tenferro's
    /// Hermitian-adjoint cotangent convention. See
    /// <https://tensor4all.org/tenferro-rs/guides/complex-ad.html>.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap()).unwrap();
    /// let loss = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let y = s.exp(&x)?;
    ///     s.reduce_sum(&y, Some(&[0]))
    /// })?;
    /// let _cotangents = loss.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.backward(&loss)).unwrap();
    ///
    /// let grad = x.grad()?.unwrap();
    /// assert_eq!(grad.shape(), &[2]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] if the gradient slot is poisoned or no
    /// longer available.
    pub fn grad(&self) -> Result<Option<GradientValue>> {
        let Some(grad_slot) = self.grad_slot.as_ref() else {
            return Ok(None);
        };
        grad_slot
            .lock()
            .map_err(|_| {
                Error::runtime_state(
                    "eager_gradient_slot",
                    ErrorPhase::Execution,
                    "lock poisoned",
                )
            })
            .map(|slot| {
                slot.as_ref().map(|record| GradientValue {
                    record: Arc::clone(record),
                })
            })
    }

    /// Clear the accumulated gradient stored for this tensor.
    ///
    /// This only affects this tensor's gradient slot. Other tensors in the
    /// same context retain their gradients until they are cleared explicitly or
    /// overwritten by later accumulation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap()).unwrap();
    /// let y = ctx.variable_from(Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).unwrap()).unwrap();
    /// let loss = x.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let product = s.mul(&x, &y)?;
    ///     s.reduce_sum(&product, Some(&[0]))
    /// })?;
    /// let _ = loss.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.backward(&loss)).unwrap();
    ///
    /// x.clear_grad()?;
    ///
    /// assert!(x.grad()?.is_none());
    /// assert!(y.grad()?.is_some());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`Error::RuntimeState`] if the gradient slot lock is poisoned.
    pub fn clear_grad(&self) -> Result<()> {
        let Some(grad_slot) = self.grad_slot.as_ref() else {
            return Ok(());
        };
        *grad_slot.lock().map_err(|_| {
            Error::runtime_state(
                "eager_gradient_slot",
                ErrorPhase::Execution,
                "lock poisoned",
            )
        })? = None;
        Ok(())
    }

    /// Report whether this tensor participates in gradient tracking.
    ///
    /// Tracked tensors keep a gradient slot in their eager context; untracked
    /// tensors and detached tensors do not.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let plain = ctx.constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap()).unwrap();
    /// let tracked = ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap()).unwrap();
    /// let detached = tracked.runtime().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.detach(&tracked)).unwrap();
    ///
    /// assert!(!plain.tracks_grad());
    /// assert!(tracked.tracks_grad());
    /// assert!(!detached.tracks_grad());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    pub fn tracks_grad(&self) -> bool {
        self.requires_grad
    }

    #[cfg(test)]
    fn debug_trace_saved_value_count(&self) -> Option<usize> {
        None
    }

    /// Return the opaque identifier of the context this tensor belongs to.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap()).unwrap();
    ///
    /// assert_eq!(x.ctx_id(), ctx.id());
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    pub fn ctx_id(&self) -> ContextId {
        self.ctx.id()
    }

    /// Borrow the eager runtime context that owns this tensor.
    pub fn runtime(&self) -> &Arc<EagerRuntime> {
        &self.ctx
    }

    /// Check whether two tensors belong to the same eager context.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    ///
    /// let ctx = EagerRuntime::new()?;
    /// let x = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap()).unwrap();
    /// let y = ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap()).unwrap();
    ///
    /// assert!(x.same_context(&y));
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    pub fn same_context(&self, other: &Self) -> bool {
        self.ctx_id() == other.ctx_id()
    }

    #[cfg(test)]
    pub(crate) fn standard_graph_op(
        engine: &mut dyn ExecutionEngine,
        inputs: &[&Self],
        build_graph: impl FnOnce(&[TensorInputKey]) -> Result<Arc<Graph<StdTensorOp>>>,
    ) -> Result<Vec<Self>> {
        let Some(first) = inputs.first() else {
            return Err(Error::Internal(
                "standard eager graph op requires at least one input tensor".to_string(),
            ));
        };
        let ctx = Arc::clone(&first.ctx);
        for tensor in inputs.iter().skip(1) {
            if !first.same_context(tensor) {
                return Err(Error::ContextMismatch {
                    lhs: first.ctx_id(),
                    rhs: tensor.ctx_id(),
                });
            }
        }

        let graph_input_keys = (0..inputs.len())
            .map(|_| next_input_key())
            .collect::<Vec<_>>();
        let graph = build_graph(&graph_input_keys)?;
        let initial_data = graph_input_keys
            .iter()
            .zip(inputs.iter())
            .map(|(key, tensor)| {
                Ok((
                    ValueKey::Input(key.clone()),
                    tensor.duplicate_value_in_session(&mut *engine)?,
                ))
            })
            .collect::<Result<HashMap<_, _>>>()?;
        let execution = ctx.exec_standard_graph_outputs(engine, graph.as_ref(), initial_data)?;
        if execution.outputs.len() != graph.outputs().len() {
            return Err(Error::Internal(format!(
                "standard eager graph op expected {} graph outputs, got {}",
                graph.outputs().len(),
                execution.outputs.len()
            )));
        }

        if !eager_grad_recording_enabled() || !inputs.iter().any(|input| input.requires_grad) {
            return execution
                .outputs
                .into_iter()
                .map(|output| {
                    Self::new_unregistered_result_with_semantic(
                        Arc::clone(&ctx),
                        eager_val_key(),
                        output,
                        false,
                        None,
                        None,
                    )
                })
                .collect();
        }

        let recorded = record_eager_graph_outputs(
            graph.as_ref(),
            &graph_input_keys,
            &execution.outputs,
            inputs,
        )?;
        if recorded.traces.len() != execution.outputs.len() {
            return Err(Error::Internal(format!(
                "standard eager graph op expected {} eager traces, got {}",
                execution.outputs.len(),
                recorded.traces.len()
            )));
        }

        recorded
            .traces
            .into_iter()
            .zip(recorded.semantic_values)
            .zip(execution.outputs)
            .map(|((trace, semantic), output)| {
                Self::new_result_with_semantic(
                    Arc::clone(&ctx),
                    trace.key,
                    output,
                    trace.requires_grad,
                    trace.trace,
                    semantic,
                )
            })
            .collect()
    }

    fn backward_from_seed(
        &self,
        engine: &mut dyn ExecutionEngine,
        seed: BackwardSeed<'_>,
    ) -> Result<()> {
        // Take the leaves reachable from the journal walk and look up only their
        // slots; the cost no longer grows with every unrelated live tensor.
        let owners = self
            .semantic
            .as_ref()
            .map(crate::eager::semantic::reachable_leaf_owners)
            .unwrap_or_default();
        let mut targets = Vec::new();
        // One registry lock for the whole walk, and one entry per reachable
        // leaf: the slot and the record are the same entry, so no leaf is
        // looked up twice and no unrelated entry is visited
        // (tenferro-rs#2780 items 0 and 2).
        {
            let mut values = self.ctx.lock_values()?;
            for key in owners {
                count_backward_slot_lookup();
                let Some(entry) = values.get(&key) else {
                    continue;
                };
                let has_slot = entry
                    .grad_slot
                    .as_ref()
                    .is_some_and(|slot| slot.upgrade().is_some());
                if !has_slot {
                    continue;
                }
                let Some(record) = entry.record.as_ref().and_then(Weak::upgrade) else {
                    values.remove(&key);
                    continue;
                };
                if !record.requires_grad {
                    continue;
                }
                targets.push((key, EagerTensor::from_record(record)));
            }
        }
        if targets.is_empty() {
            return Err(Error::runtime_state(
                "backward",
                ErrorPhase::Execution,
                "no gradients were produced for reachable tracked leaves; use EagerSession::grad_optional or EagerSession::vjp_optional to observe inactive differentiation",
            ));
        }
        let wrts = targets.iter().map(|(_, wrt)| wrt).collect::<Vec<_>>();
        let by_variants = {
            // The per-variant path reads the seed in place: the unit seed was
            // made on this engine, and a given cotangent is borrowed when the
            // engine can bind it as it is (tenferro-rs#2774).
            let owned_seed;
            let seed_read = match &seed {
                BackwardSeed::Unit(tensor) => TensorRead::from_tensor(tensor),
                BackwardSeed::Given(cotangent) => {
                    let read = cotangent.retained_record().tensor_read()?;
                    if read_is_engine_ready(&read, engine.target().allocation_domain()) {
                        read
                    } else {
                        owned_seed = cotangent.duplicate_value_in_session(&mut *engine)?;
                        TensorRead::from_tensor(&owned_seed)
                    }
                }
            };
            variants::backward_by_variants(&self.ctx, engine, self, &wrts, seed_read)?
        };
        let gradients = match by_variants {
            variants::VariantBackward::Gradients(tensors) => {
                // Gradients are plain tensors: `backward` never records.
                let mut gradients = Vec::with_capacity(tensors.len());
                for tensor in tensors {
                    gradients.push(Some(EagerTensor::new_result(
                        Arc::clone(&self.ctx),
                        eager_val_key(),
                        tensor,
                        false,
                        None,
                    )?));
                }
                gradients
            }
            variants::VariantBackward::Unsupported => {
                // The whole-journal path reads only the cotangent's value.
                let cotangent = match seed {
                    BackwardSeed::Unit(tensor) => EagerTensor::new_result(
                        Arc::clone(&self.ctx),
                        eager_val_key(),
                        tensor,
                        false,
                        None,
                    )?,
                    BackwardSeed::Given(cotangent) => cotangent.clone(),
                };
                semantic_eager_vjp_many(&self.ctx, engine, self, &wrts, &cotangent)?
            }
        };
        (|| {
            let session: &mut dyn Engine = &mut *engine;
            let mut cotangents = HashMap::new();
            for ((key, _), grad) in targets.into_iter().zip(gradients) {
                let grad = grad.ok_or_else(|| {
                    Error::invalid_argument(
                        "backward",
                        ErrorPhase::GraphBuild,
                        "wrt",
                        format!(
                            "no cotangent flow for reachable tracked leaf {key:?}; use EagerSession::vjp_optional to observe absent differentiation"
                        ),
                    )
                })?;
                let tensor = match grad.into_value() {
                    Ok(tensor) => tensor,
                    Err(IntoValueError::NotUnique(handle)) => {
                        handle.duplicate_value_in_session(session)?
                    }
                    // A gradient whose retained layout is a view (for example a
                    // transpose) cannot be extracted as an owned tensor; copy
                    // it to a compact tensor instead.
                    Err(IntoValueError::Extract { value, .. }) => {
                        value.duplicate_value_in_session(session)?
                    }
                };
                cotangents.insert(key, tensor);
            }
            // `backward` only accumulates: ownership of each gradient passes to
            // the leaf slot, and no bundle is returned (tenferro-rs#2781).
            self.ctx.store_grads(cotangents, session)
        })()
    }
}

#[cfg(test)]
impl EagerRuntime {
    /// Return how many semantic replays this runtime performed.
    pub(crate) fn semantic_replay_count(&self) -> usize {
        self.semantic_replays.load(Ordering::Relaxed)
    }

    /// Return how many dead-entry prune sweeps the leaf registry performed.
    pub(crate) fn registry_prune_sweeps(&self) -> usize {
        self.values.lock().map(|v| v.prune_sweeps).unwrap_or(0)
    }
}

pub(crate) fn eager_val_key() -> ValueKey<StdTensorOp> {
    ValueKey::Input(next_input_key())
}

pub(crate) struct RecordedEagerTrace {
    pub(crate) key: ValueKey<StdTensorOp>,
    pub(crate) trace: Option<EagerTrace>,
    pub(crate) requires_grad: bool,
}

pub(crate) struct RecordedEagerOutputs {
    pub(crate) traces: Vec<RecordedEagerTrace>,
    pub(crate) semantic_values: Vec<Option<SemanticValue>>,
}

/// Record one single-output eager operation without allocating output `Vec`s or
/// boxed slices (`tenferro-rs#3145`).
pub(crate) fn record_single_eager_output_in_session(
    op: &StdTensorOp,
    output: &Tensor,
    inputs: &[&EagerTensor],
    session: &mut dyn Engine,
) -> Result<(RecordedEagerTrace, SemanticValue)> {
    let meta = semantic::NodeOutputMeta {
        dtype: output.dtype(),
        shape: semantic::SmallShape::from_slice(output.shape()),
    };
    record_single_eager_output_inner(op, meta, inputs, Some(session))
}

/// Record one single-output structural eager operation whose output is already
/// a retained layout handle (`tenferro-rs#2779 item 2`, `#3145`).
pub(crate) fn record_single_eager_retained_output_in_session(
    op: &StdTensorOp,
    layout: &TensorLayout<DynRank>,
    dtype: DType,
    inputs: &[&EagerTensor],
    session: &mut dyn Engine,
) -> Result<(RecordedEagerTrace, SemanticValue)> {
    let meta = semantic::NodeOutputMeta {
        dtype,
        shape: semantic::SmallShape::from_slice(layout.shape()),
    };
    record_single_eager_output_inner(op, meta, inputs, Some(session))
}

fn record_single_eager_output_inner(
    op: &StdTensorOp,
    output_meta: semantic::NodeOutputMeta,
    inputs: &[&EagerTensor],
    session: Option<&mut dyn Engine>,
) -> Result<(RecordedEagerTrace, SemanticValue)> {
    let semantic_inputs = record_semantic_eager_inputs(op, inputs, session)?;
    let semantic = SemanticValue::op_with_meta(
        op.clone(),
        semantic_inputs,
        semantic::OpOutputMeta::One(output_meta),
        false,
    );
    let requires_grad =
        eager_grad_recording_enabled() && inputs.iter().any(|input| input.requires_grad);
    let trace = RecordedEagerTrace {
        key: eager_val_key(),
        trace: Some(EagerTrace::from_semantic(&semantic)),
        requires_grad,
    };
    Ok((trace, semantic))
}

pub(crate) fn record_eager_outputs_in_session(
    op: &StdTensorOp,
    outputs: &[&Tensor],
    inputs: &[&EagerTensor],
    session: &mut dyn Engine,
) -> Result<RecordedEagerOutputs> {
    let meta = if outputs.len() == 1 {
        semantic::OpOutputMeta::One(semantic::NodeOutputMeta {
            dtype: outputs[0].dtype(),
            shape: semantic::SmallShape::from_slice(outputs[0].shape()),
        })
    } else {
        semantic::OpOutputMeta::Many(
            outputs
                .iter()
                .map(|output| semantic::NodeOutputMeta {
                    dtype: output.dtype(),
                    shape: semantic::SmallShape::from_slice(output.shape()),
                })
                .collect::<Box<[_]>>(),
        )
    };
    record_eager_outputs_inner(op, meta, inputs, Some(session))
}

/// Record the semantic node and the residual traces of one eager operation.
///
/// The caller passes the concrete output metadata directly, as one
/// [`semantic::NodeOutputMeta`] per output: the eager outputs are always
/// concretely shaped, so routing them through `TensorMeta` would build a
/// symbolic extent per axis only to read the constant straight back
/// (tenferro-rs#2780 item 4).
fn record_eager_outputs_inner(
    op: &StdTensorOp,
    output_meta: semantic::OpOutputMeta,
    inputs: &[&EagerTensor],
    session: Option<&mut dyn Engine>,
) -> Result<RecordedEagerOutputs> {
    let output_count = output_meta.len();
    let semantic_inputs = record_semantic_eager_inputs(op, inputs, session)?;
    let node = SemanticValue::op_with_meta(op.clone(), semantic_inputs, output_meta, false);
    let residual_trace = EagerTrace::from_semantic(&node);
    let requires_grad =
        eager_grad_recording_enabled() && inputs.iter().any(|input| input.requires_grad);
    let semantic_values = (0..output_count)
        .map(|index| Some(node.at_output(index as u8)))
        .collect();
    let traces = (0..output_count)
        .map(|_| RecordedEagerTrace {
            key: eager_val_key(),
            trace: Some(residual_trace.clone()),
            requires_grad,
        })
        .collect();
    Ok(RecordedEagerOutputs {
        traces,
        semantic_values,
    })
}

/// Resolve one input's recorded semantic value in a single pass: reuse its
/// existing semantic node (or bind an untracked constant leaf), apply any
/// eager dtype-promotion cast node, and exactify symbolic extents for
/// `Concatenate` (`tenferro-rs#3145`).
#[inline]
fn resolve_one_semantic_input(
    input: &EagerTensor,
    index: usize,
    promotion_plan: &crate::eager_exec::EagerInputPromotionPlan,
    is_concatenate: bool,
) -> SemanticValue {
    let semantic = match &input.semantic {
        Some(semantic) => semantic.clone(),
        None => {
            // An untracked input of a tracked op is a constant leaf, and eager
            // values are immutable, so the leaf shares the input's retained
            // container instead of copying it (tenferro-rs#2779 item 3).
            let data = input.retained_record_arc();
            SemanticValue::leaf(next_input_key(), data.dtype(), data.shape().len(), data)
        }
    };
    let from = input.dtype();
    let target = promotion_plan.target_dtype(index, from);
    let semantic = if from == target {
        semantic
    } else {
        let concrete = semantic.is_concrete_shape();
        SemanticValue::op_with_meta(
            StdTensorOp::Convert { from, to: target },
            semantic::SemanticInputs::One([semantic]),
            semantic::OpOutputMeta::One(semantic::NodeOutputMeta {
                dtype: target,
                shape: semantic::SmallShape::from_slice(input.shape()),
            }),
            concrete,
        )
    };
    if is_concatenate && !semantic.is_concrete_shape() {
        let to_shape: Vec<DimExpr> = input
            .shape()
            .iter()
            .map(|&size| DimExpr::Const(size))
            .collect();
        SemanticValue::op_with_meta(
            StdTensorOp::Reshape { to_shape },
            semantic::SemanticInputs::One([semantic]),
            semantic::OpOutputMeta::One(semantic::NodeOutputMeta {
                // The operand after dtype promotion, not before.
                dtype: target,
                shape: semantic::SmallShape::from_slice(input.shape()),
            }),
            true,
        )
    } else {
        semantic
    }
}

/// Build the recorded input values of one eager operation in a single pass:
/// arity 1 and 2 stay completely inline with zero heap allocations
/// (`tenferro-rs#3145`).
fn record_semantic_eager_inputs(
    op: &StdTensorOp,
    inputs: &[&EagerTensor],
    // Kept in the signature: recording is engine-free now, but the eager
    // recording entry points pass the session the kernel ran on.
    _session: Option<&mut dyn Engine>,
) -> Result<semantic::SemanticInputs> {
    let promotion_plan =
        eager_input_promotion_plan(op, inputs.len(), |index| inputs[index].dtype());
    let is_concatenate = matches!(op, StdTensorOp::Concatenate { .. });
    Ok(match inputs {
        [] => semantic::SemanticInputs::Empty,
        [a] => semantic::SemanticInputs::One([resolve_one_semantic_input(
            a,
            0,
            &promotion_plan,
            is_concatenate,
        )]),
        [a, b] => semantic::SemanticInputs::Two([
            resolve_one_semantic_input(a, 0, &promotion_plan, is_concatenate),
            resolve_one_semantic_input(b, 1, &promotion_plan, is_concatenate),
        ]),
        _ => {
            let collected: Box<[SemanticValue]> = inputs
                .iter()
                .enumerate()
                .map(|(index, input)| {
                    resolve_one_semantic_input(input, index, &promotion_plan, is_concatenate)
                })
                .collect();
            semantic::SemanticInputs::Many(collected)
        }
    })
}

#[cfg(test)]
fn record_eager_graph_outputs(
    graph: &Graph<StdTensorOp>,
    graph_input_keys: &[TensorInputKey],
    outputs: &[Tensor],
    inputs: &[&EagerTensor],
) -> Result<RecordedEagerOutputs> {
    let semantic_values = record_semantic_eager_graph_outputs(graph, graph_input_keys, inputs)?;
    let output_count = outputs.len();
    record_eager_outputs_from_meta(output_count, semantic_values, inputs)
}

#[cfg(test)]
fn record_semantic_eager_graph_outputs(
    graph: &Graph<StdTensorOp>,
    graph_input_keys: &[TensorInputKey],
    inputs: &[&EagerTensor],
) -> Result<Vec<Option<SemanticValue>>> {
    let Some(semantic_inputs) = inputs
        .iter()
        .map(|input| input.semantic.as_ref())
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(vec![None; graph.outputs().len()]);
    };
    if graph_input_keys.len() != semantic_inputs.len() {
        return Err(Error::Internal(format!(
            "semantic graph recording expected {} input keys, got {}",
            semantic_inputs.len(),
            graph_input_keys.len()
        )));
    }

    let mut values: HashMap<ValueKey<StdTensorOp>, SemanticValue> = HashMap::new();
    for (key, semantic) in graph_input_keys.iter().zip(semantic_inputs) {
        values.insert(ValueKey::Input(key.clone()), semantic.clone());
    }

    for op_node in graph.operations() {
        let input_values = op_node
            .inputs
            .iter()
            .map(|input| {
                let key = match input {
                    ValueRef::Local(local_id) => &graph.values()[*local_id].key,
                    ValueRef::External(key) => key,
                };
                values.get(key).cloned().ok_or_else(|| {
                    Error::Internal(format!(
                        "semantic graph recording missing value for {key:?}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let node = SemanticValue::op(
            op_node.operation.clone(),
            input_values.into_boxed_slice(),
            op_node.outputs.len(),
        );
        for (index, output_id) in op_node.outputs.iter().copied().enumerate() {
            values.insert(
                graph.values()[output_id].key.clone(),
                node.at_output(index as u8),
            );
        }
    }

    graph
        .outputs()
        .iter()
        .map(|&output_id| {
            let key = &graph.values()[output_id].key;
            values.get(key).cloned().map(Some).ok_or_else(|| {
                Error::Internal(format!(
                    "semantic graph recording missing output for {key:?}"
                ))
            })
        })
        .collect()
}

#[cfg(test)]
fn record_eager_outputs_from_meta(
    output_count: usize,
    semantic_values: Vec<Option<SemanticValue>>,
    inputs: &[&EagerTensor],
) -> Result<RecordedEagerOutputs> {
    if semantic_values.len() != output_count {
        return Err(Error::Internal(format!(
            "eager recording expected {output_count} semantic traces, got {}",
            semantic_values.len()
        )));
    }
    let requires_grad =
        eager_grad_recording_enabled() && inputs.iter().any(|input| input.requires_grad);
    let residual_trace = EagerTrace::new_detached(inputs);
    let traces = (0..output_count)
        .map(|_| RecordedEagerTrace {
            key: eager_val_key(),
            trace: Some(residual_trace.clone()),
            requires_grad,
        })
        .collect();

    Ok(RecordedEagerOutputs {
        traces,
        semantic_values,
    })
}

#[cfg(test)]
pub(crate) fn zero_like_tensor(input: &Tensor, backend: &mut dyn Engine) -> Result<Tensor> {
    let host = match input.dtype() {
        // A caller-owned payload has no zero-like runtime tensor.
        DType::External(type_id) => {
            return Err(Error::unsupported(
                "zero_like_tensor",
                ErrorPhase::GraphBuild,
                format!(
                    "an externally defined payload ({:?}) has no zero-like runtime tensor",
                    DType::External(type_id)
                ),
            ));
        }
        DType::F32 => Tensor::from_typed::<f32>(TypedTensor::zeros(input.shape().to_vec())?),
        DType::F64 => Tensor::from_typed::<f64>(TypedTensor::zeros(input.shape().to_vec())?),
        DType::I32 => Tensor::from_typed::<i32>(TypedTensor::zeros(input.shape().to_vec())?),
        DType::I64 => Tensor::from_typed::<i64>(TypedTensor::zeros(input.shape().to_vec())?),
        DType::Bool => Tensor::from_typed::<bool>(TypedTensor::from_vec_col_major(
            input.shape().to_vec(),
            vec![false; input.shape().iter().product()],
        )?),
        DType::C32 => Tensor::from_typed::<tenferro_tensor::Complex32>(TypedTensor::zeros(
            input.shape().to_vec(),
        )?),
        DType::C64 => Tensor::from_typed::<tenferro_tensor::Complex64>(TypedTensor::zeros(
            input.shape().to_vec(),
        )?),
    };
    backend
        .upload_host_tensor(TensorRead::from_tensor(&host))
        .map_err(Error::from)
}

/// An all-ones tensor of `dtype` and `shape`, uploaded to `session`.
pub(crate) fn ones_on_engine(
    dtype: DType,
    shape: &[usize],
    session: &mut dyn Engine,
) -> Result<Tensor> {
    let host = Tensor::ones(dtype, shape)?;
    session
        .upload_host_tensor(TensorRead::from_tensor(&host))
        .map_err(Error::from)
}

#[cfg(test)]
mod tests;

thread_local! {
    static GRADIENT_STORE_COPIES: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

fn count_gradient_store_copy(tensor: &Tensor) {
    let element_bytes = match tensor.dtype() {
        DType::F32 | DType::I32 => 4,
        DType::F64 | DType::I64 | DType::C32 => 8,
        DType::C64 => 16,
        DType::Bool => 1,
        _ => 0,
    };
    let bytes = tensor.shape().iter().product::<usize>() * element_bytes;
    GRADIENT_STORE_COPIES.with(|cell| {
        let (calls, total) = cell.get();
        cell.set((calls + 1, total + bytes as u64));
    });
}

/// Calls and bytes of gradient copies made by `backward` when it stores a
/// leaf's first gradient, on the current thread (tenferro-rs#2781).
///
/// Test and benchmark instrumentation, counted at the copy; not stable API.
#[doc(hidden)]
#[must_use]
pub fn eager_gradient_store_copy_counts() -> (u64, u64) {
    GRADIENT_STORE_COPIES.with(std::cell::Cell::get)
}

thread_local! {
    static BACKWARD_SLOT_LOOKUPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn count_backward_slot_lookup() {
    BACKWARD_SLOT_LOOKUPS.with(|cell| cell.set(cell.get() + 1));
}

/// Gradient-slot lookups made by `backward` while selecting its target leaves,
/// on the current thread (tenferro-rs#2780): one per reachable owned leaf,
/// independent of how many unrelated tensors are alive.
///
/// Test and benchmark instrumentation, counted at the lookup; not stable API.
#[doc(hidden)]
#[must_use]
pub fn eager_backward_slot_lookup_count() -> u64 {
    BACKWARD_SLOT_LOOKUPS.with(std::cell::Cell::get)
}

thread_local! {
    static REGISTRY_LOCKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_eager_registry_lock() {
    REGISTRY_LOCKS.with(|cell| cell.set(cell.get() + 1));
}

/// Acquisitions of the AD registry lock on the current thread
/// (tenferro-rs#2780): one per tracked result and one per `backward` walk, not
/// one per map.
///
/// Test instrumentation, not stable API. The counter only increments under
/// `#[cfg(test)]` of `tenferro-ad`, so it always returns 0 from any other target.
#[doc(hidden)]
#[must_use]
pub fn eager_registry_lock_count() -> u64 {
    REGISTRY_LOCKS.with(std::cell::Cell::get)
}
