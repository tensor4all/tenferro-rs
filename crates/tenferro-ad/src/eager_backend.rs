//! Engine-kind registration for the eager runtime and the session-free host
//! read used by leaf construction. It also names the engine target an eager extension runs on.

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(test)]
use std::sync::Arc;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{
    EngineId, EngineRegistration, EngineTarget, Error, ErrorPhase, ExecutionContextIdentity,
    ExecutionEngine, Runtime, RuntimeConfigError,
};
#[cfg(test)]
use tenferro_tensor::{
    CompareDir, DotGeneralConfig, ElementwiseReadOp, Engine, GatherConfig, PadConfig,
    ScatterConfig, SliceConfig, TensorAnalytic, TensorBuffer, TensorDeviceTransfer, TensorDot,
    TensorElementwise, TensorFusion, TensorIndexing, TensorReduction, TensorStructural,
    TensorWrite,
};
use tenferro_tensor::{DType, MemoryKind, Result as TensorResult, Tensor, TensorRead};

/// Copy an owned host read into a fresh compact host tensor, or `None` when the
/// CPU engine's host clone would refuse it.
///
/// This mirrors `tenferro-cpu`'s `clone_host_tensor_read` acceptance: host
/// placement and a preset scalar. Everything else — a view read, a
/// backend-family buffer, a device or managed placement, a caller-owned external
/// scalar — needs an engine, where that engine reports its own typed error.
pub(crate) fn cpu_host_owned_read(input: &TensorRead<'_>) -> Option<TensorResult<Tensor>> {
    if !matches!(input, TensorRead::Tensor(_))
        || input.backend_family().is_some()
        || !matches!(
            input.placement().memory_kind,
            MemoryKind::PinnedHost | MemoryKind::UnpinnedHost
        )
        || matches!(input.dtype(), DType::External(_))
    {
        return None;
    }
    // The guard above already refused a caller-owned payload, the only read with
    // no preset view; mapping keeps that refusal a `None` should the guard move.
    input.clone().tensor_view().map(|view| {
        view.duplicate()
            .map(crate::eager_materialization::cpu_host_owned_read)
    })
}

/// The runtime registration for the kind of `engine`, or `None` for an engine
/// kind the eager runtime cannot register by itself.
///
/// The registration carries only immutable preparation metadata; the engine
/// itself is never stored.
pub(crate) fn engine_kind_registration(
    engine: &mut dyn ExecutionEngine,
) -> Option<Result<EngineRegistration, RuntimeConfigError>> {
    let engine_id = engine.target().engine_id().clone();
    if let Some(cpu) = engine.as_any_mut().downcast_mut::<CpuEngine>() {
        return Some(tenferro_cpu::runtime_engine_registration_with_id(
            cpu, engine_id,
        ));
    }
    #[cfg(feature = "cuda")]
    if let Some(cuda) = engine
        .as_any_mut()
        .downcast_mut::<tenferro_gpu::cuda::CudaEngine>()
    {
        return Some(tenferro_gpu::cuda::cuda_runtime_engine_registration(cuda));
    }
    None
}

/// The typed rejection for an engine kind the eager runtime cannot register.
///
/// The engine id is part of the message because the decision is made from the
/// concrete engine type, not from the id: a foreign engine can report any id it
/// likes, and the diagnostic must say which engine was refused.
pub(crate) fn unregisterable_engine_error(engine_id: &EngineId) -> crate::Error {
    crate::Error::unsupported(
        "EagerRuntime::ensure_engine",
        crate::ErrorPhase::Execution,
        format!("engine id {engine_id:?} is not a registerable eager engine kind"),
    )
}

/// Backend kind of the engine an eager runtime selected for an extension.
///
/// An extension's module factory matches on it to build the module for the
/// right engine type. The enum is closed and both variants are always present,
/// so a factory's match stays exhaustive regardless of which crate's features
/// Cargo unifies. A factory built without its own `cuda` feature still handles
/// [`Self::Cuda`], rejecting that backend with an unsupported error instead of
/// omitting the arm.
///
/// # Examples
///
/// ```rust
/// use tenferro_ad::extension::EagerExtensionBackendKind;
///
/// fn describe(kind: EagerExtensionBackendKind) -> &'static str {
///     match kind {
///         EagerExtensionBackendKind::Cpu => "cpu",
///         EagerExtensionBackendKind::Cuda => "cuda",
///     }
/// }
/// assert_eq!(describe(EagerExtensionBackendKind::Cpu), "cpu");
/// assert_eq!(describe(EagerExtensionBackendKind::Cuda), "cuda");
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EagerExtensionBackendKind {
    /// The eager runtime owns a CPU backend.
    Cpu,
    /// The eager runtime owns a CUDA backend.
    Cuda,
}

/// Exact engine target the eager runtime selected for an extension call.
///
/// Only the eager runtime creates a target: the targeted entry points
/// ([`crate::extension::apply_eager_with_targeted_extension_in_session`],
/// [`crate::extension::prepare_eager_in_place_input`]) resolve it from the
/// session's engine and hand it to the extension's module factory, which
/// builds the module for [`Self::engine_id`] according to
/// [`Self::backend_kind`].
///
/// # Examples
///
/// ```rust
/// use tenferro_ad::extension::{prepare_eager_in_place_input, EagerExtensionBackendKind};
/// use tenferro_ad::{EagerRuntime, Error, ErrorPhase, Tensor};
/// use tenferro_cpu::CpuEngine;
///
/// let runtime = EagerRuntime::new()?;
/// let x = runtime.constant_from(Tensor::from_vec_col_major([1], vec![1.0_f64])?)?;
/// let mut seen = None;
/// let refused = runtime.with_eager_session(&mut CpuEngine::serial(), |s| {
///     prepare_eager_in_place_input(s, &x, "example.family.v1", |target| {
///         seen = Some((target.engine_id().clone(), target.backend_kind()));
///         Err(Error::runtime_state("example", ErrorPhase::Execution, "no module"))
///     })
/// });
/// assert!(refused.is_err());
/// let (engine_id, kind) = seen.expect("the factory saw the target");
/// assert_eq!(engine_id, tenferro_cpu::runtime_engine_id()?);
/// assert_eq!(kind, EagerExtensionBackendKind::Cpu);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EagerExtensionTarget {
    /// Exact runtime engine selected for this eager context.
    pub(crate) engine_id: tenferro_runtime::EngineId,
    /// Backend kind selected for this eager context.
    pub(crate) backend_kind: EagerExtensionBackendKind,
}

impl EagerExtensionTarget {
    /// The runtime engine the extension module must serve.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::extension::{prepare_eager_in_place_input, EagerExtensionTarget};
    /// use tenferro_ad::{EagerRuntime, Error, ErrorPhase, Tensor};
    /// use tenferro_cpu::CpuEngine;
    ///
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major([1], vec![1.0_f64])?)?;
    /// let mut seen = None;
    /// let refused = runtime.with_eager_session(&mut CpuEngine::serial(), |session| {
    ///     prepare_eager_in_place_input(
    ///         session,
    ///         &x,
    ///         "example.family.v1",
    ///         |target: EagerExtensionTarget| {
    ///             seen = Some(target.engine_id().clone());
    ///             Err(Error::runtime_state("example", ErrorPhase::Execution, "no module"))
    ///         },
    ///     )
    /// });
    /// assert!(refused.is_err());
    /// assert_eq!(seen, Some(tenferro_cpu::runtime_engine_id()?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn engine_id(&self) -> &tenferro_runtime::EngineId {
        &self.engine_id
    }

    /// The backend kind of [`Self::engine_id`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::extension::{
    ///     prepare_eager_in_place_input, EagerExtensionBackendKind, EagerExtensionTarget,
    /// };
    /// use tenferro_ad::{EagerRuntime, Error, ErrorPhase, Tensor};
    /// use tenferro_cpu::CpuEngine;
    ///
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major([1], vec![1.0_f64])?)?;
    /// let mut seen = None;
    /// let refused = runtime.with_eager_session(&mut CpuEngine::serial(), |session| {
    ///     prepare_eager_in_place_input(
    ///         session,
    ///         &x,
    ///         "example.family.v1",
    ///         |target: EagerExtensionTarget| {
    ///             seen = Some(target.backend_kind());
    ///             Err(Error::runtime_state("example", ErrorPhase::Execution, "no module"))
    ///         },
    ///     )
    /// });
    /// assert!(refused.is_err());
    /// assert_eq!(seen, Some(EagerExtensionBackendKind::Cpu));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn backend_kind(&self) -> EagerExtensionBackendKind {
        self.backend_kind
    }

    /// Consume the target and return its engine id, for a module constructor
    /// that takes the id by value.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::extension::{prepare_eager_in_place_input, EagerExtensionTarget};
    /// use tenferro_ad::{EagerRuntime, Error, ErrorPhase, Tensor};
    /// use tenferro_cpu::CpuEngine;
    ///
    /// let runtime = EagerRuntime::new()?;
    /// let x = runtime.constant_from(Tensor::from_vec_col_major([1], vec![1.0_f64])?)?;
    /// let mut seen = None;
    /// let refused = runtime.with_eager_session(&mut CpuEngine::serial(), |session| {
    ///     prepare_eager_in_place_input(
    ///         session,
    ///         &x,
    ///         "example.family.v1",
    ///         |target: EagerExtensionTarget| {
    ///             seen = Some(target.into_engine_id());
    ///             Err(Error::runtime_state("example", ErrorPhase::Execution, "no module"))
    ///         },
    ///     )
    /// });
    /// assert!(refused.is_err());
    /// assert_eq!(seen, Some(tenferro_cpu::runtime_engine_id()?));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn into_engine_id(self) -> tenferro_runtime::EngineId {
        self.engine_id
    }
}

pub(crate) fn validate_eager_extension_target(
    runtime: &Runtime,
    target: &EagerExtensionTarget,
) -> tenferro_runtime::Result<()> {
    let snapshot = runtime.snapshot().map_err(|source| {
        Error::runtime_state_source(
            "extension::apply_eager_with_extension_session",
            ErrorPhase::Execution,
            source,
        )
    })?;
    if snapshot.engine(&target.engine_id).is_none() {
        return Err(Error::runtime_state_source(
            "extension::apply_eager_with_extension_session",
            ErrorPhase::Execution,
            RuntimeConfigError::MissingEngine {
                engine_id: target.engine_id.clone(),
            },
        ));
    }
    Ok(())
}

/// The eager extension backend kind of an engine target, or `None` for an
/// engine type without eager extension support.
pub(crate) fn eager_extension_backend_kind(
    target: &EngineTarget,
) -> Option<EagerExtensionBackendKind> {
    if target.context_identity() == ExecutionContextIdentity::of::<tenferro_cpu::CpuEngine>() {
        return Some(EagerExtensionBackendKind::Cpu);
    }
    #[cfg(feature = "cuda")]
    if target.context_identity() == ExecutionContextIdentity::of::<tenferro_gpu::cuda::CudaEngine>()
    {
        return Some(EagerExtensionBackendKind::Cuda);
    }
    None
}

#[cfg(test)]
#[derive(Debug)]
pub struct RecordingEngine {
    materializations: Arc<AtomicUsize>,
    cast_read_views: Arc<AtomicUsize>,
    /// Multiply kernels dispatched to this engine, through `mul_read` or
    /// `elementwise_read_into`.
    multiplies: AtomicUsize,
    inner: CpuEngine,
}

#[cfg(test)]
impl RecordingEngine {
    /// A CPU engine that counts `to_contiguous_read` materializations.
    pub(crate) fn new(materializations: Arc<AtomicUsize>) -> Self {
        Self::new_counting(materializations, Arc::new(AtomicUsize::new(0)))
    }

    /// The same engine, also counting `cast_read` calls that receive a borrowed view.
    pub(crate) fn new_counting(
        materializations: Arc<AtomicUsize>,
        cast_read_views: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            materializations,
            cast_read_views,
            multiplies: AtomicUsize::new(0),
            inner: CpuEngine::serial(),
        }
    }

    /// Take the number of multiply kernels dispatched since the last call.
    pub(crate) fn take_multiplies(&self) -> usize {
        self.multiplies.swap(0, Ordering::Relaxed)
    }
}

#[cfg(test)]
impl ExecutionEngine for RecordingEngine {
    fn target(&self) -> tenferro_runtime::EngineTarget {
        self.inner.target()
    }

    fn event_domain_driver(&self) -> std::sync::Arc<dyn tenferro_runtime::EventDomainDriver> {
        self.inner.event_domain_driver()
    }

    fn completes_launches_inline(&self) -> bool {
        self.inner.completes_launches_inline()
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self.inner.as_any_mut()
    }
}

#[cfg(test)]
macro_rules! delegate_recording_backend_methods {
    ($(fn $method:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty;)*) => {
        $(
            fn $method(&mut self, $($arg: $ty),*) -> $ret {
                self.inner.$method($($arg),*)
            }
        )*
    };
}

#[cfg(test)]
macro_rules! delegate_owned_read_methods {
    ($(fn $method:ident($label:literal; $($read:ident),+ $(; $($extra:ident: $extra_ty:ty),*)?);)*) => {
        $(
            fn $method(
                &mut self,
                $($read: TensorRead<'_>,)+
                $($($extra: $extra_ty),*)?
            ) -> TensorResult<Tensor> {
                $(let $read = tenferro_tensor::backend::read_owned_tensor($label, $read)?;)+
                self.inner.$method($(TensorRead::from_tensor($read)),+ $(, $($extra),*)?)
            }
        )*
    };
}

#[cfg(test)]
impl Engine for RecordingEngine {}

#[cfg(test)]
impl TensorElementwise for RecordingEngine {
    fn elementwise_read_into(
        &mut self,
        op: ElementwiseReadOp,
        inputs: &[TensorRead<'_>],
        out: TensorWrite<'_>,
    ) -> TensorResult<()> {
        if op == ElementwiseReadOp::Multiply {
            self.multiplies.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.elementwise_read_into(op, inputs, out)
    }

    fn mul_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor> {
        self.multiplies.fetch_add(1, Ordering::Relaxed);
        self.inner.mul_read(lhs, rhs)
    }
    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    fn add_read(&mut self, lhs: TensorRead<'_>, rhs: TensorRead<'_>) -> TensorResult<Tensor> {
        let lhs = tenferro_tensor::backend::read_owned_tensor("add", lhs)?;
        let rhs = tenferro_tensor::backend::read_owned_tensor("add", rhs)?;
        {
            self.inner
                .add_read(TensorRead::from_tensor(lhs), TensorRead::from_tensor(rhs))
        }
    }

    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    delegate_owned_read_methods! {
        fn sub_read("sub"; lhs, rhs);
        fn neg_read("neg"; input);
        fn conj_read("conj"; input);
        fn div_read("div"; lhs, rhs);
        fn abs_read("abs"; input);
        fn sign_read("sign"; input);
        fn maximum_read("maximum"; lhs, rhs);
        fn minimum_read("minimum"; lhs, rhs);
        fn compare_read("compare"; lhs, rhs; dir: &CompareDir);
        fn select_read("select"; pred, on_true, on_false);
        fn clamp_read("clamp"; input, lower, upper);
    }
}

#[cfg(test)]
impl tenferro_tensor::TensorRandom for RecordingEngine {}

#[cfg(test)]
impl TensorAnalytic for RecordingEngine {
    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    delegate_owned_read_methods! {
        fn exp_read("exp"; input);
        fn log_read("log"; input);
        fn sin_read("sin"; input);
        fn cos_read("cos"; input);
        fn tanh_read("tanh"; input);
        fn sqrt_read("sqrt"; input);
        fn rsqrt_read("rsqrt"; input);
        fn pow_read("pow"; lhs, rhs);
        fn expm1_read("expm1"; input);
        fn log1p_read("log1p"; input);
        fn erf_read("erf"; input);
        fn erfc_read("erfc"; input);
        fn xlogy_read("xlogy"; lhs, rhs);
    }
}

#[cfg(test)]
impl TensorStructural for RecordingEngine {
    fn to_contiguous_read(&mut self, input: TensorRead<'_>) -> TensorResult<Tensor> {
        self.materializations.fetch_add(1, Ordering::Relaxed);
        self.inner.to_contiguous_read(input)
    }

    fn copy_read_into(&mut self, src: TensorRead<'_>, dst: TensorWrite<'_>) -> TensorResult<()> {
        self.inner.copy_read_into(src, dst)
    }

    // #2223: the traced and eager `Convert` both reach this hook. Counting the views it
    // receives is how a test shows the read entry, not a staging entry, served the operand.
    fn cast_read(&mut self, input: TensorRead<'_>, to: DType) -> TensorResult<Tensor> {
        if input.as_tensor().is_none() {
            self.cast_read_views.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.cast_read(input, to)
    }

    delegate_recording_backend_methods! {
        fn transpose_read(input: TensorRead<'_>, perm: &[usize]) -> TensorResult<Tensor>;
        // The read entries that consume a borrowed operand's own layout. Forwarding the
        // read as-is is what the CPU engine itself does, so a caller that stages the view
        // before the hook is the only thing that can raise `to_contiguous_read` here
        // (#2223).
        fn extract_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> TensorResult<Tensor>;
        fn embed_diagonal_read(input: TensorRead<'_>, axis_a: usize, axis_b: usize) -> TensorResult<Tensor>;
        fn tril_read(input: TensorRead<'_>, k: i64) -> TensorResult<Tensor>;
        fn triu_read(input: TensorRead<'_>, k: i64) -> TensorResult<Tensor>;
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly rather than
    // forwarding a view, which would widen the accepted input surface.
    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    delegate_owned_read_methods! {
        fn reshape_read("reshape"; input; shape: &[usize]);
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected borrowed views. Reproduce it explicitly rather than
    // forwarding a view, which would widen the accepted input surface.
    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    delegate_owned_read_methods! {
        fn broadcast_in_dim_read("broadcast_in_dim"; input; shape: &[usize], dims: &[usize]);
    }
}

#[cfg(test)]
impl TensorReduction for RecordingEngine {
    delegate_recording_backend_methods! {
        fn reduce_sum_squares_read(input: TensorRead<'_>, axes: &[usize]) -> TensorResult<Tensor>;
    }

    // The previous read-half default delegated owned tensors to the one-shot
    // method and rejected views, which is not the same as forwarding a view to
    // the inner backend. Reproduce the old default explicitly.
    // Reproduce the previous read-half default: delegate an owned tensor and
    // reject a borrowed view.
    delegate_owned_read_methods! {
        fn reduce_sum_read("reduce_sum"; input; axes: &[usize]);
        fn reduce_prod_read("reduce_prod"; input; axes: &[usize]);
        fn reduce_max_read("reduce_max"; input; axes: &[usize]);
        fn reduce_min_read("reduce_min"; input; axes: &[usize]);
    }
}

#[cfg(test)]
impl TensorIndexing for RecordingEngine {
    delegate_recording_backend_methods! {
        // The read entries that consume a borrowed operand's own layout; see the
        // structural block above for why they forward the read unchanged (#2223).
        fn gather_read(operand: TensorRead<'_>, start_indices: TensorRead<'_>, config: &GatherConfig) -> TensorResult<Tensor>;
        fn scatter_read(operand: TensorRead<'_>, scatter_indices: TensorRead<'_>, updates: TensorRead<'_>, config: &ScatterConfig) -> TensorResult<Tensor>;
        fn slice_read(input: TensorRead<'_>, config: &SliceConfig) -> TensorResult<Tensor>;
        fn dynamic_slice_read(input: TensorRead<'_>, starts: TensorRead<'_>, slice_sizes: &[usize]) -> TensorResult<Tensor>;
        fn dynamic_update_slice_read(operand: TensorRead<'_>, update: TensorRead<'_>, starts: TensorRead<'_>) -> TensorResult<Tensor>;
        fn pad_read(input: TensorRead<'_>, config: &PadConfig) -> TensorResult<Tensor>;
        fn concatenate_read(inputs: &[TensorRead<'_>], axis: usize) -> TensorResult<Tensor>;
        fn reverse_read(input: TensorRead<'_>, axes: &[usize]) -> TensorResult<Tensor>;
    }
}

#[cfg(test)]
impl TensorDot for RecordingEngine {
    delegate_recording_backend_methods! {
        fn dot_general_read(lhs: TensorRead<'_>, rhs: TensorRead<'_>, config: &DotGeneralConfig) -> TensorResult<Tensor>;
    }
}

#[cfg(test)]
impl TensorFusion for RecordingEngine {}
#[cfg(test)]
impl tenferro_tensor::SessionCachedDot for RecordingEngine {}
#[cfg(test)]
impl TensorBuffer for RecordingEngine {}
#[cfg(test)]
impl TensorDeviceTransfer for RecordingEngine {
    delegate_recording_backend_methods! {
        fn download_to_host(tensor: TensorRead<'_>) -> TensorResult<Tensor>;
        fn upload_host_tensor(tensor: TensorRead<'_>) -> TensorResult<Tensor>;
    }
}

#[cfg(test)]
pub(crate) mod tests;
