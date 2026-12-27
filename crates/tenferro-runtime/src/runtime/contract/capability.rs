use std::any::Any;
use std::fmt;
use std::sync::Arc;

use crate::program::SemanticOperationView;
use crate::runtime::contract::specialization::InputCoverage;
use crate::runtime::machinery::preparation::PreparedSubprograms;
use crate::ExtensionCacheStore;
use tenferro_tensor::{Dest, DestMode, Engine, Tensor, TensorRead, TensorWrite};

use crate::runtime::{
    ExecutionContextIdentity, ExecutionContextMismatch, InputSignature, MinimumInputRequirements,
    PrepareError, PrepareOptionsKey, PreparedOperationBinding, ResolvedPlanningConfig,
    ResolvedProgramPlacement, SpecializationProjection, SpecializationRequirements,
    UnsupportedReason,
};

/// Immutable metadata for a prepared provider operation.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::PreparedOperation;
///
/// fn accepts_prepared_operation(_: Option<&dyn PreparedOperation>) {}
/// let _ = accepts_prepared_operation;
/// ```
pub trait PreparedOperation: fmt::Debug + Send + Sync + 'static {
    /// Return the runtime-created binding carried by this operation.
    fn binding(&self) -> &PreparedOperationBinding;
    /// Return logical heap bytes owned exclusively by this operation.
    ///
    /// The specialization projection belongs to the prepared program, not to
    /// its operations: do not keep a copy, and do not count it here.
    fn retained_bytes(&self) -> usize;
}

/// Execution bridge an extension provider attaches to a prepared operation.
///
/// An extension provider returns a [`PreparedOperationPlan::executable`] plan
/// whose executor implements this trait. The runtime decides when and on which
/// engine the executor runs; the provider only supplies the work. Most
/// extensions get an implementation from `define_extension_runtime!`
/// (re-exported as `tenferro_runtime::extension::define_extension_runtime`),
/// and implement the trait by hand only when they need control the macro does
/// not give, as `tenferro-ext-sparse` does.
///
/// Metadata stays on [`PreparedOperation`]; this trait carries only
/// execution. Inputs are borrowed [`TensorRead`]s that live for the call, and
/// the executor must not keep them or the engine past it.
///
/// # Examples
///
/// An executor that returns a copy of its single `f64` input, run directly with
/// an erased context and a cache store:
///
/// ```
/// use std::sync::Arc;
/// use tenferro_runtime::{
///     ErasedExecutionContext, ExtensionCacheStore, PreparedOperationExecutor,
///     PreparedOperationExecutorHandle, Tensor, TensorRead,
/// };
///
/// #[derive(Debug)]
/// struct CopyExecutor;
///
/// impl PreparedOperationExecutor for CopyExecutor {
///     fn execute(
///         &self,
///         _context: &mut ErasedExecutionContext<'_>,
///         _extension_caches: &mut ExtensionCacheStore,
///         inputs: &[TensorRead<'_>],
///     ) -> tenferro_runtime::Result<Vec<Tensor>> {
///         let input = &inputs[0];
///         let values = input.as_slice::<f64>()?.to_vec();
///         Ok(vec![Tensor::from_vec_col_major(input.shape().to_vec(), values)?])
///     }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let executor: PreparedOperationExecutorHandle = Arc::new(CopyExecutor);
/// let x = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
/// let mut engine_state = 0_u64;
/// let mut context = ErasedExecutionContext::new(&mut engine_state);
/// let mut caches = ExtensionCacheStore::new();
///
/// let outputs = executor.execute(&mut context, &mut caches, &[TensorRead::from_tensor(&x)])?;
/// assert_eq!(outputs[0].as_slice::<f64>()?, &[1.0, 2.0, 3.0]);
/// assert!(executor.destination_modes().is_empty());
/// assert!(!executor.supports_borrowed_engine());
/// # Ok(())
/// # }
/// ```
pub trait PreparedOperationExecutor: fmt::Debug + Send + Sync + 'static {
    /// Execute this prepared operation using a runtime-owned erased backend
    /// context and extension cache store.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] when the prepared operation is not executable for the
    /// supplied context, input reads are invalid, or backend execution fails.
    fn execute(
        &self,
        context: &mut ErasedExecutionContext<'_>,
        extension_caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> crate::Result<Vec<Tensor>>;

    /// Declare the destination update modes for the lifetime of this plan.
    ///
    /// # Examples
    ///
    #[doc = include_str!("../machinery/extension_destination/example.md")]
    fn destination_modes(&self) -> &[DestMode] {
        &[]
    }

    /// Execute synchronously with a validated, exclusively borrowed destination.
    ///
    /// The callback writes into the supplied storage and must honor its
    /// declared update mode. The buffer borrows expire at the end of the call.
    ///
    /// # Examples
    ///
    #[doc = include_str!("../machinery/extension_destination/example.md")]
    ///
    /// # Errors
    ///
    /// The default returns `Error::Unsupported`. An implementation may
    /// return a typed execution error after it starts updating the destination.
    fn execute_into(
        &self,
        _context: &mut ErasedExecutionContext<'_>,
        _extension_caches: &mut ExtensionCacheStore,
        _inputs: &[TensorRead<'_>],
        _dest: Dest<TensorWrite<'_>>,
    ) -> crate::Result<()> {
        Err(crate::Error::unsupported(
            "prepared_operation.execute_into",
            crate::ErrorPhase::Execution,
            "prepared operation has no destination callback",
        ))
    }

    /// Return whether this prepared operation can execute inside a borrowed
    /// backend session.
    ///
    /// This capability is not the scoped backend-session model that `#2206`
    /// removed; it only says the operation can run on a lent engine and caches.
    ///
    /// The scheduler uses this capability to form a session-compatible
    /// admission region. A false result keeps the operation on the ordinary
    /// backend-owned execution path; it is never silently retried from inside
    /// a session.
    fn supports_borrowed_engine(&self) -> bool {
        false
    }

    /// Whether [`Self::execute`] runs the sub-programs of its operation.
    ///
    /// The runtime refuses, at preparation, an operation that carries
    /// sub-programs when its executor answers `false`, so that no executor
    /// ignores them.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::PreparedOperationExecutor;
    ///
    /// fn runs_subprograms(executor: &dyn PreparedOperationExecutor) -> bool {
    ///     executor.supports_subprograms()
    /// }
    /// ```
    fn supports_subprograms(&self) -> bool {
        false
    }

    /// Execute this prepared operation inside the scheduler-owned session.
    ///
    /// Implementations must use `session` directly and must not reacquire a
    /// backend session. The borrowed session and any operation-local state
    /// must not escape this call.
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// prepared operation has no session-aware execution implementation.
    /// Implementations may return the same typed error when the selected
    /// backend session does not provide the required capability, or any other
    /// typed execution error from the operation itself.
    fn execute_on_borrowed_engine(
        &self,
        _session: &mut dyn Engine,
        _extension_caches: &mut ExtensionCacheStore,
        _inputs: &[TensorRead<'_>],
    ) -> crate::Result<Vec<Tensor>> {
        Err(crate::Error::unsupported(
            "prepared_operation.execute_on_borrowed_engine",
            crate::ErrorPhase::Execution,
            "prepared operation does not support the scheduler-owned backend session",
        ))
    }
}

/// Shared prepared-operation handle.
///
/// # Examples
///
/// ```
/// use std::fmt::Debug;
/// use tenferro_runtime::PreparedOperationHandle;
///
/// fn requires_debug<T: Debug>() {}
/// requires_debug::<PreparedOperationHandle>();
/// ```
pub type PreparedOperationHandle = Arc<dyn PreparedOperation>;

/// Shared handle to a [`PreparedOperationExecutor`].
///
/// [`PreparedOperationPlan::executable`] takes this handle; an extension
/// provider builds it with `Arc::new(executor)`.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use tenferro_runtime::{
///     ErasedExecutionContext, ExtensionCacheStore, PreparedOperationExecutor,
///     PreparedOperationExecutorHandle, Tensor, TensorRead,
/// };
///
/// #[derive(Debug)]
/// struct NoOutputs;
///
/// impl PreparedOperationExecutor for NoOutputs {
///     fn execute(
///         &self,
///         _context: &mut ErasedExecutionContext<'_>,
///         _extension_caches: &mut ExtensionCacheStore,
///         _inputs: &[TensorRead<'_>],
///     ) -> tenferro_runtime::Result<Vec<Tensor>> {
///         Ok(Vec::new())
///     }
/// }
///
/// let handle: PreparedOperationExecutorHandle = Arc::new(NoOutputs);
/// let mut state = ();
/// let outputs = handle
///     .execute(
///         &mut ErasedExecutionContext::new(&mut state),
///         &mut ExtensionCacheStore::new(),
///         &[],
///     )
///     .unwrap();
/// assert!(outputs.is_empty());
/// ```
pub type PreparedOperationExecutorHandle = Arc<dyn PreparedOperationExecutor>;

/// Runtime-owned prepared operation plan with separated metadata and optional
/// execution bridge.
///
/// Core operations are metadata-only because scheduled execution dispatches
/// them through the selected engine's core executor. Extension operations carry
/// an executor bridge for scheduled execution and immediate extension calls.
///
/// # Examples
///
/// ```
/// use std::fmt::Debug;
/// use tenferro_runtime::PreparedOperationPlan;
///
/// fn requires_debug<T: Debug>() {}
/// requires_debug::<PreparedOperationPlan>();
/// ```
#[derive(Clone)]
pub struct PreparedOperationPlan {
    operation: PreparedOperationHandle,
    executor: Option<PreparedOperationExecutorHandle>,
    /// The prepared sub-programs of the operation. The runtime attaches them;
    /// a provider never sees them here.
    subprograms: Option<PreparedSubprograms>,
}

impl fmt::Debug for PreparedOperationPlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedOperationPlan")
            .field("operation", &self.operation)
            .field("has_executor", &self.executor.is_some())
            .finish()
    }
}

impl PreparedOperationPlan {
    pub(in crate::runtime) fn set_subprograms(&mut self, subprograms: PreparedSubprograms) {
        self.subprograms = Some(subprograms);
    }

    pub(in crate::runtime) fn subprograms(&self) -> Option<&PreparedSubprograms> {
        self.subprograms.as_ref()
    }
}

impl PreparedOperationPlan {
    /// Construct a metadata-only prepared operation plan.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{PreparedOperationHandle, PreparedOperationPlan};
    ///
    /// fn provider_handle() -> PreparedOperationHandle {
    ///     unreachable!("example is type-checked but not executed")
    /// }
    ///
    /// if false {
    ///     let plan = PreparedOperationPlan::metadata(provider_handle());
    ///     assert!(plan.executor().is_none());
    /// }
    /// ```
    #[must_use]
    pub fn metadata(operation: PreparedOperationHandle) -> Self {
        Self {
            operation,
            executor: None,
            subprograms: None,
        }
    }

    /// Construct an executable prepared operation plan.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{
    ///     PreparedOperationExecutorHandle, PreparedOperationHandle, PreparedOperationPlan,
    /// };
    ///
    /// fn provider_handle() -> PreparedOperationHandle {
    ///     unreachable!("example is type-checked but not executed")
    /// }
    ///
    /// fn executor_handle() -> PreparedOperationExecutorHandle {
    ///     unreachable!("example is type-checked but not executed")
    /// }
    ///
    /// if false {
    ///     let plan = PreparedOperationPlan::executable(provider_handle(), executor_handle());
    ///     assert!(plan.executor().is_some());
    /// }
    /// ```
    #[must_use]
    pub fn executable(
        operation: PreparedOperationHandle,
        executor: PreparedOperationExecutorHandle,
    ) -> Self {
        Self {
            operation,
            executor: Some(executor),
            subprograms: None,
        }
    }

    /// Return the prepared-operation metadata handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{PreparedOperationHandle, PreparedOperationPlan};
    ///
    /// fn provider_handle() -> PreparedOperationHandle {
    ///     unreachable!("example is type-checked but not executed")
    /// }
    ///
    /// if false {
    ///     let plan = PreparedOperationPlan::metadata(provider_handle());
    ///     let _operation = plan.operation();
    /// }
    /// ```
    #[must_use]
    pub fn operation(&self) -> &PreparedOperationHandle {
        &self.operation
    }

    /// Return the optional prepared-operation executor bridge.
    #[doc(hidden)]
    #[must_use]
    pub fn executor(&self) -> Option<&PreparedOperationExecutorHandle> {
        self.executor.as_ref()
    }

    /// Return the runtime-created binding carried by the metadata operation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{PreparedOperationHandle, PreparedOperationPlan};
    ///
    /// fn provider_handle() -> PreparedOperationHandle {
    ///     unreachable!("example is type-checked but not executed")
    /// }
    ///
    /// if false {
    ///     let plan = PreparedOperationPlan::metadata(provider_handle());
    ///     let _binding = plan.binding();
    /// }
    /// ```
    #[must_use]
    pub fn binding(&self) -> &PreparedOperationBinding {
        self.operation.binding()
    }

    /// Return logical heap bytes owned by metadata and executor handles.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{PreparedOperationHandle, PreparedOperationPlan};
    ///
    /// fn provider_handle() -> PreparedOperationHandle {
    ///     unreachable!("example is type-checked but not executed")
    /// }
    ///
    /// if false {
    ///     let plan = PreparedOperationPlan::metadata(provider_handle());
    ///     let _bytes = plan.retained_bytes();
    /// }
    /// ```
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.operation.retained_bytes()
    }
}

/// Result of asking a provider to prepare an operation.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{CoreCapabilityKind, PrepareCapability, UnsupportedReason};
///
/// let capability = PrepareCapability::Unsupported(UnsupportedReason::MissingCapability {
///     capability: CoreCapabilityKind::Elementwise,
/// });
/// assert!(matches!(capability, PrepareCapability::Unsupported { .. }));
/// ```
#[derive(Clone, Debug)]
pub enum PrepareCapability {
    /// Provider returned an immutable prepared operation.
    Prepared(PreparedOperationPlan),
    /// Provider requires a wider specialization before it can prepare.
    NeedsSpecialization(SpecializationRequirements),
    /// Provider does not support this request.
    Unsupported(UnsupportedReason),
}

/// Type-erased execution context with a checked identity.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{ErasedExecutionContext, ExecutionContextIdentity};
///
/// let mut value = 1_u64;
/// let erased = ErasedExecutionContext::new(&mut value);
/// assert_eq!(erased.identity(), ExecutionContextIdentity::of::<u64>());
/// ```
pub struct ErasedExecutionContext<'a> {
    identity: ExecutionContextIdentity,
    value: &'a mut dyn Any,
    subprograms: PreparedSubprograms,
}

impl<'a> ErasedExecutionContext<'a> {
    /// Erase a concrete execution context while retaining its type identity.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::ErasedExecutionContext;
    ///
    /// let mut value = 1_u64;
    /// let erased = ErasedExecutionContext::new(&mut value);
    /// assert_eq!(erased.identity().type_name(), std::any::type_name::<u64>());
    /// ```
    pub fn new<T: 'static>(value: &'a mut T) -> Self {
        Self {
            identity: ExecutionContextIdentity::of::<T>(),
            value,
            subprograms: PreparedSubprograms::default(),
        }
    }

    /// Return the stored execution-context type identity.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ErasedExecutionContext, ExecutionContextIdentity};
    ///
    /// let mut value = 1_u64;
    /// let erased = ErasedExecutionContext::new(&mut value);
    /// assert_eq!(erased.identity(), ExecutionContextIdentity::of::<u64>());
    /// ```
    /// Wrap an engine already erased to `dyn Any`, with the identity of its
    /// concrete type.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ErasedExecutionContext, ExecutionContextIdentity};
    ///
    /// let mut value = 7_u32;
    /// let context = ErasedExecutionContext::from_dyn(ExecutionContextIdentity::of::<u32>(), &mut value);
    /// assert_eq!(context.identity(), ExecutionContextIdentity::of::<u32>());
    /// ```
    pub fn from_dyn(identity: ExecutionContextIdentity, value: &'a mut dyn Any) -> Self {
        Self {
            identity,
            value,
            subprograms: PreparedSubprograms::default(),
        }
    }

    pub fn identity(&self) -> ExecutionContextIdentity {
        self.identity
    }

    /// The prepared sub-programs of the operation being executed, empty for an
    /// operation without any.
    ///
    /// An executor passes them to
    /// [`crate::ExtensionExecutionContext::with_subprograms`];
    /// `define_extension_runtime!` does so for `execute_with_subprograms`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::ErasedExecutionContext;
    ///
    /// let mut engine = 0_u8;
    /// let context = ErasedExecutionContext::new(&mut engine);
    /// assert!(context.prepared_subprograms().is_empty());
    /// ```
    #[must_use]
    pub fn prepared_subprograms(&self) -> PreparedSubprograms {
        self.subprograms.clone()
    }

    pub(in crate::runtime) fn set_subprograms(&mut self, subprograms: PreparedSubprograms) {
        self.subprograms = subprograms;
    }

    /// Downcast to the requested execution-context type after checking identity.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::{ErasedExecutionContext, ExecutionContextIdentity};
    ///
    /// let mut value = 1_u64;
    /// let mut erased = ErasedExecutionContext::new(&mut value);
    /// *erased.downcast_mut::<u64>(ExecutionContextIdentity::of::<u64>())? = 2;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ExecutionContextMismatch`] when the stored identity, supplied
    /// expected identity, and requested type do not all agree.
    pub fn downcast_mut<T: 'static>(
        &mut self,
        expected: ExecutionContextIdentity,
    ) -> Result<&mut T, ExecutionContextMismatch> {
        let requested = ExecutionContextIdentity::of::<T>();
        if requested != expected {
            return Err(ExecutionContextMismatch {
                expected: requested,
                actual: self.identity,
            });
        }
        if self.identity != expected {
            return Err(ExecutionContextMismatch {
                expected,
                actual: self.identity,
            });
        }
        self.value
            .downcast_mut::<T>()
            .ok_or(ExecutionContextMismatch {
                expected,
                actual: self.identity,
            })
    }
}

impl fmt::Debug for ErasedExecutionContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ErasedExecutionContext")
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}

/// Runtime-created borrowed context passed to direct core providers.
///
/// # Examples
///
/// ```
/// use std::fmt::Debug;
/// use tenferro_runtime::CorePrepareContext;
///
/// fn requires_debug<T: Debug>() {}
/// requires_debug::<CorePrepareContext<'_>>();
/// ```
pub struct CorePrepareContext<'a> {
    binding: &'a PreparedOperationBinding,
    inputs: &'a InputSignature,
    resolved_placement: &'a ResolvedProgramPlacement,
    planning: &'a ResolvedPlanningConfig,
    prepare_options_key: &'a PrepareOptionsKey,
    specialization: &'a SpecializationProjection,
    coverage: InputCoverage,
}

impl<'a> CorePrepareContext<'a> {
    #[allow(dead_code)]
    pub(crate) fn new(
        binding: &'a PreparedOperationBinding,
        inputs: &'a InputSignature,
        resolved_placement: &'a ResolvedProgramPlacement,
        planning: &'a ResolvedPlanningConfig,
        prepare_options_key: &'a PrepareOptionsKey,
        specialization: &'a SpecializationProjection,
        coverage: InputCoverage,
    ) -> Self {
        Self {
            binding,
            inputs,
            resolved_placement,
            planning,
            prepare_options_key,
            specialization,
            coverage,
        }
    }

    /// Return the runtime-created binding.
    pub fn binding(&self) -> &'a PreparedOperationBinding {
        self.binding
    }

    /// Return value-free input metadata.
    pub fn inputs(&self) -> &'a InputSignature {
        self.inputs
    }

    /// Return the selected program placement.
    pub fn resolved_placement(&self) -> &'a ResolvedProgramPlacement {
        self.resolved_placement
    }

    /// Return resolved planning policy.
    pub fn planning(&self) -> &'a ResolvedPlanningConfig {
        self.planning
    }

    /// Return the normalized prepare-options key.
    pub fn prepare_options_key(&self) -> &'a PrepareOptionsKey {
        self.prepare_options_key
    }

    /// Return the concrete specialization projection.
    pub fn specialization(&self) -> &'a SpecializationProjection {
        self.specialization
    }

    /// Return the wider requirements a provider must ask for when some input
    /// does not meet `minimum`, or `None` when every input already does.
    ///
    /// A provider returns `Some` requirements as
    /// [`PrepareCapability::NeedsSpecialization`]. The `None` answer costs no
    /// per-input work, so it is the call every operation can afford.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{
    ///     CorePrepareContext, MinimumInputRequirements, PrepareCapability, PrepareError,
    /// };
    ///
    /// fn needs_dtypes(
    ///     context: &CorePrepareContext<'_>,
    /// ) -> Result<Option<PrepareCapability>, PrepareError> {
    ///     let minimum = MinimumInputRequirements::new().with_dtype();
    ///     Ok(context
    ///         .widen_for(minimum)?
    ///         .map(PrepareCapability::NeedsSpecialization))
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`PrepareError::Specialization`] when an input's rank does not
    /// fit the axis type of the widened requirements.
    pub fn widen_for(
        &self,
        minimum: MinimumInputRequirements,
    ) -> Result<Option<SpecializationRequirements>, PrepareError> {
        if self.coverage.covers(minimum) {
            return Ok(None);
        }
        self.specialization
            .requirements()
            .widened(minimum, self.inputs)
            .map(Some)
            .map_err(|source| PrepareError::Specialization { source })
    }
}

impl fmt::Debug for CorePrepareContext<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CorePrepareContext")
            .field("binding", self.binding)
            .field("inputs", &self.inputs.entries().len())
            .field("resolved_placement", self.resolved_placement)
            .field("planning", self.planning)
            .field("prepare_options_key", self.prepare_options_key)
            .field("specialization", self.specialization)
            .finish()
    }
}

macro_rules! request_type {
    ($name:ident) => {
        /// Runtime-created direct core preparation request.
        pub struct $name<'a> {
            operation: SemanticOperationView<'a>,
            context: &'a CorePrepareContext<'a>,
        }

        impl<'a> $name<'a> {
            #[allow(dead_code)]
            pub(crate) fn new(
                operation: SemanticOperationView<'a>,
                context: &'a CorePrepareContext<'a>,
            ) -> Self {
                Self { operation, context }
            }

            /// Return the immutable semantic operation view.
            pub fn operation(&self) -> SemanticOperationView<'a> {
                self.operation
            }

            /// Return the shared runtime preparation context.
            pub fn context(&self) -> &'a CorePrepareContext<'a> {
                self.context
            }
        }

        impl fmt::Debug for $name<'_> {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter
                    .debug_struct(stringify!($name))
                    .field("operation", &self.operation)
                    .field("context", &self.context)
                    .finish()
            }
        }
    };
}

request_type!(ElementwisePrepareRequest);
request_type!(ReductionPrepareRequest);
request_type!(IndexingPrepareRequest);
request_type!(DotGeneralPrepareRequest);
request_type!(LayoutPrepareRequest);

/// Direct runtime provider for elementwise core operations.
pub trait ElementwiseRuntime: fmt::Debug + Send + Sync + 'static {
    /// Prepare one elementwise operation.
    ///
    /// # Errors
    ///
    /// Returns [`PrepareError`] when provider preparation fails.
    fn prepare(
        &self,
        request: ElementwisePrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError>;

    /// Largest number of distinct external inputs one fused elementwise region
    /// may read on this engine, or `None` when the engine has no such limit.
    ///
    /// The prepared planner does not plan a region above this limit, so the
    /// region runs instruction by instruction without a fusion attempt that the
    /// backend would decline anyway. The default is `None`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::CpuEngine;
    ///
    /// // The CPU engine registration exposes its own fused-region limit.
    /// let registration = tenferro_cpu::runtime_engine_registration(&CpuEngine::serial())?;
    /// let elementwise = registration.capabilities().elementwise().unwrap();
    /// assert_eq!(elementwise.max_fused_region_inputs(), Some(4));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn max_fused_region_inputs(&self) -> Option<usize> {
        None
    }
}

/// Direct runtime provider for reduction core operations.
pub trait ReductionRuntime: fmt::Debug + Send + Sync + 'static {
    /// Prepare one reduction operation.
    ///
    /// # Errors
    ///
    /// Returns [`PrepareError`] when provider preparation fails.
    fn prepare(
        &self,
        request: ReductionPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError>;
}

/// Direct runtime provider for indexing core operations.
pub trait IndexingRuntime: fmt::Debug + Send + Sync + 'static {
    /// Prepare one indexing operation.
    ///
    /// # Errors
    ///
    /// Returns [`PrepareError`] when provider preparation fails.
    fn prepare(
        &self,
        request: IndexingPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError>;
}

/// Preparation-only direct runtime provider for dot-general operations.
pub trait DotGeneralPreparation: fmt::Debug + Send + Sync + 'static {
    /// Prepare one dot-general operation.
    ///
    /// # Errors
    ///
    /// Returns [`PrepareError`] when provider preparation fails.
    fn prepare(
        &self,
        request: DotGeneralPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError>;
}

/// Direct runtime provider for layout core operations.
pub trait LayoutRuntime: fmt::Debug + Send + Sync + 'static {
    /// Prepare one layout operation.
    ///
    /// # Errors
    ///
    /// Returns [`PrepareError`] when provider preparation fails.
    fn prepare(&self, request: LayoutPrepareRequest<'_>)
        -> Result<PrepareCapability, PrepareError>;

    /// Whether this engine's `*_read` entries consume a strided view in place,
    /// so a metadata-only operation (transpose, reshape, broadcast, slice)
    /// with one reading consumer may become that consumer's input view at
    /// preparation instead of running as its own command (#2226).
    ///
    /// The default is `false`: an engine whose read entries reject or stage a
    /// view keeps every metadata operation as a materializing command, and its
    /// schedule is unchanged.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::CpuEngine;
    ///
    /// // The CPU engine reads views in place for every operation family.
    /// let registration = tenferro_cpu::runtime_engine_registration(&CpuEngine::serial())?;
    /// let layout = registration.capabilities().layout().unwrap();
    /// assert!(layout.folds_metadata_views());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn folds_metadata_views(&self) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug)]
enum ReservedSubgraphSlot {}

/// Direct core capability slots captured by a runtime snapshot.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::CoreCapabilityBundle;
///
/// assert!(CoreCapabilityBundle::builder().build().elementwise().is_none());
/// ```
#[derive(Clone, Default)]
pub struct CoreCapabilityBundle {
    elementwise: Option<Arc<dyn ElementwiseRuntime>>,
    reduction: Option<Arc<dyn ReductionRuntime>>,
    indexing: Option<Arc<dyn IndexingRuntime>>,
    dot_general: Option<Arc<dyn DotGeneralPreparation>>,
    layout: Option<Arc<dyn LayoutRuntime>>,
    reserved_subgraph: Option<ReservedSubgraphSlot>,
}

impl CoreCapabilityBundle {
    /// Return an empty direct-capability builder.
    pub fn builder() -> CoreCapabilityBundleBuilder {
        CoreCapabilityBundleBuilder::new()
    }

    /// Return the elementwise provider slot.
    pub fn elementwise(&self) -> Option<&Arc<dyn ElementwiseRuntime>> {
        self.elementwise.as_ref()
    }

    /// Return the reduction provider slot.
    pub fn reduction(&self) -> Option<&Arc<dyn ReductionRuntime>> {
        self.reduction.as_ref()
    }

    /// Return the indexing provider slot.
    pub fn indexing(&self) -> Option<&Arc<dyn IndexingRuntime>> {
        self.indexing.as_ref()
    }

    /// Return the dot-general preparation slot.
    pub fn dot_general(&self) -> Option<&Arc<dyn DotGeneralPreparation>> {
        self.dot_general.as_ref()
    }

    /// Return the layout provider slot.
    pub fn layout(&self) -> Option<&Arc<dyn LayoutRuntime>> {
        self.layout.as_ref()
    }
}

impl fmt::Debug for CoreCapabilityBundle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CoreCapabilityBundle")
            .field("elementwise", &self.elementwise.is_some())
            .field("reduction", &self.reduction.is_some())
            .field("indexing", &self.indexing.is_some())
            .field("dot_general", &self.dot_general.is_some())
            .field("layout", &self.layout.is_some())
            .field("reserved_subgraph", &self.reserved_subgraph.is_some())
            .finish()
    }
}

/// Builder for direct core capability slots.
///
/// Setters replace any previous value for the same slot and therefore are
/// infallible.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::CoreCapabilityBundleBuilder;
///
/// assert!(CoreCapabilityBundleBuilder::new().build().layout().is_none());
/// ```
#[derive(Clone, Default)]
pub struct CoreCapabilityBundleBuilder {
    elementwise: Option<Arc<dyn ElementwiseRuntime>>,
    reduction: Option<Arc<dyn ReductionRuntime>>,
    indexing: Option<Arc<dyn IndexingRuntime>>,
    dot_general: Option<Arc<dyn DotGeneralPreparation>>,
    layout: Option<Arc<dyn LayoutRuntime>>,
}

impl CoreCapabilityBundleBuilder {
    /// Return an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set or replace the elementwise slot.
    pub fn elementwise(&mut self, capability: Arc<dyn ElementwiseRuntime>) -> &mut Self {
        self.elementwise = Some(capability);
        self
    }

    /// Set or replace the reduction slot.
    pub fn reduction(&mut self, capability: Arc<dyn ReductionRuntime>) -> &mut Self {
        self.reduction = Some(capability);
        self
    }

    /// Set or replace the indexing slot.
    pub fn indexing(&mut self, capability: Arc<dyn IndexingRuntime>) -> &mut Self {
        self.indexing = Some(capability);
        self
    }

    /// Set or replace the dot-general preparation slot.
    pub fn dot_general(&mut self, capability: Arc<dyn DotGeneralPreparation>) -> &mut Self {
        self.dot_general = Some(capability);
        self
    }

    /// Set or replace the layout slot.
    pub fn layout(&mut self, capability: Arc<dyn LayoutRuntime>) -> &mut Self {
        self.layout = Some(capability);
        self
    }

    /// Build an immutable capability bundle.
    pub fn build(self) -> CoreCapabilityBundle {
        CoreCapabilityBundle {
            elementwise: self.elementwise,
            reduction: self.reduction,
            indexing: self.indexing,
            dot_general: self.dot_general,
            layout: self.layout,
            reserved_subgraph: None,
        }
    }
}

impl fmt::Debug for CoreCapabilityBundleBuilder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CoreCapabilityBundleBuilder")
            .field("elementwise", &self.elementwise.is_some())
            .field("reduction", &self.reduction.is_some())
            .field("indexing", &self.indexing.is_some())
            .field("dot_general", &self.dot_general.is_some())
            .field("layout", &self.layout.is_some())
            .finish()
    }
}
