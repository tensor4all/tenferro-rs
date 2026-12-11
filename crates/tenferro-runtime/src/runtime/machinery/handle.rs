use std::fmt;
#[cfg(test)]
use std::num::NonZeroU64;
use std::sync::Arc;

use tenferro_tensor::TensorRead;

use crate::graph::CompiledGraph;
use crate::program::FrozenProgram;
use crate::runtime::machinery::cache::{PreparedPlanCacheLimits, RuntimeCacheSet};
use crate::runtime::machinery::preparation::{
    PreparedEntryKey, PreparedProgram, PreparedProgramResult,
};
use crate::runtime::machinery::snapshot::{
    install_extension_module_candidate, register_engine_candidate,
    register_transfer_provider_candidate, remove_engine_candidate,
    remove_extension_module_candidate, remove_transfer_provider_candidate,
    replace_engine_candidate, replace_extension_module_candidate, CandidateConfig, RuntimeCore,
    RuntimeReconfiguration,
};
use crate::runtime::{
    EngineId, EngineRegistration, ExecutionPolicy, ExtensionModule, ExtensionModuleId,
    InputSignature, PrepareCapability, PrepareOptions, RuntimeCacheError, RuntimeCacheStats,
    RuntimeConfigError, RuntimeConfigSnapshot, RuntimeEpoch, RuntimeId, RuntimeReconfigureError,
    RuntimeStateError, TransferEndpoint, TransferProvider,
};
use crate::{Error, ErrorPhase};

struct RuntimeState {
    core: RuntimeCore,
    caches: RuntimeCacheSet<PreparedEntryKey, PreparedProgram>,
}

/// Runtime owner for immutable configuration snapshots.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_runtime::Runtime;
///
/// let runtime = Runtime::builder().build()?;
/// assert_eq!(runtime.snapshot()?.engine_count(), 0);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Runtime(Arc<RuntimeState>);

impl Runtime {
    pub(in crate::runtime) fn core(&self) -> &RuntimeCore {
        &self.0.core
    }

    /// Return a consuming runtime configuration builder.
    pub fn builder() -> RuntimeConfigBuilder {
        RuntimeConfigBuilder::new()
    }

    /// Return this runtime's opaque identity.
    pub fn id(&self) -> RuntimeId {
        self.0.core.id()
    }

    /// Clone the current immutable runtime snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeStateError::Poisoned`] when the active snapshot lock was
    /// poisoned by another thread.
    pub fn snapshot(&self) -> Result<Arc<RuntimeConfigSnapshot>, RuntimeStateError> {
        self.0.core.snapshot()
    }

    /// Return the currently published runtime epoch without locking the active
    /// snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeStateError`] only if runtime state invariants have been
    /// violated internally.
    pub fn epoch(&self) -> Result<RuntimeEpoch, RuntimeStateError> {
        self.0.core.epoch()
    }

    /// Return current prepared-plan cache limits.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::Runtime;
    ///
    /// let runtime = Runtime::builder().build()?;
    /// assert_eq!(runtime.prepared_cache_limits()?, Default::default());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeStateError`] when the runtime-owned prepared cache state
    /// cannot be accessed.
    pub fn prepared_cache_limits(&self) -> Result<PreparedPlanCacheLimits, RuntimeStateError> {
        self.0.caches.prepared().limits()
    }

    /// Replace current prepared-plan cache limits and evict retained entries
    /// until the new limits are satisfied.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::num::NonZeroUsize;
    /// use tenferro_runtime::{PreparedPlanCacheLimits, Runtime};
    ///
    /// let runtime = Runtime::builder().build()?;
    /// runtime.set_prepared_cache_limits(PreparedPlanCacheLimits {
    ///     max_entries: NonZeroUsize::new(1).unwrap(),
    ///     max_retained_bytes: NonZeroUsize::new(1024).unwrap(),
    ///     max_in_flight_entries: NonZeroUsize::new(1).unwrap(),
    ///     max_queued_distinct_keys: NonZeroUsize::new(1).unwrap(),
    /// })?;
    /// assert_eq!(runtime.prepared_cache_limits()?.max_entries.get(), 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeStateError`] when the runtime-owned prepared cache state
    /// cannot be accessed.
    pub fn set_prepared_cache_limits(
        &self,
        limits: PreparedPlanCacheLimits,
    ) -> Result<(), RuntimeStateError> {
        self.0.caches.prepared().set_limits(limits)
    }

    /// Clear the runtime-owned prepared-plan cache.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::Runtime;
    ///
    /// let runtime = Runtime::builder().build()?;
    /// runtime.clear_prepared_cache()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeStateError`] when the runtime-owned prepared cache state
    /// cannot be accessed.
    pub fn clear_prepared_cache(&self) -> Result<(), RuntimeStateError> {
        self.0.caches.clear_prepared()
    }

    /// Return aggregate cache statistics for the runtime and registered cache
    /// owners.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::Runtime;
    ///
    /// let runtime = Runtime::builder().build()?;
    /// assert_eq!(runtime.cache_stats()?.prepared_plans.entries, 0);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeCacheError`] when the runtime cache or a registered
    /// cache owner cannot report statistics.
    pub fn cache_stats(&self) -> Result<RuntimeCacheStats, RuntimeCacheError> {
        crate::runtime::machinery::preparation::cache_stats(&self.0.core, &self.0.caches)
    }

    /// Clear runtime-owned prepared plans and all registered engine/extension
    /// cache owners.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_runtime::Runtime;
    ///
    /// let runtime = Runtime::builder().build()?;
    /// runtime.clear_caches()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeCacheError`] when the runtime cache or a registered
    /// cache owner cannot be cleared.
    pub fn clear_caches(&self) -> Result<(), RuntimeCacheError> {
        crate::runtime::machinery::preparation::clear_caches(&self.0.core, &self.0.caches)
    }

    #[allow(
        dead_code,
        reason = "Phase 5 graph execution consumes crate-private prepared programs"
    )]
    pub(crate) fn prepare_for(
        &self,
        frozen: &FrozenProgram,
        signature: &InputSignature,
        options: &PrepareOptions,
    ) -> PreparedProgramResult<Arc<PreparedProgram>> {
        crate::runtime::machinery::preparation::prepare_for(
            &self.0.core,
            &self.0.caches,
            frozen,
            signature,
            options,
        )
    }

    #[cfg(test)]
    pub(crate) fn prepare_compiled_for(
        &self,
        program: &CompiledGraph,
        signature: &InputSignature,
        options: &PrepareOptions,
    ) -> PreparedProgramResult<Arc<PreparedProgram>> {
        crate::runtime::machinery::preparation::prepare_compiled_for(
            &self.0.core,
            &self.0.caches,
            program,
            signature,
            options,
        )
    }

    /// Resolve and prepare a single extension operation for immediate eager
    /// execution against one exact engine, bypassing SemanticProgram planning
    /// and the prepared-program cache.
    ///
    /// Provider selection is pinned to `engine_id` (the eager context's exact
    /// engine); the op is prepared only when that engine is executable, owns
    /// the family's extension slot, and accepts every input signature entry.
    /// Capability resolution happens before any planning fields are built.
    /// Returns [`PrepareCapability::Unsupported`] when `engine_id` is not
    /// registered, is not executable, or has no extension slot for the op's
    /// family so callers may fall back to the compiled path.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::any::Any;
    /// use std::hash::Hasher;
    /// use std::sync::Arc;
    ///
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_ops::ExtensionShapeContext;
    /// use tenferro_runtime::extension::ExtensionOp;
    /// use tenferro_runtime::{
    ///     ExtensionEngine, ExtensionModule, ExtensionModuleError, ExtensionModuleId,
    ///     ExtensionModuleRegistrar, ExtensionPlanningConfig, InputSignature, PrepareCapability,
    ///     PrepareError, PrepareOptions, Runtime, UnsupportedReason, Tensor, TensorRead,
    /// };
    /// use tenferro_tensor::DType;
    ///
    /// #[derive(Debug)]
    /// struct Probe;
    ///
    /// impl ExtensionOp for Probe {
    ///     fn family_id(&self) -> &'static str { "tenferro-tests.immediate-probe.v1" }
    ///     fn payload_hash(&self, _hasher: &mut dyn Hasher) {}
    ///     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool { other.as_any().downcast_ref::<Self>().is_some() }
    ///     fn clone_arc(&self) -> Arc<dyn ExtensionOp> { Arc::new(Self) }
    ///     fn as_any(&self) -> &dyn Any { self }
    ///     fn input_count(&self) -> usize { 1 }
    ///     fn output_count(&self) -> usize { 1 }
    ///     fn infer_output_meta(&self, ctx: &mut ExtensionShapeContext<'_>) -> tenferro_tensor::Result<Vec<(DType, Vec<tenferro_ops::SymDim>)>> {
    ///         Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    ///     }
    /// }
    ///
    /// #[derive(Debug)]
    /// struct Config;
    ///
    /// impl ExtensionPlanningConfig for Config {
    ///     fn family_id(&self) -> &'static str { Probe.family_id() }
    ///     fn as_any(&self) -> &dyn Any { self }
    ///     fn payload_hash(&self, _state: &mut dyn Hasher) {}
    ///     fn payload_eq(&self, other: &dyn ExtensionPlanningConfig) -> bool { other.as_any().downcast_ref::<Self>().is_some() }
    ///     fn retained_bytes(&self) -> usize { 0 }
    /// }
    ///
    /// #[derive(Debug)]
    /// struct Module(ExtensionModuleId);
    ///
    /// impl ExtensionModule for Module {
    ///     fn module_id(&self) -> &ExtensionModuleId { &self.0 }
    ///     fn configure(&self, registrar: &mut ExtensionModuleRegistrar<'_>) -> Result<(), ExtensionModuleError> {
    ///         let Ok(engine_id) = tenferro_cpu::runtime_engine_id() else {
    ///             // Best-effort: an unresolvable engine id keeps the op unsupported.
    ///             return Ok(());
    ///         };
    ///         registrar.register_engine(Arc::new(NoopEngine { engine_id: engine_id.clone() }))?;
    ///         registrar.register_planning_config(engine_id, Arc::new(Config))?;
    ///         Ok(())
    ///     }
    /// }
    ///
    /// #[derive(Debug)]
    /// struct NoopEngine { engine_id: tenferro_runtime::EngineId }
    ///
    /// impl ExtensionEngine for NoopEngine {
    ///     fn family_id(&self) -> &'static str { Probe.family_id() }
    ///     fn engine_id(&self) -> &tenferro_runtime::EngineId { &self.engine_id }
    ///     fn context_identity(&self) -> tenferro_runtime::ExecutionContextIdentity { tenferro_runtime::ExecutionContextIdentity::of::<CpuEngine>() }
    ///     fn prepare(&self, _request: tenferro_runtime::ExtensionPrepareRequest<'_>) -> Result<PrepareCapability, PrepareError> {
    ///         Ok(PrepareCapability::Unsupported(UnsupportedReason::Operation { operation: Probe.family_id() }))
    ///     }
    /// }
    ///
    /// let engine = CpuEngine::serial();
    /// let mut builder = Runtime::builder();
    /// builder.register_engine(tenferro_cpu::runtime_engine_registration(&engine)?)?;
    /// builder.install_extension_module(Arc::new(Module(ExtensionModuleId::new("tenferro-tests.immediate-probe.module")?)))?;
    /// let runtime = builder.build()?;
    /// let tensor = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let signature = InputSignature::from_reads(&[TensorRead::from_tensor(&tensor)])?;
    /// let engine_id = tenferro_cpu::runtime_engine_id()?;
    /// let capability = runtime.prepare_extension_immediate(&engine_id, &Probe, &signature)?;
    /// assert!(matches!(capability, PrepareCapability::Unsupported { .. }));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] when the snapshot cannot be read
    /// or an engine's preparation fails, with the typed
    /// [`PrepareError`](crate::runtime::PrepareError)/[`RuntimeStateError`] source retained.
    pub fn prepare_extension_immediate(
        &self,
        engine_id: &EngineId,
        op: &dyn tenferro_ops::ext_op::ExtensionOp,
        signature: &InputSignature,
    ) -> crate::Result<PrepareCapability> {
        crate::runtime::machinery::preparation::prepare_extension_immediate(
            &self.0.core,
            engine_id,
            op,
            signature,
        )
        .map_err(|source| {
            Error::runtime_state_source(
                "Runtime::prepare_extension_immediate",
                ErrorPhase::Execution,
                source,
            )
        })
    }

    /// Prepare `program` to run on engines described by `targets`.
    ///
    /// Preparation does the expensive checks and decisions once: it places
    /// each part of the program on one of the targets, plans fusion for those
    /// targets, and records what each target slot requires. The prepared
    /// program holds no engine; [`Self::run`] binds slot `i` to the `i`-th
    /// engine it receives. Pass the inputs (or none, to use the graph's bound
    /// tensors) whose shapes, types, layouts and memory the program will run on.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{EngineTarget, Prepared, Runtime, TracedTensor, GraphCompiler};
    ///
    /// fn prepare_for(
    ///     runtime: &Runtime,
    ///     x: &TracedTensor,
    ///     target: EngineTarget,
    /// ) -> tenferro_runtime::Result<Prepared> {
    ///     let program = GraphCompiler::new().compile(&[x], &[])?;
    ///     runtime.prepare(&program, &[], &[target])
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::InvalidArgument`] when `targets` is empty or names
    /// an engine twice, [`crate::Error::RuntimeState`] when a target names an
    /// engine this runtime has not registered or reports a different context
    /// identity than its registration, metadata validation errors for inputs
    /// that do not match the graph, and preparation failures (no eligible
    /// engine, missing ingress or transfer route) with the typed
    /// [`crate::PrepareError`] source retained.
    pub fn prepare(
        &self,
        program: &CompiledGraph,
        inputs: &[TensorRead<'_>],
        targets: &[crate::runtime::EngineTarget],
    ) -> crate::Result<crate::runtime::Prepared> {
        crate::runtime::machinery::execution::prepare(
            &self.0.core,
            &self.0.caches,
            program,
            inputs,
            targets,
        )
    }

    /// Run a prepared program on the engines passed in.
    ///
    /// Slot `i` of `prepared` runs on `engines[i]`; every engine must report
    /// the target the program was prepared for. On a CPU engine the call returns
    /// when the work is done. On a GPU engine it returns once the work is queued
    /// and no longer reads caller memory that could change; later work on the
    /// same engine runs after it in stream order. An output that is one of the
    /// inputs, or a view of one, is returned borrowed; every other output is a
    /// new compact tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ExecutionEngine, Output, Prepared, Runtime};
    /// use tenferro_tensor::TensorRead;
    ///
    /// fn run_on<'a>(
    ///     runtime: &Runtime,
    ///     engine: &mut dyn ExecutionEngine,
    ///     prepared: &'a Prepared,
    ///     inputs: &[TensorRead<'a>],
    /// ) -> tenferro_runtime::Result<Vec<Output<'a>>> {
    ///     runtime.run(&mut [engine], prepared, inputs)
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] when `prepared` belongs to another
    /// runtime or a stale epoch, [`crate::Error::InvalidArgument`] when the
    /// engines do not match the prepared targets, metadata validation errors for
    /// mismatched inputs, and the engines' own execution errors.
    pub fn run<'a>(
        &self,
        engines: &mut [&mut dyn crate::runtime::ExecutionEngine],
        prepared: &'a crate::runtime::Prepared,
        inputs: &[TensorRead<'a>],
    ) -> crate::Result<Vec<crate::runtime::Output<'a>>> {
        crate::runtime::machinery::execution::run(&self.0.core, engines, prepared, inputs)
    }

    /// Run `prepared` on one engine without re-deriving what a cache already proved.
    ///
    /// For a caller that keeps a [`Prepared`] next to the key that produced it
    /// (runtime, epoch, target and input signature) and replays it many times.
    /// It skips the engine search, the retained-input resolution and the
    /// signature rebuild that [`Self::run`] performs on every call.
    ///
    /// The contract is the caller's: `inputs` must be one read per program input
    /// with the signature `prepared` was specialized to. A debug build checks it and
    /// a release build does not (nor the engine's output residency); a different
    /// engine target, a stale epoch, another runtime, several targets or a wrong input count
    /// fall back to [`Self::run`] and return its error in every build.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] when `prepared` belongs to another
    /// runtime or a stale epoch, [`crate::Error::InvalidArgument`] when the engine
    /// does not match the prepared target, metadata validation errors for
    /// mismatched inputs, and the engine's own execution errors; the first three
    /// conditions are checked in every build only through the fallback to
    /// [`Self::run`] described above.
    ///
    /// # Re-entry
    ///
    /// The engine is borrowed `&mut` for the whole call, and whatever the
    /// runtime keeps for a run lives in that engine or in the call's own
    /// frame, never in the shared `Runtime` (the engine's driver shares only a
    /// stateless ready token across runs). Two threads therefore cannot run
    /// on one engine at once: the borrow checker rejects it (#2834).
    ///
    /// One thread, the engine moved into the scope, is fine:
    ///
    /// ```
    /// use tenferro_runtime::{ExecutionEngine, Prepared, Runtime};
    /// use tenferro_tensor::TensorRead;
    ///
    /// fn once<E: ExecutionEngine + Send>(
    ///     runtime: &Runtime,
    ///     engine: &mut E,
    ///     prepared: &Prepared,
    ///     inputs: &[TensorRead<'_>],
    /// ) {
    ///     std::thread::scope(|scope| {
    ///         scope.spawn(|| runtime.run_cached(engine, prepared, inputs).map(|_| ()));
    ///     });
    /// }
    /// ```
    ///
    /// Two scoped threads on the same engine do not compile:
    ///
    /// ```compile_fail,E0499
    /// use tenferro_runtime::{ExecutionEngine, Prepared, Runtime};
    /// use tenferro_tensor::TensorRead;
    ///
    /// fn twice<E: ExecutionEngine + Send>(
    ///     runtime: &Runtime,
    ///     engine: &mut E,
    ///     prepared: &Prepared,
    ///     inputs: &[TensorRead<'_>],
    /// ) {
    ///     std::thread::scope(|scope| {
    ///         scope.spawn(|| runtime.run_cached(engine, prepared, inputs).map(|_| ()));
    ///         scope.spawn(|| runtime.run_cached(engine, prepared, inputs).map(|_| ()));
    ///     });
    /// }
    /// ```
    pub fn run_cached<'a>(
        &self,
        engine: &mut dyn crate::runtime::ExecutionEngine,
        prepared: &'a crate::runtime::Prepared,
        inputs: &[TensorRead<'a>],
    ) -> crate::Result<Vec<crate::runtime::Output<'a>>> {
        crate::runtime::machinery::execution::run_cached(&self.0.core, engine, prepared, inputs)
    }

    /// Run `prepared` like [`Self::run_cached`], skipping the event-domain
    /// envelope when the engine completes launches inline (host engines) and
    /// the schedule is flat and single-domain; every other case is
    /// [`Self::run_cached`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] when `prepared` belongs to another
    /// runtime or a stale epoch, [`crate::Error::InvalidArgument`] when the engine
    /// does not match the prepared target, metadata validation errors for
    /// mismatched inputs, and the engine's own execution errors; these are the
    /// errors of [`Self::run_cached`], and the direct path returns them
    /// unchanged.
    pub fn run_direct<'a>(
        &self,
        engine: &mut dyn crate::runtime::ExecutionEngine,
        prepared: &'a crate::runtime::Prepared,
        inputs: &[TensorRead<'a>],
    ) -> crate::Result<Vec<crate::runtime::Output<'a>>> {
        crate::runtime::machinery::execution::run_direct(&self.0.core, engine, prepared, inputs)
    }

    /// Run `prepared` through the direct entry without building or invoking a
    /// light record, for three-way bitwise differential tests (tenferro-rs#2874
    /// stage 3).
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::run_direct`]: [`crate::Error::RuntimeState`]
    /// when `prepared` belongs to another runtime or a stale epoch,
    /// [`crate::Error::InvalidArgument`] when the engine target mismatches,
    /// metadata validation errors, and execution errors from the engine.
    #[doc(hidden)]
    pub fn run_direct_without_light<'a>(
        &self,
        engine: &mut dyn crate::runtime::ExecutionEngine,
        prepared: &'a crate::runtime::Prepared,
        inputs: &[TensorRead<'a>],
    ) -> crate::Result<Vec<crate::runtime::Output<'a>>> {
        crate::runtime::machinery::execution::run_direct_without_light(
            &self.0.core,
            engine,
            prepared,
            inputs,
        )
    }

    /// Pay `prepared`'s first execution now: run it once and wait for it.
    ///
    /// A prepared program is specialized to its input signature, so one
    /// execution compiles exactly the kernels it will use — fused regions,
    /// reduction strategies and any vendor plan — and initializes whatever the
    /// engine creates lazily. [`Self::run`] is otherwise unchanged: this is one
    /// ordinary run whose outputs are dropped, followed by
    /// [`ExecutionEngine::synchronize`], so the cost is not still queued when
    /// the caller's measured region starts.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{ExecutionEngine, Prepared, Runtime};
    /// use tenferro_tensor::TensorRead;
    ///
    /// fn warm_up<'a>(
    ///     runtime: &Runtime,
    ///     engine: &mut dyn ExecutionEngine,
    ///     prepared: &'a Prepared,
    ///     inputs: &[TensorRead<'a>],
    /// ) -> tenferro_runtime::Result<()> {
    ///     runtime.warm_up(&mut [engine], prepared, inputs)
    /// }
    /// ```
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when `prepared` belongs to another runtime
    /// or a stale epoch, [`crate::Error::InvalidArgument`] when the engines do
    /// not match the prepared targets or the input metadata does not match the
    /// program, and [`crate::Error::TensorRuntime`] when an engine fails the run
    /// or cannot synchronize.
    pub fn warm_up<'a>(
        &self,
        engines: &mut [&mut dyn crate::runtime::ExecutionEngine],
        prepared: &'a crate::runtime::Prepared,
        inputs: &[TensorRead<'a>],
    ) -> crate::Result<()> {
        let outputs = self.run(engines, prepared, inputs)?;
        drop(outputs);
        for engine in engines.iter_mut() {
            engine.synchronize()?;
        }
        Ok(())
    }

    /// Transactionally edit and publish runtime configuration.
    ///
    /// No user callback runs while the publication lock is held. If another
    /// writer publishes over the same base snapshot, this call returns
    /// [`RuntimeReconfigureError::ConcurrentReconfiguration`] and publishes
    /// nothing.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeReconfigureError`] when state access, edit validation,
    /// identity allocation, epoch advancement, or compare-and-publish fails.
    /// Invalid transfer endpoints are reported as the typed
    /// [`RuntimeConfigError::UnknownTransferEndpointEngine`] or
    /// [`RuntimeConfigError::UnsupportedTransferEndpointStorage`] source of
    /// [`RuntimeReconfigureError::Edit`].
    pub fn reconfigure(
        &self,
        edit: impl FnOnce(&mut RuntimeReconfiguration<'_>) -> Result<(), RuntimeConfigError>,
    ) -> Result<RuntimeEpoch, RuntimeReconfigureError> {
        self.0.core.reconfigure(edit)
    }

    #[cfg(test)]
    pub(crate) fn force_epoch_for_test(&self, epoch: RuntimeEpoch) {
        self.0.core.force_epoch_for_test(epoch);
    }

    #[cfg(test)]
    pub(crate) fn force_next_registration_ordinal_for_test(&self, next: NonZeroU64) {
        self.0.core.force_next_registration_ordinal_for_test(next);
    }

    #[cfg(test)]
    pub(crate) fn poison_active_lock_for_test(&self) {
        self.0.core.poison_active_lock_for_test();
    }
}

impl fmt::Debug for Runtime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Runtime")
            .field("runtime_id", &self.0.core.id())
            .field("published_epoch", &self.epoch().ok())
            .finish_non_exhaustive()
    }
}

/// Consuming builder for an immutable runtime configuration.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_runtime::RuntimeConfigBuilder;
///
/// let runtime = RuntimeConfigBuilder::new().build()?;
/// assert_eq!(runtime.snapshot()?.engine_count(), 0);
/// # Ok(())
/// # }
/// ```
pub struct RuntimeConfigBuilder {
    candidate: CandidateConfig,
}

impl RuntimeConfigBuilder {
    /// Create an empty runtime builder.
    pub fn new() -> Self {
        Self {
            candidate: CandidateConfig::empty(),
        }
    }

    /// Replace the execution policy in the candidate configuration.
    pub fn execution_policy(&mut self, value: ExecutionPolicy) -> &mut Self {
        self.candidate.set_execution_policy(value);
        self
    }

    /// Register a new engine candidate.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeConfigError::DuplicateEngine`] if a different candidate
    /// with the same engine ID is already present.
    pub fn register_engine(
        &mut self,
        value: EngineRegistration,
    ) -> Result<&mut Self, RuntimeConfigError> {
        let mut changed = false;
        register_engine_candidate(&mut self.candidate, value, &mut changed)?;
        Ok(self)
    }

    /// Explicitly replace an existing engine candidate.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeConfigError::MissingEngine`] if the engine ID is absent.
    pub fn replace_engine(
        &mut self,
        value: EngineRegistration,
    ) -> Result<&mut Self, RuntimeConfigError> {
        let mut changed = false;
        replace_engine_candidate(&mut self.candidate, value, &mut changed)?;
        Ok(self)
    }

    /// Remove an existing engine candidate.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeConfigError::MissingEngine`] if the engine ID is absent.
    pub fn remove_engine(&mut self, id: &EngineId) -> Result<&mut Self, RuntimeConfigError> {
        let mut changed = false;
        remove_engine_candidate(&mut self.candidate, id, &mut changed)?;
        Ok(self)
    }

    /// Install an extension module transaction.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeConfigError::ExtensionModule`] when module configuration
    /// fails or a distinct module already uses the same module ID.
    pub fn install_extension_module(
        &mut self,
        value: Arc<dyn ExtensionModule>,
    ) -> Result<&mut Self, RuntimeConfigError> {
        let mut changed = false;
        install_extension_module_candidate(&mut self.candidate, value, &mut changed)?;
        Ok(self)
    }

    /// Register a transfer provider keyed by source and destination endpoints.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use std::sync::Arc;
    /// use tenferro_runtime::{
    ///     assemble_preparation_only_engine_registration, CoreCapabilityBundle, EngineId,
    ///     EngineRegistration, EngineRegistrationMetadata, Error, ExecutionContextIdentity,
    ///     HardwareClassId, PreparationOnlyEngineRegistrationConfig, ProviderDeviceIdentity,
    ///     ProviderId, Runtime, StorageClass, TransferEndpoint, TransferProvider, TransferRequest,
    /// };
    ///
    /// #[derive(Debug)]
    /// struct ExampleProvider;
    ///
    /// impl TransferProvider for ExampleProvider {
    ///     fn transfer_blocking(
    ///         &self,
    ///         _request: TransferRequest<'_>,
    ///     ) -> tenferro_runtime::Result<tenferro_tensor::Tensor> {
    ///         Err(Error::Internal("the example does not execute a transfer".into()))
    ///     }
    /// }
    ///
    /// fn registration(
    ///     id: EngineId,
    ///     target: &str,
    ///     storage: &StorageClass,
    /// ) -> Result<EngineRegistration, tenferro_runtime::RuntimeConfigError> {
    ///     let metadata = EngineRegistrationMetadata::new(
    ///         id,
    ///         ProviderDeviceIdentity::new(ProviderId::new("example.provider")?, target)?,
    ///         HardwareClassId::new("example.hardware")?,
    ///         Arc::from([storage.clone()]),
    ///         storage.clone(),
    ///         CoreCapabilityBundle::default(),
    ///     );
    ///     assemble_preparation_only_engine_registration(
    ///         PreparationOnlyEngineRegistrationConfig::new(
    ///             metadata,
    ///             ExecutionContextIdentity::of::<()>(),
    ///         ),
    ///     )
    /// }
    ///
    /// let storage = StorageClass::new("example.storage.host")?;
    /// let source_id = EngineId::new("example.engine.source")?;
    /// let destination_id = EngineId::new("example.engine.destination")?;
    /// let source = registration(
    ///     source_id.clone(),
    ///     "source-0",
    ///     &storage,
    /// )?;
    /// let destination = registration(
    ///     destination_id.clone(),
    ///     "destination-0",
    ///     &storage,
    /// )?;
    /// let mut builder = Runtime::builder();
    /// builder.register_engine(source)?;
    /// builder.register_engine(destination)?;
    /// builder.register_transfer_provider(
    ///     TransferEndpoint::new(source_id, storage.clone()),
    ///     TransferEndpoint::new(destination_id, storage),
    ///     Arc::new(ExampleProvider),
    /// )?;
    /// let runtime = builder.build()?;
    /// assert_eq!(runtime.snapshot()?.transfer_provider_count(), 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeConfigError::ConflictingRegistration`] if a different
    /// provider is already registered for the same endpoint pair. The complete
    /// endpoint pair is validated when [`Self::build`] freezes the candidate.
    pub fn register_transfer_provider(
        &mut self,
        source: TransferEndpoint,
        destination: TransferEndpoint,
        provider: Arc<dyn TransferProvider>,
    ) -> Result<&mut Self, RuntimeConfigError> {
        let mut changed = false;
        register_transfer_provider_candidate(
            &mut self.candidate,
            source,
            destination,
            provider,
            &mut changed,
        )?;
        Ok(self)
    }

    /// Remove the transfer provider for an endpoint pair.
    ///
    /// This explicit removal is required before changing an engine's physical
    /// binding. The route can then be registered again against the replacement
    /// binding in the same candidate transaction.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeConfigError::MissingTransferProvider`] when the exact
    /// endpoint pair is not registered.
    pub fn remove_transfer_provider(
        &mut self,
        source: TransferEndpoint,
        destination: TransferEndpoint,
    ) -> Result<&mut Self, RuntimeConfigError> {
        let mut changed = false;
        remove_transfer_provider_candidate(&mut self.candidate, source, destination, &mut changed)?;
        Ok(self)
    }

    /// Replace an extension module transaction, installing it when absent.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeConfigError::ExtensionModule`] when module configuration
    /// fails.
    pub fn replace_extension_module(
        &mut self,
        value: Arc<dyn ExtensionModule>,
    ) -> Result<&mut Self, RuntimeConfigError> {
        let mut changed = false;
        replace_extension_module_candidate(&mut self.candidate, value, &mut changed)?;
        Ok(self)
    }

    /// Remove an extension module candidate if present.
    ///
    /// # Errors
    ///
    /// This method currently has no failing absent-module path; it returns
    /// [`RuntimeConfigError`] only for future validated module removal failures.
    pub fn remove_extension_module(
        &mut self,
        id: &ExtensionModuleId,
    ) -> Result<&mut Self, RuntimeConfigError> {
        let mut changed = false;
        remove_extension_module_candidate(&mut self.candidate, id, &mut changed)?;
        Ok(self)
    }

    /// Build and publish the initial runtime snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`RuntimeConfigError::IdentityExhausted`] if runtime or
    /// registration identity allocation would wrap, or
    /// [`RuntimeConfigError::UnknownTransferEndpointEngine`] or
    /// [`RuntimeConfigError::UnsupportedTransferEndpointStorage`] if a
    /// registered transfer endpoint is invalid for the complete candidate.
    pub fn build(self) -> Result<Runtime, RuntimeConfigError> {
        let core = RuntimeCore::build(self.candidate)?;
        Ok(Runtime(Arc::new(RuntimeState {
            core,
            caches: RuntimeCacheSet::new(PreparedPlanCacheLimits::default()),
        })))
    }
}

impl Default for RuntimeConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for RuntimeConfigBuilder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut summary = formatter.debug_struct("RuntimeConfigBuilder");
        self.candidate.debug_summary_fields(&mut summary);
        summary.finish_non_exhaustive()
    }
}
