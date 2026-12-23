//! Eager AD support for out-of-tree extension primitives.

use std::num::NonZeroUsize;
use std::sync::Arc;

use computegraph::GraphOperation;
use lru::LruCache;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_runtime::{
    EngineId, Error, ErrorPhase, ExecutionContextIdentity, ExtensionModule, InputSignature,
    PrepareCapability, PrepareError, PreparedOperationExecutorHandle, Result, RuntimeConfigError,
    RuntimeEpoch,
};
use tenferro_tensor::{Tensor, TensorRead, TensorValue};

use crate::eager::{
    eager_capture_active, eager_grad_recording_enabled, execute_prepared_extension_on,
    EagerRuntime, EagerSession, EagerTensor,
};
use tenferro_runtime::ExecutionEngine;

pub use crate::eager_backend::{EagerExtensionBackendKind, EagerExtensionTarget};
// Rule emission vocabulary used by operation-family crates such as linalg.
#[cfg(feature = "autodiff")]
pub use tenferro_ops::ad::{
    ADRuleError, ADRuleKind, ADRuleResult, PrimitiveRuleBuilder, PrimitiveTransposeInput,
};
// Shape metadata a rule reads from and guards through its context.
#[cfg(feature = "autodiff")]
pub use tenferro_ops::dim_expr::DimExprEvalError;
#[cfg(feature = "autodiff")]
pub use tenferro_ops::{ShapeGuardContext, TensorMeta};

#[cfg(feature = "autodiff")]
pub mod rule_support;
pub use tenferro_runtime::extension::{
    apply, ExtensionCacheKey, ExtensionCacheLimits, ExtensionCacheSelector, ExtensionCacheStore,
    ExtensionExecutionContext, ExtensionFamilyId, ExtensionOp,
};

mod record;
pub use record::{record_eager_in_session, RecordEagerExtensionError};

#[cfg(test)]
mod tests;

/// Validate an untracked eager input for in-place execution in `session` and
/// install the extension module the in-place kernel needs.
///
/// This is the admission step of a consuming (in-place) extension entry: call
/// it before taking ownership of the input's storage. It checks, in order,
/// that `input` belongs to the session's runtime, that it is untracked (no
/// gradient, no trace) and that no trace capture is active, that the session's
/// engine accepts the input, and then installs the module `module_factory`
/// builds for the session's [`EagerExtensionTarget`] under `family_id`. The
/// factory runs only after every check passes, and installing an equal module
/// again leaves the runtime unchanged. The input itself is only inspected; the
/// caller keeps it.
///
/// # Examples
///
/// ```rust
/// use tenferro_ad::extension::prepare_eager_in_place_input;
/// use tenferro_ad::{EagerRuntime, Error, Tensor};
/// use tenferro_cpu::CpuEngine;
///
/// let runtime = EagerRuntime::new()?;
/// let tracked = runtime.variable_from(Tensor::from_vec_col_major([1], vec![1.0_f64])?)?;
/// let error = runtime
///     .with_eager_session(&mut CpuEngine::serial(), |s| {
///         prepare_eager_in_place_input(s, &tracked, "example.family.v1", |_| {
///             unreachable!("a tracked input is refused before the factory runs")
///         })
///     })
///     .unwrap_err();
/// assert!(matches!(error, Error::RuntimeState { .. }));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::ContextMismatch`] when `input` belongs to another runtime,
/// a runtime-state error for a tracked input or inside trace capture, and the
/// runtime's typed error when the engine cannot accept the input, the factory
/// fails, or the module cannot be installed.
pub fn prepare_eager_in_place_input(
    session: &mut EagerSession<'_>,
    input: &EagerTensor,
    family_id: &'static str,
    module_factory: impl FnOnce(EagerExtensionTarget) -> Result<Arc<dyn ExtensionModule>>,
) -> Result<()> {
    ensure_session_runtime(session, &input.ctx)?;
    if input.requires_grad || input.trace.is_some() || eager_capture_active() {
        return Err(Error::runtime_state(
            "eager in-place",
            ErrorPhase::Execution,
            "in-place execution requires an untracked value outside trace capture",
        ));
    }
    let target = input.ctx.eager_extension_target(session.engine())?;
    validate_eager_extension_input_signature(&input.ctx, &target, &[input.tensor_read()])?;
    let module = module_factory(target.clone())?;
    input
        .ctx
        .ensure_extension_module_for_engine(module, family_id, &target.engine_id)?;
    Ok(())
}

/// Adopt a runtime value produced by an extension kernel as an untracked eager
/// tensor of `ctx`.
///
/// # Examples
///
/// ```
/// use tenferro_ad::{EagerRuntime, Tensor};
/// use tenferro_tensor::TensorValue;
///
/// let ctx = EagerRuntime::new()?;
/// let value = TensorValue::from_tensor(Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?);
/// let tensor = tenferro_ad::extension::adopt_untracked_eager_value(ctx, value)?;
/// assert!(!tensor.tracks_grad());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::RuntimeState`] when the [`TensorValue`] cannot be
/// transferred into its allocation group.
#[must_use = "the adopted eager tensor carries the runtime value"]
pub fn adopt_untracked_eager_value(
    ctx: Arc<EagerRuntime>,
    value: TensorValue,
) -> Result<EagerTensor> {
    EagerTensor::new_untracked_value_result(ctx, value)
}

/// Bounded capacity of the per-[`EagerRuntime`] cache of prepared immediate
/// extension executors.
const IMMEDIATE_EXTENSION_CACHE_CAPACITY: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ImmediateExtensionCacheKey {
    epoch: RuntimeEpoch,
    engine_id: EngineId,
    context_identity: ExecutionContextIdentity,
    op: StdTensorOp,
    signature: InputSignature,
}

/// Bounded LRU cache of prepared immediate extension executors owned by an
/// [`EagerRuntime`].
///
/// Entries are keyed by the runtime's published [`RuntimeEpoch`], engine
/// identity, op payload, and [`InputSignature`]. Any runtime reconfiguration
/// advances the epoch so stale entries never match and are purged on the next
/// cache access at the newer epoch; [`EagerRuntime::clear_caches`] empties the
/// cache explicitly.
pub(crate) struct ImmediateExtensionCache {
    last_epoch: Option<RuntimeEpoch>,
    entries: LruCache<ImmediateExtensionCacheKey, PreparedOperationExecutorHandle>,
}

impl Default for ImmediateExtensionCache {
    fn default() -> Self {
        let cap =
            NonZeroUsize::new(IMMEDIATE_EXTENSION_CACHE_CAPACITY).unwrap_or(NonZeroUsize::MIN);
        Self {
            last_epoch: None,
            entries: LruCache::new(cap),
        }
    }
}

impl ImmediateExtensionCache {
    pub(crate) fn get(
        &mut self,
        key: &ImmediateExtensionCacheKey,
    ) -> Option<PreparedOperationExecutorHandle> {
        if self.last_epoch.is_some_and(|epoch| key.epoch > epoch) {
            self.entries.clear();
            self.last_epoch = Some(key.epoch);
            return None;
        }
        self.entries.get(key).cloned()
    }

    pub(crate) fn insert(
        &mut self,
        key: ImmediateExtensionCacheKey,
        executor: PreparedOperationExecutorHandle,
    ) {
        if self.last_epoch.is_some_and(|epoch| key.epoch < epoch) {
            return;
        }
        if self.last_epoch.is_none_or(|epoch| key.epoch > epoch) {
            self.entries.clear();
            self.last_epoch = Some(key.epoch);
        }
        self.entries.put(key, executor);
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

fn with_input_reads<R>(inputs: &[&EagerTensor], f: impl FnOnce(&[TensorRead<'_>]) -> R) -> R {
    match inputs {
        [a] => f(&[a.tensor_read()]),
        [a, b] => f(&[a.tensor_read(), b.tensor_read()]),
        [a, b, c] => f(&[a.tensor_read(), b.tensor_read(), c.tensor_read()]),
        [a, b, c, d] => f(&[
            a.tensor_read(),
            b.tensor_read(),
            c.tensor_read(),
            d.tensor_read(),
        ]),
        _ => {
            let reads: Vec<_> = inputs.iter().map(|tensor| tensor.tensor_read()).collect();
            f(&reads)
        }
    }
}

/// Apply an extension op to eager tensors on `engine`, recording it for AD.
///
/// # Errors
///
/// Returns an input-count or context-mismatch error, a runtime error when no
/// installed extension module serves the op on this engine, or the extension
/// kernel's own typed error.
pub fn apply_eager(
    engine: &mut dyn ExecutionEngine,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
) -> Result<Vec<EagerTensor>> {
    let ctx = validate_eager_extension_inputs(op.as_ref(), inputs)?;
    let std_op = StdTensorOp::Extension(Arc::clone(&op));
    with_input_reads(inputs, |input_reads| {
        let signature = immediate_input_signature(input_reads)?;
        let (cached, signature) =
            lookup_immediate_extension_executor(&ctx, engine, &std_op, signature)?;
        if let Some(executor) = cached {
            // A cache hit at the current runtime epoch proves `engine` (both its
            // id and concrete type) was already registered and validated against
            // `ctx.runtime()` without taking another snapshot lock.
            let outputs = execute_prepared_executor(engine, executor.as_ref(), input_reads)?;
            return ctx.with_validated_eager_session(engine, |session| {
                finish_eager_outputs(Arc::clone(&ctx), std_op, inputs, outputs, session)
            });
        }
        ctx.with_eager_session(engine, |session| {
            let outputs = match prepare_and_execute_eager_extension_on(
                &ctx,
                session.engine(),
                &std_op,
                input_reads,
                signature,
            )? {
                Some(outputs) => outputs,
                None => ctx.exec_extension_outputs_read(session.engine(), &op, input_reads)?,
            };
            finish_eager_outputs(Arc::clone(&ctx), std_op, inputs, outputs, session)
        })
    })
}

/// Apply an extension op inside an eager session, preferring a prepared
/// session executor and falling back to a compiled one-op program.
fn apply_eager_in_session(
    session: &mut EagerSession<'_>,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
) -> Result<Vec<EagerTensor>> {
    let ctx = validate_eager_extension_inputs(op.as_ref(), inputs)?;
    ensure_session_runtime(session, &ctx)?;
    let std_op = StdTensorOp::Extension(Arc::clone(&op));
    with_input_reads(inputs, |input_reads| {
        let outputs = match try_prepared_eager_extension(session, &std_op, input_reads)? {
            Some(outputs) => outputs,
            None => ctx.exec_extension_outputs_read(session.engine(), &op, input_reads)?,
        };
        finish_eager_outputs(Arc::clone(&ctx), std_op, inputs, outputs, session)
    })
}

fn ensure_session_runtime(session: &EagerSession<'_>, ctx: &Arc<EagerRuntime>) -> Result<()> {
    if !Arc::ptr_eq(session.runtime(), ctx) {
        return Err(Error::ContextMismatch {
            lhs: session.runtime().id(),
            rhs: ctx.id(),
        });
    }
    Ok(())
}

/// Run a prepared extension executor on `engine`: through the session-capable
/// entry when it has one, otherwise through the typed engine escape.
fn execute_prepared_executor(
    engine: &mut dyn ExecutionEngine,
    executor: &dyn tenferro_runtime::PreparedOperationExecutor,
    input_reads: &[TensorRead<'_>],
) -> Result<Vec<Tensor>> {
    if executor.supports_borrowed_engine() {
        return execute_prepared_extension_on(engine, executor, input_reads);
    }
    let identity = engine.target().context_identity();
    crate::eager::with_lent_extension_caches(engine, |engine, caches| {
        let mut erased =
            tenferro_runtime::ErasedExecutionContext::from_dyn(identity, engine.as_any_mut());
        executor.execute(&mut erased, caches, input_reads)
    })
}

fn immediate_input_signature(input_reads: &[TensorRead<'_>]) -> Result<InputSignature> {
    InputSignature::from_reads(input_reads).map_err(|source| {
        Error::runtime_state_source("extension::apply_eager", ErrorPhase::Execution, source)
    })
}

fn lookup_immediate_extension_executor(
    ctx: &EagerRuntime,
    engine: &dyn ExecutionEngine,
    op: &StdTensorOp,
    signature: InputSignature,
) -> Result<(Option<PreparedOperationExecutorHandle>, InputSignature)> {
    let epoch = ctx.runtime().epoch().map_err(|source| {
        Error::runtime_state_source("extension::apply_eager", ErrorPhase::Execution, source)
    })?;
    let engine_target = engine.target();
    let key = ImmediateExtensionCacheKey {
        epoch,
        engine_id: engine_target.engine_id().clone(),
        context_identity: engine_target.context_identity(),
        op: op.clone(),
        signature,
    };
    let executor = ctx.lookup_immediate_extension_executor(&key)?;
    Ok((executor, key.signature))
}

/// Execute an extension op on `engine` using its cached or freshly prepared
/// session executor when available, falling back to a one-op compiled runtime
/// program.
pub(crate) fn exec_eager_extension_reads(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    op: &Arc<dyn ExtensionOp>,
    input_reads: &[TensorRead<'_>],
) -> Result<Vec<Tensor>> {
    let std_op = StdTensorOp::Extension(Arc::clone(op));
    if let Some(outputs) = try_prepared_eager_extension_on(ctx, engine, &std_op, input_reads)? {
        return Ok(outputs);
    }
    ctx.exec_extension_outputs_read(engine, op, input_reads)
}

fn try_prepared_eager_extension(
    session: &mut EagerSession<'_>,
    op: &StdTensorOp,
    input_reads: &[TensorRead<'_>],
) -> Result<Option<Vec<Tensor>>> {
    let ctx = Arc::clone(session.runtime());
    try_prepared_eager_extension_on(&ctx, session.engine(), op, input_reads)
}

fn try_prepared_eager_extension_on(
    ctx: &EagerRuntime,
    engine: &mut dyn ExecutionEngine,
    op: &StdTensorOp,
    input_reads: &[TensorRead<'_>],
) -> Result<Option<Vec<Tensor>>> {
    let signature = immediate_input_signature(input_reads)?;
    let (cached, signature) = lookup_immediate_extension_executor(ctx, engine, op, signature)?;
    if let Some(executor) = cached {
        return Ok(Some(execute_prepared_executor(
            engine,
            executor.as_ref(),
            input_reads,
        )?));
    }
    prepare_and_execute_eager_extension_on(ctx, engine, op, input_reads, signature)
}

fn prepare_and_execute_eager_extension_on(
    ctx: &EagerRuntime,
    engine: &mut dyn ExecutionEngine,
    op: &StdTensorOp,
    input_reads: &[TensorRead<'_>],
    signature: InputSignature,
) -> Result<Option<Vec<Tensor>>> {
    // An engine kind without an eager extension target falls back to the
    // compiled one-op program.
    let Ok(target) = ctx.eager_extension_target(engine) else {
        return Ok(None);
    };
    let context_identity = engine.target().context_identity();
    let Some(executor) =
        prepared_eager_extension_executor(ctx, &target, context_identity, op, signature)?
    else {
        return Ok(None);
    };
    Ok(Some(execute_prepared_executor(
        engine,
        executor.as_ref(),
        input_reads,
    )?))
}

fn prepared_eager_extension_executor(
    ctx: &EagerRuntime,
    target: &EagerExtensionTarget,
    context_identity: ExecutionContextIdentity,
    op: &StdTensorOp,
    signature: InputSignature,
) -> Result<Option<PreparedOperationExecutorHandle>> {
    let StdTensorOp::Extension(ext) = op else {
        return Ok(None);
    };
    let PrepareCapability::Prepared(plan) =
        ctx.runtime()
            .prepare_extension_immediate(&target.engine_id, ext.as_ref(), &signature)?
    else {
        return Ok(None);
    };
    let Some(executor) = plan.executor().cloned() else {
        return Ok(None);
    };
    let key = ImmediateExtensionCacheKey {
        epoch: plan.operation().binding().epoch(),
        engine_id: target.engine_id.clone(),
        context_identity,
        op: op.clone(),
        signature,
    };
    ctx.insert_immediate_extension_executor(key, Arc::clone(&executor))?;
    Ok(Some(executor))
}

/// Install `module` and apply `op` on `engine`.
///
/// # Errors
///
/// As [`apply_eager`], plus the runtime's error when the module cannot be
/// installed.
#[doc(hidden)]
pub fn apply_eager_with_extension_session(
    engine: &mut dyn ExecutionEngine,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
    module: Arc<dyn ExtensionModule>,
) -> Result<Vec<EagerTensor>> {
    let ctx = validate_eager_extension_inputs(op.as_ref(), inputs)?;
    ctx.install_extension_module(module)?;
    apply_eager(engine, op, inputs)
}

/// Install the module `module_factory` builds for `engine`'s target and apply
/// `op` on `engine`.
///
/// # Errors
///
/// As [`apply_eager`], plus input-ingress and module-installation errors.
#[doc(hidden)]
pub fn apply_eager_with_targeted_extension_session(
    engine: &mut dyn ExecutionEngine,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
    module_factory: impl FnOnce(
        EagerExtensionTarget,
    ) -> tenferro_runtime::Result<Arc<dyn ExtensionModule>>,
) -> Result<Vec<EagerTensor>> {
    let ctx = validate_eager_extension_inputs(op.as_ref(), inputs)?;
    let target = ctx.eager_extension_target(engine)?;
    let input_reads: Vec<_> = inputs.iter().map(|tensor| tensor.tensor_read()).collect();
    validate_eager_extension_input_signature(&ctx, &target, &input_reads)?;
    let module = module_factory(target.clone())?;
    ctx.ensure_extension_module_for_engine(module, op.family_id(), &target.engine_id)?;
    apply_eager(engine, op, inputs)
}

/// Apply `op` to eager tensors inside `session`, installing the module
/// `module_factory` builds for the session's engine first.
///
/// This is the targeted execution path of an operation-family crate: the
/// eager runtime resolves the session engine's [`EagerExtensionTarget`], checks
/// that every input belongs to the session's runtime and is accepted by that
/// engine, and only then calls `module_factory` and installs its module (an
/// equal module already installed for the family and engine is kept). The op
/// then runs on the session's engine, through a prepared executor when the
/// module offers one, and is recorded for AD exactly like [`apply_eager`]:
/// tracked inputs or an active trace capture record the op, untracked inputs
/// outside capture produce untracked outputs.
///
/// # Examples
///
/// ```rust
/// # use std::any::Any;
/// use std::sync::Arc;
/// use tenferro_ad::extension::{
///     apply_eager_with_targeted_extension_in_session, EagerExtensionBackendKind,
///     EagerExtensionTarget, ExtensionOp,
/// };
/// use tenferro_ad::{EagerRuntime, Error, ErrorPhase, EagerSession, EagerTensor, Tensor};
/// use tenferro_cpu::CpuEngine;
/// use tenferro_runtime::extension::{
///     ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionShapeContext,
/// };
/// use tenferro_runtime::SymDim;
/// use tenferro_tensor::DType;
///
/// # #[derive(Clone, Debug)]
/// # struct IdentityExt;
/// # impl ExtensionOp for IdentityExt {
/// #     fn family_id(&self) -> &'static str { "example.identity.v1" }
/// #     fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}
/// #     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
/// #         other.as_any().downcast_ref::<IdentityExt>().is_some()
/// #     }
/// #     fn clone_arc(&self) -> Arc<dyn ExtensionOp> { Arc::new(self.clone()) }
/// #     fn as_any(&self) -> &dyn Any { self }
/// #     fn input_count(&self) -> usize { 1 }
/// #     fn output_count(&self) -> usize { 1 }
/// #     fn infer_output_meta(
/// #         &self,
/// #         ctx: &mut ExtensionShapeContext<'_>,
/// #     ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
/// #         Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
/// #     }
/// #     fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
/// #         ExtensionEffectDeclaration::Declared(&[])
/// #     }
/// #     fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
/// #         ExtensionAliasDeclaration::AllFresh
/// #     }
/// # }
///
/// let runtime = EagerRuntime::new()?;
/// let x = runtime.constant_from(Tensor::from_vec_col_major([1], vec![2.0_f64])?)?;
/// let mut engine = CpuEngine::serial();
/// let error = runtime
///     .with_eager_session(&mut engine, |session: &mut EagerSession<'_>| {
///         let op: Arc<dyn ExtensionOp> = Arc::new(IdentityExt);
///         apply_eager_with_targeted_extension_in_session(
///             session,
///             op,
///             &[&x],
///             |target: EagerExtensionTarget| {
///                 assert_eq!(target.backend_kind(), EagerExtensionBackendKind::Cpu);
///                 Err(Error::runtime_state(
///                     "example",
///                     ErrorPhase::Execution,
///                     "no module built for this engine",
///                 ))
///             },
///         )
///     })
///     .unwrap_err();
/// assert!(error.to_string().contains("no module built"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns an input-count error, [`Error::ContextMismatch`] when the inputs
/// belong to different runtimes or not to the session's runtime, an
/// input-ingress error when the engine cannot accept an input, the factory's
/// or the runtime's error when the module cannot be built or installed, and
/// otherwise the extension kernel's own typed error.
pub fn apply_eager_with_targeted_extension_in_session(
    session: &mut EagerSession<'_>,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
    module_factory: impl FnOnce(
        EagerExtensionTarget,
    ) -> tenferro_runtime::Result<Arc<dyn ExtensionModule>>,
) -> Result<Vec<EagerTensor>> {
    let ctx = validate_eager_extension_inputs(op.as_ref(), inputs)?;
    ensure_session_runtime(session, &ctx)?;
    let target = ctx.eager_extension_target(session.engine())?;
    let input_reads: Vec<_> = inputs.iter().map(|tensor| tensor.tensor_read()).collect();
    validate_eager_extension_input_signature(&ctx, &target, &input_reads)?;
    let module = module_factory(target.clone())?;
    ctx.ensure_extension_module_for_engine(module, op.family_id(), &target.engine_id)?;
    apply_eager_in_session(session, op, inputs)
}

fn validate_eager_extension_input_signature(
    ctx: &EagerRuntime,
    target: &EagerExtensionTarget,
    input_reads: &[TensorRead<'_>],
) -> Result<()> {
    let signature = InputSignature::from_reads(input_reads).map_err(|source| {
        Error::runtime_state_source(
            "extension::apply_eager_with_extension_session",
            ErrorPhase::Execution,
            source,
        )
    })?;
    let snapshot = ctx.runtime().snapshot().map_err(|source| {
        Error::runtime_state_source(
            "extension::apply_eager_with_extension_session",
            ErrorPhase::Execution,
            source,
        )
    })?;
    let engine = snapshot.engine(&target.engine_id).ok_or_else(|| {
        Error::runtime_state_source(
            "extension::apply_eager_with_extension_session",
            ErrorPhase::Execution,
            RuntimeConfigError::MissingEngine {
                engine_id: target.engine_id.clone(),
            },
        )
    })?;
    for (input_index, entry) in signature.entries().iter().enumerate() {
        if !engine.accepts_input_signature(entry) {
            return Err(Error::runtime_state_source(
                "extension::apply_eager_with_extension_session",
                ErrorPhase::Execution,
                PrepareError::NoInputIngress {
                    input_index,
                    placement: entry.placement().clone(),
                },
            ));
        }
    }
    Ok(())
}

fn validate_eager_extension_inputs(
    op: &dyn ExtensionOp,
    inputs: &[&EagerTensor],
) -> Result<Arc<EagerRuntime>> {
    let Some(first) = inputs.first() else {
        return Err(Error::invalid_argument(
            "extension::apply_eager",
            ErrorPhase::Execution,
            "inputs",
            "at least one input tensor is required",
        ));
    };
    if inputs.len() != op.input_count() {
        return Err(Error::invalid_argument(
            "extension::apply_eager",
            ErrorPhase::Execution,
            "inputs",
            format!(
                "op family {:?} expects {} inputs, got {}",
                op.family_id(),
                op.input_count(),
                inputs.len()
            ),
        ));
    }

    let ctx = Arc::clone(&first.ctx);
    for tensor in inputs.iter().skip(1) {
        if !first.same_context(tensor) {
            return Err(Error::ContextMismatch {
                lhs: first.ctx_id(),
                rhs: tensor.ctx_id(),
            });
        }
    }
    Ok(ctx)
}

/// Wrap the outputs of one executed `op`, recording one node when an input is
/// tracked.
pub(crate) fn finish_eager_outputs(
    ctx: Arc<EagerRuntime>,
    op: StdTensorOp,
    inputs: &[&EagerTensor],
    outputs: Vec<Tensor>,
    session: &mut EagerSession<'_>,
) -> Result<Vec<EagerTensor>> {
    if outputs.len() != op.output_count() {
        return Err(Error::Internal(format!(
            "expected {} eager outputs for {:?}, got {}",
            op.output_count(),
            op,
            outputs.len()
        )));
    }

    if !eager_grad_recording_enabled()
        || (!eager_capture_active() && !inputs.iter().any(|input| input.requires_grad))
    {
        return outputs
            .into_iter()
            .map(|output| EagerTensor::new_untracked_result(Arc::clone(&ctx), output))
            .collect();
    }

    let output_refs: Vec<&Tensor> = outputs.iter().collect();
    let recorded = session.record_outputs(&op, &output_refs, inputs)?;
    if recorded.traces.len() != outputs.len() {
        return Err(Error::Internal(format!(
            "expected {} eager traces for {:?}, got {}",
            outputs.len(),
            op,
            recorded.traces.len()
        )));
    }
    let results = recorded
        .traces
        .into_iter()
        .zip(recorded.semantic_values)
        .zip(outputs)
        .map(|((trace, semantic), output)| {
            if trace.requires_grad {
                EagerTensor::new_result_with_semantic(
                    Arc::clone(&ctx),
                    trace.key,
                    output,
                    trace.requires_grad,
                    trace.trace,
                    semantic,
                )
            } else {
                EagerTensor::new_unregistered_result_with_semantic(
                    Arc::clone(&ctx),
                    trace.key,
                    output,
                    trace.requires_grad,
                    trace.trace,
                    semantic,
                )
            }
        })
        .collect::<Result<Vec<_>>>()?;
    crate::eager::finish_residuals(&op, inputs, &results.iter().collect::<Vec<_>>())?;
    Ok(results)
}
