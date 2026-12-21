use std::any::Any;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use super::{
    adopt_untracked_eager_value, apply_eager_with_extension_session,
    apply_eager_with_targeted_extension_session, EagerExtensionBackendKind, EagerExtensionTarget,
    ExtensionOp,
};
use crate::{EagerRuntime, EagerTensor};
use tenferro_ops::{ExtensionShapeContext, SymDim};
use tenferro_runtime::{
    EngineId, ErasedExecutionContext, Error, ErrorPhase, ExecutionContextIdentity, ExtensionEngine,
    ExtensionModule, ExtensionModuleError, ExtensionModuleId, ExtensionModuleRegistrar,
    ExtensionPlanningConfig, ExtensionPrepareRequest, PrepareCapability, PrepareError,
    PreparedOperation, PreparedOperationBinding, PreparedOperationExecutor,
    PreparedOperationExecutorHandle, PreparedOperationHandle, PreparedOperationPlan, Runtime,
    RuntimeConfigError, RuntimeReconfigureError, SpecializationProjection, UnsupportedReason,
};
#[cfg(feature = "cuda")]
use tenferro_tensor::MemoryKind;
use tenferro_tensor::{DType, Engine, Tensor, TensorRead, TensorStructural, TensorValue};

#[derive(Clone, Debug)]
struct BridgeProbe {
    inputs: usize,
}

impl BridgeProbe {
    fn one() -> Self {
        Self { inputs: 1 }
    }

    fn two() -> Self {
        Self { inputs: 2 }
    }
}

impl ExtensionOp for BridgeProbe {
    fn family_id(&self) -> &'static str {
        "tenferro-tests.eager-extension-bridge.v1"
    }

    fn payload_hash(&self, _hasher: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| other.inputs == self.inputs)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        self.inputs
    }

    fn output_count(&self) -> usize {
        1
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

#[derive(Debug)]
struct BridgeConfig {
    family_id: &'static str,
}

impl ExtensionPlanningConfig for BridgeConfig {
    fn family_id(&self) -> &'static str {
        self.family_id
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write(self.family_id.as_bytes());
    }

    fn payload_eq(&self, other: &dyn ExtensionPlanningConfig) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| self.family_id == other.family_id)
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

#[derive(Debug)]
struct BridgeEngine {
    family_id: &'static str,
    engine_id: EngineId,
    borrowed_engine_capable: bool,
    unsupported_prepare: bool,
    prepare_calls: Option<Arc<AtomicUsize>>,
}

impl ExtensionEngine for BridgeEngine {
    fn family_id(&self) -> &'static str {
        self.family_id
    }

    fn engine_id(&self) -> &EngineId {
        &self.engine_id
    }

    fn context_identity(&self) -> ExecutionContextIdentity {
        ExecutionContextIdentity::of::<tenferro_cpu::CpuEngine>()
    }

    fn prepare(
        &self,
        request: ExtensionPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        if let Some(counter) = &self.prepare_calls {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        if self.unsupported_prepare {
            return Ok(PrepareCapability::Unsupported(
                UnsupportedReason::Operation {
                    operation: self.family_id,
                },
            ));
        }
        // Native prepared path: the probe op is session-capable, so
        // `apply_eager` executes it through the prepared plan instead of the
        // compiled-program fallback.
        let prepared = Arc::new(BridgePrepared {
            binding: request.binding().clone(),
            specialization: request.specialization().clone(),
            borrowed_engine_capable: self.borrowed_engine_capable,
        });
        let operation: PreparedOperationHandle = Arc::clone(&prepared) as PreparedOperationHandle;
        let executor: PreparedOperationExecutorHandle = prepared as PreparedOperationExecutorHandle;
        Ok(PrepareCapability::Prepared(
            PreparedOperationPlan::executable(operation, executor),
        ))
    }
}

#[derive(Debug)]
struct BridgePrepared {
    binding: PreparedOperationBinding,
    specialization: SpecializationProjection,
    borrowed_engine_capable: bool,
}

impl PreparedOperation for BridgePrepared {
    fn binding(&self) -> &PreparedOperationBinding {
        &self.binding
    }

    fn specialization(&self) -> &SpecializationProjection {
        &self.specialization
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

impl PreparedOperationExecutor for BridgePrepared {
    fn execute(
        &self,
        context: &mut ErasedExecutionContext<'_>,
        _caches: &mut tenferro_runtime::ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        let backend = context
            .downcast_mut::<tenferro_cpu::CpuEngine>(self.binding.context_identity())
            .map_err(|source| {
                tenferro_runtime::Error::runtime_state_source(
                    "eager-extension-bridge-test",
                    ErrorPhase::Execution,
                    source,
                )
            })?;
        let output = backend
            .to_contiguous_read(inputs[0].clone())
            .map_err(tenferro_runtime::Error::from)?;
        Ok(vec![output])
    }

    fn supports_borrowed_engine(&self) -> bool {
        self.borrowed_engine_capable
    }

    fn execute_on_borrowed_engine(
        &self,
        session: &mut dyn Engine,
        _caches: &mut tenferro_runtime::ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        let output = TensorStructural::to_contiguous_read(session, inputs[0].clone())
            .map_err(tenferro_runtime::Error::from)?;
        Ok(vec![output])
    }
}

#[derive(Debug)]
struct BridgeModule {
    module_id: ExtensionModuleId,
    engine_id: Option<EngineId>,
    borrowed_engine_capable: bool,
    unsupported_prepare: bool,
    prepare_calls: Option<Arc<AtomicUsize>>,
}

impl BridgeModule {
    fn without_engine() -> Arc<dyn ExtensionModule> {
        Arc::new(Self {
            module_id: ExtensionModuleId::new("tenferro-tests.eager-extension-bridge.module")
                .unwrap(),
            engine_id: None,
            borrowed_engine_capable: true,
            unsupported_prepare: false,
            prepare_calls: None,
        })
    }

    fn for_engine(engine_id: EngineId) -> Arc<dyn ExtensionModule> {
        Arc::new(Self {
            module_id: ExtensionModuleId::new("tenferro-tests.eager-extension-bridge.module")
                .unwrap(),
            engine_id: Some(engine_id),
            borrowed_engine_capable: true,
            unsupported_prepare: false,
            prepare_calls: None,
        })
    }

    fn for_engine_counted(
        engine_id: EngineId,
        prepare_calls: Arc<AtomicUsize>,
    ) -> Arc<dyn ExtensionModule> {
        Arc::new(Self {
            module_id: ExtensionModuleId::new("tenferro-tests.eager-extension-bridge.module")
                .unwrap(),
            engine_id: Some(engine_id),
            borrowed_engine_capable: true,
            unsupported_prepare: false,
            prepare_calls: Some(prepare_calls),
        })
    }

    fn for_engine_context_only(engine_id: EngineId) -> Arc<dyn ExtensionModule> {
        Arc::new(Self {
            module_id: ExtensionModuleId::new("tenferro-tests.eager-extension-bridge.module")
                .unwrap(),
            engine_id: Some(engine_id),
            borrowed_engine_capable: false,
            unsupported_prepare: false,
            prepare_calls: None,
        })
    }

    fn for_engine_unsupported_prepare(engine_id: EngineId) -> Arc<dyn ExtensionModule> {
        Arc::new(Self {
            module_id: ExtensionModuleId::new("tenferro-tests.eager-extension-bridge.module")
                .unwrap(),
            engine_id: Some(engine_id),
            borrowed_engine_capable: true,
            unsupported_prepare: true,
            prepare_calls: None,
        })
    }
}

impl ExtensionModule for BridgeModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.module_id
    }

    fn configure(
        &self,
        registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> Result<(), ExtensionModuleError> {
        let Some(engine_id) = &self.engine_id else {
            return Ok(());
        };
        registrar.register_engine(Arc::new(BridgeEngine {
            family_id: BridgeProbe::one().family_id(),
            engine_id: engine_id.clone(),
            borrowed_engine_capable: self.borrowed_engine_capable,
            unsupported_prepare: self.unsupported_prepare,
            prepare_calls: self.prepare_calls.clone(),
        }))?;
        registrar.register_planning_config(
            engine_id.clone(),
            Arc::new(BridgeConfig {
                family_id: BridgeProbe::one().family_id(),
            }),
        )
    }
}

fn input(ctx: &Arc<EagerRuntime>) -> EagerTensor {
    ctx.constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap())
        .unwrap()
}

fn execute_probe(
    op: Arc<dyn ExtensionOp>,
    input: &EagerTensor,
    factory: impl FnOnce(EagerExtensionTarget) -> tenferro_runtime::Result<Arc<dyn ExtensionModule>>,
) -> tenferro_runtime::Result<Vec<EagerTensor>> {
    apply_eager_with_targeted_extension_session(
        &mut tenferro_cpu::CpuEngine::serial(),
        op,
        &[input],
        factory,
    )
}

fn execute_legacy_probe(
    op: Arc<dyn ExtensionOp>,
    input: &EagerTensor,
    module: Arc<dyn ExtensionModule>,
) -> tenferro_runtime::Result<Vec<EagerTensor>> {
    apply_eager_with_extension_session(&mut tenferro_cpu::CpuEngine::serial(), op, &[input], module)
}

#[test]
fn legacy_eager_extension_bridge_keeps_arc_module_contract() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let outputs = execute_legacy_probe(
        Arc::new(BridgeProbe::one()),
        &input,
        BridgeModule::for_engine(engine_id),
    )
    .unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[1]);
}

#[test]
fn eager_extension_native_context_path_executes_through_erased_backend() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    // A context-only prepared op (supports_borrowed_engine == false) must execute
    // through the mandatory `execute` bridge over the erased backend context,
    // not fall back to the compiled-program path.
    let outputs = execute_legacy_probe(
        Arc::new(BridgeProbe::one()),
        &input,
        BridgeModule::for_engine_context_only(engine_id),
    )
    .unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].shape(), &[1]);
    let value = outputs[0]
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&outputs[0])
        })
        .unwrap();
    assert_eq!(value.as_slice::<f64>().unwrap(), &[1.0]);
}

#[test]
fn eager_extension_factory_receives_exact_cpu_target() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let seen = Arc::new(Mutex::new(None));
    let seen_by_factory = Arc::clone(&seen);
    let expected_engine = tenferro_cpu::runtime_engine_id().unwrap();

    execute_probe(Arc::new(BridgeProbe::one()), &input, move |target| {
        *seen_by_factory.lock().unwrap() = Some(target.clone());
        Ok(BridgeModule::for_engine(target.engine_id))
    })
    .unwrap();

    assert_eq!(
        *seen.lock().unwrap(),
        Some(EagerExtensionTarget {
            engine_id: expected_engine,
            backend_kind: EagerExtensionBackendKind::Cpu,
        })
    );
}

#[test]
fn eager_extension_targeted_install_and_execution_reuse_the_borrowed_session() {
    let ctx = EagerRuntime::new().unwrap();
    let value = input(&ctx);
    let seen = Arc::new(Mutex::new(None));
    let seen_by_factory = Arc::clone(&seen);
    let outputs = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            super::apply_eager_with_targeted_extension_in_session(
                session,
                Arc::new(BridgeProbe::one()),
                &[&value],
                move |target| {
                    *seen_by_factory.lock().unwrap() = Some(target.clone());
                    Ok(BridgeModule::for_engine(target.engine_id))
                },
            )
        })
        .unwrap();
    assert_eq!(
        outputs[0].value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0]
    );
    assert_eq!(
        *seen.lock().unwrap(),
        Some(EagerExtensionTarget {
            engine_id: tenferro_cpu::runtime_engine_id().unwrap(),
            backend_kind: EagerExtensionBackendKind::Cpu,
        })
    );
}

#[test]
fn eager_extension_target_resolves_under_a_borrowed_session() {
    let ctx = EagerRuntime::new().unwrap();
    let target = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            ctx.eager_extension_target(session.engine())
        })
        .unwrap();
    assert_eq!(target.engine_id, tenferro_cpu::runtime_engine_id().unwrap());
    assert_eq!(target.backend_kind, EagerExtensionBackendKind::Cpu);
}

#[test]
fn eager_extension_prepared_executor_uses_borrowed_session() {
    let ctx = EagerRuntime::new().unwrap();
    let value = input(&ctx);
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    ctx.install_extension_module(BridgeModule::for_engine(engine_id))
        .unwrap();

    let outputs = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            super::apply_eager_in_session(session, Arc::new(BridgeProbe::one()), &[&value])
        })
        .unwrap();
    assert_eq!(
        outputs[0].value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0]
    );

    let foreign_ctx = EagerRuntime::new().unwrap();
    let foreign = input(&foreign_ctx);
    let error = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            super::apply_eager_in_session(session, Arc::new(BridgeProbe::one()), &[&foreign])
        })
        .unwrap_err();
    assert!(matches!(error, Error::ContextMismatch { .. }));
}

#[test]
fn eager_extension_borrowed_recording_materializes_untracked_inputs_in_session() {
    let ctx = EagerRuntime::new().unwrap();
    ctx.install_extension_module(BridgeModule::for_engine(
        tenferro_cpu::runtime_engine_id().unwrap(),
    ))
    .unwrap();
    let tracked = ctx
        .variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap())
        .unwrap();
    let constant = input(&ctx);
    let output = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            super::apply_eager_in_session(
                session,
                Arc::new(BridgeProbe::two()),
                &[&tracked, &constant],
            )
        })
        .unwrap();
    assert_eq!(
        output[0].value().unwrap().as_slice::<f64>().unwrap(),
        &[2.0]
    );
}

#[test]
fn eager_extension_native_context_executor_runs_on_the_callers_engine() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    ctx.install_extension_module(BridgeModule::for_engine_context_only(engine_id))
        .unwrap();
    let op: Arc<dyn ExtensionOp> = Arc::new(BridgeProbe::one());

    // A context-only executor reaches the concrete engine through the typed
    // escape, inside a session as well as through the top-level entry.
    let in_session = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            super::apply_eager_in_session(session, Arc::clone(&op), &[&input])
        })
        .unwrap();
    assert_eq!(
        in_session[0].value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0]
    );
    let outputs =
        super::apply_eager(&mut tenferro_cpu::CpuEngine::serial(), op, &[&input]).unwrap();
    assert_eq!(
        outputs[0].value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0]
    );
}

#[test]
fn eager_extension_cpu_input_signature_is_accepted_before_factory() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_by_factory = Arc::clone(&calls);

    execute_probe(Arc::new(BridgeProbe::one()), &input, move |target| {
        calls_by_factory.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(BridgeModule::for_engine(target.engine_id))
    })
    .unwrap();

    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// Run the in-place admission step inside a session of `ctx` on `engine`.
fn prepare_in(
    ctx: &Arc<EagerRuntime>,
    engine: &mut tenferro_cpu::CpuEngine,
    value: &EagerTensor,
    family: &'static str,
    factory: impl FnOnce(EagerExtensionTarget) -> tenferro_runtime::Result<Arc<dyn ExtensionModule>>,
) -> tenferro_runtime::Result<()> {
    ctx.with_eager_session(engine, |session| {
        super::prepare_eager_in_place_input(session, value, family, factory)
    })
}

#[test]
fn in_place_preparation_refuses_a_foreign_session_before_the_factory() {
    let ctx = EagerRuntime::new().unwrap();
    let foreign_ctx = EagerRuntime::new().unwrap();
    let foreign = input(&foreign_ctx);
    let family = BridgeProbe::one().family_id();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let error = prepare_in(&ctx, &mut engine, &foreign, family, |_| {
        panic!("a foreign input must be rejected before the factory")
    })
    .unwrap_err();
    assert!(matches!(error, Error::ContextMismatch { .. }), "{error}");
    assert!(!ctx
        .runtime()
        .snapshot()
        .unwrap()
        .has_extension_engine(family, &tenferro_cpu::runtime_engine_id().unwrap()));
}

#[test]
fn in_place_preparation_refuses_inputs_during_trace_capture() {
    let ctx = EagerRuntime::new().unwrap();
    let value = input(&ctx);
    let family = BridgeProbe::one().family_id();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    {
        let _capture = ctx.capture_trace();
        let error = prepare_in(&ctx, &mut engine, &value, family, |_| {
            panic!("trace capture must be rejected before the factory")
        })
        .unwrap_err();
        assert!(matches!(error, Error::RuntimeState { .. }), "{error}");
    }
    // Outside capture the same untracked value is admitted.
    prepare_in(&ctx, &mut engine, &value, family, |target| {
        Ok(BridgeModule::for_engine(target.into_engine_id()))
    })
    .unwrap();
}

#[test]
fn targeted_session_entry_refuses_a_foreign_session_before_the_factory() {
    let ctx = EagerRuntime::new().unwrap();
    let foreign_ctx = EagerRuntime::new().unwrap();
    let foreign = input(&foreign_ctx);
    let error = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            super::apply_eager_with_targeted_extension_in_session(
                session,
                Arc::new(BridgeProbe::one()),
                &[&foreign],
                |_| panic!("a foreign input must be rejected before the factory"),
            )
        })
        .unwrap_err();
    assert!(matches!(error, Error::ContextMismatch { .. }), "{error}");
}

#[test]
fn targeted_session_entry_records_tracked_operands_and_capture() {
    let ctx = EagerRuntime::new().unwrap();
    let tracked = ctx
        .variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap())
        .unwrap();
    let constant = input(&ctx);
    let apply = |inputs: &[&EagerTensor]| {
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            super::apply_eager_with_targeted_extension_in_session(
                session,
                Arc::new(BridgeProbe::two()),
                inputs,
                |target| Ok(BridgeModule::for_engine(target.into_engine_id())),
            )
        })
        .unwrap()
    };
    // A tracked operand records the op for AD.
    assert!(apply(&[&tracked, &constant])[0].tracks_grad());
    // Untracked operands outside capture stay untracked.
    let untracked = apply(&[&constant, &constant]);
    assert!(!untracked[0].tracks_grad());
    assert!(untracked[0].trace.is_none());
    // Trace capture records the op even for untracked operands.
    let _capture = ctx.capture_trace();
    let captured = apply(&[&constant, &constant]);
    assert!(!captured[0].tracks_grad());
    assert!(captured[0].trace.is_some());
}

#[test]
fn consuming_preparation_checks_recording_and_installs_without_taking_ownership() {
    let ctx = EagerRuntime::new().unwrap();
    let value = input(&ctx);
    let family = BridgeProbe::one().family_id();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    // Register the engine kind first so the epoch below only reflects module
    // installation.
    ctx.with_eager_session(&mut engine, |_| Ok::<_, Error>(()))
        .unwrap();
    let before = ctx.runtime().epoch().unwrap();
    let error = prepare_in(&ctx, &mut engine, &value, family, |_| {
        Err(Error::runtime_state(
            "test factory",
            ErrorPhase::Execution,
            "factory failure",
        ))
    })
    .unwrap_err();
    assert!(error.to_string().contains("factory failure"));
    assert_eq!(ctx.runtime().epoch().unwrap(), before);
    for _ in 0..2 {
        prepare_in(&ctx, &mut engine, &value, family, |target| {
            Ok(BridgeModule::for_engine(target.engine_id))
        })
        .unwrap();
    }
    assert!(ctx.runtime().epoch().unwrap() > before);
    // Preparation only checks eligibility; the caller still owns a usable value.
    assert!(value
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .duplicate_value(&value))
        .is_ok());
    let tracked = ctx
        .variable_from(Tensor::from_vec_col_major([1], vec![1.0_f64]).unwrap())
        .unwrap();
    let epoch = ctx.runtime().epoch().unwrap();
    assert!(prepare_in(&ctx, &mut engine, &tracked, family, |_| {
        panic!("tracked input must be rejected before the factory")
    })
    .is_err());
    assert_eq!(ctx.runtime().epoch().unwrap(), epoch);
    assert!(tracked
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .duplicate_value(&tracked))
        .is_ok());
}

#[test]
fn eager_extension_targeted_install_is_idempotent_for_fresh_modules() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let before = ctx.runtime().epoch().unwrap();
    execute_probe(Arc::new(BridgeProbe::one()), &input, |target| {
        Ok(BridgeModule::for_engine(target.engine_id))
    })
    .unwrap();
    let first = ctx.runtime().epoch().unwrap();
    execute_probe(Arc::new(BridgeProbe::one()), &input, |target| {
        Ok(BridgeModule::for_engine(target.engine_id))
    })
    .unwrap();
    let second = ctx.runtime().epoch().unwrap();

    assert!(first > before);
    assert_eq!(second, first);
}

#[test]
fn eager_extension_warm_same_id_invalid_module_is_ignored() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    execute_probe(Arc::new(BridgeProbe::one()), &input, |target| {
        Ok(BridgeModule::for_engine(target.engine_id))
    })
    .unwrap();
    let before = ctx.runtime().snapshot().unwrap();

    let outputs = execute_probe(Arc::new(BridgeProbe::one()), &input, |_target| {
        Ok(BridgeModule::without_engine())
    })
    .unwrap();

    let after = ctx.runtime().snapshot().unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(after.epoch(), before.epoch());
    assert!(Arc::ptr_eq(&before, &after));
    assert!(after.has_extension_engine(
        BridgeProbe::one().family_id(),
        &tenferro_cpu::runtime_engine_id().unwrap()
    ));
}

#[test]
fn eager_extension_targeted_install_is_atomic_under_concurrent_writers() {
    let ctx = EagerRuntime::new().unwrap();
    let target = EagerExtensionTarget {
        engine_id: tenferro_cpu::runtime_engine_id().unwrap(),
        backend_kind: EagerExtensionBackendKind::Cpu,
    };
    let before = ctx.runtime().epoch().unwrap();
    let barrier = Arc::new(Barrier::new(3));
    let handles = (0..2)
        .map(|_| {
            let ctx = Arc::clone(&ctx);
            let barrier = Arc::clone(&barrier);
            let engine_id = target.engine_id.clone();
            let target_engine_id = target.engine_id.clone();
            std::thread::spawn(move || {
                barrier.wait();
                ctx.ensure_extension_module_for_engine(
                    BridgeModule::for_engine(engine_id),
                    BridgeProbe::one().family_id(),
                    &target_engine_id,
                )
            })
        })
        .collect::<Vec<_>>();
    barrier.wait();

    let epochs = handles
        .into_iter()
        .map(|handle| {
            handle
                .join()
                .expect("targeted eager installation thread panicked")
                .unwrap()
        })
        .collect::<Vec<_>>();
    assert_eq!(epochs.len(), 2);
    assert!(epochs.iter().all(|epoch| *epoch == epochs[0]));
    assert!(epochs[0] > before);
    assert_eq!(ctx.runtime().epoch().unwrap(), epochs[0]);

    let snapshot = ctx.runtime().snapshot().unwrap();
    assert_eq!(snapshot.extension_module_count(), 1);
    assert!(snapshot.has_extension_engine(BridgeProbe::one().family_id(), &target.engine_id));
}

#[test]
fn eager_extension_input_context_mismatch_is_reported_before_factory() {
    let lhs_ctx = EagerRuntime::new().unwrap();
    let rhs_ctx = EagerRuntime::new().unwrap();
    let lhs = input(&lhs_ctx);
    let rhs = input(&rhs_ctx);
    let called = Arc::new(Mutex::new(false));
    let called_by_factory = Arc::clone(&called);

    let error = apply_eager_with_targeted_extension_session(
        &mut tenferro_cpu::CpuEngine::serial(),
        Arc::new(BridgeProbe::two()),
        &[&lhs, &rhs],
        move |_target| {
            *called_by_factory.lock().unwrap() = true;
            Ok(BridgeModule::without_engine())
        },
    )
    .unwrap_err();

    assert!(matches!(error, Error::ContextMismatch { .. }));
    assert!(!*called.lock().unwrap());
}

#[test]
fn eager_extension_missing_selected_engine_retains_typed_runtime_source() {
    let runtime = Runtime::builder().build().unwrap();
    let target = EagerExtensionTarget {
        engine_id: EngineId::new("tenferro-tests.missing-eager-engine").unwrap(),
        backend_kind: EagerExtensionBackendKind::Cpu,
    };

    let error =
        crate::eager_backend::validate_eager_extension_target(&runtime, &target).unwrap_err();
    assert!(matches!(error, Error::RuntimeStateSource { .. }));
    let source = std::error::Error::source(&error).unwrap();
    let source = source
        .downcast_ref::<RuntimeConfigError>()
        .expect("missing engine source should retain RuntimeConfigError");
    assert!(matches!(
        source,
        RuntimeConfigError::MissingEngine { engine_id }
            if engine_id == &target.engine_id
    ));
}

#[test]
fn eager_extension_target_rejects_extension_engine_without_direct_engine() {
    let target = EagerExtensionTarget {
        engine_id: EngineId::new("tenferro-tests.placement-engine").unwrap(),
        backend_kind: EagerExtensionBackendKind::Cpu,
    };
    let mut builder = Runtime::builder();
    builder
        .install_extension_module(BridgeModule::for_engine(target.engine_id.clone()))
        .unwrap();
    let runtime = builder.build().unwrap();

    let error =
        crate::eager_backend::validate_eager_extension_target(&runtime, &target).unwrap_err();
    let Error::RuntimeStateSource { source, .. } = error else {
        panic!("expected structured missing direct engine error");
    };
    let source = source
        .downcast_ref::<RuntimeConfigError>()
        .expect("missing direct engine source");
    assert!(matches!(
        source,
        RuntimeConfigError::MissingEngine { engine_id } if engine_id == &target.engine_id
    ));
}

#[test]
fn eager_extension_module_without_target_engine_is_rejected_before_backend_session() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let error = execute_probe(Arc::new(BridgeProbe::one()), &input, |_target| {
        Ok(BridgeModule::without_engine())
    })
    .unwrap_err();
    let Error::RuntimeStateSource { source, .. } = error else {
        panic!("expected structured missing extension engine error");
    };
    let reconfiguration = source
        .downcast_ref::<RuntimeReconfigureError>()
        .expect("targeted install source should retain RuntimeReconfigureError");
    let RuntimeReconfigureError::Edit { source, .. } = reconfiguration else {
        panic!("targeted module validation should fail as an edit error");
    };
    let expected_engine = tenferro_cpu::runtime_engine_id().unwrap();
    assert!(matches!(
        source,
        RuntimeConfigError::MissingExtensionEngine {
            module_id,
            family_id,
            engine_id,
        }
            if module_id.as_str() == "tenferro-tests.eager-extension-bridge.module"
                && *family_id == BridgeProbe::one().family_id()
                && engine_id == &expected_engine
    ));
}

#[test]
fn eager_extension_module_for_different_engine_is_rejected_before_backend_session() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let expected_engine = tenferro_cpu::runtime_engine_id().unwrap();
    let different_engine = EngineId::new("tenferro-tests.other-eager-engine").unwrap();

    let error = execute_probe(Arc::new(BridgeProbe::one()), &input, |_target| {
        Ok(BridgeModule::for_engine(different_engine))
    })
    .unwrap_err();
    let Error::RuntimeStateSource { source, .. } = error else {
        panic!("expected structured mismatched extension engine error");
    };
    let reconfiguration = source
        .downcast_ref::<RuntimeReconfigureError>()
        .expect("targeted install source should retain RuntimeReconfigureError");
    let RuntimeReconfigureError::Edit { source, .. } = reconfiguration else {
        panic!("targeted module validation should fail as an edit error");
    };
    assert!(matches!(
        source,
        RuntimeConfigError::MissingExtensionEngine {
            module_id,
            family_id,
            engine_id,
        }
            if module_id.as_str() == "tenferro-tests.eager-extension-bridge.module"
                && *family_id == BridgeProbe::one().family_id()
                && engine_id == &expected_engine
    ));
}

#[test]
fn eager_extension_factory_errors_are_returned_without_entering_backend_session() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let missing_engine = EngineId::new("tenferro-tests.factory-missing-engine").unwrap();
    let error = execute_probe(Arc::new(BridgeProbe::one()), &input, |_target| {
        Err(Error::runtime_state_source(
            "test-extension-factory",
            ErrorPhase::Execution,
            RuntimeConfigError::MissingEngine {
                engine_id: missing_engine.clone(),
            },
        ))
    })
    .unwrap_err();

    let Error::RuntimeStateSource { op, phase, source } = error else {
        panic!("factory error should retain its exact runtime error kind");
    };
    assert_eq!(op, "test-extension-factory");
    assert_eq!(phase, ErrorPhase::Execution);
    let source = source
        .downcast_ref::<RuntimeConfigError>()
        .expect("factory source should retain RuntimeConfigError");
    assert!(matches!(
        source,
        RuntimeConfigError::MissingEngine { engine_id } if engine_id == &missing_engine
    ));
}

#[test]
fn eager_extension_warm_factory_errors_are_propagated_unchanged() {
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    execute_probe(Arc::new(BridgeProbe::one()), &input, |target| {
        Ok(BridgeModule::for_engine(target.engine_id))
    })
    .unwrap();
    let before = ctx.runtime().epoch().unwrap();
    let missing_engine = EngineId::new("tenferro-tests.warm-factory-missing-engine").unwrap();

    let error = execute_probe(Arc::new(BridgeProbe::one()), &input, |_target| {
        Err(Error::runtime_state_source(
            "test-warm-extension-factory",
            ErrorPhase::Execution,
            RuntimeConfigError::MissingEngine {
                engine_id: missing_engine.clone(),
            },
        ))
    })
    .unwrap_err();

    let Error::RuntimeStateSource { op, phase, source } = error else {
        panic!("warm factory error should retain its exact runtime error kind");
    };
    assert_eq!(op, "test-warm-extension-factory");
    assert_eq!(phase, ErrorPhase::Execution);
    assert!(matches!(
        source.downcast_ref::<RuntimeConfigError>(),
        Some(RuntimeConfigError::MissingEngine { engine_id }) if engine_id == &missing_engine
    ));
    assert_eq!(ctx.runtime().epoch().unwrap(), before);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA device initialization"]
fn eager_extension_factory_receives_exact_cuda_target() {
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};
    use tenferro_tensor::TensorDeviceTransfer;

    let device = cuda_devices().unwrap().into_iter().next().unwrap();
    let mut engine = CudaEngine::open(device.id()).unwrap();
    let ctx = EagerRuntime::new().unwrap();
    let host = Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    let device_input = engine
        .upload_host_tensor(TensorRead::from_tensor(&host))
        .unwrap();
    let input = ctx
        .with_eager_session(&mut engine, |s| s.constant_from(device_input))
        .unwrap();
    let seen = Arc::new(Mutex::new(None));
    let seen_by_factory = Arc::clone(&seen);

    apply_eager_with_targeted_extension_session(
        &mut engine,
        Arc::new(BridgeProbe::one()),
        &[&input],
        move |target| {
            *seen_by_factory.lock().unwrap() = Some(target.clone());
            Ok(BridgeModule::for_engine(target.engine_id))
        },
    )
    .unwrap();

    assert_eq!(
        seen.lock()
            .unwrap()
            .as_ref()
            .map(|target| target.backend_kind),
        Some(EagerExtensionBackendKind::Cuda)
    );
    assert_eq!(
        seen.lock()
            .unwrap()
            .as_ref()
            .map(|target| target.engine_id.as_str()),
        Some("tenferro.cuda.default.v1")
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA device initialization"]
fn eager_extension_cuda_host_input_is_rejected_before_factory() {
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};

    let device = cuda_devices().unwrap().into_iter().next().unwrap();
    let mut engine = CudaEngine::open(device.id()).unwrap();
    let ctx = EagerRuntime::new().unwrap();
    let host = Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    let input =
        super::adopt_untracked_eager_value(Arc::clone(&ctx), TensorValue::from_tensor(host))
            .unwrap();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_by_factory = Arc::clone(&calls);

    let error = apply_eager_with_targeted_extension_session(
        &mut engine,
        Arc::new(BridgeProbe::one()),
        &[&input],
        move |target| {
            calls_by_factory.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(BridgeModule::for_engine(target.engine_id))
        },
    )
    .unwrap_err();

    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    let Error::RuntimeStateSource { source, .. } = error else {
        panic!("CUDA host input should fail with a typed runtime source");
    };
    let ingress = source
        .downcast_ref::<PrepareError>()
        .expect("input ingress source should retain PrepareError");
    assert!(matches!(
        ingress,
        PrepareError::NoInputIngress {
            input_index: 0,
            placement,
        } if placement.memory_kind == MemoryKind::UnpinnedHost
    ));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA device initialization"]
fn eager_extension_foreign_cuda_input_is_rejected_before_factory() {
    use tenferro_gpu::cuda::{cuda_devices, CudaEngine};
    use tenferro_tensor::TensorDeviceTransfer;

    let device = cuda_devices().unwrap().into_iter().next().unwrap();
    // Two engines opened on one ordinal own separate memory: a tensor of one
    // is foreign to the other.
    let mut engine = CudaEngine::open(device.id()).unwrap();
    let mut foreign_engine = CudaEngine::open(device.id()).unwrap();
    let target_ctx = EagerRuntime::new().unwrap();
    let host = Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    let foreign_device = foreign_engine
        .upload_host_tensor(TensorRead::from_tensor(&host))
        .unwrap();
    let input = super::adopt_untracked_eager_value(
        Arc::clone(&target_ctx),
        TensorValue::from_tensor(foreign_device),
    )
    .unwrap();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_by_factory = Arc::clone(&calls);

    let error = apply_eager_with_targeted_extension_session(
        &mut engine,
        Arc::new(BridgeProbe::one()),
        &[&input],
        move |target| {
            calls_by_factory.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(BridgeModule::for_engine(target.engine_id))
        },
    )
    .unwrap_err();

    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    let Error::RuntimeStateSource { source, .. } = error else {
        panic!("foreign CUDA input should fail with a typed runtime source");
    };
    let ingress = source
        .downcast_ref::<PrepareError>()
        .expect("input ingress source should retain PrepareError");
    assert!(matches!(
        ingress,
        PrepareError::NoInputIngress {
            input_index: 0,
            placement,
        } if placement.memory_kind == MemoryKind::Device
    ));
}

#[test]
fn adopt_untracked_eager_value_registers_value() {
    let ctx = EagerRuntime::new().unwrap();
    let tensor = Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    let value = TensorValue::from_tensor(tensor);
    let eager = adopt_untracked_eager_value(Arc::clone(&ctx), value).unwrap();
    assert_eq!(eager.shape(), &[1]);
    assert!(!eager.tracks_grad());
}

#[test]
fn apply_eager_falls_back_to_compiled_on_unsupported_prepare() {
    // An engine whose prepare returns Unsupported makes the native immediate
    // path decline; apply_eager then falls back to the compiled-program path
    // (exec_extension_outputs_read). The compiled path shares the same engine, so the
    // fallback surfaces the engine's unsupported error rather than panicking.
    let ctx = EagerRuntime::new().unwrap();
    let input = input(&ctx);
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let result = execute_legacy_probe(
        Arc::new(BridgeProbe::one()),
        &input,
        BridgeModule::for_engine_unsupported_prepare(engine_id),
    );
    let Err(error) = result else {
        panic!("unsupported prepare should surface an error through the fallback");
    };
    let message = error.to_string();
    assert!(
        message.contains("tenferro-tests.eager-extension-bridge.v1"),
        "{message}"
    );
}

/// `BridgeProbe::two` with explicit pure, all-fresh semantics, so the record
/// entry accepts it; the bridge module serves its family.
#[derive(Clone, Debug)]
struct PureBridgeProbe;

impl ExtensionOp for PureBridgeProbe {
    fn family_id(&self) -> &'static str {
        BridgeProbe::two().family_id()
    }

    fn payload_hash(&self, _hasher: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        2
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> tenferro_ops::ext_op::ExtensionEffectDeclaration<'_> {
        tenferro_ops::ext_op::ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> tenferro_ops::ext_op::ExtensionAliasDeclaration<'_> {
        tenferro_ops::ext_op::ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        BridgeProbe::two().infer_output_meta(ctx)
    }
}

#[test]
fn record_entry_follows_tracking_capture_and_no_grad() {
    let ctx = EagerRuntime::new().unwrap();
    ctx.install_extension_module(BridgeModule::for_engine(
        tenferro_cpu::runtime_engine_id().unwrap(),
    ))
    .unwrap();
    let tracked = ctx
        .variable_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap())
        .unwrap();
    let constant = input(&ctx);
    let record = |inputs: &[&EagerTensor]| {
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            super::record_eager_in_session(
                session,
                Arc::new(PureBridgeProbe),
                inputs,
                vec![Tensor::from_vec_col_major(vec![1], vec![5.0_f64]).unwrap()],
            )
        })
        .unwrap()
        .remove(0)
    };
    // A tracked operand among untracked ones records the op for AD.
    let mixed = record(&[&tracked, &constant]);
    assert!(mixed.tracks_grad());
    assert!(mixed.trace.is_some());
    // Untracked operands outside capture stay unrecorded.
    let untracked = record(&[&constant, &constant]);
    assert!(!untracked.tracks_grad());
    assert!(untracked.trace.is_none());
    // `no_grad` suppresses recording even with a tracked operand.
    {
        let _no_grad = ctx.no_grad();
        let suppressed = record(&[&tracked, &constant]);
        assert!(!suppressed.tracks_grad());
        assert!(suppressed.trace.is_none());
    }
    // Trace capture records the op even for untracked operands.
    let _capture = ctx.capture_trace();
    let captured = record(&[&constant, &constant]);
    assert!(!captured.tracks_grad());
    assert!(captured.trace.is_some());
    assert_eq!(captured.value().unwrap().as_slice::<f64>().unwrap(), &[5.0]);
}

#[derive(Debug)]
struct ExtraNoopModule(ExtensionModuleId);

impl ExtensionModule for ExtraNoopModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.0
    }

    fn configure(
        &self,
        _registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> Result<(), ExtensionModuleError> {
        Ok(())
    }
}

#[test]
fn immediate_extension_cache_reuses_prepared_executor_and_invalidates() {
    let ctx = EagerRuntime::new().unwrap();
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let prepare_calls = Arc::new(AtomicUsize::new(0));
    ctx.install_extension_module(BridgeModule::for_engine_counted(
        engine_id.clone(),
        Arc::clone(&prepare_calls),
    ))
    .unwrap();

    let mut engine = tenferro_cpu::CpuEngine::serial();
    let op: Arc<dyn ExtensionOp> = Arc::new(BridgeProbe::one());
    let x1 = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let x1_same_sig = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap())
        .unwrap();
    let x2_diff_shape = ctx
        .constant_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap())
        .unwrap();

    // First call prepares once; warm calls with the same signature reuse the cached executor.
    let y1 = super::apply_eager(&mut engine, Arc::clone(&op), &[&x1]).unwrap();
    assert_eq!(
        y1[0].value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0, 2.0]
    );
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 1);

    for _ in 0..4 {
        let y = super::apply_eager(&mut engine, Arc::clone(&op), &[&x1_same_sig]).unwrap();
        assert_eq!(
            y[0].value().unwrap().as_slice::<f64>().unwrap(),
            &[3.0, 4.0]
        );
    }
    assert_eq!(
        prepare_calls.load(Ordering::SeqCst),
        1,
        "warm apply_eager calls must reuse the cached prepared executor"
    );

    // A different input shape misses and prepares once for the new signature.
    let y2 = super::apply_eager(&mut engine, Arc::clone(&op), &[&x2_diff_shape]).unwrap();
    assert_eq!(
        y2[0].value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0, 2.0, 3.0]
    );
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 2);
    let _ = super::apply_eager(&mut engine, Arc::clone(&op), &[&x2_diff_shape]).unwrap();
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 2);

    // clear_caches empties the immediate extension cache.
    ctx.clear_caches().unwrap();
    let _ = super::apply_eager(&mut engine, Arc::clone(&op), &[&x1]).unwrap();
    let _ = super::apply_eager(&mut engine, Arc::clone(&op), &[&x2_diff_shape]).unwrap();
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 4);
    assert!(
        format!("{ctx:?}").contains("immediate_extension_cache_len: 2"),
        "expected 2 cached entries before epoch bump: {ctx:?}"
    );

    // Runtime reconfiguration advances the epoch, bypassing and purging stale-epoch entries.
    ctx.install_extension_module(Arc::new(ExtraNoopModule(
        ExtensionModuleId::new("tenferro-tests.epoch-bump.module").unwrap(),
    )))
    .unwrap();
    let _ = super::apply_eager(&mut engine, Arc::clone(&op), &[&x1]).unwrap();
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 5);
    assert!(
        format!("{ctx:?}").contains("immediate_extension_cache_len: 1"),
        "epoch advance must purge stale-epoch entries: {ctx:?}"
    );
    let _ = super::apply_eager(&mut engine, Arc::clone(&op), &[&x1]).unwrap();
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 5);

    // A foreign engine type sharing the same EngineId must not hit the cache.
    let mut wrong_engine = crate::eager_backend::tests::ForeignEngine::new(engine_id);
    let error = super::apply_eager(&mut wrong_engine, Arc::clone(&op), &[&x1]).unwrap_err();
    assert!(matches!(error, Error::Unsupported { .. }), "{error:?}");
}

const CUBIC_PROBE_FAMILY: &str = "tenferro-tests.eager-extension-cubic-probe.v1";
const SQUARE_PROBE_FAMILY: &str = "tenferro-tests.eager-extension-square-probe.v1";

#[derive(Clone, Debug)]
struct CubicProbe;

impl ExtensionOp for CubicProbe {
    fn family_id(&self) -> &'static str {
        CUBIC_PROBE_FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(3);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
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

    fn semantic_effects(&self) -> tenferro_ops::ext_op::ExtensionEffectDeclaration<'_> {
        tenferro_ops::ext_op::ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> tenferro_ops::ext_op::ExtensionAliasDeclaration<'_> {
        tenferro_ops::ext_op::ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

#[derive(Clone, Debug)]
struct SquareProbe;

impl ExtensionOp for SquareProbe {
    fn family_id(&self) -> &'static str {
        SQUARE_PROBE_FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(2);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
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

    fn semantic_effects(&self) -> tenferro_ops::ext_op::ExtensionEffectDeclaration<'_> {
        tenferro_ops::ext_op::ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> tenferro_ops::ext_op::ExtensionAliasDeclaration<'_> {
        tenferro_ops::ext_op::ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

fn eval_power_read(
    session: &mut dyn Engine,
    input: TensorRead<'_>,
    power: usize,
) -> tenferro_runtime::Result<Tensor> {
    let contiguous = TensorStructural::to_contiguous_read(session, input)
        .map_err(tenferro_runtime::Error::from)?;
    let shape = contiguous.shape().to_vec();
    let values: Vec<f64> = contiguous
        .as_slice::<f64>()
        .map_err(tenferro_runtime::Error::from)?
        .iter()
        .map(|&v| match power {
            2 => v * v,
            3 => v * v * v,
            _ => unreachable!("unsupported test power {power}"),
        })
        .collect();
    Tensor::from_vec_col_major(shape, values).map_err(tenferro_runtime::Error::from)
}

#[derive(Debug)]
struct PowerPrepared {
    binding: PreparedOperationBinding,
    specialization: SpecializationProjection,
    power: usize,
}

impl PreparedOperation for PowerPrepared {
    fn binding(&self) -> &PreparedOperationBinding {
        &self.binding
    }

    fn specialization(&self) -> &SpecializationProjection {
        &self.specialization
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

impl PreparedOperationExecutor for PowerPrepared {
    fn execute(
        &self,
        context: &mut ErasedExecutionContext<'_>,
        _caches: &mut tenferro_runtime::ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        let backend = context
            .downcast_mut::<tenferro_cpu::CpuEngine>(self.binding.context_identity())
            .map_err(|source| {
                tenferro_runtime::Error::runtime_state_source(
                    "eager-extension-power-test",
                    ErrorPhase::Execution,
                    source,
                )
            })?;
        Ok(vec![eval_power_read(
            backend,
            inputs[0].clone(),
            self.power,
        )?])
    }

    fn supports_borrowed_engine(&self) -> bool {
        true
    }

    fn execute_on_borrowed_engine(
        &self,
        session: &mut dyn Engine,
        _caches: &mut tenferro_runtime::ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> tenferro_runtime::Result<Vec<Tensor>> {
        Ok(vec![eval_power_read(
            session,
            inputs[0].clone(),
            self.power,
        )?])
    }
}

#[derive(Debug)]
struct PowerEngine {
    family_id: &'static str,
    engine_id: EngineId,
    power: usize,
    prepare_calls: Arc<AtomicUsize>,
}

impl ExtensionEngine for PowerEngine {
    fn family_id(&self) -> &'static str {
        self.family_id
    }

    fn engine_id(&self) -> &EngineId {
        &self.engine_id
    }

    fn context_identity(&self) -> ExecutionContextIdentity {
        ExecutionContextIdentity::of::<tenferro_cpu::CpuEngine>()
    }

    fn prepare(
        &self,
        request: ExtensionPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        self.prepare_calls.fetch_add(1, Ordering::SeqCst);
        let prepared = Arc::new(PowerPrepared {
            binding: request.binding().clone(),
            specialization: request.specialization().clone(),
            power: self.power,
        });
        let operation: PreparedOperationHandle = Arc::clone(&prepared) as PreparedOperationHandle;
        let executor: PreparedOperationExecutorHandle = prepared as PreparedOperationExecutorHandle;
        Ok(PrepareCapability::Prepared(
            PreparedOperationPlan::executable(operation, executor),
        ))
    }
}

#[derive(Debug)]
struct PowerModule {
    module_id: ExtensionModuleId,
    family_id: &'static str,
    engine_id: EngineId,
    power: usize,
    prepare_calls: Arc<AtomicUsize>,
}

impl ExtensionModule for PowerModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.module_id
    }

    fn configure(
        &self,
        registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> Result<(), ExtensionModuleError> {
        registrar.register_engine(Arc::new(PowerEngine {
            family_id: self.family_id,
            engine_id: self.engine_id.clone(),
            power: self.power,
            prepare_calls: Arc::clone(&self.prepare_calls),
        }))?;
        registrar.register_planning_config(
            self.engine_id.clone(),
            Arc::new(BridgeConfig {
                family_id: self.family_id,
            }),
        )
    }
}

/// Derivative rule for `y = x^3`: `dy = (3 * SquareProbe(x)) * dx` and
/// `dx = (3 * SquareProbe(x)) * ct`. Emitting `SquareProbe` as an extension op
/// also exercises `exec_eager_extension_reads` during recorded `grad`/`vjp`/`jvp`.
#[derive(Debug)]
struct CubicProbeRule;

impl crate::semantic_extension::SemanticLinearizeRule for CubicProbeRule {
    fn family_id(&self) -> &'static str {
        CUBIC_PROBE_FAMILY
    }

    fn linearize(
        &self,
        request: crate::semantic_extension::SemanticLinearizeRequest<'_>,
        builder: &mut tenferro_runtime::program::SemanticProgramBuilder,
    ) -> Result<
        crate::semantic_extension::SemanticLinearizeResult,
        crate::semantic_extension::SemanticAdError,
    > {
        use crate::semantic_extension::{AdValue, SemanticLinearizeResult};
        use tenferro_runtime::program::CoreSemanticOp;

        let AdValue::Value(tangent) = request.tangent_inputs()[0] else {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        };
        let x = request.primal_inputs()[0];
        let x2 = builder.add_extension(Arc::new(SquareProbe), &[x])?[0];
        let two_x2 = builder.add_op(CoreSemanticOp::Add, &[x2, x2])?[0];
        let three_x2 = builder.add_op(CoreSemanticOp::Add, &[two_x2, x2])?[0];
        let dy = builder.add_op(CoreSemanticOp::Mul, &[three_x2, tangent])?[0];
        Ok(SemanticLinearizeResult::new([AdValue::Value(dy)], []))
    }
}

impl crate::semantic_extension::SemanticLinearTransposeRule for CubicProbeRule {
    fn family_id(&self) -> &'static str {
        CUBIC_PROBE_FAMILY
    }

    fn residual_mask(&self) -> crate::semantic_extension::ResidualSpec {
        crate::semantic_extension::ResidualSpec::input(0)
    }

    fn linear_transpose(
        &self,
        request: crate::semantic_extension::SemanticLinearTransposeRequest<'_>,
        builder: &mut tenferro_runtime::program::SemanticProgramBuilder,
    ) -> Result<Box<[crate::semantic_extension::AdValue]>, crate::semantic_extension::SemanticAdError>
    {
        use crate::semantic_extension::AdValue;
        use tenferro_runtime::program::CoreSemanticOp;

        let (true, AdValue::Value(cotangent)) =
            (request.active_inputs()[0], request.cotangent_outputs()[0])
        else {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        };
        let x = request.primal_input_value(0)?;
        let x2 = builder.add_extension(Arc::new(SquareProbe), &[x])?[0];
        let two_x2 = builder.add_op(CoreSemanticOp::Add, &[x2, x2])?[0];
        let three_x2 = builder.add_op(CoreSemanticOp::Add, &[two_x2, x2])?[0];
        let dx = builder.add_op(CoreSemanticOp::Mul, &[three_x2, cotangent])?[0];
        Ok(vec![AdValue::Value(dx)].into_boxed_slice())
    }
}

#[derive(Debug)]
struct SquareProbeRule;

impl crate::semantic_extension::SemanticLinearizeRule for SquareProbeRule {
    fn family_id(&self) -> &'static str {
        SQUARE_PROBE_FAMILY
    }

    fn linearize(
        &self,
        request: crate::semantic_extension::SemanticLinearizeRequest<'_>,
        builder: &mut tenferro_runtime::program::SemanticProgramBuilder,
    ) -> Result<
        crate::semantic_extension::SemanticLinearizeResult,
        crate::semantic_extension::SemanticAdError,
    > {
        use crate::semantic_extension::{AdValue, SemanticLinearizeResult};
        use tenferro_runtime::program::CoreSemanticOp;

        let AdValue::Value(tangent) = request.tangent_inputs()[0] else {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        };
        let x = request.primal_inputs()[0];
        let two_x = builder.add_op(CoreSemanticOp::Add, &[x, x])?[0];
        let dy = builder.add_op(CoreSemanticOp::Mul, &[two_x, tangent])?[0];
        Ok(SemanticLinearizeResult::new([AdValue::Value(dy)], []))
    }
}

impl crate::semantic_extension::SemanticLinearTransposeRule for SquareProbeRule {
    fn family_id(&self) -> &'static str {
        SQUARE_PROBE_FAMILY
    }

    fn residual_mask(&self) -> crate::semantic_extension::ResidualSpec {
        crate::semantic_extension::ResidualSpec::input(0)
    }

    fn linear_transpose(
        &self,
        request: crate::semantic_extension::SemanticLinearTransposeRequest<'_>,
        builder: &mut tenferro_runtime::program::SemanticProgramBuilder,
    ) -> Result<Box<[crate::semantic_extension::AdValue]>, crate::semantic_extension::SemanticAdError>
    {
        use crate::semantic_extension::AdValue;
        use tenferro_runtime::program::CoreSemanticOp;

        let (true, AdValue::Value(cotangent)) =
            (request.active_inputs()[0], request.cotangent_outputs()[0])
        else {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        };
        let x = request.primal_input_value(0)?;
        let two_x = builder.add_op(CoreSemanticOp::Add, &[x, x])?[0];
        let dx = builder.add_op(CoreSemanticOp::Mul, &[two_x, cotangent])?[0];
        Ok(vec![AdValue::Value(dx)].into_boxed_slice())
    }
}

fn f64_bits(tensor: &EagerTensor) -> Vec<u64> {
    tensor
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

fn power_runtime() -> (Arc<EagerRuntime>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let rules = crate::semantic_extension::SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(CubicProbeRule))
        .unwrap()
        .with_linear_transpose(Arc::new(CubicProbeRule))
        .unwrap()
        .with_linearize(Arc::new(SquareProbeRule))
        .unwrap()
        .with_linear_transpose(Arc::new(SquareProbeRule))
        .unwrap();
    let ad = crate::AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let cubic_prepare_calls = Arc::new(AtomicUsize::new(0));
    let square_prepare_calls = Arc::new(AtomicUsize::new(0));
    ctx.install_extension_module(Arc::new(PowerModule {
        module_id: ExtensionModuleId::new("tenferro-tests.eager-extension-cubic.module").unwrap(),
        family_id: CUBIC_PROBE_FAMILY,
        engine_id: engine_id.clone(),
        power: 3,
        prepare_calls: Arc::clone(&cubic_prepare_calls),
    }))
    .unwrap();
    ctx.install_extension_module(Arc::new(PowerModule {
        module_id: ExtensionModuleId::new("tenferro-tests.eager-extension-square.module").unwrap(),
        family_id: SQUARE_PROBE_FAMILY,
        engine_id,
        power: 2,
        prepare_calls: Arc::clone(&square_prepare_calls),
    }))
    .unwrap();
    (ctx, cubic_prepare_calls, square_prepare_calls)
}

#[derive(Debug, PartialEq, Eq)]
struct AdPathBits {
    no_grad_y: Vec<u64>,
    grad_y: Vec<u64>,
    grad_recorded: Vec<u64>,
    grad_no_grad: Vec<u64>,
    vjp_y: Vec<u64>,
    vjp_recorded: Vec<u64>,
    vjp_no_grad: Vec<u64>,
    jvp_y: Vec<u64>,
    jvp_recorded: Vec<u64>,
    jvp_no_grad: Vec<u64>,
}

fn run_cubic_ad_paths(
    ctx: &Arc<EagerRuntime>,
    engine: &mut tenferro_cpu::CpuEngine,
    x_values: &[f64],
    cotangent_values: &[f64],
    tangent_values: &[f64],
) -> AdPathBits {
    let op: Arc<dyn ExtensionOp> = Arc::new(CubicProbe);
    let shape = vec![x_values.len()];

    // 1. no_grad forward path
    let x_ng = ctx
        .variable_from(Tensor::from_vec_col_major(shape.clone(), x_values.to_vec()).unwrap())
        .unwrap();
    let no_grad_y = {
        let _guard = ctx.no_grad();
        let y = super::apply_eager(engine, Arc::clone(&op), &[&x_ng])
            .unwrap()
            .remove(0);
        assert!(!y.tracks_grad());
        assert!(y.trace.is_none());
        f64_bits(&y)
    };

    // 2. grad path (both recorded and under no_grad)
    let x_g = ctx
        .variable_from(Tensor::from_vec_col_major(shape.clone(), x_values.to_vec()).unwrap())
        .unwrap();
    let y_g = super::apply_eager(engine, Arc::clone(&op), &[&x_g])
        .unwrap()
        .remove(0);
    assert!(y_g.tracks_grad());
    let (grad_recorded, grad_no_grad) = ctx
        .with_eager_session(engine, |s| {
            let loss = s.reduce_sum(&y_g, None)?;
            let recorded = s.grad(&loss, &x_g)?;
            assert!(recorded.tracks_grad());
            let value_only = {
                let _guard = ctx.no_grad();
                s.grad(&loss, &x_g)?
            };
            assert!(!value_only.tracks_grad());
            Ok::<_, Error>((f64_bits(&recorded), f64_bits(&value_only)))
        })
        .unwrap();

    // 3. vjp path (both recorded and under no_grad)
    let x_v = ctx
        .variable_from(Tensor::from_vec_col_major(shape.clone(), x_values.to_vec()).unwrap())
        .unwrap();
    let ct = ctx
        .constant_from(
            Tensor::from_vec_col_major(shape.clone(), cotangent_values.to_vec()).unwrap(),
        )
        .unwrap();
    let y_v = super::apply_eager(engine, Arc::clone(&op), &[&x_v])
        .unwrap()
        .remove(0);
    let (vjp_recorded, vjp_no_grad) = ctx
        .with_eager_session(engine, |s| {
            let recorded = s.vjp(&y_v, &x_v, &ct)?;
            assert!(recorded.tracks_grad());
            let value_only = {
                let _guard = ctx.no_grad();
                s.vjp(&y_v, &x_v, &ct)?
            };
            assert!(!value_only.tracks_grad());
            Ok::<_, Error>((f64_bits(&recorded), f64_bits(&value_only)))
        })
        .unwrap();

    // 4. jvp path (both recorded and under no_grad)
    let x_j = ctx
        .variable_from(Tensor::from_vec_col_major(shape.clone(), x_values.to_vec()).unwrap())
        .unwrap();
    let t = ctx
        .constant_from(Tensor::from_vec_col_major(shape, tangent_values.to_vec()).unwrap())
        .unwrap();
    let y_j = super::apply_eager(engine, Arc::clone(&op), &[&x_j])
        .unwrap()
        .remove(0);
    let (jvp_recorded, jvp_no_grad) = ctx
        .with_eager_session(engine, |s| {
            let recorded = s.jvp(&y_j, &x_j, &t)?;
            assert!(recorded.tracks_grad());
            let value_only = {
                let _guard = ctx.no_grad();
                s.jvp(&y_j, &x_j, &t)?
            };
            assert!(!value_only.tracks_grad());
            Ok::<_, Error>((f64_bits(&recorded), f64_bits(&value_only)))
        })
        .unwrap();

    AdPathBits {
        no_grad_y,
        grad_y: f64_bits(&y_g),
        grad_recorded,
        grad_no_grad,
        vjp_y: f64_bits(&y_v),
        vjp_recorded,
        vjp_no_grad,
        jvp_y: f64_bits(&y_j),
        jvp_recorded,
        jvp_no_grad,
    }
}

#[test]
fn immediate_extension_cache_cold_vs_warm_is_bit_identical_for_grad_vjp_jvp_and_no_grad() {
    let x_values = [0.3_f64, -1.7, 2.25, -0.125];
    let cotangent_values = [1.5_f64, -0.75, 0.25, 2.1];
    let tangent_values = [-0.6_f64, 1.3, -2.0, 0.4];

    let mut engine = tenferro_cpu::CpuEngine::serial();

    // Cold reference: each path runs on its own fresh EagerRuntime (empty cache).
    let cold = {
        let (ctx, cubic_prepares, _) = power_runtime();
        let x_ng = ctx
            .variable_from(Tensor::from_vec_col_major(vec![4], x_values.to_vec()).unwrap())
            .unwrap();
        let no_grad_y = {
            let _guard = ctx.no_grad();
            let y = super::apply_eager(&mut engine, Arc::new(CubicProbe), &[&x_ng])
                .unwrap()
                .remove(0);
            f64_bits(&y)
        };
        assert_eq!(cubic_prepares.load(Ordering::SeqCst), 1);

        let (ctx, cubic_prepares, _) = power_runtime();
        let x_g = ctx
            .variable_from(Tensor::from_vec_col_major(vec![4], x_values.to_vec()).unwrap())
            .unwrap();
        let y_g = super::apply_eager(&mut engine, Arc::new(CubicProbe), &[&x_g])
            .unwrap()
            .remove(0);
        assert_eq!(cubic_prepares.load(Ordering::SeqCst), 1);
        let (grad_recorded, grad_no_grad) = ctx
            .with_eager_session(&mut engine, |s| {
                let loss = s.reduce_sum(&y_g, None)?;
                let recorded = s.grad(&loss, &x_g)?;
                let value_only = {
                    let _guard = ctx.no_grad();
                    s.grad(&loss, &x_g)?
                };
                Ok::<_, Error>((f64_bits(&recorded), f64_bits(&value_only)))
            })
            .unwrap();

        let (ctx, cubic_prepares, _) = power_runtime();
        let x_v = ctx
            .variable_from(Tensor::from_vec_col_major(vec![4], x_values.to_vec()).unwrap())
            .unwrap();
        let ct = ctx
            .constant_from(Tensor::from_vec_col_major(vec![4], cotangent_values.to_vec()).unwrap())
            .unwrap();
        let y_v = super::apply_eager(&mut engine, Arc::new(CubicProbe), &[&x_v])
            .unwrap()
            .remove(0);
        assert_eq!(cubic_prepares.load(Ordering::SeqCst), 1);
        let (vjp_recorded, vjp_no_grad) = ctx
            .with_eager_session(&mut engine, |s| {
                let recorded = s.vjp(&y_v, &x_v, &ct)?;
                let value_only = {
                    let _guard = ctx.no_grad();
                    s.vjp(&y_v, &x_v, &ct)?
                };
                Ok::<_, Error>((f64_bits(&recorded), f64_bits(&value_only)))
            })
            .unwrap();

        let (ctx, cubic_prepares, _) = power_runtime();
        let x_j = ctx
            .variable_from(Tensor::from_vec_col_major(vec![4], x_values.to_vec()).unwrap())
            .unwrap();
        let t = ctx
            .constant_from(Tensor::from_vec_col_major(vec![4], tangent_values.to_vec()).unwrap())
            .unwrap();
        let y_j = super::apply_eager(&mut engine, Arc::new(CubicProbe), &[&x_j])
            .unwrap()
            .remove(0);
        assert_eq!(cubic_prepares.load(Ordering::SeqCst), 1);
        let (jvp_recorded, jvp_no_grad) = ctx
            .with_eager_session(&mut engine, |s| {
                let recorded = s.jvp(&y_j, &x_j, &t)?;
                let value_only = {
                    let _guard = ctx.no_grad();
                    s.jvp(&y_j, &x_j, &t)?
                };
                Ok::<_, Error>((f64_bits(&recorded), f64_bits(&value_only)))
            })
            .unwrap();

        AdPathBits {
            no_grad_y,
            grad_y: f64_bits(&y_g),
            grad_recorded,
            grad_no_grad,
            vjp_y: f64_bits(&y_v),
            vjp_recorded,
            vjp_no_grad,
            jvp_y: f64_bits(&y_j),
            jvp_recorded,
            jvp_no_grad,
        }
    };

    // Sanity-check analytical values (not a trivial identity).
    for (i, &x) in x_values.iter().enumerate() {
        let y = f64::from_bits(cold.grad_y[i]);
        let g = f64::from_bits(cold.grad_recorded[i]);
        let v = f64::from_bits(cold.vjp_recorded[i]);
        let j = f64::from_bits(cold.jvp_recorded[i]);
        assert!((y - x * x * x).abs() <= 1e-12);
        assert!((g - 3.0 * x * x).abs() <= 1e-12);
        assert!((v - 3.0 * x * x * cotangent_values[i]).abs() <= 1e-12);
        assert!((j - 3.0 * x * x * tangent_values[i]).abs() <= 1e-12);
    }

    // Warm runtime: first pass populates the immediate extension cache;
    // second pass must reuse cached executors (0 new prepares) and match
    // every cold output and gradient bit-for-bit.
    let (warm_ctx, cubic_prepares, square_prepares) = power_runtime();
    let first_pass = run_cubic_ad_paths(
        &warm_ctx,
        &mut engine,
        &x_values,
        &cotangent_values,
        &tangent_values,
    );
    assert_eq!(
        first_pass, cold,
        "first pass on shared runtime must be bit-identical to isolated cold runs"
    );
    let cubic_after_first = cubic_prepares.load(Ordering::SeqCst);
    let square_after_first = square_prepares.load(Ordering::SeqCst);
    assert_eq!(
        cubic_after_first, 1,
        "CubicProbe must prepare once across no_grad, grad, vjp, and jvp"
    );
    assert!(
        square_after_first >= 1,
        "SquareProbe emitted by recorded AD rules must have been prepared"
    );

    let warm_pass = run_cubic_ad_paths(
        &warm_ctx,
        &mut engine,
        &x_values,
        &cotangent_values,
        &tangent_values,
    );
    assert_eq!(
        warm_pass, cold,
        "warm cached runs must be bit-identical to cold runs for no_grad, grad, vjp, and jvp"
    );
    assert_eq!(
        cubic_prepares.load(Ordering::SeqCst),
        cubic_after_first,
        "warm apply_eager must hit the immediate extension cache"
    );
    assert_eq!(
        square_prepares.load(Ordering::SeqCst),
        square_after_first,
        "warm exec_eager_extension_reads during recorded grad/vjp/jvp must hit the immediate extension cache"
    );

    // Warm apply_eager_in_session must also hit the cache and match cold bits.
    let x_session = warm_ctx
        .variable_from(Tensor::from_vec_col_major(vec![4], x_values.to_vec()).unwrap())
        .unwrap();
    let y_session = warm_ctx
        .with_eager_session(&mut engine, |session| {
            super::apply_eager_in_session(session, Arc::new(CubicProbe), &[&x_session])
        })
        .unwrap()
        .remove(0);
    assert_eq!(f64_bits(&y_session), cold.grad_y);
    assert_eq!(cubic_prepares.load(Ordering::SeqCst), cubic_after_first);

    // Cleared cache regime: clear_caches() forces re-preparation across AD paths,
    // and every output/gradient must stay bit-identical to cold and warm runs.
    warm_ctx.clear_caches().unwrap();
    let cleared_pass = run_cubic_ad_paths(
        &warm_ctx,
        &mut engine,
        &x_values,
        &cotangent_values,
        &tangent_values,
    );
    assert_eq!(
        cleared_pass, warm_pass,
        "cleared-cache runs must be bit-identical to warm runs for no_grad, grad, vjp, and jvp"
    );
    let cubic_after_cleared = cubic_prepares.load(Ordering::SeqCst);
    let square_after_cleared = square_prepares.load(Ordering::SeqCst);
    assert_eq!(
        cubic_after_cleared,
        cubic_after_first + 1,
        "clear_caches() must force CubicProbe re-preparation"
    );
    assert!(
        square_after_cleared > square_after_first,
        "clear_caches() must force SquareProbe re-preparation"
    );

    // Bypassed cache regime: runtime reconfiguration bumps the epoch so old
    // entries are bypassed/purged; all AD paths must re-prepare and stay
    // bit-identical to cold, warm, and cleared runs.
    warm_ctx
        .install_extension_module(Arc::new(ExtraNoopModule(
            ExtensionModuleId::new("tenferro-tests.ad-epoch-bump.module").unwrap(),
        )))
        .unwrap();
    let bypassed_pass = run_cubic_ad_paths(
        &warm_ctx,
        &mut engine,
        &x_values,
        &cotangent_values,
        &tangent_values,
    );
    assert_eq!(
        bypassed_pass, warm_pass,
        "epoch-bypassed runs must be bit-identical to warm runs for no_grad, grad, vjp, and jvp"
    );
    let cubic_after_bypassed = cubic_prepares.load(Ordering::SeqCst);
    let square_after_bypassed = square_prepares.load(Ordering::SeqCst);
    assert_eq!(
        cubic_after_bypassed,
        cubic_after_cleared + 1,
        "epoch bump must bypass old CubicProbe cache entry"
    );
    assert!(
        square_after_bypassed > square_after_cleared,
        "epoch bump must bypass old SquareProbe cache entry"
    );

    // Follow-up warm pass at the new epoch hits again and stays bit-identical.
    let new_epoch_warm = run_cubic_ad_paths(
        &warm_ctx,
        &mut engine,
        &x_values,
        &cotangent_values,
        &tangent_values,
    );
    assert_eq!(new_epoch_warm, cold);
    assert_eq!(cubic_prepares.load(Ordering::SeqCst), cubic_after_bypassed);
    assert_eq!(
        square_prepares.load(Ordering::SeqCst),
        square_after_bypassed
    );
}

#[test]
fn immediate_extension_cache_handles_multi_input_and_evicts_lru_at_capacity() {
    let ctx = EagerRuntime::new().unwrap();
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let prepare_calls = Arc::new(AtomicUsize::new(0));
    ctx.install_extension_module(BridgeModule::for_engine_counted(
        engine_id.clone(),
        Arc::clone(&prepare_calls),
    ))
    .unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();

    // Multi-input cache coverage: 2 inputs (stack array arm) and 5 inputs (Vec arm).
    let op2: Arc<dyn ExtensionOp> = Arc::new(BridgeProbe::two());
    let a = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.25_f64, -3.5]).unwrap())
        .unwrap();
    let b1 = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![0.5_f64, 2.0]).unwrap())
        .unwrap();
    let b2_diff_shape = ctx
        .constant_from(Tensor::from_vec_col_major(vec![3], vec![0.5_f64, 2.0, 4.0]).unwrap())
        .unwrap();

    let y_cold = super::apply_eager(&mut engine, Arc::clone(&op2), &[&a, &b1])
        .unwrap()
        .remove(0);
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 1);
    let y_warm = super::apply_eager(&mut engine, Arc::clone(&op2), &[&a, &b1])
        .unwrap()
        .remove(0);
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 1);
    assert_eq!(f64_bits(&y_warm), f64_bits(&y_cold));

    // Changing only the second input's shape must miss and re-prepare.
    let y_b2_cold = super::apply_eager(&mut engine, Arc::clone(&op2), &[&a, &b2_diff_shape])
        .unwrap()
        .remove(0);
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 2);
    let y_b2_warm = super::apply_eager(&mut engine, Arc::clone(&op2), &[&a, &b2_diff_shape])
        .unwrap()
        .remove(0);
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 2);
    assert_eq!(f64_bits(&y_b2_warm), f64_bits(&y_b2_cold));

    // 5-input op exercises the heap fallback arm of with_input_reads.
    let op5: Arc<dyn ExtensionOp> = Arc::new(BridgeProbe { inputs: 5 });
    let y5_cold = super::apply_eager(&mut engine, Arc::clone(&op5), &[&a, &b1, &b1, &b1, &b1])
        .unwrap()
        .remove(0);
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 3);
    let y5_warm = super::apply_eager(&mut engine, Arc::clone(&op5), &[&a, &b1, &b1, &b1, &b1])
        .unwrap()
        .remove(0);
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 3);
    assert_eq!(f64_bits(&y5_warm), f64_bits(&y5_cold));

    // Capacity bound (256) and LRU eviction: start with a clean cache.
    let cap_ctx = EagerRuntime::new().unwrap();
    let cap_prepares = Arc::new(AtomicUsize::new(0));
    cap_ctx
        .install_extension_module(BridgeModule::for_engine_counted(
            engine_id,
            Arc::clone(&cap_prepares),
        ))
        .unwrap();
    let op1: Arc<dyn ExtensionOp> = Arc::new(BridgeProbe::one());
    let cap = super::IMMEDIATE_EXTENSION_CACHE_CAPACITY;
    let tensors: Vec<EagerTensor> = (1..=cap + 1)
        .map(|len| {
            cap_ctx
                .constant_from(Tensor::from_vec_col_major(vec![len], vec![1.0_f64; len]).unwrap())
                .unwrap()
        })
        .collect();

    for tensor in &tensors {
        let _ = super::apply_eager(&mut engine, Arc::clone(&op1), &[tensor]).unwrap();
    }
    assert_eq!(cap_prepares.load(Ordering::SeqCst), cap + 1);

    // Entry 0 (len 1) was evicted when entry `cap` (len 257) was inserted.
    // Touch entry 1 (len 2) first so it becomes MRU and entry 2 (len 3) becomes LRU.
    let _ = super::apply_eager(&mut engine, Arc::clone(&op1), &[&tensors[1]]).unwrap();
    let _ = super::apply_eager(&mut engine, Arc::clone(&op1), &[&tensors[cap]]).unwrap();
    assert_eq!(
        cap_prepares.load(Ordering::SeqCst),
        cap + 1,
        "entries 1..=cap must remain cached"
    );

    // Re-running evicted entry 0 (len 1) must miss and evict LRU entry 2 (len 3).
    let _ = super::apply_eager(&mut engine, Arc::clone(&op1), &[&tensors[0]]).unwrap();
    assert_eq!(cap_prepares.load(Ordering::SeqCst), cap + 2);

    // Entry 1 (promoted to MRU) must still hit; entry 2 (LRU) must now miss.
    let _ = super::apply_eager(&mut engine, Arc::clone(&op1), &[&tensors[1]]).unwrap();
    assert_eq!(cap_prepares.load(Ordering::SeqCst), cap + 2);
    let _ = super::apply_eager(&mut engine, Arc::clone(&op1), &[&tensors[2]]).unwrap();
    assert_eq!(cap_prepares.load(Ordering::SeqCst), cap + 3);
}
