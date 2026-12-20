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
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 3);

    // Runtime reconfiguration advances the epoch, so old cached entries do not match.
    ctx.install_extension_module(Arc::new(ExtraNoopModule(
        ExtensionModuleId::new("tenferro-tests.epoch-bump.module").unwrap(),
    )))
    .unwrap();
    let _ = super::apply_eager(&mut engine, Arc::clone(&op), &[&x1]).unwrap();
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 4);
    let _ = super::apply_eager(&mut engine, Arc::clone(&op), &[&x1]).unwrap();
    assert_eq!(prepare_calls.load(Ordering::SeqCst), 4);

    // A foreign engine type sharing the same EngineId must not hit the cache.
    let mut wrong_engine = crate::eager_backend::tests::ForeignEngine::new(engine_id);
    let error = super::apply_eager(&mut wrong_engine, Arc::clone(&op), &[&x1]).unwrap_err();
    assert!(matches!(error, Error::Unsupported { .. }), "{error:?}");
}
