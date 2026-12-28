mod availability;
mod higher_order;
mod higher_order_entry_counts;
mod jvp_variants;
mod leaf_session;
pub(crate) mod lock_counters;
mod multi_input;
mod residual_audit;
mod residuals;
mod saved_value_provenance;
mod variants;

use std::any::Any;
use std::hash::Hasher;
use std::num::NonZeroUsize;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::time::Duration;

use crate::context::AdContext;
use computegraph::graph::{Graph, GraphBuilder};
use computegraph::{OperationRole, ValueRef};
use tenferro_ops::ext_op::ExtensionOp;
use tenferro_ops::input_key::TensorInputKey;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_ops::SymDim;
use tenferro_runtime::{
    ErasedExecutionContext, Error, ExecutionContextIdentity, ExtensionEngine, ExtensionModule,
    ExtensionModuleError, ExtensionModuleId, ExtensionModuleRegistrar, ExtensionPlanningConfig,
    ExtensionPrepareRequest, GraphCompiler, PrepareCapability, PrepareError, PreparedOperation,
    PreparedOperationExecutor, Runtime, TraceContext,
};
use tenferro_tensor::Tensor;
use tenferro_tensor::TypedTensorView;
use tenferro_tensor::{DType, DotGeneralConfig, Engine, TensorElementwise};
use tenferro_tensor::{ErrorKind, ValidationKind};
use tenferro_tensor::{TensorRead, TensorStructural, TensorView, TensorWrite};

use crate::eager_backend::RecordingEngine;
use crate::eager_exec::exec_extension_op_on_tensor_reads;
use crate::semantic_extension::{
    AdValue, SemanticAdError, SemanticExtensionRuleSet, SemanticLinearizeRequest,
    SemanticLinearizeResult, SemanticLinearizeRule,
};
use tenferro_runtime::extension::{ExtensionAliasDeclaration, ExtensionEffectDeclaration};
use tenferro_runtime::program::SemanticProgramBuilder;
use tenferro_runtime::{
    InputSpecializationRequirements, PlacementSpecialization, SpecializationRequirements,
};

use super::{
    eager_op_profile_enabled, eager_op_profile_per_call_us, eager_op_profile_start,
    maybe_print_eager_op_profile, ones_on_engine, print_and_reset_eager_op_profile,
    profile_eager_op_section, record_eager_op_profile, zero_like_tensor, EagerOpProfileEntry,
    EagerRuntime, EagerTensor, EagerValue,
};

fn build_add_mul_reduce_graph(keys: &[TensorInputKey]) -> Arc<Graph<StdTensorOp>> {
    let mut builder = GraphBuilder::<StdTensorOp>::new();
    let lhs = builder.add_input(keys[0].clone());
    let rhs = builder.add_input(keys[1].clone());
    let sum = builder.add_operation(
        StdTensorOp::Add,
        vec![ValueRef::Local(lhs), ValueRef::Local(rhs)],
        OperationRole::Primary,
    )[0];
    let product = builder.add_operation(
        StdTensorOp::Mul,
        vec![ValueRef::Local(sum), ValueRef::Local(rhs)],
        OperationRole::Primary,
    )[0];
    let loss = builder.add_operation(
        StdTensorOp::ReduceSum { axes: vec![0] },
        vec![ValueRef::Local(product)],
        OperationRole::Primary,
    )[0];
    builder.set_outputs(vec![loss]);
    Arc::new(builder.build())
}

#[test]
fn eager_materialization_uses_the_engine() {
    let materializations = Arc::new(AtomicUsize::new(0));
    let mut engine = RecordingEngine::new(Arc::clone(&materializations));
    let probe = Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap();
    let sum = engine
        .add_read(
            TensorRead::from_tensor(&probe),
            TensorRead::from_tensor(&probe),
        )
        .unwrap();
    assert_eq!(sum.as_slice::<f64>().unwrap(), &[4.0]);
    assert_eq!(materializations.load(Ordering::Relaxed), 0);

    let view_data = [1.0_f64, 2.0, 3.0, 4.0];
    let view = TensorView::F64(
        TypedTensorView::from_col_major(&[2, 2], &view_data)
            .unwrap()
            .transpose_view([1, 0])
            .unwrap(),
    );
    let direct = engine
        .to_contiguous_read(TensorRead::from_view(view))
        .unwrap();
    assert_eq!(direct.as_slice::<f64>().unwrap(), &[1.0, 3.0, 2.0, 4.0]);
    assert_eq!(materializations.swap(0, Ordering::Relaxed), 1);

    let mut destination = Tensor::from_vec_col_major(vec![1], vec![0.0_f64]).unwrap();
    engine
        .copy_read_into(
            TensorRead::from_tensor(&probe),
            TensorWrite::from_tensor(&mut destination),
        )
        .unwrap();
    assert_eq!(destination.as_slice::<f64>().unwrap(), &[2.0]);
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap(),
        )
        .unwrap();

    // A host leaf and its compact host duplicate need no kernel.
    let compact = x
        .runtime()
        .with_eager_session(&mut engine, |s| s.duplicate_value(&x))
        .unwrap();
    assert_eq!(compact.as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(materializations.load(Ordering::Relaxed), 0);

    let view = ctx
        .with_eager_session(&mut engine, |s| s.transpose(&x, &[1, 0]))
        .unwrap();
    let compact = view
        .runtime()
        .with_eager_session(&mut engine, |s| s.duplicate_value(&view))
        .unwrap();
    assert_eq!(compact.as_slice::<f64>().unwrap(), &[1.0, 3.0, 2.0, 4.0]);
    assert_eq!(materializations.load(Ordering::Relaxed), 1);
}

#[test]
fn untracked_standard_op_results_do_not_enter_value_record_registry() {
    let ctx = EagerRuntime::new().unwrap();
    let lhs = ctx
        .constant_from(Tensor::from_vec_col_major(vec![1, 1], vec![2.0_f64]).unwrap())
        .unwrap();
    let rhs = ctx
        .constant_from(Tensor::from_vec_col_major(vec![1, 1], vec![3.0_f64]).unwrap())
        .unwrap();
    let records_before = ctx.values.lock().unwrap().len();

    let output = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.dot_general(
                &lhs,
                &rhs,
                DotGeneralConfig {
                    lhs_contracting_dims: [1].as_slice().into(),
                    rhs_contracting_dims: [0].as_slice().into(),
                    lhs_batch_dims: [].as_slice().into(),
                    rhs_batch_dims: [].as_slice().into(),
                },
            )
        })
        .unwrap();

    assert!(!output.tracks_grad());
    assert_eq!(ctx.values.lock().unwrap().len(), records_before);
}

/// tenferro-rs#2780 item 2 / #3145: leaf registration takes one lock
/// acquisition, and a non-leaf tracked op takes zero registry locks (at most one
/// lock per op overall).
#[test]
fn a_tracked_op_takes_one_registry_lock() {
    let ctx = EagerRuntime::new().unwrap();
    // A variable and a constant: one tracked leaf and one untracked input.
    let before_leaf = super::eager_registry_lock_count();
    let x = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap(),
        )
        .unwrap();
    assert_eq!(
        super::eager_registry_lock_count() - before_leaf,
        1,
        "one tracked leaf, one registry lock acquisition"
    );
    let w = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.5, 2.0, 0.25]).unwrap(),
        )
        .unwrap();
    let before = super::eager_registry_lock_count();
    let product = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &w))
        .unwrap();
    assert!(product.tracks_grad());
    assert!(
        super::eager_registry_lock_count() - before <= 1,
        "a tracked op must take at most one registry lock acquisition"
    );
    assert_eq!(
        super::eager_registry_lock_count() - before,
        0,
        "non-leaf tracked ops do not need to touch the leaf registry"
    );
}

/// tenferro-rs#3145: dead-entry pruning is amortized O(1) per leaf registration
/// even when the live set is large and temporary leaves churn at every step.
#[test]
fn leaf_registry_pruning_is_amortized_constant_time() {
    let ctx = EagerRuntime::new().unwrap();
    let live: Vec<_> = (0..256)
        .map(|i| {
            ctx.variable_from(Tensor::from_vec_col_major(vec![1], vec![i as f64]).unwrap())
                .unwrap()
        })
        .collect();
    let sweeps_before = ctx.registry_prune_sweeps();
    for step in 0..512 {
        let temp = ctx
            .variable_from(Tensor::from_vec_col_major(vec![1], vec![step as f64]).unwrap())
            .unwrap();
        drop(temp);
    }
    let sweeps = ctx.registry_prune_sweeps() - sweeps_before;
    assert!(
        (1..=4).contains(&sweeps),
        "512 churn inserts with 256 live leaves should trigger 1..=4 O(1) sweeps, got {sweeps}"
    );
    assert!(ctx.values.lock().unwrap().len() <= 256 * 2 + 32);
    drop(live);
}

#[test]
fn eager_runtime_gradient_helpers_do_not_unwrap_poisoned_locks() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap())
        .unwrap();
    let poisoned_slot = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = x.grad_slot.as_ref().unwrap().lock().unwrap();
        panic!("poison eager gradient slot");
    }));
    assert!(poisoned_slot.is_err());

    assert!(x.grad().is_err());
    assert!(x.clear_grad().is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = x.grad();
        let _ = x.clear_grad();
    }))
    .is_ok());

    let poisoned_registry = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = ctx.values.lock().unwrap();
        panic!("poison eager gradient registry");
    }));
    assert!(poisoned_registry.is_err());

    assert!(ctx.clear_grads().is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ctx.clear_grads();
    }))
    .is_ok());
}

struct EagerOpProfileOverrideGuard;

impl EagerOpProfileOverrideGuard {
    fn set(enabled: bool, print_every: Option<usize>) -> Self {
        super::EAGER_OP_PROFILE_ENABLED_OVERRIDE.with(|state| {
            *state.borrow_mut() = Some(enabled);
        });
        super::EAGER_OP_PROFILE_PRINT_EVERY_OVERRIDE.with(|state| {
            *state.borrow_mut() = Some(print_every);
        });
        super::EAGER_OP_PROFILE_STATE.with(|state| {
            state.borrow_mut().clear();
        });
        Self
    }
}

impl Drop for EagerOpProfileOverrideGuard {
    fn drop(&mut self) {
        super::EAGER_OP_PROFILE_ENABLED_OVERRIDE.with(|state| {
            *state.borrow_mut() = None;
        });
        super::EAGER_OP_PROFILE_PRINT_EVERY_OVERRIDE.with(|state| {
            *state.borrow_mut() = None;
        });
        super::EAGER_OP_PROFILE_STATE.with(|state| {
            state.borrow_mut().clear();
        });
    }
}

#[derive(Clone, Debug)]
struct ReadPathFallbackProbe;

impl ExtensionOp for ReadPathFallbackProbe {
    fn family_id(&self) -> &'static str {
        "tenferro-tests.read-path-fallback-probe.v1"
    }

    fn payload_hash(&self, _hasher: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<ReadPathFallbackProbe>()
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

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

#[test]
fn tensor_read_extension_path_errors_when_runtime_family_is_missing() {
    let op: Arc<dyn ExtensionOp> = Arc::new(ReadPathFallbackProbe);
    let input = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let reads = [TensorRead::from_tensor(&input)];
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&backend).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();

    let err = exec_extension_op_on_tensor_reads(&op, &reads, &mut backend, &runtime)
        .expect_err("runtime owner with missing extension module must not eager fallback");

    let message = err.to_string();
    assert!(message.contains("missing extension module"), "{message}");
    assert!(
        message.contains("tenferro-tests.read-path-fallback-probe.v1"),
        "{message}"
    );
}

#[derive(Debug)]
struct ReadPathFallbackConfig;

impl ExtensionPlanningConfig for ReadPathFallbackConfig {
    fn family_id(&self) -> &'static str {
        "tenferro-tests.read-path-fallback-probe.v1"
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn payload_hash(&self, _state: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionPlanningConfig) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

#[derive(Debug)]
struct ReadPathFallbackEngine {
    engine_id: tenferro_runtime::EngineId,
}

impl ExtensionEngine for ReadPathFallbackEngine {
    fn family_id(&self) -> &'static str {
        "tenferro-tests.read-path-fallback-probe.v1"
    }

    fn engine_id(&self) -> &tenferro_runtime::EngineId {
        &self.engine_id
    }

    fn context_identity(&self) -> ExecutionContextIdentity {
        ExecutionContextIdentity::of::<tenferro_cpu::CpuEngine>()
    }

    fn prepare(
        &self,
        request: ExtensionPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        let prepared = Arc::new(ReadPathFallbackPrepared {
            binding: request.binding().clone(),
        });
        let operation: tenferro_runtime::PreparedOperationHandle =
            Arc::clone(&prepared) as tenferro_runtime::PreparedOperationHandle;
        let executor: tenferro_runtime::PreparedOperationExecutorHandle =
            prepared as tenferro_runtime::PreparedOperationExecutorHandle;
        Ok(PrepareCapability::Prepared(
            tenferro_runtime::PreparedOperationPlan::executable(operation, executor),
        ))
    }
}

#[derive(Debug)]
struct ReadPathFallbackPrepared {
    binding: tenferro_runtime::PreparedOperationBinding,
}

impl PreparedOperation for ReadPathFallbackPrepared {
    fn binding(&self) -> &tenferro_runtime::PreparedOperationBinding {
        &self.binding
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

impl PreparedOperationExecutor for ReadPathFallbackPrepared {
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
                    "read-path-fallback-test",
                    tenferro_runtime::ErrorPhase::Execution,
                    source,
                )
            })?;
        let materialized = backend.to_contiguous_read(inputs[0].clone())?;
        Ok(vec![materialized.duplicate()?])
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
        let materialized = TensorStructural::to_contiguous_read(session, inputs[0].clone())?;
        Ok(vec![materialized.duplicate()?])
    }
}

#[derive(Debug)]
struct ReadPathFallbackModule {
    module_id: ExtensionModuleId,
}

impl ReadPathFallbackModule {
    fn module() -> Arc<dyn ExtensionModule> {
        Arc::new(Self {
            module_id: ExtensionModuleId::new("tenferro-tests.read-path-fallback.module").unwrap(),
        })
    }
}

impl ExtensionModule for ReadPathFallbackModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.module_id
    }

    fn configure(
        &self,
        registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> std::result::Result<(), ExtensionModuleError> {
        let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
        registrar.register_engine(Arc::new(ReadPathFallbackEngine {
            engine_id: engine_id.clone(),
        }))?;
        registrar.register_planning_config(engine_id, Arc::new(ReadPathFallbackConfig))
    }
}

#[test]
fn eager_extension_dispatch_does_not_initialize_lazy_view_materialization_cache() {
    let ctx = EagerRuntime::new().unwrap();

    let x = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        )
        .unwrap();
    let x_t = x
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.transpose(&x, &[1, 0])
        })
        .unwrap();
    assert!(matches!(x_t.tensor_read(), TensorRead::View(_)));

    let outputs = crate::extension::apply_eager_with_extension_session(
        &mut tenferro_cpu::CpuEngine::serial(),
        Arc::new(ReadPathFallbackProbe),
        &[&x_t],
        ReadPathFallbackModule::module(),
    )
    .expect("eager extension dispatch");

    assert_eq!(outputs.len(), 1);
    assert_eq!(
        outputs[0]
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                .duplicate_value(&outputs[0]))
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
}

#[test]
fn eager_op_profile_helpers_cover_enabled_paths() {
    let _guard = EagerOpProfileOverrideGuard::set(true, Some(2));

    assert!(eager_op_profile_enabled());
    assert!(eager_op_profile_start().is_some());
    assert_eq!(profile_eager_op_section("coverage.profile", || 7), 7);
    assert_eq!(
        eager_op_profile_per_call_us(&EagerOpProfileEntry::default()),
        None
    );
    record_eager_op_profile("nary_op.total", Duration::from_micros(3));
    record_eager_op_profile("nary_op.total", Duration::from_micros(5));
    maybe_print_eager_op_profile();
    print_and_reset_eager_op_profile();
}

#[test]
fn eager_op_profile_start_respects_enabled_gate() {
    let _guard = EagerOpProfileOverrideGuard::set(false, None);

    assert!(!eager_op_profile_enabled());
    assert!(eager_op_profile_start().is_none());
}

#[test]
fn standard_graph_op_executes_untracked_outputs_without_trace() {
    let ctx = EagerRuntime::new().unwrap();
    let lhs = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let rhs = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap())
        .unwrap();

    let outputs = EagerTensor::standard_graph_op(
        &mut tenferro_cpu::CpuEngine::serial(),
        &[&lhs, &rhs],
        |keys| Ok(build_add_mul_reduce_graph(keys)),
    )
    .expect("standard graph op");

    assert_eq!(outputs.len(), 1);
    assert!(!outputs[0].tracks_grad());
    assert_eq!(outputs[0].debug_trace_saved_value_count(), None);
    assert_eq!(outputs[0].shape(), &[] as &[usize]);
    assert_eq!(
        outputs[0]
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                .duplicate_value(&outputs[0]))
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        &[36.0]
    );
}

#[test]
fn standard_graph_op_records_one_tracked_graph_and_backpropagates() {
    let ctx = EagerRuntime::new().unwrap();
    let lhs = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let rhs = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap())
        .unwrap();

    let mut outputs = EagerTensor::standard_graph_op(
        &mut tenferro_cpu::CpuEngine::serial(),
        &[&lhs, &rhs],
        |keys| Ok(build_add_mul_reduce_graph(keys)),
    )
    .expect("standard graph op");
    let loss = outputs.pop().expect("one output");

    assert!(loss.tracks_grad());
    assert_eq!(loss.value().unwrap().as_slice::<f64>().unwrap(), &[36.0]);
    assert_eq!(loss.debug_trace_saved_value_count(), None);

    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .expect("backward through recorded graph");
    assert_eq!(
        lhs.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[3.0, 4.0]
    );
    assert_eq!(
        rhs.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[7.0, 10.0]
    );
}

#[test]
fn eager_recording_retains_symbolic_semantic_trace_for_shape_churn() {
    fn compile_square(values: Vec<f64>) -> tenferro_runtime::CompiledGraph {
        let ctx = EagerRuntime::new().unwrap();
        let len = values.len();
        let x = ctx
            .variable_from(Tensor::from_vec_col_major(vec![len], values).unwrap())
            .unwrap();
        let y = x
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
            .unwrap();
        let semantic = y
            .semantic
            .clone()
            .expect("tracked eager output should retain a semantic value");
        assert!(
            !semantic.is_concrete_shape(),
            "eager semantic recording should keep input extents symbolic"
        );

        let replayed = super::replay(&[semantic]).unwrap();
        let mut compiler = GraphCompiler::new();
        compiler.compile_frozen_program(replayed.frozen()).unwrap()
    }

    let program2 = compile_square(vec![2.0, 3.0]);
    let program3 = compile_square(vec![5.0, 7.0, 11.0]);

    assert_eq!(program2.input_count(), 1);
    assert_eq!(program2.output_count(), 1);
    assert_eq!(
        program2.program().semantic_fingerprint(),
        program3.program().semantic_fingerprint()
    );
    assert!(program2.program().semantic_eq(program3.program()));
    assert_eq!(program2.bindings().iter().next().unwrap().1.shape(), &[2]);
    assert_eq!(program3.bindings().iter().next().unwrap().1.shape(), &[3]);
}

#[test]
fn eager_journal_replay_matches_the_traced_path() {
    let trace = TraceContext::new();
    // The replay must build the same semantic program as the traced path for the
    // same leaf and operation sequence: leaves are declared with symbolic
    // extents (InputDim), not concrete ones derived from the bound values, so the
    // fingerprint does not embed eager shapes.
    use std::sync::Arc;
    use tenferro_runtime::ad_support::RetainedValue;
    use tenferro_runtime::extension;

    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();
    let semantic = y
        .semantic
        .clone()
        .expect("tracked eager output should retain a semantic value");

    // Traced-path reference: the same symbolic leaf and Mul op.
    let data = Arc::new(RetainedValue::from_tensor(
        Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap(),
    ));
    let leaf = trace.from_shared_tensor_value_symbolic_shape(data).unwrap();
    let traced = extension::apply_standard_op(StdTensorOp::Mul, &[&leaf, &leaf]).unwrap();

    let replayed = super::replay(&[semantic]).unwrap();
    let mut compiler = GraphCompiler::new();
    let eager_source = compiler.compile_frozen_program(replayed.frozen()).unwrap();
    let mut compiler = GraphCompiler::new();
    let traced_source = compiler.compile(&[&traced[0]], &[]).unwrap();

    assert_eq!(
        eager_source.program().semantic_fingerprint(),
        traced_source.program().semantic_fingerprint(),
        "journal replay must be symbolically consistent with the traced path \
         (leaf extents must be InputDim, not concrete constants)"
    );
}

#[test]
fn eager_runtime_vjp_can_use_semantic_trace_when_gate_enabled() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    let vjp = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.vjp(&y, &x, &seed)
        })
        .unwrap();

    assert_eq!(
        vjp.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 12.0]
    );
}

#[test]
fn eager_runtime_vjp_uses_semantic_trace_for_multi_input_graph_when_gate_enabled() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let y = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![5.0_f64, 7.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let output = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &y))
        .unwrap();

    let dx = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.vjp(&output, &x, &seed)
        })
        .unwrap();
    let dy = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.vjp(&output, &y, &seed)
        })
        .unwrap();

    assert_eq!(dx.value().unwrap().as_slice::<f64>().unwrap(), &[5.0, 14.0]);
    assert_eq!(dy.value().unwrap().as_slice::<f64>().unwrap(), &[2.0, 6.0]);
}

#[test]
fn eager_backward_with_accepts_vector_cotangent_seed() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    y.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward_with(&y, &seed)
        })
        .unwrap();

    assert_eq!(
        x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 12.0]
    );
}

#[test]
fn eager_backward_with_rejects_mismatched_seed_shape() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    let err = y
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward_with(&y, &seed)
        })
        .unwrap_err();

    assert_eq!(
        err.kind(),
        ErrorKind::Validation(ValidationKind::ShapeMismatch)
    );
    assert!(matches!(
        err,
        Error::TensorRuntime(tenferro_tensor::Error::Validation {
            source: tenferro_tensor::ValidationError::ShapeMismatch(_),
            ..
        })
    ));
    assert!(x.grad().unwrap().is_none());
}

#[test]
fn eager_runtime_vjp_returns_composable_tensor_without_touching_grad_slot() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    let dx = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.vjp(&y, &x, &seed)
        })
        .unwrap();

    assert!(dx.tracks_grad());
    assert_eq!(dx.value().unwrap().as_slice::<f64>().unwrap(), &[4.0, 12.0]);
    assert!(x.grad().unwrap().is_none());
}

#[test]
fn eager_functional_ad_reports_inactive_inputs_and_accepts_explicit_rule_context() {
    let ad = AdContext::builder().build().unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();
    let active = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let inactive = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![5.0_f64, 7.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let loss = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.mul(&active, &active)
        })
        .unwrap();

    let inactive_vjp = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.vjp_optional(&loss, &inactive, &seed)
        })
        .unwrap();
    let inactive_jvp = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp_optional(&loss, &inactive, &seed)
        })
        .unwrap();
    assert!(inactive_vjp.is_none());
    assert!(inactive_jvp.is_none());

    let active_vjp = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.vjp_optional(&loss, &active, &seed)
        })
        .unwrap()
        .unwrap();
    let active_jvp = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp_optional(&loss, &active, &seed)
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        active_vjp
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                .duplicate_value(&active_vjp))
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        &[4.0, 6.0]
    );
    assert_eq!(
        active_jvp
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                .duplicate_value(&active_jvp))
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        &[4.0, 6.0]
    );
}

#[test]
fn eager_runtime_jvp_returns_composable_semantic_trace() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    let dy = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&y, &x, &tangent)
        })
        .unwrap();

    assert!(dy.tracks_grad());
    assert_eq!(dy.value().unwrap().as_slice::<f64>().unwrap(), &[4.0, 6.0]);
}

#[test]
fn eager_runtime_ad_transform_cache_reuses_recorded_graph_linearization() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    let whole_vjp = |y: &EagerTensor, x: &EagerTensor, seed: &EagerTensor| {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        super::semantic_eager_vjp_many(&ctx, &mut engine, y, &[x], seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap()
    };

    assert_eq!(ctx.cache_stats().unwrap().ad_transforms.entries, 0);

    let first = whole_vjp(&y, &x, &seed);
    assert_eq!(
        first.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 6.0]
    );
    let after_first = ctx.cache_stats().unwrap().ad_transforms;
    assert!(after_first.entries > 0);

    let second = whole_vjp(&y, &x, &seed);
    assert_eq!(
        second.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 6.0]
    );
    let after_second = ctx.cache_stats().unwrap().ad_transforms;
    assert_eq!(after_second.entries, after_first.entries);
    assert_eq!(after_second.retained_bytes, after_first.retained_bytes);

    ctx.clear_caches().unwrap();
    assert_eq!(ctx.cache_stats().unwrap().ad_transforms.entries, 0);

    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let dy = {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        super::semantic_eager_jvp_whole_journal(
            &ctx,
            &mut engine,
            y.semantic.as_ref().unwrap(),
            x.semantic.as_ref().unwrap(),
            &tangent,
        )
        .unwrap()
        .unwrap()
    };
    assert_eq!(dy.value().unwrap().as_slice::<f64>().unwrap(), &[4.0, 6.0]);
    assert!(ctx.cache_stats().unwrap().ad_transforms.entries > 0);
}

#[test]
fn eager_prepared_derivative_cache_reuses_runtime_preparation() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();
    let whole_vjp = || {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        super::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap()
    };

    assert_eq!(ctx.runtime.cache_stats().unwrap().prepared_plans.entries, 0);

    let first = whole_vjp();
    assert_eq!(
        first.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 6.0]
    );
    let after_first = ctx.runtime.cache_stats().unwrap().prepared_plans;
    assert!(after_first.entries > 0);

    let second = whole_vjp();
    assert_eq!(
        second.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 6.0]
    );
    let after_second = ctx.runtime.cache_stats().unwrap().prepared_plans;
    assert_eq!(after_second.entries, after_first.entries);
    assert_eq!(after_second.hits, after_first.hits);
    assert_eq!(after_second.misses, after_first.misses);
    assert_eq!(after_second.preparations, after_first.preparations);
}

fn vjp_stats(ctx: &EagerRuntime) -> tenferro_runtime::CacheStats {
    ctx.cache_stats().unwrap().prepared_derivatives
}

/// A fingerprint-key hit whose stored source program differs structurally must
/// be a miss that recomputes the derivative. A natural 128-bit collision is
/// unreachable, so the test forces the mismatch: after one VJP populates the
/// cache, the entry under the real key is replaced by one holding the program of
/// a different journal (`x + x`) and a poisoned derivative (no gradient output).
/// Serving that entry would return no gradient; the exact check must miss.
#[test]
fn eager_prepared_derivative_cache_fingerprint_hit_requires_exact_equality() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let (y, other) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            Ok::<_, tenferro_runtime::Error>((s.mul(&x, &x)?, s.add(&x, &x)?))
        })
        .unwrap();
    let vjp = |ctx: &Arc<EagerRuntime>| {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        super::semantic_eager_vjp_many(ctx, &mut engine, &y, &[&x], &seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap()
    };
    let grad = |t: &EagerTensor| t.value().unwrap().as_slice::<f64>().unwrap().to_vec();

    assert_eq!(grad(&vjp(&ctx)), [4.0, 6.0]);
    assert_eq!(vjp_stats(&ctx).hits, 0);
    // Untampered second call is a genuine hit.
    assert_eq!(grad(&vjp(&ctx)), [4.0, 6.0]);
    let before = vjp_stats(&ctx);
    assert_eq!((before.hits, before.entries), (1, 1));

    let different = crate::eager::semantic::replay(&[other.semantic.clone().unwrap()])
        .unwrap()
        .frozen()
        .program
        .clone();
    {
        let mut cache = ctx.lock_prepared_derivative_cache().unwrap();
        let (key, entry) = cache
            .entries
            .iter()
            .next()
            .map(|(k, e)| (k.clone(), e))
            .unwrap();
        assert!(!different.semantic_eq(&entry.source_program));
        let real = &entry.value;
        let poisoned = Arc::new(super::PreparedDerivative {
            program: Arc::clone(&real.program),
            execution_program: Arc::clone(&real.execution_program),
            saved_input_indices: real.saved_input_indices.clone(),
            prepared: Arc::clone(&real.prepared),
            seed_input_index: real.seed_input_index,
            derivative_output_indices: vec![None; real.derivative_output_indices.len()]
                .into_boxed_slice(),
        });
        cache.insert(key, different, poisoned);
    }

    // Same key, structurally different stored program: miss, correct gradient.
    assert_eq!(grad(&vjp(&ctx)), [4.0, 6.0]);
    let after = vjp_stats(&ctx);
    assert_eq!(after.hits, before.hits);
    assert_eq!(after.misses, before.misses + 1);
    assert_eq!(after.entries, 1);
    // The entry was replaced with the real program: the next call hits again.
    assert_eq!(grad(&vjp(&ctx)), [4.0, 6.0]);
    assert_eq!(vjp_stats(&ctx).hits, before.hits + 1);
}

#[test]
fn eager_prepared_derivative_cache_is_visible_and_clearable() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    assert_eq!(ctx.cache_stats().unwrap().prepared_derivatives.entries, 0);

    let first = {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        super::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap()
    };
    assert_eq!(
        first.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 6.0]
    );
    let after_first = ctx.cache_stats().unwrap().prepared_derivatives;
    assert_eq!(after_first.entries, 1);
    assert!(after_first.retained_bytes > 0);

    ctx.clear_prepared_derivative_cache().unwrap();
    let after_clear = ctx.cache_stats().unwrap().prepared_derivatives;
    assert_eq!(after_clear.entries, 0);
    assert_eq!(after_clear.retained_bytes, 0);
    assert_eq!(after_clear.clears, after_first.clears + 1);
}

#[test]
fn eager_prepared_derivative_cache_limit_evicts_lru_entries() {
    let ctx = EagerRuntime::new().unwrap();
    ctx.set_prepared_derivative_cache_limits(crate::AdTransformCacheLimits::new(
        NonZeroUsize::new(1).unwrap(),
    ))
    .unwrap();
    assert_eq!(
        ctx.prepared_derivative_cache_limits()
            .unwrap()
            .max_entries()
            .get(),
        1
    );

    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let _ = {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        super::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap()
    };
    assert_eq!(ctx.cache_stats().unwrap().prepared_derivatives.entries, 1);

    let z = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.add(&x, &x))
        .unwrap();
    let _ = {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        super::semantic_eager_vjp_many(&ctx, &mut engine, &z, &[&x], &seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap()
    };
    let stats = ctx.cache_stats().unwrap().prepared_derivatives;
    assert_eq!(stats.entries, 1);
    assert_eq!(stats.evictions, 1);
}

fn jvp_fallback_fixture(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn tenferro_runtime::ExecutionEngine,
    shape: &[usize],
    x_values: &[f64],
) -> (EagerTensor, EagerTensor, EagerTensor) {
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(shape.to_vec(), x_values.to_vec()).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(
            Tensor::from_vec_col_major(shape.to_vec(), vec![1.0_f64; x_values.len()]).unwrap(),
        )
        .unwrap();
    let y = ctx
        .with_eager_session(engine, |s| {
            let x2 = s.mul(&x, &x)?;
            s.mul(&x2, &x)
        })
        .unwrap();
    // A recorded whole-journal derivative is a SemanticNode::Program, which
    // forces `jvp` onto the whole-journal path even with recording on.
    let dy = super::semantic_eager_vjp_many(ctx, engine, &y, &[&x], &seed)
        .unwrap()
        .pop()
        .flatten()
        .unwrap();
    let tangent = ctx
        .constant_from(
            Tensor::from_vec_col_major(shape.to_vec(), vec![1.0_f64; x_values.len()]).unwrap(),
        )
        .unwrap();
    (x, dy, tangent)
}

fn jvp_values(t: &EagerTensor) -> Vec<f64> {
    t.value().unwrap().as_slice::<f64>().unwrap().to_vec()
}

#[derive(Debug)]
struct EpochAdvanceModule {
    module_id: ExtensionModuleId,
}

impl ExtensionModule for EpochAdvanceModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.module_id
    }

    fn configure(
        &self,
        _registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> std::result::Result<(), ExtensionModuleError> {
        Ok(())
    }
}

/// The probe's provider, but specialized on each input's storage class, which
/// the prepared derivative key's value metadata does not carry.
#[derive(Debug)]
struct PlacementSpecializedEngine(ReadPathFallbackEngine);

impl ExtensionEngine for PlacementSpecializedEngine {
    fn family_id(&self) -> &'static str {
        self.0.family_id()
    }

    fn engine_id(&self) -> &tenferro_runtime::EngineId {
        self.0.engine_id()
    }

    fn context_identity(&self) -> ExecutionContextIdentity {
        self.0.context_identity()
    }

    fn prepare(
        &self,
        request: ExtensionPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        let current = request.specialization().requirements();
        if current
            .inputs()
            .iter()
            .all(|input| input.placement() == PlacementSpecialization::StorageClass)
        {
            return self.0.prepare(request);
        }
        let inputs = current
            .inputs()
            .iter()
            .map(|input| {
                let mut builder = InputSpecializationRequirements::builder();
                builder
                    .dtype(input.specializes_dtype())
                    .rank(input.specializes_rank())
                    .concrete_dimensions(input.concrete_dimensions().to_vec())
                    .layout(input.layout())
                    .alignment_log2(input.alignment_log2())
                    .placement(PlacementSpecialization::StorageClass);
                builder.build().unwrap()
            })
            .collect::<Vec<_>>();
        Ok(PrepareCapability::NeedsSpecialization(
            SpecializationRequirements::new(inputs),
        ))
    }
}

#[derive(Debug)]
struct PlacementSpecializedModule {
    module_id: ExtensionModuleId,
}

impl ExtensionModule for PlacementSpecializedModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.module_id
    }

    fn configure(
        &self,
        registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> std::result::Result<(), ExtensionModuleError> {
        let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
        registrar.register_engine(Arc::new(PlacementSpecializedEngine(
            ReadPathFallbackEngine {
                engine_id: engine_id.clone(),
            },
        )))?;
        registrar.register_planning_config(engine_id, Arc::new(ReadPathFallbackConfig))
    }
}

#[derive(Debug)]
struct ProbeLinearizeRule;

impl SemanticLinearizeRule for ProbeLinearizeRule {
    fn family_id(&self) -> &'static str {
        "tenferro-tests.read-path-fallback-probe.v1"
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> std::result::Result<SemanticLinearizeResult, SemanticAdError> {
        let tangent = match request.tangent_inputs()[0] {
            AdValue::Absent => AdValue::Absent,
            AdValue::Value(value) => {
                AdValue::Value(builder.add_extension(Arc::new(ReadPathFallbackProbe), &[value])?[0])
            }
        };
        Ok(SemanticLinearizeResult::new(
            [tangent],
            request.primal_outputs().iter().copied(),
        ))
    }
}

#[test]
fn eager_prepared_derivative_cache_does_not_reuse_another_projection() {
    let mut rules = SemanticExtensionRuleSet::new();
    rules
        .register_linearize(Arc::new(ProbeLinearizeRule))
        .unwrap();
    let ad = AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();
    ctx.install_extension_module(Arc::new(PlacementSpecializedModule {
        module_id: ExtensionModuleId::new("tenferro-tests.placement-specialized.module").unwrap(),
    }))
    .unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();

    let mut cases = Vec::new();
    for memory_kind in [
        tenferro_tensor::MemoryKind::UnpinnedHost,
        tenferro_tensor::MemoryKind::PinnedHost,
    ] {
        let mut value =
            tenferro_tensor::TypedTensor::<f64>::from_vec_col_major(vec![], vec![3.0]).unwrap();
        value
            .set_placement(tenferro_tensor::Placement {
                memory_kind,
                device: None,
                cpu_affinity: None,
            })
            .unwrap();
        let x = ctx.variable_from(Tensor::from(value)).unwrap();
        let seed = ctx
            .constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap())
            .unwrap();
        let y = ctx
            .with_eager_session(&mut engine, |s| s.mul(&x, &x))
            .unwrap();
        // A `SemanticNode::Program` input sends `jvp` to the whole-journal path.
        let dy = super::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap();
        let z = crate::extension::apply_eager(&mut engine, Arc::new(ReadPathFallbackProbe), &[&dy])
            .unwrap()
            .pop()
            .unwrap();
        cases.push((x, z));
    }
    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap())
        .unwrap();
    ctx.clear_prepared_derivative_cache().unwrap();

    for (x, z) in &cases {
        let result = ctx
            .with_eager_session(&mut engine, |s| s.jvp(z, x, &tangent))
            .unwrap();
        assert_eq!(jvp_values(&result), [2.0]);
    }
    let stats = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
    assert_eq!((stats.entries, stats.hits, stats.misses), (2, 0, 2));
}

#[test]
fn eager_prepared_derivative_cache_separates_staged_input_signatures() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let (x, dy, tangent) = jvp_fallback_fixture(&ctx, &mut engine, &[], &[3.0]);
    // Same program and value metadata; only the leaf placement differs.
    let mut pinned =
        tenferro_tensor::TypedTensor::<f64>::from_vec_col_major(vec![], vec![3.0]).unwrap();
    pinned
        .set_placement(tenferro_tensor::Placement {
            memory_kind: tenferro_tensor::MemoryKind::PinnedHost,
            device: None,
            cpu_affinity: None,
        })
        .unwrap();
    let pinned_x = ctx.variable_from(Tensor::from(pinned)).unwrap();
    let pinned_dy = ctx
        .with_eager_session(&mut engine, |s| {
            let x2 = s.mul(&pinned_x, &pinned_x)?;
            s.mul(&x2, &pinned_x)
        })
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap())
        .unwrap();
    let pinned_dy =
        super::semantic_eager_vjp_many(&ctx, &mut engine, &pinned_dy, &[&pinned_x], &seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap();
    ctx.clear_prepared_derivative_cache().unwrap();

    for (expected_hits, expected_misses) in [(0, 2), (2, 2)] {
        for (dy, x) in [(&dy, &x), (&pinned_dy, &pinned_x)] {
            let result = ctx
                .with_eager_session(&mut engine, |s| s.jvp(dy, x, &tangent))
                .unwrap();
            assert_eq!(jvp_values(&result), [18.0]);
        }
        let stats = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        assert_eq!(stats.entries, 2);
        assert_eq!(stats.hits, expected_hits);
        assert_eq!(stats.misses, expected_misses);
    }
}

#[test]
fn eager_prepared_derivative_cache_separates_copied_input_signatures() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let (x, dy, tangent) = jvp_fallback_fixture(&ctx, &mut engine, &[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    // Transposed leaves are not engine-ready, so each run binds an engine copy.
    // The copy keeps the source's placement, the only difference between them.
    let outputs = [
        tenferro_tensor::MemoryKind::UnpinnedHost,
        tenferro_tensor::MemoryKind::PinnedHost,
    ]
    .map(|memory_kind| {
        let mut value = tenferro_tensor::TypedTensor::<f64>::from_vec_col_major(
            vec![2, 2],
            vec![10.0, 20.0, 30.0, 40.0],
        )
        .unwrap();
        value
            .set_placement(tenferro_tensor::Placement {
                memory_kind: memory_kind.clone(),
                device: None,
                cpu_affinity: None,
            })
            .unwrap();
        let value = ctx.constant_from(Tensor::from(value)).unwrap();
        let strided = ctx
            .with_eager_session(&mut engine, |s| {
                let transposed = s.transpose(&value, &[1, 0])?;
                s.detach(&transposed)
            })
            .unwrap();
        let read = strided.retained_record().tensor_read().unwrap();
        assert!(!read.is_col_major_contiguous().unwrap());
        assert_eq!(read.placement().memory_kind, memory_kind);
        ctx.with_eager_session(&mut engine, |s| s.mul(&dy, &strided))
            .unwrap()
    });
    let cotangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4]).unwrap())
        .unwrap();
    ctx.clear_prepared_derivative_cache().unwrap();

    let expected = [60.0, 360.0, 360.0, 960.0];
    for (expected_hits, expected_misses) in [(0, 2), (2, 2)] {
        for output in &outputs {
            let jvp = ctx
                .with_eager_session(&mut engine, |s| s.jvp(output, &x, &tangent))
                .unwrap();
            assert_eq!(jvp_values(&jvp), expected);
            let vjp = super::semantic_eager_vjp_many(&ctx, &mut engine, output, &[&x], &cotangent)
                .unwrap()
                .pop()
                .flatten()
                .unwrap();
            assert_eq!(jvp_values(&vjp), expected);
        }
        let stats = ctx.cache_stats().unwrap();
        for stats in [
            stats.prepared_derivatives_jvp,
            stats.prepared_derivatives_vjp,
        ] {
            assert_eq!(
                (stats.entries, stats.hits, stats.misses),
                (2, expected_hits, expected_misses)
            );
        }
    }
}

#[test]
fn eager_prepared_derivative_cache_reuses_tracked_jvp_program() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let (x, dy, tangent) = jvp_fallback_fixture(&ctx, &mut engine, &[], &[3.0]);
    ctx.clear_prepared_derivative_cache().unwrap();

    let first = ctx
        .with_eager_session(&mut engine, |s| s.jvp(&dy, &x, &tangent))
        .unwrap();
    assert_eq!(jvp_values(&first), [18.0]);
    let after_first = ctx.cache_stats().unwrap();
    assert_eq!(after_first.prepared_derivatives.entries, 1);
    assert_eq!(after_first.prepared_derivatives_jvp.entries, 1);
    assert_eq!(after_first.prepared_derivatives_vjp.entries, 0);
    assert_eq!(after_first.prepared_derivatives_jvp.misses, 1);
    assert_eq!(after_first.prepared_derivatives_jvp.hits, 0);

    let compiles_before = tenferro_runtime::frozen_program_compile_count();
    let prepares_before = tenferro_runtime::runtime_prepare_count();
    let second = ctx
        .with_eager_session(&mut engine, |s| s.jvp(&dy, &x, &tangent))
        .unwrap();
    assert_eq!(jvp_values(&second), [18.0]);
    assert_eq!(
        tenferro_runtime::frozen_program_compile_count(),
        compiles_before,
        "warm tracked jvp must not compile a frozen program"
    );
    assert_eq!(
        tenferro_runtime::runtime_prepare_count(),
        prepares_before,
        "warm tracked jvp must not call Runtime::prepare"
    );
    let after_second = ctx.cache_stats().unwrap();
    assert_eq!(after_second.prepared_derivatives_jvp.entries, 1);
    assert_eq!(after_second.prepared_derivatives_jvp.hits, 1);
    assert_eq!(after_second.prepared_derivatives_jvp.misses, 1);
    assert_eq!(after_second.prepared_derivatives_vjp.entries, 0);
    assert_eq!(after_second.prepared_derivatives.entries, 1);

    // The warm recorded result stays composable: higher-order AD over it
    // matches the uncached whole-journal values (6x at x = 3 gives 6).
    assert!(
        second.tracks_grad(),
        "warm tracked jvp must track gradients"
    );
    assert!(
        second.semantic.as_ref().unwrap().is_program(),
        "warm tracked jvp is recorded as one semantic program value"
    );
    let jvp_of_jvp = ctx
        .with_eager_session(&mut engine, |s| s.jvp(&second, &x, &tangent))
        .unwrap();
    assert_eq!(jvp_values(&jvp_of_jvp), [6.0]);
    let grad_of_jvp = ctx
        .with_eager_session(&mut engine, |s| s.grad(&second, &x))
        .unwrap();
    assert_eq!(jvp_values(&grad_of_jvp), [6.0]);
}

#[test]
fn eager_prepared_derivative_cache_jvp_hit_is_bit_identical_to_cold_run() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    // Inexact inputs, so that a different evaluation order would show in the bits.
    let (x, dy, tangent) = jvp_fallback_fixture(&ctx, &mut engine, &[3], &[0.1, 1.0 / 3.0, -2.7]);
    let bits = |t: &EagerTensor| {
        jvp_values(t)
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let mut jvp = || {
        ctx.with_eager_session(&mut engine, |s| s.jvp(&dy, &x, &tangent))
            .unwrap()
    };
    ctx.clear_prepared_derivative_cache().unwrap();

    let cold = jvp();
    let warm = jvp();
    let stats = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
    assert_eq!((stats.misses, stats.hits), (1, 1), "second call must hit");
    assert_eq!(bits(&warm), bits(&cold));

    ctx.clear_prepared_derivative_cache().unwrap();
    let recompiled = jvp();
    let stats = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
    // Clearing also resets the statistics.
    assert_eq!(
        (stats.misses, stats.hits),
        (1, 0),
        "cleared cache must miss"
    );
    assert_eq!(bits(&recompiled), bits(&warm));
}

#[test]
fn eager_prepared_derivative_cache_jvp_misses_on_target_epoch_metadata_and_active_input() {
    // Engine target: the CPU provider has one device target per runtime, so a
    // second registered CPU engine id is rejected; check the key lookup with
    // only `target` changed.
    {
        let ctx = EagerRuntime::new().unwrap();
        let mut engine = tenferro_cpu::CpuEngine::serial();
        let (x, dy, tangent) = jvp_fallback_fixture(&ctx, &mut engine, &[], &[3.0]);
        ctx.clear_prepared_derivative_cache().unwrap();

        let _ = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&dy, &x, &tangent))
            .unwrap();
        let before = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        let (mut key, source_program) = {
            let cache = ctx.lock_prepared_derivative_cache().unwrap();
            let (key, entry) = cache.entries.iter().next().unwrap();
            (key.clone(), Arc::clone(&entry.source_program))
        };
        let target = key.target.clone();
        key.target = tenferro_runtime::EngineTarget::new(
            tenferro_runtime::EngineId::new("tenferro-tests.jvp-target.v1").unwrap(),
            target.context_identity(),
            target.allocation_domain(),
        );
        let miss = ctx
            .lock_prepared_derivative_cache()
            .unwrap()
            .get(&key, &source_program);
        assert!(miss.is_none());
        let after = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        assert_eq!(after.misses, before.misses + 1, "target change must miss");
        assert_eq!(after.entries, 1);
    }

    // Runtime epoch: installing a module advances the epoch without changing
    // the engine target.
    {
        let ctx = EagerRuntime::new().unwrap();
        let mut engine = tenferro_cpu::CpuEngine::serial();
        let (x, dy, tangent) = jvp_fallback_fixture(&ctx, &mut engine, &[], &[3.0]);
        ctx.clear_prepared_derivative_cache().unwrap();

        let _ = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&dy, &x, &tangent))
            .unwrap();
        let before = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        let epoch_before = ctx.runtime().epoch().unwrap();
        ctx.install_extension_module(Arc::new(EpochAdvanceModule {
            module_id: ExtensionModuleId::new("tenferro-tests.jvp-epoch.v1").unwrap(),
        }))
        .unwrap();
        assert_ne!(ctx.runtime().epoch().unwrap(), epoch_before);
        let value = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&dy, &x, &tangent))
            .unwrap();
        assert_eq!(jvp_values(&value), [18.0]);
        let after = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        assert_eq!(after.misses, before.misses + 1, "epoch change must miss");
        assert_eq!(after.entries, 2);
    }

    // Input metadata: the same graph with a different bound input shape.
    {
        let ctx = EagerRuntime::new().unwrap();
        let mut engine = tenferro_cpu::CpuEngine::serial();
        let (x2, dy2, tangent2) = jvp_fallback_fixture(&ctx, &mut engine, &[2], &[2.0, 3.0]);
        let (x3, dy3, tangent3) = jvp_fallback_fixture(&ctx, &mut engine, &[3], &[2.0, 3.0, 4.0]);
        ctx.clear_prepared_derivative_cache().unwrap();

        let first = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&dy2, &x2, &tangent2))
            .unwrap();
        assert_eq!(jvp_values(&first), [12.0, 18.0]);
        let before = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        let second = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&dy3, &x3, &tangent3))
            .unwrap();
        assert_eq!(jvp_values(&second), [12.0, 18.0, 24.0]);
        let after = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        assert_eq!(after.misses, before.misses + 1, "metadata change must miss");
        assert_eq!(after.entries, 2);
    }

    // Active input: the same source program differentiated with respect to a
    // different leaf changes the active-input mask.
    {
        let ctx = EagerRuntime::new().unwrap();
        let mut engine = tenferro_cpu::CpuEngine::serial();
        let x = ctx
            .variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64]).unwrap())
            .unwrap();
        let w = ctx
            .variable_from(Tensor::from_vec_col_major(vec![], vec![5.0_f64]).unwrap())
            .unwrap();
        let seed = ctx
            .constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap())
            .unwrap();
        let y = ctx
            .with_eager_session(&mut engine, |s| {
                let x2 = s.mul(&x, &x)?;
                s.mul(&x2, &w)
            })
            .unwrap();
        let dy = super::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &seed)
            .unwrap()
            .pop()
            .flatten()
            .unwrap();
        let tangent = ctx
            .constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap())
            .unwrap();
        ctx.clear_prepared_derivative_cache().unwrap();

        let first = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&dy, &x, &tangent))
            .unwrap();
        assert_eq!(jvp_values(&first), [10.0]);
        let before = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        let second = ctx
            .with_eager_session(&mut engine, |s| s.jvp(&dy, &w, &tangent))
            .unwrap();
        assert_eq!(jvp_values(&second), [6.0]);
        let after = ctx.cache_stats().unwrap().prepared_derivatives_jvp;
        assert_eq!(
            after.misses,
            before.misses + 1,
            "active input change must miss"
        );
        assert_eq!(after.entries, 2);
    }
}

#[test]
fn eager_prepared_derivative_cache_jvp_limits_clear_and_split_stats() {
    let ctx = EagerRuntime::new().unwrap();
    ctx.set_prepared_derivative_cache_limits(crate::AdTransformCacheLimits::new(
        NonZeroUsize::new(1).unwrap(),
    ))
    .unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();

    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut engine, |s| s.mul(&x, &x))
        .unwrap();
    let _ = super::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &seed)
        .unwrap()
        .pop()
        .flatten()
        .unwrap();
    let after_vjp = ctx.cache_stats().unwrap();
    assert_eq!(after_vjp.prepared_derivatives_vjp.entries, 1);
    assert_eq!(after_vjp.prepared_derivatives_jvp.entries, 0);
    assert_eq!(after_vjp.prepared_derivatives.entries, 1);

    // Build both fixtures first so the later JVP calls, not the fixture's VJP
    // calls, are what evict the shared-limit entries.
    let (jx, jdy, jtangent) = jvp_fallback_fixture(&ctx, &mut engine, &[], &[3.0]);
    let (other_x, other_dy, other_tangent) =
        jvp_fallback_fixture(&ctx, &mut engine, &[2], &[2.0, 3.0]);
    let evictions_before_jvp = ctx.cache_stats().unwrap().prepared_derivatives.evictions;
    let _ = ctx
        .with_eager_session(&mut engine, |s| s.jvp(&jdy, &jx, &jtangent))
        .unwrap();
    let after_jvp = ctx.cache_stats().unwrap();
    assert_eq!(after_jvp.prepared_derivatives_jvp.entries, 1);
    assert_eq!(
        after_jvp.prepared_derivatives_vjp.entries, 0,
        "the shared limit must evict the VJP entry for the JVP entry"
    );
    assert_eq!(after_jvp.prepared_derivatives.entries, 1);
    assert_eq!(
        after_jvp.prepared_derivatives.evictions,
        evictions_before_jvp + 1
    );

    // A second, distinct JVP program evicts the first JVP entry under the same
    // shared limit.
    let evictions_before_second = ctx.cache_stats().unwrap().prepared_derivatives.evictions;
    let _ = ctx
        .with_eager_session(&mut engine, |s| s.jvp(&other_dy, &other_x, &other_tangent))
        .unwrap();
    let after_second = ctx.cache_stats().unwrap();
    assert_eq!(after_second.prepared_derivatives_jvp.entries, 1);
    assert_eq!(after_second.prepared_derivatives_vjp.entries, 0);
    assert_eq!(after_second.prepared_derivatives.entries, 1);
    assert_eq!(
        after_second.prepared_derivatives.evictions,
        evictions_before_second + 1
    );
    assert_eq!(
        after_second.prepared_derivatives_jvp.evictions,
        after_jvp.prepared_derivatives_jvp.evictions + 1,
        "the second JVP must evict the first JVP entry"
    );

    ctx.clear_prepared_derivative_cache().unwrap();
    let after_clear = ctx.cache_stats().unwrap();
    assert_eq!(after_clear.prepared_derivatives.entries, 0);
    assert_eq!(after_clear.prepared_derivatives_jvp.entries, 0);
    assert_eq!(after_clear.prepared_derivatives_vjp.entries, 0);
    assert_eq!(after_clear.prepared_derivatives.retained_bytes, 0);
    assert_eq!(after_clear.prepared_derivatives_jvp.retained_bytes, 0);
    assert_eq!(
        after_clear.prepared_derivatives.clears,
        after_second.prepared_derivatives.clears + 1
    );
}

#[test]
fn eager_prepared_derivative_cache_empty_saved_charges_graph_and_semantic_once() {
    use std::mem::{size_of, size_of_val};
    use tenferro_runtime::program::ProgramValueMetadata;

    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    let mut engine = tenferro_cpu::CpuEngine::serial();
    let grad = super::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &seed)
        .unwrap()
        .pop()
        .flatten()
        .unwrap();
    assert_eq!(
        grad.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 6.0]
    );

    let cache = ctx.lock_prepared_derivative_cache().unwrap();
    assert_eq!(cache.entries.len(), 1);
    let (key, entry) = cache.entries.iter().next().unwrap();
    let value = entry.value.as_ref();
    assert!(value.saved_input_indices.is_empty());
    assert!(
        Arc::ptr_eq(&value.program, &value.execution_program),
        "empty-saved prepared derivative shares one CompiledGraph Arc"
    );
    assert!(
        value.prepared.has_light_program(),
        "prepared derivative should include the lazily built light program once executed"
    );

    let graph_shell_bytes = super::compiled_graph_shell_retained_bytes(&value.execution_program);
    let semantic_bytes = super::semantic_program_retained_bytes(value.execution_program.program());
    assert!(graph_shell_bytes > 0);
    assert!(semantic_bytes > 0);

    let expected = size_of::<super::PreparedDerivativeCacheKey>()
        + size_of_val(key.active_inputs.as_ref())
        + size_of_val(key.staged_inputs.entries())
        + key.input_metadata.len() * size_of::<ProgramValueMetadata>()
        + size_of::<super::PreparedDerivative>()
        + size_of_val(value.derivative_output_indices.as_ref())
        + size_of_val(value.saved_input_indices.as_slice())
        + value.prepared.retained_bytes()
        + graph_shell_bytes
        + super::semantic_program_retained_bytes(&entry.source_program);

    assert_eq!(entry.retained_bytes, expected);
    assert_eq!(cache.stats().retained_bytes, expected);
    // Neither the shared CompiledGraph nor its SemanticProgram is double-counted.
    assert!(entry.retained_bytes < expected + graph_shell_bytes);
    assert!(entry.retained_bytes < expected + semantic_bytes);
}

#[test]
fn eager_prepared_derivative_cache_with_saved_residual_charges_distinct_graphs_once_each() {
    use std::mem::{size_of, size_of_val};
    use tenferro_runtime::program::ProgramValueMetadata;

    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![0.3_f64, -0.4]).unwrap())
        .unwrap();
    let seed = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.exp(&x))
        .unwrap();

    let mut engine = tenferro_cpu::CpuEngine::serial();
    let grad = super::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &seed)
        .unwrap()
        .pop()
        .flatten()
        .unwrap();
    let actual = grad.value().unwrap().as_slice::<f64>().unwrap();
    assert!((actual[0] - 0.3_f64.exp()).abs() < 1e-12);
    assert!((actual[1] - (-0.4_f64).exp()).abs() < 1e-12);

    let cache = ctx.lock_prepared_derivative_cache().unwrap();
    assert_eq!(cache.entries.len(), 1);
    let (key, entry) = cache.entries.iter().next().unwrap();
    let value = entry.value.as_ref();
    assert!(!value.saved_input_indices.is_empty());
    assert!(!Arc::ptr_eq(&value.program, &value.execution_program));
    assert!(!std::ptr::eq(
        value.program.program(),
        value.execution_program.program()
    ));

    let expected = size_of::<super::PreparedDerivativeCacheKey>()
        + size_of_val(key.active_inputs.as_ref())
        + size_of_val(key.staged_inputs.entries())
        + key.input_metadata.len() * size_of::<ProgramValueMetadata>()
        + size_of::<super::PreparedDerivative>()
        + size_of_val(value.derivative_output_indices.as_ref())
        + size_of_val(value.saved_input_indices.as_slice())
        + value.prepared.retained_bytes()
        + super::compiled_graph_shell_retained_bytes(&value.execution_program)
        + super::compiled_graph_shell_retained_bytes(&value.program)
        + super::semantic_program_retained_bytes(value.program.program())
        + super::semantic_program_retained_bytes(&entry.source_program);

    assert_eq!(entry.retained_bytes, expected);
    assert_eq!(cache.stats().retained_bytes, expected);
}

#[test]
fn eager_prepared_derivative_cache_charges_both_semantics_on_runtime_structural_cache_hit() {
    use std::mem::{size_of, size_of_val};
    use tenferro_runtime::program::ProgramValueMetadata;
    use tenferro_tensor::TensorRead;

    // 1. Run an unprimed VJP to obtain a baseline entry and a `CompiledGraph`
    //    whose `SemanticProgram` we can use to prime a second runtime's cache.
    let ctx_unprimed = EagerRuntime::new().unwrap();
    let x1 = ctx_unprimed
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed1 = ctx_unprimed
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let y1 = ctx_unprimed
        .with_eager_session(&mut engine, |s| s.mul(&x1, &x1))
        .unwrap();
    let _ =
        super::semantic_eager_vjp_many(&ctx_unprimed, &mut engine, &y1, &[&x1], &seed1).unwrap();

    let (prime_graph, unprimed_prepared_bytes, unprimed_entry_bytes) = {
        let cache = ctx_unprimed.lock_prepared_derivative_cache().unwrap();
        assert_eq!(cache.entries.len(), 1);
        let (_key, entry) = cache.entries.iter().next().unwrap();
        assert!(entry.value.saved_input_indices.is_empty());
        (
            Arc::clone(&entry.value.execution_program),
            entry.value.prepared.retained_bytes(),
            entry.retained_bytes,
        )
    };

    // 2. Prime a fresh `EagerRuntime`'s runtime preparation cache with
    //    `prime_graph` (holding `S_1`), then run an eager VJP on a freshly
    //    traced `x2 * x2` so eager AD compiles a distinct, structurally equal
    //    execution graph (`S_2`) that hits the runtime preparation cache.
    let ctx_primed = EagerRuntime::new().unwrap();
    let target = ctx_primed.ensure_engine(&mut engine).unwrap();
    let prime_tensors: Vec<Tensor> = (0..prime_graph.input_count())
        .map(|_| Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .collect();
    let prime_reads: Vec<TensorRead<'_>> =
        prime_tensors.iter().map(TensorRead::from_tensor).collect();
    let _primed = ctx_primed
        .runtime
        .prepare(&prime_graph, &prime_reads, std::slice::from_ref(&target))
        .unwrap();
    let stats_after_prime = ctx_primed.runtime.cache_stats().unwrap().prepared_plans;
    assert!(stats_after_prime.misses >= 1);

    let x2 = ctx_primed
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let seed2 = ctx_primed
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let y2 = ctx_primed
        .with_eager_session(&mut engine, |s| s.mul(&x2, &x2))
        .unwrap();
    let grad2 = super::semantic_eager_vjp_many(&ctx_primed, &mut engine, &y2, &[&x2], &seed2)
        .unwrap()
        .pop()
        .flatten()
        .unwrap();
    assert_eq!(
        grad2.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0, 6.0]
    );

    // Confirm the derivative preparation hit the runtime cache rather than
    // preparing a second root.
    let stats_after_vjp = ctx_primed.runtime.cache_stats().unwrap().prepared_plans;
    assert!(
        stats_after_vjp.hits > stats_after_prime.hits,
        "expected a runtime preparation-cache hit from the primed graph"
    );
    assert_eq!(stats_after_vjp.misses, stats_after_prime.misses);

    let cache = ctx_primed.lock_prepared_derivative_cache().unwrap();
    assert_eq!(cache.entries.len(), 1);
    let (key, entry) = cache.entries.iter().next().unwrap();
    let value = entry.value.as_ref();
    assert!(value.saved_input_indices.is_empty());
    assert!(Arc::ptr_eq(&value.program, &value.execution_program));
    assert!(prime_graph
        .program()
        .semantic_eq(value.execution_program.program()));
    assert!(
        !std::ptr::eq(prime_graph.program(), value.execution_program.program()),
        "primed graph and freshly compiled derivative graph must be distinct allocations"
    );

    // Because `value.prepared` retains both the cached root's `SemanticProgram`
    // (`S_1`) and its own cloned `CompiledGraph`'s `SemanticProgram` (`S_2`),
    // both `Prepared::retained_bytes()` and the eager cache entry must charge
    // the second semantic allocation.
    let extra_semantic_bytes = value.prepared.retained_bytes() - unprimed_prepared_bytes;
    assert!(
        extra_semantic_bytes >= super::semantic_program_retained_bytes(value.execution_program.program()),
        "expected structural cache hit to charge the second SemanticProgram allocation (delta={extra_semantic_bytes})"
    );
    assert_eq!(
        entry.retained_bytes,
        unprimed_entry_bytes + extra_semantic_bytes
    );

    let expected = size_of::<super::PreparedDerivativeCacheKey>()
        + size_of_val(key.active_inputs.as_ref())
        + size_of_val(key.staged_inputs.entries())
        + key.input_metadata.len() * size_of::<ProgramValueMetadata>()
        + size_of::<super::PreparedDerivative>()
        + size_of_val(value.derivative_output_indices.as_ref())
        + size_of_val(value.saved_input_indices.as_slice())
        + value.prepared.retained_bytes()
        + super::compiled_graph_shell_retained_bytes(&value.execution_program)
        + super::semantic_program_retained_bytes(&entry.source_program);
    assert_eq!(entry.retained_bytes, expected);
    assert_eq!(cache.stats().retained_bytes, expected);
}

#[test]
fn eager_functional_grad_can_feed_jvp() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64]).unwrap())
        .unwrap();
    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap())
        .unwrap();
    let loss = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    let grad = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &x)
        })
        .unwrap();
    let hvp = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&grad, &x, &tangent)
        })
        .unwrap();

    assert!(grad.tracks_grad());
    assert_eq!(grad.value().unwrap().as_slice::<f64>().unwrap(), &[6.0]);
    assert_eq!(hvp.value().unwrap().as_slice::<f64>().unwrap(), &[2.0]);
}

#[test]
fn eager_jvp_of_functional_grad_matches_cubic_hvp() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![], vec![3.0_f64]).unwrap())
        .unwrap();
    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap())
        .unwrap();
    let loss = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let x2 = s.mul(&x, &x)?;
            s.mul(&x2, &x)
        })
        .unwrap();

    let grad = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &x)
        })
        .unwrap();
    let hvp = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&grad, &x, &tangent)
        })
        .unwrap();

    assert_eq!(grad.value().unwrap().as_slice::<f64>().unwrap(), &[27.0]);
    assert_eq!(hvp.value().unwrap().as_slice::<f64>().unwrap(), &[18.0]);
}

#[test]
fn eager_no_grad_scope_suppresses_operation_recording() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![1], vec![3.0_f64]).unwrap())
        .unwrap();

    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let _guard = ctx.no_grad();
            s.mul(&x, &x)
        })
        .unwrap();
    let z = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();

    assert!(!y.tracks_grad());
    assert!(z.tracks_grad());
}

#[test]
fn standard_graph_op_rejects_empty_and_cross_context_inputs() {
    let err =
        match EagerTensor::standard_graph_op(&mut tenferro_cpu::CpuEngine::serial(), &[], |_| {
            panic!("empty inputs should fail before graph construction")
        }) {
            Ok(_) => panic!("empty graph op must be rejected"),
            Err(err) => err,
        };
    assert!(
        err.to_string()
            .contains("requires at least one input tensor"),
        "{err}"
    );

    let lhs_ctx = EagerRuntime::new().unwrap();
    let rhs_ctx = EagerRuntime::new().unwrap();
    let lhs = lhs_ctx
        .constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap())
        .unwrap();
    let rhs = rhs_ctx
        .constant_from(Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap())
        .unwrap();

    let err = match EagerTensor::standard_graph_op(
        &mut tenferro_cpu::CpuEngine::serial(),
        &[&lhs, &rhs],
        |_| panic!("cross-context inputs should fail before graph construction"),
    ) {
        Ok(_) => panic!("cross-context graph op must be rejected"),
        Err(err) => err,
    };
    assert!(matches!(err, crate::error::Error::ContextMismatch { .. }));
}

#[test]
fn zero_like_tensor_covers_non_f64_dtypes() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let cases = [
        Tensor::from_vec_col_major(vec![1], vec![1.0_f32]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![1_i32]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap(),
        Tensor::from_vec_col_major(vec![2], vec![true, false]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![num_complex::Complex32::new(1.0, -1.0)]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![num_complex::Complex64::new(1.0, -1.0)]).unwrap(),
    ];

    for input in cases {
        let zero = zero_like_tensor(&input, &mut backend).unwrap();
        assert_eq!(zero.shape(), input.shape());
    }
}

#[test]
fn ones_on_engine_covers_integer_and_bool_dtypes_without_analytic_backend_ops() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let cases = [
        Tensor::from_vec_col_major(vec![1], vec![1_i32]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap(),
        Tensor::from_vec_col_major(vec![2], vec![true, false]).unwrap(),
    ];

    for input in cases {
        let one = ones_on_engine(input.dtype(), input.shape(), &mut backend).unwrap();
        assert_eq!(one.shape(), input.shape());
        assert_eq!(one.dtype(), input.dtype());
    }
}

#[test]
fn untracked_nary_ops_consume_lazy_views_without_materializing_inputs() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        )
        .unwrap();
    let x_t = x
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.transpose(&x, &[1, 0])
        })
        .unwrap();
    assert!(matches!(x_t.tensor_read(), TensorRead::View(_)));

    let doubled = x_t
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.add(&x_t, &x_t)
        })
        .unwrap();
    assert_eq!(
        doubled.value().unwrap().as_slice::<f64>().unwrap(),
        &[2.0, 6.0, 10.0, 4.0, 8.0, 12.0]
    );

    let reduced = x_t
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.reduce_sum(&x_t, Some(&[0]))
        })
        .unwrap();
    assert_eq!(
        reduced.value().unwrap().as_slice::<f64>().unwrap(),
        &[9.0, 12.0]
    );

    let dot = x_t
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.dot_general(
                &x_t,
                &x,
                DotGeneralConfig {
                    lhs_contracting_dims: [1].as_slice().into(),
                    rhs_contracting_dims: [0].as_slice().into(),
                    lhs_batch_dims: [].as_slice().into(),
                    rhs_batch_dims: [].as_slice().into(),
                },
            )
        })
        .unwrap();
    assert_eq!(
        dot.value().unwrap().as_slice::<f64>().unwrap(),
        &[5.0, 11.0, 17.0, 11.0, 25.0, 39.0, 17.0, 39.0, 61.0]
    );
}

#[test]
fn eager_retention_exposes_borrowed_values_and_explicit_duplication() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let sibling = x.clone();

    let value = x.value().unwrap();
    assert_eq!(value.shape(), &[2]);
    drop(value);

    let duplicate = x
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&x)
        })
        .unwrap();
    assert_eq!(duplicate.as_slice::<f64>().unwrap(), &[1.0, 2.0]);

    let error = x.into_value().unwrap_err();
    assert!(matches!(error, crate::IntoValueError::NotUnique(_)));
    drop(sibling);
}

/// The steady-state install must be a real no-op: it must not block on the
/// extension install lock, because `EagerRuntime::install_extension_module`
/// returns from the read-only snapshot check before acquiring it.
#[test]
fn warm_extension_install_skips_install_lock() {
    let ctx = EagerRuntime::new().unwrap();
    let module = ReadPathFallbackModule::module();
    ctx.install_extension_module(Arc::clone(&module)).unwrap();

    let (lock_held_tx, lock_held_rx) = std::sync::mpsc::channel::<()>();
    let install_thread = std::thread::spawn({
        let ctx = Arc::clone(&ctx);
        move || {
            let _guard = ctx.lock_extension_install().unwrap();
            lock_held_tx.send(()).unwrap();
            // Brief hold so a warm install that wrongly blocks on the lock
            // would exceed the assertion below.
            std::thread::sleep(Duration::from_millis(300));
        }
    });
    lock_held_rx.recv().unwrap();

    let started = std::time::Instant::now();
    ctx.install_extension_module(Arc::clone(&module)).unwrap();
    let elapsed = started.elapsed();

    install_thread.join().unwrap();
    assert!(
        elapsed < Duration::from_millis(100),
        "warm install blocked on the install lock: {elapsed:?}"
    );
}

#[test]
fn dropped_values_do_not_accumulate_in_the_runtime_registries() {
    let ctx = EagerRuntime::new().unwrap();
    let keep = ctx
        .variable_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap())
        .unwrap();
    for step in 0..1000 {
        let x = ctx
            .variable_from(Tensor::from_vec_col_major(vec![1], vec![f64::from(step)]).unwrap())
            .unwrap();
        let y = ctx
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &keep))
            .unwrap();
        drop((x, y));
    }
    // Dead weak entries are swept whenever an insert would grow the table, so
    // the registries track live values rather than every value ever created.
    assert!(ctx.values.lock().unwrap().len() < 64);
    assert!(keep.tracks_grad());
}

#[test]
fn untracked_results_are_retained_without_an_allocation_group() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, -2.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.neg(&x))
        .unwrap();

    assert!(!y.tracks_grad());
    // The untracked result holds its tensor whole: the handle presents its
    // owner's own layout, so nothing was pooled and nothing is a view.
    assert!(y.retained_record().is_owner_layout());
    // The borrowed view, a duplicate and ownership extraction all still work.
    assert_eq!(y.value().unwrap().as_slice::<f64>().unwrap(), &[-1.0, 2.0]);
    assert_eq!(
        y.runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                .duplicate_value(&y))
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        &[-1.0, 2.0]
    );
    let owned = match y.into_value() {
        Ok(tensor) => tensor,
        Err(_) => panic!("a unique untracked handle must hand its tensor back"),
    };
    assert_eq!(owned.as_slice::<f64>().unwrap(), &[-1.0, 2.0]);
}

#[test]
fn untracked_op_result_reads_back_from_inline_storage() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, -2.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.neg(&x))
        .unwrap();

    let EagerValue::Inline(inline) = &y.value else {
        panic!("an untracked op result must start inline");
    };
    assert!(!inline.is_promoted());

    assert_eq!(y.dtype(), DType::F64);
    assert_eq!(y.shape(), &[2]);
    assert_eq!(y.value().unwrap().as_slice::<f64>().unwrap(), &[-1.0, 2.0]);
    assert_eq!(y.tensor_read().as_slice::<f64>().unwrap(), &[-1.0, 2.0]);
    let EagerValue::Inline(inline) = &y.value else {
        panic!("reading an untracked result must not promote it");
    };
    assert!(!inline.is_promoted());
}

#[test]
fn clone_view_and_trace_capture_promote_inline_untracked_results() {
    let ctx = EagerRuntime::new().unwrap();
    let source = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let x = ctx.constant_from(source).unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();

    // Clone promotes the inline tensor into one shared retained container.
    let y = ctx.with_eager_session(&mut engine, |s| s.neg(&x)).unwrap();
    let read = y.tensor_read();
    let cloned = y.clone();
    assert_eq!(read.as_slice::<f64>().unwrap(), &[-1.0, -2.0, -3.0, -4.0]);
    let EagerValue::Inline(inline) = &y.value else {
        panic!("clone must keep the original value inline-backed");
    };
    assert!(inline.is_promoted());
    assert!(matches!(cloned.value, EagerValue::Shared(_)));
    assert_eq!(
        cloned.value().unwrap().as_slice::<f64>().unwrap(),
        &[-1.0, -2.0, -3.0, -4.0]
    );
    let y = match y.into_value() {
        Ok(_) => panic!("a cloned inline value must not extract uniquely"),
        Err(crate::IntoValueError::NotUnique(handle)) => handle,
        Err(crate::IntoValueError::Extract { .. }) => panic!("clone must refuse with NotUnique"),
    };
    drop(cloned);
    assert_eq!(
        y.into_value()
            .expect("dropping the clone restores uniqueness")
            .as_slice::<f64>()
            .unwrap(),
        &[-1.0, -2.0, -3.0, -4.0]
    );

    // A structural view promotes the input it shares a layout with.
    let v = ctx.with_eager_session(&mut engine, |s| s.neg(&x)).unwrap();
    let transposed = ctx
        .with_eager_session(&mut engine, |s| s.transpose(&v, &[1, 0]))
        .unwrap();
    let EagerValue::Inline(inline) = &v.value else {
        panic!("transpose must leave the source value inline-backed");
    };
    assert!(inline.is_promoted());
    let transposed_copy = ctx
        .with_eager_session(&mut engine, |s| s.duplicate_value(&transposed))
        .unwrap();
    assert_eq!(
        transposed_copy.as_slice::<f64>().unwrap(),
        &[-1.0, -3.0, -2.0, -4.0]
    );

    // Using an untracked inline value in a tracked op captures its trace.
    let t = ctx.with_eager_session(&mut engine, |s| s.neg(&x)).unwrap();
    let var = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4]).unwrap())
        .unwrap();
    let product = ctx
        .with_eager_session(&mut engine, |s| s.mul(&t, &var))
        .unwrap();
    let EagerValue::Inline(inline) = &t.value else {
        panic!("trace capture must leave the untracked input inline-backed");
    };
    assert!(inline.is_promoted());
    let loss = ctx
        .with_eager_session(&mut engine, |s| s.reduce_sum(&product, None))
        .unwrap();
    ctx.with_eager_session(&mut engine, |s| s.backward(&loss))
        .unwrap();
    assert_eq!(
        var.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[-1.0, -2.0, -3.0, -4.0]
    );
}

#[test]
fn group_backed_tensor_promotion_keeps_outstanding_borrows_valid() {
    use tenferro_tensor::{DynRank, Host, TypedTensor};

    let ctx = EagerRuntime::new().unwrap();
    let host = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(
        vec![2, 2],
        vec![1.0_f64, 2.0, 3.0, 4.0],
    )
    .unwrap();
    let group_tensor = Tensor::from_typed(host.promote().unwrap().into_dynamic());
    assert!(!group_tensor.is_backend_buffer());

    let y = EagerTensor::new_untracked_result(Arc::clone(&ctx), group_tensor).unwrap();
    let EagerValue::Inline(inline) = &y.value else {
        panic!("a host group-backed tensor must canonicalize to inline storage");
    };
    assert!(!inline.is_promoted());

    // Hold both a TensorRead and a shape borrow across promotion.
    let read = y.tensor_read();
    let shape = y.shape();
    let view = y.value().unwrap();
    let cloned = y.clone();

    assert_eq!(shape, &[2, 2]);
    assert_eq!(read.as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(view.as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    let EagerValue::Inline(inline) = &y.value else {
        panic!("promotion keeps the original handle inline-backed");
    };
    assert!(inline.is_promoted());
    assert!(matches!(cloned.value, EagerValue::Shared(_)));
    assert_eq!(
        cloned.value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        y.tensor_read().as_slice::<f64>().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );

    drop(cloned);
    assert_eq!(
        y.into_value()
            .expect("dropping the clone restores uniqueness")
            .as_slice::<f64>()
            .unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn into_value_refuses_while_structural_view_is_alive_and_succeeds_after_drop() {
    let ctx = EagerRuntime::new().unwrap();
    let source = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let x = ctx.constant_from(source).unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();

    let v = ctx.with_eager_session(&mut engine, |s| s.neg(&x)).unwrap();
    let transposed = ctx
        .with_eager_session(&mut engine, |s| s.transpose(&v, &[1, 0]))
        .unwrap();
    assert_eq!(transposed.shape(), &[2, 2]);
    let transposed_copy = ctx
        .with_eager_session(&mut engine, |s| s.duplicate_value(&transposed))
        .unwrap();
    assert_eq!(
        transposed_copy.as_slice::<f64>().unwrap(),
        &[-1.0, -3.0, -2.0, -4.0]
    );

    let v = match v.into_value() {
        Ok(_) => panic!("a live structural view must refuse unique extraction"),
        Err(crate::IntoValueError::NotUnique(handle)) => handle,
        Err(crate::IntoValueError::Extract { .. }) => {
            panic!("a shared structural view must fail with NotUnique")
        }
    };
    drop(transposed);
    let owned = v
        .into_value()
        .expect("dropping the structural view restores uniqueness");
    assert_eq!(owned.as_slice::<f64>().unwrap(), &[-1.0, -2.0, -3.0, -4.0]);
}

#[test]
fn foreign_host_buffer_tensor_promotion_releases_once_and_keeps_borrows_valid() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tenferro_tensor::{HostBuffer, StorageBuffer, TypedTensor};

    struct SendVec(*mut f64, usize, usize);
    // SAFETY: the test only moves the pointer to the release closure, which
    // reconstructs and drops the exclusive `Vec` once.
    unsafe impl Send for SendVec {}
    impl SendVec {
        unsafe fn release(self) {
            drop(unsafe { Vec::from_raw_parts(self.0, self.1, self.2) });
        }
    }

    let released = Arc::new(AtomicUsize::new(0));
    let mut values = vec![1.0_f64, 2.0];
    let allocation = SendVec(values.as_mut_ptr(), values.len(), values.capacity());
    let len = allocation.1;
    let raw_pointer = allocation.0;
    std::mem::forget(values);
    let release = {
        let released = Arc::clone(&released);
        move || {
            released.fetch_add(1, Ordering::SeqCst);
            // SAFETY: `allocation` is the exclusive forgotten `Vec`.
            unsafe { allocation.release() };
        }
    };
    // SAFETY: the forgotten allocation stays live until the release action runs
    // once, and the action frees it on the dropping thread.
    let buffer = match unsafe { HostBuffer::from_foreign(raw_pointer, len, release) } {
        Ok(buffer) => buffer,
        Err(_) => panic!("a valid foreign span was refused"),
    };
    let typed = TypedTensor::<f64>::from_buffer_col_major(
        vec![2],
        StorageBuffer::Host(buffer),
        Default::default(),
    )
    .unwrap();

    let ctx = EagerRuntime::new().unwrap();
    let y = EagerTensor::new_untracked_result(Arc::clone(&ctx), Tensor::from_typed(typed)).unwrap();
    let EagerValue::Inline(inline) = &y.value else {
        panic!("a foreign host tensor must start inline");
    };
    assert!(!inline.is_promoted());
    let read = y.tensor_read();
    let cloned = y.clone();
    assert_eq!(read.as_slice::<f64>().unwrap(), &[1.0, 2.0]);
    assert_eq!(cloned.tensor_read().as_slice::<f64>().unwrap(), &[1.0, 2.0]);
    assert_eq!(released.load(Ordering::SeqCst), 0);

    drop(y);
    assert_eq!(released.load(Ordering::SeqCst), 0);
    drop(cloned);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}

#[test]
fn concurrent_clone_and_reads_on_unpromoted_inline_tensor_succeed() {
    use std::sync::Barrier;

    let ctx = EagerRuntime::new().unwrap();
    let expected = [1.0_f64, 2.0, 3.0, 4.0];
    for _ in 0..128 {
        let y = EagerTensor::new_untracked_result(
            Arc::clone(&ctx),
            Tensor::from_vec_col_major(vec![2, 2], expected.to_vec()).unwrap(),
        )
        .unwrap();
        let EagerValue::Inline(inline) = &y.value else {
            panic!("a host tensor must start inline");
        };
        assert!(!inline.is_promoted());

        let y = Arc::new(y);
        let barrier = Barrier::new(4);
        std::thread::scope(|scope| {
            for id in 0..4 {
                let y = Arc::clone(&y);
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    if id % 2 == 0 {
                        let cloned = (*y).clone();
                        assert_eq!(cloned.tensor_read().as_slice::<f64>().unwrap(), &expected);
                    } else {
                        assert_eq!(y.tensor_read().as_slice::<f64>().unwrap(), &expected);
                        assert_eq!(y.value().unwrap().as_slice::<f64>().unwrap(), &expected);
                    }
                });
            }
        });
        let EagerValue::Inline(inline) = &y.value else {
            panic!("clone must keep the original value inline-backed");
        };
        assert!(inline.is_promoted());
    }
}

#[test]
fn inline_tensor_drop_after_owner_transfer_does_not_double_free() {
    let source = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let inline = match super::InlineTensor::try_new(source) {
        Ok(inline) => inline,
        Err(_) => panic!("a host tensor inlines"),
    };
    let owner = inline
        .owner
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take()
        .expect("inline owner present");
    // Simulate a promotion that took the owner and then unwound before the
    // retained container committed: the moved owner drops first (freeing the
    // backing storage), and reads afterward report the missing owner instead of
    // following a dangling pointer. Dropping the inline handle must not drop
    // the storage again.
    drop(owner);
    assert!(inline.tensor_read().is_err());
    assert_eq!(inline.shape(), &[2]);
    drop(inline);
}

#[test]
fn a_panicking_extension_callback_restores_the_lent_cache_and_breaks_the_engine() {
    use tenferro_runtime::{ExecutionEngine, ExtensionCacheKey};

    let mut engine = tenferro_cpu::CpuEngine::serial();
    let key = ExtensionCacheKey::new("tenferro-tests.eager-cache-panic.v1", "entries", 0);
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::with_lent_extension_caches(&mut engine, |_, caches| {
            caches.put(key, 7_u64, 8);
            panic!("extension callback panic");
        });
    }));
    assert!(unwind.is_err());
    assert!(
        engine.is_broken(),
        "a panic outside an individually guarded tensor operation still breaks the engine"
    );

    let mut caches = engine.take_extension_caches();
    assert_eq!(
        caches.get::<u64>(&key),
        Some(&7),
        "the cache store lent to the callback is restored rather than dropped"
    );
}

#[test]
fn backward_replays_no_journal() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let w = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![5.0_f64, 7.0]).unwrap())
        .unwrap();
    let loss = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let product = s.mul(&x, &w)?;
            s.reduce_sum(&product, Some(&[0]))
        })
        .unwrap();

    assert_eq!(ctx.semantic_replay_count(), 0);
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    assert_eq!(
        ctx.semantic_replay_count(),
        0,
        "backward executes per-variant fragments and replays no journal (#2797)"
    );
    assert_eq!(
        x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[5.0, 7.0]
    );
    assert_eq!(
        w.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[2.0, 3.0]
    );
}

#[test]
fn compact_same_domain_device_reads_are_staged_without_materialization() {
    use tenferro_tensor::{
        AllocationDomainId, BackendStorageHandle, DeviceId, DeviceKind, GpuBackendKind, MemoryKind,
        Placement, StorageBuffer, TensorRead, TensorView, TypedTensor,
    };

    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: Some(DeviceId {
            kind: DeviceKind::Gpu(GpuBackendKind::Cuda),
            ordinal: 0,
        }),
        cpu_affinity: None,
    };
    let typed = TypedTensor::<f64>::from_buffer_col_major(
        vec![6],
        StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(11, 6))),
        placement,
    )
    .expect("backend tensor");
    let tensor = Tensor::from_typed(typed);
    let read = TensorRead::from_tensor(&tensor);
    let domain = read
        .allocation_domain()
        .expect("a backend handle carries its allocation domain");
    let other = AllocationDomainId::fresh();

    assert!(super::read_is_engine_ready(&read, Some(domain)));
    assert!(!super::read_is_engine_ready(&read, Some(other)));
    assert!(!super::read_is_engine_ready(&read, None));
    assert!(super::leaf_can_move_owned_tensor(&tensor, Some(domain)));
    assert!(!super::leaf_can_move_owned_tensor(&tensor, None));

    // A compact same-domain view with a non-zero element offset is borrowed too.
    let view = tensor
        .as_typed::<f64>()
        .expect("f64 backend tensor")
        .backend_region_view(vec![2, 2], vec![1, 2], 2)
        .expect("compact offset view");
    let view_read = TensorRead::from_view(TensorView::F64(view));
    assert_eq!(view_read.offset(), 2);
    assert!(super::read_is_engine_ready(&view_read, Some(domain)));
    assert!(!super::read_is_engine_ready(&view_read, Some(other)));

    let before = crate::eager_materialization_counts();
    let mut staged = super::StagedInputs::new("phase 0 staging test", 1, Some(domain));
    let mut cpu = tenferro_cpu::CpuEngine::serial();
    staged
        .stage(&mut cpu, 0, "residual", view_read)
        .expect("same-domain compact residual is borrowed");
    let reads = staged.reads().expect("staged reads");
    assert_eq!(reads.len(), 1);
    assert_eq!(reads[0].offset(), 2);
    assert_eq!(reads[0].allocation_domain(), Some(domain));
    assert_eq!(
        crate::eager_materialization_counts().since(before),
        crate::EagerMaterializationCounts::zero()
    );
}

#[test]
fn compact_same_domain_device_leaf_retains_descriptor_view_without_materialization() {
    use tenferro_runtime::EngineId;
    use tenferro_tensor::{
        BackendStorageHandle, DeviceId, DeviceKind, GpuBackendKind, MemoryKind, Placement,
        StorageBuffer, TensorRead, TypedTensor,
    };

    let ctx = EagerRuntime::new().expect("eager runtime");
    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: Some(DeviceId {
            kind: DeviceKind::Gpu(GpuBackendKind::Cuda),
            ordinal: 0,
        }),
        cpu_affinity: None,
    };

    for requires_grad in [false, true] {
        let typed = TypedTensor::<f64>::from_buffer_col_major(
            vec![6],
            StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(17, 6))),
            placement.clone(),
        )
        .expect("backend tensor");
        let tensor = Tensor::from_typed(typed);
        let domain = TensorRead::from_tensor(&tensor)
            .allocation_domain()
            .expect("a backend handle carries its allocation domain");
        let mut engine = crate::eager_backend::tests::ForeignEngine::with_allocation_domain(
            EngineId::new("tenferro.test.ad.device-domain.v1").expect("engine id"),
            Some(domain),
        );

        let before = crate::eager_materialization_counts();
        let leaf =
            EagerTensor::new_leaf_in_session(Arc::clone(&ctx), tensor, requires_grad, &mut engine)
                .expect("compact same-domain device leaf");
        assert_eq!(
            crate::eager_materialization_counts().since(before),
            crate::EagerMaterializationCounts::zero(),
            "compact same-domain device leaf must not materialize through the engine"
        );

        let read = leaf.tensor_read();
        assert!(
            matches!(read, TensorRead::View(_)),
            "a device eager leaf must read as a descriptor view"
        );
        assert_eq!(read.allocation_domain(), Some(domain));
        assert!(super::read_is_engine_ready(&read, Some(domain)));

        let stage_before = crate::eager_materialization_counts();
        let mut staged = super::StagedInputs::new("phase 0 leaf view staging", 1, Some(domain));
        staged
            .stage(
                &mut engine,
                0,
                "residual",
                leaf.retained_record().tensor_read().expect("retained read"),
            )
            .expect("descriptor view of compact same-domain leaf is borrowed");
        let reads = staged.reads().expect("staged reads");
        assert_eq!(reads.len(), 1);
        assert!(matches!(reads[0], TensorRead::View(_)));
        assert_eq!(reads[0].allocation_domain(), Some(domain));
        assert_eq!(
            crate::eager_materialization_counts().since(stage_before),
            crate::EagerMaterializationCounts::zero()
        );
    }
}
