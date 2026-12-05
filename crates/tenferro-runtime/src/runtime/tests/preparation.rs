use std::collections::VecDeque;
use std::hash::Hasher;
use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tenferro_cpu::CpuEngine;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::ext_op::{ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp};
use tenferro_tensor::{DType, MemoryKind, Placement, ShapeVec, StrideVec, Tensor};

use crate::program::{CoreSemanticOp, FrozenProgram, ProgramInputSpec, SemanticProgramBuilder};
use crate::runtime::contract::engine_registration::ExecutableEngineContract;
use crate::runtime::machinery::prepare_memo::{PreparedPlanMemo, PreparedPlanMemoKey};
use crate::runtime::{
    CacheInFlightBehavior, CoreCapabilityBundle, DotGeneralPreparation, DotGeneralPrepareRequest,
    ElementwisePrepareRequest, ElementwiseRuntime, EngineId, EngineRegistration,
    ExecutionContextIdentity, ExtensionEngine, ExtensionModule, ExtensionModuleError,
    ExtensionModuleId, ExtensionModuleRegistrar, ExtensionPlanningConfig, ExtensionPrepareRequest,
    HardwareClassId, InputIngressContract, InputPlacementContract, InputSignature,
    InputSignatureContract, InputSignatureEntry, InputSpecializationRequirements, LayoutClass,
    LayoutRuntime, PrepareCapability, PrepareError, PrepareOptions, PreparedOperation,
    PreparedOperationBinding, PreparedOperationPlan, PreparedPlanCacheStats,
    ProgramPlacementConstraint, ProviderContractError, ProviderDeviceIdentity,
    ProviderExecutableBinding, ProviderId, ProviderPreparationBinding, ResidentOutputContract,
    ResolvedProgramPlacement, Runtime, RuntimeConfigBuilder, RuntimeEpoch, RuntimeId,
    RuntimeInputContract, SpecializationProjection, SpecializationRequirements, StorageClass,
    TransferEndpoint, TransferProvider, TransferRequest,
};

const TEST_EXTENSION_FAMILY: &str = "tenferro.test.identity-extension.v1";

#[test]
fn dispatch_search_budget_stops_before_unbounded_cartesian_enumeration() {
    let mut budget = crate::runtime::machinery::preparation::DispatchSearchBudget::new(3);

    assert!(budget.try_attempt());
    assert!(budget.try_attempt());
    assert!(budget.try_attempt());
    assert!(!budget.try_attempt());
    assert_eq!(budget.attempts(), 3);
    assert_eq!(budget.limit(), 3);
}

#[test]
fn missing_resolved_engine_returns_typed_prepare_error() {
    let runtime = Runtime::builder().build().expect("empty runtime");
    let snapshot = runtime.snapshot().expect("runtime snapshot");
    let engine_id = EngineId::new("tenferro-test.missing-resolved-engine").expect("test engine id");
    let placement = ResolvedProgramPlacement::new(
        engine_id.clone(),
        StorageClass::new("tenferro-test.missing-resolved-storage").expect("test storage class"),
    );

    let candidates = snapshot.engine_views_for_preparation().collect::<Vec<_>>();
    let error = crate::runtime::machinery::preparation::execution_location(&candidates, &placement)
        .expect_err("missing engine must fail");

    assert!(matches!(
        error.as_ref(),
        PrepareError::ResolvedEngineUnavailable {
            engine_id: actual
        } if actual == &engine_id
    ));
}

#[derive(Clone, Debug)]
enum ProviderAction {
    Prepared { retained_bytes: usize },
    NeedsDType,
    NeedsSameRequirements,
}

#[derive(Debug)]
struct RecordingElementwise {
    calls: AtomicUsize,
    actions: Mutex<VecDeque<ProviderAction>>,
}

impl RecordingElementwise {
    fn new(actions: impl Into<VecDeque<ProviderAction>>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            actions: Mutex::new(actions.into()),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Default for RecordingElementwise {
    fn default() -> Self {
        Self::new(VecDeque::from([ProviderAction::Prepared {
            retained_bytes: 17,
        }]))
    }
}

impl ElementwiseRuntime for RecordingElementwise {
    fn prepare(
        &self,
        request: ElementwisePrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let action = self
            .actions
            .lock()
            .expect("test action lock")
            .pop_front()
            .unwrap_or(ProviderAction::Prepared { retained_bytes: 17 });
        match action {
            ProviderAction::Prepared { retained_bytes } => Ok(PrepareCapability::Prepared(
                PreparedOperationPlan::metadata(Arc::new(RecordingPreparedOperation {
                    binding: request.context().binding().clone(),
                    specialization: request.context().specialization().clone(),
                    retained_bytes,
                })),
            )),
            ProviderAction::NeedsDType => {
                let inputs: Vec<_> = request
                    .context()
                    .inputs()
                    .entries()
                    .iter()
                    .map(|_| {
                        let mut builder = InputSpecializationRequirements::builder();
                        builder.dtype(true);
                        builder.build().expect("valid dtype specialization")
                    })
                    .collect();
                Ok(PrepareCapability::NeedsSpecialization(
                    SpecializationRequirements::new(inputs),
                ))
            }
            ProviderAction::NeedsSameRequirements => Ok(PrepareCapability::NeedsSpecialization(
                request.context().specialization().requirements().clone(),
            )),
        }
    }
}

#[derive(Debug)]
struct RecordingPreparedOperation {
    binding: PreparedOperationBinding,
    specialization: SpecializationProjection,
    retained_bytes: usize,
}

#[derive(Debug)]
struct RecordingDotGeneral {
    calls: AtomicUsize,
}

impl RecordingDotGeneral {
    fn new() -> Self {
        Self {
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl DotGeneralPreparation for RecordingDotGeneral {
    fn prepare(
        &self,
        request: DotGeneralPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(PrepareCapability::Prepared(
            PreparedOperationPlan::metadata(Arc::new(RecordingPreparedOperation {
                binding: request.context().binding().clone(),
                specialization: request.context().specialization().clone(),
                retained_bytes: 0,
            })),
        ))
    }
}

#[derive(Debug)]
struct PreparationOnlyLayout;

impl LayoutRuntime for PreparationOnlyLayout {
    fn prepare(
        &self,
        request: crate::runtime::LayoutPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        Ok(PrepareCapability::Prepared(
            PreparedOperationPlan::metadata(Arc::new(RecordingPreparedOperation {
                binding: request.context().binding().clone(),
                specialization: request.context().specialization().clone(),
                retained_bytes: 0,
            })),
        ))
    }
}

impl PreparedOperation for RecordingPreparedOperation {
    fn binding(&self) -> &PreparedOperationBinding {
        &self.binding
    }

    fn specialization(&self) -> &SpecializationProjection {
        &self.specialization
    }

    fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }
}

#[derive(Clone, Debug)]
struct IdentityExtensionOp;

impl ExtensionOp for IdentityExtensionOp {
    fn family_id(&self) -> &'static str {
        TEST_EXTENSION_FAMILY
    }

    fn payload_hash(&self, _hasher: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(Self)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<tenferro_ops::SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

#[derive(Debug)]
struct IdentityExtensionConfig;

impl ExtensionPlanningConfig for IdentityExtensionConfig {
    fn family_id(&self) -> &'static str {
        TEST_EXTENSION_FAMILY
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn payload_hash(&self, _hasher: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionPlanningConfig) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }

    fn retained_bytes(&self) -> usize {
        0
    }
}

#[derive(Debug)]
struct RecordingExtensionEngine {
    engine: EngineId,
    calls: AtomicUsize,
}

impl RecordingExtensionEngine {
    fn new(engine: EngineId) -> Self {
        Self {
            engine,
            calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl ExtensionEngine for RecordingExtensionEngine {
    fn family_id(&self) -> &'static str {
        TEST_EXTENSION_FAMILY
    }

    fn engine_id(&self) -> &EngineId {
        &self.engine
    }

    fn context_identity(&self) -> ExecutionContextIdentity {
        ExecutionContextIdentity::of::<RecordingExtensionEngine>()
    }

    fn prepare(
        &self,
        request: ExtensionPrepareRequest<'_>,
    ) -> Result<PrepareCapability, PrepareError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert_eq!(request.operation().family_id(), TEST_EXTENSION_FAMILY);
        Ok(PrepareCapability::Prepared(
            PreparedOperationPlan::metadata(Arc::new(RecordingPreparedOperation {
                binding: request.binding().clone(),
                specialization: request.specialization().clone(),
                retained_bytes: 23,
            })),
        ))
    }
}

#[derive(Debug)]
struct IdentityExtensionModule {
    id: ExtensionModuleId,
    engine: Arc<RecordingExtensionEngine>,
}

impl ExtensionModule for IdentityExtensionModule {
    fn module_id(&self) -> &ExtensionModuleId {
        &self.id
    }

    fn configure(
        &self,
        registrar: &mut ExtensionModuleRegistrar<'_>,
    ) -> Result<(), ExtensionModuleError> {
        let engine: Arc<dyn ExtensionEngine> = self.engine.clone();
        registrar.register_engine(engine)?;
        registrar.register_planning_config(
            self.engine.engine_id().clone(),
            Arc::new(IdentityExtensionConfig),
        )
    }
}

fn repo_path(path: &str) -> PathBuf {
    let mut root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    root.push("../..");
    root.push(path);
    root
}

fn repo_file(path: &str) -> String {
    std::fs::read_to_string(repo_path(path)).expect("source file must be readable")
}

fn engine_id(value: &str) -> EngineId {
    EngineId::new(value).expect("valid engine id")
}

fn hardware_id(value: &str) -> HardwareClassId {
    HardwareClassId::new(value).expect("valid hardware id")
}

fn storage_class(value: &str) -> StorageClass {
    StorageClass::new(value).expect("valid storage id")
}

fn provider_device_identity(value: &str) -> ProviderDeviceIdentity {
    ProviderDeviceIdentity::new(
        ProviderId::new("tenferro.test.preparation").expect("valid provider id"),
        format!("engine:{value}"),
    )
    .expect("valid provider target")
}

fn layout_class(value: &str) -> LayoutClass {
    LayoutClass::new(value).expect("valid layout id")
}

fn signature_entry(dtype: DType, shape: impl Into<ShapeVec>) -> InputSignatureEntry {
    let shape = shape.into();
    let strides: StrideVec = (0..shape.len())
        .scan(1_isize, |stride, axis| {
            let current = *stride;
            *stride *= shape[axis] as isize;
            Some(current)
        })
        .collect();
    InputSignatureEntry::new(
        dtype,
        shape,
        Placement::default(),
        layout_class("tenferro.layout.compact-col-major.v1"),
        strides,
        Some(3),
    )
    .expect("valid signature entry")
}

fn two_input_add_program() -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let left = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(1024)]))
        .expect("left input");
    let right = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(1024)]))
        .expect("right input");
    let bound = Tensor::from_vec_col_major(vec![1024], vec![1.0_f64; 1024]).expect("bound tensor");
    builder.bind_input(left, bound).expect("input binding");
    let sum = builder
        .add_op(CoreSemanticOp::Add, &[left, right])
        .expect("add op")[0];
    builder.finish(&[sum]).expect("frozen add program")
}

fn core_then_extension_program() -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let left = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(4)]))
        .expect("left input");
    let right = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(4)]))
        .expect("right input");
    let sum = builder
        .add_op(CoreSemanticOp::Add, &[left, right])
        .expect("add op")[0];
    let output = builder
        .add_extension(Arc::new(IdentityExtensionOp), &[sum])
        .expect("extension op")[0];
    builder.finish(&[output]).expect("frozen mixed program")
}

/// A dot-general program whose staging depends on `CompilerOptions`
/// (`dot_decomposer` either keeps one `DotGeneral` or canonicalizes it through
/// transposes and reshapes).
fn two_input_dot_program() -> FrozenProgram {
    let config = tenferro_tensor::DotGeneralConfig {
        lhs_contracting_dims: [2].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    let mut builder = SemanticProgramBuilder::new();
    let left = builder
        .input(ProgramInputSpec::new(
            DType::F64,
            [DimExpr::Const(2), DimExpr::Const(3), DimExpr::Const(4)],
        ))
        .expect("left input");
    let right = builder
        .input(ProgramInputSpec::new(
            DType::F64,
            [DimExpr::Const(4), DimExpr::Const(5)],
        ))
        .expect("right input");
    let output = builder
        .add_op(CoreSemanticOp::DotGeneral { config }, &[left, right])
        .expect("dot op")[0];
    builder.finish(&[output]).expect("frozen dot program")
}

fn two_input_dot_signature() -> InputSignature {
    InputSignature::new(vec![
        signature_entry(DType::F64, vec![2, 3, 4].into_iter().collect::<ShapeVec>()),
        signature_entry(DType::F64, vec![4, 5].into_iter().collect::<ShapeVec>()),
    ])
}

fn dot_decomposer_options() -> crate::CompilerOptions {
    crate::CompilerOptions {
        optimizer: crate::OptimizerConfig {
            dot_decomposer: true,
            ..crate::OptimizerConfig::default()
        },
    }
}

fn two_input_signature(dtype: DType) -> InputSignature {
    InputSignature::new(vec![
        signature_entry(dtype, vec![1024].into_iter().collect::<ShapeVec>()),
        signature_entry(dtype, vec![1024].into_iter().collect::<ShapeVec>()),
    ])
}

fn engine_registration(
    id: &str,
    storage: StorageClass,
    provider: Arc<RecordingElementwise>,
) -> EngineRegistration {
    let mut capabilities = CoreCapabilityBundle::builder();
    capabilities.elementwise(provider);
    let ingress_storage = storage.clone();
    let signature_storage = storage.clone();
    let ingress = InputIngressContract::new(
        InputPlacementContract::new(move |placement, candidate| {
            matches!(
                placement.memory_kind,
                MemoryKind::PinnedHost | MemoryKind::UnpinnedHost
            ) && candidate == &ingress_storage
        }),
        InputSignatureContract::new(move |placement, family, domain, candidate| {
            matches!(
                placement.memory_kind,
                MemoryKind::PinnedHost | MemoryKind::UnpinnedHost
            ) && family.is_none()
                && domain.is_none()
                && candidate == &signature_storage
        }),
        RuntimeInputContract::new(|_, _| true),
        ResidentOutputContract::new(|_, _| true),
    );
    EngineRegistration::executable(
        ProviderExecutableBinding::new(
            engine_id(id),
            hardware_id("tenferro.cpu.host"),
            Arc::from(vec![storage.clone()]),
            storage,
            ExecutableEngineContract::new(
                provider_device_identity(id),
                ExecutionContextIdentity::of::<CpuEngine>(),
                capabilities.build(),
                ingress,
            ),
        )
        .expect("engine registration"),
    )
}

/// Registration whose only executable core capability is dot-general.
fn dot_general_registration(
    id: &str,
    storage: StorageClass,
    provider: Arc<RecordingDotGeneral>,
) -> EngineRegistration {
    let mut capabilities = CoreCapabilityBundle::builder();
    capabilities.dot_general(provider);
    let ingress_storage = storage.clone();
    let signature_storage = storage.clone();
    let ingress = InputIngressContract::new(
        InputPlacementContract::new(move |placement, candidate| {
            matches!(
                placement.memory_kind,
                MemoryKind::PinnedHost | MemoryKind::UnpinnedHost
            ) && candidate == &ingress_storage
        }),
        InputSignatureContract::new(move |placement, family, domain, candidate| {
            matches!(
                placement.memory_kind,
                MemoryKind::PinnedHost | MemoryKind::UnpinnedHost
            ) && family.is_none()
                && domain.is_none()
                && candidate == &signature_storage
        }),
        RuntimeInputContract::new(|_, _| true),
        ResidentOutputContract::new(|_, _| true),
    );
    EngineRegistration::executable(
        ProviderExecutableBinding::new(
            engine_id(id),
            hardware_id("tenferro.cpu.host"),
            Arc::from(vec![storage.clone()]),
            storage,
            ExecutableEngineContract::new(
                provider_device_identity(id),
                ExecutionContextIdentity::of::<CpuEngine>(),
                capabilities.build(),
                ingress,
            ),
        )
        .expect("dot engine registration"),
    )
}

fn preparation_only_constant_registration(id: &str, storage: StorageClass) -> EngineRegistration {
    let mut capabilities = CoreCapabilityBundle::builder();
    capabilities.layout(Arc::new(PreparationOnlyLayout));
    EngineRegistration::preparation_only(
        ProviderPreparationBinding::new(
            engine_id(id),
            provider_device_identity(id),
            ExecutionContextIdentity::of::<CpuEngine>(),
            hardware_id("tenferro.cpu.host"),
            Arc::from(vec![storage.clone()]),
            storage,
            capabilities.build(),
        )
        .expect("preparation-only engine registration"),
    )
}

fn no_input_constant_program() -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let output = builder
        .add_op(
            CoreSemanticOp::Constant {
                dtype: DType::Bool,
                bytes: vec![1],
            },
            &[],
        )
        .expect("constant operation")[0];
    builder.finish(&[output]).expect("constant program")
}

fn runtime_with_engines(registrations: Vec<EngineRegistration>) -> Runtime {
    let mut builder = RuntimeConfigBuilder::new();
    for registration in registrations {
        builder
            .register_engine(registration)
            .expect("register engine");
    }
    builder.build().expect("runtime")
}

fn runtime_with_engines_and_module(
    registrations: Vec<EngineRegistration>,
    module: Arc<dyn ExtensionModule>,
) -> Runtime {
    let mut builder = RuntimeConfigBuilder::new();
    for registration in registrations {
        builder
            .register_engine(registration)
            .expect("register engine");
    }
    builder.install_extension_module(module).expect("module");
    builder.build().expect("runtime")
}

#[test]
fn preparation_only_capabilities_are_rejected_before_schedule_creation() {
    let engine_id = engine_id("tenferro.engine.preparation-only");
    let storage = storage_class("tenferro.storage.preparation-only");
    let runtime = runtime_with_engines(vec![preparation_only_constant_registration(
        engine_id.as_str(),
        storage,
    )]);

    let error = runtime
        .prepare_for(
            &no_input_constant_program(),
            &InputSignature::new(Vec::new()),
            &PrepareOptions::new(),
        )
        .expect_err("preparation-only capabilities must not create an executable schedule");

    assert!(matches!(
        error.as_ref(),
        PrepareError::NoExecutableEngine { engine_id: actual } if actual == &engine_id
    ));
}

#[test]
fn genuinely_ineligible_engine_keeps_the_ordinary_no_match_error() {
    let storage = storage_class("tenferro.storage.ineligible");
    let engine_id = engine_id("tenferro.engine.ineligible");
    let registration = EngineRegistration::preparation_only(
        ProviderPreparationBinding::new(
            engine_id.clone(),
            provider_device_identity(engine_id.as_str()),
            ExecutionContextIdentity::of::<CpuEngine>(),
            hardware_id("tenferro.cpu.host"),
            Arc::from(vec![storage.clone()]),
            storage,
            CoreCapabilityBundle::default(),
        )
        .expect("ineligible engine registration"),
    );
    let runtime = runtime_with_engines(vec![registration]);

    let error = runtime
        .prepare_for(
            &no_input_constant_program(),
            &InputSignature::new(Vec::new()),
            &PrepareOptions::new(),
        )
        .expect_err("an engine without the required capability must not prepare");

    assert!(matches!(
        error.as_ref(),
        PrepareError::NoEligibleEngine { .. }
    ));
}

#[test]
fn prepared_program_is_binding_free_and_shares_staged_root() {
    let frozen = two_input_add_program();
    let provider = Arc::new(RecordingElementwise::default());
    let runtime = runtime_with_engines(vec![engine_registration(
        "tenferro.engine.a",
        storage_class("tenferro.storage.host"),
        provider.clone(),
    )]);

    let prepared = runtime
        .prepare_for(
            &frozen,
            &two_input_signature(DType::F64),
            &PrepareOptions::new(),
        )
        .expect("prepared program");

    assert_eq!(provider.calls(), 1);
    assert!(Arc::ptr_eq(
        prepared.root_for_test().semantic_for_test(),
        &frozen.program
    ));
    assert_eq!(
        prepared
            .root_for_test()
            .staging_for_test()
            .input_slots
            .len(),
        frozen.program.inputs().len()
    );
    assert_eq!(
        prepared.operations_for_test().len(),
        frozen.program.operations().len()
    );
    assert_eq!(
        prepared
            .root_for_test()
            .schedule_for_test()
            .nodes_for_test()
            .len(),
        prepared
            .root_for_test()
            .staging_for_test()
            .instructions
            .len()
    );
    assert_eq!(frozen.bindings.len(), 1);

    let source = repo_file("crates/tenferro-runtime/src/runtime/machinery/preparation.rs");
    let aggregate_region = source
        .split_once("pub(crate) struct PreparedProgramRoot")
        .and_then(|(_, rest)| rest.split_once("impl PreparedProgramRoot"))
        .map(|(body, _)| body)
        .expect("prepared aggregate region");
    for forbidden in [
        "ProgramBindings",
        "Tensor",
        concat!("Traced", "Tensor"),
        concat!("Eager", "Tensor"),
        "Runtime(",
        "buffer",
        "event",
        "transfer",
        "collective",
        "execute",
    ] {
        assert!(
            !aggregate_region.contains(forbidden),
            "prepared aggregate must not retain or expose {forbidden}"
        );
    }
}

#[test]
fn prepared_schedule_keeps_direct_witness_across_reconfigure(
) -> Result<(), Box<dyn std::error::Error>> {
    let frozen = two_input_add_program();
    let signature = two_input_signature(DType::F64);
    let engine = engine_id("tenferro.engine.witness-survival");
    let storage = storage_class("tenferro.storage.witness-survival");
    let runtime = runtime_with_engines(vec![engine_registration(
        engine.as_str(),
        storage.clone(),
        Arc::new(RecordingElementwise::default()),
    )]);
    let prepared = runtime.prepare_for(&frozen, &signature, &PrepareOptions::new())?;
    let old_witness = match &prepared
        .root_for_test()
        .schedule_for_test()
        .nodes_for_test()[0]
    {
        crate::runtime::machinery::schedule::ScheduledNode::Operation(operation) => {
            Arc::clone(operation.location().witness())
        }
        node => panic!("expected operation node, got {node:?}"),
    };

    runtime.reconfigure(|edit| {
        edit.replace_engine(engine_registration(
            engine.as_str(),
            storage,
            Arc::new(RecordingElementwise::default()),
        ))?;
        Ok(())
    })?;
    let current_snapshot = runtime.snapshot()?;
    let current_witness = current_snapshot
        .engine(&engine)
        .expect("replacement engine")
        .executable_witness()
        .expect("replacement witness");

    assert!(!Arc::ptr_eq(&old_witness, current_witness));
    match &prepared
        .root_for_test()
        .schedule_for_test()
        .nodes_for_test()[0]
    {
        crate::runtime::machinery::schedule::ScheduledNode::Operation(operation) => {
            assert!(Arc::ptr_eq(operation.location().witness(), &old_witness));
        }
        node => panic!("expected operation node, got {node:?}"),
    }
    Ok(())
}

#[test]
fn placement_selection_uses_explicit_order_snapshot_order_and_default_storage() {
    let frozen = two_input_add_program();
    let provider_a = Arc::new(RecordingElementwise::default());
    let provider_b = Arc::new(RecordingElementwise::default());
    let storage_a = storage_class("tenferro.storage.a");
    let storage_b = storage_class("tenferro.storage.b");
    let runtime = runtime_with_engines(vec![
        engine_registration("tenferro.engine.b", storage_b.clone(), provider_b.clone()),
        engine_registration("tenferro.engine.a", storage_a.clone(), provider_a.clone()),
    ]);

    let explicit = PrepareOptions::new().with_placement(
        ProgramPlacementConstraint::new(
            vec![
                engine_id("tenferro.engine.b"),
                engine_id("tenferro.engine.a"),
            ],
            None,
        )
        .expect("explicit placement"),
    );
    let prepared_b = runtime
        .prepare_for(&frozen, &two_input_signature(DType::F64), &explicit)
        .expect("prepared explicit");
    assert_eq!(
        prepared_b.operations_for_test()[0].binding().engine_id(),
        &engine_id("tenferro.engine.b")
    );

    let prepared_a = runtime
        .prepare_for(
            &frozen,
            &two_input_signature(DType::F64),
            &PrepareOptions::new(),
        )
        .expect("prepared default");
    assert_eq!(
        prepared_a.operations_for_test()[0].binding().engine_id(),
        &engine_id("tenferro.engine.a")
    );
    assert_eq!(
        prepared_a.root_for_test().resolved_placement_for_test(),
        &ResolvedProgramPlacement::new(engine_id("tenferro.engine.a"), storage_a)
    );
}

#[test]
fn per_operation_placement_can_mix_same_storage_core_and_extension_engines() {
    let frozen = core_then_extension_program();
    let core_provider = Arc::new(RecordingElementwise::default());
    let extension_engine_id = engine_id("tenferro.engine.extension");
    let extension_engine = Arc::new(RecordingExtensionEngine::new(extension_engine_id.clone()));
    let storage = storage_class("tenferro.storage.host");
    let runtime = runtime_with_engines_and_module(
        vec![
            engine_registration(
                "tenferro.engine.core",
                storage.clone(),
                core_provider.clone(),
            ),
            EngineRegistration::executable(
                ProviderExecutableBinding::new(
                    extension_engine_id.clone(),
                    hardware_id("tenferro.cpu.host"),
                    Arc::from(vec![storage.clone()]),
                    storage.clone(),
                    ExecutableEngineContract::new(
                        provider_device_identity(extension_engine_id.as_str()),
                        ExecutionContextIdentity::of::<CpuEngine>(),
                        CoreCapabilityBundle::builder().build(),
                        InputIngressContract::new(
                            InputPlacementContract::new(|_, _| true),
                            InputSignatureContract::new(|_, _, _, _| true),
                            RuntimeInputContract::new(|_, _| true),
                            ResidentOutputContract::new(|_, _| true),
                        ),
                    ),
                )
                .expect("extension engine registration"),
            ),
        ],
        Arc::new(IdentityExtensionModule {
            id: ExtensionModuleId::new("tenferro.module.identity-extension").unwrap(),
            engine: extension_engine.clone(),
        }),
    );
    runtime
        .reconfigure(|edit| {
            edit.register_transfer_provider(
                TransferEndpoint::new(engine_id("tenferro.engine.core"), storage.clone()),
                TransferEndpoint::new(extension_engine_id.clone(), storage.clone()),
                Arc::new(PreparationOnlyTransfer),
            )?;
            Ok(())
        })
        .expect("same-storage transfer route");

    let prepared = runtime
        .prepare_for(
            &frozen,
            &two_input_signature(DType::F64),
            &PrepareOptions::new(),
        )
        .expect("same-storage mixed placement prepares");

    assert_eq!(core_provider.calls(), 1);
    assert_eq!(extension_engine.calls(), 1);
    assert_eq!(
        prepared.operations_for_test()[0].binding().engine_id(),
        &engine_id("tenferro.engine.core")
    );
    assert_eq!(
        prepared.operations_for_test()[1].binding().engine_id(),
        &extension_engine_id
    );
}

#[derive(Debug)]
struct PreparationOnlyTransfer;

impl TransferProvider for PreparationOnlyTransfer {
    fn transfer_blocking(
        &self,
        _request: TransferRequest<'_>,
    ) -> crate::Result<tenferro_tensor::Tensor> {
        Err(crate::Error::Internal(
            "preparation-only transfer provider must not execute".into(),
        ))
    }
}

#[test]
fn ineligible_engine_returns_before_prepared_cache_miss() {
    let frozen = two_input_add_program();
    let storage = storage_class("tenferro.storage.host");
    let runtime = runtime_with_engines(vec![EngineRegistration::preparation_only(
        ProviderPreparationBinding::new(
            engine_id("tenferro.engine.empty"),
            provider_device_identity("tenferro.engine.empty"),
            ExecutionContextIdentity::of::<()>(),
            hardware_id("tenferro.cpu.host"),
            Arc::from(vec![storage.clone()]),
            storage,
            CoreCapabilityBundle::builder().build(),
        )
        .expect("empty engine"),
    )]);

    let error = runtime
        .prepare_for(
            &frozen,
            &two_input_signature(DType::F64),
            &PrepareOptions::new().with_cache_in_flight(CacheInFlightBehavior::Refuse),
        )
        .expect_err("missing elementwise capability");

    assert!(matches!(
        error.as_ref(),
        PrepareError::NoEligibleEngine { .. }
    ));
    assert_eq!(
        runtime
            .cache_stats()
            .expect("cache stats")
            .prepared_plans
            .misses,
        0
    );
}

#[test]
fn specialization_redirects_share_root_and_reproject_each_signature() {
    let frozen = two_input_add_program();
    let provider = Arc::new(RecordingElementwise::new(VecDeque::from([
        ProviderAction::NeedsDType,
        ProviderAction::Prepared { retained_bytes: 21 },
        ProviderAction::Prepared { retained_bytes: 22 },
    ])));
    let runtime = runtime_with_engines(vec![engine_registration(
        "tenferro.engine.a",
        storage_class("tenferro.storage.host"),
        provider.clone(),
    )]);

    let f64_plan = runtime
        .prepare_for(
            &frozen,
            &two_input_signature(DType::F64),
            &PrepareOptions::new(),
        )
        .expect("f64 plan");
    let i32_plan = runtime
        .prepare_for(
            &frozen,
            &two_input_signature(DType::I32),
            &PrepareOptions::new(),
        )
        .expect("i32 plan");

    assert_eq!(provider.calls(), 3);
    assert!(Arc::ptr_eq(
        f64_plan.root_for_test(),
        i32_plan.root_for_test()
    ));
    assert_eq!(
        f64_plan
            .specialization_for_test()
            .inputs()
            .iter()
            .map(|input| input.dtype())
            .collect::<Vec<_>>(),
        vec![Some(DType::F64), Some(DType::F64)]
    );
    assert_eq!(
        i32_plan
            .specialization_for_test()
            .inputs()
            .iter()
            .map(|input| input.dtype())
            .collect::<Vec<_>>(),
        vec![Some(DType::I32), Some(DType::I32)]
    );
}

#[test]
fn nonmonotonic_specialization_response_is_provider_contract_error() {
    let frozen = two_input_add_program();
    let provider = Arc::new(RecordingElementwise::new(VecDeque::from([
        ProviderAction::NeedsSameRequirements,
    ])));
    let runtime = runtime_with_engines(vec![engine_registration(
        "tenferro.engine.a",
        storage_class("tenferro.storage.host"),
        provider,
    )]);

    let error = runtime
        .prepare_for(
            &frozen,
            &two_input_signature(DType::F64),
            &PrepareOptions::new(),
        )
        .expect_err("non-widening specialization");

    assert!(matches!(
        error.as_ref(),
        PrepareError::ProviderContract {
            source: ProviderContractError::NonWideningSpecialization { .. }
        }
    ));
}

#[test]
fn runtime_prepared_cache_controls_are_public_and_affect_runtime_owned_cache() {
    let runtime = Runtime::builder().build().expect("runtime");
    let limits = runtime
        .prepared_cache_limits()
        .expect("prepared limits are readable");
    runtime
        .set_prepared_cache_limits(limits)
        .expect("prepared limits are writable");
    runtime
        .clear_prepared_cache()
        .expect("prepared cache can be cleared");
    runtime
        .clear_caches()
        .expect("aggregate caches can be cleared");
    assert_eq!(
        runtime
            .cache_stats()
            .expect("aggregate stats")
            .prepared_plans,
        Default::default()
    );
}

#[test]
fn phase5_deletes_phase4_only_staging_adapter_name() {
    let source = repo_file("crates/tenferro-runtime/src/compiler/semantic_staging.rs");

    assert!(!source.contains("lower_semantic_to_exec_staging"));
    assert_eq!(
        source
            .matches("pub(crate) fn stage_semantic_program")
            .count(),
        1
    );
}

#[test]
fn phase5_runtime_execution_module_is_the_only_new_execution_owner() {
    let runtime_mod = repo_file("crates/tenferro-runtime/src/runtime/machinery/mod.rs");
    let graph_executor = repo_path("crates/tenferro-runtime/src/graph/executor.rs");
    let graph_mod = repo_file("crates/tenferro-runtime/src/graph/mod.rs");

    assert!(runtime_mod.contains("mod execution;"));
    assert!(runtime_mod.contains("mod schedule;"));
    assert!(
        !graph_executor.exists(),
        "retired graph executor facade file must not remain"
    );
    assert!(
        !graph_mod.contains("mod executor")
            && !graph_mod.contains("pub use executor")
            && !graph_mod.contains("GraphExecutor")
            && !graph_mod.contains("legacy"),
        "retired graph executor facade and legacy execution path must not remain in graph modules"
    );
}

fn memo_key<'a>(
    program: &'a Arc<crate::program::SemanticProgram>,
    runtime_id: RuntimeId,
    epoch: RuntimeEpoch,
    compiler_options: crate::CompilerOptions,
    signature: &'a InputSignature,
    options: &'a PrepareOptions,
) -> PreparedPlanMemoKey<'a> {
    PreparedPlanMemoKey {
        program,
        runtime_id,
        epoch,
        compiler_options,
        signature,
        options,
    }
}

fn prepared_stats(runtime: &Runtime) -> PreparedPlanCacheStats {
    runtime.cache_stats().expect("cache stats").prepared_plans
}

fn recording_runtime() -> (Runtime, Arc<RecordingElementwise>) {
    let provider = Arc::new(RecordingElementwise::default());
    let runtime = runtime_with_engines(vec![engine_registration(
        "tenferro.engine.a",
        storage_class("tenferro.storage.host"),
        Arc::clone(&provider),
    )]);
    (runtime, provider)
}

#[test]
fn repeated_prepare_of_one_program_is_answered_without_a_cache_probe() {
    let (runtime, provider) = recording_runtime();
    let frozen = two_input_add_program();
    let signature = two_input_signature(DType::F64);

    let first = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("first plan");
    let after_miss = prepared_stats(&runtime);
    let second = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("second plan");
    let after_hit = prepared_stats(&runtime);

    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(provider.calls(), 1, "a memo hit re-prepares nothing");
    assert_eq!(after_miss.misses, 1);
    assert_eq!(
        (
            after_hit.misses,
            after_hit.preparations,
            after_hit.entries,
            after_hit.retained_bytes,
            after_hit.evictions,
        ),
        (
            after_miss.misses,
            after_miss.preparations,
            after_miss.entries,
            after_miss.retained_bytes,
            after_miss.evictions,
        ),
        "a memo hit must not touch the prepared-plan cache"
    );
    assert_eq!(
        after_hit.hits,
        after_miss.hits + 1,
        "a memo hit is reported as a cache hit"
    );
}

#[test]
fn clearing_the_prepared_cache_drops_the_prepare_memo() {
    let (runtime, provider) = recording_runtime();
    let frozen = two_input_add_program();
    let signature = two_input_signature(DType::F64);

    let plan = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("first plan");
    runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("memo hit");
    runtime.clear_prepared_cache().expect("cleared");
    runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("plan after clear");

    assert_eq!(
        provider.calls(),
        2,
        "clearing must make the next prepare work again"
    );
    assert_eq!(prepared_stats(&runtime).misses, 2);
    drop(plan);
}

#[test]
fn an_equivalent_program_object_still_gets_the_prepared_plan_from_the_cache() {
    let (runtime, provider) = recording_runtime();
    let signature = two_input_signature(DType::F64);
    let first_program = two_input_add_program();
    let second_program = two_input_add_program();

    let first = runtime
        .prepare_for(&first_program, &signature, &PrepareOptions::new())
        .expect("first program plan");
    let second = runtime
        .prepare_for(&second_program, &signature, &PrepareOptions::new())
        .expect("second program plan");
    let stats = prepared_stats(&runtime);

    assert!(Arc::ptr_eq(&first, &second));
    assert_eq!(provider.calls(), 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.hits, 1, "the cache still answers a memo miss");
}

#[test]
fn prepare_memo_matches_a_key_or_a_structurally_identical_program() {
    let (runtime, _provider) = recording_runtime();
    let frozen = two_input_add_program();
    let other_program = two_input_add_program();
    let signature = two_input_signature(DType::F64);
    let other_signature = two_input_signature(DType::I32);
    let options = PrepareOptions::new();
    let other_options = PrepareOptions::new().with_cache_in_flight(CacheInFlightBehavior::Refuse);
    let epoch = RuntimeEpoch::one();
    let other_epoch = RuntimeEpoch::from_nonzero(NonZeroU64::new(2).expect("nonzero epoch"));
    let runtime_id = RuntimeId::from_nonzero(NonZeroU64::new(7).expect("nonzero runtime"));

    let compiler_options = crate::CompilerOptions::default();
    let other_compiler_options = dot_decomposer_options();
    let key = |program, signature, options, epoch| {
        memo_key(
            program,
            runtime_id,
            epoch,
            compiler_options,
            signature,
            options,
        )
    };
    let current = memo_key(
        &frozen.program,
        runtime_id,
        epoch,
        compiler_options,
        &signature,
        &options,
    );
    let memo = PreparedPlanMemo::new();
    let first = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("first plan");
    memo.insert(&current, &first, 4);

    assert_eq!(memo.len(), 1);
    assert!(memo.get(&current, 4).is_some());
    assert!(memo
        .get(&key(&frozen.program, &signature, &options, other_epoch), 4)
        .is_none());
    assert!(memo
        .get(&key(&frozen.program, &other_signature, &options, epoch), 4)
        .is_none());
    assert!(memo
        .get(&key(&frozen.program, &signature, &other_options, epoch), 4)
        .is_none());
    // A structurally identical program (a re-traced graph) is the same plan:
    // the fingerprint matches and `semantic_eq` confirms it (#2788 item 2).
    {
        let retraced = memo
            .get(&key(&other_program.program, &signature, &options, epoch), 4)
            .expect("a re-traced program is answered");
        assert!(Arc::ptr_eq(&retraced, &first));
    }
    // The confirmed match is recorded against the new program, so the next
    // prepare of that same graph is a pointer-identity hit: no second entry and
    // no second structural comparison.
    let spoke_to = memo.len();
    let comparisons = crate::prepare_counters::exact_eq_count();
    {
        let again = memo
            .get(&key(&other_program.program, &signature, &options, epoch), 4)
            .expect("the recorded graph is answered");
        assert!(Arc::ptr_eq(&again, &first));
    }
    assert_eq!(crate::prepare_counters::exact_eq_count(), comparisons);
    assert_eq!(memo.len(), spoke_to);
    // A program with a different operation is not.
    let different_program = {
        let mut builder = crate::program::SemanticProgramBuilder::new();
        let left = builder
            .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(1024)]))
            .expect("left input");
        let negated = builder
            .add_op(CoreSemanticOp::Neg, &[left])
            .expect("neg op")[0];
        builder.finish(&[negated]).expect("frozen neg program")
    };
    assert!(memo
        .get(
            &key(&different_program.program, &signature, &options, epoch,),
            4,
        )
        .is_none());
    assert!(memo
        .get(
            &memo_key(
                &frozen.program,
                runtime_id,
                epoch,
                other_compiler_options,
                &signature,
                &options,
            ),
            4,
        )
        .is_none());

    // A record whose plan nobody holds any more answers nothing; the next
    // insert prunes it instead of growing the memo.
    runtime.clear_prepared_cache().expect("cleared");
    drop(first);
    assert!(memo.get(&current, 4).is_none());
    let replacement = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("replacement plan");
    memo.insert(&current, &replacement, 4);
    assert_eq!(memo.len(), 1);
    assert!(memo.get(&current, 4).is_some());

    // The memo accounts for what it retains: one entry record plus the shapes
    // and strides of the signature it names, and nothing for the plan.
    let retained = memo.retained_bytes();
    assert!(
        retained > std::mem::size_of::<InputSignature>(),
        "the signature the entry carries is accounted for: {retained}"
    );

    memo.clear();
    assert_eq!(memo.len(), 0);
    assert_eq!(memo.retained_bytes(), 0);
    assert!(memo.get(&current, 4).is_none());
}

#[test]
fn prepare_memo_keeps_at_most_the_configured_entry_count() {
    let (runtime, _provider) = recording_runtime();
    let first_program = two_input_add_program();
    let second_program = two_input_add_program();
    let signature = two_input_signature(DType::F64);
    let options = PrepareOptions::new();
    let memo = PreparedPlanMemo::new();
    let runtime_id = RuntimeId::from_nonzero(NonZeroU64::new(7).expect("nonzero runtime"));
    let key = |program| {
        memo_key(
            program,
            runtime_id,
            RuntimeEpoch::one(),
            crate::CompilerOptions::default(),
            &signature,
            &options,
        )
    };
    let first = runtime
        .prepare_for(&first_program, &signature, &PrepareOptions::new())
        .expect("first plan");
    let second = runtime
        .prepare_for(&first_program, &signature, &PrepareOptions::new())
        .expect("second plan");

    memo.insert(&key(&first_program.program), &first, 1);
    memo.insert(&key(&second_program.program), &second, 1);

    assert_eq!(memo.len(), 1, "the entry bound still holds");
    assert!(memo.get(&key(&second_program.program), 4).is_some());
    // The pruned entry is gone as a record, but the surviving entry names a
    // structurally identical program, so it answers both (#2788 item 2).
    let answer = memo
        .get(&key(&first_program.program), 4)
        .expect("structurally identical program");
    assert!(Arc::ptr_eq(&answer, &second));
}

#[test]
fn two_prepare_paths_differ_only_by_compiler_options_get_two_plans() {
    // One `FrozenProgram`, compiled twice around `set_compiler_options`: both
    // `CompiledGraph`s share one `Arc<SemanticProgram>` and differ only in the
    // compiler options that reach the prepared-program cache identity (B1).
    let provider = Arc::new(RecordingDotGeneral::new());
    let runtime = runtime_with_engines(vec![dot_general_registration(
        "tenferro.engine.dot",
        storage_class("tenferro.storage.host"),
        Arc::clone(&provider),
    )]);
    let frozen = two_input_dot_program();
    let signature = two_input_dot_signature();
    let mut compiler = crate::GraphCompiler::new();
    let default_graph = compiler
        .compile_frozen_program(&frozen)
        .expect("graph with default compiler options");
    compiler.set_compiler_options(dot_decomposer_options());
    let decomposed_graph = compiler
        .compile_frozen_program(&frozen)
        .expect("graph with dot_decomposer");
    assert!(Arc::ptr_eq(
        &default_graph.frozen_program().program,
        &decomposed_graph.frozen_program().program
    ));
    assert_ne!(
        default_graph.compiler_options(),
        decomposed_graph.compiler_options()
    );

    let first = runtime
        .prepare_compiled_for(&default_graph, &signature, &PrepareOptions::new())
        .expect("default plan");
    let second = runtime
        .prepare_compiled_for(&decomposed_graph, &signature, &PrepareOptions::new())
        .expect("decomposed plan");

    assert!(
        !Arc::ptr_eq(&first, &second),
        "the compiler options are part of the memo key, so the second prepare \
         must not be answered with the first plan"
    );
    assert_staging_names_dot_decomposition(first.root_for_test().staging_for_test(), false);
    assert_staging_names_dot_decomposition(second.root_for_test().staging_for_test(), true);

    // Each plan keeps its own options and the memo answers each of them.
    let first_again = runtime
        .prepare_compiled_for(&default_graph, &signature, &PrepareOptions::new())
        .expect("default plan again");
    let second_again = runtime
        .prepare_compiled_for(&decomposed_graph, &signature, &PrepareOptions::new())
        .expect("decomposed plan again");
    assert!(Arc::ptr_eq(&first, &first_again));
    assert!(Arc::ptr_eq(&second, &second_again));

    // Each distinct compiler options value was resolved and prepared once, and
    // the repeats above were answered from the memo.
    assert_eq!(provider.calls(), 2);
}

#[test]
fn a_changed_runtime_epoch_misses_the_prepare_memo() {
    let (runtime, provider) = recording_runtime();
    let frozen = two_input_add_program();
    let signature = two_input_signature(DType::F64);
    let other_storage = storage_class("tenferro.storage.other");

    let first = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("first plan");
    let hit = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("memo hit");
    assert!(Arc::ptr_eq(&first, &hit));
    assert_eq!(provider.calls(), 1);

    runtime
        .reconfigure(|edit| {
            edit.register_engine(engine_registration(
                "tenferro.engine.b",
                other_storage,
                Arc::new(RecordingElementwise::default()),
            ))?;
            Ok(())
        })
        .expect("engine registered");
    let after_epoch = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("plan at the new epoch");
    assert!(
        !Arc::ptr_eq(&first, &after_epoch),
        "a memo entry of a superseded epoch must not answer"
    );
    assert_eq!(provider.calls(), 2, "the new epoch prepared again");
    let hit_at_new_epoch = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("memo hit at the new epoch");
    assert!(Arc::ptr_eq(&after_epoch, &hit_at_new_epoch));
    assert_eq!(provider.calls(), 2);

    // Dropping the engine the plan was resolved against changes the epoch too.
    runtime
        .reconfigure(|edit| {
            edit.remove_engine(&engine_id("tenferro.engine.b"))?;
            Ok(())
        })
        .expect("engine removed");
    let after_removal = runtime
        .prepare_for(&frozen, &signature, &PrepareOptions::new())
        .expect("plan after removal");
    assert!(!Arc::ptr_eq(&after_epoch, &after_removal));
    assert_eq!(provider.calls(), 3);
}

#[test]
fn a_different_placement_constraint_misses_the_prepare_memo() {
    let provider_b = Arc::new(RecordingElementwise::default());
    let provider_c = Arc::new(RecordingElementwise::default());
    let runtime = runtime_with_engines(vec![
        engine_registration(
            "tenferro.engine.b",
            storage_class("tenferro.storage.b"),
            Arc::clone(&provider_b),
        ),
        engine_registration(
            "tenferro.engine.c",
            storage_class("tenferro.storage.c"),
            Arc::clone(&provider_c),
        ),
    ]);
    let frozen = two_input_add_program();
    let signature = two_input_signature(DType::F64);
    let placement_b = PrepareOptions::new().with_placement(
        ProgramPlacementConstraint::new(vec![engine_id("tenferro.engine.b")], None)
            .expect("placement for b"),
    );
    let placement_c = PrepareOptions::new().with_placement(
        ProgramPlacementConstraint::new(vec![engine_id("tenferro.engine.c")], None)
            .expect("placement for c"),
    );

    let plan_b = runtime
        .prepare_for(&frozen, &signature, &placement_b)
        .expect("plan on b");
    let plan_c = runtime
        .prepare_for(&frozen, &signature, &placement_c)
        .expect("plan on c");

    assert!(
        !Arc::ptr_eq(&plan_b, &plan_c),
        "the prepare options are part of the memo key"
    );
    assert_eq!(
        plan_b.operations_for_test()[0].binding().engine_id(),
        &engine_id("tenferro.engine.b")
    );
    assert_eq!(
        plan_c.operations_for_test()[0].binding().engine_id(),
        &engine_id("tenferro.engine.c")
    );
    assert_eq!(provider_b.calls(), 1);
    assert_eq!(provider_c.calls(), 1);

    // Repeating each placement is a memo hit, not a re-preparation.
    let plan_b_again = runtime
        .prepare_for(&frozen, &signature, &placement_b)
        .expect("plan on b again");
    let plan_c_again = runtime
        .prepare_for(&frozen, &signature, &placement_c)
        .expect("plan on c again");
    assert!(Arc::ptr_eq(&plan_b, &plan_b_again));
    assert!(Arc::ptr_eq(&plan_c, &plan_c_again));
    assert_eq!(provider_b.calls(), 1);
    assert_eq!(provider_c.calls(), 1);
}

/// Assert the staged program of a plan is the dot-decomposed one (or not).
fn assert_staging_names_dot_decomposition(staging: &crate::exec::ExecProgram, expected: bool) {
    let dots = staging
        .instructions
        .iter()
        .filter(|instruction| matches!(instruction.op, crate::exec::ExecOp::DotGeneral(_)))
        .count();
    let reshapes = staging
        .instructions
        .iter()
        .filter(|instruction| matches!(instruction.op, crate::exec::ExecOp::Reshape { .. }))
        .count();
    assert_eq!(
        (dots, reshapes > 0),
        (1, expected),
        "dot_decomposer={expected} implies {} reshapes: {staging:?}",
        if expected { "some" } else { "no" }
    );
}
