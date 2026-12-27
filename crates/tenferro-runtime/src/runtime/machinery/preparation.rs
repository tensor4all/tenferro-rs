use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::error::Error as StdError;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::mem::{size_of, size_of_val};
use std::sync::Arc;

use tenferro_ops::dim_expr::{DimExpr, DimExprEvalError};
use tenferro_ops::shape_extent::ShapeExtent;
use tenferro_ops::sym_dim::SymDim;
use tenferro_tensor::DType;

use crate::compiler::{semantic_staging::staged_semantic_program, CompilerOptions};
use crate::error::{Error, ErrorPhase};
use crate::exec::{
    checked_sum, checked_sum_options, exec_program_retained_bytes, vec_bytes, ExecInstruction,
    ExecOp, ExecProgram,
};
use crate::graph::CompiledGraph;
use crate::program::{
    CoreSemanticOp, FrozenProgram, ProgramBindings, ProgramShapeRelation, SemanticFingerprint,
    SemanticOpRef, SemanticOperationView, SemanticProgram,
};
use crate::shape_infer::infer_extension_output_meta_with_constraints;

use crate::runtime::contract::extension::ExtensionFamilyId;
use crate::runtime::contract::signature::layout_class;
use crate::runtime::contract::specialization::InputCoverage;
use crate::runtime::machinery::cache::{
    CacheLookup, CacheProduced, PreparedCacheKey, PreparedValue, RuntimeCacheSet, SharedRetention,
};
use crate::runtime::machinery::prepare_memo::PreparedPlanMemoKey;
use crate::runtime::machinery::schedule::{ExecutionLocation, ScheduleBuildError, ScheduledGraph};
use crate::runtime::machinery::snapshot::RuntimeCore;
use tenferro_tensor::Placement;

use crate::runtime::{
    CoreCapabilityKind, CorePrepareContext, DotGeneralPreparation, DotGeneralPrepareRequest,
    ElementwisePrepareRequest, ElementwiseRuntime, EngineId, ExecutionContextIdentity,
    ExtensionEngine, ExtensionModuleId, ExtensionPlanningConfig, ExtensionPrepareRequest,
    FrozenTransferRegistry, HardwareClassId, IndexingPrepareRequest, IndexingRuntime,
    InputSignature, InputSignatureEntry, InputSpecializationRequirements, LayoutPrepareRequest,
    LayoutProjection, LayoutRuntime, PlacementSpecialization, PrepareError, PrepareOptions,
    PrepareOptionsKey, PreparedOperationBinding, PreparedOperationPlan, ProgramPlacementConstraint,
    ProviderContractError, ReductionPrepareRequest, ReductionRuntime, RegistrationIdentity,
    ResolvedPlanningConfig, ResolvedPlanningKey, ResolvedProgramPlacement,
    ResolvedTransferEndpoint, ResolvedTransferRoute, RuntimeConfigSnapshot, RuntimeStateError,
    SpecializationProjection, SpecializationRequirements, StorageClass, UnsupportedReason,
};

pub(crate) type PreparedProgramResult<T> = Result<T, Arc<PrepareError>>;

/// Resolve and prepare a single extension operation for immediate eager
/// execution against a single, exact runtime engine.
///
/// This is the native immediate path for single-op eager extension calls
/// (issue #1665). It bypasses SemanticProgram staging, operation dispatch
/// search, and the prepared-program cache entirely. The eager runtime owns its
/// exact engine (see `EagerRuntime::eager_extension_target`), so provider
/// selection is pinned to `engine_id`; it never wanders to a different engine
/// that happens to be first in slot order.
///
/// Everything the compiled path filters or validates before exposing a
/// prepared operation is mirrored here:
/// - non-executable engines are removed from consideration
///   (mirrors `resolve_preparation_context`);
/// - capability resolution runs before request construction: an engine without
///   an extension slot for `op`'s family skips all planning-field allocation;
/// - every input entry must have ingress into the exact engine
///   (mirrors `resolve_input_locations`);
/// - a returned [`PrepareCapability::Prepared`] plan must carry the exact
///   binding and specialization the request demanded
///   (mirrors `validate_prepared_operation`).
///
/// The request reuses the same snapshot-retained values as the compiled
/// preparation path ([`operation_dispatch_candidates`]): binding identity,
/// resolved placement, hardware class, resolved planning policy,
/// prepare-options key, planning config, and the fully polymorphic
/// specialization projection. Provider decisions therefore match the compiled
/// path for the same op and signature.
///
/// Returns [`PrepareCapability::Unsupported`] when `engine_id` is not
/// registered, is not executable, or has no extension slot for the op's
/// family, so callers may fall back to the compiled path.
pub(in crate::runtime) fn prepare_extension_immediate(
    runtime: &RuntimeCore,
    engine_id: &EngineId,
    op: &dyn tenferro_ops::ext_op::ExtensionOp,
    signature: &InputSignature,
) -> PreparedProgramResult<crate::runtime::PrepareCapability> {
    let snapshot = runtime
        .snapshot()
        .map_err(|source| Arc::new(PrepareError::CacheState { source }))?;
    prepare_extension_in_snapshot(&snapshot, engine_id, op, signature)
}

pub(super) fn prepare_extension_in_snapshot(
    snapshot: &RuntimeConfigSnapshot,
    engine_id: &EngineId,
    op: &dyn tenferro_ops::ext_op::ExtensionOp,
    signature: &InputSignature,
) -> PreparedProgramResult<crate::runtime::PrepareCapability> {
    // A sub-program belongs to a program: the immediate and destination paths
    // have none to carry it.
    if op.subprogram_count() > 0 {
        return Ok(crate::runtime::PrepareCapability::Unsupported(
            UnsupportedReason::Operation {
                operation: op.family_id(),
            },
        ));
    }
    let options = PrepareOptions::new();
    // Pin provider selection to the eager runtime's exact engine. Any other
    // engine (even one that owns the family first in slot order) is not the
    // engine the eager runtime executes through.
    let Some(engine) = snapshot
        .engine_views_for_preparation()
        .find(|engine| engine.engine_id() == engine_id)
    else {
        return Ok(crate::runtime::PrepareCapability::Unsupported(
            UnsupportedReason::Operation {
                operation: op.family_id(),
            },
        ));
    };
    // Remove non-executable engines, mirroring the compiled path's
    // `resolve_preparation_context` executable-candidate filter.
    if engine.executable_witness().is_none() {
        return Ok(crate::runtime::PrepareCapability::Unsupported(
            UnsupportedReason::Operation {
                operation: op.family_id(),
            },
        ));
    }
    // Capability check before planning: an engine without this family's slot
    // has no provider, so no request fields are built.
    let Some(slot) = snapshot.extension_slot_for_preparation(op.family_id(), engine_id) else {
        return Ok(crate::runtime::PrepareCapability::Unsupported(
            UnsupportedReason::Operation {
                operation: op.family_id(),
            },
        ));
    };
    // Input ingress into the exact engine, mirroring the compiled path's
    // `resolve_input_locations` per-entry ingress resolution.
    for (input_index, entry) in signature.entries().iter().enumerate() {
        if !engine.accepts_input_signature(entry) {
            return Err(Arc::new(PrepareError::NoInputIngress {
                input_index,
                placement: entry.placement().clone(),
            }));
        }
    }
    let resolved_placement = ResolvedProgramPlacement::new(
        engine.engine_id().clone(),
        engine.default_storage_class().clone(),
    );
    let planning = ResolvedPlanningConfig::resolve(
        snapshot.execution_policy(),
        &options,
        engine.hardware_class().clone(),
    );
    let prepare_options_key = PrepareOptionsKey::from_resolved(
        resolved_placement.clone(),
        planning.hard_workspace_limit_bytes(),
        planning.planning_seed(),
    );
    let binding = PreparedOperationBinding::new(
        snapshot.runtime_id(),
        snapshot.epoch(),
        slot.engine_id().clone(),
        slot.registration_identity(),
        slot.context_identity(),
        engine.hardware_class().clone(),
    );
    let specialization = project_requirements(
        &SpecializationRequirements::polymorphic(signature.entries().len()),
        signature,
    )?;
    let request = ExtensionPrepareRequest::new(
        op,
        &binding,
        &resolved_placement,
        engine.hardware_class(),
        &planning,
        slot.config().as_ref(),
        signature,
        &prepare_options_key,
        &specialization,
    );
    let capability = slot.engine().prepare(request).map_err(|source| {
        Arc::new(PrepareError::Engine {
            source: Arc::new(source),
        })
    })?;
    // Mirror `prepare_entry`: a returned prepared plan must carry the exact
    // binding the request asked for, or the provider
    // violated its contract. `NeedsSpecialization`/`Unsupported` are returned
    // untouched so callers fall back to the compiled path.
    let capability = match capability {
        crate::runtime::PrepareCapability::Prepared(plan) => {
            validate_prepared_operation(plan.operation().as_ref(), &binding)?;
            let wrapped = match plan.executor() {
                Some(executor) => PreparedOperationPlan::executable(
                    Arc::clone(plan.operation()),
                    crate::runtime::machinery::prepared_extension::validated_extension_executor(
                        op.clone_arc(),
                        Arc::clone(executor),
                    ),
                ),
                None => plan,
            };
            crate::runtime::PrepareCapability::Prepared(wrapped)
        }
        other => other,
    };
    Ok(capability)
}

#[derive(Clone)]
struct ExtensionPlanningIdentity {
    module_id: ExtensionModuleId,
    family_id: ExtensionFamilyId,
    engine_id: EngineId,
    payload_fingerprint: u64,
    config: Arc<dyn ExtensionPlanningConfig>,
}

impl fmt::Debug for ExtensionPlanningIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExtensionPlanningIdentity")
            .field("module_id", &self.module_id)
            .field("family_id", &self.family_id)
            .field("engine_id", &self.engine_id)
            .field("payload_fingerprint", &self.payload_fingerprint)
            .finish_non_exhaustive()
    }
}

struct PreparedRootIdentity {
    semantic_fingerprint: SemanticFingerprint,
    semantic: Arc<SemanticProgram>,
    runtime_id: crate::runtime::RuntimeId,
    epoch: crate::runtime::RuntimeEpoch,
    resolved_placement: ResolvedProgramPlacement,
    engine_id: EngineId,
    registration_identity: RegistrationIdentity,
    context_identity: ExecutionContextIdentity,
    hardware_class: HardwareClassId,
    compiler_options: CompilerOptions,
    resolved_planning: ResolvedPlanningKey,
    prepare_options: PrepareOptionsKey,
    operation_bindings: Box<[PreparedOperationBinding]>,
    operation_placements: Box<[ResolvedProgramPlacement]>,
    input_endpoints: Box<[ResolvedTransferEndpoint]>,
    extension_planning: Box<[ExtensionPlanningIdentity]>,
    /// The identity digest, computed once when the identity is built so a
    /// prepared-plan key never re-hashes the identity it was derived from
    /// (tenferro-rs#2788, item 3).
    root_digest: u128,
}

impl fmt::Debug for PreparedRootIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedRootIdentity")
            .field("semantic_fingerprint", &self.semantic_fingerprint)
            .field("runtime_id", &self.runtime_id)
            .field("epoch", &self.epoch)
            .field("resolved_placement", &self.resolved_placement)
            .field("engine_id", &self.engine_id)
            .field("registration_identity", &self.registration_identity)
            .field("context_identity", &self.context_identity)
            .field("hardware_class", &self.hardware_class)
            .field("compiler_options", &self.compiler_options)
            .field("resolved_planning", &self.resolved_planning)
            .field("prepare_options", &self.prepare_options)
            .field("operation_bindings", &self.operation_bindings.len())
            .field("operation_placements", &self.operation_placements.len())
            .field("input_endpoints", &self.input_endpoints.len())
            .field("extension_planning", &self.extension_planning.len())
            .finish()
    }
}

#[derive(Clone, Debug)]
enum PreparedRootKey {
    Identity(Arc<PreparedRootIdentity>),
    Prepared(Arc<PreparedProgramRoot>),
}

impl PreparedRootKey {
    fn identity(&self) -> &PreparedRootIdentity {
        match self {
            Self::Identity(identity) => identity,
            Self::Prepared(root) => &root.identity,
        }
    }

    fn prepared_root(&self) -> Option<Arc<PreparedProgramRoot>> {
        match self {
            Self::Identity(_) => None,
            Self::Prepared(root) => Some(Arc::clone(root)),
        }
    }

    fn retained_bytes(&self) -> Option<usize> {
        match self {
            Self::Identity(identity) => prepared_root_identity_key_retained_bytes(identity),
            Self::Prepared(_) => Some(0),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedEntryKey {
    root: PreparedRootKey,
    /// Shared with the [`PreparedProgram`] this key produces; it carries its
    /// own requirements.
    specialization: Arc<SpecializationProjection>,
}

impl PreparedEntryKey {
    fn new(root: PreparedRootKey, specialization: Arc<SpecializationProjection>) -> Self {
        Self {
            root,
            specialization,
        }
    }
}

impl PreparedCacheKey for PreparedEntryKey {
    type Shared = PreparedProgramRoot;

    fn compact_digest(&self) -> u128 {
        crate::prepare_counters::count_compact_digest();
        let first = compact_digest_half(0x5034_4b31, self);
        let second = compact_digest_half(0x5034_4b32, self);
        (u128::from(first) << 64) | u128::from(second)
    }

    fn exact_eq(&self, other: &Self) -> bool {
        crate::prepare_counters::count_exact_eq();
        root_identity_exact_eq(self.root.identity(), other.root.identity())
            && self.specialization == other.specialization
    }

    fn retained_bytes(&self) -> Option<usize> {
        checked_sum([
            size_of::<PreparedEntryKey>(),
            self.root.retained_bytes()?,
            specialization_projection_retained_bytes(&self.specialization)?,
        ])
    }

    fn summary_with(&self, digest: u128) -> crate::runtime::PreparationKeySummary {
        crate::runtime::PreparationKeySummary::new(digest)
    }

    fn shared_retention(&self) -> Option<SharedRetention<Self::Shared>> {
        self.root
            .prepared_root()
            .map(|root| root.shared_retention())
    }
}

pub(crate) struct PreparedProgramRoot {
    identity: Arc<PreparedRootIdentity>,
    semantic: Arc<SemanticProgram>,
    staging: Arc<ExecProgram>,
    schedule: Arc<ScheduledGraph>,
    /// Elementwise regions planned at prepare time; see `runtime::region`.
    regions: Arc<[crate::runtime::machinery::region::ElementwiseRegion]>,
    /// Runtime evidence for region execution; see `runtime::region`.
    region_counters: crate::runtime::machinery::region::RegionExecutionCounters,
    /// Region role of every scheduled node, computed once (#2226).
    node_regions: Box<[crate::runtime::machinery::region::NodeRegion]>,
    /// For every output position, the earlier position that names the same
    /// slot, so a run duplicates a repeated output instead of searching.
    output_duplicates: Box<[Option<usize>]>,
    /// Whether the program has an extension command, so a run must lend the
    /// engines' extension caches at all.
    needs_extension_caches: bool,
    extension_planning: Arc<[Arc<dyn ExtensionPlanningConfig>]>,
    logical_retained_bytes: Option<usize>,
}

impl PreparedProgramRoot {
    #[allow(
        clippy::too_many_arguments,
        reason = "one prepare-time input per planning stage; a parameter struct would only rename them"
    )]
    fn new(
        identity: Arc<PreparedRootIdentity>,
        staging: Arc<ExecProgram>,
        extension_planning: Arc<[Arc<dyn ExtensionPlanningConfig>]>,
        root_location: ExecutionLocation,
        input_locations: &[ExecutionLocation],
        operation_locations: &[ExecutionLocation],
        transfer_registry: &FrozenTransferRegistry,
        input_shapes: &[&[usize]],
    ) -> Result<Self, ScheduleBuildError> {
        let semantic = Arc::clone(&identity.semantic);
        // Fold metadata-only operations into their consumer once the
        // placement is known (#2226): a pair on one location shares the data,
        // so the consumer derives the view itself and the schedule loses the
        // command. The context's staging stays the identity-level program;
        // this root executes the folded one.
        let staging = {
            let location_of =
                |instruction: &ExecInstruction| match instruction.semantic_operation_index {
                    Some(operation_index) => operation_locations.get(operation_index),
                    None => Some(&root_location),
                };
            let mut folded = ExecProgram::clone(&staging);
            // Concrete input shapes are known here (#2884); the entry is
            // specialized on the dimensions this reads.
            crate::compiler::resolve_symbolic_broadcast_shapes(&mut folded, input_shapes);
            crate::compiler::fold_metadata_views(&mut folded, |producer, consumer| {
                match (location_of(producer), location_of(consumer)) {
                    (Some(producer), Some(consumer)) => {
                        producer == consumer && consumer.witness().folds_metadata_views()
                    }
                    _ => false,
                }
            });
            crate::compiler::populate_last_use(&mut folded)
                .map_err(|source| ScheduleBuildError::InvalidStaging { source })?;
            crate::exec::validate_exec_program(&folded, "Runtime::prepare")
                .map_err(|source| ScheduleBuildError::InvalidStaging { source })?;
            Arc::new(folded)
        };
        let schedule = Arc::new(ScheduledGraph::from_exec_program(
            &staging,
            root_location.clone(),
            input_locations,
            operation_locations,
            transfer_registry,
        )?);
        let program_input_shapes: Vec<Option<Vec<DimExpr>>> = semantic
            .inputs()
            .iter()
            .map(|&input| {
                let metadata = semantic.value_metadata(input).ok()?;
                metadata
                    .shape()
                    .iter()
                    .map(|extent| match extent {
                        ShapeExtent::Exact(expr) => Some(expr.clone()),
                        ShapeExtent::UpperBound(_) | ShapeExtent::Unknown => None,
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .collect();
        let regions: Arc<[crate::runtime::machinery::region::ElementwiseRegion]> =
            crate::runtime::machinery::region::plan_elementwise_regions(
                &staging,
                &schedule,
                root_location.witness().max_fused_region_inputs(),
                Some(program_input_shapes.as_slice()),
            )
            .into();
        let node_regions = crate::runtime::machinery::region::node_regions(&schedule, &regions);
        let mut first_position = std::collections::HashMap::new();
        let output_duplicates = staging
            .output_slots
            .iter()
            .enumerate()
            .map(|(position, &slot)| match first_position.entry(slot) {
                std::collections::hash_map::Entry::Occupied(first) => Some(*first.get()),
                std::collections::hash_map::Entry::Vacant(vacant) => {
                    vacant.insert(position);
                    None
                }
            })
            .collect::<Box<[_]>>();
        let needs_extension_caches = staging
            .instructions
            .iter()
            .any(|instruction| matches!(instruction.op, ExecOp::Extension(_)));
        let logical_retained_bytes = prepared_program_root_retained_bytes(
            &identity,
            &semantic,
            &staging,
            &schedule,
            &regions,
            &extension_planning,
        )
        .and_then(|bytes| {
            bytes.checked_add(
                node_regions
                    .len()
                    .checked_mul(size_of::<crate::runtime::machinery::region::NodeRegion>())?
                    .checked_add(
                        output_duplicates
                            .len()
                            .checked_mul(size_of::<Option<usize>>())?,
                    )?,
            )
        });
        Ok(Self {
            identity,
            semantic,
            staging,
            schedule,
            regions,
            region_counters: crate::runtime::machinery::region::RegionExecutionCounters::default(),
            node_regions,
            output_duplicates,
            needs_extension_caches,
            extension_planning,
            logical_retained_bytes,
        })
    }

    fn shared_retention(self: &Arc<Self>) -> SharedRetention<Self> {
        SharedRetention {
            value: Arc::clone(self),
            retained_bytes: self.logical_retained_bytes,
        }
    }

    pub(crate) fn staging(&self) -> &ExecProgram {
        &self.staging
    }

    pub(crate) fn regions(&self) -> &[crate::runtime::machinery::region::ElementwiseRegion] {
        &self.regions
    }

    pub(crate) fn region_counters(
        &self,
    ) -> &crate::runtime::machinery::region::RegionExecutionCounters {
        &self.region_counters
    }

    pub(crate) fn node_regions(&self) -> &[crate::runtime::machinery::region::NodeRegion] {
        &self.node_regions
    }

    pub(crate) fn output_duplicates(&self) -> &[Option<usize>] {
        &self.output_duplicates
    }

    pub(crate) fn needs_extension_caches(&self) -> bool {
        self.needs_extension_caches
    }

    pub(crate) fn schedule(&self) -> &ScheduledGraph {
        &self.schedule
    }

    /// Number of planned elementwise regions and the instructions they cover.
    pub(crate) fn region_summary(&self) -> (usize, usize) {
        crate::runtime::machinery::region::region_summary(&self.regions)
    }

    /// Number of regions executed as one fused command, and the number that
    /// fell back to per-instruction dispatch.
    pub(crate) fn region_execution_counts(&self) -> (usize, usize) {
        (
            self.region_counters.fused(),
            self.region_counters.fallbacks(),
        )
    }

    /// Successful scheduled event-domain submissions observed so far.
    pub(crate) fn execution_submission_count(&self) -> usize {
        self.region_counters.submissions()
    }

    /// Plan-derived command count: scheduled operations that no region covers,
    /// plus one command per planned region.
    pub(crate) fn execution_command_count(&self) -> usize {
        crate::runtime::machinery::region::command_count(&self.schedule, &self.regions)
    }

    /// Whether the schedule is flat and single-domain, so a run can skip the
    /// event-domain envelope when the engine completes launches inline.
    pub(crate) fn runs_flat_single_domain(&self) -> bool {
        self.schedule.coalescing_eligible() && self.schedule.flat_location().is_some()
    }

    pub(crate) fn epoch(&self) -> crate::runtime::RuntimeEpoch {
        self.identity.epoch
    }

    pub(crate) fn semantic(&self) -> &Arc<SemanticProgram> {
        &self.semantic
    }

    #[cfg(test)]
    pub(crate) fn semantic_for_test(&self) -> &Arc<SemanticProgram> {
        &self.semantic
    }

    #[cfg(test)]
    pub(crate) fn staging_for_test(&self) -> &ExecProgram {
        &self.staging
    }

    #[cfg(test)]
    pub(crate) fn schedule_for_test(&self) -> &ScheduledGraph {
        &self.schedule
    }

    #[cfg(test)]
    pub(crate) fn resolved_placement_for_test(&self) -> &ResolvedProgramPlacement {
        &self.identity.resolved_placement
    }

    #[cfg(test)]
    #[allow(
        dead_code,
        reason = "available to integration tests of root sharing/accounting"
    )]
    pub(crate) fn logical_retained_bytes_for_test(&self) -> Option<usize> {
        self.logical_retained_bytes
    }
}

impl fmt::Debug for PreparedProgramRoot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedProgramRoot")
            .field("identity", &self.identity)
            .field("semantic", &self.semantic)
            .field(
                "staging_instruction_count",
                &self.staging.instructions.len(),
            )
            .field("scheduled_node_count", &self.schedule.node_count())
            .field("extension_planning", &self.extension_planning.len())
            .field("logical_retained_bytes", &self.logical_retained_bytes)
            .finish()
    }
}

#[derive(Debug)]
pub(crate) struct PreparedProgram {
    #[allow(
        dead_code,
        reason = "Phase 5 execution validates runtime and epoch through the shared root"
    )]
    root: Arc<PreparedProgramRoot>,
    /// The one projection of this preparation, shared with its cache key.
    specialization: Arc<SpecializationProjection>,
    operations: Box<[PreparedOperationPlan]>,
}

impl PreparedProgram {
    fn new(
        root: Arc<PreparedProgramRoot>,
        specialization: Arc<SpecializationProjection>,
        operations: Box<[PreparedOperationPlan]>,
    ) -> Self {
        Self {
            root,
            specialization,
            operations,
        }
    }

    pub(crate) fn root(&self) -> &Arc<PreparedProgramRoot> {
        &self.root
    }

    pub(crate) fn operations(&self) -> &[PreparedOperationPlan] {
        &self.operations
    }

    #[cfg(test)]
    pub(crate) fn root_for_test(&self) -> &Arc<PreparedProgramRoot> {
        &self.root
    }

    #[cfg(test)]
    pub(crate) fn specialization_for_test(&self) -> &SpecializationProjection {
        &self.specialization
    }

    #[cfg(test)]
    pub(crate) fn operations_for_test(&self) -> &[PreparedOperationPlan] {
        &self.operations
    }
}

impl PreparedProgram {
    /// Bytes this program owns exclusively: its operations. The projection is
    /// shared with the cache key and charged there.
    pub(crate) fn owned_retained_bytes(&self) -> Option<usize> {
        checked_sum([
            size_of::<PreparedProgram>(),
            self.operations
                .len()
                .checked_mul(size_of::<PreparedOperationPlan>())?,
            checked_sum_options(self.operations.iter().map(|operation| {
                size_of_val(operation.operation().as_ref()).checked_add(operation.retained_bytes())
            }))?,
            // A plan keeps its callees alive even if their own cache entries
            // are evicted.
            checked_sum_options(
                self.operations
                    .iter()
                    .filter_map(PreparedOperationPlan::subprograms)
                    .map(PreparedSubprograms::logical_retained_bytes),
            )?,
        ])
    }

    /// Everything this program keeps alive, each shared part counted once.
    pub(crate) fn logical_retained_bytes(&self) -> Option<usize> {
        checked_sum([
            self.owned_retained_bytes()?,
            specialization_projection_retained_bytes(&self.specialization)?,
            self.root.logical_retained_bytes?,
        ])
    }
}

impl PreparedValue for PreparedProgram {
    fn retained_bytes(&self) -> Option<usize> {
        self.owned_retained_bytes()
    }
}

#[derive(Clone)]
struct PreparationContext {
    root_identity: Arc<PreparedRootIdentity>,
    operation_dispatch: Arc<[OperationDispatch]>,
    staging: Arc<ExecProgram>,
    root_location: ExecutionLocation,
    input_locations: Arc<[ExecutionLocation]>,
    operation_locations: Arc<[ExecutionLocation]>,
    transfer_registry: FrozenTransferRegistry,
    extension_planning: Arc<[Arc<dyn ExtensionPlanningConfig>]>,
}

#[derive(Clone)]
struct OperationDispatch {
    binding: PreparedOperationBinding,
    resolved_placement: ResolvedProgramPlacement,
    planning: ResolvedPlanningConfig,
    prepare_options_key: PrepareOptionsKey,
    provider: OperationProvider,
}

#[derive(Clone)]
struct SelectedOperationDispatch {
    dispatch: OperationDispatch,
    extension_identity: Option<ExtensionPlanningIdentity>,
    extension_config: Option<Arc<dyn ExtensionPlanningConfig>>,
}

#[derive(Clone)]
enum OperationProvider {
    Elementwise(Arc<dyn ElementwiseRuntime>),
    Reduction(Arc<dyn ReductionRuntime>),
    Indexing(Arc<dyn IndexingRuntime>),
    DotGeneral(Arc<dyn DotGeneralPreparation>),
    Layout(Arc<dyn LayoutRuntime>),
    Extension {
        engine: Arc<dyn ExtensionEngine>,
        config: Arc<dyn ExtensionPlanningConfig>,
    },
}

impl fmt::Debug for OperationProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Elementwise(_) => formatter.write_str("OperationProvider::Elementwise"),
            Self::Reduction(_) => formatter.write_str("OperationProvider::Reduction"),
            Self::Indexing(_) => formatter.write_str("OperationProvider::Indexing"),
            Self::DotGeneral(_) => formatter.write_str("OperationProvider::DotGeneral"),
            Self::Layout(_) => formatter.write_str("OperationProvider::Layout"),
            Self::Extension { engine, config } => formatter
                .debug_struct("OperationProvider::Extension")
                .field("family_id", &engine.family_id())
                .field("engine_id", engine.engine_id())
                .field("config_family_id", &config.family_id())
                .finish(),
        }
    }
}

#[allow(
    dead_code,
    reason = "Phase 5 public execution paths consume prepared programs"
)]
pub(crate) fn prepare_for(
    runtime: &RuntimeCore,
    caches: &RuntimeCacheSet<PreparedEntryKey, PreparedProgram>,
    frozen: &FrozenProgram,
    signature: &InputSignature,
    options: &PrepareOptions,
) -> PreparedProgramResult<Arc<PreparedProgram>> {
    prepare_for_with_compiler_options(
        runtime,
        caches,
        frozen,
        CompilerOptions::default(),
        signature,
        options,
    )
}

pub(crate) fn prepare_compiled_for(
    runtime: &RuntimeCore,
    caches: &RuntimeCacheSet<PreparedEntryKey, PreparedProgram>,
    program: &CompiledGraph,
    signature: &InputSignature,
    options: &PrepareOptions,
) -> PreparedProgramResult<Arc<PreparedProgram>> {
    prepare_for_with_compiler_options(
        runtime,
        caches,
        program.frozen(),
        program.compiler_options(),
        signature,
        options,
    )
}

fn prepare_for_with_compiler_options(
    runtime: &RuntimeCore,
    caches: &RuntimeCacheSet<PreparedEntryKey, PreparedProgram>,
    frozen: &FrozenProgram,
    compiler_options: CompilerOptions,
    signature: &InputSignature,
    options: &PrepareOptions,
) -> PreparedProgramResult<Arc<PreparedProgram>> {
    validate_signature_arity(frozen, signature)?;
    validate_semantic_shape_guards(&frozen.program, signature)?;
    let signature_bytes = signature
        .logical_retained_bytes()
        .ok_or_else(accounting_prepare_error)?;
    let snapshot = runtime
        .snapshot()
        .map_err(|source| Arc::new(PrepareError::CacheState { source }))?;
    let memo_key = PreparedPlanMemoKey {
        program: &frozen.program,
        runtime_id: snapshot.runtime_id(),
        epoch: snapshot.epoch(),
        compiler_options,
        signature,
        options,
    };
    // A program that was prepared here before at this signature, options,
    // compiler options and epoch is already in the prepared-plan cache with a
    // key that the memo records, so the resolution and the key digest below can
    // be skipped (tenferro-rs#2772). Everything above this point still runs on
    // every call.
    //
    // The bindings (`frozen.bindings`) are deliberately not in the memo key:
    // `ProgramBindings::freeze` stamps the owner with the builder nonce, and
    // `tensor_ref_for_input` only answers for a value of that same program
    // owner, so the bindings of one `Arc<SemanticProgram>` are fixed by the
    // builder that produced it (the AD path re-attaches them with
    // `with_input_prefix_bindings_from`, which re-freezes under the same
    // owner). The cache identity does not carry them either; resolution reads
    // only the program and the signature.
    // An unreadable limit still answers a hit, it just does not record a new
    // re-traced match; recording is bounded by the prepared-plan entry limit the
    // same way `insert` below is.
    let memo_limit = caches
        .prepared()
        .limits()
        .map_or(0, |limits| limits.max_entries.get());
    if let Some(plan) = caches.memo().get(&memo_key, memo_limit) {
        return Ok(plan);
    }
    let context = Arc::new(resolve_preparation_context(
        runtime,
        &snapshot,
        frozen,
        compiler_options,
        signature,
        options,
    )?);
    let has_calls = frozen
        .program
        .operations()
        .any(|operation| operation.subprogram_count() > 0);
    let mut requirements = if has_calls {
        exact_shape_requirements(signature)?
    } else {
        baked_shape_requirements(&context.staging, signature.entries().len())?
    };
    let retry_limit = specialization_retry_bound(&requirements, signature)?;
    let mut specialization = Arc::new(project_requirements(&requirements, signature)?);
    let mut root = PreparedRootKey::Identity(Arc::clone(&context.root_identity));
    // Outside the cache producer: a preparation started inside another one is
    // refused.
    let callees = prepare_callees(
        runtime,
        caches,
        &snapshot,
        &context,
        frozen,
        compiler_options,
        signature,
        options,
    )?;
    let mut redirects = 0usize;

    loop {
        let key = PreparedEntryKey::new(root.clone(), Arc::clone(&specialization));
        let producer_key = key.clone();
        let producer_context = Arc::clone(&context);
        let producer_callees = callees.clone();
        let lookup = caches.prepared().get_or_prepare(
            key,
            options.cache_in_flight(),
            signature_bytes,
            move || {
                produce_prepared_entry(
                    &producer_context,
                    &producer_key,
                    signature,
                    &producer_callees,
                )
            },
        )?;
        match lookup {
            CacheLookup::Ready(value) => {
                // The plan the cache just returned is what a repeat prepare of
                // this program must get; remember it against the pre-resolution
                // key (tenferro-rs#2772). The memo holds it weakly and is
                // bounded by the prepared-plan cache's entry limit, so an
                // unreadable limit costs a memo entry, not a wrong plan.
                if memo_limit > 0 {
                    caches.memo().insert(&memo_key, &value, memo_limit);
                }
                return Ok(value);
            }
            CacheLookup::FailedDeterministic(error) | CacheLookup::FailedTransient(error) => {
                return Err(error);
            }
            CacheLookup::Redirect {
                requirements: next,
                shared,
            } => {
                validate_widening(&requirements, &next)?;
                redirects = redirects
                    .checked_add(1)
                    .ok_or_else(accounting_prepare_error)?;
                if redirects > retry_limit {
                    return Err(Arc::new(PrepareError::ProviderContract {
                        source: ProviderContractError::SpecializationRetryLimitExceeded {
                            attempts: redirects,
                            limit: retry_limit,
                        },
                    }));
                }
                let shared = shared.ok_or_else(missing_shared_root_error)?;
                specialization = Arc::new(project_requirements(&next, signature)?);
                requirements = next;
                root = PreparedRootKey::Prepared(shared);
            }
        }
    }
}

/// Prepare the callees of every operation that carries sub-programs, for the
/// extents of `signature`.
///
/// This must run outside a cache producer: preparing inside another
/// preparation is refused.
#[allow(clippy::too_many_arguments)]
fn prepare_callees(
    runtime: &RuntimeCore,
    caches: &RuntimeCacheSet<PreparedEntryKey, PreparedProgram>,
    snapshot: &crate::runtime::RuntimeConfigSnapshot,
    context: &PreparationContext,
    frozen: &FrozenProgram,
    compiler_options: CompilerOptions,
    signature: &InputSignature,
    options: &PrepareOptions,
) -> PreparedProgramResult<Vec<Option<PreparedSubprograms>>> {
    let input_shapes: Vec<&[usize]> = signature
        .entries()
        .iter()
        .map(|entry| entry.shape())
        .collect();
    // Stays empty for a program without calls, which then costs nothing here.
    let mut callees = Vec::new();
    for (index, (operation, dispatch)) in frozen
        .program
        .operations()
        .zip(context.operation_dispatch.iter())
        .enumerate()
    {
        let calls = operation.subprogram_calls();
        if calls.is_empty() {
            continue;
        }
        let engine_id = dispatch.binding.engine_id();
        require_host_engine(snapshot, engine_id)?;
        let placement = ProgramPlacementConstraint::new(vec![engine_id.clone()], None)
            .map_err(engine_prepare_error)?;
        let callee_options = options.clone().with_placement(placement);

        // The extents of the operands, which `input_meta` is stated in.
        let operand_shapes = operation
            .inputs()
            .iter()
            .map(|&value| {
                let metadata = frozen
                    .program
                    .value_metadata(value)
                    .map_err(engine_prepare_error)?;
                metadata
                    .shape()
                    .iter()
                    .map(|extent| evaluate_extent(extent, &input_shapes))
                    .collect::<PreparedProgramResult<Vec<usize>>>()
            })
            .collect::<PreparedProgramResult<Vec<_>>>()?;
        let operand_shapes: Vec<&[usize]> = operand_shapes.iter().map(Vec::as_slice).collect();

        let mut plans = Vec::with_capacity(calls.len());
        let mut output_metas = Vec::with_capacity(calls.len());
        for call in calls {
            let entries = call
                .input_meta
                .iter()
                .map(|metadata| {
                    let shape = metadata
                        .shape()
                        .iter()
                        .map(|extent| evaluate_extent(extent, &operand_shapes))
                        .collect::<PreparedProgramResult<Vec<usize>>>()?;
                    compact_host_entry(metadata.dtype(), &shape)
                })
                .collect::<PreparedProgramResult<Vec<_>>>()?;
            let program = Arc::clone(call.program.shared_program());
            // Captures are operands, so the callee binds nothing.
            let callee = FrozenProgram {
                bindings: ProgramBindings::freeze(program.owner, Vec::new()),
                program,
            };
            let callee_signature = InputSignature::new(entries);
            let plan = prepare_for_with_compiler_options(
                runtime,
                caches,
                &callee,
                compiler_options,
                &callee_signature,
                &callee_options,
            )?;
            plans.push(PreparedCallee {
                plan,
                signature: callee_signature,
            });
            // What the payload's `infer_output_meta` reads when the outputs of
            // a run are checked; constant at these extents.
            output_metas.push(
                call.output_meta
                    .iter()
                    .map(|metadata| {
                        let shape = metadata
                            .shape()
                            .iter()
                            .map(|extent| {
                                evaluate_extent(extent, &operand_shapes).map(SymDim::from)
                            })
                            .collect::<PreparedProgramResult<Vec<SymDim>>>()?;
                        Ok((metadata.dtype(), shape))
                    })
                    .collect::<PreparedProgramResult<CalleeOutputMetas>>()?,
            );
        }
        callees.resize_with(index, || None);
        callees.push(Some(PreparedSubprograms::new(plans, output_metas)));
    }
    Ok(callees)
}

/// The sub-programs of one operation, prepared for the extents its plan was
/// prepared at.
///
/// An opaque handle that an executor passes to
/// [`crate::ExtensionExecutionContext::with_subprograms`].
///
/// # Examples
///
/// ```
/// use tenferro_runtime::PreparedSubprograms;
///
/// assert!(PreparedSubprograms::default().is_empty());
/// ```
#[derive(Clone, Default)]
pub struct PreparedSubprograms(Option<Arc<PreparedCallees>>);

/// Output dtype and shape of one sub-program.
pub(in crate::runtime) type CalleeOutputMetas = Vec<(DType, Vec<SymDim>)>;

/// The two slices are indexed by sub-program. The metadata is apart from the
/// plans because shape inference takes it as one slice.
struct PreparedCallees {
    plans: Box<[PreparedCallee]>,
    output_metas: Box<[CalleeOutputMetas]>,
}

/// One prepared callee and the signature its inputs must have.
pub(crate) struct PreparedCallee {
    pub(in crate::runtime) plan: Arc<PreparedProgram>,
    pub(in crate::runtime) signature: InputSignature,
}

impl PreparedSubprograms {
    fn new(plans: Vec<PreparedCallee>, output_metas: Vec<CalleeOutputMetas>) -> Self {
        Self(Some(Arc::new(PreparedCallees {
            plans: plans.into(),
            output_metas: output_metas.into(),
        })))
    }

    /// Number of sub-programs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::PreparedSubprograms;
    ///
    /// assert_eq!(PreparedSubprograms::default().len(), 0);
    /// ```
    #[must_use]
    pub fn len(&self) -> usize {
        self.callees().len()
    }

    /// Whether there is no sub-program.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::PreparedSubprograms;
    ///
    /// assert!(PreparedSubprograms::default().is_empty());
    /// ```
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.callees().is_empty()
    }

    pub(in crate::runtime) fn callees(&self) -> &[PreparedCallee] {
        self.0.as_deref().map_or(&[], |callees| &callees.plans)
    }

    pub(in crate::runtime) fn output_metas(&self) -> &[CalleeOutputMetas] {
        self.0
            .as_deref()
            .map_or(&[], |callees| &callees.output_metas)
    }

    fn logical_retained_bytes(&self) -> Option<usize> {
        let plans = checked_sum_options(self.callees().iter().map(|callee| {
            let signature = callee.signature.logical_retained_bytes()?;
            let plan = callee.plan.logical_retained_bytes()?;
            checked_sum([size_of::<PreparedCallee>(), signature, plan])
        }))?;
        let output_metas = checked_sum_options(self.output_metas().iter().map(|outputs| {
            let shapes = checked_sum_options(
                outputs
                    .iter()
                    .map(|(_, shape)| shape.len().checked_mul(size_of::<SymDim>())),
            )?;
            checked_sum([
                size_of::<CalleeOutputMetas>(),
                outputs
                    .len()
                    .checked_mul(size_of::<(DType, Vec<SymDim>)>())?,
                shapes,
            ])
        }))?;
        plans.checked_add(output_metas)
    }
}

impl fmt::Debug for PreparedSubprograms {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedSubprograms")
            .field("len", &self.len())
            .finish()
    }
}

/// An operation with sub-programs needs an executor that runs them.
fn require_subprogram_executor(
    executor: Option<&crate::runtime::PreparedOperationExecutorHandle>,
    dispatch: &OperationDispatch,
) -> PreparedProgramResult<()> {
    if executor.is_some_and(|executor| executor.supports_subprograms()) {
        return Ok(());
    }
    let operation = match &dispatch.provider {
        OperationProvider::Extension { engine, .. } => engine.family_id(),
        other => provider_family_name(other),
    };
    Err(Arc::new(PrepareError::Unsupported {
        reason: UnsupportedReason::Operation { operation },
    }))
}

/// Sub-programs run on the outer engine from inside an extension command,
/// which only a host engine supports.
fn require_host_engine(
    snapshot: &crate::runtime::RuntimeConfigSnapshot,
    engine_id: &EngineId,
) -> PreparedProgramResult<()> {
    let host = snapshot.engine(engine_id).is_some_and(|engine| {
        engine.executable_witness().is_some_and(|executable| {
            executable
                .accepts_input_placement(&Placement::default(), engine.default_storage_class())
        })
    });
    if host {
        return Ok(());
    }
    Err(Arc::new(PrepareError::Unsupported {
        reason: UnsupportedReason::Operation {
            operation: "sub-programs on an engine that does not take host tensors",
        },
    }))
}

fn evaluate_extent(
    extent: &ShapeExtent<DimExpr>,
    shapes: &[&[usize]],
) -> PreparedProgramResult<usize> {
    let ShapeExtent::Exact(expression) = extent else {
        return Err(Arc::new(PrepareError::Unsupported {
            reason: UnsupportedReason::Operation {
                operation: "sub-programs over operands without exact extents",
            },
        }));
    };
    evaluate_dim_expr(expression, shapes)
}

fn compact_host_entry(dtype: DType, shape: &[usize]) -> PreparedProgramResult<InputSignatureEntry> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1usize;
    for &extent in shape {
        strides.push(isize::try_from(stride).map_err(|_| accounting_prepare_error())?);
        stride = stride
            .checked_mul(extent)
            .ok_or_else(accounting_prepare_error)?;
    }
    InputSignatureEntry::new(
        dtype,
        shape.iter().copied().collect(),
        Placement::default(),
        layout_class(true),
        strides.into_iter().collect(),
        None,
    )
    .map_err(engine_prepare_error)
}

fn engine_prepare_error(source: impl StdError + Send + Sync + 'static) -> Arc<PrepareError> {
    Arc::new(PrepareError::Engine {
        source: Arc::new(source),
    })
}

fn resolve_preparation_context(
    runtime: &RuntimeCore,
    snapshot: &Arc<crate::runtime::RuntimeConfigSnapshot>,
    frozen: &FrozenProgram,
    compiler_options: CompilerOptions,
    signature: &InputSignature,
    options: &PrepareOptions,
) -> PreparedProgramResult<PreparationContext> {
    let constraint = options
        .placement()
        .cloned()
        .unwrap_or_else(ProgramPlacementConstraint::any);
    let explicit = constraint.allowed_engines();
    let mut candidates = Vec::new();
    if explicit.is_empty() {
        candidates.extend(snapshot.engine_views_for_preparation());
    } else {
        candidates.extend(explicit.iter().filter_map(|engine| snapshot.engine(engine)));
    }
    let all_candidates = candidates;
    let executable_candidates: Vec<_> = all_candidates
        .iter()
        .copied()
        .filter(|engine| engine.executable_witness().is_some())
        .collect();
    if executable_candidates.is_empty() {
        if let Some(engine_id) = preparation_only_capability_engine(&all_candidates, frozen) {
            return Err(Arc::new(PrepareError::NoExecutableEngine { engine_id }));
        }
        return Err(Arc::new(PrepareError::NoEligibleEngine { constraint }));
    }
    let candidates = executable_candidates;
    // Lowered and optimized once per (program, options); a repeated prepare of
    // the same program reuses it (tenferro-rs#2788).
    let staging = staged_semantic_program(&frozen.program, compiler_options).map_err(|source| {
        Arc::new(PrepareError::Engine {
            source: Arc::new(source),
        })
    })?;

    let mut missing_extension_family = None;
    let mut last_route_error = None;
    let storage_candidates = candidate_storage_classes(&candidates, &constraint);
    for storage_class in storage_candidates.iter().cloned() {
        match build_operation_dispatch(
            runtime,
            snapshot,
            frozen,
            compiler_options,
            &staging,
            &candidates,
            storage_class,
            signature,
            options,
            &mut missing_extension_family,
        ) {
            Ok(Some(context)) => return Ok(context),
            Ok(None) => {}
            Err(error) if is_route_specific_prepare_error(error.as_ref()) => {
                last_route_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    if constraint.storage_class().is_none() {
        match build_cross_storage_operation_dispatch(
            runtime,
            snapshot,
            frozen,
            compiler_options,
            &staging,
            &candidates,
            signature,
            options,
            &mut missing_extension_family,
        ) {
            Ok(Some(context)) => return Ok(context),
            Ok(None) => {}
            Err(error) if is_route_specific_prepare_error(error.as_ref()) => {
                last_route_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }

    if let Some(error) = last_route_error {
        return Err(error);
    }
    if let Some(family_id) = missing_extension_family {
        return Err(Arc::new(PrepareError::MissingExtension { family_id }));
    }

    Err(Arc::new(PrepareError::NoEligibleEngine { constraint }))
}

fn resolve_input_locations(
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    signature: &InputSignature,
    program: &ExecProgram,
    root_location: &ExecutionLocation,
    operation_locations: &[ExecutionLocation],
    transfer_registry: &FrozenTransferRegistry,
) -> PreparedProgramResult<Arc<[ExecutionLocation]>> {
    let consumers = physical_input_consumers(program, root_location, operation_locations).map_err(
        |source| {
            Arc::new(PrepareError::Engine {
                source: Arc::new(source),
            })
        },
    )?;
    let mut selected = Vec::with_capacity(signature.entries().len());
    for (input_index, entry) in signature.entries().iter().enumerate() {
        let input_consumers = consumers.get(input_index).ok_or_else(|| {
            Arc::new(PrepareError::NoInputIngress {
                input_index,
                placement: entry.placement().clone(),
            })
        })?;
        let source = candidates
            .iter()
            .flat_map(|engine| {
                engine
                    .executable_witness()
                    .into_iter()
                    .flat_map(move |witness| {
                        engine
                            .storage_classes()
                            .iter()
                            .filter(move |storage| {
                                engine.accepts_input_signature_for_storage(entry, storage)
                            })
                            .map(move |storage| {
                                ExecutionLocation::from_witness(
                                    Arc::clone(witness),
                                    storage.clone(),
                                )
                            })
                    })
            })
            .find(|source| source_reaches_all_consumers(source, input_consumers, transfer_registry))
            .ok_or_else(|| {
                Arc::new(PrepareError::NoInputIngress {
                    input_index,
                    placement: entry.placement().clone(),
                })
            })?;
        selected.push(source);
    }
    Ok(Arc::from(selected))
}

fn physical_input_consumers(
    program: &ExecProgram,
    root_location: &ExecutionLocation,
    operation_locations: &[ExecutionLocation],
) -> Result<Vec<Vec<ExecutionLocation>>, ScheduleBuildError> {
    let mut input_by_slot = vec![None; program.n_slots];
    for (input_index, &slot) in program.input_slots.iter().enumerate() {
        let input =
            input_by_slot
                .get_mut(slot)
                .ok_or(ScheduleBuildError::ValueSlotOutOfBounds {
                    slot,
                    value_count: program.n_slots,
                })?;
        *input = Some(input_index);
    }
    let mut consumers = vec![Vec::new(); program.input_slots.len()];
    for (instruction_index, instruction) in program.instructions.iter().enumerate() {
        let location = match instruction.semantic_operation_index {
            Some(operation_index) => operation_locations.get(operation_index).cloned().ok_or(
                ScheduleBuildError::MissingOperationLocation {
                    instruction_index,
                    operation_index,
                },
            )?,
            None => root_location.clone(),
        };
        for &slot in &instruction.input_slots {
            let input_index =
                input_by_slot
                    .get(slot)
                    .ok_or(ScheduleBuildError::ValueSlotOutOfBounds {
                        slot,
                        value_count: program.n_slots,
                    })?;
            if let Some(input_index) = input_index {
                consumers[*input_index].push(location.clone());
            }
        }
    }
    Ok(consumers)
}

fn source_reaches_all_consumers(
    source: &ExecutionLocation,
    consumers: &[ExecutionLocation],
    transfer_registry: &FrozenTransferRegistry,
) -> bool {
    let mut available = Vec::with_capacity(consumers.len().saturating_add(1));
    available.push(source.clone());
    for destination in consumers {
        if available.iter().any(|location| location == destination) {
            continue;
        }
        if !available.iter().any(|location| {
            transfer_registry.contains(&ResolvedTransferRoute::new(
                location.resolved_endpoint().clone(),
                destination.resolved_endpoint().clone(),
            ))
        }) {
            return false;
        }
        available.push(destination.clone());
    }
    true
}

fn candidate_storage_classes(
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    constraint: &ProgramPlacementConstraint,
) -> Vec<StorageClass> {
    match constraint.storage_class() {
        Some(requested) => {
            if candidates
                .iter()
                .any(|engine| engine.storage_classes().contains(requested))
            {
                vec![requested.clone()]
            } else {
                Vec::new()
            }
        }
        None => {
            let mut classes = Vec::new();
            for engine in candidates {
                let storage = engine.default_storage_class();
                if !classes.iter().any(|existing| existing == storage) {
                    classes.push(storage.clone());
                }
            }
            for engine in candidates {
                for storage in engine.storage_classes() {
                    if !classes.iter().any(|existing| existing == storage) {
                        classes.push(storage.clone());
                    }
                }
            }
            classes
        }
    }
}

fn preparation_only_capability_engine(
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    frozen: &FrozenProgram,
) -> Option<EngineId> {
    candidates
        .iter()
        .find(|engine| {
            engine.executable_witness().is_none()
                && frozen.program.operations().any(|operation| {
                    let SemanticOpRef::Core(operation) = operation.op() else {
                        return false;
                    };
                    let capability = required_core_capability(operation);
                    match capability {
                        CoreCapabilityKind::Elementwise => {
                            engine.capabilities().elementwise().is_some()
                        }
                        CoreCapabilityKind::Reduction => {
                            engine.capabilities().reduction().is_some()
                        }
                        CoreCapabilityKind::Indexing => engine.capabilities().indexing().is_some(),
                        CoreCapabilityKind::DotGeneral => {
                            engine.capabilities().dot_general().is_some()
                        }
                        CoreCapabilityKind::Layout => engine.capabilities().layout().is_some(),
                    }
                })
        })
        .map(|engine| engine.engine_id().clone())
}

pub(crate) fn execution_location(
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    placement: &ResolvedProgramPlacement,
) -> PreparedProgramResult<ExecutionLocation> {
    let engine = candidates
        .iter()
        .find(|engine| engine.engine_id() == placement.engine_id())
        .ok_or_else(|| {
            Arc::new(PrepareError::ResolvedEngineUnavailable {
                engine_id: placement.engine_id().clone(),
            })
        })?;
    let witness = engine.executable_witness().cloned().ok_or_else(|| {
        Arc::new(PrepareError::NoExecutableEngine {
            engine_id: placement.engine_id().clone(),
        })
    })?;
    Ok(ExecutionLocation::from_witness(
        witness,
        placement.storage_class().clone(),
    ))
}

// INVARIANT: this private preparation boundary carries the already-separated
// runtime, snapshot, compiler, placement, and policy inputs without bundling
// them into a second mutable configuration object.
#[allow(clippy::too_many_arguments)]
fn build_operation_dispatch(
    runtime: &RuntimeCore,
    snapshot: &Arc<crate::runtime::RuntimeConfigSnapshot>,
    frozen: &FrozenProgram,
    compiler_options: CompilerOptions,
    staging: &Arc<ExecProgram>,
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    storage_class: StorageClass,
    signature: &InputSignature,
    options: &PrepareOptions,
    missing_extension_family: &mut Option<ExtensionFamilyId>,
) -> PreparedProgramResult<Option<PreparationContext>> {
    let mut dispatch_candidates = Vec::with_capacity(frozen.program.operations().len());
    for operation in frozen.program.operations() {
        let selected = operation_dispatch_candidates(
            runtime,
            snapshot,
            candidates,
            operation,
            &storage_class,
            options,
            missing_extension_family,
        )?;
        if selected.is_empty() {
            return Ok(None);
        }
        dispatch_candidates.push(selected);
    }

    if dispatch_candidates.is_empty() {
        let Some(engine) = candidates
            .iter()
            .find(|engine| engine.storage_classes().contains(&storage_class))
        else {
            return Ok(None);
        };
        return build_preparation_context(
            runtime,
            snapshot,
            frozen,
            compiler_options,
            staging,
            candidates,
            signature,
            options,
            Vec::new(),
            Some((engine, storage_class)),
        )
        .map(Some);
    }

    search_dispatch_preferences(&dispatch_candidates, candidates, |selected| {
        build_preparation_context(
            runtime,
            snapshot,
            frozen,
            compiler_options,
            staging,
            candidates,
            signature,
            options,
            selected,
            None,
        )
    })
    .map(Some)
}

// INVARIANT: context construction consumes one validated dispatch selection
// plus the immutable preparation inputs; grouping them would duplicate the
// existing snapshot/options ownership boundaries.
#[allow(clippy::too_many_arguments)]
fn build_preparation_context(
    runtime: &RuntimeCore,
    snapshot: &Arc<crate::runtime::RuntimeConfigSnapshot>,
    frozen: &FrozenProgram,
    compiler_options: CompilerOptions,
    staging: &Arc<ExecProgram>,
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    signature: &InputSignature,
    options: &PrepareOptions,
    selected: Vec<SelectedOperationDispatch>,
    empty_root: Option<(&crate::runtime::EngineSnapshotView<'_>, StorageClass)>,
) -> PreparedProgramResult<PreparationContext> {
    let mut dispatch = Vec::with_capacity(selected.len());
    let mut bindings = Vec::with_capacity(selected.len());
    let mut placements = Vec::with_capacity(selected.len());
    let mut extension_identities = Vec::new();
    let mut extension_planning = Vec::new();
    for selected in selected {
        bindings.push(selected.dispatch.binding.clone());
        placements.push(selected.dispatch.resolved_placement.clone());
        if let Some(identity) = selected.extension_identity {
            extension_identities.push(identity);
        }
        if let Some(config) = selected.extension_config {
            extension_planning.push(config);
        }
        dispatch.push(selected.dispatch);
    }

    let (primary_binding, primary_resolved_placement, primary_planning, primary_options_key) =
        if let Some(primary) = dispatch.first() {
            (
                primary.binding.clone(),
                primary.resolved_placement.clone(),
                primary.planning.clone(),
                primary.prepare_options_key.clone(),
            )
        } else {
            let (engine, storage_class) = empty_root.ok_or_else(|| {
                Arc::new(PrepareError::NoEligibleEngine {
                    constraint: options
                        .placement()
                        .cloned()
                        .unwrap_or_else(ProgramPlacementConstraint::any),
                })
            })?;
            let resolved_placement =
                ResolvedProgramPlacement::new(engine.engine_id().clone(), storage_class);
            let planning = ResolvedPlanningConfig::resolve(
                snapshot.execution_policy(),
                options,
                engine.hardware_class().clone(),
            );
            let prepare_options_key = PrepareOptionsKey::from_resolved(
                resolved_placement.clone(),
                planning.hard_workspace_limit_bytes(),
                planning.planning_seed(),
            );
            (
                PreparedOperationBinding::new(
                    runtime.id(),
                    snapshot.epoch(),
                    engine.engine_id().clone(),
                    engine.registration_identity(),
                    engine.context_identity(),
                    engine.hardware_class().clone(),
                ),
                resolved_placement,
                planning,
                prepare_options_key,
            )
        };
    let root_location = execution_location(candidates, &primary_resolved_placement)?;
    let operation_locations: Arc<[_]> = placements
        .iter()
        .map(|placement| execution_location(candidates, placement))
        .collect::<PreparedProgramResult<Vec<_>>>()?
        .into();
    let transfer_registry = snapshot.transfer_registry_for_preparation();
    let input_locations = resolve_input_locations(
        candidates,
        signature,
        staging,
        &root_location,
        &operation_locations,
        &transfer_registry,
    )?;
    // INVARIANT: only a program whose operations sit on more than one location
    // can have an inter-operation transfer with no route, and that is the one
    // failure the resolution must see here so it can try another candidate
    // route. A single-location program's schedule is built once, by the
    // prepared root it belongs to; the throwaway build here is skipped
    // (tenferro-rs#2788, item 3).
    if operation_locations
        .iter()
        .any(|location| *location != root_location)
    {
        ScheduledGraph::from_exec_program(
            staging,
            root_location.clone(),
            &input_locations,
            &operation_locations,
            &transfer_registry,
        )
        .map_err(schedule_prepare_error)?;
    }
    let planning_key = ResolvedPlanningKey::from_config(&primary_planning);
    let mut root_identity = PreparedRootIdentity {
        semantic_fingerprint: frozen.program.semantic_fingerprint(),
        semantic: Arc::clone(&frozen.program),
        runtime_id: runtime.id(),
        epoch: snapshot.epoch(),
        resolved_placement: primary_resolved_placement,
        engine_id: primary_binding.engine_id().clone(),
        registration_identity: primary_binding.registration_identity(),
        context_identity: primary_binding.context_identity(),
        hardware_class: primary_binding.hardware_class().clone(),
        compiler_options,
        resolved_planning: planning_key,
        prepare_options: primary_options_key,
        operation_bindings: bindings.into_boxed_slice(),
        operation_placements: placements.into_boxed_slice(),
        input_endpoints: input_locations
            .iter()
            .map(|location| location.resolved_endpoint().clone())
            .collect(),
        extension_planning: extension_identities.into_boxed_slice(),
        root_digest: 0,
    };
    root_identity.root_digest = root_identity_digest(&root_identity);
    let root_identity = Arc::new(root_identity);

    Ok(PreparationContext {
        root_identity,
        operation_dispatch: dispatch.into(),
        staging: Arc::clone(staging),
        root_location,
        input_locations,
        operation_locations,
        transfer_registry,
        extension_planning: extension_planning.into(),
    })
}

fn schedule_prepare_error(source: ScheduleBuildError) -> Arc<PrepareError> {
    match source {
        ScheduleBuildError::MissingTransferProvider {
            instruction_index,
            slot,
            destination_endpoint,
            available_source_endpoints,
        } => Arc::new(PrepareError::MissingTransferProvider {
            instruction_index,
            value_slot: slot,
            destination_endpoint,
            available_source_endpoints,
        }),
        source => Arc::new(PrepareError::Engine {
            source: Arc::new(source),
        }),
    }
}

fn is_route_specific_prepare_error(error: &PrepareError) -> bool {
    matches!(
        error,
        PrepareError::NoInputIngress { .. } | PrepareError::MissingTransferProvider { .. }
    )
}

// INVARIANT: cross-storage dispatch uses the same immutable preparation inputs
// as same-storage dispatch and differs only in candidate generation.
#[allow(clippy::too_many_arguments)]
fn build_cross_storage_operation_dispatch(
    runtime: &RuntimeCore,
    snapshot: &Arc<crate::runtime::RuntimeConfigSnapshot>,
    frozen: &FrozenProgram,
    compiler_options: CompilerOptions,
    staging: &Arc<ExecProgram>,
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    signature: &InputSignature,
    options: &PrepareOptions,
    missing_extension_family: &mut Option<ExtensionFamilyId>,
) -> PreparedProgramResult<Option<PreparationContext>> {
    let mut dispatch_candidates = Vec::with_capacity(frozen.program.operations().len());
    for operation in frozen.program.operations() {
        let selected = operation_dispatch_candidates_any_storage(
            runtime,
            snapshot,
            candidates,
            operation,
            options,
            missing_extension_family,
        )?;
        if selected.is_empty() {
            return Ok(None);
        }
        dispatch_candidates.push(selected);
    }

    if dispatch_candidates.is_empty() {
        return Ok(None);
    }

    search_dispatch_preferences(&dispatch_candidates, candidates, |selected| {
        build_preparation_context(
            runtime,
            snapshot,
            frozen,
            compiler_options,
            staging,
            candidates,
            signature,
            options,
            selected,
            None,
        )
    })
    .map(Some)
}

fn search_dispatch_preferences(
    dispatch_candidates: &[Vec<SelectedOperationDispatch>],
    engine_preferences: &[crate::runtime::EngineSnapshotView<'_>],
    mut build: impl FnMut(Vec<SelectedOperationDispatch>) -> PreparedProgramResult<PreparationContext>,
) -> PreparedProgramResult<PreparationContext> {
    const MAX_DISPATCH_SEARCH_ATTEMPTS: usize = 4_096;

    let mut attempted = HashSet::<Vec<(EngineId, StorageClass)>>::new();
    let mut budget = DispatchSearchBudget::new(MAX_DISPATCH_SEARCH_ATTEMPTS);
    let mut last_route_error = None;
    for preference in engine_preferences {
        let selected = dispatch_candidates
            .iter()
            .map(|candidates| {
                candidates
                    .iter()
                    .find(|candidate| {
                        candidate.dispatch.binding.engine_id() == preference.engine_id()
                    })
                    .unwrap_or(&candidates[0])
                    .clone()
            })
            .collect::<Vec<_>>();
        let key = selected
            .iter()
            .map(|candidate| {
                (
                    candidate.dispatch.binding.engine_id().clone(),
                    candidate
                        .dispatch
                        .resolved_placement
                        .storage_class()
                        .clone(),
                )
            })
            .collect::<Vec<_>>();
        if !attempted.insert(key) {
            continue;
        }
        if !budget.try_attempt() {
            return Err(dispatch_search_budget_error(&budget));
        }

        match build(selected) {
            Ok(context) => return Ok(context),
            Err(error) if is_route_specific_prepare_error(error.as_ref()) => {
                last_route_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }

    // INVARIANT: arbitrary transfer graphs form a general constraint-satisfaction
    // problem. The hard attempt budget keeps an unsatisfiable graph from turning
    // complete Cartesian fallback into unbounded preparation work.
    let mut indices = vec![0_usize; dispatch_candidates.len()];
    loop {
        let selected = dispatch_candidates
            .iter()
            .zip(&indices)
            .map(|(candidates, &index)| candidates[index].clone())
            .collect::<Vec<_>>();
        let key = selected
            .iter()
            .map(|candidate| {
                (
                    candidate.dispatch.binding.engine_id().clone(),
                    candidate
                        .dispatch
                        .resolved_placement
                        .storage_class()
                        .clone(),
                )
            })
            .collect::<Vec<_>>();
        if attempted.insert(key) {
            if !budget.try_attempt() {
                return Err(dispatch_search_budget_error(&budget));
            }
            match build(selected) {
                Ok(context) => return Ok(context),
                Err(error) if is_route_specific_prepare_error(error.as_ref()) => {
                    last_route_error = Some(error);
                }
                Err(error) => return Err(error),
            }
        }

        let mut advanced = false;
        for operation_index in (0..indices.len()).rev() {
            indices[operation_index] += 1;
            if indices[operation_index] < dispatch_candidates[operation_index].len() {
                advanced = true;
                break;
            }
            indices[operation_index] = 0;
        }
        if !advanced {
            break;
        }
    }

    Err(last_route_error.unwrap_or_else(|| {
        Arc::new(PrepareError::NoEligibleEngine {
            constraint: ProgramPlacementConstraint::any(),
        })
    }))
}

#[derive(Debug)]
pub(in crate::runtime) struct DispatchSearchBudget {
    attempts: usize,
    limit: usize,
}

impl DispatchSearchBudget {
    pub(in crate::runtime) fn new(limit: usize) -> Self {
        Self { attempts: 0, limit }
    }

    pub(in crate::runtime) fn try_attempt(&mut self) -> bool {
        if self.attempts >= self.limit {
            return false;
        }
        self.attempts += 1;
        true
    }

    pub(in crate::runtime) fn attempts(&self) -> usize {
        self.attempts
    }

    pub(in crate::runtime) fn limit(&self) -> usize {
        self.limit
    }
}

fn dispatch_search_budget_error(budget: &DispatchSearchBudget) -> Arc<PrepareError> {
    Arc::new(PrepareError::DispatchSearchBudgetExceeded {
        attempts: budget.attempts(),
        limit: budget.limit(),
    })
}

fn operation_dispatch_candidates(
    runtime: &RuntimeCore,
    snapshot: &Arc<crate::runtime::RuntimeConfigSnapshot>,
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    operation: SemanticOperationView<'_>,
    storage_class: &StorageClass,
    options: &PrepareOptions,
    missing_extension_family: &mut Option<ExtensionFamilyId>,
) -> PreparedProgramResult<Vec<SelectedOperationDispatch>> {
    let mut selected_dispatches = Vec::new();
    for engine in candidates {
        if !engine.storage_classes().contains(storage_class) {
            continue;
        }
        let Some(provider) = provider_for_operation(snapshot, engine, operation)? else {
            if let SemanticOpRef::Extension(extension) = operation.op()
                && !snapshot.has_extension_family(extension.family_id())
            {
                missing_extension_family.get_or_insert(extension.family_id());
            }
            continue;
        };
        let resolved_placement =
            ResolvedProgramPlacement::new(engine.engine_id().clone(), storage_class.clone());
        let planning = ResolvedPlanningConfig::resolve(
            snapshot.execution_policy(),
            options,
            engine.hardware_class().clone(),
        );
        let prepare_options_key = PrepareOptionsKey::from_resolved(
            resolved_placement.clone(),
            planning.hard_workspace_limit_bytes(),
            planning.planning_seed(),
        );
        let (binding, extension_identity, extension_config) = match operation.op() {
            SemanticOpRef::Core(_) => (
                PreparedOperationBinding::new(
                    runtime.id(),
                    snapshot.epoch(),
                    engine.engine_id().clone(),
                    engine.registration_identity(),
                    engine.context_identity(),
                    engine.hardware_class().clone(),
                ),
                None,
                None,
            ),
            SemanticOpRef::Extension(extension) => {
                let Some(slot) = snapshot
                    .extension_slot_for_preparation(extension.family_id(), engine.engine_id())
                else {
                    continue;
                };
                let config = Arc::clone(slot.config());
                (
                    PreparedOperationBinding::new(
                        runtime.id(),
                        snapshot.epoch(),
                        slot.engine_id().clone(),
                        slot.registration_identity(),
                        slot.context_identity(),
                        engine.hardware_class().clone(),
                    ),
                    Some(ExtensionPlanningIdentity {
                        module_id: slot.module_id().clone(),
                        family_id: slot.family_id(),
                        engine_id: slot.engine_id().clone(),
                        payload_fingerprint: extension_config_payload_fingerprint(config.as_ref()),
                        config: Arc::clone(&config),
                    }),
                    Some(config),
                )
            }
        };
        selected_dispatches.push(SelectedOperationDispatch {
            dispatch: OperationDispatch {
                binding,
                resolved_placement,
                planning,
                prepare_options_key,
                provider,
            },
            extension_identity,
            extension_config,
        });
    }
    Ok(selected_dispatches)
}

fn operation_dispatch_candidates_any_storage(
    runtime: &RuntimeCore,
    snapshot: &Arc<crate::runtime::RuntimeConfigSnapshot>,
    candidates: &[crate::runtime::EngineSnapshotView<'_>],
    operation: SemanticOperationView<'_>,
    options: &PrepareOptions,
    missing_extension_family: &mut Option<ExtensionFamilyId>,
) -> PreparedProgramResult<Vec<SelectedOperationDispatch>> {
    let mut selected = Vec::new();
    for engine in candidates {
        let storage_class = engine.default_storage_class().clone();
        selected.extend(operation_dispatch_candidates(
            runtime,
            snapshot,
            std::slice::from_ref(engine),
            operation,
            &storage_class,
            options,
            missing_extension_family,
        )?);
    }
    for engine in candidates {
        for storage_class in engine.storage_classes() {
            if storage_class == engine.default_storage_class() {
                continue;
            }
            selected.extend(operation_dispatch_candidates(
                runtime,
                snapshot,
                std::slice::from_ref(engine),
                operation,
                storage_class,
                options,
                missing_extension_family,
            )?);
        }
    }
    Ok(selected)
}

fn provider_for_operation(
    snapshot: &Arc<crate::runtime::RuntimeConfigSnapshot>,
    engine: &crate::runtime::EngineSnapshotView<'_>,
    operation: SemanticOperationView<'_>,
) -> PreparedProgramResult<Option<OperationProvider>> {
    Ok(match operation.op() {
        SemanticOpRef::Core(op) => match required_core_capability(op) {
            CoreCapabilityKind::Elementwise => engine
                .capabilities()
                .elementwise()
                .map(|provider| OperationProvider::Elementwise(Arc::clone(provider))),
            CoreCapabilityKind::Reduction => engine
                .capabilities()
                .reduction()
                .map(|provider| OperationProvider::Reduction(Arc::clone(provider))),
            CoreCapabilityKind::Indexing => engine
                .capabilities()
                .indexing()
                .map(|provider| OperationProvider::Indexing(Arc::clone(provider))),
            CoreCapabilityKind::DotGeneral => engine
                .capabilities()
                .dot_general()
                .map(|provider| OperationProvider::DotGeneral(Arc::clone(provider))),
            CoreCapabilityKind::Layout => engine
                .capabilities()
                .layout()
                .map(|provider| OperationProvider::Layout(Arc::clone(provider))),
        },
        SemanticOpRef::Extension(extension) => snapshot
            .extension_slot_for_preparation(extension.family_id(), engine.engine_id())
            .map(|slot| OperationProvider::Extension {
                engine: Arc::clone(slot.engine()),
                config: Arc::clone(slot.config()),
            }),
    })
}

fn required_core_capability(op: &CoreSemanticOp) -> CoreCapabilityKind {
    match op {
        CoreSemanticOp::DotGeneral { .. } => CoreCapabilityKind::DotGeneral,
        // The counter-based samplers are per-element producer kernels whose
        // preparation needs a dtype and a rank per input, which is exactly the
        // elementwise family's requirement (#2714).
        CoreSemanticOp::RngSplit { .. }
        | CoreSemanticOp::RngFoldIn { .. }
        | CoreSemanticOp::RngUniform { .. }
        | CoreSemanticOp::RngNormal { .. }
        | CoreSemanticOp::RngInteger { .. } => CoreCapabilityKind::Elementwise,
        CoreSemanticOp::Transpose { .. }
        | CoreSemanticOp::Reshape { .. }
        | CoreSemanticOp::BroadcastInDim { .. }
        | CoreSemanticOp::Convert { .. }
        | CoreSemanticOp::Constant { .. }
        | CoreSemanticOp::ExtractDiag { .. }
        | CoreSemanticOp::EmbedDiag { .. }
        | CoreSemanticOp::Tril { .. }
        | CoreSemanticOp::Triu { .. } => CoreCapabilityKind::Layout,
        CoreSemanticOp::ReduceSum { .. }
        | CoreSemanticOp::ReduceSumSquares { .. }
        | CoreSemanticOp::ReduceProd { .. }
        | CoreSemanticOp::ReduceMax { .. }
        | CoreSemanticOp::ReduceMin { .. }
        | CoreSemanticOp::Softmax { .. }
        | CoreSemanticOp::SoftmaxVjp { .. }
        | CoreSemanticOp::NormRow { .. }
        | CoreSemanticOp::NormRowVjpInput { .. }
        | CoreSemanticOp::NormRowVjpParams { .. } => CoreCapabilityKind::Reduction,
        CoreSemanticOp::Gather(_)
        | CoreSemanticOp::GatherDynamicSliceSizes { .. }
        | CoreSemanticOp::Scatter(_)
        | CoreSemanticOp::Slice(_)
        | CoreSemanticOp::DynamicSlice { .. }
        | CoreSemanticOp::DynamicUpdateSlice
        | CoreSemanticOp::Pad(_)
        | CoreSemanticOp::Concatenate { .. }
        | CoreSemanticOp::Reverse { .. }
        | CoreSemanticOp::ShapeOf { .. }
        | CoreSemanticOp::DynamicTruncate { .. }
        | CoreSemanticOp::PadToMatch { .. } => CoreCapabilityKind::Indexing,
        CoreSemanticOp::Add
        | CoreSemanticOp::Sub
        | CoreSemanticOp::Mul
        | CoreSemanticOp::Neg
        | CoreSemanticOp::Conj
        | CoreSemanticOp::Div
        | CoreSemanticOp::Rem
        | CoreSemanticOp::Abs
        | CoreSemanticOp::Sign
        | CoreSemanticOp::Maximum
        | CoreSemanticOp::Minimum
        | CoreSemanticOp::Compare(_)
        | CoreSemanticOp::Select
        | CoreSemanticOp::Clamp
        | CoreSemanticOp::Exp
        | CoreSemanticOp::Log
        | CoreSemanticOp::Sin
        | CoreSemanticOp::Cos
        | CoreSemanticOp::Tanh
        | CoreSemanticOp::Sqrt
        | CoreSemanticOp::Rsqrt
        | CoreSemanticOp::Pow
        | CoreSemanticOp::Expm1
        | CoreSemanticOp::Log1p
        | CoreSemanticOp::Erf
        | CoreSemanticOp::Sigmoid
        | CoreSemanticOp::Silu
        | CoreSemanticOp::Softplus
        | CoreSemanticOp::Gelu
        | CoreSemanticOp::GeluTanh
        | CoreSemanticOp::Erfc
        | CoreSemanticOp::Xlogy => CoreCapabilityKind::Elementwise,
    }
}

fn produce_prepared_entry(
    context: &PreparationContext,
    key: &PreparedEntryKey,
    signature: &InputSignature,
    callees: &[Option<PreparedSubprograms>],
) -> CacheProduced<PreparedEntryKey, PreparedProgram> {
    match prepare_entry(context, key, signature, callees) {
        Ok(ProducedEntry::Ready { value, root }) => CacheProduced::Ready {
            value,
            shared: Some(root.shared_retention()),
        },
        Ok(ProducedEntry::Redirect { requirements, root }) => CacheProduced::Redirect {
            requirements,
            shared: Some(root.shared_retention()),
        },
        Err(error) if is_deterministic_prepare_error(error.as_ref()) => {
            let shared = key.root.prepared_root().map(|root| root.shared_retention());
            CacheProduced::FailedDeterministic { error, shared }
        }
        Err(error) => CacheProduced::FailedTransient(error),
    }
}

enum ProducedEntry {
    Ready {
        value: Arc<PreparedProgram>,
        root: Arc<PreparedProgramRoot>,
    },
    Redirect {
        requirements: SpecializationRequirements,
        root: Arc<PreparedProgramRoot>,
    },
}

fn prepare_entry(
    context: &PreparationContext,
    key: &PreparedEntryKey,
    signature: &InputSignature,
    callees: &[Option<PreparedSubprograms>],
) -> PreparedProgramResult<ProducedEntry> {
    let root = root_for_key(context, &key.root, signature)?;
    let mut operations = Vec::with_capacity(context.operation_dispatch.len());
    let coverage = InputCoverage::new(&key.specialization, signature);
    for (operation, dispatch) in root
        .semantic
        .operations()
        .zip(context.operation_dispatch.iter())
    {
        match prepare_operation(
            operation,
            dispatch,
            signature,
            &key.specialization,
            coverage,
        )? {
            crate::runtime::PrepareCapability::Prepared(mut operation) => {
                validate_prepared_operation(operation.operation().as_ref(), &dispatch.binding)?;
                if let Some(Some(subprograms)) = callees.get(operations.len()) {
                    require_subprogram_executor(operation.executor(), dispatch)?;
                    operation.set_subprograms(subprograms.clone());
                }
                operations.push(operation);
            }
            crate::runtime::PrepareCapability::NeedsSpecialization(next) => {
                validate_widening(key.specialization.requirements(), &next)?;
                project_requirements(&next, signature)?;
                return Ok(ProducedEntry::Redirect {
                    requirements: next,
                    root: Arc::clone(&root),
                });
            }
            crate::runtime::PrepareCapability::Unsupported(reason) => {
                return Err(Arc::new(PrepareError::Unsupported { reason }));
            }
        }
    }
    Ok(ProducedEntry::Ready {
        value: Arc::new(PreparedProgram::new(
            Arc::clone(&root),
            Arc::clone(&key.specialization),
            operations.into_boxed_slice(),
        )),
        root,
    })
}

fn root_for_key(
    context: &PreparationContext,
    root_key: &PreparedRootKey,
    signature: &InputSignature,
) -> PreparedProgramResult<Arc<PreparedProgramRoot>> {
    if let Some(root) = root_key.prepared_root() {
        return Ok(root);
    }
    let identity = match root_key {
        PreparedRootKey::Identity(identity) => Arc::clone(identity),
        PreparedRootKey::Prepared(_) => unreachable!(),
    };
    PreparedProgramRoot::new(
        identity,
        Arc::clone(&context.staging),
        Arc::clone(&context.extension_planning),
        context.root_location.clone(),
        &context.input_locations,
        &context.operation_locations,
        &context.transfer_registry,
        &signature
            .entries()
            .iter()
            .map(|entry| entry.shape())
            .collect::<Vec<_>>(),
    )
    .map(Arc::new)
    .map_err(|source| match source {
        ScheduleBuildError::MissingTransferProvider {
            instruction_index,
            slot,
            destination_endpoint,
            available_source_endpoints,
        } => Arc::new(PrepareError::MissingTransferProvider {
            instruction_index,
            value_slot: slot,
            destination_endpoint,
            available_source_endpoints,
        }),
        source => Arc::new(PrepareError::Engine {
            source: Arc::new(source),
        }),
    })
}

fn prepare_operation(
    operation: SemanticOperationView<'_>,
    dispatch: &OperationDispatch,
    signature: &InputSignature,
    specialization: &SpecializationProjection,
    coverage: InputCoverage,
) -> Result<crate::runtime::PrepareCapability, PrepareError> {
    let core_context = CorePrepareContext::new(
        &dispatch.binding,
        signature,
        &dispatch.resolved_placement,
        &dispatch.planning,
        &dispatch.prepare_options_key,
        specialization,
        coverage,
    );
    match (&dispatch.provider, operation.op()) {
        (OperationProvider::Elementwise(provider), SemanticOpRef::Core(_)) => {
            provider.prepare(ElementwisePrepareRequest::new(operation, &core_context))
        }
        (OperationProvider::Reduction(provider), SemanticOpRef::Core(_)) => {
            provider.prepare(ReductionPrepareRequest::new(operation, &core_context))
        }
        (OperationProvider::Indexing(provider), SemanticOpRef::Core(_)) => {
            provider.prepare(IndexingPrepareRequest::new(operation, &core_context))
        }
        (OperationProvider::DotGeneral(provider), SemanticOpRef::Core(_)) => {
            provider.prepare(DotGeneralPrepareRequest::new(operation, &core_context))
        }
        (OperationProvider::Layout(provider), SemanticOpRef::Core(_)) => {
            provider.prepare(LayoutPrepareRequest::new(operation, &core_context))
        }
        (OperationProvider::Extension { engine, config }, SemanticOpRef::Extension(extension)) => {
            engine.prepare(ExtensionPrepareRequest::new(
                extension,
                &dispatch.binding,
                &dispatch.resolved_placement,
                dispatch.binding.hardware_class(),
                &dispatch.planning,
                config.as_ref(),
                signature,
                &dispatch.prepare_options_key,
                specialization,
            ))
        }
        (provider, SemanticOpRef::Core(op)) => Err(PrepareError::ProviderContract {
            source: ProviderContractError::WrongOperationFamily {
                expected: required_core_capability(op),
                operation: provider_family_name(provider),
            },
        }),
        (_, SemanticOpRef::Extension(extension)) => Err(PrepareError::ProviderContract {
            source: ProviderContractError::WrongOperationFamily {
                expected: CoreCapabilityKind::Elementwise,
                operation: extension.family_id(),
            },
        }),
    }
}

fn provider_family_name(provider: &OperationProvider) -> &'static str {
    match provider {
        OperationProvider::Elementwise(_) => "elementwise",
        OperationProvider::Reduction(_) => "reduction",
        OperationProvider::Indexing(_) => "indexing",
        OperationProvider::DotGeneral(_) => "dot_general",
        OperationProvider::Layout(_) => "layout",
        OperationProvider::Extension { .. } => "extension",
    }
}

fn validate_prepared_operation(
    operation: &dyn crate::runtime::PreparedOperation,
    expected_binding: &PreparedOperationBinding,
) -> PreparedProgramResult<()> {
    if operation.binding() != expected_binding {
        return Err(Arc::new(PrepareError::ProviderContract {
            source: ProviderContractError::BindingMismatch {
                expected: Box::new(expected_binding.clone()),
                actual: Box::new(operation.binding().clone()),
            },
        }));
    }
    Ok(())
}

fn validate_widening(
    previous: &SpecializationRequirements,
    next: &SpecializationRequirements,
) -> PreparedProgramResult<()> {
    if previous.strictly_widens(next) {
        Ok(())
    } else {
        Err(Arc::new(PrepareError::ProviderContract {
            source: ProviderContractError::NonWideningSpecialization {
                previous: Box::new(previous.clone()),
                next: Box::new(next.clone()),
            },
        }))
    }
}

fn project_requirements(
    requirements: &SpecializationRequirements,
    signature: &InputSignature,
) -> PreparedProgramResult<SpecializationProjection> {
    requirements.project(signature).map_err(|source| {
        Arc::new(PrepareError::ProviderContract {
            source: ProviderContractError::InvalidSpecialization { source },
        })
    })
}

/// Validate the actual run signature against a prepared program.
///
/// Preparation is the only other place that runs these checks; a run with
/// replacement inputs must repeat them because the graph's metadata alone does
/// not carry specialized strides, alignment, layout class, or concrete
/// dimensions.
pub(crate) fn validate_execution_signature(
    prepared: &PreparedProgram,
    frozen: &FrozenProgram,
    signature: &InputSignature,
) -> PreparedProgramResult<()> {
    validate_signature_arity(frozen, signature)?;
    validate_semantic_shape_guards(&frozen.program, signature)?;
    let actual = prepared
        .specialization
        .requirements()
        .project(signature)
        .map_err(|source| Arc::new(PrepareError::Specialization { source }))?;
    if actual != *prepared.specialization {
        return Err(Arc::new(PrepareError::ProviderContract {
            source: ProviderContractError::ProjectionMismatch {
                expected: Box::new(prepared.specialization.as_ref().clone()),
                actual: Box::new(actual),
            },
        }));
    }
    Ok(())
}

fn validate_signature_arity(
    frozen: &FrozenProgram,
    signature: &InputSignature,
) -> PreparedProgramResult<()> {
    let expected = frozen.program.inputs().len();
    let actual = signature.entries().len();
    if expected == actual {
        Ok(())
    } else {
        Err(Arc::new(PrepareError::Specialization {
            source: crate::runtime::SpecializationError::WrongInputCount { expected, actual },
        }))
    }
}

/// Re-run an extension's own shape inference against the resolved input signature.
///
/// A program compiled from a symbolic trace keeps its `InputDim` metadata, so an
/// extension can only publish a symbolic output extent at compile time even when
/// its own rule rejects the same numbers concretely (`irfft` with a length-1
/// spectrum and `n = None`, #2427/#2434). Preparation knows the concrete input
/// signature, so it resolves those extents here and asks the extension itself:
/// the extension stays the single owner of the rule, and the caller sees the
/// concrete path's typed validation at preparation (`ErrorPhase::Compile`)
/// instead of a deferred execution failure.
///
/// The runtime adds no extent rule of its own. A zero extent is accepted here
/// whenever the extension accepts it, which is what keeps a legitimate empty
/// batch working: `irfft` over a symbolic `[0, 3]` spectrum infers `[0, 4]` and
/// prepares, exactly as the same numbers do concretely (#2449, #2452).
///
/// Extents that stay symbolic at preparation are left alone.
pub(in crate::runtime) fn validate_resolved_extension_extents(
    frozen: &FrozenProgram,
    signature: &InputSignature,
) -> crate::Result<()> {
    let program = &frozen.program;
    let input_shapes: Vec<&[usize]> = signature
        .entries()
        .iter()
        .map(|entry| entry.shape())
        .collect();
    if program.inputs().len() != input_shapes.len() {
        // Arity is validated by the caller's signature order; nothing to resolve.
        return Ok(());
    }
    for operation in program.operations() {
        let SemanticOpRef::Extension(extension) = operation.op() else {
            continue;
        };
        let Some(inputs) = resolved_extension_inputs(program, operation, &input_shapes) else {
            continue;
        };
        let dtypes: Vec<_> = inputs.iter().map(|input| input.dtype).collect();
        let symbolic: Vec<Vec<SymDim>> = inputs
            .iter()
            .map(|input| input.shape.iter().copied().map(SymDim::from).collect())
            .collect();
        let calls = operation.subprogram_calls();
        if !calls.is_empty() {
            // The payload sees its own operands and the calls' outputs.
            let shapes: Vec<Vec<DimExpr>> = inputs
                .iter()
                .map(|input| input.shape.iter().copied().map(DimExpr::Const).collect())
                .collect();
            let shape_refs: Vec<&[DimExpr]> = shapes.iter().map(Vec::as_slice).collect();
            infer_extension_output_meta_with_constraints(extension, &dtypes, &shape_refs, calls)?;
            continue;
        }
        let shape_refs: Vec<&[SymDim]> = symbolic.iter().map(Vec::as_slice).collect();
        tenferro_ops::ext_op::invoke_extension_shape_inference(extension, &dtypes, &shape_refs)
            .map_err(extension_prepare_error)?;
    }
    Ok(())
}

/// One extension input, resolved against the preparation signature.
struct ResolvedExtensionInput {
    dtype: DType,
    shape: Vec<usize>,
}

/// Resolve every input of one extension operation, or report that the signature
/// leaves at least one of them symbolic.
///
/// Only a fully resolved operation is re-inferred: a partially symbolic input
/// cannot be checked here and is left to execution, which is the documented
/// behaviour for genuinely symbolic extents.
fn resolved_extension_inputs(
    program: &SemanticProgram,
    operation: SemanticOperationView<'_>,
    input_shapes: &[&[usize]],
) -> Option<Vec<ResolvedExtensionInput>> {
    let mut resolved = Vec::with_capacity(operation.inputs().len());
    let mut any_symbolic = false;
    for &input in operation.inputs() {
        let metadata = program.value_metadata(input).ok()?;
        let mut shape = Vec::with_capacity(metadata.shape().len());
        for extent in metadata.shape() {
            let ShapeExtent::Exact(expression) = extent else {
                return None;
            };
            any_symbolic |= !expression.is_const();
            shape.push(expression.eval(input_shapes).ok()?);
        }
        resolved.push(ResolvedExtensionInput {
            dtype: metadata.dtype(),
            shape,
        });
    }
    any_symbolic.then_some(resolved)
}

/// Keep an extension's own typed validation, at the preparation phase.
fn extension_prepare_error(source: tenferro_tensor::Error) -> Error {
    match source {
        tenferro_tensor::Error::Validation { op, source } => Error::Validation {
            op,
            phase: ErrorPhase::Compile,
            source,
        },
        other => Error::TensorRuntime(other),
    }
}

fn validate_semantic_shape_guards(
    program: &SemanticProgram,
    signature: &InputSignature,
) -> PreparedProgramResult<()> {
    let input_shapes: Vec<_> = signature
        .entries()
        .iter()
        .map(|entry| entry.shape())
        .collect();
    for guard in program.shape_guards() {
        let lhs = evaluate_dim_expr(guard.lhs(), &input_shapes)?;
        let rhs = evaluate_dim_expr(guard.rhs(), &input_shapes)?;
        let satisfied = match guard.relation() {
            ProgramShapeRelation::Equal => lhs == rhs,
            ProgramShapeRelation::LessEqual => lhs <= rhs,
            ProgramShapeRelation::GreaterEqual => lhs >= rhs,
        };
        if !satisfied {
            return Err(Arc::new(PrepareError::Engine {
                source: Arc::new(SemanticShapeGuardViolation {
                    relation: guard.relation(),
                    lhs,
                    rhs,
                }),
            }));
        }
    }
    Ok(())
}

fn evaluate_dim_expr(
    expression: &DimExpr,
    input_shapes: &[&[usize]],
) -> PreparedProgramResult<usize> {
    expression.eval(input_shapes).map_err(|source| {
        Arc::new(PrepareError::Engine {
            source: Arc::new(SemanticShapeGuardEvaluation { source }),
        })
    })
}

#[derive(Debug)]
struct SemanticShapeGuardEvaluation {
    source: DimExprEvalError,
}

impl fmt::Display for SemanticShapeGuardEvaluation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "semantic shape guard evaluation failed: {}",
            self.source
        )
    }
}

impl StdError for SemanticShapeGuardEvaluation {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(&self.source)
    }
}

#[derive(Debug)]
struct SemanticShapeGuardViolation {
    relation: ProgramShapeRelation,
    lhs: usize,
    rhs: usize,
}

impl fmt::Display for SemanticShapeGuardViolation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "semantic shape guard {:?} failed: {} vs {}",
            self.relation, self.lhs, self.rhs
        )
    }
}

impl StdError for SemanticShapeGuardViolation {}

fn is_deterministic_prepare_error(error: &PrepareError) -> bool {
    matches!(
        error,
        PrepareError::Unsupported { .. }
            | PrepareError::DeterminismUnsupported { .. }
            | PrepareError::ProviderContract { .. }
    )
}

fn missing_shared_root_error() -> Arc<PrepareError> {
    Arc::new(PrepareError::Engine {
        source: Arc::new(MissingSharedRoot),
    })
}

#[derive(Debug)]
struct MissingSharedRoot;

impl fmt::Display for MissingSharedRoot {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("prepared redirect did not retain its prepared root")
    }
}

impl StdError for MissingSharedRoot {}

fn compact_digest_half(prefix: u64, key: &PreparedEntryKey) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write_u64(prefix);
    hasher.write_u128(key.root.identity().root_digest);
    key.specialization.hash(&mut hasher);
    hasher.finish()
}

/// The identity digest stored on a freshly built root identity.
///
/// The two halves use the prefixes of the prepared-plan key halves but hash only
/// the identity, so a key digest is one `write_u128` plus its requirements and
/// specialization instead of the whole identity.
fn root_identity_digest(identity: &PreparedRootIdentity) -> u128 {
    let half = |prefix: u64| {
        let mut hasher = DefaultHasher::new();
        hasher.write_u64(prefix);
        hash_root_identity_for_digest(identity, &mut hasher);
        hasher.finish()
    };
    (u128::from(half(0x5034_4b31)) << 64) | u128::from(half(0x5034_4b32))
}

fn hash_root_identity_for_digest(identity: &PreparedRootIdentity, state: &mut impl Hasher) {
    identity.semantic_fingerprint.hash(state);
    identity.runtime_id.hash(state);
    identity.epoch.hash(state);
    identity.resolved_placement.hash(state);
    identity.engine_id.hash(state);
    identity.registration_identity.hash(state);
    identity.context_identity.hash(state);
    identity.hardware_class.hash(state);
    identity.compiler_options.hash(state);
    identity.resolved_planning.hash(state);
    identity.prepare_options.hash(state);
    identity.operation_bindings.hash(state);
    identity.operation_placements.hash(state);
    identity.input_endpoints.hash(state);
    for extension in &identity.extension_planning {
        extension.module_id.hash(state);
        extension.family_id.hash(state);
        extension.engine_id.hash(state);
        extension.payload_fingerprint.hash(state);
    }
}

fn root_identity_exact_eq(left: &PreparedRootIdentity, right: &PreparedRootIdentity) -> bool {
    left.semantic_fingerprint == right.semantic_fingerprint
        && left.runtime_id == right.runtime_id
        && left.epoch == right.epoch
        && left.resolved_placement == right.resolved_placement
        && left.engine_id == right.engine_id
        && left.registration_identity == right.registration_identity
        && left.context_identity == right.context_identity
        && left.hardware_class == right.hardware_class
        && left.compiler_options == right.compiler_options
        && left.resolved_planning == right.resolved_planning
        && left.prepare_options == right.prepare_options
        && left.operation_bindings == right.operation_bindings
        && left.operation_placements == right.operation_placements
        && left.input_endpoints == right.input_endpoints
        && left.semantic.semantic_eq(&right.semantic)
        && extension_planning_exact_eq(&left.extension_planning, &right.extension_planning)
}

fn extension_planning_exact_eq(
    left: &[ExtensionPlanningIdentity],
    right: &[ExtensionPlanningIdentity],
) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.module_id == right.module_id
                && left.family_id == right.family_id
                && left.engine_id == right.engine_id
                && left.payload_fingerprint == right.payload_fingerprint
                && left.config.payload_eq(right.config.as_ref())
        })
}

fn extension_config_payload_fingerprint(config: &dyn ExtensionPlanningConfig) -> u64 {
    let mut hasher = DefaultHasher::new();
    config.payload_hash(&mut DynHasherProxy::new(&mut hasher));
    hasher.finish()
}

struct DynHasherProxy<'a, H: Hasher + ?Sized> {
    inner: &'a mut H,
}

impl<'a, H: Hasher + ?Sized> DynHasherProxy<'a, H> {
    fn new(inner: &'a mut H) -> Self {
        Self { inner }
    }
}

impl<H: Hasher + ?Sized> Hasher for DynHasherProxy<'_, H> {
    fn finish(&self) -> u64 {
        self.inner.finish()
    }

    fn write(&mut self, bytes: &[u8]) {
        self.inner.write(bytes);
    }
}

fn prepared_root_identity_key_retained_bytes(identity: &PreparedRootIdentity) -> Option<usize> {
    checked_sum([
        size_of::<PreparedRootIdentity>(),
        identity
            .operation_bindings
            .len()
            .checked_mul(size_of::<PreparedOperationBinding>())?,
        identity
            .operation_placements
            .len()
            .checked_mul(size_of::<ResolvedProgramPlacement>())?,
        identity
            .input_endpoints
            .len()
            .checked_mul(size_of::<ResolvedTransferEndpoint>())?,
        identity
            .extension_planning
            .len()
            .checked_mul(size_of::<ExtensionPlanningIdentity>())?,
    ])
}

fn prepared_program_root_retained_bytes(
    identity: &PreparedRootIdentity,
    semantic: &SemanticProgram,
    staging: &ExecProgram,
    schedule: &ScheduledGraph,
    regions: &[crate::runtime::machinery::region::ElementwiseRegion],
    extension_planning: &[Arc<dyn ExtensionPlanningConfig>],
) -> Option<usize> {
    checked_sum([
        size_of::<PreparedProgramRoot>(),
        prepared_root_identity_key_retained_bytes(identity)?,
        semantic.logical_retained_bytes()?,
        exec_program_retained_bytes(staging)?,
        schedule.retained_bytes()?,
        checked_sum_options(regions.iter().map(|region| region.retained_bytes()))?,
        extension_planning
            .len()
            .checked_mul(size_of::<Arc<dyn ExtensionPlanningConfig>>())?,
        checked_sum_options(
            extension_planning
                .iter()
                .map(|config| Some(config.retained_bytes())),
        )?,
    ])
}

fn specialization_requirements_retained_bytes(
    requirements: &SpecializationRequirements,
) -> Option<usize> {
    checked_sum([
        size_of::<SpecializationRequirements>(),
        requirements
            .inputs()
            .len()
            .checked_mul(size_of::<InputSpecializationRequirements>())?,
        checked_sum_options(
            requirements
                .inputs()
                .iter()
                .map(input_requirements_retained_bytes),
        )?,
    ])
}

fn input_requirements_retained_bytes(
    requirements: &InputSpecializationRequirements,
) -> Option<usize> {
    vec_bytes::<u32>(requirements.concrete_dimensions().len())
}

pub(crate) fn specialization_projection_retained_bytes(
    projection: &SpecializationProjection,
) -> Option<usize> {
    checked_sum([
        size_of::<SpecializationProjection>(),
        // The struct size is already part of the projection's own size.
        specialization_requirements_retained_bytes(projection.requirements())?
            .checked_sub(size_of::<SpecializationRequirements>())?,
        projection
            .inputs()
            .len()
            .checked_mul(size_of::<crate::runtime::InputSpecializationProjection>())?,
        checked_sum_options(
            projection
                .inputs()
                .iter()
                .map(input_projection_retained_bytes),
        )?,
    ])
}

fn input_projection_retained_bytes(
    projection: &crate::runtime::InputSpecializationProjection,
) -> Option<usize> {
    checked_sum([
        projection
            .concrete_dimensions()
            .len()
            .checked_mul(size_of::<(u32, usize)>())?,
        match projection.layout() {
            Some(LayoutProjection::ExactStrides(strides)) if strides.is_heap() => {
                strides.len().checked_mul(size_of::<isize>())?
            }
            _ => 0,
        },
    ])
}

/// Requirements that are polymorphic except for the input dimensions the root
/// bakes into its program (#2884): a symbolic `BroadcastInDim` resolved at
/// prepare time is valid only for inputs of those extents, so the entry must
/// not be shared with other extents.
fn baked_shape_requirements(
    staging: &ExecProgram,
    input_count: usize,
) -> PreparedProgramResult<SpecializationRequirements> {
    let axes = crate::compiler::symbolic_broadcast_input_axes(staging);
    if axes.len() != input_count || axes.iter().all(Vec::is_empty) {
        return Ok(SpecializationRequirements::polymorphic(input_count));
    }
    let inputs = axes
        .into_iter()
        .map(|axes| {
            let mut builder = InputSpecializationRequirements::builder();
            if !axes.is_empty() {
                builder.rank(true).concrete_dimensions(axes);
            }
            builder.build()
        })
        .collect::<Result<Vec<_>, _>>()
        // Rank is required and the axes are unique, so `build` cannot fail.
        .map_err(|_| accounting_prepare_error())?;
    Ok(SpecializationRequirements::new(inputs))
}

/// Rank and every extent of every input: what a plan that owns prepared
/// sub-programs depends on.
///
/// This is coarser than needed, because a callee may use only some extents
/// (`docs/design/subprograms.md`).
fn exact_shape_requirements(
    signature: &InputSignature,
) -> PreparedProgramResult<SpecializationRequirements> {
    let inputs = signature
        .entries()
        .iter()
        .map(|entry| {
            let mut builder = InputSpecializationRequirements::builder();
            builder
                .rank(true)
                .concrete_dimensions((0..entry.shape().len() as u32).collect::<Vec<_>>());
            builder.build()
        })
        .collect::<Result<Vec<_>, _>>()
        // Rank is required and the axes are unique, so `build` cannot fail.
        .map_err(|_| accounting_prepare_error())?;
    Ok(SpecializationRequirements::new(inputs))
}

fn specialization_retry_bound(
    requirements: &SpecializationRequirements,
    signature: &InputSignature,
) -> PreparedProgramResult<usize> {
    requirements
        .inputs()
        .iter()
        .zip(signature.entries())
        .try_fold(0usize, |total, (requirements, entry)| {
            let input =
                input_retry_bound(requirements, entry.shape().len(), entry.alignment_log2())?;
            total.checked_add(input)
        })
        .ok_or_else(accounting_prepare_error)
}

fn input_retry_bound(
    requirements: &InputSpecializationRequirements,
    rank: usize,
    alignment_log2: Option<u8>,
) -> Option<usize> {
    checked_sum([
        usize::from(!requirements.specializes_dtype()),
        usize::from(!requirements.specializes_rank()),
        rank.checked_sub(requirements.concrete_dimensions().len())?,
        placement_retry_edges(requirements.placement()),
        layout_retry_edges(requirements.layout()),
        alignment_retry_edges(requirements.alignment_log2(), alignment_log2)?,
    ])
}

fn placement_retry_edges(value: PlacementSpecialization) -> usize {
    match value {
        PlacementSpecialization::None => 2,
        PlacementSpecialization::StorageClass => 1,
        PlacementSpecialization::Device => 0,
    }
}

fn layout_retry_edges(value: crate::runtime::LayoutSpecialization) -> usize {
    match value {
        crate::runtime::LayoutSpecialization::None => 2,
        crate::runtime::LayoutSpecialization::Class => 1,
        crate::runtime::LayoutSpecialization::ExactStrides => 0,
    }
}

fn alignment_retry_edges(required: Option<u8>, actual: Option<u8>) -> Option<usize> {
    match (required, actual) {
        (None, None) => Some(0),
        (None, Some(_)) => Some(usize::BITS as usize),
        (Some(required), Some(actual)) => {
            let actual = usize::from(actual);
            let required = usize::from(required.min(actual as u8));
            (usize::BITS as usize - 1).checked_sub(required)
        }
        (Some(_), None) => Some(0),
    }
}

fn accounting_prepare_error() -> Arc<PrepareError> {
    Arc::new(PrepareError::Engine {
        source: Arc::new(PreparationAccountingOverflow),
    })
}

#[derive(Debug)]
struct PreparationAccountingOverflow;

impl fmt::Display for PreparationAccountingOverflow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("prepared-program retained-byte accounting overflow")
    }
}

impl StdError for PreparationAccountingOverflow {}

fn runtime_cache_error_from_snapshot(
    source: RuntimeStateError,
) -> crate::runtime::RuntimeCacheError {
    crate::runtime::RuntimeCacheError::Aggregate {
        runtime: Some(source),
        owners: Box::new([]),
    }
}

pub(crate) fn cache_stats(
    runtime: &RuntimeCore,
    caches: &RuntimeCacheSet<PreparedEntryKey, PreparedProgram>,
) -> Result<crate::runtime::RuntimeCacheStats, crate::runtime::RuntimeCacheError> {
    let snapshot = runtime
        .snapshot()
        .map_err(runtime_cache_error_from_snapshot)?;
    caches.cache_stats(snapshot.cache_owners_for_runtime())
}

pub(crate) fn clear_caches(
    runtime: &RuntimeCore,
    caches: &RuntimeCacheSet<PreparedEntryKey, PreparedProgram>,
) -> Result<(), crate::runtime::RuntimeCacheError> {
    let snapshot = runtime
        .snapshot()
        .map_err(runtime_cache_error_from_snapshot)?;
    caches.clear_caches(snapshot.cache_owners_for_runtime())
}
