//! Runtime-owned compiled-graph execution boundary.
//!
//! [`crate::Runtime::prepare`] turns a compiled graph into a [`Prepared`]
//! program for a set of engine targets, and [`crate::Runtime::run`] runs it on
//! the engines the caller passes in. The runtime holds no engine and no
//! execution state between calls.

use num_complex::{Complex32, Complex64};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::error::Error as StdError;
use std::fmt;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, OnceLock};

use tenferro_ops::shape_extent::ShapeExtent;
use tenferro_tensor::{DType, Engine, Tensor, TensorRead};
use tinyvec::TinyVec;

use crate::error::ErrorPhase;
use crate::exec::{ExecInstruction, ExecProgram, ExecSlot};
use crate::extension_cache::ExtensionCacheStore;
use crate::graph::CompiledGraph;
use crate::runtime::machinery::cache::RuntimeCacheSet;
use crate::runtime::machinery::engine::ensure_engine_usable;
use crate::runtime::machinery::light::{LightEntryKind, LightProgram};
use crate::runtime::machinery::preparation::{PreparedEntryKey, PreparedProgram};
use crate::runtime::machinery::prepared_extension::{self, ExtensionExecutionDispatch};
use crate::runtime::machinery::schedule::{
    EventDependency, ExecutionLocation, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
    ScheduledTransfer, UnsupportedScheduledNodeError,
};
use crate::runtime::machinery::snapshot::RuntimeCore;
use crate::runtime::{
    EngineId, EngineTarget, EventDomainDriver, EventDomainError, EventDomainOperation,
    EventDomainRun, EventToken, ExecutionEngine, InputSignature, Output, PrepareError,
    PrepareOptions, PreparedOperationPlan, ProgramPlacementConstraint, TransferError,
    TransferProviderContractError, TransferRequest,
};
use crate::{Error, Result};

// `TensorRead` has no `Default`, so `tinyvec::Array` cannot hold it inline.
// The list is owned only when the run has to resolve retained inputs: a caller
// that passes one read per program input is validated in place and not copied
// (#2791), and a partial list is moved, not copied, into the execution slots
// (`RunSlots::initialize` maps it to `ExecSlot::Read` without collecting).
type RuntimeInputReads<'a> = Vec<TensorRead<'a>>;
type RuntimeInputShapes<'a> = TinyVec<[&'a [usize]; 8]>;
type RuntimeShapeScratch = TinyVec<[usize; 8]>;

/// A compiled graph prepared for a set of engine targets.
///
/// A prepared program holds the execution plan and the requirements each
/// target slot puts on its engine; it holds no engine, stream or event state,
/// so any engines that report the same targets can run it, and several callers
/// can run it at the same time on their own engines. It is tied to the runtime
/// epoch that created it and becomes stale after runtime reconfiguration.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::Prepared;
///
/// fn target_count(prepared: &Prepared) -> usize {
///     prepared.targets().len()
/// }
/// ```
#[derive(Clone)]
pub struct Prepared {
    runtime_id: crate::runtime::RuntimeId,
    epoch: crate::runtime::RuntimeEpoch,
    program: CompiledGraph,
    prepared: Arc<crate::runtime::machinery::preparation::PreparedProgram>,
    /// Whether this handle's preparation ran the metadata check on the graph's
    /// *retained* inputs, i.e. on the values an empty-input run would reuse.
    ///
    /// Preparation that replaced every input validated the replacements only,
    /// so its prepared handle must re-check the defaults at execution time.
    defaults_validated: bool,
    /// The engine targets, in slot order, that a run must bind.
    targets: Arc<[EngineTarget]>,
    /// The input signature this handle was prepared for.
    ///
    /// A run whose inputs produce the same signature is exactly the run the
    /// preparation validated: the projection, the arity, and the shape guards
    /// all passed on this signature then, so re-deriving and re-comparing the
    /// specialization per run is redundant (#2186).
    signature: Arc<crate::runtime::InputSignature>,
    /// Pre-validated light program built lazily on the first eligible
    /// [`crate::Runtime::run_direct`] call (#2874 stage 3). Shared across clones
    /// of this `Prepared` handle so memo and local-prepared entries share one build.
    light: Arc<OnceLock<Option<LightProgram>>>,
}

impl fmt::Debug for Prepared {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Prepared")
            .field("runtime_id", &self.runtime_id)
            .field("epoch", &self.epoch)
            .field("targets", &self.targets)
            .finish_non_exhaustive()
    }
}

impl Prepared {
    /// The engine targets this program was prepared for, in slot order.
    ///
    /// [`crate::Runtime::run`] binds slot `i` to the `i`-th engine it receives.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::Prepared;
    ///
    /// fn first_engine(prepared: &Prepared) -> Option<&str> {
    ///     prepared.targets().first().map(|target| target.engine_id().as_str())
    /// }
    /// ```
    #[must_use]
    pub fn targets(&self) -> &[EngineTarget] {
        &self.targets
    }

    /// Logical bytes this handle keeps alive: the prepared program with its
    /// operations, shared root (including its semantic program) and its one
    /// specialization projection, the cloned compiled-graph input keys (plus
    /// the handle's own semantic program when preparation hit the cache via a
    /// distinct, structurally equal graph), the input signature, the engine
    /// targets, and any lazily built light program (kernel metadata, plan
    /// shells, and engine-reported plan heap bytes; opaque third-party inner
    /// allocations not reported by the engine are excluded).
    ///
    /// Each distinct allocation is counted once. A cache that stores prepared
    /// handles charges this value against its byte limit. The count saturates
    /// at [`usize::MAX`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::Prepared;
    ///
    /// fn fits(prepared: &Prepared, budget: usize) -> bool {
    ///     prepared.retained_bytes() <= budget
    /// }
    /// ```
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        // When preparation hits the runtime cache by structural equality from a
        // distinct `CompiledGraph`, this handle keeps both the cached root's
        // `SemanticProgram` and `self.program`'s `SemanticProgram` alive.
        let extra_semantic_bytes = if std::ptr::eq(
            self.program.program(),
            self.prepared.root().semantic().as_ref(),
        ) {
            0
        } else {
            self.program
                .program()
                .logical_retained_bytes()
                .unwrap_or(usize::MAX)
        };
        std::mem::size_of::<Self>()
            .saturating_add(std::mem::size_of_val(self.program.input_keys()))
            .saturating_add(extra_semantic_bytes)
            .saturating_add(self.prepared.logical_retained_bytes().unwrap_or(usize::MAX))
            .saturating_add(std::mem::size_of::<crate::runtime::InputSignature>())
            .saturating_add(
                self.signature
                    .logical_retained_bytes()
                    .unwrap_or(usize::MAX),
            )
            .saturating_add(std::mem::size_of_val(self.targets.as_ref()))
            .saturating_add(std::mem::size_of::<OnceLock<Option<LightProgram>>>())
            .saturating_add(self.light_program_retained_bytes())
    }

    fn light_program_retained_bytes(&self) -> usize {
        self.light
            .get()
            .and_then(Option::as_ref)
            .map_or(0, |light| {
                light.logical_retained_bytes().unwrap_or(usize::MAX)
            })
    }

    #[cfg(test)]
    pub(crate) fn program_for_test(&self) -> &CompiledGraph {
        &self.program
    }

    #[cfg(test)]
    pub(crate) fn prepared_for_test(&self) -> &PreparedProgram {
        &self.prepared
    }

    #[cfg(test)]
    pub(crate) fn signature_for_test(&self) -> &crate::runtime::InputSignature {
        &self.signature
    }

    /// How executions must treat this handle's retained inputs.
    ///
    /// Skipping the check is sound only when preparation itself ran it on those
    /// values; preparation with a complete replacement input list did not.
    fn bound_input_check(&self) -> BoundInputCheck {
        if self.defaults_validated {
            BoundInputCheck::AlreadyValidatedAtPrepare
        } else {
            BoundInputCheck::Validate
        }
    }

    /// Number of planned elementwise regions and the instructions they cover,
    /// for execution-path parity tests.
    #[doc(hidden)]
    #[must_use]
    pub fn elementwise_region_summary(&self) -> (usize, usize) {
        self.prepared.root().region_summary()
    }

    /// Number of planned elementwise regions executed as one fused command, and
    /// the number that fell back to per-instruction dispatch.
    #[doc(hidden)]
    #[must_use]
    pub fn elementwise_region_execution_counts(&self) -> (usize, usize) {
        self.prepared.root().region_execution_counts()
    }

    /// Number of successful scheduled event-domain submissions observed by this
    /// prepared program's production executor.
    ///
    /// This is runtime submission evidence, rather than a plan-derived census.
    #[doc(hidden)]
    #[must_use]
    pub fn execution_submission_count(&self) -> usize {
        self.prepared.root().execution_submission_count()
    }

    /// Plan-derived command count for the production execution path, for
    /// execution-path tests: scheduled operations that no region covers, plus
    /// one command per planned region.
    ///
    /// This is a plan census, not a runtime submission count.
    #[doc(hidden)]
    #[must_use]
    pub fn execution_command_count(&self) -> usize {
        self.prepared.root().execution_command_count()
    }

    /// Whether a pre-validated light program has been built for this handle
    /// (tenferro-rs#2874 stage 3).
    #[doc(hidden)]
    #[must_use]
    pub fn has_light_program(&self) -> bool {
        self.light.get().is_some_and(Option::is_some)
    }

    /// Whether `inputs` matches the input signature this handle was prepared
    /// for, without allocating (tenferro-rs#2874 stage 3).
    #[doc(hidden)]
    #[must_use]
    pub fn matches_reads(&self, inputs: &[TensorRead<'_>]) -> bool {
        self.signature.matches_reads(inputs)
    }
}

/// Run an extension callback, marking the engine broken if it unwinds.
fn run_extension_callback<R>(
    engine: &mut dyn ExecutionEngine,
    callback: impl FnOnce(&mut dyn ExecutionEngine) -> Result<R>,
) -> Result<R> {
    ensure_engine_usable(engine, "Runtime::run")?;
    match std::panic::catch_unwind(AssertUnwindSafe(|| callback(engine))) {
        Ok(result) => result,
        Err(payload) => {
            engine.mark_broken();
            std::panic::resume_unwind(payload)
        }
    }
}

/// Run one scheduled instruction on `exec`.
///
/// An extension instruction is the only one that borrows the engine's
/// extension caches; it takes the owner fallback when its executor cannot run
/// in the engine's session. Every other instruction executes through the
/// engine's typed operations and never touches the caches, so a program
/// without extension commands lends none (#2226).
fn execute_slot_instruction_on_engine<'input>(
    engine: &mut dyn ExecutionEngine,
    extension_caches: Option<&mut ExtensionCacheStore>,
    operations: &[PreparedOperationPlan],
    instruction_index: usize,
    instruction: &ExecInstruction,
    slots: &mut [Option<ExecSlot<'input>>],
) -> Result<()> {
    if matches!(&instruction.op, crate::exec::ExecOp::Extension(_)) {
        let caches = extension_caches.ok_or_else(|| {
            Error::runtime_state(
                "Runtime::run",
                ErrorPhase::Execution,
                "engine extension caches were not taken before an extension command",
            )
        })?;
        let mut extension_dispatch = ExtensionExecutionDispatch::new(operations, caches);
        if prepared_extension::needs_owner_extension_fallback(
            instruction,
            Some(&extension_dispatch),
        ) {
            // A prepared operation that executes against the concrete engine
            // type instead of the engine operations receives the engine itself.
            let identity = engine.target().context_identity();
            run_extension_callback(engine, |engine| {
                prepared_extension::execute_owner_extension_fallback(
                    engine.as_any_mut(),
                    identity,
                    slots,
                    instruction,
                    Some(&mut extension_dispatch),
                )
            })?;
        } else {
            run_extension_callback(engine, |engine| {
                prepared_extension::execute_extension_instruction_in_session(
                    engine,
                    slots,
                    instruction,
                    &mut extension_dispatch,
                )
            })?;
        }
        crate::exec::reclaim_last_use_inputs_exec(slots, instruction, engine);
        return Ok(());
    }
    if crate::exec::is_host_instruction(instruction) {
        crate::exec::execute_host_instruction_exec(engine, slots, instruction)?;
    } else if crate::exec::is_ffi_instruction(instruction) {
        crate::exec::execute_ffi_instruction_exec(
            engine,
            slots,
            instruction,
            Some(instruction_index),
        )?;
    } else if let Some(view) = crate::exec::execute_backend_view_op(slots, instruction) {
        slots[instruction.output_slots[0]] = Some(view);
    } else {
        crate::exec::execute_backend_op(engine, slots, instruction)?;
    }
    crate::exec::reclaim_last_use_inputs_exec(slots, instruction, engine);
    Ok(())
}

/// Run one planned elementwise region on `exec`.
fn execute_elementwise_fusion_slots_on_engine<'input>(
    exec: &mut dyn Engine,
    input_slots: &[usize],
    instruction_count: usize,
    plan: &tenferro_tensor::backend::ElementwiseFusionPlan,
    slots: &mut [Option<ExecSlot<'input>>],
    output_slots: &[usize],
) -> Result<bool> {
    // The fused entry point takes owned tensors. A borrowed view input is
    // materialized once when the region is long enough to amortize that
    // copy; otherwise the per-instruction path, which resolves views itself,
    // stays in charge.
    let mut views: Vec<usize> = Vec::new();
    for &slot in input_slots {
        let value = slots
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| crate::Error::from(tenferro_tensor::Error::MissingValue { slot }))?;
        if value.as_tensor("elementwise_region").is_err() {
            views.push(slot);
        }
    }
    if !views.is_empty() {
        if instruction_count < crate::runtime::machinery::region::VIEW_COPY_MIN_INSTRUCTIONS {
            return Ok(false);
        }
        for &slot in &views {
            let tensor = {
                let read = slots[slot].as_ref().map(ExecSlot::as_read).ok_or_else(|| {
                    crate::Error::from(tenferro_tensor::Error::MissingValue { slot })
                })?;
                exec.to_contiguous_read(read)?
            };
            slots[slot] = Some(ExecSlot::Owned(tensor));
        }
    }

    let mut inputs: Vec<&Tensor> = Vec::with_capacity(input_slots.len());
    for &slot in input_slots {
        let value = slots
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| crate::Error::from(tenferro_tensor::Error::MissingValue { slot }))?;
        inputs.push(value.as_tensor("elementwise_region")?);
    }

    if !crate::segment::plan_matches_input_dtypes(plan, &inputs) {
        return Ok(false);
    }

    let outputs = exec.execute_elementwise_fusion(&inputs, plan)?;
    let Some(outputs) = outputs else {
        return Ok(false);
    };
    if outputs.len() != output_slots.len() {
        return Err(crate::Error::Internal(format!(
            "fused elementwise region produced {} outputs for {} slots",
            outputs.len(),
            output_slots.len()
        )));
    }
    for (&slot, tensor) in output_slots.iter().zip(outputs) {
        slots[slot] = Some(ExecSlot::Owned(tensor));
    }
    Ok(true)
}

/// Prepare `program` for the engines described by `targets`.
pub(in crate::runtime) fn prepare(
    runtime: &RuntimeCore,
    caches: &RuntimeCacheSet<PreparedEntryKey, PreparedProgram>,
    program: &CompiledGraph,
    inputs: &[TensorRead<'_>],
    targets: &[EngineTarget],
) -> Result<Prepared> {
    const CALLER: &str = "Runtime::prepare";
    crate::prepare_counters::count_runtime_prepare();
    if targets.is_empty() {
        return Err(Error::invalid_argument(
            CALLER,
            ErrorPhase::Execution,
            "targets",
            "prepare needs at least one engine target",
        ));
    }
    let snapshot = runtime
        .snapshot()
        .map_err(|source| Error::runtime_state_source(CALLER, ErrorPhase::Execution, source))?;
    let mut engine_ids = Vec::with_capacity(targets.len());
    for (index, target) in targets.iter().enumerate() {
        if targets[..index]
            .iter()
            .any(|earlier| earlier.engine_id() == target.engine_id())
        {
            return Err(Error::invalid_argument(
                CALLER,
                ErrorPhase::Execution,
                "targets",
                format!(
                    "engine {:?} is named by more than one target",
                    target.engine_id().as_str()
                ),
            ));
        }
        let view = snapshot.engine(target.engine_id()).ok_or_else(|| {
            Error::runtime_state(
                CALLER,
                ErrorPhase::Execution,
                format!(
                    "no engine {:?} is registered with this runtime",
                    target.engine_id().as_str()
                ),
            )
        })?;
        if view.context_identity() != target.context_identity() {
            return Err(Error::runtime_state(
                CALLER,
                ErrorPhase::Execution,
                format!(
                    "engine {:?} is registered for context {:?}, but the target reports {:?}",
                    target.engine_id().as_str(),
                    view.context_identity(),
                    target.context_identity()
                ),
            ));
        }
        engine_ids.push(target.engine_id().clone());
    }
    let defaults_validated = retained_inputs_validated(program, inputs.len());
    let inputs = resolve_input_reads(program, inputs, BoundInputCheck::Validate)?;
    let signature = input_signature_reads(&inputs)?;
    // An extension whose output extent was symbolic at compile time is re-inferred
    // against the concrete signature here, so its own typed validation surfaces at
    // preparation instead of at execution (#2434).
    crate::runtime::machinery::preparation::validate_resolved_extension_extents(
        program.frozen(),
        &signature,
    )?;
    let placement = ProgramPlacementConstraint::new(engine_ids, None)
        .map_err(|source| Error::runtime_state_source(CALLER, ErrorPhase::Execution, source))?;
    let options = PrepareOptions::new().with_placement(placement);
    let prepared = crate::runtime::machinery::preparation::prepare_compiled_for(
        runtime, caches, program, &signature, &options,
    )
    .map_err(prepare_error)?;
    validate_prepared_epoch(runtime, prepared.root().epoch(), CALLER)?;
    Ok(Prepared {
        runtime_id: runtime.id(),
        epoch: prepared.root().epoch(),
        program: program.clone(),
        prepared,
        defaults_validated,
        targets: targets.into(),
        signature: Arc::new(signature),
        light: Arc::new(OnceLock::new()),
    })
}

/// Whether resolving `input_count` inputs makes [`resolve_input_reads`] check
/// the graph's retained inputs.
///
/// Empty inputs resolve to the retained values, and a partial list still
/// resolves every bound input, so both validate them. A list that covers every
/// input replaces all of them, which leaves the retained values unchecked.
fn retained_inputs_validated(program: &CompiledGraph, input_count: usize) -> bool {
    let expected = program.program().inputs().len();
    input_count != expected || expected == 0
}

/// Run `prepared` on the engines the caller passes in.
pub(in crate::runtime) fn run<'a>(
    runtime: &RuntimeCore,
    engines: &mut [&mut dyn ExecutionEngine],
    prepared: &'a Prepared,
    inputs: &[TensorRead<'a>],
) -> Result<Vec<Output<'a>>> {
    const CALLER: &str = "Runtime::run";
    crate::prepare_counters::count_runtime_run();
    validate_prepared_runtime(runtime, prepared, CALLER)?;
    let mut engines = EngineSet::bind(engines, &prepared.targets, CALLER)?;
    let inputs = resolve_input_reads(&prepared.program, inputs, prepared.bound_input_check())?;
    // The allocation-free comparison settles the common case; the full signature
    // is built only on a mismatch, for the slow path's typed error (#2791).
    if !prepared.signature.matches_reads(&inputs) {
        let signature = input_signature_reads(&inputs)?;
        if *prepared.signature != signature {
            crate::runtime::machinery::preparation::validate_execution_signature(
                prepared.prepared.as_ref(),
                prepared.program.frozen(),
                &signature,
            )
            .map_err(prepare_error)?;
        }
    }
    let root = prepared.prepared.root();
    engines.take_caches(root.needs_extension_caches());
    let result = execute_scheduled(root, prepared.prepared.operations(), &inputs, &mut engines);
    engines.restore_caches();
    result
}

/// Run `prepared` on one engine for a caller whose cache already proved the
/// runtime, epoch, target and input signature (#2796).
///
/// Falls back to [`run`], and so to every full check and its typed error, unless
/// `prepared` belongs to this runtime and epoch, has exactly one target, and
/// `inputs` covers every program input. A debug build also checks the input
/// signature and falls back on a mismatch; a release build trusts the caller on
/// the signature and on the engine's output residency. The engine target is
/// checked in every build.
pub(in crate::runtime) fn run_cached<'a>(
    runtime: &RuntimeCore,
    engine: &mut dyn ExecutionEngine,
    prepared: &'a Prepared,
    inputs: &[TensorRead<'a>],
) -> Result<Vec<Output<'a>>> {
    let in_scope = runtime.id() == prepared.runtime_id
        && matches!(runtime.epoch(), Ok(epoch) if epoch == prepared.epoch)
        && prepared.targets.len() == 1
        && inputs.len() == prepared.program.program().inputs().len()
        && !inputs.is_empty();
    // The target is one comparison, so it is checked in every build; only the
    // input signature is trusted in release.
    let verified = in_scope
        && engine.target() == prepared.targets[0]
        && (!cfg!(debug_assertions) || prepared.signature.matches_reads(inputs));
    if !(in_scope && verified) {
        return run(runtime, &mut [engine], prepared, inputs);
    }
    let mut engines = [engine];
    let mut engines = EngineSet {
        engines: &mut engines,
        targets: &prepared.targets,
        caches: Vec::new(),
        lease: None,
        trust_outputs: !cfg!(debug_assertions),
    };
    let root = prepared.prepared.root();
    engines.take_caches(root.needs_extension_caches());
    let result = execute_scheduled(root, prepared.prepared.operations(), inputs, &mut engines);
    engines.restore_caches();
    result
}

/// Run `prepared` like [`run_cached`], and without the event-domain envelope
/// when the engine completes launches inline and the schedule is flat and
/// single-domain (#2874 stage 2–3). Anything else takes [`run_cached`].
pub(in crate::runtime) fn run_direct<'a>(
    runtime: &RuntimeCore,
    engine: &mut dyn ExecutionEngine,
    prepared: &'a Prepared,
    inputs: &[TensorRead<'a>],
) -> Result<Vec<Output<'a>>> {
    run_direct_with_light_policy(runtime, engine, prepared, inputs, true)
}

/// [`run_direct`] without building or using a light record, for three-way
/// bitwise differential tests (#2874 stage 3).
pub(in crate::runtime) fn run_direct_without_light<'a>(
    runtime: &RuntimeCore,
    engine: &mut dyn ExecutionEngine,
    prepared: &'a Prepared,
    inputs: &[TensorRead<'a>],
) -> Result<Vec<Output<'a>>> {
    run_direct_with_light_policy(runtime, engine, prepared, inputs, false)
}

fn run_direct_with_light_policy<'a>(
    runtime: &RuntimeCore,
    engine: &mut dyn ExecutionEngine,
    prepared: &'a Prepared,
    inputs: &[TensorRead<'a>],
    allow_light: bool,
) -> Result<Vec<Output<'a>>> {
    let root = prepared.prepared.root();
    let eligible = engine.completes_launches_inline()
        && root.runs_flat_single_domain()
        && runtime.id() == prepared.runtime_id
        && matches!(runtime.epoch(), Ok(epoch) if epoch == prepared.epoch)
        && prepared.targets.len() == 1
        && engine.target() == prepared.targets[0]
        && inputs.len() == prepared.program.program().inputs().len()
        && !inputs.is_empty()
        && (!cfg!(debug_assertions) || prepared.signature.matches_reads(inputs));
    if !eligible {
        crate::prepare_counters::count_cached_run();
        return run_cached(runtime, engine, prepared, inputs);
    }
    crate::prepare_counters::count_direct_run();
    if allow_light {
        let light = prepared
            .light
            .get_or_init(|| LightProgram::build(root, &prepared.signature, &mut *engine));
        if let Some(light) = light {
            let mut engines = [engine];
            let mut engines = EngineSet {
                engines: &mut engines,
                targets: &prepared.targets,
                caches: Vec::new(),
                lease: None,
                trust_outputs: !cfg!(debug_assertions),
            };
            // Light programs contain no extension commands (`LightProgram::build` rejects them).
            return execute_light(
                root,
                light,
                prepared.prepared.operations(),
                inputs,
                &mut engines,
            );
        }
    }
    let mut engines = [engine];
    let mut engines = EngineSet {
        engines: &mut engines,
        targets: &prepared.targets,
        caches: Vec::new(),
        lease: None,
        trust_outputs: !cfg!(debug_assertions),
    };
    engines.take_caches(root.needs_extension_caches());
    let result =
        execute_scheduled_direct(root, prepared.prepared.operations(), inputs, &mut engines);
    engines.restore_caches();
    result
}

fn validate_prepared_runtime(
    runtime: &RuntimeCore,
    prepared: &Prepared,
    caller: &'static str,
) -> Result<()> {
    if runtime.id() != prepared.runtime_id {
        return Err(Error::runtime_state(
            caller,
            ErrorPhase::Execution,
            "prepared program belongs to a different runtime",
        ));
    }
    validate_prepared_epoch(runtime, prepared.epoch, caller)
}

pub(super) fn validate_prepared_epoch(
    runtime: &RuntimeCore,
    prepared_epoch: crate::runtime::RuntimeEpoch,
    caller: &'static str,
) -> Result<()> {
    let epoch = runtime
        .epoch()
        .map_err(|source| Error::runtime_state_source(caller, ErrorPhase::Execution, source))?;
    if epoch != prepared_epoch {
        return Err(Error::runtime_state(
            caller,
            ErrorPhase::Execution,
            format!(
                "prepared epoch {:?} does not match current epoch {:?}",
                prepared_epoch, epoch
            ),
        ));
    }
    Ok(())
}

/// The engines of one run, bound to the prepared targets.
///
/// Slot `i` of the prepared program runs on `engines[i]`; [`Self::bind`]
/// checks once, before any launch, that every engine reports the target it is
/// bound to. Extension caches are moved out of the engines for the duration of
/// the run so an instruction can borrow an engine and its caches together.
struct EngineSet<'e, 'r> {
    engines: &'e mut [&'r mut dyn ExecutionEngine],
    targets: &'e [EngineTarget],
    caches: Vec<ExtensionCacheStore>,
    /// The store of the enclosing run, for a sub-program run from inside an
    /// extension command: the engine's own store is already lent out.
    lease: Option<&'e mut ExtensionCacheStore>,
    /// Skip the per-instruction output residency check ([`run_cached`] in release).
    trust_outputs: bool,
}

impl<'e, 'r> EngineSet<'e, 'r> {
    fn bind(
        engines: &'e mut [&'r mut dyn ExecutionEngine],
        targets: &'e [EngineTarget],
        caller: &'static str,
    ) -> Result<Self> {
        if engines.len() != targets.len() {
            return Err(Error::invalid_argument(
                caller,
                ErrorPhase::Execution,
                "engines",
                format!(
                    "the program was prepared for {} engines, but {} were passed",
                    targets.len(),
                    engines.len()
                ),
            ));
        }
        for (index, (engine, target)) in engines.iter().zip(targets).enumerate() {
            let actual = engine.target();
            if &actual != target {
                return Err(Error::invalid_argument(
                    caller,
                    ErrorPhase::Execution,
                    "engines",
                    format!(
                        "engine {index} reports target {actual:?}, but the program was prepared for {target:?}"
                    ),
                ));
            }
        }
        Ok(Self {
            engines,
            targets,
            caches: Vec::new(),
            lease: None,
            trust_outputs: false,
        })
    }

    /// Lend every engine's extension caches to this run.
    ///
    /// Only a program with an extension command reads them; a run of any other
    /// program leaves the caches in place and skips the exchange.
    fn take_caches(&mut self, needed: bool) {
        if !needed {
            return;
        }
        if let Some(lease) = self.lease.as_deref_mut() {
            self.caches = vec![std::mem::replace(lease, ExtensionCacheStore::new())];
        } else {
            self.caches = self
                .engines
                .iter_mut()
                .map(|engine| engine.take_extension_caches())
                .collect();
        }
    }

    fn restore_caches(&mut self) {
        if let Some(lease) = self.lease.as_deref_mut() {
            if let Some(caches) = self.caches.pop() {
                *lease = caches;
            }
            return;
        }
        for (engine, caches) in self.engines.iter_mut().zip(self.caches.drain(..)) {
            engine.restore_extension_caches(caches);
        }
    }

    fn index_of(&self, engine_id: &EngineId) -> Result<usize> {
        // A single-target run ([`run_cached`], the per-node AD loops) resolves
        // every command's engine without scanning the target list (#2796).
        if let [target] = self.targets {
            return if target.engine_id() == engine_id {
                Ok(0)
            } else {
                Err(self.unknown_engine(engine_id))
            };
        }
        self.targets
            .iter()
            .position(|target| target.engine_id() == engine_id)
            .ok_or_else(|| self.unknown_engine(engine_id))
    }

    fn unknown_engine(&self, engine_id: &EngineId) -> Error {
        Error::runtime_state(
            "Runtime::run",
            ErrorPhase::Execution,
            format!(
                "the prepared schedule uses engine {:?}, which is not among the run's engines",
                engine_id.as_str()
            ),
        )
    }

    fn engine(&mut self, engine_id: &EngineId) -> Result<&mut dyn ExecutionEngine> {
        let index = self.index_of(engine_id)?;
        Ok(&mut *self.engines[index])
    }

    fn driver(&self, engine_id: &EngineId) -> Result<Arc<dyn EventDomainDriver>> {
        let index = self.index_of(engine_id)?;
        Ok(self.engines[index].event_domain_driver())
    }

    fn execute_slot_instruction<'input>(
        &mut self,
        location: &ExecutionLocation,
        instruction_index: usize,
        instruction: &ExecInstruction,
        operations: &[PreparedOperationPlan],
        slots: &mut [Option<ExecSlot<'input>>],
    ) -> Result<()> {
        let index = self.index_of(location.engine_id())?;
        let engine = &mut *self.engines[index];
        execute_slot_instruction_on_engine(
            engine,
            self.caches.get_mut(index),
            operations,
            instruction_index,
            instruction,
            slots,
        )
    }

    fn execute_elementwise_fusion_slots<'input>(
        &mut self,
        location: &ExecutionLocation,
        input_slots: &[usize],
        instruction_count: usize,
        plan: &tenferro_tensor::backend::ElementwiseFusionPlan,
        slots: &mut [Option<ExecSlot<'input>>],
        output_slots: &[usize],
    ) -> Result<bool> {
        let index = self.index_of(location.engine_id())?;
        execute_elementwise_fusion_slots_on_engine(
            &mut *self.engines[index],
            input_slots,
            instruction_count,
            plan,
            slots,
            output_slots,
        )
    }

    /// Hand every event-domain run to the engine that owns its domain.
    fn retire(&mut self, event_domains: ScheduledEventDomains) -> Result<()> {
        let mut failures = Vec::new();
        for (engine_id, run) in event_domains.into_pending_runs() {
            let result = match self.index_of(&engine_id) {
                Ok(index) => self.engines[index].retire_run(run),
                Err(error) => {
                    drop_event_domain_run(run);
                    Err(error)
                }
            };
            if let Err(error) = result {
                failures.push(error);
            }
        }
        let mut failures = failures.into_iter();
        let Some(mut error) = failures.next() else {
            return Ok(());
        };
        for failure in failures {
            error = Error::with_suppressed(error, failure);
        }
        Err(error)
    }
}

impl Drop for EngineSet<'_, '_> {
    fn drop(&mut self) {
        self.restore_caches();
    }
}

fn execute_scheduled<'input>(
    root: &crate::runtime::machinery::preparation::PreparedProgramRoot,
    operations: &[PreparedOperationPlan],
    inputs: &[TensorRead<'input>],
    engines: &mut EngineSet<'_, '_>,
) -> Result<Vec<Output<'input>>> {
    let program = root.staging();
    let schedule = root.schedule();
    // The immutable program was validated when the root was prepared; only
    // the run's own input list is checked here.
    validate_exec_input_count(program, inputs.len())?;
    let mut event_domains = Some(ScheduledEventDomains::new(schedule, engines)?);
    let flat = schedule.flat_location();
    let executed = execute_scheduled_slots_into(
        program,
        schedule,
        flat,
        root.regions(),
        root.node_regions(),
        root.region_counters(),
        operations,
        inputs,
        engines,
        &mut event_domains,
    );
    let Some(event_domains) = event_domains.take() else {
        return executed.and_then(|_| {
            Err(Error::runtime_state(
                "Runtime::run",
                ErrorPhase::Execution,
                "scheduled execution consumed its event domains before collecting outputs",
            ))
        });
    };
    let collected = executed
        .and_then(|slots| collect_outputs(program, slots, flat, root.output_duplicates(), engines));
    match collected {
        Ok(outputs) => {
            engines.retire(event_domains)?;
            Ok(outputs)
        }
        Err(primary) => {
            // On failure, nothing the run produced is handed out; retire the
            // run now so its device work cannot outlive the error.
            let mut event_domains = event_domains;
            match event_domains.drain() {
                Ok(()) => Err(primary),
                Err(cleanup) => Err(scheduled_execution_cleanup_error(primary, cleanup)),
            }
        }
    }
}

/// Run a sub-program on the engine and extension store of the extension command
/// that calls it.
///
/// No engine set is built from the caller's engines and no session is opened.
/// The store is moved back when this returns or unwinds.
pub(in crate::runtime) fn execute_nested<'input>(
    engine: &mut dyn ExecutionEngine,
    caches: &mut ExtensionCacheStore,
    root: &crate::runtime::machinery::preparation::PreparedProgramRoot,
    operations: &[PreparedOperationPlan],
    inputs: &[TensorRead<'input>],
) -> Result<Vec<Output<'input>>> {
    const CALLER: &str = "ExtensionExecutionContext::run_subprogram";
    ensure_engine_usable(engine, CALLER)?;
    if !engine.completes_launches_inline() || !root.runs_flat_single_domain() {
        return Err(Error::unsupported(
            CALLER,
            ErrorPhase::Execution,
            "sub-programs need an engine that completes each launch inline",
        ));
    }
    let targets = [engine.target()];
    let mut engines = [engine];
    let mut engines = EngineSet {
        engines: &mut engines,
        targets: &targets,
        caches: Vec::new(),
        lease: Some(caches),
        trust_outputs: false,
    };
    engines.take_caches(root.needs_extension_caches());
    let result = execute_scheduled_direct(root, operations, inputs, &mut engines);
    engines.restore_caches();
    result
}

/// Execute a flat, single-domain schedule with every launch inline.
///
/// The caller proved that the engine completes each launch before it returns
/// (`ExecutionEngine::completes_launches_inline`) and that the schedule is
/// `coalescing_eligible` and flat, so no event-domain run is opened, no
/// completion token exists and nothing is retired.
fn execute_scheduled_direct<'input>(
    root: &crate::runtime::machinery::preparation::PreparedProgramRoot,
    operations: &[PreparedOperationPlan],
    inputs: &[TensorRead<'input>],
    engines: &mut EngineSet<'_, '_>,
) -> Result<Vec<Output<'input>>> {
    let program = root.staging();
    let schedule = root.schedule();
    validate_exec_input_count(program, inputs.len())?;
    let flat = schedule.flat_location();
    let mut no_domains = None;
    let slots = execute_scheduled_slots_into(
        program,
        schedule,
        flat,
        root.regions(),
        root.node_regions(),
        root.region_counters(),
        operations,
        inputs,
        engines,
        &mut no_domains,
    )?;
    collect_outputs(program, slots, flat, root.output_duplicates(), engines)
}

/// Execute a flat, single-domain inline schedule using its pre-validated
/// [`LightProgram`] inside a single engine scope (#2874 stage 3).
fn execute_light<'input>(
    root: &crate::runtime::machinery::preparation::PreparedProgramRoot,
    light: &LightProgram,
    operations: &[PreparedOperationPlan],
    inputs: &[TensorRead<'input>],
    engines: &mut EngineSet<'_, '_>,
) -> Result<Vec<Output<'input>>> {
    let program = root.staging();
    let schedule = root.schedule();
    validate_exec_input_count(program, inputs.len())?;
    let flat = schedule.flat_location().ok_or_else(|| {
        Error::runtime_state(
            "Runtime::run_direct",
            ErrorPhase::Execution,
            "light execution requires a flat single-location schedule",
        )
    })?;
    let regions = root.regions();
    let node_regions = root.node_regions();
    let region_counters = root.region_counters();
    let trust_outputs = engines.trust_outputs;
    let mut slots = RunSlots::new(program.n_slots, true);
    slots.initialize(program, inputs, schedule)?;

    let engine_index = engines.index_of(flat.engine_id())?;
    ensure_engine_usable(engines.engines[engine_index], "Runtime::run_direct")?;
    let engine = &mut *engines.engines[engine_index];
    let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
        for (node_index, node) in schedule.nodes().iter().enumerate() {
            match node {
                ScheduledNode::Operation(operation_node) => {
                    let role = node_regions
                        .get(node_index)
                        .copied()
                        .unwrap_or(crate::runtime::machinery::region::NodeRegion::Command);
                    if let crate::runtime::machinery::region::NodeRegion::Start(region_index) = role
                    {
                        let region = &regions[region_index];
                        slots.stage_region(region, flat)?;
                        // A region reading a borrowed strided view is not offered
                        // to the fused entry: that entry would need a compact copy
                        // of the view written into the slot, and the light kernels
                        // of this region (when the engine declines fusion) and of
                        // later readers of the same slot were validated at prepare
                        // time against the view's strided layout. They read the
                        // view directly instead (#2874 stage 3).
                        let applied = !region_reads_strided_view(region, slots.execution_ref())?
                            && execute_elementwise_fusion_slots_on_engine(
                                engine,
                                &region.input_slots,
                                region.instructions.len(),
                                &region.plan,
                                slots.execution(),
                                &region.output_slots,
                            )?;
                        if applied {
                            region_counters.record_fused();
                            if !trust_outputs {
                                validate_region_outputs(region, flat, slots.execution_ref())?;
                            }
                            slots.publish_region(region, flat)?;
                        } else {
                            region_counters.record_fallback();
                            for (offset, instruction) in region.instructions.iter().enumerate() {
                                let instruction_index = region.instruction_range.start + offset;
                                execute_light_instruction(
                                    engine,
                                    light,
                                    operations,
                                    instruction_index,
                                    instruction,
                                    flat,
                                    &mut slots,
                                    trust_outputs,
                                )?;
                            }
                        }
                        region_counters.record_submission();
                        continue;
                    }
                    if role == crate::runtime::machinery::region::NodeRegion::Covered {
                        continue;
                    }
                    let instruction_index = operation_node.instruction_index();
                    let instruction =
                        program
                            .instructions
                            .get(instruction_index)
                            .ok_or_else(|| {
                                Error::runtime_state(
                                    "Runtime::run_direct",
                                    ErrorPhase::Execution,
                                    format!(
                                        "scheduled operation references instruction {instruction_index}, but the execution program has {} instructions",
                                        program.instructions.len()
                                    ),
                                )
                            })?;
                    execute_light_instruction(
                        engine,
                        light,
                        operations,
                        instruction_index,
                        instruction,
                        flat,
                        &mut slots,
                        trust_outputs,
                    )?;
                    region_counters.record_submission();
                }
                ScheduledNode::Barrier(_) => {
                    region_counters.record_submission();
                }
                ScheduledNode::Transfer(_) => {
                    return Err(Error::runtime_state(
                        "Runtime::run_direct",
                        ErrorPhase::Execution,
                        "a single-location light run must not contain a transfer node".to_string(),
                    ));
                }
                ScheduledNode::Collective(_) => {
                    return Err(Error::runtime_state_source(
                        "Runtime::run_direct",
                        ErrorPhase::Execution,
                        UnsupportedScheduledNodeError {
                            node_index,
                            node_kind: ScheduledNodeKind::Collective,
                        },
                    ));
                }
            }
        }
        Ok(())
    }));
    match run_result {
        Ok(result) => result?,
        Err(payload) => {
            engines.engines[engine_index].mark_broken();
            std::panic::resume_unwind(payload);
        }
    }
    collect_outputs(
        program,
        slots,
        Some(flat),
        root.output_duplicates(),
        engines,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_light_instruction<'input>(
    engine: &mut dyn ExecutionEngine,
    light: &LightProgram,
    operations: &[PreparedOperationPlan],
    instruction_index: usize,
    instruction: &ExecInstruction,
    location: &ExecutionLocation,
    slots: &mut RunSlots<'input>,
    trust_outputs: bool,
) -> Result<()> {
    slots.stage_command(instruction, location)?;
    let ran_light = if let Some(kernel) = light
        .entries
        .get(instruction_index)
        .and_then(Option::as_ref)
    {
        let maybe_tensor = match instruction.input_slots.as_slice() {
            [s0] => {
                let r0 = light_slot_read(slots.execution_ref(), *s0)?;
                (kernel.call)(engine.as_any_mut(), kernel, &[r0])?
            }
            [s0, s1] => {
                let r0 = light_slot_read(slots.execution_ref(), *s0)?;
                let r1 = light_slot_read(slots.execution_ref(), *s1)?;
                (kernel.call)(engine.as_any_mut(), kernel, &[r0, r1])?
            }
            other => {
                let mut reads = Vec::with_capacity(other.len());
                for &s in other {
                    reads.push(light_slot_read(slots.execution_ref(), s)?);
                }
                (kernel.call)(engine.as_any_mut(), kernel, &reads)?
            }
        };
        if let Some(tensor) = maybe_tensor {
            crate::prepare_counters::count_light_kernel();
            slots.execution()[instruction.output_slots[0]] = Some(ExecSlot::Owned(tensor));
            crate::exec::reclaim_last_use_inputs_exec(slots.execution(), instruction, engine);
            true
        } else {
            crate::prepare_counters::count_light_fallback();
            false
        }
    } else {
        if !matches!(
            light.kinds.get(instruction_index),
            Some(LightEntryKind::MetadataView | LightEntryKind::InPlaceReshape)
        ) {
            crate::prepare_counters::count_light_fallback();
        }
        false
    };
    if !ran_light {
        execute_slot_instruction_on_engine(
            engine,
            None,
            operations,
            instruction_index,
            instruction,
            slots.execution(),
        )?;
    }
    if !trust_outputs {
        validate_instruction_outputs(
            instruction_index,
            instruction,
            location,
            slots.execution_ref(),
        )?;
    }
    slots.publish_command(instruction, location)
}

/// Whether an input of `region` is a borrowed view that is not a whole
/// tensor, which the fused entry could only take as a compact copy.
fn region_reads_strided_view(
    region: &crate::runtime::machinery::region::ElementwiseRegion,
    slots: &[Option<ExecSlot<'_>>],
) -> Result<bool> {
    for &slot in &region.input_slots {
        let value = slots
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| crate::Error::from(tenferro_tensor::Error::MissingValue { slot }))?;
        if value.as_tensor("elementwise_region").is_err() {
            return Ok(true);
        }
    }
    Ok(false)
}

#[inline]
fn light_slot_read<'slot, 'input>(
    slots: &'slot [Option<ExecSlot<'input>>],
    slot: usize,
) -> Result<TensorRead<'slot>>
where
    'input: 'slot,
{
    slots
        .get(slot)
        .and_then(Option::as_ref)
        .map(ExecSlot::as_read)
        .ok_or_else(|| crate::Error::from(tenferro_tensor::Error::MissingValue { slot }))
}

/// Turn the run's output slots into [`Output`]s, in program output order.
///
/// A slot that still reads one of the run's inputs (the input itself or a view
/// of it) is returned borrowed, without a copy. Owned results, which are
/// always compact, are returned as they are. A program may name one output slot
/// more than once (`duplicates`, computed at prepare): the first position takes
/// the value, a repeated borrowed read is cloned shallowly, and a repeated
/// owned result is an explicit engine copy on the value's location.
fn collect_outputs<'input>(
    program: &ExecProgram,
    slots: RunSlots<'input>,
    flat: Option<&ExecutionLocation>,
    duplicates: &[Option<usize>],
    engines: &mut EngineSet<'_, '_>,
) -> Result<Vec<Output<'input>>> {
    let RunSlots {
        mut staged,
        mut located,
    } = slots;
    let mut collected: Vec<Output<'input>> = Vec::with_capacity(program.output_slots.len());
    // The location of each collected owned output, for a repeated position's
    // engine copy; the flat run has one location for every value.
    let mut locations: Vec<Option<ExecutionLocation>> = Vec::new();
    for (position, &slot) in program.output_slots.iter().enumerate() {
        if let Some(first) = duplicates.get(position).copied().flatten() {
            let output = match collected.get(first) {
                Some(Output::Borrowed(read)) => Output::Borrowed(read.clone()),
                Some(Output::Owned(tensor)) => {
                    let location = match flat {
                        Some(location) => location,
                        None => locations
                            .get(first)
                            .and_then(Option::as_ref)
                            .ok_or(tenferro_tensor::Error::MissingValue { slot })?,
                    };
                    Output::Owned(duplicate_owned_output(engines, location, tensor)?)
                }
                None => return Err(tenferro_tensor::Error::MissingValue { slot }.into()),
            };
            collected.push(output);
            if flat.is_none() {
                locations.push(None);
            }
            continue;
        }
        let value = match (flat, &mut located) {
            (Some(_), _) => staged
                .get_mut(slot)
                .and_then(Option::take)
                .ok_or(tenferro_tensor::Error::MissingValue { slot })?,
            (None, Some(located)) => {
                let values = located
                    .get_mut(slot)
                    .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
                let value = values
                    .pop()
                    .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
                values.clear();
                locations.push(Some(value.location));
                value.value
            }
            (None, None) => {
                return Err(Error::runtime_state(
                    "Runtime::run",
                    ErrorPhase::Execution,
                    "a multi-location run lost its value lists".to_string(),
                ))
            }
        };
        collected.push(match value {
            ExecSlot::Read(read) => Output::Borrowed(read),
            ExecSlot::Owned(tensor) => Output::Owned(tensor),
        });
    }
    Ok(collected)
}

fn duplicate_owned_output(
    engines: &mut EngineSet<'_, '_>,
    location: &ExecutionLocation,
    tensor: &Tensor,
) -> Result<Tensor> {
    let engine = engines.engine(location.engine_id())?;
    engine
        .to_contiguous_read(TensorRead::from_tensor(tensor))
        .map_err(Error::from)
}

/// One run's value store.
///
/// A run has either one location or several. With one (`flat`) a slot holds at
/// most one value and always at that location, so `staged` is the slot array
/// itself: a command neither stages its inputs nor republishes its results.
/// With several, `located` keeps one value list per slot per location and a
/// command stages its inputs into `staged` and publishes its results back.
struct RunSlots<'input> {
    /// The array commands execute against.
    staged: Vec<Option<ExecSlot<'input>>>,
    /// `Some` exactly when the run visits more than one location.
    located: Option<Vec<Vec<LocatedExecSlot<'input>>>>,
}

impl<'input> RunSlots<'input> {
    fn new(n_slots: usize, flat: bool) -> Self {
        Self {
            staged: Vec::new(),
            located: (!flat).then(|| (0..n_slots).map(|_| Vec::new()).collect()),
        }
    }

    /// Place the run's inputs and check they are readable at their location.
    fn initialize(
        &mut self,
        program: &ExecProgram,
        inputs: &[TensorRead<'input>],
        schedule: &ScheduledGraph,
    ) -> Result<()> {
        crate::exec::initialize_exec_slots_in(
            program,
            inputs.iter().cloned().map(ExecSlot::Read),
            &mut self.staged,
        )?;
        let located_inputs =
            schedule
                .located_inputs(&program.input_slots)
                .map_err(|location_count| {
                    Error::runtime_state(
                        "Runtime::run",
                        ErrorPhase::Execution,
                        format!(
                            "prepared schedule has {location_count} input locations for {} inputs",
                            program.input_slots.len()
                        ),
                    )
                })?;
        for (slot, location) in located_inputs {
            match &mut self.located {
                Some(located) => {
                    let value = self
                        .staged
                        .get_mut(slot)
                        .and_then(Option::take)
                        .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
                    validate_runtime_input_ingress(location, &value.as_read(), slot)?;
                    located[slot].push(LocatedExecSlot {
                        location: location.clone(),
                        value,
                    });
                }
                None => {
                    let value = self
                        .staged
                        .get(slot)
                        .and_then(Option::as_ref)
                        .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
                    validate_runtime_input_ingress(location, &value.as_read(), slot)?;
                }
            }
        }
        Ok(())
    }

    fn execution(&mut self) -> &mut [Option<ExecSlot<'input>>] {
        &mut self.staged
    }

    fn execution_ref(&self) -> &[Option<ExecSlot<'input>>] {
        &self.staged
    }

    /// Move one command's inputs into the execution array.
    fn stage_command(
        &mut self,
        instruction: &ExecInstruction,
        location: &ExecutionLocation,
    ) -> Result<()> {
        match &mut self.located {
            Some(located) => {
                stage_instruction_inputs(instruction, location, located, &mut self.staged)
            }
            None => Ok(()),
        }
    }

    /// Publish one command's results, releasing the inputs it consumed last.
    fn publish_command(
        &mut self,
        instruction: &ExecInstruction,
        location: &ExecutionLocation,
    ) -> Result<()> {
        match &mut self.located {
            Some(located) => {
                retain_instruction_results(instruction, location, located, &mut self.staged)
            }
            None => Ok(()),
        }
    }

    /// Move a region's inputs into the execution array.
    fn stage_region(
        &mut self,
        region: &crate::runtime::machinery::region::ElementwiseRegion,
        location: &ExecutionLocation,
    ) -> Result<()> {
        let Some(located) = &mut self.located else {
            return Ok(());
        };
        for &slot in &region.input_slots {
            stage_slot_input(slot, location, located, &mut self.staged)?;
        }
        Ok(())
    }

    /// Publish a fused region's live-outs, releasing the inputs whose last use
    /// is inside the region.
    fn publish_region(
        &mut self,
        region: &crate::runtime::machinery::region::ElementwiseRegion,
        location: &ExecutionLocation,
    ) -> Result<()> {
        match &mut self.located {
            Some(located) => retain_region_results(region, location, located, &mut self.staged),
            None => {
                for (&slot, &last_use) in
                    region.input_slots.iter().zip(region.input_last_use.iter())
                {
                    if last_use {
                        self.staged[slot] = None;
                    }
                }
                Ok(())
            }
        }
    }

    /// The per-location value lists a transfer node needs.
    fn transfers(&mut self) -> Result<&mut [Vec<LocatedExecSlot<'input>>]> {
        self.located.as_deref_mut().ok_or_else(|| {
            Error::runtime_state(
                "Runtime::run",
                ErrorPhase::Execution,
                "a single-location run must not contain a transfer node".to_string(),
            )
        })
    }
}

/// The location `instruction` executes at, proven equal to its node's.
///
/// A flat schedule proved at prepare that every operation sits at its one
/// location (`ScheduledGraph::flat_location`), so the per-command comparison
/// only runs for a multi-location schedule.
fn command_location<'a>(
    schedule: &'a ScheduledGraph,
    flat: Option<&'a ExecutionLocation>,
    instruction: &ExecInstruction,
    node_location: &ExecutionLocation,
) -> Result<&'a ExecutionLocation> {
    if let Some(location) = flat {
        return Ok(location);
    }
    let location = schedule
        .instruction_location(instruction.semantic_operation_index)
        .map_err(|operation_count| {
            Error::runtime_state(
                "Runtime::run",
                ErrorPhase::Execution,
                format!(
                    "instruction references semantic operation {}, but prepared schedule has {operation_count} operations",
                    instruction
                        .semantic_operation_index
                        .expect("an out-of-range operation index is Some")
                ),
            )
        })?;
    if location != node_location {
        return Err(Error::runtime_state(
            "Runtime::run",
            ErrorPhase::Execution,
            "a prepared command's location does not match its scheduled node".to_string(),
        ));
    }
    Ok(location)
}

#[allow(clippy::too_many_arguments)]
fn execute_scheduled_slots_into<'input>(
    program: &ExecProgram,
    schedule: &ScheduledGraph,
    flat: Option<&ExecutionLocation>,
    regions: &[crate::runtime::machinery::region::ElementwiseRegion],
    node_regions: &[crate::runtime::machinery::region::NodeRegion],
    region_counters: &crate::runtime::machinery::region::RegionExecutionCounters,
    operations: &[PreparedOperationPlan],
    inputs: &[TensorRead<'input>],
    engines: &mut EngineSet<'_, '_>,
    event_domains: &mut Option<ScheduledEventDomains>,
) -> Result<RunSlots<'input>> {
    // `None` is the direct entry (`run_direct`): every launch runs inline.
    let mut domains = event_domains.as_mut();
    let mut slots = RunSlots::new(program.n_slots, flat.is_some());
    // INVARIANT: the immutable schedule was validated during preparation;
    // driver preflight completes before input ingress or any operation launch.
    // A provider panic is caught after this body and drops the event-domain
    // run before this frame's staged tensor storage drops.
    // Planned elementwise regions (`node_regions`, computed at prepare): the
    // start node executes the whole region as one fused command and the
    // covered nodes are skipped.
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| -> Result<RunSlots<'input>> {
        (|| {
            slots.initialize(program, inputs, schedule)?;
            for (node_index, node) in schedule.nodes().iter().enumerate() {
                match node {
                    ScheduledNode::Operation(operation_node) => {
                        let role = node_regions
                            .get(node_index)
                            .copied()
                            .unwrap_or(crate::runtime::machinery::region::NodeRegion::Command);
                        if let crate::runtime::machinery::region::NodeRegion::Start(region_index) =
                            role
                        {
                            let region = &regions[region_index];
                            let first_instruction = program
                                    .instructions
                                    .get(region.instruction_range.start)
                                    .ok_or_else(|| {
                                        Error::runtime_state(
                                            "Runtime::run",
                                            ErrorPhase::Execution,
                                            format!(
                                                "elementwise region references instruction {}, but the execution program has {} instructions",
                                                region.instruction_range.start,
                                                program.instructions.len()
                                            ),
                                        )
                                    })?;
                            let location = command_location(
                                schedule,
                                flat,
                                first_instruction,
                                operation_node.location(),
                            )?;
                            let mut launch = || {
                                slots.stage_region(region, location)?;
                                let applied = engines.execute_elementwise_fusion_slots(
                                    location,
                                    &region.input_slots,
                                    region.instructions.len(),
                                    &region.plan,
                                    slots.execution(),
                                    &region.output_slots,
                                )?;
                                if applied {
                                    region_counters.record_fused();
                                    // Same rule as a single command: a cached
                                    // release run trusts the engine's residency
                                    // (#2796).
                                    if !engines.trust_outputs {
                                        validate_region_outputs(
                                            region,
                                            location,
                                            slots.execution_ref(),
                                        )?;
                                    }
                                    return slots.publish_region(region, location);
                                }
                                // The backend rejected the fusion: execute the
                                // region's instructions one by one.
                                region_counters.record_fallback();
                                for (offset, instruction) in region.instructions.iter().enumerate()
                                {
                                    let instruction_index = region.instruction_range.start + offset;
                                    let member_location = command_location(
                                        schedule,
                                        flat,
                                        instruction,
                                        operation_node.location(),
                                    )?;
                                    slots.stage_command(instruction, member_location)?;
                                    engines.execute_slot_instruction(
                                        member_location,
                                        instruction_index,
                                        instruction,
                                        operations,
                                        slots.execution(),
                                    )?;
                                    if !engines.trust_outputs {
                                        validate_instruction_outputs(
                                            instruction_index,
                                            instruction,
                                            member_location,
                                            slots.execution_ref(),
                                        )?;
                                    }
                                    slots.publish_command(instruction, member_location)?;
                                }
                                Ok(())
                            };
                            submit_launch(domains.as_deref_mut(), node_index, node, &mut launch)?;
                            region_counters.record_submission();
                            // Every covered node's completion resolves to the region's
                            // completion token, which was recorded after the region's
                            // last command.
                            let completion = EventDependency::from_completion(node.completion());
                            if let Some(token) = domains
                                .as_deref()
                                .and_then(|domains| domains.completions.get(&completion).cloned())
                            {
                                for &covered in &region.node_indices {
                                    if covered == node_index {
                                        continue;
                                    }
                                    let covered_completion = schedule.completion_of(covered).ok_or_else(|| {
                                            Error::runtime_state(
                                                "Runtime::run",
                                                ErrorPhase::Execution,
                                                format!(
                                                    "elementwise region references schedule node {covered}, but the schedule has {} nodes",
                                                    schedule.node_count()
                                                ),
                                            )
                                        })?;
                                    if let Some(domains) = domains.as_deref_mut() {
                                        domains.completions.insert(
                                            EventDependency::from_completion(covered_completion),
                                            Arc::clone(&token),
                                        );
                                    }
                                }
                            }
                            continue;
                        }
                        if role == crate::runtime::machinery::region::NodeRegion::Covered {
                            // Executed as part of its region.
                            continue;
                        }
                        let mut launch = || {
                            let instruction_index = operation_node.instruction_index();
                            let instruction = program
                                    .instructions
                                    .get(instruction_index)
                                    .ok_or_else(|| {
                                        Error::runtime_state(
                                            "Runtime::run",
                                            ErrorPhase::Execution,
                                            format!(
                                                "scheduled operation references instruction {instruction_index}, but the execution program has {} instructions",
                                                program.instructions.len()
                                            ),
                                        )
                                    })?;
                            let location = command_location(
                                schedule,
                                flat,
                                instruction,
                                operation_node.location(),
                            )?;
                            slots.stage_command(instruction, location)?;
                            engines.execute_slot_instruction(
                                location,
                                instruction_index,
                                instruction,
                                operations,
                                slots.execution(),
                            )?;
                            if !engines.trust_outputs {
                                validate_instruction_outputs(
                                    instruction_index,
                                    instruction,
                                    location,
                                    slots.execution_ref(),
                                )?;
                            }
                            slots.publish_command(instruction, location)
                        };
                        submit_launch(domains.as_deref_mut(), node_index, node, &mut launch)?;
                        region_counters.record_submission();
                    }
                    ScheduledNode::Transfer(transfer) => {
                        let mut launch =
                            || execute_scheduled_transfer(transfer, slots.transfers()?);
                        submit_launch(domains.as_deref_mut(), node_index, node, &mut launch)?;
                        region_counters.record_submission();
                    }
                    ScheduledNode::Collective(_) => {
                        return Err(Error::runtime_state_source(
                            "Runtime::run",
                            ErrorPhase::Execution,
                            UnsupportedScheduledNodeError {
                                node_index,
                                node_kind: ScheduledNodeKind::Collective,
                            },
                        ));
                    }
                    ScheduledNode::Barrier(_) => {
                        let mut launch = || Ok(());
                        submit_launch(domains.as_deref_mut(), node_index, node, &mut launch)?;
                        region_counters.record_submission();
                    }
                }
            }
            Ok(())
        })()?;
        Ok(slots)
    }));
    match result {
        Ok(slots) => slots,
        Err(payload) => {
            // A provider launch may unwind through the scheduler. Drop the
            // event-domain run before this frame's staged tensor storage drops,
            // preserving the same cleanup order as the synchronous wrapper.
            event_domains.take();
            std::panic::resume_unwind(payload)
        }
    }
}

/// Submit one node's launch: through the event domains, or inline on the
/// direct entry.
fn submit_launch(
    domains: Option<&mut ScheduledEventDomains>,
    node_index: usize,
    node: &ScheduledNode,
    launch: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    match domains {
        Some(domains) => domains.enqueue(node_index, node, launch),
        None => launch(),
    }
}

#[derive(Debug)]
pub(crate) struct ScheduledEventDomains {
    /// Inline for the single-run schedule; every slot is `Some` (the `Option`
    /// only supplies the `Default` a `TinyVec` needs for its unused inline slot).
    runs: TinyVec<[Option<RuntimeOwnedEventDomainRun>; 1]>,
    completions: HashMap<EventDependency, Arc<dyn EventToken>>,
    /// Whether the single run reported that submission order alone orders its
    /// nodes. The scheduler then submits each launch without resolving
    /// dependencies or recording a completion token for it.
    coalesced: bool,
}

#[derive(Debug, thiserror::Error)]
#[error(
    "scheduled node {node_index} depends on completion {dependency:?}, but no completion token was recorded"
)]
pub(crate) struct MissingScheduledDependencyCompletionError {
    pub(crate) dependency: EventDependency,
    pub(crate) node_index: usize,
}

#[derive(Debug, thiserror::Error)]
#[error("scheduled transfer destination {destination:?} already contains value slot {value_slot}")]
pub(crate) struct DuplicateTransferDestinationError {
    pub(crate) value_slot: usize,
    pub(crate) destination: ExecutionLocation,
}

impl ScheduledEventDomains {
    /// Number of completion tokens recorded so far.
    #[cfg(test)]
    pub(crate) fn completion_count_for_test(&self) -> usize {
        self.completions.len()
    }

    fn new(schedule: &ScheduledGraph, engines: &EngineSet<'_, '_>) -> Result<Self> {
        Self::build(schedule, |engine_id| engines.driver(engine_id))
    }

    /// Build the runs a schedule needs with an explicit driver lookup.
    ///
    /// Test-only: production always takes each run's driver from the engine the
    /// schedule placed the work on.
    #[cfg(test)]
    pub(crate) fn new_for_test(
        schedule: &ScheduledGraph,
        drivers: &[(EngineId, Arc<dyn crate::runtime::EventDomainDriver>)],
    ) -> Result<Self> {
        Self::build(schedule, |engine_id| {
            drivers
                .iter()
                .find(|(id, _)| id == engine_id)
                .map(|(_, driver)| Arc::clone(driver))
                .ok_or_else(|| {
                    Error::runtime_state(
                        "ScheduledEventDomains::new_for_test",
                        ErrorPhase::Execution,
                        format!("no test driver for engine {:?}", engine_id.as_str()),
                    )
                })
        })
    }

    fn build(
        schedule: &ScheduledGraph,
        driver_for: impl Fn(&EngineId) -> Result<Arc<dyn crate::runtime::EventDomainDriver>>,
    ) -> Result<Self> {
        schedule.preflight().map_err(|source| {
            Error::runtime_state_source("Runtime::run", ErrorPhase::Execution, source)
        })?;
        // A coalescing-eligible schedule names exactly one event domain: every
        // location, completion, and dependency carries the root's, and no
        // transfer node exists. Seed that single run directly instead of
        // scanning every location into a driver table only to find one entry.
        if schedule.coalescing_eligible() {
            let (domain, engine_id) = schedule.root_event_domain();
            let engine_id = engine_id.clone();
            let mut run = RuntimeOwnedEventDomainRun::new(
                domain,
                engine_id.clone(),
                driver_for(&engine_id)?.begin_run(domain)?,
            );
            let actual = run.domain(EventDomainOperation::BeginRun)?;
            if actual != domain {
                return Err(event_domain_error(EventDomainError::RunDomainMismatch {
                    operation: EventDomainOperation::BeginRun,
                    node_index: None,
                    expected: domain,
                    actual,
                }));
            }
            let coalesced = run.enable_single_domain_coalescing();
            return Ok(Self {
                runs: std::iter::once(Some(run)).collect(),
                completions: HashMap::new(),
                coalesced,
            });
        }
        fn add_domain(
            drivers: &mut Vec<(crate::runtime::EventDomainId, EngineId)>,
            seen_domains: &mut HashSet<crate::runtime::EventDomainId>,
            domain: crate::runtime::EventDomainId,
            engine_id: &EngineId,
        ) {
            if seen_domains.insert(domain) {
                drivers.push((domain, engine_id.clone()));
            }
        }
        let mut drivers = Vec::new();
        let mut seen_domains = HashSet::new();
        // Seed a run for every scheduled location, not only for scheduled nodes.
        // Output materialization launches work on the output location's stream
        // after the nodes have run, and a zero-instruction graph (an identity
        // graph) has no node to seed a run at all; without the location runs
        // there would be nothing to retire that launch.
        for (domain, engine_id) in schedule.event_domain_seeds() {
            add_domain(&mut drivers, &mut seen_domains, domain, engine_id);
        }
        let mut runs: TinyVec<[Option<RuntimeOwnedEventDomainRun>; 1]> = TinyVec::new();
        for (domain, engine_id) in drivers {
            let driver = driver_for(&engine_id)?;
            let run = RuntimeOwnedEventDomainRun::new(domain, engine_id, driver.begin_run(domain)?);
            let actual = run.domain(EventDomainOperation::BeginRun)?;
            if actual != domain {
                return Err(event_domain_error(EventDomainError::RunDomainMismatch {
                    operation: EventDomainOperation::BeginRun,
                    node_index: None,
                    expected: domain,
                    actual,
                }));
            }
            runs.push(Some(run));
        }
        Ok(Self {
            runs,
            completions: HashMap::new(),
            coalesced: false,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        drivers: Vec<(
            crate::runtime::EventDomainId,
            Arc<dyn crate::runtime::EventDomainDriver>,
        )>,
    ) -> Result<Self> {
        let mut runs: TinyVec<[Option<RuntimeOwnedEventDomainRun>; 1]> = TinyVec::new();
        for (domain, driver) in drivers {
            let engine_id =
                EngineId::new("tenferro-test.event-domain-engine").expect("test engine id");
            let run = RuntimeOwnedEventDomainRun::new(domain, engine_id, driver.begin_run(domain)?);
            let actual = run.domain(EventDomainOperation::BeginRun)?;
            if actual != domain {
                return Err(event_domain_error(EventDomainError::RunDomainMismatch {
                    operation: EventDomainOperation::BeginRun,
                    node_index: None,
                    expected: domain,
                    actual,
                }));
            }
            runs.push(Some(run));
        }
        Ok(Self {
            runs,
            completions: HashMap::new(),
            coalesced: false,
        })
    }

    pub(crate) fn enqueue(
        &mut self,
        node_index: usize,
        node: &ScheduledNode,
        launch: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let completion = node.completion();
        if self.coalesced {
            // The run reported that submission order alone orders its nodes
            // (#2186): no dependency token exists that a later node could read,
            // so submit the launch through the run's own submission context
            // without resolving dependencies or recording a completion.
            debug_assert_eq!(self.runs.len(), 1);
            self.run_mut(0).enqueue(&[], launch)?;
            return Ok(());
        }
        let destination = completion.domain();
        let run_index = self.run_index(completion.domain())?;
        let actual_preflight_domain = self
            .run_mut(run_index)
            .domain(EventDomainOperation::Enqueue)?;
        if actual_preflight_domain != destination {
            return Err(event_domain_error(EventDomainError::RunDomainMismatch {
                operation: EventDomainOperation::Enqueue,
                node_index: Some(node_index),
                expected: destination,
                actual: actual_preflight_domain,
            }));
        }
        let dependencies = self.classify_dependencies(node_index, node, destination)?;
        let actual_run_domain = self
            .run_mut(run_index)
            .domain(EventDomainOperation::Enqueue)?;
        if actual_run_domain != destination {
            return Err(event_domain_error(EventDomainError::RunDomainMismatch {
                operation: EventDomainOperation::Enqueue,
                node_index: Some(node_index),
                expected: destination,
                actual: actual_run_domain,
            }));
        }
        let completion_event = self.run_mut(run_index).enqueue(&dependencies, launch)?;
        let actual = completion_event.origin();
        if actual != completion.domain() {
            return Err(event_domain_error(
                EventDomainError::CompletionTokenDomainMismatch {
                    operation: EventDomainOperation::ValidateCompletion,
                    node_index: Some(node_index),
                    expected: completion.domain(),
                    actual,
                },
            ));
        }
        self.completions.insert(
            EventDependency::from_completion(completion),
            completion_event,
        );
        Ok(())
    }

    fn classify_dependencies(
        &self,
        node_index: usize,
        node: &ScheduledNode,
        destination: crate::runtime::EventDomainId,
    ) -> Result<Vec<Arc<dyn EventToken>>> {
        // `Arc<dyn EventToken>` has neither `Default` nor `Copy`, so it fits no
        // inline array. This path is cold: a single-domain run coalesces and
        // returns from `enqueue` before reaching here (#2186), so only
        // multi-domain runs classify dependencies, and each such node already
        // allocates its completion token and records a device event. An empty
        // dependency list does not allocate.
        let mut admitted = Vec::with_capacity(node.dependencies().len());
        for dependency in node.dependencies() {
            let dependency_completion =
                self.completions.get(dependency).cloned().ok_or_else(|| {
                    Error::runtime_state_source(
                        "Runtime::run",
                        ErrorPhase::Execution,
                        MissingScheduledDependencyCompletionError {
                            dependency: *dependency,
                            node_index,
                        },
                    )
                })?;
            let actual = dependency_completion.origin();
            if actual != dependency.domain() {
                return Err(event_domain_error(
                    EventDomainError::DependencyDomainMismatch {
                        operation: match node {
                            ScheduledNode::Transfer(_) => EventDomainOperation::TransferBridge,
                            ScheduledNode::Operation(_)
                            | ScheduledNode::Collective(_)
                            | ScheduledNode::Barrier(_) => EventDomainOperation::Enqueue,
                        },
                        node_index: Some(node_index),
                        expected: dependency.domain(),
                        actual,
                    },
                ));
            }
            match node {
                ScheduledNode::Transfer(transfer) => {
                    let source = transfer.source_event_domain();
                    if actual == destination {
                        admitted.push(dependency_completion);
                    } else if actual == source {
                        dependency_completion.wait().map_err(|source_error| {
                            event_domain_error(EventDomainError::DependencyWaitFailed {
                                operation: EventDomainOperation::TransferBridge,
                                node_index: Some(node_index),
                                expected: destination,
                                actual,
                                source: Box::new(source_error),
                            })
                        })?;
                    } else {
                        return Err(event_domain_error(
                            EventDomainError::DependencyDomainMismatch {
                                operation: EventDomainOperation::TransferBridge,
                                node_index: Some(node_index),
                                expected: source,
                                actual,
                            },
                        ));
                    }
                }
                ScheduledNode::Operation(_)
                | ScheduledNode::Collective(_)
                | ScheduledNode::Barrier(_) => {
                    if actual != destination {
                        return Err(event_domain_error(
                            EventDomainError::DependencyDomainMismatch {
                                operation: EventDomainOperation::Enqueue,
                                node_index: Some(node_index),
                                expected: destination,
                                actual,
                            },
                        ));
                    }
                    admitted.push(dependency_completion);
                }
            }
        }
        Ok(admitted)
    }

    fn run_mut(&mut self, index: usize) -> &mut RuntimeOwnedEventDomainRun {
        self.runs[index]
            .as_mut()
            .expect("every scheduled run slot is populated")
    }

    fn run_index(&self, domain: crate::runtime::EventDomainId) -> Result<usize> {
        if let Some(index) = self
            .runs
            .iter()
            .flatten()
            .position(|run| run.requested_domain() == domain)
        {
            return Ok(index);
        }
        Err(missing_event_domain_driver(domain))
    }

    /// Release every pending run, each with the engine that owns it.
    fn into_pending_runs(self) -> impl Iterator<Item = (EngineId, Box<dyn EventDomainRun>)> {
        self.runs
            .into_iter()
            .flatten()
            .filter_map(RuntimeOwnedEventDomainRun::into_pending)
    }

    pub(crate) fn drain(&mut self) -> Result<()> {
        let mut failures = Vec::new();
        for run in self.runs.iter_mut().flatten() {
            if let Err(error) = run.drain() {
                failures.push(error);
            }
        }
        let mut failures = failures.into_iter();
        let Some(mut error) = failures.next() else {
            return Ok(());
        };
        for failure in failures {
            error = Error::with_suppressed(error, failure);
        }
        Err(error)
    }
}

#[derive(Debug)]
enum RuntimeOwnedEventDomainRunState {
    Pending(Box<dyn EventDomainRun>),
    Retired,
    Failed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum EventDomainRunTerminalState {
    Retired,
    Failed,
}

impl fmt::Display for EventDomainRunTerminalState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Retired => formatter.write_str("retired"),
            Self::Failed => formatter.write_str("failed"),
        }
    }
}

#[derive(Debug)]
struct RuntimeOwnedEventDomainRun {
    requested_domain: crate::runtime::EventDomainId,
    /// The engine whose driver opened this run; it takes the run over once the
    /// outputs are collected.
    engine_id: EngineId,
    state: RuntimeOwnedEventDomainRunState,
}

impl RuntimeOwnedEventDomainRun {
    fn new(
        requested_domain: crate::runtime::EventDomainId,
        engine_id: EngineId,
        inner: Box<dyn EventDomainRun>,
    ) -> Self {
        Self {
            requested_domain,
            engine_id,
            state: RuntimeOwnedEventDomainRunState::Pending(inner),
        }
    }

    /// Release the pending run to its engine, or `None` once it is terminal.
    fn into_pending(mut self) -> Option<(EngineId, Box<dyn EventDomainRun>)> {
        match std::mem::replace(&mut self.state, RuntimeOwnedEventDomainRunState::Retired) {
            RuntimeOwnedEventDomainRunState::Pending(run) => Some((self.engine_id.clone(), run)),
            RuntimeOwnedEventDomainRunState::Retired | RuntimeOwnedEventDomainRunState::Failed => {
                None
            }
        }
    }

    fn requested_domain(&self) -> crate::runtime::EventDomainId {
        self.requested_domain
    }

    /// Ask the provider run to accept coalesced single-domain submission.
    ///
    /// A run that keeps the default per-node contract returns `false`, and a
    /// retired or failed run is never asked.
    fn enable_single_domain_coalescing(&mut self) -> bool {
        match &mut self.state {
            RuntimeOwnedEventDomainRunState::Pending(run) => run.enable_single_domain_coalescing(),
            RuntimeOwnedEventDomainRunState::Retired | RuntimeOwnedEventDomainRunState::Failed => {
                false
            }
        }
    }

    fn domain(&self, operation: EventDomainOperation) -> Result<crate::runtime::EventDomainId> {
        match &self.state {
            RuntimeOwnedEventDomainRunState::Pending(run) => Ok(run.domain()),
            RuntimeOwnedEventDomainRunState::Retired => Err(event_domain_run_state_error(
                operation,
                self.requested_domain,
                EventDomainRunTerminalState::Retired,
            )),
            RuntimeOwnedEventDomainRunState::Failed => Err(event_domain_run_state_error(
                operation,
                self.requested_domain,
                EventDomainRunTerminalState::Failed,
            )),
        }
    }

    fn enqueue(
        &mut self,
        dependencies: &[Arc<dyn EventToken>],
        launch: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Arc<dyn EventToken>> {
        match &mut self.state {
            RuntimeOwnedEventDomainRunState::Pending(run) => run.enqueue(dependencies, launch),
            RuntimeOwnedEventDomainRunState::Retired => Err(event_domain_run_state_error(
                EventDomainOperation::Enqueue,
                self.requested_domain,
                EventDomainRunTerminalState::Retired,
            )),
            RuntimeOwnedEventDomainRunState::Failed => Err(event_domain_run_state_error(
                EventDomainOperation::Enqueue,
                self.requested_domain,
                EventDomainRunTerminalState::Failed,
            )),
        }
    }

    fn drain(&mut self) -> Result<()> {
        let run = match std::mem::replace(&mut self.state, RuntimeOwnedEventDomainRunState::Failed)
        {
            RuntimeOwnedEventDomainRunState::Pending(run) => run,
            RuntimeOwnedEventDomainRunState::Retired => {
                self.state = RuntimeOwnedEventDomainRunState::Retired;
                return Err(event_domain_run_state_error(
                    EventDomainOperation::Drain,
                    self.requested_domain,
                    EventDomainRunTerminalState::Retired,
                ));
            }
            RuntimeOwnedEventDomainRunState::Failed => {
                self.state = RuntimeOwnedEventDomainRunState::Failed;
                return Err(event_domain_run_state_error(
                    EventDomainOperation::Drain,
                    self.requested_domain,
                    EventDomainRunTerminalState::Failed,
                ));
            }
        };
        let domain = self.requested_domain;
        let mut run = run;
        let drain_result = std::panic::catch_unwind(AssertUnwindSafe(|| run.drain()));
        drop_event_domain_run(run);
        match drain_result {
            Ok(Ok(())) => {
                self.state = RuntimeOwnedEventDomainRunState::Retired;
                Ok(())
            }
            Ok(Err(error)) => {
                self.state = RuntimeOwnedEventDomainRunState::Failed;
                Err(error)
            }
            Err(payload) => {
                self.state = RuntimeOwnedEventDomainRunState::Failed;
                Err(event_domain_error(EventDomainError::DrainPanicked {
                    operation: EventDomainOperation::Drain,
                    domain,
                    message: safe_event_domain_panic_message(payload),
                }))
            }
        }
    }
}

/// Internal error returned when a runtime-owned event run is used after
/// explicit retirement or failure.
#[derive(Debug, thiserror::Error)]
#[error("{operation} used event-domain run {domain:?} after it reached terminal state {state}")]
pub(crate) struct EventDomainRunLifecycleError {
    operation: EventDomainOperation,
    domain: crate::runtime::EventDomainId,
    state: EventDomainRunTerminalState,
}

fn event_domain_run_state_error(
    operation: EventDomainOperation,
    domain: crate::runtime::EventDomainId,
    state: EventDomainRunTerminalState,
) -> Error {
    Error::runtime_state_source(
        "Runtime::run",
        ErrorPhase::Execution,
        EventDomainRunLifecycleError {
            operation,
            domain,
            state,
        },
    )
}

fn drop_event_domain_run(run: Box<dyn EventDomainRun>) {
    if std::panic::catch_unwind(AssertUnwindSafe(|| drop(run))).is_err() {
        // The provider run has been consumed; its cleanup panic is contained.
    }
}

impl Drop for RuntimeOwnedEventDomainRun {
    fn drop(&mut self) {
        let state = std::mem::replace(&mut self.state, RuntimeOwnedEventDomainRunState::Failed);
        if let RuntimeOwnedEventDomainRunState::Pending(run) = state {
            drop_event_domain_run(run);
        }
    }
}

fn missing_event_domain_driver(domain: crate::runtime::EventDomainId) -> Error {
    Error::from(EventDomainError::MissingDriver { domain })
}

fn event_domain_error(source: EventDomainError) -> Error {
    Error::from(source)
}

fn safe_event_domain_panic_message(payload: Box<dyn std::any::Any + Send + 'static>) -> String {
    match payload.downcast::<&'static str>() {
        Ok(message) => (*message).to_owned(),
        Err(payload) => match payload.downcast::<String>() {
            Ok(message) => *message,
            Err(_) => "non-string panic payload".to_owned(),
        },
    }
}

fn scheduled_execution_cleanup_error(primary: Error, cleanup: Error) -> Error {
    Error::with_suppressed(primary, cleanup)
}

pub(crate) struct LocatedExecSlot<'input> {
    pub(crate) location: ExecutionLocation,
    pub(crate) value: ExecSlot<'input>,
}

fn stage_instruction_inputs<'input>(
    instruction: &ExecInstruction,
    location: &ExecutionLocation,
    located: &mut [Vec<LocatedExecSlot<'input>>],
    staged: &mut [Option<ExecSlot<'input>>],
) -> Result<()> {
    for &slot in &instruction.input_slots {
        stage_slot_input(slot, location, located, staged)?;
    }
    Ok(())
}

/// Move one slot's value from `located` into `staged`.
fn stage_slot_input<'input>(
    slot: usize,
    location: &ExecutionLocation,
    located: &mut [Vec<LocatedExecSlot<'input>>],
    staged: &mut [Option<ExecSlot<'input>>],
) -> Result<()> {
    if staged
        .get(slot)
        .ok_or(tenferro_tensor::Error::MissingValue { slot })?
        .is_some()
    {
        return Ok(());
    }
    let values = located
        .get_mut(slot)
        .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
    let value_index = values
        .iter()
        .position(|value| &value.location == location)
        .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
    staged[slot] = Some(values.swap_remove(value_index).value);
    Ok(())
}

/// Validate every live-out of a fused elementwise region: present and resident
/// on the region's location.
fn validate_region_outputs(
    region: &crate::runtime::machinery::region::ElementwiseRegion,
    location: &ExecutionLocation,
    staged: &[Option<ExecSlot<'_>>],
) -> Result<()> {
    for &output_slot in &region.output_slots {
        let output = staged
            .get(output_slot)
            .and_then(Option::as_ref)
            .ok_or(tenferro_tensor::Error::MissingValue { slot: output_slot })?;
        let output = output.as_read();
        if !location
            .witness()
            .owns_resident_tensor(&output, location.storage_class())
        {
            return Err(Error::runtime_state_source(
                "Runtime::run",
                ErrorPhase::Execution,
                crate::runtime::EngineExecutionContractError::OutputResidencyMismatch {
                    instruction_index: region.instruction_range.start,
                    output_slot,
                    engine_id: location.engine_id().clone(),
                    storage_class: location.storage_class().clone(),
                    backend_family: output.backend_family(),
                    allocation_domain: output.allocation_domain(),
                },
            ));
        }
    }
    Ok(())
}

/// Publish a fused region's results: release region inputs whose last use is
/// inside the region and move every live-out into `located`.
fn retain_region_results<'input>(
    region: &crate::runtime::machinery::region::ElementwiseRegion,
    location: &ExecutionLocation,
    located: &mut [Vec<LocatedExecSlot<'input>>],
    staged: &mut [Option<ExecSlot<'input>>],
) -> Result<()> {
    for (&slot, &last_use) in region.input_slots.iter().zip(region.input_last_use.iter()) {
        if last_use {
            located[slot].clear();
            staged[slot].take();
        }
    }
    for &slot in &region.output_slots {
        let value = staged
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
        let values = located
            .get_mut(slot)
            .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
        values.clear();
        values.push(LocatedExecSlot {
            location: location.clone(),
            value,
        });
    }
    Ok(())
}

fn validate_instruction_outputs(
    instruction_index: usize,
    instruction: &ExecInstruction,
    location: &ExecutionLocation,
    staged: &[Option<ExecSlot<'_>>],
) -> Result<()> {
    for &output_slot in &instruction.output_slots {
        let output = staged
            .get(output_slot)
            .and_then(Option::as_ref)
            .ok_or(tenferro_tensor::Error::MissingValue { slot: output_slot })?;
        let output = output.as_read();
        if !location
            .witness()
            .owns_resident_tensor(&output, location.storage_class())
        {
            return Err(Error::runtime_state_source(
                "Runtime::run",
                ErrorPhase::Execution,
                crate::runtime::EngineExecutionContractError::OutputResidencyMismatch {
                    instruction_index,
                    output_slot,
                    engine_id: location.engine_id().clone(),
                    storage_class: location.storage_class().clone(),
                    backend_family: output.backend_family(),
                    allocation_domain: output.allocation_domain(),
                },
            ));
        }
    }
    Ok(())
}

pub(crate) fn retain_instruction_results<'input>(
    instruction: &ExecInstruction,
    location: &ExecutionLocation,
    located: &mut [Vec<LocatedExecSlot<'input>>],
    staged: &mut [Option<ExecSlot<'input>>],
) -> Result<()> {
    for &slot in &instruction.input_slots {
        let is_output = instruction.output_slots.contains(&slot);
        let is_last_use = instruction
            .input_slots
            .iter()
            .enumerate()
            .any(|(index, &candidate)| {
                candidate == slot && instruction.last_use.get(index).copied().unwrap_or(false)
            });
        if is_last_use {
            located[slot].clear();
            if !is_output {
                staged[slot].take();
            }
        } else if !is_output && let Some(value) = staged[slot].take() {
            located[slot].push(LocatedExecSlot {
                location: location.clone(),
                value,
            });
        }
    }

    for &slot in &instruction.output_slots {
        let value = staged
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
        let values = located
            .get_mut(slot)
            .ok_or(tenferro_tensor::Error::MissingValue { slot })?;
        values.clear();
        values.push(LocatedExecSlot {
            location: location.clone(),
            value,
        });
    }
    Ok(())
}

fn validate_runtime_input_ingress(
    location: &ExecutionLocation,
    input: &TensorRead<'_>,
    slot: usize,
) -> Result<()> {
    let accepted = location
        .witness()
        .accepts_runtime_input(input, location.storage_class());
    if accepted {
        return Ok(());
    }
    Err(Error::runtime_state_source(
        "Runtime::run",
        ErrorPhase::Execution,
        crate::runtime::InputIngressContractError::ResidencyMismatch {
            input_slot: slot,
            ingress_engine_id: location.engine_id().clone(),
            ingress_storage_class: location.storage_class().clone(),
            placement: input.placement().clone(),
            backend_family: input.backend_family(),
            allocation_domain: input.allocation_domain(),
        },
    ))
}

fn execute_scheduled_transfer<'input>(
    transfer: &ScheduledTransfer,
    located: &mut [Vec<LocatedExecSlot<'input>>],
) -> Result<()> {
    let source = transfer.source_location();
    let destination = transfer.destination_location();
    let provider = transfer.provider();
    let values =
        located
            .get_mut(transfer.value_slot())
            .ok_or(tenferro_tensor::Error::MissingValue {
                slot: transfer.value_slot(),
            })?;
    if values.iter().any(|value| &value.location == destination) {
        return Err(Error::runtime_state_source(
            "Runtime::run",
            ErrorPhase::Execution,
            DuplicateTransferDestinationError {
                value_slot: transfer.value_slot(),
                destination: destination.clone(),
            },
        ));
    }
    let transferred = {
        let source_value = values
            .iter()
            .find(|value| &value.location == source)
            .ok_or(tenferro_tensor::Error::MissingValue {
                slot: transfer.value_slot(),
            })?;
        let source_read = source_value.value.as_read();
        let expected_dtype = source_read.dtype();
        let expected_shape = source_read.shape().to_vec();
        let transferred = provider.transfer_blocking(TransferRequest::new(
            source.resolved_endpoint(),
            destination.resolved_endpoint(),
            source_read,
        ))?;
        validate_transfer_output(destination, expected_dtype, &expected_shape, &transferred)?;
        transferred
    };
    values.push(LocatedExecSlot {
        location: destination.clone(),
        value: ExecSlot::Owned(transferred),
    });
    Ok(())
}

fn validate_transfer_output(
    destination: &ExecutionLocation,
    expected_dtype: tenferro_tensor::DType,
    expected_shape: &[usize],
    output: &Tensor,
) -> Result<()> {
    let expected_elements = checked_transfer_element_count(expected_shape).map_err(|source| {
        Error::runtime_state_source(
            "Runtime::run",
            ErrorPhase::Execution,
            TransferError::ProviderContract { source },
        )
    })?;
    let contract_error = if output.dtype() != expected_dtype {
        Some(TransferProviderContractError::DTypeMismatch {
            expected: expected_dtype,
            actual: output.dtype(),
        })
    } else if output.shape() != expected_shape {
        Some(TransferProviderContractError::ShapeMismatch {
            expected: expected_shape.to_vec(),
            actual: output.shape().to_vec(),
        })
    } else if tensor_buffer_len(output) != expected_elements {
        Some(TransferProviderContractError::InvalidBufferLength {
            expected: expected_elements,
            actual: tensor_buffer_len(output),
        })
    } else if !destination
        .witness()
        .accepts_input_placement(output.placement(), destination.storage_class())
    {
        Some(
            TransferProviderContractError::DestinationPlacementMismatch {
                destination_engine_id: destination.engine_id().clone(),
                destination_storage_class: destination.storage_class().clone(),
                actual: output.placement().clone(),
            },
        )
    } else if !destination.witness().owns_resident_tensor(
        &TensorRead::from_tensor(output),
        destination.storage_class(),
    ) {
        Some(
            TransferProviderContractError::DestinationResidencyMismatch {
                destination_engine_id: destination.engine_id().clone(),
                destination_storage_class: destination.storage_class().clone(),
                actual_backend_family: TensorRead::from_tensor(output).backend_family(),
                actual_allocation_domain: TensorRead::from_tensor(output).allocation_domain(),
            },
        )
    } else {
        None
    };
    match contract_error {
        None => Ok(()),
        Some(source) => Err(Error::runtime_state_source(
            "Runtime::run",
            ErrorPhase::Execution,
            TransferError::ProviderContract { source },
        )),
    }
}

fn checked_transfer_element_count(
    shape: &[usize],
) -> std::result::Result<usize, TransferProviderContractError> {
    tenferro_tensor::validate::checked_shape_product("Runtime::run", "transfer source shape", shape)
        .map_err(|source| TransferProviderContractError::LogicalElementCount { source })
}

fn tensor_buffer_len(tensor: &Tensor) -> usize {
    match tensor.dtype() {
        DType::F32 => tensor.as_typed::<f32>().map_or(0, |t| t.buffer().len()),
        DType::F64 => tensor.as_typed::<f64>().map_or(0, |t| t.buffer().len()),
        DType::I32 => tensor.as_typed::<i32>().map_or(0, |t| t.buffer().len()),
        DType::I64 => tensor.as_typed::<i64>().map_or(0, |t| t.buffer().len()),
        DType::Bool => tensor.as_typed::<bool>().map_or(0, |t| t.buffer().len()),
        DType::C32 => tensor
            .as_typed::<Complex32>()
            .map_or(0, |t| t.buffer().len()),
        DType::C64 => tensor
            .as_typed::<Complex64>()
            .map_or(0, |t| t.buffer().len()),
        // A caller-owned payload has no runtime buffer length to report, which is
        // also what the accessor falls back to when the tag table and the runtime
        // dtype disagree.
        DType::External(_) => 0,
    }
}

fn input_signature_reads(inputs: &[TensorRead<'_>]) -> Result<InputSignature> {
    InputSignature::from_reads(inputs)
        .map_err(|source| prepare_error(Arc::new(PrepareError::InputSignature { source })))
}

/// Whether [`resolve_input_reads`] must re-validate the graph's retained inputs.
///
/// A retained input's value is the program's own tensor and cannot change
/// between calls, so a check that already ran on it need not run again. That is
/// a fact about the resolution, not about preparedness:
/// `Prepared::defaults_validated` records whether preparation
/// itself checked these values, and only then may an execution skip the check.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BoundInputCheck {
    Validate,
    AlreadyValidatedAtPrepare,
}

fn resolve_input_reads<'r, 'a>(
    program: &'a CompiledGraph,
    inputs: &'r [TensorRead<'a>],
    bound_inputs: BoundInputCheck,
) -> Result<Cow<'r, [TensorRead<'a>]>> {
    let expected = program.program().inputs().len();
    if inputs.len() > expected {
        return Err(Error::GraphInputCountMismatch {
            expected,
            actual: inputs.len(),
        });
    }
    if inputs.is_empty() {
        let resolved = semantic_default_inputs(program)?;
        if !matches!(bound_inputs, BoundInputCheck::AlreadyValidatedAtPrepare) {
            validate_ordered_input_metadata_reads(program, &resolved)?;
        }
        return Ok(Cow::Owned(resolved));
    }
    // A complete input list is validated in place and used as it is: the run
    // does not copy the caller's reads into an owned list (#2791).
    let resolved = if inputs.len() == expected {
        Cow::Borrowed(inputs)
    } else {
        let mut explicit = inputs.iter();
        let mut resolved = RuntimeInputReads::new();
        for value in program.program().inputs() {
            if let Some(retained) = program.bindings().tensor_ref_for_input(*value) {
                resolved.push(retained.tensor_read()?);
            } else {
                let read = explicit.next().ok_or_else(|| {
                    Error::invalid_argument(
                        "Runtime::run",
                        ErrorPhase::Execution,
                        "inputs",
                        format!(
                            "expected {expected} inputs, or one explicit input for each unbound placeholder"
                        ),
                    )
                })?;
                resolved.push(read.clone());
            }
        }
        if explicit.next().is_some() {
            return Err(Error::invalid_argument(
                "Runtime::run",
                ErrorPhase::Execution,
                "inputs",
                format!("expected {expected} inputs, received {}", inputs.len()),
            ));
        }
        Cow::Owned(resolved)
    };
    validate_ordered_input_metadata_reads(program, &resolved)?;
    Ok(resolved)
}

fn semantic_default_inputs(program: &CompiledGraph) -> Result<RuntimeInputReads<'_>> {
    program
        .program()
        .inputs()
        .iter()
        .enumerate()
        .map(|(input_index, value)| {
            let retained = program
                .bindings()
                .tensor_ref_for_input(*value)
                .ok_or_else(|| Error::UnboundPlaceholder {
                    input_key: format!("semantic input {input_index}"),
                })?;
            retained.tensor_read()
        })
        .collect()
}

fn validate_ordered_input_metadata_reads(
    program: &CompiledGraph,
    inputs: &[TensorRead<'_>],
) -> Result<()> {
    validate_ordered_input_metadata_values(program, inputs, "Runtime::submit")
}

fn validate_ordered_input_metadata_values(
    program: &CompiledGraph,
    actuals: &[TensorRead<'_>],
    caller: &'static str,
) -> Result<()> {
    let expected = program.input_count();
    if actuals.len() != expected {
        return Err(Error::GraphInputCountMismatch {
            expected,
            actual: actuals.len(),
        });
    }
    let input_shapes: RuntimeInputShapes<'_> = actuals
        .iter()
        .map(tenferro_tensor::TensorRead::shape)
        .collect();
    for (input_value, actual) in program.program().inputs().iter().zip(actuals) {
        let metadata = program
            .program()
            .value_metadata(*input_value)
            .map_err(|source| Error::runtime_state_source(caller, ErrorPhase::Execution, source))?;
        let actual_dtype = actual.dtype();
        if metadata.dtype() != actual_dtype {
            return Err(Error::PlaceholderDtypeMismatch {
                expected: metadata.dtype(),
                actual: actual_dtype,
            });
        }
        let actual_shape = actual.shape();
        if metadata.shape().len() != actual_shape.len() {
            return Err(Error::PlaceholderRankMismatch {
                expected: metadata.shape().len(),
                actual: actual_shape.len(),
            });
        }
        let mut expected_shape: RuntimeShapeScratch = actual_shape.iter().copied().collect();
        let mut exact_mismatch = false;
        for (axis, (extent, actual_size)) in metadata.shape().iter().zip(actual_shape).enumerate() {
            match extent {
                ShapeExtent::Exact(expression) => {
                    let expected = expression.eval(&input_shapes).map_err(|source| {
                        Error::runtime_state_source(caller, ErrorPhase::Execution, source)
                    })?;
                    expected_shape[axis] = expected;
                    exact_mismatch |= expected != *actual_size;
                }
                ShapeExtent::UpperBound(expression) => {
                    let bound = expression.eval(&input_shapes).map_err(|source| {
                        Error::runtime_state_source(caller, ErrorPhase::Execution, source)
                    })?;
                    if *actual_size > bound {
                        return Err(Error::PlaceholderShapeBoundExceeded {
                            axis,
                            bound,
                            actual: *actual_size,
                        });
                    }
                }
                ShapeExtent::Unknown => {}
            }
        }
        if exact_mismatch {
            return Err(Error::PlaceholderShapeMismatch {
                expected: expected_shape.into_vec(),
                actual: actual_shape.to_vec(),
            });
        }
    }
    Ok(())
}

fn validate_exec_input_count(program: &ExecProgram, actual: usize) -> Result<()> {
    let expected = program.input_slots.len();
    if actual != expected {
        return Err(Error::runtime_state(
            "Runtime::run",
            ErrorPhase::Execution,
            format!("expected {expected} inputs for execution program, got {actual}"),
        ));
    }
    Ok(())
}

fn prepare_error(source: Arc<PrepareError>) -> Error {
    Error::runtime_state_source(
        "Runtime::run",
        ErrorPhase::Execution,
        SharedPrepareError(source),
    )
}

#[derive(Clone, Debug)]
struct SharedPrepareError(Arc<PrepareError>);

impl fmt::Display for SharedPrepareError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl StdError for SharedPrepareError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(self.0.as_ref())
    }
}

#[cfg(test)]
mod transfer_validation_tests {
    use std::error::Error as _;

    use super::checked_transfer_element_count;
    use crate::TransferProviderContractError;

    #[test]
    fn transfer_element_count_overflow_is_typed_and_preserves_source() {
        let error = checked_transfer_element_count(&[usize::MAX, 2]).unwrap_err();

        assert!(matches!(
            error,
            TransferProviderContractError::LogicalElementCount { .. }
        ));
        assert!(error.source().is_some());
    }
}
