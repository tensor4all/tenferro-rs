//! Per-variant derived fragments for eager backward (tenferro-rs#2797).
//!
//! # Variant
//!
//! A **variant** is the unit of reuse: one recorded operation kind together with
//! everything that makes *its derivative program* differ. [`VariantKey`] is that
//! definition in code:
//!
//! - the operation identity and attributes (`StdTensorOp`, including an
//!   extension operation's identity and its attributes such as einsum subscripts,
//!   axis lists or a reshape's target extents);
//! - the dtype and rank of every input (the extents are *not* part of it: the
//!   derived program is written over symbolic extents), with two exceptions where
//!   the derivative genuinely differs with the extents and the concrete input
//!   shapes are part of the variant: an operation whose derivative embeds literal
//!   lengths (concatenate, pad, slice, dynamic update), and an input with an
//!   extent-1 axis (the VJP of a broadcast reduces exactly the axes it expanded
//!   from extent 1);
//! - the active-input mask (which inputs a requested leaf is reachable from) and
//!   the active-output mask (which outputs receive a cotangent in reverse mode,
//!   or reach the differentiated value in forward mode);
//! - the execution context the fragment is prepared for: runtime epoch and
//!   engine target.
//!
//! The graph around a node, the position of the node in the journal and the
//! concrete extents are not part of it. The fragment for a variant is a function
//! of the variant alone: it is derived from a single-node program built from the
//! key and nothing else (see [`derive_fragment`]).
//!
//! There is no structural hash of the recorded graph and no promotion of one
//! variant to another: each variant is derived on its own first use and is
//! looked up by its own key.
//!
//! # Size bound
//!
//! The table holds at most [`VARIANT_TABLE_LIMIT`] fragments and evicts the
//! oldest published first (FIFO, only at publish: a probe writes no recency,
//! tenferro-rs#2826). For a fixed set of operations whose inputs have no
//! extent-1 axis it is bounded by the variant set (operations x dtypes x ranks x
//! activity masks), which does not grow with distinct shapes. It needs a bound
//! because the variant set is not finite in general: operation *attributes* are
//! open-ended (einsum subscripts, axis lists), and the two shape-keyed cases
//! above grow with the distinct shapes they see. Each fragment additionally keeps at most
//! [`PREPARED_PER_FRAGMENT`] shape-specialized `Prepared` handles (a `Prepared`
//! that contains `dot_general` cannot be reused at another shape); that memo is
//! the only place where concrete extents are kept, and it is capped per
//! fragment, so the total is at most `VARIANT_TABLE_LIMIT x
//! PREPARED_PER_FRAGMENT`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_runtime::ad_support::RetainedValue;
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramInputSpec, ProgramValue, SemanticOpRef, SemanticProgram,
    SemanticProgramBuilder,
};
use tenferro_runtime::{
    CompiledGraph, EngineTarget, ErrorPhase, ExecutionEngine, GraphCompiler, InputSignature,
    Prepared, RuntimeEpoch,
};
use tenferro_tensor::{
    CacheStats, DType, Engine, GatherConfig, PadConfig, Tensor, TensorRead, TypedTensor,
};

use super::residuals::{EagerTrace, SavedValue};
use super::semantic::{NodeOutputMeta, OpOutputMeta, SemanticInputs, SemanticValue, SmallShape};
use super::{
    eager_val_key, next_input_key, AdValueRecord, EagerRuntime, EagerTensor, Error, Result,
};
use crate::eager_exec::{
    exec_multi_output_op, exec_standard_op_on_tensor_reads_with_session, run_prepared_proved_on,
};

/// Maximum number of fragments one runtime keeps.
pub(crate) const VARIANT_TABLE_LIMIT: usize = 4096;
/// Maximum number of shape-specialized `Prepared` handles one fragment keeps.
pub(crate) const PREPARED_PER_FRAGMENT: usize = 4;

/// Inputs and outputs a variant can address in its activity masks.
const MAX_MASK_BITS: usize = 64;

/// Which derivative a fragment computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Direction {
    /// Reverse mode (eager `backward`).
    Vjp,
    /// Forward mode (eager `jvp` without grad recording).
    Jvp,
}

/// The unit of reuse; see the module documentation.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VariantKey {
    /// Which derivative the fragment computes. The same operation has one
    /// fragment per direction, in the same table.
    direction: Direction,
    op: StdTensorOp,
    inputs: Box<[(DType, u8)]>,
    active_inputs: u64,
    active_outputs: u64,
    /// Concrete input shapes. `None` for a shape-generic variant. `Some` only
    /// for an operation whose derivative embeds literal lengths (concatenate,
    /// pad, slice, dynamic update): there the shapes are what make the
    /// derivative differ, so they are part of the variant.
    shapes: Option<Box<[Box<[usize]>]>>,
    epoch: RuntimeEpoch,
    target: EngineTarget,
}

/// The derived and optimized VJP program of one variant.
pub(crate) struct VariantFragment {
    program: CompiledGraph,
    /// Program input index of the cotangent of each node output.
    cotangent_inputs: Box<[Option<usize>]>,
    /// `(node output index, program input index)` of each saved output.
    saved_outputs: Box<[(usize, usize)]>,
    /// Program output index of the cotangent of each node input.
    input_cotangents: Box<[Option<usize>]>,
    /// How the program reads the primal value of each node input.
    input_uses: Box<[InputUse]>,
    prepared: Mutex<Vec<(InputSignature, Arc<Prepared>)>>,
}

/// What the table remembers about a variant key.
#[derive(Clone)]
enum TableEntry {
    /// The derived fragment.
    Fragment(Arc<VariantFragment>),
    /// The derived forward-mode fragment ([`Direction::Jvp`] keys only).
    Jvp(Arc<JvpFragment>),
    /// The shape-generic derivation needs literal lengths: look up the
    /// shape-specialized key instead.
    NeedsShapes,
    /// The rules cannot derive this variant: use the whole-journal path.
    Unsupported,
}

/// One immutable generation of the table. Never mutated once a backward holds it.
type Snapshot = HashMap<Arc<VariantKey>, TableEntry, lru::DefaultHasher>;

/// The writer side of the table, behind the one mutex.
struct TableState {
    current: Arc<Snapshot>,
    /// Insertion order, one element per key, for FIFO eviction at publish.
    order: VecDeque<Arc<VariantKey>>,
    limit: usize,
    evictions: u64,
    clears: u64,
    /// Bumped by `clear`; a backward that took its snapshot before a clear
    /// does not publish into the cleared table.
    generation: u64,
}

/// The per-runtime variant table (tenferro-rs#2826).
///
/// A backward takes the current [`Snapshot`] once and probes it without any
/// lock or shared write; variants it derives go to a plan-local [`Pending`] map
/// and are published once, before execution. Eviction is FIFO and runs only at
/// publish, so a snapshot that anyone holds is never changed.
pub(crate) struct VariantTable {
    state: Mutex<TableState>,
    /// Probes that found / did not find a variant. Added once per backward.
    hits: AtomicU64,
    misses: AtomicU64,
    /// Locked per-key consults (#2819). The hot path has none; only the test
    /// helper [`VariantTable::get`] counts here.
    #[cfg(test)]
    lookups: AtomicU64,
}

impl Default for VariantTable {
    fn default() -> Self {
        Self {
            state: Mutex::new(TableState {
                current: Arc::new(Snapshot::default()),
                order: VecDeque::new(),
                limit: VARIANT_TABLE_LIMIT,
                evictions: 0,
                clears: 0,
                generation: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            #[cfg(test)]
            lookups: AtomicU64::new(0),
        }
    }
}

impl std::fmt::Debug for VariantTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VariantTable")
            .field("hits", &self.hits.load(Ordering::Relaxed))
            .field("misses", &self.misses.load(Ordering::Relaxed))
            .finish()
    }
}

impl VariantTable {
    fn lock(&self) -> Result<MutexGuard<'_, TableState>> {
        #[cfg(test)]
        super::tests::lock_counters::bump(&super::tests::lock_counters::TABLE);
        self.state.lock().map_err(|_| {
            Error::runtime_state("variant_table", ErrorPhase::Execution, "lock poisoned")
        })
    }

    /// The current snapshot and its generation: the one table lock of a backward.
    fn snapshot(&self) -> Result<(Arc<Snapshot>, u64)> {
        let state = self.lock()?;
        Ok((Arc::clone(&state.current), state.generation))
    }

    /// Publish a backward's derived variants and add its probe counts. Takes the
    /// lock only when there is something to insert.
    fn publish(
        &self,
        generation: u64,
        derived: Vec<(Arc<VariantKey>, TableEntry)>,
        hits: u64,
        misses: u64,
    ) -> Result<()> {
        self.hits.fetch_add(hits, Ordering::Relaxed);
        self.misses.fetch_add(misses, Ordering::Relaxed);
        if derived.is_empty() {
            return Ok(());
        }
        let mut state = self.lock()?;
        let state = &mut *state;
        if state.generation != generation {
            // `clear_caches` ran while this backward was planning.
            return Ok(());
        }
        // The publishing backward still holds its own snapshot, so this copies
        // the map (O(V), refcount increments only: the keys and entries are
        // `Arc`), on a miss only, under the lock. The copy is what keeps every
        // snapshot a backward holds immutable.
        let map = Arc::make_mut(&mut state.current);
        for (key, entry) in derived {
            // A concurrent backward may have published the same variant.
            if !map.contains_key(&*key) {
                state.order.push_back(Arc::clone(&key));
                map.insert(key, entry);
            }
        }
        while map.len() > state.limit {
            let Some(oldest) = state.order.pop_front() else {
                break;
            };
            map.remove(&*oldest);
            state.evictions = state.evictions.saturating_add(1);
        }
        Ok(())
    }

    pub(crate) fn clear(&self) -> Result<()> {
        let mut state = self.lock()?;
        state.current = Arc::new(Snapshot::default());
        state.order.clear();
        state.generation = state.generation.wrapping_add(1);
        state.evictions = 0;
        state.clears = state.clears.saturating_add(1);
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn stats(&self) -> Result<CacheStats> {
        let state = self.lock()?;
        Ok(CacheStats {
            entries: state.current.len(),
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: state.evictions,
            clears: state.clears,
            ..CacheStats::empty()
        })
    }

    #[cfg(test)]
    pub(crate) fn set_limit_for_test(&self, limit: usize) -> Result<()> {
        let mut state = self.lock()?;
        let state = &mut *state;
        state.limit = limit.max(1);
        let map = Arc::make_mut(&mut state.current);
        while map.len() > state.limit {
            let Some(oldest) = state.order.pop_front() else {
                break;
            };
            map.remove(&*oldest);
            state.evictions = state.evictions.saturating_add(1);
        }
        Ok(())
    }

    /// The largest number of shape-specialized `Prepared` handles any one
    /// fragment holds.
    #[cfg(test)]
    pub(crate) fn max_prepared_per_fragment(&self) -> usize {
        let (snapshot, _) = self.snapshot().expect("variant table lock");
        snapshot
            .values()
            .map(|entry| match entry {
                TableEntry::Fragment(fragment) => {
                    fragment.prepared.lock().map_or(0, |memo| memo.len())
                }
                TableEntry::Jvp(fragment) => fragment.prepared.lock().map_or(0, |memo| memo.len()),
                _ => 0,
            })
            .max()
            .unwrap_or(0)
    }

    /// Locked per-key consults so far (#2819). The backward and JVP paths never
    /// take one; a test asserts this stays still across a backward.
    #[cfg(test)]
    pub(crate) fn lookups(&self) -> u64 {
        self.lookups.load(Ordering::Relaxed)
    }

    /// A locked per-key consult, kept for tests that inspect the table.
    #[cfg(test)]
    fn get(&self, key: &VariantKey) -> Result<Option<TableEntry>> {
        self.lookups.fetch_add(1, Ordering::Relaxed);
        Ok(self.lock()?.current.get(key).cloned())
    }
}

/// A resolved table entry: borrowed from the backward's snapshot, or owned from
/// its plan-local `pending` map.
enum EntryRef<'s> {
    Shared(&'s TableEntry),
    Owned(TableEntry),
}

/// A fragment carried from plan to execution. `Shared` is a borrow out of the
/// snapshot (no refcount write); `Owned` is a variant this backward derived.
pub(crate) enum FragmentRef<'s, F> {
    Shared(&'s F),
    Owned(Arc<F>),
}

impl<F> std::ops::Deref for FragmentRef<'_, F> {
    type Target = F;
    fn deref(&self) -> &F {
        match self {
            FragmentRef::Shared(fragment) => fragment,
            FragmentRef::Owned(fragment) => fragment,
        }
    }
}

/// One backward's view of the table: the shared snapshot it probes without a
/// lock, and the variants it derived itself. Publishes on drop, so every early
/// return (`Unsupported`, an error) still records what was derived.
struct Pending<'s> {
    table: &'s VariantTable,
    snapshot: &'s Snapshot,
    generation: u64,
    derived: HashMap<Arc<VariantKey>, TableEntry, lru::DefaultHasher>,
    order: Vec<Arc<VariantKey>>,
    hits: u64,
    misses: u64,
}

impl<'s> Pending<'s> {
    fn new(table: &'s VariantTable, snapshot: &'s Snapshot, generation: u64) -> Self {
        Self {
            table,
            snapshot,
            generation,
            derived: HashMap::default(),
            order: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// Probe the snapshot, then the plan's own derivations. No lock, no write
    /// to shared memory. Counts one hit or miss.
    fn probe(&mut self, key: &VariantKey) -> Option<EntryRef<'s>> {
        let snapshot: &'s Snapshot = self.snapshot;
        if let Some(entry) = snapshot.get(key) {
            self.hits += 1;
            return Some(EntryRef::Shared(entry));
        }
        if let Some(entry) = self.derived.get(key) {
            self.hits += 1;
            return Some(EntryRef::Owned(entry.clone()));
        }
        self.misses += 1;
        None
    }

    fn store(&mut self, key: VariantKey, entry: TableEntry) {
        let key = Arc::new(key);
        self.order.push(Arc::clone(&key));
        self.derived.insert(key, entry);
    }

    /// Publish now, reporting a poisoned lock. Idempotent.
    fn finish(&mut self) -> Result<()> {
        let mut derived = std::mem::take(&mut self.derived);
        let order = std::mem::take(&mut self.order);
        let derived: Vec<_> = order
            .into_iter()
            .filter_map(|key| derived.remove(&key).map(|entry| (key, entry)))
            .collect();
        self.table.publish(
            self.generation,
            derived,
            std::mem::take(&mut self.hits),
            std::mem::take(&mut self.misses),
        )
    }
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        // A poisoned lock was already reported by the lock that poisoned it.
        drop(self.finish());
    }
}

/// Dtype and rank of one recorded value, from its record.
fn value_signature(value: &SemanticValue) -> Option<(DType, usize)> {
    if let Some(data) = value.leaf_value() {
        return Some((data.dtype(), data.shape().len()));
    }
    let parts = value.op_parts()?;
    let meta = parts.meta?.get(value.output_index() as usize)?;
    Some((meta.dtype, meta.shape.len()))
}

/// Concrete shape of one recorded value.
fn value_shape(value: &SemanticValue) -> Option<&[usize]> {
    if let Some(data) = value.leaf_value() {
        return Some(data.shape());
    }
    let parts = value.op_parts()?;
    let meta: &NodeOutputMeta = parts.meta?.get(value.output_index() as usize)?;
    Some(&meta.shape)
}

/// Why a fragment could not be derived.
enum Derivation {
    /// The variant is keyed by its shapes and the key is shape-generic.
    NeedsShapes,
    /// Any other failure.
    Failed,
}

fn derive_fragment(
    ctx: &EagerRuntime,
    key: &VariantKey,
    saved_outputs: &[usize],
) -> std::result::Result<VariantFragment, Derivation> {
    if key.shapes.is_none() && vjp_embeds_lengths(&key.op, key.active_inputs) {
        return Err(Derivation::NeedsShapes);
    }
    derive_fragment_inner(ctx, key, saved_outputs).map_err(|error| classify(key, &error))
}

/// Whether the VJP of `op` is derived with literal lengths.
///
/// Eager shapes are always known, and with them these rules emit one `Slice`,
/// `Pad` or `DynamicSlice` for each input. Over symbolic lengths they would read
/// the lengths at run time and gather instead (tenferro-rs#3464).
fn vjp_embeds_lengths(op: &StdTensorOp, active_inputs: u64) -> bool {
    match op {
        StdTensorOp::Concatenate { .. } | StdTensorOp::Pad(_) | StdTensorOp::Slice(_) => true,
        // Only the cotangent of the update has the lengths of an input.
        StdTensorOp::DynamicUpdateSlice => active_inputs >> 1 & 1 == 1,
        _ => false,
    }
}

/// Whether a derivation failed because the rules need literal lengths.
fn classify(key: &VariantKey, error: &Error) -> Derivation {
    let needs_literal = matches!(
        error,
        Error::RuntimeStateSource { source, .. }
            if source
                .downcast_ref::<crate::semantic_transform::SemanticAdTransformError>()
                .is_some_and(|inner| matches!(
                    inner,
                    crate::semantic_transform::SemanticAdTransformError::UnsupportedMetadata { .. }
                ))
    );
    if needs_literal && key.shapes.is_none() {
        Derivation::NeedsShapes
    } else {
        Derivation::Failed
    }
}

fn single_node_program_of(
    op: &StdTensorOp,
    key_inputs: &[(DType, u8)],
    key_shapes: &Option<Box<[Box<[usize]>]>>,
) -> Result<(FrozenProgram, usize)> {
    fn map<E>(source: E) -> Error
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Error::runtime_state_source("eager variant fragment", ErrorPhase::GraphBuild, source)
    }
    let mut builder = SemanticProgramBuilder::new();
    let mut inputs: Vec<ProgramValue> = Vec::with_capacity(key_inputs.len());
    for (index, &(dtype, rank)) in key_inputs.iter().enumerate() {
        let spec = match &key_shapes {
            Some(shapes) => {
                ProgramInputSpec::new(dtype, shapes[index].iter().copied().map(DimExpr::Const))
            }
            None => ProgramInputSpec::new(
                dtype,
                (0..rank as usize).map(|axis| DimExpr::InputDim {
                    input_idx: index,
                    axis,
                }),
            ),
        };
        inputs.push(builder.input(spec).map_err(map)?);
    }
    let outputs = super::semantic::append_op(&mut builder, op, &inputs)?;
    let frozen: FrozenProgram = builder.finish(&outputs).map_err(map)?;
    Ok((frozen, outputs.len()))
}

fn derive_fragment_inner(
    ctx: &EagerRuntime,
    key: &VariantKey,
    saved_outputs: &[usize],
) -> Result<VariantFragment> {
    let (derivative, saved_input_indices, audit) = derive_vjp(
        ctx,
        &key.op,
        &key.inputs,
        &key.shapes,
        key.active_inputs,
        key.active_outputs,
        saved_outputs,
    )?;
    // INVARIANT (tenferro-rs#2782): the residual mask declares every primal the
    // derived VJP reads. An undeclared read is lost on the per-node path.
    debug_assert!(
        audit.is_sound(),
        "residual mask of {:?} under-declares what its VJP reads: {audit:?}",
        key.op
    );
    let input_uses = classify_program_inputs(derivative.frozen(), key.inputs.len());
    let program = GraphCompiler::new().compile_frozen_program(derivative.frozen())?;
    Ok(VariantFragment {
        program,
        cotangent_inputs: derivative.derivative_input_indices().into(),
        saved_outputs: saved_outputs
            .iter()
            .copied()
            .zip(saved_input_indices)
            .collect(),
        input_cotangents: derivative.derivative_output_indices().into(),
        input_uses,
        prepared: Mutex::new(Vec::new()),
    })
}

/// Derive one variant's VJP program and audit its residual declaration against
/// what the derived program reads. Both the executed fragment and the test gate
/// go through here, so they cannot drift.
pub(crate) fn derive_vjp(
    ctx: &EagerRuntime,
    op: &StdTensorOp,
    inputs: &[(DType, u8)],
    shapes: &Option<Box<[Box<[usize]>]>>,
    active_inputs: u64,
    active_outputs: u64,
    saved_outputs: &[usize],
) -> Result<(
    crate::semantic_transform::SemanticAdProgram,
    Vec<usize>,
    super::residual_audit::ResidualAudit,
)> {
    fn map<E>(source: E) -> Error
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Error::runtime_state_source("eager variant fragment", ErrorPhase::GraphBuild, source)
    }
    let (frozen, outputs) = single_node_program_of(op, inputs, shapes)?;
    let active_inputs: Vec<bool> = (0..inputs.len())
        .map(|i| active_inputs >> i & 1 == 1)
        .collect();
    let active_outputs: Vec<bool> = (0..outputs).map(|o| active_outputs >> o & 1 == 1).collect();
    let (derivative, saved_input_indices) =
        crate::semantic_transform::semantic_vjp_with_saved_outputs(
            &frozen,
            &active_inputs,
            &active_outputs,
            ctx.subprogram_ad(),
            saved_outputs,
        )
        .map_err(map)?;
    let saved_pairs: Vec<(usize, usize)> = saved_outputs
        .iter()
        .copied()
        .zip(saved_input_indices.iter().copied())
        .collect();
    let audit = super::residual_audit::audit_fragment(
        &frozen,
        derivative.frozen(),
        &super::residuals::residual_mask(ctx, op),
        &saved_pairs,
    );
    Ok((derivative, saved_input_indices, audit))
}

/// How a fragment reads the primal value of each node input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputUse {
    /// Not an operand of any operation.
    Unused,
    /// Read only for its shape (`ShapeOf`): any tensor of that dtype and shape
    /// gives the same result.
    ShapeOnly,
    /// Its values are read.
    Value,
}

/// How the program reads each of the first `count` inputs.
fn classify_program_inputs(frozen: &FrozenProgram, count: usize) -> Box<[InputUse]> {
    let inputs = frozen.program.inputs();
    let mut uses = vec![InputUse::Unused; count];
    let mut mark = |value: &ProgramValue, shape_only: bool| {
        let Some(position) = inputs
            .iter()
            .position(|input| input == value)
            .filter(|&position| position < count)
        else {
            return;
        };
        if !shape_only {
            uses[position] = InputUse::Value;
        } else if uses[position] == InputUse::Unused {
            uses[position] = InputUse::ShapeOnly;
        }
    };
    for operation in frozen.program.operations() {
        // Operands that only supply an extent: everything `ShapeOf` reads, and
        // the shape-anchor operands after the first of a symbolic
        // `BroadcastInDim` / `Reshape`. Any other consumer reads values.
        let first_shape_operand = match operation.op() {
            SemanticOpRef::Core(CoreSemanticOp::ShapeOf { .. }) => 0,
            SemanticOpRef::Core(
                CoreSemanticOp::BroadcastInDim { .. } | CoreSemanticOp::Reshape { .. },
            ) => 1,
            _ => usize::MAX,
        };
        for (position, value) in operation.inputs().iter().enumerate() {
            mark(value, position >= first_shape_operand);
        }
    }
    for value in frozen.program.outputs() {
        mark(value, false);
    }
    uses.into_boxed_slice()
}

fn residual_outputs(ctx: &EagerRuntime, op: &StdTensorOp, outputs: usize) -> Vec<usize> {
    let mask = super::residuals::residual_mask(ctx, op);
    (0..outputs)
        .filter(|&index| mask.declares_output(index))
        .collect()
}

/// One planned node of a backward walk.
struct PlannedNode<'a> {
    node: &'a WalkNode<'a>,
    fragment: FragmentRef<'a, VariantFragment>,
    active_inputs: Vec<bool>,
    active_outputs: Vec<bool>,
}

/// Outcome of trying the per-variant path for a single-target derivative.
pub(crate) enum VariantResult<T> {
    /// Covered and differentiated.
    Value(T),
    /// Covered, and `wrt` is provably inactive (`None` for optional forms).
    Inactive,
    /// Not covered by the per-variant path; run the whole-journal fallback.
    Unsupported,
}

/// Outcome of trying the per-variant path.
pub(crate) enum VariantBackward {
    /// One gradient per requested leaf, in the order requested.
    Gradients(Vec<Tensor>),
    /// The path does not apply to this graph; use the whole-journal path.
    Unsupported,
}

/// One operation node of a [`Walk`], in post-order.
struct WalkNode<'a> {
    value: &'a SemanticValue,
    /// Dense slot of this node's output 0; output `o` is at `base + o`.
    base: usize,
    /// Range of [`Walk::edges`] holding the dense slot of each input value.
    edges: std::ops::Range<usize>,
}

/// Post-order over the operation nodes below a root (inputs before consumers),
/// with every value of the walked graph numbered densely in post-order.
///
/// A value is a node plus one of its outputs; the values of one node occupy
/// consecutive slots. After the walk, cotangents, tangents, primals and
/// activity are indexed by slot in plain vectors, so the per-node reverse and
/// forward passes do no hashing (tenferro-rs#2874 step 1). The only hashed map
/// left is [`Walk::positions`], probed once per edge while walking and once per
/// saved residual or requested leaf afterwards.
struct Walk<'a> {
    /// Operation nodes in post-order.
    nodes: Vec<WalkNode<'a>>,
    /// Dense slot of each input of each node, addressed by [`WalkNode::edges`].
    edges: Vec<usize>,
    /// Whether a node of the requested set is reachable from each value slot
    /// (all outputs of one node share their node's activity).
    active: Vec<bool>,
    /// Node identity to the dense slot of its output 0.
    positions: HashMap<usize, usize>,
}

impl<'a> Walk<'a> {
    /// Number of value slots.
    fn slots(&self) -> usize {
        self.active.len()
    }

    /// Dense slot of `value`, when its node lies below the root.
    fn slot_of(&self, value: &SemanticValue) -> Option<usize> {
        self.positions
            .get(&value.node_id())
            .map(|&base| base + value.output_index() as usize)
    }

    /// Dense input slots of `node`.
    fn inputs(&self, node: &WalkNode<'_>) -> &[usize] {
        &self.edges[node.edges.clone()]
    }
}

/// Values by dense [`Walk`] slot, for the few slots that receive one.
///
/// The slot table is a 4-byte index per value of the walked graph; a tensor
/// is stored only for a slot that is given one, so a long chain does not
/// allocate a tensor-sized entry per value.
struct SlotValues<T> {
    index: Vec<u32>,
    values: Vec<Option<T>>,
}

impl<T> SlotValues<T> {
    const ABSENT: u32 = u32::MAX;

    fn new(slots: usize) -> Self {
        Self {
            index: vec![Self::ABSENT; slots],
            values: Vec::new(),
        }
    }

    fn get(&self, slot: usize) -> Option<&T> {
        match self.index[slot] {
            Self::ABSENT => None,
            at => self.values[at as usize].as_ref(),
        }
    }

    fn take(&mut self, slot: usize) -> Option<T> {
        match self.index[slot] {
            Self::ABSENT => None,
            at => self.values[at as usize].take(),
        }
    }

    fn insert(&mut self, slot: usize, value: T) {
        match self.index[slot] {
            Self::ABSENT => {
                self.index[slot] = u32::try_from(self.values.len())
                    .expect("a walk has fewer than u32::MAX values");
                self.values.push(Some(value));
            }
            at => self.values[at as usize] = Some(value),
        }
    }
}

/// Number of values a node produces: one for a leaf, its output count for an
/// operation.
fn value_count(value: &SemanticValue) -> usize {
    value.op_parts().map_or(1, |parts| parts.outputs as usize)
}

/// Walk the graph below `root`; see [`Walk`]. `None` when the graph holds a
/// recorded program. Shared by the reverse and forward walks.
fn post_order<'a>(root: &'a SemanticValue, wrt_set: &HashSet<usize>) -> Option<Walk<'a>> {
    const UNSET: usize = usize::MAX;
    let mut walk = Walk {
        nodes: Vec::new(),
        edges: Vec::new(),
        active: Vec::new(),
        positions: HashMap::new(),
    };
    let mut stack: Vec<(&SemanticValue, usize)> = vec![(root, 0)];
    walk.positions.insert(root.node_id(), UNSET);
    while let Some(&mut (value, ref mut next)) = stack.last_mut() {
        if value.is_program() {
            return None;
        }
        let children = value.child_values();
        if *next < children.len() {
            let child = &children[*next];
            *next += 1;
            if let std::collections::hash_map::Entry::Vacant(entry) =
                walk.positions.entry(child.node_id())
            {
                entry.insert(UNSET);
                stack.push((child, 0));
            }
            continue;
        }
        // Every child completed before this node (the record is acyclic), so
        // each has its slot.
        let start = walk.edges.len();
        let mut is_active = value.is_leaf() && wrt_set.contains(&value.node_id());
        for child in children {
            let base = walk.positions[&child.node_id()];
            debug_assert_ne!(base, UNSET, "a child completes before its consumer");
            let slot = base + child.output_index() as usize;
            is_active |= walk.active[slot];
            walk.edges.push(slot);
        }
        let base = walk.active.len();
        walk.active
            .extend(std::iter::repeat_n(is_active, value_count(value)));
        walk.positions.insert(value.node_id(), base);
        if !value.is_leaf() {
            walk.nodes.push(WalkNode {
                value,
                base,
                edges: start..walk.edges.len(),
            });
        }
        stack.pop();
    }
    Some(walk)
}

/// Plan the reverse pass over `walk` starting from `root_slot`, probing
/// `pending` once per active node and verifying every read primal and saved
/// output is available. Shared by `backward_by_variants` (value-only) and
/// `vjp_recorded_by_variants` (recorded).
fn plan_vjp_by_variants<'a>(
    ctx: &Arc<EagerRuntime>,
    target: &EngineTarget,
    epoch: RuntimeEpoch,
    walk: &'a Walk<'a>,
    root_slot: usize,
    saved: &[Option<&SavedValue>],
    pending: &mut Pending<'a>,
) -> Result<Option<Vec<PlannedNode<'a>>>> {
    let mut has_cotangent: Vec<bool> = vec![false; walk.slots()];
    has_cotangent[root_slot] = true;
    let mut plan: Vec<PlannedNode<'a>> = Vec::new();
    for walk_node in walk.nodes.iter().rev() {
        let value = walk_node.value;
        let Some(parts) = value.op_parts() else {
            return Ok(None);
        };
        let outputs = parts.outputs as usize;
        let inputs = parts.inputs;
        if parts.meta.is_none() || inputs.len() > MAX_MASK_BITS || outputs > MAX_MASK_BITS {
            return Ok(None);
        }
        let base = walk_node.base;
        let input_slots = walk.inputs(walk_node);
        let active_outputs: Vec<bool> = has_cotangent[base..base + outputs].to_vec();
        if !active_outputs.iter().any(|&a| a) || !walk.active[base] {
            continue;
        }
        let active_inputs: Vec<bool> = input_slots.iter().map(|&slot| walk.active[slot]).collect();
        let mut signature = Vec::with_capacity(inputs.len());
        let mut has_unit_axis = false;
        for child in inputs {
            let (Some((dtype, rank)), Some(shape)) = (value_signature(child), value_shape(child))
            else {
                return Ok(None);
            };
            if rank > MAX_MASK_BITS {
                return Ok(None);
            }
            signature.push((dtype, rank as u8));
            has_unit_axis |= shape.contains(&1);
        }
        let key = VariantKey {
            direction: Direction::Vjp,
            op: parts.op.clone(),
            inputs: signature.into_boxed_slice(),
            active_inputs: mask_bits(&active_inputs),
            active_outputs: mask_bits(&active_outputs),
            // The rules decide whether a broadcast expanded an extent-1 axis by
            // reading the extent, which a symbolic program cannot show them: an
            // input with an extent-1 axis is therefore keyed by its shapes.
            shapes: has_unit_axis.then(|| {
                inputs
                    .iter()
                    .map(|child| value_shape(child).map(Box::from).unwrap_or_default())
                    .collect()
            }),
            epoch,
            target: target.clone(),
        };
        let shapes = || -> Box<[Box<[usize]>]> {
            inputs
                .iter()
                .map(|child| value_shape(child).map(Box::from).unwrap_or_default())
                .collect()
        };
        let Some(fragment) = fragment_for(ctx, pending, key, outputs, &shapes)? else {
            return Ok(None);
        };
        // A cotangent flows to an input only if this fragment produces one for
        // it (an integer-valued or non-differentiable input gets none).
        for (index, &slot) in input_slots.iter().enumerate() {
            if active_inputs[index] && fragment.input_cotangents[index].is_some() {
                has_cotangent[slot] = true;
            }
        }
        // Every primal value the fragment reads must be available.
        for (index, child) in inputs.iter().enumerate() {
            if fragment.input_uses[index] == InputUse::Value
                && !child.is_leaf()
                && saved[input_slots[index]].is_none()
            {
                return Ok(None);
            }
        }
        for &(out, _) in fragment.saved_outputs.iter() {
            if saved[base + out].is_none() {
                return Ok(None);
            }
        }
        plan.push(PlannedNode {
            node: walk_node,
            fragment,
            active_inputs,
            active_outputs,
        });
    }
    Ok(Some(plan))
}

/// Reverse pass over the recorded graph: one derived fragment per node variant.
///
/// Returns [`VariantBackward::Unsupported`], before any execution, when the
/// graph contains something this path does not cover: a recorded program, a node
/// recorded without concrete metadata, or a primal value the fragment reads that
/// is neither a leaf nor a saved residual.
pub(crate) fn backward_by_variants(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    output: &EagerTensor,
    wrts: &[&EagerTensor],
    seed: TensorRead<'_>,
) -> Result<VariantBackward> {
    let Some(root) = output.semantic.as_ref() else {
        return Ok(VariantBackward::Unsupported);
    };
    let Some(wrt_nodes) = wrts
        .iter()
        .map(|wrt| wrt.semantic.as_ref().map(SemanticValue::node_id))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(VariantBackward::Unsupported);
    };
    let wrt_set: HashSet<usize> = wrt_nodes.iter().copied().collect();

    let Some(walk) = post_order(root, &wrt_set) else {
        return Ok(VariantBackward::Unsupported);
    };
    let Some(root_slot) = walk.slot_of(root) else {
        return Ok(VariantBackward::Unsupported);
    };
    if !walk.active[root_slot] {
        return Ok(VariantBackward::Unsupported);
    }

    let saved_values = output
        .trace
        .as_ref()
        .map(EagerTrace::collect)
        .unwrap_or_default();
    // Saved residuals by dense slot; a residual of a node outside the walked
    // graph is never read.
    let mut saved: Vec<Option<&SavedValue>> = vec![None; walk.slots()];
    for value in &saved_values {
        if let Some(slot) = walk.slot_of(&value.semantic) {
            saved[slot].get_or_insert(value);
        }
    }

    let target = ctx.ensure_engine(engine)?;
    let epoch = ctx.runtime.epoch().map_err(|source| {
        Error::runtime_state_source("eager variant backward", ErrorPhase::Execution, source)
    })?;

    // Plan: which outputs receive a cotangent, which inputs are active, and the
    // fragment of each node's variant. No execution happens here.
    // One table lock for the whole backward; every node probes this snapshot.
    let (snapshot, generation) = ctx.variant_table.snapshot()?;
    let mut pending = Pending::new(&ctx.variant_table, &snapshot, generation);
    let Some(plan) =
        plan_vjp_by_variants(ctx, &target, epoch, &walk, root_slot, &saved, &mut pending)?
    else {
        return Ok(VariantBackward::Unsupported);
    };

    pending.finish()?;
    drop(pending);

    // Execute.
    let mut local_prepared = LocalPrepared::default();
    // Cotangent of each value, by dense slot. The root's cotangent is the
    // caller's seed, read in place (tenferro-rs#2774): the caller hands over a
    // read the engine can bind. Nothing accumulates into the root, which no
    // walked node consumes.
    let mut cotangents: SlotValues<Tensor> = SlotValues::new(walk.slots());
    for node in &plan {
        let parts = node.node.value.op_parts().expect("planned operation node");
        let base = node.node.base;
        let input_slots = walk.inputs(node.node);
        let fragment = &node.fragment;
        let program_inputs = fragment.program.program().inputs().len();

        // Inputs the fragment does not read by value and that were not saved
        // (a non-leaf intermediate whose handle may be gone) still have to be
        // bound, because the program is written over their shapes. They borrow
        // any bound tensor of the same dtype and shape, and only allocate when
        // there is none.
        let out_meta = parts.meta.expect("planned node has metadata");
        let mut slots: Vec<(usize, DType, &[usize])> = Vec::new();
        let mut placeholders: Vec<usize> = Vec::new();
        for (index, child) in parts.inputs.iter().enumerate() {
            if child.is_leaf() || saved[input_slots[index]].is_some() {
                let (dtype, _) = value_signature(child).expect("planned input signature");
                slots.push((
                    index,
                    dtype,
                    value_shape(child).expect("planned input shape"),
                ));
            } else {
                placeholders.push(index);
            }
        }
        for (out, input) in fragment.cotangent_inputs.iter().enumerate() {
            if let (Some(input), true) = (input, node.active_outputs[out]) {
                slots.push((*input, out_meta[out].dtype, &out_meta[out].shape));
            }
        }
        for &(out, input) in fragment.saved_outputs.iter() {
            slots.push((input, out_meta[out].dtype, &out_meta[out].shape));
        }
        let mut dummies: Vec<Option<Tensor>> = (0..parts.inputs.len()).map(|_| None).collect();
        let mut donors: Vec<(usize, usize)> = Vec::new();
        for &index in &placeholders {
            let child = &parts.inputs[index];
            let (dtype, _) = value_signature(child).expect("planned input signature");
            let shape = value_shape(child)
                .ok_or_else(|| Error::Internal("planned input has no concrete shape".into()))?;
            if let Some(&(slot, _, _)) = slots.iter().find(|&&(_, d, sh)| d == dtype && sh == shape)
            {
                donors.push((index, slot));
            } else {
                let host = Tensor::zeros(dtype, shape)?;
                let session: &mut dyn Engine = &mut *engine;
                dummies[index] = Some(
                    session
                        .upload_host_tensor(TensorRead::from_tensor(&host))
                        .map_err(Error::from)?,
                );
            }
        }
        let taken: Vec<Option<Tensor>> = (0..parts.outputs as usize)
            .map(|o| {
                if node.active_outputs[o] {
                    cotangents.take(base + o)
                } else {
                    None
                }
            })
            .collect();

        let mut reads: Vec<Option<TensorRead<'_>>> = (0..program_inputs).map(|_| None).collect();
        for (index, child) in parts.inputs.iter().enumerate() {
            let read = if let Some(dummy) = &dummies[index] {
                TensorRead::from_tensor(dummy)
            } else if placeholders.contains(&index) {
                continue; // bound from a donor below
            } else if let Some(data) = child.leaf_value() {
                data.tensor_read().map_err(|error| {
                    Error::runtime_state_source(
                        "eager variant backward",
                        ErrorPhase::Execution,
                        error,
                    )
                })?
            } else {
                let value =
                    saved[input_slots[index]].expect("availability was checked while planning");
                value.value.tensor_read()?
            };
            reads[index] = Some(read);
        }
        for (out, input) in fragment.cotangent_inputs.iter().enumerate() {
            let Some(input) = input else {
                continue;
            };
            if let Some(tensor) = taken[out].as_ref() {
                reads[*input] = Some(TensorRead::from_tensor(tensor));
            } else if node.active_outputs[out] && base + out == root_slot {
                reads[*input] = Some(seed.clone());
            }
        }
        for &(out, input) in fragment.saved_outputs.iter() {
            let value = saved[base + out].expect("availability was checked while planning");
            reads[input] = Some(value.value.tensor_read()?);
        }
        for &(index, slot) in &donors {
            reads[index] = reads[slot].clone();
        }
        let reads = reads
            .into_iter()
            .enumerate()
            .map(|(index, read)| {
                read.ok_or_else(|| {
                    Error::Internal(format!("variant fragment input {index} was not bound"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let prepared = local_prepared.get(
            ctx,
            std::ptr::from_ref::<VariantFragment>(fragment) as usize,
            &fragment.program,
            &fragment.prepared,
            &reads,
            &target,
        )?;
        let results = run_prepared_proved_on(&ctx.runtime, engine, prepared, &reads)?;
        drop(reads);
        drop(taken);
        drop(dummies);

        let session: &mut dyn Engine = &mut *engine;
        let mut results: Vec<Option<Tensor>> = results.into_iter().map(Some).collect();
        for (index, &slot) in input_slots.iter().enumerate() {
            if !node.active_inputs[index] {
                continue;
            }
            let Some(output_index) = fragment.input_cotangents.get(index).copied().flatten() else {
                continue;
            };
            let Some(contribution) = results.get_mut(output_index).and_then(Option::take) else {
                return Err(Error::Internal(format!(
                    "variant fragment output {output_index} is unavailable"
                )));
            };
            let accumulated = match cotangents.take(slot) {
                Some(existing) => session
                    .add_read(
                        TensorRead::from_tensor(&existing),
                        TensorRead::from_tensor(&contribution),
                    )
                    .map_err(Error::from)?,
                None => contribution,
            };
            cotangents.insert(slot, accumulated);
        }
    }

    let mut gradients = Vec::with_capacity(wrts.len());
    for node in wrt_nodes {
        // A leaf reached by no cotangent is an error the whole-journal path
        // reports with its own message.
        let Some(&slot) = walk.positions.get(&node) else {
            return Ok(VariantBackward::Unsupported);
        };
        if slot == root_slot {
            // The requested leaf is the output itself: its gradient is the
            // seed, the one case that needs an owned copy of it.
            let session: &mut dyn Engine = &mut *engine;
            gradients.push(
                crate::eager_materialization::to_contiguous_read(session, seed.clone())
                    .map_err(Error::from)?,
            );
            continue;
        }
        match cotangents.take(slot) {
            Some(gradient) => gradients.push(gradient),
            None => return Ok(VariantBackward::Unsupported),
        }
    }
    Ok(VariantBackward::Gradients(gradients))
}

fn mask_bits(mask: &[bool]) -> u64 {
    mask.iter()
        .enumerate()
        .fold(0, |bits, (index, &set)| bits | (u64::from(set) << index))
}

/// The fragment of `key`'s variant, deriving it on first use; `None` when the
/// rules cannot derive it (the whole-journal path then runs).
fn fragment_for<'s>(
    ctx: &EagerRuntime,
    pending: &mut Pending<'s>,
    key: VariantKey,
    outputs: usize,
    shapes: &dyn Fn() -> Box<[Box<[usize]>]>,
) -> Result<Option<FragmentRef<'s, VariantFragment>>> {
    let entry = lookup_or_derive(pending, key, shapes, &|key| {
        let saved_outputs = residual_outputs(ctx, &key.op, outputs);
        derive_fragment(ctx, key, &saved_outputs).map(|f| TableEntry::Fragment(Arc::new(f)))
    });
    Ok(match entry {
        Some(EntryRef::Shared(TableEntry::Fragment(fragment))) => {
            Some(FragmentRef::Shared(&**fragment))
        }
        Some(EntryRef::Owned(TableEntry::Fragment(fragment))) => Some(FragmentRef::Owned(fragment)),
        _ => None,
    })
}

/// The one lookup both directions use: probe the snapshot and the plan's own
/// derivations, derive on a miss, and handle the shape-specialization and
/// negative entries identically. Takes no lock.
fn lookup_or_derive<'s>(
    pending: &mut Pending<'s>,
    mut key: VariantKey,
    shapes: &dyn Fn() -> Box<[Box<[usize]>]>,
    derive: &dyn Fn(&VariantKey) -> std::result::Result<TableEntry, Derivation>,
) -> Option<EntryRef<'s>> {
    let is_fragment =
        |entry: &TableEntry| matches!(entry, TableEntry::Fragment(_) | TableEntry::Jvp(_));
    match pending.probe(&key) {
        Some(EntryRef::Shared(TableEntry::Unsupported))
        | Some(EntryRef::Owned(TableEntry::Unsupported)) => return None,
        Some(EntryRef::Shared(TableEntry::NeedsShapes))
        | Some(EntryRef::Owned(TableEntry::NeedsShapes)) => {
            // The shape-generic derivation is known to need literal lengths:
            // look up the shape-specialized key instead.
            key.shapes = Some(shapes());
            match pending.probe(&key) {
                Some(EntryRef::Shared(entry)) if is_fragment(entry) => {
                    return Some(EntryRef::Shared(entry))
                }
                Some(EntryRef::Owned(entry)) if is_fragment(&entry) => {
                    return Some(EntryRef::Owned(entry))
                }
                Some(_) => return None,
                None => {}
            }
        }
        Some(entry) => return Some(entry),
        None => {}
    }
    match derive(&key) {
        Ok(entry) => {
            pending.store(key, entry.clone());
            Some(EntryRef::Owned(entry))
        }
        Err(Derivation::NeedsShapes) => {
            let generic = key.clone();
            pending.store(generic, TableEntry::NeedsShapes);
            let mut specialized = key;
            specialized.shapes = Some(shapes());
            lookup_or_derive(pending, specialized, shapes, derive)
        }
        Err(Derivation::Failed) => {
            pending.store(key, TableEntry::Unsupported);
            None
        }
    }
}

/// `Prepared` handles this backward already resolved, by fragment address and
/// input signature: the fragment's memo mutex is taken once per distinct
/// (variant, signature) pair, not once per node. A fragment outlives the
/// backward that holds it, so its address identifies it for that long.
#[derive(Default)]
struct LocalPrepared {
    by_fragment: HashMap<usize, Vec<(InputSignature, Arc<Prepared>)>>,
}

impl LocalPrepared {
    fn get(
        &mut self,
        ctx: &EagerRuntime,
        fragment: usize,
        program: &CompiledGraph,
        memo: &Mutex<Vec<(InputSignature, Arc<Prepared>)>>,
        reads: &[TensorRead<'_>],
        target: &EngineTarget,
    ) -> Result<&Arc<Prepared>> {
        let list = self.by_fragment.entry(fragment).or_default();
        if let Some(index) = list.iter().position(|(sig, _)| sig.matches_reads(reads)) {
            return Ok(&list[index].1);
        }
        let prepared = prepared_for(ctx, program, memo, reads, target)?;
        let signature = InputSignature::from_reads(reads).map_err(|source| {
            Error::runtime_state_source("variant_fragment", ErrorPhase::Execution, source)
        })?;
        list.push((signature, prepared));
        Ok(&list[list.len() - 1].1)
    }
}

fn prepared_for(
    ctx: &EagerRuntime,
    program: &CompiledGraph,
    memo: &Mutex<Vec<(InputSignature, Arc<Prepared>)>>,
    reads: &[TensorRead<'_>],
    target: &EngineTarget,
) -> Result<Arc<Prepared>> {
    let poisoned =
        || Error::runtime_state("variant_fragment", ErrorPhase::Execution, "lock poisoned");
    {
        #[cfg(test)]
        super::tests::lock_counters::bump(&super::tests::lock_counters::PREPARED_MEMO);
        let memo = memo.lock().map_err(|_| poisoned())?;
        if let Some((_, prepared)) = memo.iter().find(|(sig, _)| sig.matches_reads(reads)) {
            return Ok(Arc::clone(prepared));
        }
    }
    // Prepare outside the lock: a first use at a new shape must not block other
    // threads running the shapes already prepared.
    let prepared = Arc::new(
        ctx.runtime
            .prepare(program, reads, std::slice::from_ref(target))?,
    );
    let signature = InputSignature::from_reads(reads).map_err(|source| {
        Error::runtime_state_source("variant_fragment", ErrorPhase::Execution, source)
    })?;
    let mut memo = memo.lock().map_err(|_| poisoned())?;
    if let Some((_, existing)) = memo.iter().find(|(sig, _)| *sig == signature) {
        return Ok(Arc::clone(existing));
    }
    if memo.len() >= PREPARED_PER_FRAGMENT {
        memo.remove(0);
    }
    memo.push((signature, Arc::clone(&prepared)));
    Ok(prepared)
}

// ---------------------------------------------------------------------------
// Forward mode (tenferro-rs#2786, #3235)
// ---------------------------------------------------------------------------

/// The derived and optimized JVP program of one variant.
///
/// Program inputs: the node's primal inputs, then any declared saved primal
/// outputs (`saved_outputs`), then one tangent seed per active input.
/// Program outputs: one tangent per active node output that has one.
/// Binding saved outputs (mirroring [`VariantFragment`]) avoids recomputing
/// output-reading primals (`exp`, `tanh`, `svd`, ...) in both value-only and
/// recorded forward mode and preserves their exact producer in recorded graphs.
pub(crate) struct JvpFragment {
    program: CompiledGraph,
    /// Program input index of the tangent seed of each node input.
    tangent_inputs: Box<[Option<usize>]>,
    /// `(node output index, program input index)` of each saved primal output.
    saved_outputs: Box<[(usize, usize)]>,
    /// Program output index of the tangent of each node output.
    tangent_outputs: Box<[Option<usize>]>,
    /// How the program reads the primal value of each node input.
    input_uses: Box<[InputUse]>,
    prepared: Mutex<Vec<(InputSignature, Arc<Prepared>)>>,
}

fn derive_jvp_fragment(
    ctx: &EagerRuntime,
    key: &VariantKey,
) -> std::result::Result<JvpFragment, Derivation> {
    derive_jvp_fragment_inner(ctx, key).map_err(|error| classify(key, &error))
}

/// Derive one forward-mode variant and audit its residual declaration.
///
/// Returns the derivative, the source output count, and the audit. Kept for
/// the unpruned forward residual audit sweep.
#[cfg(test)]
pub(crate) fn derive_jvp(
    ctx: &EagerRuntime,
    op: &StdTensorOp,
    inputs: &[(DType, u8)],
    shapes: &Option<Box<[Box<[usize]>]>>,
    active_inputs: u64,
    active_outputs: u64,
) -> Result<(
    crate::semantic_transform::SemanticAdProgram,
    usize,
    super::residual_audit::ResidualAudit,
)> {
    fn map<E>(source: E) -> Error
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Error::runtime_state_source("eager variant fragment", ErrorPhase::GraphBuild, source)
    }
    let (frozen, outputs) = single_node_program_of(op, inputs, shapes)?;
    let active_inputs: Vec<bool> = (0..inputs.len())
        .map(|i| active_inputs >> i & 1 == 1)
        .collect();
    let active_outputs: Vec<bool> = (0..outputs).map(|o| active_outputs >> o & 1 == 1).collect();
    let (derivative, unpruned) =
        crate::semantic_transform::semantic_jvp_with_primal_outputs_and_unpruned(
            &frozen,
            &active_inputs,
            &active_outputs,
            ctx.subprogram_ad(),
        )
        .map_err(map)?;
    let tangent_output_count = derivative.derivative_output_indices()[..outputs]
        .iter()
        .flatten()
        .count();
    let audit = super::residual_audit::audit_jvp_fragment(
        &frozen,
        &unpruned,
        &super::residuals::residual_mask(ctx, op),
        tangent_output_count,
    );
    Ok((derivative, outputs, audit))
}

fn derive_jvp_fragment_inner(ctx: &EagerRuntime, key: &VariantKey) -> Result<JvpFragment> {
    fn map<E>(source: E) -> Error
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Error::runtime_state_source("eager variant fragment", ErrorPhase::GraphBuild, source)
    }
    let (frozen, outputs) = single_node_program_of(&key.op, &key.inputs, &key.shapes)?;
    let active_inputs: Vec<bool> = (0..key.inputs.len())
        .map(|i| key.active_inputs >> i & 1 == 1)
        .collect();
    let active_outputs: Vec<bool> = (0..outputs)
        .map(|o| key.active_outputs >> o & 1 == 1)
        .collect();
    let saved_outputs = residual_outputs(ctx, &key.op, outputs);
    let (derivative, saved_input_indices) =
        crate::semantic_transform::semantic_jvp_with_saved_outputs(
            &frozen,
            &active_inputs,
            &active_outputs,
            ctx.subprogram_ad(),
            &saved_outputs,
        )
        .map_err(map)?;
    let saved_pairs: Vec<(usize, usize)> = saved_outputs
        .iter()
        .copied()
        .zip(saved_input_indices.iter().copied())
        .collect();
    let audit = super::residual_audit::audit_fragment(
        &frozen,
        derivative.frozen(),
        &super::residuals::residual_mask(ctx, &key.op),
        &saved_pairs,
    );
    debug_assert!(
        audit.is_sound(),
        "forward residual declaration is incomplete for {:?}: {audit:?}",
        key.op
    );
    let input_uses = classify_program_inputs(derivative.frozen(), key.inputs.len());
    let program = GraphCompiler::new().compile_frozen_program(derivative.frozen())?;
    Ok(JvpFragment {
        program,
        tangent_inputs: derivative.derivative_input_indices().into(),
        saved_outputs: saved_pairs.into_boxed_slice(),
        tangent_outputs: derivative.derivative_output_indices().into(),
        input_uses,
        prepared: Mutex::new(Vec::new()),
    })
}

/// One planned node of a forward walk.
struct PlannedJvpNode<'a> {
    node: &'a WalkNode<'a>,
    fragment: FragmentRef<'a, JvpFragment>,
    active_inputs: Vec<bool>,
}

/// Plan the forward pass over `walk` starting from `wrt_slot`, probing
/// `pending` once per active node and verifying every read primal and saved
/// output is available. Shared by `jvp_by_variants` (value-only) and
/// `jvp_recorded_by_variants` (recorded).
#[allow(clippy::too_many_arguments)]
fn plan_jvp_by_variants<'a>(
    ctx: &Arc<EagerRuntime>,
    target: &EngineTarget,
    epoch: RuntimeEpoch,
    walk: &'a Walk<'a>,
    root_slot: usize,
    wrt_slot: usize,
    saved: &[Option<&SavedValue>],
    pending: &mut Pending<'a>,
) -> Result<Option<Vec<PlannedJvpNode<'a>>>> {
    let mut has_tangent: Vec<bool> = vec![false; walk.slots()];
    has_tangent[wrt_slot] = true;
    // Every walked node lies below the root, so a value reaches the root exactly
    // when it is the root or an input of a walked node.
    let mut reaches_root: Vec<bool> = vec![false; walk.slots()];
    reaches_root[root_slot] = true;
    for &slot in &walk.edges {
        reaches_root[slot] = true;
    }
    let mut plan: Vec<PlannedJvpNode<'a>> = Vec::new();
    for walk_node in &walk.nodes {
        let value = walk_node.value;
        let Some(parts) = value.op_parts() else {
            return Ok(None);
        };
        let outputs = parts.outputs as usize;
        let inputs = parts.inputs;
        if parts.meta.is_none() || inputs.len() > MAX_MASK_BITS || outputs > MAX_MASK_BITS {
            return Ok(None);
        }
        let base = walk_node.base;
        if !walk.active[base] {
            continue;
        }
        let input_slots = walk.inputs(walk_node);
        let active_inputs: Vec<bool> = input_slots.iter().map(|&slot| has_tangent[slot]).collect();
        if !active_inputs.iter().any(|&a| a) {
            continue;
        }
        let mut signature = Vec::with_capacity(inputs.len());
        for child in inputs {
            let Some((dtype, rank)) = value_signature(child) else {
                return Ok(None);
            };
            if rank > MAX_MASK_BITS {
                return Ok(None);
            }
            signature.push((dtype, rank as u8));
        }
        let key = VariantKey {
            direction: Direction::Jvp,
            op: parts.op.clone(),
            inputs: signature.into_boxed_slice(),
            active_inputs: mask_bits(&active_inputs),
            active_outputs: mask_bits(&reaches_root[base..base + outputs]),
            shapes: None,
            epoch,
            target: target.clone(),
        };
        let shapes = || -> Box<[Box<[usize]>]> {
            inputs
                .iter()
                .map(|child| value_shape(child).map(Box::from).unwrap_or_default())
                .collect()
        };
        let fragment = match lookup_or_derive(pending, key, &shapes, &|key| {
            derive_jvp_fragment(ctx, key).map(|f| TableEntry::Jvp(Arc::new(f)))
        }) {
            Some(EntryRef::Shared(TableEntry::Jvp(fragment))) => FragmentRef::Shared(&**fragment),
            Some(EntryRef::Owned(TableEntry::Jvp(fragment))) => FragmentRef::Owned(fragment),
            _ => return Ok(None),
        };
        for (index, child) in inputs.iter().enumerate() {
            if fragment.input_uses[index] == InputUse::Value
                && !child.is_leaf()
                && saved[input_slots[index]].is_none()
            {
                return Ok(None);
            }
        }
        for &(out, _) in fragment.saved_outputs.iter() {
            if saved[base + out].is_none() {
                return Ok(None);
            }
        }
        for out in 0..outputs {
            if fragment.tangent_outputs[out].is_some() {
                has_tangent[base + out] = true;
            }
        }
        plan.push(PlannedJvpNode {
            node: walk_node,
            fragment,
            active_inputs,
        });
    }
    if !has_tangent[root_slot] {
        return Ok(None);
    }
    Ok(Some(plan))
}

/// Forward pass over the recorded graph (value-only, `no_grad` mode): one
/// derived JVP fragment per node variant, executed in program order on the
/// caller's session using optimized `Prepared` handles.
pub(crate) fn jvp_by_variants(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    output: &EagerTensor,
    wrt: &EagerTensor,
    tangent: &EagerTensor,
) -> Result<VariantResult<Tensor>> {
    let (Some(root), Some(wrt_node)) = (output.semantic.as_ref(), wrt.semantic.as_ref()) else {
        return Ok(VariantResult::Inactive);
    };
    if !wrt_node.is_leaf() {
        return Ok(VariantResult::Inactive);
    }
    let wrt_set: HashSet<usize> = std::iter::once(wrt_node.node_id()).collect();
    let Some(walk) = post_order(root, &wrt_set) else {
        return Ok(VariantResult::Unsupported);
    };
    let Some(root_slot) = walk.slot_of(root) else {
        return Ok(VariantResult::Inactive);
    };
    if !walk.active[root_slot] {
        return Ok(VariantResult::Inactive);
    }
    let Some(wrt_slot) = walk.slot_of(wrt_node) else {
        return Ok(VariantResult::Inactive);
    };
    if root_slot == wrt_slot {
        let session: &mut dyn Engine = &mut *engine;
        let tensor = tangent.duplicate_value_in_session(session)?;
        return Ok(VariantResult::Value(tensor));
    }

    let saved_values = output
        .trace
        .as_ref()
        .map(EagerTrace::collect)
        .unwrap_or_default();
    let mut saved: Vec<Option<&SavedValue>> = vec![None; walk.slots()];
    for value in &saved_values {
        if let Some(slot) = walk.slot_of(&value.semantic) {
            saved[slot].get_or_insert(value);
        }
    }

    let target = ctx.ensure_engine(engine)?;
    let epoch = ctx.runtime.epoch().map_err(|source| {
        Error::runtime_state_source("eager variant jvp", ErrorPhase::Execution, source)
    })?;

    // One table lock for the whole forward pass; see `backward_by_variants`.
    let (snapshot, generation) = ctx.variant_table.snapshot()?;
    let mut pending = Pending::new(&ctx.variant_table, &snapshot, generation);
    let Some(plan) = plan_jvp_by_variants(
        ctx,
        &target,
        epoch,
        &walk,
        root_slot,
        wrt_slot,
        &saved,
        &mut pending,
    )?
    else {
        return Ok(VariantResult::Unsupported);
    };
    pending.finish()?;
    drop(pending);

    // Execute.
    let mut local_prepared = LocalPrepared::default();
    let owned_seed;
    let seed_read = {
        let read = tangent.retained_record().tensor_read()?;
        if super::read_is_engine_ready(&read, engine.target().allocation_domain()) {
            read
        } else {
            let session: &mut dyn Engine = &mut *engine;
            owned_seed = tangent.duplicate_value_in_session(session)?;
            TensorRead::from_tensor(&owned_seed)
        }
    };
    let mut tangents: SlotValues<Tensor> = SlotValues::new(walk.slots());

    for node in &plan {
        let parts = node.node.value.op_parts().expect("planned operation node");
        let (inputs, outputs) = (parts.inputs, parts.outputs as usize);
        let out_meta = parts.meta.expect("planned node has metadata");
        let fragment = &node.fragment;
        let base = node.node.base;
        let input_slots = walk.inputs(node.node);
        let program_inputs = fragment.program.program().inputs().len();

        let mut slots: Vec<(usize, DType, &[usize])> = Vec::new();
        let mut placeholders: Vec<usize> = Vec::new();
        for (index, child) in inputs.iter().enumerate() {
            if child.is_leaf() || saved[input_slots[index]].is_some() {
                let (dtype, _) = value_signature(child).expect("planned input signature");
                slots.push((
                    index,
                    dtype,
                    value_shape(child).expect("planned input shape"),
                ));
            } else {
                placeholders.push(index);
            }
        }
        for (index, program_slot) in fragment.tangent_inputs.iter().enumerate() {
            if let (Some(program_slot), true) = (program_slot, node.active_inputs[index]) {
                let child = &inputs[index];
                let (dtype, _) = value_signature(child).expect("planned input signature");
                slots.push((
                    *program_slot,
                    dtype,
                    value_shape(child).expect("planned input shape"),
                ));
            }
        }
        for &(out, input) in fragment.saved_outputs.iter() {
            slots.push((input, out_meta[out].dtype, &out_meta[out].shape));
        }
        let mut dummies: Vec<Option<Tensor>> = (0..inputs.len()).map(|_| None).collect();
        let mut donors: Vec<(usize, usize)> = Vec::new();
        for &index in &placeholders {
            let child = &inputs[index];
            let (dtype, _) = value_signature(child).expect("planned input signature");
            let shape = value_shape(child)
                .ok_or_else(|| Error::Internal("planned input has no concrete shape".into()))?;
            if let Some(&(slot, _, _)) = slots.iter().find(|&&(_, d, sh)| d == dtype && sh == shape)
            {
                donors.push((index, slot));
            } else {
                let host = Tensor::zeros(dtype, shape)?;
                let session: &mut dyn Engine = &mut *engine;
                dummies[index] = Some(
                    session
                        .upload_host_tensor(TensorRead::from_tensor(&host))
                        .map_err(Error::from)?,
                );
            }
        }

        let mut reads: Vec<Option<TensorRead<'_>>> = (0..program_inputs).map(|_| None).collect();
        for (index, child) in inputs.iter().enumerate() {
            let slot = input_slots[index];
            if let Some(dummy) = &dummies[index] {
                reads[index] = Some(TensorRead::from_tensor(dummy));
            } else if placeholders.contains(&index) {
                // bound from a donor below
            } else if let Some(data) = child.leaf_value() {
                reads[index] = Some(data.tensor_read().map_err(|error| {
                    Error::runtime_state_source("eager variant jvp", ErrorPhase::Execution, error)
                })?);
            } else {
                let value = saved[slot].expect("availability was checked while planning");
                reads[index] = Some(value.value.tensor_read()?);
            }
            if node.active_inputs[index] {
                let Some(program_slot) = fragment.tangent_inputs.get(index).copied().flatten()
                else {
                    continue;
                };
                let read = if slot == wrt_slot {
                    seed_read.clone()
                } else {
                    let Some(t) = tangents.get(slot) else {
                        return Ok(VariantResult::Unsupported);
                    };
                    TensorRead::from_tensor(t)
                };
                reads[program_slot] = Some(read);
            }
        }
        for &(out, input) in fragment.saved_outputs.iter() {
            let value = saved[base + out].expect("availability was checked while planning");
            reads[input] = Some(value.value.tensor_read()?);
        }
        for &(index, slot) in &donors {
            reads[index] = reads[slot].clone();
        }
        let reads = reads
            .into_iter()
            .enumerate()
            .map(|(index, read)| {
                read.ok_or_else(|| {
                    Error::Internal(format!("jvp fragment input {index} was not bound"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let prepared = local_prepared.get(
            ctx,
            std::ptr::from_ref::<JvpFragment>(fragment) as usize,
            &fragment.program,
            &fragment.prepared,
            &reads,
            &target,
        )?;
        let results = run_prepared_proved_on(&ctx.runtime, engine, prepared, &reads)?;
        drop(reads);
        drop(dummies);
        let mut results: Vec<Option<Tensor>> = results.into_iter().map(Some).collect();
        let mut take = |index: usize| {
            results
                .get_mut(index)
                .and_then(Option::take)
                .ok_or_else(|| {
                    Error::Internal(format!("jvp fragment output {index} is unavailable"))
                })
        };
        for out in 0..outputs {
            if let Some(index) = fragment.tangent_outputs[out] {
                tangents.insert(base + out, take(index)?);
            }
        }
    }
    Ok(match tangents.take(root_slot) {
        Some(tensor) => VariantResult::Value(tensor),
        None => VariantResult::Unsupported,
    })
}

/// Value-only single-target VJP (`no_grad` mode) over the per-variant path.
pub(crate) fn vjp_value_by_variants(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    output: &EagerTensor,
    wrt: &EagerTensor,
    cotangent: &EagerTensor,
) -> Result<VariantResult<Tensor>> {
    let (Some(root), Some(wrt_node)) = (output.semantic.as_ref(), wrt.semantic.as_ref()) else {
        return Ok(VariantResult::Inactive);
    };
    if !wrt_node.is_leaf() {
        return Ok(VariantResult::Inactive);
    }
    let wrt_set: HashSet<usize> = std::iter::once(wrt_node.node_id()).collect();
    let Some(walk) = post_order(root, &wrt_set) else {
        return Ok(VariantResult::Unsupported);
    };
    let Some(root_slot) = walk.slot_of(root) else {
        return Ok(VariantResult::Inactive);
    };
    if !walk.active[root_slot] {
        return Ok(VariantResult::Inactive);
    }
    let owned_seed;
    let seed_read = {
        let read = cotangent.retained_record().tensor_read()?;
        if super::read_is_engine_ready(&read, engine.target().allocation_domain()) {
            read
        } else {
            let session: &mut dyn Engine = &mut *engine;
            owned_seed = cotangent.duplicate_value_in_session(session)?;
            TensorRead::from_tensor(&owned_seed)
        }
    };
    match backward_by_variants(ctx, engine, output, &[wrt], seed_read)? {
        VariantBackward::Gradients(mut tensors) => {
            let tensor = tensors
                .pop()
                .ok_or_else(|| Error::Internal("variant VJP returned no gradient".into()))?;
            Ok(VariantResult::Value(tensor))
        }
        VariantBackward::Unsupported => Ok(VariantResult::Unsupported),
    }
}

// ---------------------------------------------------------------------------
// Recorded per-variant execution for higher-order eager AD (tenferro-rs#3235)
// ---------------------------------------------------------------------------

/// A live value during recorded op-by-op execution of a derived fragment.
///
/// Unused or `ShapeOnly` primal inputs whose handles were not saved carry only
/// their concrete `(dtype, shape)` (`value: None`, `semantic: None`) so shape
/// expressions (`BroadcastInDim`, `Reshape`, `ShapeOf`, `PadToMatch`,
/// `GatherDynamicSliceSizes`) resolve without allocating placeholder tensors.
#[derive(Clone)]
struct RecordedValue {
    value: Option<AdValueRecord>,
    shape: SmallShape,
    semantic: Option<SemanticValue>,
}

impl RecordedValue {
    fn concrete(value: AdValueRecord, semantic: SemanticValue) -> Self {
        let shape = SmallShape::from_slice(value.shape());
        Self {
            value: Some(value),
            shape,
            semantic: Some(semantic),
        }
    }

    fn shape_only(shape: &[usize]) -> Self {
        Self {
            value: None,
            shape: SmallShape::from_slice(shape),
            semantic: None,
        }
    }

    fn tensor_read(&self) -> Result<Option<TensorRead<'_>>> {
        match &self.value {
            Some(v) => v.tensor_read().map(Some),
            None => Ok(None),
        }
    }
}

/// Bind an eager seed (`cotangent` or `tangent`) as an independent unowned
/// leaf, preserving the independent-seed convention.
fn bind_independent_seed(
    engine: &mut dyn ExecutionEngine,
    seed: &EagerTensor,
) -> Result<RecordedValue> {
    let retained = {
        let read = seed.retained_record().tensor_read()?;
        if super::read_is_engine_ready(&read, engine.target().allocation_domain()) {
            seed.retained_record().clone()
        } else {
            let session: &mut dyn Engine = &mut *engine;
            RetainedValue::from_tensor(seed.duplicate_value_in_session(session)?)
        }
    };
    let semantic = SemanticValue::leaf(
        next_input_key(),
        retained.dtype(),
        retained.shape().len(),
        Arc::new(retained.clone()),
    );
    Ok(RecordedValue::concrete(retained, semantic))
}

fn eval_recorded_dim_exprs(exprs: &[DimExpr], inputs: &[&RecordedValue]) -> Result<Vec<usize>> {
    let shapes: Vec<&[usize]> = inputs.iter().map(|v| v.shape.as_slice()).collect();
    DimExpr::eval_all(exprs, &shapes).map_err(|err| Error::ShapeExpressionEvaluation {
        expression: format!("{exprs:?}"),
        cause: err.into(),
    })
}

fn record_op_outputs(
    ctx: &Arc<EagerRuntime>,
    op: StdTensorOp,
    inputs: &[&RecordedValue],
    outputs: Vec<AdValueRecord>,
) -> Result<Option<Vec<RecordedValue>>> {
    let mut sem_inputs = Vec::with_capacity(inputs.len());
    let mut res_inputs: Vec<(&SemanticValue, &AdValueRecord)> = Vec::with_capacity(inputs.len());
    for input in inputs {
        let (Some(sem), Some(val)) = (input.semantic.as_ref(), input.value.as_ref()) else {
            return Ok(None);
        };
        sem_inputs.push(sem.clone());
        res_inputs.push((sem, val));
    }
    let meta = if outputs.len() == 1 {
        OpOutputMeta::One(NodeOutputMeta {
            dtype: outputs[0].dtype(),
            shape: SmallShape::from_slice(outputs[0].shape()),
        })
    } else {
        OpOutputMeta::Many(
            outputs
                .iter()
                .map(|out| NodeOutputMeta {
                    dtype: out.dtype(),
                    shape: SmallShape::from_slice(out.shape()),
                })
                .collect::<Box<[_]>>(),
        )
    };
    let root_sem = SemanticValue::op_with_meta(
        op.clone(),
        SemanticInputs::from_vec(sem_inputs),
        meta,
        false,
    );
    super::residuals::save_recorded_node_residuals(
        ctx,
        &op,
        root_sem.node_arc(),
        &res_inputs,
        &outputs,
    )?;
    let node_arc = root_sem.node_arc();
    let recorded = outputs
        .into_iter()
        .enumerate()
        .map(|(out_idx, out_val)| {
            let sem = SemanticValue::from_node(Arc::clone(node_arc), out_idx as u8, false);
            RecordedValue::concrete(out_val, sem)
        })
        .collect();
    Ok(Some(recorded))
}

fn record_single_core_op(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    op: StdTensorOp,
    inputs: &[&RecordedValue],
) -> Result<Option<RecordedValue>> {
    let recorded = record_core_op(ctx, engine, op, inputs)?;
    Ok(recorded.and_then(|mut outputs| outputs.pop()))
}

/// Execute one core primitive and record its outputs, one or several.
fn record_core_op(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    op: StdTensorOp,
    inputs: &[&RecordedValue],
) -> Result<Option<Vec<RecordedValue>>> {
    let mut reads = Vec::with_capacity(inputs.len());
    for input in inputs {
        let Some(read) = input.tensor_read()? else {
            return Ok(None);
        };
        reads.push(read);
    }
    let tensors = match exec_multi_output_op(&op, &reads, &mut *engine)? {
        Some(tensors) => tensors,
        None => vec![exec_standard_op_on_tensor_reads_with_session(
            &op,
            &reads,
            &mut *engine,
        )?],
    };
    drop(reads);
    let outputs = tensors
        .into_iter()
        .map(RetainedValue::from_tensor)
        .collect();
    record_op_outputs(ctx, op, inputs, outputs)
}

fn record_constant_leaf(tensor: Tensor) -> RecordedValue {
    let retained = Arc::new(RetainedValue::from_tensor(tensor));
    let semantic = SemanticValue::leaf(
        next_input_key(),
        retained.dtype(),
        retained.shape().len(),
        Arc::clone(&retained),
    );
    RecordedValue::concrete((*retained).clone(), semantic)
}

/// Execute a derived fragment's `SemanticProgram` op-by-op on `engine`,
/// recording every executed operation as an ordinary eager `SemanticNode::Op`
/// with concrete output metadata and saved residuals.
///
/// Returns `Ok(None)` if an operation cannot be represented on this path so the
/// caller can fall back cleanly.
fn exec_recorded_fragment(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    program: &SemanticProgram,
    bound_inputs: Vec<RecordedValue>,
) -> Result<Option<Vec<Option<RecordedValue>>>> {
    let prog_inputs = program.inputs();
    if prog_inputs.len() != bound_inputs.len() {
        return Err(Error::Internal(format!(
            "recorded fragment expected {} inputs, got {}",
            prog_inputs.len(),
            bound_inputs.len()
        )));
    }
    let mut values: HashMap<ProgramValue, RecordedValue> =
        HashMap::with_capacity(prog_inputs.len() + program.operations().len());
    for (&prog_val, bound) in prog_inputs.iter().zip(bound_inputs) {
        values.insert(prog_val, bound);
    }

    for operation in program.operations() {
        let mut op_inputs: Vec<&RecordedValue> = Vec::with_capacity(operation.inputs().len());
        for input in operation.inputs() {
            let Some(val) = values.get(input) else {
                return Ok(None);
            };
            op_inputs.push(val);
        }

        let op_outputs: Vec<RecordedValue> = match operation.op() {
            SemanticOpRef::Core(CoreSemanticOp::Constant { dtype, bytes }) => {
                let op = StdTensorOp::Constant {
                    dtype: *dtype,
                    bytes: bytes.clone(),
                };
                let tensor = exec_standard_op_on_tensor_reads_with_session(&op, &[], &mut *engine)?;
                vec![record_constant_leaf(tensor)]
            }
            SemanticOpRef::Core(CoreSemanticOp::ShapeOf { axis }) => {
                let Some(first) = op_inputs.first() else {
                    return Ok(None);
                };
                let shape = first.shape.as_slice();
                if *axis >= shape.len() {
                    return Err(Error::TensorRuntime(
                        tenferro_tensor::Error::axis_out_of_bounds("ShapeOf", *axis, shape.len()),
                    ));
                }
                let host = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(
                    vec![],
                    vec![shape[*axis] as f64],
                )?);
                let session: &mut dyn Engine = &mut *engine;
                let uploaded = session
                    .upload_host_tensor(TensorRead::from_tensor(&host))
                    .map_err(Error::from)?;
                vec![record_constant_leaf(uploaded)]
            }
            SemanticOpRef::Core(CoreSemanticOp::BroadcastInDim { shape, dims }) => {
                let concrete_shape = eval_recorded_dim_exprs(shape, &op_inputs)?;
                let Some(data) = op_inputs.first().copied() else {
                    return Ok(None);
                };
                let Some(data_val) = data.value.as_ref() else {
                    return Ok(None);
                };
                let std_op = StdTensorOp::BroadcastInDim {
                    shape: DimExpr::from_concrete(&concrete_shape),
                    dims: dims.clone(),
                };
                let out_val = match data_val.broadcast_in_dim(&concrete_shape, dims) {
                    Ok(view) => view,
                    Err(_) => {
                        let read = data_val.tensor_read()?;
                        let tensor = exec_standard_op_on_tensor_reads_with_session(
                            &std_op,
                            &[read],
                            &mut *engine,
                        )?;
                        RetainedValue::from_tensor(tensor)
                    }
                };
                let Some(recorded) = record_op_outputs(ctx, std_op, &[data], vec![out_val])? else {
                    return Ok(None);
                };
                recorded
            }
            SemanticOpRef::Core(CoreSemanticOp::Reshape { to_shape }) => {
                let concrete_shape = eval_recorded_dim_exprs(to_shape, &op_inputs)?;
                let Some(data) = op_inputs.first().copied() else {
                    return Ok(None);
                };
                let Some(data_val) = data.value.as_ref() else {
                    return Ok(None);
                };
                let std_op = StdTensorOp::Reshape {
                    to_shape: DimExpr::from_concrete(&concrete_shape),
                };
                let out_val = match data_val.reshape(&concrete_shape) {
                    Ok(view) => view,
                    Err(_) => {
                        let read = data_val.tensor_read()?;
                        let tensor = exec_standard_op_on_tensor_reads_with_session(
                            &std_op,
                            &[read],
                            &mut *engine,
                        )?;
                        RetainedValue::from_tensor(tensor)
                    }
                };
                let Some(recorded) = record_op_outputs(ctx, std_op, &[data], vec![out_val])? else {
                    return Ok(None);
                };
                recorded
            }
            SemanticOpRef::Core(CoreSemanticOp::Transpose { perm }) => {
                let Some(data) = op_inputs.first().copied() else {
                    return Ok(None);
                };
                let Some(data_val) = data.value.as_ref() else {
                    return Ok(None);
                };
                let std_op = StdTensorOp::Transpose { perm: perm.clone() };
                let out_val = match data_val.transpose(perm) {
                    Ok(view) => view,
                    Err(_) => {
                        let read = data_val.tensor_read()?;
                        let tensor = exec_standard_op_on_tensor_reads_with_session(
                            &std_op,
                            &[read],
                            &mut *engine,
                        )?;
                        RetainedValue::from_tensor(tensor)
                    }
                };
                let Some(recorded) = record_op_outputs(ctx, std_op, &[data], vec![out_val])? else {
                    return Ok(None);
                };
                recorded
            }
            SemanticOpRef::Core(CoreSemanticOp::Slice(config)) => {
                let Some(data) = op_inputs.first().copied() else {
                    return Ok(None);
                };
                let Some(data_val) = data.value.as_ref() else {
                    return Ok(None);
                };
                let std_op = StdTensorOp::Slice(config.clone());
                let out_val = match data_val.slice(config) {
                    Ok(view) => view,
                    Err(_) => {
                        let read = data_val.tensor_read()?;
                        let tensor = exec_standard_op_on_tensor_reads_with_session(
                            &std_op,
                            &[read],
                            &mut *engine,
                        )?;
                        RetainedValue::from_tensor(tensor)
                    }
                };
                let Some(recorded) = record_op_outputs(ctx, std_op, &[data], vec![out_val])? else {
                    return Ok(None);
                };
                recorded
            }
            SemanticOpRef::Core(CoreSemanticOp::GatherDynamicSliceSizes {
                offset_dims,
                collapsed_slice_dims,
                start_index_map,
                index_vector_dim,
                slice_sizes,
            }) => {
                if op_inputs.len() < 2 {
                    return Ok(None);
                }
                let concrete_slice_sizes = eval_recorded_dim_exprs(slice_sizes, &op_inputs)?;
                let std_op = StdTensorOp::Gather(GatherConfig {
                    offset_dims: offset_dims.clone(),
                    collapsed_slice_dims: collapsed_slice_dims.clone(),
                    start_index_map: start_index_map.clone(),
                    index_vector_dim: *index_vector_dim,
                    slice_sizes: concrete_slice_sizes,
                });
                let Some(out) = record_single_core_op(ctx, engine, std_op, &op_inputs[..2])? else {
                    return Ok(None);
                };
                vec![out]
            }
            SemanticOpRef::Core(CoreSemanticOp::PadToMatch { axis }) => {
                if op_inputs.len() < 2 {
                    return Ok(None);
                }
                let data = op_inputs[0];
                let reference = op_inputs[1];
                let data_shape = data.shape.as_slice();
                let ref_shape = reference.shape.as_slice();
                if *axis >= data_shape.len() || *axis >= ref_shape.len() {
                    return Ok(None);
                }
                let current_size = data_shape[*axis];
                let target_size = ref_shape[*axis];
                if current_size >= target_size {
                    vec![data.clone()]
                } else {
                    let rank = data_shape.len();
                    let delta = target_size - current_size;
                    let Ok(high_pad) = i64::try_from(delta) else {
                        return Ok(None);
                    };
                    let mut high = vec![0i64; rank];
                    high[*axis] = high_pad;
                    let std_op = StdTensorOp::Pad(PadConfig {
                        edge_padding_low: vec![0i64; rank],
                        edge_padding_high: high,
                        interior_padding: vec![0i64; rank],
                    });
                    let Some(out) = record_single_core_op(ctx, engine, std_op, &[data])? else {
                        return Ok(None);
                    };
                    vec![out]
                }
            }
            SemanticOpRef::Core(CoreSemanticOp::RngSplit { algorithm, shape }) => {
                if op_inputs.is_empty() {
                    return Ok(None);
                }
                let concrete_shape = eval_recorded_dim_exprs(shape, &op_inputs)?;
                let std_op = StdTensorOp::RngSplit {
                    algorithm: *algorithm,
                    shape: DimExpr::from_concrete(&concrete_shape),
                };
                let Some(out) = record_single_core_op(ctx, engine, std_op, &op_inputs[..1])? else {
                    return Ok(None);
                };
                vec![out]
            }
            SemanticOpRef::Core(CoreSemanticOp::RngUniform {
                algorithm,
                dtype,
                shape,
            }) => {
                if op_inputs.is_empty() {
                    return Ok(None);
                }
                let concrete_shape = eval_recorded_dim_exprs(shape, &op_inputs)?;
                let std_op = StdTensorOp::RngUniform {
                    algorithm: *algorithm,
                    dtype: *dtype,
                    shape: DimExpr::from_concrete(&concrete_shape),
                };
                let Some(out) = record_single_core_op(ctx, engine, std_op, &op_inputs[..1])? else {
                    return Ok(None);
                };
                vec![out]
            }
            SemanticOpRef::Core(CoreSemanticOp::RngNormal {
                algorithm,
                dtype,
                shape,
            }) => {
                if op_inputs.is_empty() {
                    return Ok(None);
                }
                let concrete_shape = eval_recorded_dim_exprs(shape, &op_inputs)?;
                let std_op = StdTensorOp::RngNormal {
                    algorithm: *algorithm,
                    dtype: *dtype,
                    shape: DimExpr::from_concrete(&concrete_shape),
                };
                let Some(out) = record_single_core_op(ctx, engine, std_op, &op_inputs[..1])? else {
                    return Ok(None);
                };
                vec![out]
            }
            SemanticOpRef::Core(CoreSemanticOp::RngInteger {
                algorithm,
                dtype,
                shape,
            }) => {
                if op_inputs.len() < 3 {
                    return Ok(None);
                }
                let concrete_shape = eval_recorded_dim_exprs(shape, &op_inputs)?;
                let std_op = StdTensorOp::RngInteger {
                    algorithm: *algorithm,
                    dtype: *dtype,
                    shape: DimExpr::from_concrete(&concrete_shape),
                };
                let Some(out) = record_single_core_op(ctx, engine, std_op, &op_inputs[..3])? else {
                    return Ok(None);
                };
                vec![out]
            }
            SemanticOpRef::Core(core_op) => {
                let std_op = StdTensorOp::from(core_op);
                let Some(outputs) = record_core_op(ctx, engine, std_op, &op_inputs)? else {
                    return Ok(None);
                };
                outputs
            }
            SemanticOpRef::Extension(ext_op) => {
                let mut reads = Vec::with_capacity(op_inputs.len());
                for input in &op_inputs {
                    let Some(read) = input.tensor_read()? else {
                        return Ok(None);
                    };
                    reads.push(read);
                }
                let ext_arc = ext_op.clone_arc();
                let tensors =
                    crate::extension::exec_eager_extension_reads(ctx, engine, &ext_arc, &reads)?;
                drop(reads);
                let retained: Vec<AdValueRecord> = tensors
                    .into_iter()
                    .map(RetainedValue::from_tensor)
                    .collect();
                let Some(recorded) =
                    record_op_outputs(ctx, StdTensorOp::Extension(ext_arc), &op_inputs, retained)?
                else {
                    return Ok(None);
                };
                recorded
            }
            _ => return Ok(None),
        };

        if op_outputs.len() != operation.outputs().len() {
            return Err(Error::Internal(format!(
                "recorded fragment op produced {} outputs, expected {}",
                op_outputs.len(),
                operation.outputs().len()
            )));
        }
        for (&prog_out, recorded_out) in operation.outputs().iter().zip(op_outputs) {
            values.insert(prog_out, recorded_out);
        }
    }

    let outputs = program
        .outputs()
        .iter()
        .map(|out| values.get(out).cloned())
        .collect();
    Ok(Some(outputs))
}

fn finish_recorded_derivative(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    recorded: RecordedValue,
) -> Result<VariantResult<EagerTensor>> {
    let (Some(retained), Some(semantic)) = (recorded.value, recorded.semantic) else {
        return Ok(VariantResult::Unsupported);
    };
    // Preserve the col-major contiguous contract of `grad` / `vjp` / `jvp`
    // outputs so callers can inspect `result.value()?.as_slice()` directly
    // even when the last derivative op was a view (`Transpose`, `Slice`,
    // `BroadcastInDim`). Already-contiguous outputs incur zero copies.
    let retained = {
        let read = retained.tensor_read()?;
        if matches!(read.is_col_major_contiguous(), Ok(true)) {
            drop(read);
            retained
        } else {
            let session: &mut dyn Engine = &mut *engine;
            let contiguous = crate::eager_materialization::to_contiguous_read(session, read)
                .map_err(Error::from)?;
            RetainedValue::from_tensor(contiguous)
        }
    };
    let trace = Some(EagerTrace::from_semantic(&semantic));
    let tensor = EagerTensor::new_result_retained(
        Arc::clone(ctx),
        eager_val_key(),
        retained,
        true,
        trace,
        Some(semantic),
    )?;
    Ok(VariantResult::Value(tensor))
}

/// Recorded reverse pass (`grad` / `vjp` outside `no_grad`): shares variant
/// planning with [`backward_by_variants`] and executes each variant's derived
/// semantic program op-by-op as ordinary eager nodes.
pub(crate) fn vjp_recorded_by_variants(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    output: &EagerTensor,
    wrt: &EagerTensor,
    cotangent: &EagerTensor,
) -> Result<VariantResult<EagerTensor>> {
    let (Some(root), Some(wrt_node)) = (output.semantic.as_ref(), wrt.semantic.as_ref()) else {
        return Ok(VariantResult::Inactive);
    };
    if !wrt_node.is_leaf() {
        return Ok(VariantResult::Inactive);
    }
    let wrt_set: HashSet<usize> = std::iter::once(wrt_node.node_id()).collect();
    let Some(walk) = post_order(root, &wrt_set) else {
        return Ok(VariantResult::Unsupported);
    };
    let Some(root_slot) = walk.slot_of(root) else {
        return Ok(VariantResult::Inactive);
    };
    if !walk.active[root_slot] {
        return Ok(VariantResult::Inactive);
    }
    let Some(wrt_slot) = walk.slot_of(wrt_node) else {
        return Ok(VariantResult::Inactive);
    };
    if root_slot == wrt_slot {
        let seed_recorded = bind_independent_seed(engine, cotangent)?;
        return finish_recorded_derivative(ctx, engine, seed_recorded);
    }

    let saved_values = output
        .trace
        .as_ref()
        .map(EagerTrace::collect)
        .unwrap_or_default();
    let mut saved: Vec<Option<&SavedValue>> = vec![None; walk.slots()];
    for value in &saved_values {
        if let Some(slot) = walk.slot_of(&value.semantic) {
            saved[slot].get_or_insert(value);
        }
    }

    let target = ctx.ensure_engine(engine)?;
    let epoch = ctx.runtime.epoch().map_err(|source| {
        Error::runtime_state_source("eager recorded vjp", ErrorPhase::Execution, source)
    })?;

    let (snapshot, generation) = ctx.variant_table.snapshot()?;
    let mut pending = Pending::new(&ctx.variant_table, &snapshot, generation);
    let Some(plan) =
        plan_vjp_by_variants(ctx, &target, epoch, &walk, root_slot, &saved, &mut pending)?
    else {
        return Ok(VariantResult::Unsupported);
    };
    pending.finish()?;
    drop(pending);

    let seed_recorded = bind_independent_seed(engine, cotangent)?;
    let mut cotangents: SlotValues<RecordedValue> = SlotValues::new(walk.slots());

    for node in &plan {
        let parts = node.node.value.op_parts().expect("planned operation node");
        let base = node.node.base;
        let input_slots = walk.inputs(node.node);
        let fragment = &node.fragment;
        let program = fragment.program.program();
        let program_inputs = program.inputs().len();

        let mut bound: Vec<Option<RecordedValue>> = vec![None; program_inputs];
        for (index, child) in parts.inputs.iter().enumerate() {
            let entry = if let Some(data) = child.leaf_value() {
                RecordedValue::concrete((**data).clone(), child.clone())
            } else if let Some(sv) = saved[input_slots[index]] {
                RecordedValue::concrete(sv.value.clone(), child.clone())
            } else {
                let shape = value_shape(child).expect("planned input shape");
                RecordedValue::shape_only(shape)
            };
            bound[index] = Some(entry);
        }
        for (out, input) in fragment.cotangent_inputs.iter().enumerate() {
            let Some(input) = input else {
                continue;
            };
            if let Some(ct) = cotangents.take(base + out) {
                bound[*input] = Some(ct);
            } else if node.active_outputs[out] && base + out == root_slot {
                bound[*input] = Some(seed_recorded.clone());
            }
        }
        for &(out, input) in fragment.saved_outputs.iter() {
            let sv = saved[base + out].expect("availability was checked while planning");
            bound[input] = Some(RecordedValue::concrete(
                sv.value.clone(),
                node.node.value.at_output(out as u8),
            ));
        }
        let bound = bound
            .into_iter()
            .enumerate()
            .map(|(index, entry)| {
                entry.ok_or_else(|| {
                    Error::Internal(format!("recorded VJP fragment input {index} was not bound"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let Some(mut results) = exec_recorded_fragment(ctx, engine, program, bound)? else {
            return Ok(VariantResult::Unsupported);
        };
        for (index, &slot) in input_slots.iter().enumerate() {
            if !node.active_inputs[index] {
                continue;
            }
            let Some(output_index) = fragment.input_cotangents.get(index).copied().flatten() else {
                continue;
            };
            let Some(contribution) = results.get_mut(output_index).and_then(Option::take) else {
                return Err(Error::Internal(format!(
                    "recorded VJP fragment output {output_index} is unavailable"
                )));
            };
            let accumulated = match cotangents.take(slot) {
                Some(existing) => {
                    let Some(summed) = record_single_core_op(
                        ctx,
                        engine,
                        StdTensorOp::Add,
                        &[&existing, &contribution],
                    )?
                    else {
                        return Ok(VariantResult::Unsupported);
                    };
                    summed
                }
                None => contribution,
            };
            cotangents.insert(slot, accumulated);
        }
    }

    match cotangents.take(wrt_slot) {
        Some(gradient) => finish_recorded_derivative(ctx, engine, gradient),
        None => Ok(VariantResult::Unsupported),
    }
}

/// Recorded forward pass (`jvp` outside `no_grad`): shares variant planning
/// with [`jvp_by_variants`] and executes each variant's derived semantic
/// program op-by-op as ordinary eager nodes.
pub(crate) fn jvp_recorded_by_variants(
    ctx: &Arc<EagerRuntime>,
    engine: &mut dyn ExecutionEngine,
    output: &EagerTensor,
    wrt: &EagerTensor,
    tangent: &EagerTensor,
) -> Result<VariantResult<EagerTensor>> {
    let (Some(root), Some(wrt_node)) = (output.semantic.as_ref(), wrt.semantic.as_ref()) else {
        return Ok(VariantResult::Inactive);
    };
    if !wrt_node.is_leaf() {
        return Ok(VariantResult::Inactive);
    }
    let wrt_set: HashSet<usize> = std::iter::once(wrt_node.node_id()).collect();
    let Some(walk) = post_order(root, &wrt_set) else {
        return Ok(VariantResult::Unsupported);
    };
    let Some(root_slot) = walk.slot_of(root) else {
        return Ok(VariantResult::Inactive);
    };
    if !walk.active[root_slot] {
        return Ok(VariantResult::Inactive);
    }
    let Some(wrt_slot) = walk.slot_of(wrt_node) else {
        return Ok(VariantResult::Inactive);
    };
    if root_slot == wrt_slot {
        let seed_recorded = bind_independent_seed(engine, tangent)?;
        return finish_recorded_derivative(ctx, engine, seed_recorded);
    }

    let saved_values = output
        .trace
        .as_ref()
        .map(EagerTrace::collect)
        .unwrap_or_default();
    let mut saved: Vec<Option<&SavedValue>> = vec![None; walk.slots()];
    for value in &saved_values {
        if let Some(slot) = walk.slot_of(&value.semantic) {
            saved[slot].get_or_insert(value);
        }
    }

    let target = ctx.ensure_engine(engine)?;
    let epoch = ctx.runtime.epoch().map_err(|source| {
        Error::runtime_state_source("eager recorded jvp", ErrorPhase::Execution, source)
    })?;

    let (snapshot, generation) = ctx.variant_table.snapshot()?;
    let mut pending = Pending::new(&ctx.variant_table, &snapshot, generation);
    let Some(plan) = plan_jvp_by_variants(
        ctx,
        &target,
        epoch,
        &walk,
        root_slot,
        wrt_slot,
        &saved,
        &mut pending,
    )?
    else {
        return Ok(VariantResult::Unsupported);
    };
    pending.finish()?;
    drop(pending);

    let seed_recorded = bind_independent_seed(engine, tangent)?;
    let mut tangents: SlotValues<RecordedValue> = SlotValues::new(walk.slots());

    for node in &plan {
        let parts = node.node.value.op_parts().expect("planned operation node");
        let (inputs, outputs) = (parts.inputs, parts.outputs as usize);
        let base = node.node.base;
        let input_slots = walk.inputs(node.node);
        let fragment = &node.fragment;
        let program = fragment.program.program();
        let program_inputs = program.inputs().len();

        let mut bound: Vec<Option<RecordedValue>> = vec![None; program_inputs];
        for (index, child) in inputs.iter().enumerate() {
            let slot = input_slots[index];
            let entry = if let Some(data) = child.leaf_value() {
                RecordedValue::concrete((**data).clone(), child.clone())
            } else if let Some(sv) = saved[slot] {
                RecordedValue::concrete(sv.value.clone(), child.clone())
            } else {
                let shape = value_shape(child).expect("planned input shape");
                RecordedValue::shape_only(shape)
            };
            bound[index] = Some(entry);
            if node.active_inputs[index] {
                let Some(program_slot) = fragment.tangent_inputs.get(index).copied().flatten()
                else {
                    continue;
                };
                let tan = if slot == wrt_slot {
                    seed_recorded.clone()
                } else {
                    let Some(t) = tangents.get(slot) else {
                        return Ok(VariantResult::Unsupported);
                    };
                    t.clone()
                };
                bound[program_slot] = Some(tan);
            }
        }
        for &(out, input) in fragment.saved_outputs.iter() {
            let sv = saved[base + out].expect("availability was checked while planning");
            bound[input] = Some(RecordedValue::concrete(
                sv.value.clone(),
                node.node.value.at_output(out as u8),
            ));
        }
        let bound = bound
            .into_iter()
            .enumerate()
            .map(|(index, entry)| {
                entry.ok_or_else(|| {
                    Error::Internal(format!("recorded JVP fragment input {index} was not bound"))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let Some(mut results) = exec_recorded_fragment(ctx, engine, program, bound)? else {
            return Ok(VariantResult::Unsupported);
        };
        for out in 0..outputs {
            if let Some(index) = fragment.tangent_outputs[out] {
                let Some(tangent_val) = results.get_mut(index).and_then(Option::take) else {
                    return Err(Error::Internal(format!(
                        "recorded JVP fragment output {index} is unavailable"
                    )));
                };
                tangents.insert(base + out, tangent_val);
            }
        }
    }

    match tangents.take(root_slot) {
        Some(tangent_val) => finish_recorded_derivative(ctx, engine, tangent_val),
        None => Ok(VariantResult::Unsupported),
    }
}

#[cfg(test)]
mod pending_tests {
    use super::*;
    use tenferro_cpu::CpuEngine;

    fn key(ctx: &Arc<EagerRuntime>, direction: Direction) -> VariantKey {
        let mut engine = CpuEngine::serial();
        let target = ctx.ensure_engine(&mut engine).unwrap();
        VariantKey {
            direction,
            op: StdTensorOp::Exp,
            inputs: vec![(DType::F64, 1)].into_boxed_slice(),
            active_inputs: 1,
            active_outputs: 1,
            shapes: None,
            epoch: ctx.runtime.epoch().unwrap(),
            target,
        }
    }

    /// A plan that stops early (an `Unsupported` return, an error) still
    /// publishes what it derived, so a negative entry is derived once, not on
    /// every backward.
    #[test]
    fn dropping_a_plan_publishes_its_derivations() {
        let ctx = EagerRuntime::new().unwrap();
        let (snapshot, generation) = ctx.variant_table.snapshot().unwrap();
        {
            let mut pending = Pending::new(&ctx.variant_table, &snapshot, generation);
            assert!(pending.probe(&key(&ctx, Direction::Vjp)).is_none());
            pending.store(key(&ctx, Direction::Vjp), TableEntry::Unsupported);
            assert!(matches!(
                pending.probe(&key(&ctx, Direction::Vjp)),
                Some(EntryRef::Owned(TableEntry::Unsupported))
            ));
        } // dropped without `finish`: an early return
        let stats = ctx.variant_table.stats().unwrap();
        assert_eq!((stats.entries, stats.hits, stats.misses), (1, 1, 1));
        assert!(snapshot.is_empty(), "the held snapshot did not change");
        let (later, generation) = ctx.variant_table.snapshot().unwrap();
        let mut pending = Pending::new(&ctx.variant_table, &later, generation);
        assert!(matches!(
            pending.probe(&key(&ctx, Direction::Vjp)),
            Some(EntryRef::Shared(TableEntry::Unsupported))
        ));
        assert!(pending.probe(&key(&ctx, Direction::Jvp)).is_none());
    }

    /// A snapshot that a backward holds is never changed by a later publish, an
    /// eviction or a clear; those affect only what is published afterwards.
    #[test]
    fn a_held_snapshot_is_immutable_across_publish_evict_and_clear() {
        let ctx = EagerRuntime::new().unwrap();
        let (empty, generation) = ctx.variant_table.snapshot().unwrap();
        let mut pending = Pending::new(&ctx.variant_table, &empty, generation);
        pending.store(key(&ctx, Direction::Vjp), TableEntry::Unsupported);
        pending.store(key(&ctx, Direction::Jvp), TableEntry::Unsupported);
        pending.finish().unwrap();
        let (held, _) = ctx.variant_table.snapshot().unwrap();
        assert_eq!((empty.len(), held.len()), (0, 2));
        assert!(ctx
            .variant_table
            .get(&key(&ctx, Direction::Vjp))
            .unwrap()
            .is_some());
        assert_eq!(ctx.variant_table.lookups(), 1, "the test helper counts");
        ctx.variant_table.set_limit_for_test(1).unwrap();
        assert_eq!(held.len(), 2, "eviction does not reach a held snapshot");
        assert_eq!(ctx.variant_table.stats().unwrap().entries, 1);
        ctx.clear_caches().unwrap();
        assert_eq!(held.len(), 2, "clear does not reach a held snapshot");
        assert_eq!(ctx.variant_table.stats().unwrap().entries, 0);
    }

    /// A backward that planned before `clear_caches` does not republish into
    /// the cleared table.
    #[test]
    fn a_plan_that_straddles_a_clear_does_not_publish() {
        let ctx = EagerRuntime::new().unwrap();
        let (snapshot, generation) = ctx.variant_table.snapshot().unwrap();
        let mut pending = Pending::new(&ctx.variant_table, &snapshot, generation);
        pending.store(key(&ctx, Direction::Vjp), TableEntry::Unsupported);
        ctx.clear_caches().unwrap();
        pending.finish().unwrap();
        assert_eq!(ctx.variant_table.stats().unwrap().entries, 0);
    }
}

#[cfg(test)]
mod walk_tests {
    use super::*;
    use tenferro_ops::input_key::TensorInputKey;
    use tenferro_runtime::ad_support::RetainedValue;

    fn leaf(id: u64) -> SemanticValue {
        let data = Arc::new(RetainedValue::from_tensor(
            Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap(),
        ));
        SemanticValue::leaf(TensorInputKey::User { id }, DType::F64, 1, data)
    }

    /// Every value of the walked graph gets one dense slot in post-order, the
    /// outputs of a node are consecutive, a shared child is numbered once, and
    /// activity follows reachability of the requested leaves.
    #[test]
    fn the_walk_numbers_values_densely_in_post_order() {
        let x = leaf(1);
        let c = leaf(2);
        // A three-output node over `x`, then `a = out1 * out2`, `b = a + c`,
        // `root = a * b` (`a` is shared by `b` and `root`).
        let split = SemanticValue::op(StdTensorOp::Mul, vec![x.clone()].into_boxed_slice(), 3);
        let a = SemanticValue::op(
            StdTensorOp::Mul,
            vec![split.at_output(1), split.at_output(2)].into_boxed_slice(),
            1,
        );
        let b = SemanticValue::op(
            StdTensorOp::Add,
            vec![a.clone(), c.clone()].into_boxed_slice(),
            1,
        );
        let root = SemanticValue::op(
            StdTensorOp::Mul,
            vec![a.clone(), b.clone()].into_boxed_slice(),
            1,
        );
        let wrt: HashSet<usize> = std::iter::once(x.node_id()).collect();
        let walk = post_order(&root, &wrt).expect("no recorded program");

        // x, split (3 values), a, c, b, root.
        assert_eq!(walk.slots(), 8);
        let slot = |value: &SemanticValue| walk.slot_of(value).unwrap();
        assert_eq!(slot(&x), 0);
        assert_eq!(
            (
                slot(&split),
                slot(&split.at_output(1)),
                slot(&split.at_output(2))
            ),
            (1, 2, 3)
        );
        assert_eq!((slot(&a), slot(&c), slot(&b), slot(&root)), (4, 5, 6, 7));
        let nodes: Vec<usize> = walk.nodes.iter().map(|node| node.base).collect();
        assert_eq!(nodes, [1, 4, 6, 7], "operation nodes only, inputs first");
        assert_eq!(walk.inputs(&walk.nodes[1]), &[2, 3]);
        assert_eq!(walk.inputs(&walk.nodes[3]), &[4, 6]);
        assert_eq!(
            walk.active,
            [true, true, true, true, true, false, true, true],
            "only the constant `c` is inactive"
        );
    }
}
