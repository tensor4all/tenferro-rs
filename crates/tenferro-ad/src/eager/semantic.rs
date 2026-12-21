//! Private record of eager semantic op applications.
//!
//! An [`EagerTensor`](super::EagerTensor) carries an immutable reference into this
//! record. Nothing here infers metadata, decides identity or lowers to execution:
//! the record is replayed into one [`SemanticProgramBuilder`] when a backward pass
//! needs the canonical program, so metadata, shape guards and semantic identity
//! stay owned by the program builder alone.
//!
//! A value is a node plus one of its outputs, because one recorded operation can
//! produce several values (three for an SVD) and edges and residual identities
//! have to name the value, not the operation.

use std::collections::{HashMap, HashSet};
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use computegraph::ValueKey;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::input_key::TensorInputKey;
use tenferro_ops::shape_extent::ShapeExtent;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_runtime::ad_support::RetainedValue;
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramValue, SemanticOpRef, SemanticProgramBuilder,
};
use tenferro_runtime::ErrorPhase;
use tenferro_tensor::DType;

use super::residuals::EagerTrace;
use crate::error::{Error, Result};

/// Compact concrete shape storage: inline up to 4 dimensions without a heap
/// allocation, spilling to `Box<[usize]>` for higher-rank tensors
/// (`tenferro-rs#3145`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SmallShape {
    Inline { len: u8, dims: [usize; 4] },
    Heap(Box<[usize]>),
}

impl SmallShape {
    #[inline]
    pub(crate) fn from_slice(slice: &[usize]) -> Self {
        if slice.len() <= 4 {
            let mut dims = [0usize; 4];
            dims[..slice.len()].copy_from_slice(slice);
            Self::Inline {
                len: slice.len() as u8,
                dims,
            }
        } else {
            Self::Heap(slice.into())
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { len, dims } => &dims[..usize::from(*len)],
            Self::Heap(slice) => slice,
        }
    }
}

impl From<&[usize]> for SmallShape {
    #[inline]
    fn from(slice: &[usize]) -> Self {
        Self::from_slice(slice)
    }
}

impl Deref for SmallShape {
    type Target = [usize];

    #[inline]
    fn deref(&self) -> &[usize] {
        self.as_slice()
    }
}

/// Inline storage for the semantic inputs of an operation node: arity 0–2
/// stay inline with zero heap allocation (`tenferro-rs#3145`).
pub(crate) enum SemanticInputs {
    Empty,
    One([SemanticValue; 1]),
    Two([SemanticValue; 2]),
    Many(Box<[SemanticValue]>),
}

impl SemanticInputs {
    #[inline]
    pub(crate) fn from_vec(mut inputs: Vec<SemanticValue>) -> Self {
        match inputs.len() {
            0 => Self::Empty,
            1 => Self::One([inputs.pop().expect("len 1")]),
            2 => {
                let second = inputs.pop().expect("len 2");
                let first = inputs.pop().expect("len 2");
                Self::Two([first, second])
            }
            _ => Self::Many(inputs.into_boxed_slice()),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn from_boxed_slice(inputs: Box<[SemanticValue]>) -> Self {
        if inputs.is_empty() {
            Self::Empty
        } else {
            Self::Many(inputs)
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[SemanticValue] {
        match self {
            Self::Empty => &[],
            Self::One(one) => one.as_slice(),
            Self::Two(two) => two.as_slice(),
            Self::Many(many) => many,
        }
    }
}

/// Inline storage for the concrete output metadata of an operation node:
/// single-output ops avoid allocating `Box<[NodeOutputMeta]>` (`tenferro-rs#3145`).
pub(crate) enum OpOutputMeta {
    #[cfg(test)]
    None,
    One(NodeOutputMeta),
    Many(Box<[NodeOutputMeta]>),
}

impl OpOutputMeta {
    #[inline]
    pub(crate) fn as_slice(&self) -> Option<&[NodeOutputMeta]> {
        match self {
            #[cfg(test)]
            Self::None => None,
            Self::One(one) => Some(std::slice::from_ref(one)),
            Self::Many(many) => Some(many),
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            #[cfg(test)]
            Self::None => 0,
            Self::One(_) => 1,
            Self::Many(many) => many.len(),
        }
    }
}

/// Which semantic value a residual entry stored inside [`SemanticNode::Op`]
/// refers to.
///
/// Storing an output index instead of `Arc<SemanticNode>` prevents a self-cycle
/// while keeping the residual payload owned by the op node itself
/// (`tenferro-rs#3145`).
pub(crate) enum SavedTarget {
    /// Input `index` of this operation node (matches `self.inputs[index]`).
    Input(u8),
    /// Output `index` of this operation node (reconstructed from the node `Arc`
    /// during collection, so no strong self-reference exists).
    Output(u8),
    /// An input whose recorded semantic edge differs from `self.inputs[index]`
    /// (for example due to an inserted dtype-promotion `Convert` or `Concatenate`
    /// `Reshape`). Always strictly older than this node, so acyclic.
    External(Box<SemanticValue>),
}

/// One residual tensor saved on a [`SemanticNode::Op`].
pub(crate) struct NodeSavedValue {
    pub(crate) target: SavedTarget,
    pub(crate) value: RetainedValue,
}

/// Inline storage for the residuals declared by one operation node: 0–2 saved
/// tensors allocate nothing on the heap (`tenferro-rs#3145`).
pub(crate) enum NodeSavedValues {
    Empty,
    One(NodeSavedValue),
    Two([NodeSavedValue; 2]),
    Many(Box<[NodeSavedValue]>),
}

impl NodeSavedValues {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[NodeSavedValue] {
        match self {
            Self::Empty => &[],
            Self::One(one) => std::slice::from_ref(one),
            Self::Two(two) => two.as_slice(),
            Self::Many(many) => many,
        }
    }
}

/// One immutable node of the eager semantic record.
// `SemanticNode` is always allocated inside `Arc<SemanticNode>`, and `Op` is the
// hot variant created on every tracked eager operation. Boxing `Op` or its inline
// inputs/metadata/residuals would add heap allocations back on the hot path
// (`tenferro-rs#3145`), whereas `Leaf` is created only once per input variable.
#[allow(clippy::large_enum_variant)]
pub(crate) enum SemanticNode {
    /// A bound leaf: an eager leaf value or an untracked input used as a constant.
    Leaf {
        /// Identifier of this leaf inside every program that replays it.
        key: TensorInputKey,
        dtype: DType,
        rank: usize,
        data: Arc<RetainedValue>,
        /// The eager value that owns this leaf, when it is a user leaf with a
        /// gradient slot. Lets `backward` look up reachable leaves directly
        /// instead of sweeping every live slot (tenferro-rs#2780).
        owner: Option<ValueKey<StdTensorOp>>,
    },
    /// One applied semantic operation.
    Op {
        op: StdTensorOp,
        inputs: SemanticInputs,
        outputs: u8,
        /// Concrete dtype and shape of each output, known when the op was
        /// recorded. `OpOutputMeta::None` for ops recorded without eager
        /// execution (tests).
        meta: OpOutputMeta,
        /// Declared forward residuals retained for backward replay, stored
        /// directly on the op node to avoid a second `Arc<ResidualNode>` per op.
        saved: OnceLock<NodeSavedValues>,
    },
    /// A frozen program whose inputs are recorded values.
    ///
    /// Recorded for derivative results, so a second-order backward can replay the
    /// derivative program instead of rebuilding a graph for it.
    Program {
        frozen: Arc<FrozenProgram>,
        inputs: Box<[SemanticValue]>,
        /// Optional residual trace carried from the primal output for higher-order AD.
        primal_trace: Option<EagerTrace>,
    },
}

/// Concrete dtype and shape of one recorded output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NodeOutputMeta {
    pub(crate) dtype: DType,
    pub(crate) shape: SmallShape,
}

/// The parts of a recorded operation node, for a per-node reverse walk.
pub(crate) struct OpParts<'a> {
    pub(crate) op: &'a StdTensorOp,
    pub(crate) inputs: &'a [SemanticValue],
    pub(crate) outputs: u8,
    pub(crate) meta: Option<&'a [NodeOutputMeta]>,
}

/// Metadata of one bound leaf, without its retained data.
pub(crate) type LeafParts = (TensorInputKey, DType, usize, Option<ValueKey<StdTensorOp>>);

/// One value of the eager semantic record: a node and one of its outputs.
#[derive(Clone)]
pub(crate) struct SemanticValue {
    node: Arc<SemanticNode>,
    output: u8,
    /// Whether this value's symbolic shape is fully concrete.
    ///
    /// Eager recording appends operations without shape hints, so an operation
    /// output is never concrete there; only a reshape to constant extents, a cast
    /// of a concrete value, and a program output with exact metadata are. This
    /// mirrors the shape-hint test the previous graph carrier used when it
    /// exactified `Concatenate` inputs.
    concrete: bool,
}

impl std::fmt::Debug for SemanticValue {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SemanticValue")
            .field("node", &self.node_id())
            .field("output", &self.output)
            .field("concrete", &self.concrete)
            .finish()
    }
}

impl SemanticValue {
    /// Record a bound leaf.
    pub(crate) fn leaf(
        key: TensorInputKey,
        dtype: DType,
        rank: usize,
        data: Arc<RetainedValue>,
    ) -> Self {
        Self {
            node: Arc::new(SemanticNode::Leaf {
                key,
                dtype,
                rank,
                data,
                owner: None,
            }),
            output: 0,
            concrete: false,
        }
    }

    /// Record a leaf owned by the eager value `owner`.
    pub(crate) fn leaf_for_value(
        key: TensorInputKey,
        dtype: DType,
        rank: usize,
        data: Arc<RetainedValue>,
        owner: ValueKey<StdTensorOp>,
    ) -> Self {
        Self {
            node: Arc::new(SemanticNode::Leaf {
                key,
                dtype,
                rank,
                data,
                owner: Some(owner),
            }),
            output: 0,
            concrete: false,
        }
    }

    /// Borrow this leaf's key, dtype, rank and owner without its data.
    pub(crate) fn leaf_parts(&self) -> Option<LeafParts> {
        match self.node.as_ref() {
            SemanticNode::Leaf {
                key,
                dtype,
                rank,
                owner,
                ..
            } => Some((key.clone(), *dtype, *rank, owner.clone())),
            _ => None,
        }
    }

    /// Rebuild a leaf from [`Self::leaf_parts`] and a retained value.
    pub(crate) fn leaf_from_parts(parts: LeafParts, data: Arc<RetainedValue>) -> Self {
        let (key, dtype, rank, owner) = parts;
        match owner {
            Some(owner) => Self::leaf_for_value(key, dtype, rank, data, owner),
            None => Self::leaf(key, dtype, rank, data),
        }
    }

    /// Record one applied operation with its output count.
    ///
    /// Only the test-side graph recording builds a node without concrete output
    /// metadata; the eager path always has it (`#2780` item 4).
    #[cfg(test)]
    pub(crate) fn op(op: StdTensorOp, inputs: Box<[SemanticValue]>, outputs: usize) -> Self {
        Self::op_with_concreteness(op, inputs, outputs, false)
    }

    /// Record one applied operation whose symbolic shape is known to be concrete.
    #[cfg(test)]
    pub(crate) fn op_with_concreteness(
        op: StdTensorOp,
        inputs: Box<[SemanticValue]>,
        outputs: usize,
        concrete: bool,
    ) -> Self {
        debug_assert!(outputs > 0 && outputs <= u8::MAX as usize);
        Self {
            node: Arc::new(SemanticNode::Op {
                op,
                inputs: SemanticInputs::from_boxed_slice(inputs),
                outputs: outputs as u8,
                meta: OpOutputMeta::None,
                saved: OnceLock::new(),
            }),
            output: 0,
            concrete,
        }
    }

    /// Record one applied operation together with the concrete metadata of its
    /// outputs (one entry per output).
    pub(crate) fn op_with_meta(
        op: StdTensorOp,
        inputs: SemanticInputs,
        meta: OpOutputMeta,
        concrete: bool,
    ) -> Self {
        let outputs = meta.len();
        debug_assert!(outputs > 0 && outputs <= u8::MAX as usize);
        Self {
            node: Arc::new(SemanticNode::Op {
                op,
                inputs,
                outputs: outputs as u8,
                meta,
                saved: OnceLock::new(),
            }),
            output: 0,
            concrete,
        }
    }

    /// Construct a value pointing to `output` of an existing semantic node.
    #[inline]
    pub(crate) fn from_node(node: Arc<SemanticNode>, output: u8, concrete: bool) -> Self {
        Self {
            node,
            output,
            concrete,
        }
    }

    /// Borrow this value's underlying node `Arc`.
    #[inline]
    pub(crate) fn node_arc(&self) -> &Arc<SemanticNode> {
        &self.node
    }

    /// Consume this value and return its node `Arc`, output index, and concreteness.
    #[inline]
    pub(crate) fn into_node_parts(self) -> (Arc<SemanticNode>, u8, bool) {
        (self.node, self.output, self.concrete)
    }

    /// Strong reference count of this value's underlying node.
    #[inline]
    pub(crate) fn node_strong_count(&self) -> usize {
        Arc::strong_count(&self.node)
    }

    /// The operation parts of this value's node, or `None` for a leaf or a
    /// recorded program.
    pub(crate) fn op_parts(&self) -> Option<OpParts<'_>> {
        match self.node.as_ref() {
            SemanticNode::Op {
                op,
                inputs,
                outputs,
                meta,
                ..
            } => Some(OpParts {
                op,
                inputs: inputs.as_slice(),
                outputs: *outputs,
                meta: meta.as_slice(),
            }),
            _ => None,
        }
    }

    /// The bound data of a leaf value.
    pub(crate) fn leaf_value(&self) -> Option<&Arc<RetainedValue>> {
        match self.node.as_ref() {
            SemanticNode::Leaf { data, .. } => Some(data),
            _ => None,
        }
    }

    /// The output index of this value within its node.
    pub(crate) fn output_index(&self) -> u8 {
        self.output
    }

    /// Whether this value's node is a recorded program (not an op or leaf).
    pub(crate) fn is_program(&self) -> bool {
        matches!(self.node.as_ref(), SemanticNode::Program { .. })
    }

    /// The recorded children of this value's node.
    pub(crate) fn child_values(&self) -> &[SemanticValue] {
        self.children()
    }

    /// Record a frozen program over recorded inputs and an optional primal
    /// residual trace for higher-order backward replay.
    pub(crate) fn program(
        frozen: Arc<FrozenProgram>,
        output: usize,
        inputs: Box<[SemanticValue]>,
        primal_trace: Option<EagerTrace>,
    ) -> Self {
        debug_assert!(output < frozen.program.outputs().len());
        let concrete = program_output_is_concrete(&frozen, output);
        Self {
            node: Arc::new(SemanticNode::Program {
                frozen,
                inputs,
                primal_trace,
            }),
            output: output as u8,
            concrete,
        }
    }

    /// Return whether this value's symbolic shape is fully concrete.
    pub(crate) fn is_concrete_shape(&self) -> bool {
        self.concrete
    }

    /// Return whether this value is a leaf.
    pub(crate) fn is_leaf(&self) -> bool {
        matches!(self.node.as_ref(), SemanticNode::Leaf { .. })
    }

    /// Stable identity of this value for deduplication and reachability.
    pub(crate) fn identity(&self) -> (usize, u8) {
        (self.node_id(), self.output)
    }

    /// Whether another semantic value (for example a recorded operation's
    /// input) shares this value's node.
    pub(crate) fn node_is_shared(&self) -> bool {
        Arc::strong_count(&self.node) > 1
    }

    /// Stable identity of this value's node.
    pub(crate) fn node_id(&self) -> usize {
        Arc::as_ptr(&self.node) as usize
    }

    /// Return the child values this value depends on directly.
    fn children(&self) -> &[SemanticValue] {
        match self.node.as_ref() {
            SemanticNode::Leaf { .. } => &[],
            SemanticNode::Op { inputs, .. } => inputs.as_slice(),
            SemanticNode::Program { inputs, .. } => inputs,
        }
    }

    /// Return a copy of this value with another output index.
    pub(crate) fn at_output(&self, output: u8) -> Self {
        Self {
            node: Arc::clone(&self.node),
            output,
            concrete: self.concrete,
        }
    }
}

fn program_output_is_concrete(frozen: &FrozenProgram, output: usize) -> bool {
    let Some(value) = frozen.program.outputs().get(output).copied() else {
        return false;
    };
    let Ok(metadata) = frozen.program.value_metadata(value) else {
        return false;
    };
    metadata
        .shape()
        .iter()
        .all(|extent| matches!(extent, ShapeExtent::Exact(DimExpr::Const(_))))
}

/// Inputs and outputs of one replayed program.
pub(crate) struct ReplayedProgram {
    frozen: FrozenProgram,
    /// Leaves in program input order; index `i` is program input `i`.
    leaves: Vec<SemanticValue>,
    /// Recorded data of each leaf, parallel to `leaves`.
    data: Vec<Arc<RetainedValue>>,
    /// Program input index per leaf node identity.
    leaf_inputs: HashMap<usize, usize>,
    /// Program output index per requested root.
    outputs: Vec<usize>,
}

impl ReplayedProgram {
    /// Borrow the frozen semantic program.
    pub(crate) fn frozen(&self) -> &FrozenProgram {
        &self.frozen
    }

    /// Borrow the replayed leaves in program input order.
    pub(crate) fn leaves(&self) -> &[SemanticValue] {
        &self.leaves
    }

    /// Borrow the recorded data of each replayed leaf, parallel to [`leaves`](Self::leaves).
    pub(crate) fn leaf_data(&self) -> &[Arc<RetainedValue>] {
        &self.data
    }

    /// Return the program input index of a leaf value.
    pub(crate) fn input_index_of(&self, value: &SemanticValue) -> Option<usize> {
        if !value.is_leaf() {
            return None;
        }
        self.leaf_inputs.get(&value.node_id()).copied()
    }

    /// Borrow the program output indices of the requested roots.
    pub(crate) fn outputs(&self) -> &[usize] {
        &self.outputs
    }
}

/// Replay the recorded closure of `roots` into one semantic program.
///
/// The program's inputs are the reachable leaves in first-visit order, each bound
/// to its recorded data, and its outputs are `roots` in order.
pub(crate) fn replay(roots: &[SemanticValue]) -> Result<ReplayedProgram> {
    let mut builder = ReplayBuilder {
        builder: SemanticProgramBuilder::new(),
        values: HashMap::new(),
        leaves: Vec::new(),
        data: Vec::new(),
        leaf_inputs: HashMap::new(),
    };
    let mut outputs = Vec::with_capacity(roots.len());
    for root in roots {
        outputs.push(builder.emit(root)?);
    }
    let frozen = builder.builder.finish(&outputs).map_err(|source| {
        Error::runtime_state_source("eager semantic replay", ErrorPhase::GraphBuild, source)
    })?;
    Ok(ReplayedProgram {
        frozen,
        leaves: builder.leaves,
        data: builder.data,
        leaf_inputs: builder.leaf_inputs,
        outputs: (0..outputs.len()).collect(),
    })
}

struct ReplayBuilder {
    builder: SemanticProgramBuilder,
    values: HashMap<(usize, u8), ProgramValue>,
    leaves: Vec<SemanticValue>,
    data: Vec<Arc<RetainedValue>>,
    leaf_inputs: HashMap<usize, usize>,
}

impl ReplayBuilder {
    fn emit(&mut self, value: &SemanticValue) -> Result<ProgramValue> {
        if let Some(&emitted) = self.values.get(&value.identity()) {
            return Ok(emitted);
        }
        match value.node.as_ref() {
            SemanticNode::Leaf {
                key,
                dtype,
                rank,
                data,
                ..
            } => {
                let index = self.leaves.len();
                let shape = (0..*rank).map(|axis| DimExpr::InputDim {
                    input_idx: index,
                    axis,
                });
                let spec = tenferro_runtime::program::ProgramInputSpec::new(*dtype, shape);
                let input = self.builder.input(spec).map_err(build_error)?;
                self.builder
                    .bind_input_retained(input, Arc::clone(data))
                    .map_err(build_error)?;
                let _ = key;
                self.leaf_inputs.insert(value.node_id(), index);
                self.leaves.push(value.clone());
                self.data.push(Arc::clone(data));
                self.values.insert(value.identity(), input);
                Ok(input)
            }
            SemanticNode::Op { op, outputs, .. } => {
                let inputs = self.emit_all(value.children())?;
                let appended = append_op(&mut self.builder, op, &inputs)?;
                if appended.len() != *outputs as usize {
                    return Err(Error::Internal(format!(
                        "eager semantic replay appended {} outputs for {op:?}, recorded {outputs}",
                        appended.len()
                    )));
                }
                for (output, &emitted) in appended.iter().enumerate() {
                    self.values.insert((value.node_id(), output as u8), emitted);
                }
                self.values.get(&value.identity()).copied().ok_or_else(|| {
                    Error::Internal(
                        "eager semantic replay lost an appended operation output".into(),
                    )
                })
            }
            SemanticNode::Program { frozen, .. } => {
                let inputs = self.emit_all(value.children())?;
                let outputs = self.inline(frozen, &inputs)?;
                for (output, &emitted) in outputs.iter().enumerate() {
                    self.values.insert((value.node_id(), output as u8), emitted);
                }
                self.values.get(&value.identity()).copied().ok_or_else(|| {
                    Error::Internal("eager semantic replay lost an inlined program output".into())
                })
            }
        }
    }

    fn emit_all(&mut self, values: &[SemanticValue]) -> Result<Vec<ProgramValue>> {
        let mut emitted = Vec::with_capacity(values.len());
        for value in values {
            emitted.push(self.emit(value)?);
        }
        Ok(emitted)
    }

    /// Inline one frozen program with its inputs substituted by `inputs`.
    fn inline(
        &mut self,
        frozen: &FrozenProgram,
        inputs: &[ProgramValue],
    ) -> Result<Vec<ProgramValue>> {
        let source_inputs = frozen.program.inputs();
        if source_inputs.len() != inputs.len() {
            return Err(Error::Internal(format!(
                "eager semantic replay inlines a program with {} inputs from {} recorded values",
                source_inputs.len(),
                inputs.len()
            )));
        }
        let mut mapped: HashMap<ProgramValue, ProgramValue> = source_inputs
            .iter()
            .copied()
            .zip(inputs.iter().copied())
            .collect();
        for operation in frozen.program.operations() {
            let mut operation_inputs = Vec::with_capacity(operation.inputs().len());
            for input in operation.inputs() {
                let Some(&emitted) = mapped.get(input) else {
                    return Err(Error::Internal(
                        "eager semantic replay inlined a program operation whose input is missing"
                            .into(),
                    ));
                };
                operation_inputs.push(emitted);
            }
            let appended = match operation.op() {
                SemanticOpRef::Core(op) => self
                    .builder
                    .add_op(op.clone(), &operation_inputs)
                    .map_err(build_error)?,
                SemanticOpRef::Extension(op) => self
                    .builder
                    .add_extension(op.clone_arc(), &operation_inputs)
                    .map_err(build_error)?,
                _ => {
                    return Err(Error::Internal(
                        "eager semantic replay inlined an unsupported semantic operation variant"
                            .into(),
                    ));
                }
            };
            if appended.len() != operation.outputs().len() {
                return Err(Error::Internal(format!(
                    "eager semantic replay inlined an operation with {} outputs for {} recorded outputs",
                    appended.len(),
                    operation.outputs().len()
                )));
            }
            for (source, emitted) in operation.outputs().iter().zip(appended.iter()) {
                mapped.insert(*source, *emitted);
            }
        }
        frozen
            .program
            .outputs()
            .iter()
            .map(|output| {
                mapped.get(output).copied().ok_or_else(|| {
                    Error::Internal(
                        "eager semantic replay inlined a program whose output is missing".into(),
                    )
                })
            })
            .collect()
    }
}

pub(super) fn append_op(
    builder: &mut SemanticProgramBuilder,
    op: &StdTensorOp,
    inputs: &[ProgramValue],
) -> Result<Box<[ProgramValue]>> {
    match op {
        StdTensorOp::Extension(extension) => builder
            .add_extension(extension.clone_arc(), inputs)
            .map_err(build_error),
        op => {
            let core = CoreSemanticOp::try_from(op).map_err(|source| {
                Error::runtime_state_source("eager semantic replay", ErrorPhase::GraphBuild, source)
            })?;
            builder.add_op(core, inputs).map_err(build_error)
        }
    }
}

fn build_error(source: tenferro_runtime::program::ProgramBuildError) -> Error {
    Error::runtime_state_source("eager semantic replay", ErrorPhase::GraphBuild, source)
}

/// The eager values that own the leaves reachable from `root`, in discovery
/// order and without repeats. Leaves without an owner (constants, detached
/// values, derivative seeds) are skipped.
pub(crate) fn reachable_leaf_owners(root: &SemanticValue) -> Vec<ValueKey<StdTensorOp>> {
    let mut owners = Vec::new();
    let mut seen = HashSet::new();
    let mut visited = HashSet::new();
    let mut pending = vec![root.clone()];
    while let Some(value) = pending.pop() {
        if !visited.insert(value.identity()) {
            continue;
        }
        match value.node.as_ref() {
            SemanticNode::Leaf {
                owner: Some(owner), ..
            } => {
                if seen.insert(owner.clone()) {
                    owners.push(owner.clone());
                }
            }
            SemanticNode::Leaf { .. } => {}
            _ => pending.extend(value.children().iter().cloned()),
        }
    }
    owners
}

/// Collect the leaf-node identities reachable from `root`.
#[cfg(test)]
pub(crate) fn reachable_leaf_nodes(root: &SemanticValue) -> HashSet<usize> {
    let mut reachable = HashSet::new();
    let mut visited = HashSet::new();
    let mut pending = vec![root.clone()];
    while let Some(value) = pending.pop() {
        if !visited.insert(value.identity()) {
            continue;
        }
        if value.is_leaf() {
            reachable.insert(value.node_id());
            continue;
        }
        pending.extend(value.children().iter().cloned());
    }
    reachable
}

#[cfg(test)]
mod tests;
