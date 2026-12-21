use std::collections::HashSet;
use std::sync::Arc;
#[cfg(test)]
use std::sync::OnceLock;

use super::semantic::{NodeSavedValue, NodeSavedValues, SavedTarget, SemanticNode, SemanticValue};
use super::{AdValueRecord, EagerTensor, Error, Result, StdTensorOp};
use crate::semantic_extension::ResidualSpec;

/// Residual trace handle carried by recorded eager tensors.
///
/// Ordinary eager operations share the operation's `Arc<SemanticNode>` directly
/// (`Semantic`), so recording an op allocates no separate `ResidualNode` or
/// parent `Vec` (`tenferro-rs#3145`). Multi-op graph records in tests use the
/// detached fallback.
#[derive(Clone)]
pub(crate) enum EagerTrace {
    Semantic(Arc<SemanticNode>),
    #[cfg(test)]
    Detached(Arc<ResidualNode>),
}

impl std::fmt::Debug for EagerTrace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Semantic(node) => f
                .debug_struct("EagerTrace::Semantic")
                .field("node", &(Arc::as_ptr(node) as usize))
                .finish(),
            #[cfg(test)]
            Self::Detached(node) => f
                .debug_struct("EagerTrace::Detached")
                .field("parents", &node.parents.len())
                .field("saved", &node.saved.get().map(Vec::len))
                .finish(),
        }
    }
}

#[cfg(test)]
pub(crate) struct ResidualNode {
    parents: Vec<EagerTrace>,
    saved: OnceLock<Vec<SavedValue>>,
}

#[derive(Clone)]
pub(super) struct SavedValue {
    pub(super) semantic: SemanticValue,
    pub(super) value: AdValueRecord,
}

enum CollectItem<'a> {
    Semantic(&'a Arc<SemanticNode>),
    #[cfg(test)]
    Detached(&'a Arc<ResidualNode>),
}

impl EagerTrace {
    /// Wrap an already-allocated `SemanticNode` without allocating a second
    /// trace node.
    #[inline]
    pub(super) fn from_semantic(semantic: &SemanticValue) -> Self {
        Self::Semantic(Arc::clone(semantic.node_arc()))
    }

    #[cfg(test)]
    pub(super) fn new_detached(inputs: &[&EagerTensor]) -> Self {
        Self::Detached(Arc::new(ResidualNode {
            parents: inputs
                .iter()
                .filter_map(|input| input.trace.clone())
                .collect(),
            saved: OnceLock::new(),
        }))
    }

    /// Whether this trace handle holds a reference to `node`.
    #[inline]
    pub(super) fn points_to_node(&self, node: &Arc<SemanticNode>) -> bool {
        match self {
            Self::Semantic(own) => Arc::ptr_eq(own, node),
            #[cfg(test)]
            Self::Detached(_) => false,
        }
    }

    pub(super) fn collect(&self) -> Vec<SavedValue> {
        let mut stack: Vec<CollectItem<'_>> = Vec::new();
        match self {
            Self::Semantic(node) => stack.push(CollectItem::Semantic(node)),
            #[cfg(test)]
            Self::Detached(node) => stack.push(CollectItem::Detached(node)),
        }
        let mut visited: HashSet<usize> = HashSet::new();
        let mut keys: HashSet<(usize, u8)> = HashSet::new();
        let mut values = Vec::new();

        while let Some(item) = stack.pop() {
            match item {
                CollectItem::Semantic(node) => {
                    let ptr = Arc::as_ptr(node) as usize;
                    if !visited.insert(ptr) {
                        continue;
                    }
                    match node.as_ref() {
                        SemanticNode::Leaf { .. } => {}
                        SemanticNode::Op { inputs, saved, .. } => {
                            let input_slice = inputs.as_slice();
                            if let Some(saved_vals) = saved.get() {
                                for entry in saved_vals.as_slice() {
                                    let semantic = match &entry.target {
                                        SavedTarget::Input(idx) => {
                                            input_slice[usize::from(*idx)].clone()
                                        }
                                        SavedTarget::Output(idx) => {
                                            SemanticValue::from_node(Arc::clone(node), *idx, false)
                                        }
                                        SavedTarget::External(value) => (**value).clone(),
                                    };
                                    if keys.insert(semantic.identity()) {
                                        values.push(SavedValue {
                                            semantic,
                                            value: entry.value.clone(),
                                        });
                                    }
                                }
                            }
                            for child in input_slice.iter().rev() {
                                if !child.is_leaf() {
                                    stack.push(CollectItem::Semantic(child.node_arc()));
                                }
                            }
                        }
                        SemanticNode::Program {
                            inputs,
                            primal_trace,
                            ..
                        } => {
                            if let Some(primal) = primal_trace {
                                match primal {
                                    Self::Semantic(n) => stack.push(CollectItem::Semantic(n)),
                                    #[cfg(test)]
                                    Self::Detached(n) => stack.push(CollectItem::Detached(n)),
                                }
                            }
                            for child in inputs.iter().rev() {
                                if !child.is_leaf() {
                                    stack.push(CollectItem::Semantic(child.node_arc()));
                                }
                            }
                        }
                    }
                }
                #[cfg(test)]
                CollectItem::Detached(node) => {
                    let ptr = Arc::as_ptr(node) as usize;
                    if !visited.insert(ptr) {
                        continue;
                    }
                    if let Some(saved) = node.saved.get() {
                        for value in saved {
                            if keys.insert(value.semantic.identity()) {
                                values.push(value.clone());
                            }
                        }
                    }
                    for parent in node.parents.iter().rev() {
                        match parent {
                            Self::Semantic(n) => stack.push(CollectItem::Semantic(n)),
                            Self::Detached(n) => stack.push(CollectItem::Detached(n)),
                        }
                    }
                }
            }
        }
        values
    }
}

/// Inline builder for [`NodeSavedValues`]: avoids allocating a `Vec` for ops
/// that save 0, 1, or 2 residuals (`tenferro-rs#3145`).
enum SavedBuilder {
    Empty,
    One(NodeSavedValue),
    Two(NodeSavedValue, NodeSavedValue),
    Many(Vec<NodeSavedValue>),
}

impl SavedBuilder {
    #[inline]
    fn push(&mut self, value: NodeSavedValue) {
        match std::mem::replace(self, Self::Empty) {
            Self::Empty => *self = Self::One(value),
            Self::One(a) => *self = Self::Two(a, value),
            Self::Two(a, b) => *self = Self::Many(vec![a, b, value]),
            Self::Many(mut vec) => {
                vec.push(value);
                *self = Self::Many(vec);
            }
        }
    }

    #[inline]
    fn finish(self) -> NodeSavedValues {
        match self {
            Self::Empty => NodeSavedValues::Empty,
            Self::One(a) => NodeSavedValues::One(a),
            Self::Two(a, b) => NodeSavedValues::Two([a, b]),
            Self::Many(vec) => NodeSavedValues::Many(vec.into_boxed_slice()),
        }
    }
}

// Share only declared tensor values, never EagerTensor records (which own the
// runtime and gradient slots). This also keeps residuals alive after callers
// drop unused decomposition output handles, without copying their buffers.
pub(crate) fn finish_residuals(
    op: &StdTensorOp,
    inputs: &[&EagerTensor],
    outputs: &[&EagerTensor],
) -> Result<()> {
    let Some(first) = outputs.first() else {
        return Ok(());
    };
    let Some(trace) = &first.trace else {
        return Ok(());
    };
    let mask = residual_mask(&first.ctx, op);

    match trace {
        EagerTrace::Semantic(node) => {
            let SemanticNode::Op {
                inputs: node_inputs,
                saved: node_saved,
                ..
            } = node.as_ref()
            else {
                return Err(Error::Internal(
                    "eager residual trace did not point to an op node".into(),
                ));
            };
            let node_inputs = node_inputs.as_slice();
            let mut builder = SavedBuilder::Empty;
            for (index, tensor) in inputs.iter().enumerate() {
                if !mask.declares_input(index) {
                    continue;
                }
                let Some(semantic) = &tensor.semantic else {
                    continue;
                };
                if semantic.is_leaf() {
                    continue;
                }
                let target = if node_inputs.get(index).is_some_and(|recorded| {
                    Arc::ptr_eq(recorded.node_arc(), semantic.node_arc())
                        && recorded.output_index() == semantic.output_index()
                }) {
                    SavedTarget::Input(index as u8)
                } else {
                    SavedTarget::External(Box::new(semantic.clone()))
                };
                builder.push(NodeSavedValue {
                    target,
                    value: tensor.retained_record().clone(),
                });
            }
            for (out_index, tensor) in outputs.iter().enumerate() {
                if !mask.declares_output(out_index) {
                    continue;
                }
                let Some(semantic) = &tensor.semantic else {
                    continue;
                };
                if semantic.is_leaf() {
                    continue;
                }
                let target = if Arc::ptr_eq(node, semantic.node_arc()) {
                    SavedTarget::Output(semantic.output_index())
                } else {
                    SavedTarget::External(Box::new(semantic.clone()))
                };
                builder.push(NodeSavedValue {
                    target,
                    value: tensor.retained_record().clone(),
                });
            }
            node_saved
                .set(builder.finish())
                .map_err(|_| Error::Internal("eager residual node was already initialized".into()))
        }
        #[cfg(test)]
        EagerTrace::Detached(node) => {
            let mut saved = Vec::new();
            for (index, tensor) in inputs.iter().enumerate().chain(
                outputs
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (inputs.len() + i, t)),
            ) {
                let declared = if index < inputs.len() {
                    mask.declares_input(index)
                } else {
                    mask.declares_output(index - inputs.len())
                };
                if !declared {
                    continue;
                }
                let Some(semantic) = &tensor.semantic else {
                    continue;
                };
                // Leaf values are already bound by the replayed program.
                if semantic.is_leaf() {
                    continue;
                }
                saved.push(SavedValue {
                    semantic: semantic.clone(),
                    value: tensor.retained_record().clone(),
                });
            }
            node.saved
                .set(saved)
                .map_err(|_| Error::Internal("eager residual node was already initialized".into()))
        }
    }
}

/// Save declared residuals directly on a freshly recorded [`SemanticNode::Op`]
/// without constructing intermediate `EagerTensor` handles.
pub(super) fn save_recorded_node_residuals(
    ctx: &super::EagerRuntime,
    op: &StdTensorOp,
    node: &Arc<SemanticNode>,
    inputs: &[(&SemanticValue, &AdValueRecord)],
    outputs: &[AdValueRecord],
) -> Result<()> {
    let SemanticNode::Op {
        saved: node_saved, ..
    } = node.as_ref()
    else {
        return Err(Error::Internal(
            "recorded residual target did not point to an op node".into(),
        ));
    };
    let mask = residual_mask(ctx, op);
    let mut builder = SavedBuilder::Empty;
    for (index, (semantic, value)) in inputs.iter().enumerate() {
        if !mask.declares_input(index) || semantic.is_leaf() {
            continue;
        }
        builder.push(NodeSavedValue {
            target: SavedTarget::Input(index as u8),
            value: (*value).clone(),
        });
    }
    for (out_index, value) in outputs.iter().enumerate() {
        if !mask.declares_output(out_index) {
            continue;
        }
        builder.push(NodeSavedValue {
            target: SavedTarget::Output(out_index as u8),
            value: value.clone(),
        });
    }
    node_saved
        .set(builder.finish())
        .map_err(|_| Error::Internal("eager residual node was already initialized".into()))
}

#[cfg(test)]
pub(crate) fn residual_mask_for_test(ctx: &super::EagerRuntime, op: &StdTensorOp) -> ResidualSpec {
    residual_mask(ctx, op)
}

/// The residual mask the eager recorder saves for `op`.
pub(super) fn residual_mask(ctx: &super::EagerRuntime, op: &StdTensorOp) -> ResidualSpec {
    match op {
        StdTensorOp::Extension(op) => {
            let rules = &ctx.semantic_extension_rules;
            if let Some(rule) = rules.lookup_primal_vjp(op.family_id()) {
                rule.residual_mask_for_op(op.as_ref())
            } else if let Some(rule) = rules.lookup_linear_transpose(op.family_id()) {
                rule.residual_mask_for_op(op.as_ref())
            } else {
                ResidualSpec::none()
            }
        }
        _ => crate::semantic_transform::eager_core_residual_spec(op),
    }
}
