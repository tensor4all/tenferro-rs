//! Mechanical audit of a rule's residual declaration (tenferro-rs#2782).
//!
//! Eager backward executes one derived VJP fragment per recorded node. The
//! fragment can only read what the node's residual mask saved: a value it reads
//! but the mask does not declare is silently unavailable (the per-node path then
//! gives up and the whole-journal replay recomputes it from the leaves).
//!
//! The audit compares what the **derived** program actually reads with what the
//! mask declares, so it needs no per-rule knowledge and cannot go stale when a
//! rule changes:
//!
//! * an input read by value but not declared, or an output the derivative
//!   recomputes because it is not declared, is an *under-declaration* (a rule
//!   bug: [`ResidualAudit::is_sound`] is false);
//! * a declared input or output the derivative never reads by value is a *leak*
//!   (the value is kept alive for nothing).

use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramValue, SemanticOpRef, SemanticOperationView,
};

use crate::semantic_extension::ResidualSpec;

/// Result of auditing one derived fragment against its residual mask.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResidualAudit {
    /// Inputs whose values the derivative reads but the mask does not declare.
    pub(crate) undeclared_inputs: Vec<usize>,
    /// Outputs the derivative recomputes from the inputs because the mask does
    /// not declare them.
    pub(crate) undeclared_outputs: Vec<usize>,
    /// Declared inputs the derivative never reads by value.
    pub(crate) unread_inputs: Vec<usize>,
    /// Declared outputs the derivative never reads.
    pub(crate) unread_outputs: Vec<usize>,
}

impl ResidualAudit {
    /// Whether the declaration covers everything the derivative reads.
    pub(crate) fn is_sound(&self) -> bool {
        self.undeclared_inputs.is_empty() && self.undeclared_outputs.is_empty()
    }
}

fn same_op(source: SemanticOpRef<'_>, candidate: SemanticOpRef<'_>) -> bool {
    match (source, candidate) {
        (SemanticOpRef::Core(a), SemanticOpRef::Core(b)) => CoreSemanticOp::eq(a, b),
        (SemanticOpRef::Extension(a), SemanticOpRef::Extension(b)) => {
            a.family_id() == b.family_id() && a.payload_eq(b)
        }
        _ => false,
    }
}

/// Operands that only supply an extent, not values.
fn first_shape_operand(op: SemanticOpRef<'_>) -> usize {
    match op {
        SemanticOpRef::Core(CoreSemanticOp::ShapeOf { .. }) => 0,
        SemanticOpRef::Core(
            CoreSemanticOp::BroadcastInDim { .. } | CoreSemanticOp::Reshape { .. },
        ) => 1,
        _ => usize::MAX,
    }
}

/// Audit `derivative` (the VJP program of the single-node program `source`)
/// against `mask`. `saved` is `(node output index, derivative input index)` of
/// each output the fragment was given.
pub(crate) fn audit_fragment(
    source: &FrozenProgram,
    derivative: &FrozenProgram,
    mask: &ResidualSpec,
    saved: &[(usize, usize)],
) -> ResidualAudit {
    let source_op = source
        .program
        .operations()
        .next()
        .expect("single-node source program");
    let n_inputs = source.program.inputs().len();
    let n_outputs = source_op.outputs().len();
    let inputs = derivative.program.inputs();

    // The primal operation re-emitted into the derivative, if any: same payload
    // over exactly the node inputs.
    let recompute: Option<SemanticOperationView<'_>> =
        derivative.program.operations().find(|operation| {
            same_op(source_op.op(), operation.op())
                && operation.inputs().len() == n_inputs
                && operation.inputs().iter().zip(inputs).all(|(a, b)| a == b)
        });
    let is_recompute = |operation: &SemanticOperationView<'_>| {
        recompute.is_some_and(|r| std::ptr::eq(r.outputs().as_ptr(), operation.outputs().as_ptr()))
    };

    let mut value_read = vec![false; inputs.len()];
    let mut recomputed_read = vec![false; n_outputs];
    let mark = |value: &ProgramValue, value_read: &mut [bool], recomputed_read: &mut [bool]| {
        if let Some(p) = inputs.iter().position(|i| i == value) {
            value_read[p] = true;
        }
        if let Some(o) = recompute.and_then(|r| r.outputs().iter().position(|o| o == value)) {
            recomputed_read[o] = true;
        }
    };
    for operation in derivative.program.operations() {
        if is_recompute(&operation) {
            continue;
        }
        let first = first_shape_operand(operation.op());
        for (position, value) in operation.inputs().iter().enumerate() {
            if position < first {
                mark(value, &mut value_read, &mut recomputed_read);
            }
        }
    }
    for value in derivative.program.outputs() {
        mark(value, &mut value_read, &mut recomputed_read);
    }

    let mut audit = ResidualAudit::default();
    for (index, &read) in value_read.iter().enumerate().take(n_inputs) {
        match (read, mask.declares_input(index)) {
            (true, false) => audit.undeclared_inputs.push(index),
            (false, true) => audit.unread_inputs.push(index),
            _ => {}
        }
    }
    for (output, &recomputed) in recomputed_read.iter().enumerate() {
        let saved_input = saved.iter().find(|(o, _)| *o == output).map(|&(_, i)| i);
        let declared = mask.declares_output(output);
        if declared {
            if !saved_input.is_some_and(|i| value_read[i]) {
                audit.unread_outputs.push(output);
            }
        } else if recomputed {
            audit.undeclared_outputs.push(output);
        }
    }
    audit
}

/// Audit a forward-mode derivative program against the same residual mask the
/// VJP uses.
///
/// A JVP fragment computes the primal operation it differentiates, so the audit
/// cannot simply scan derivative inputs: the source operation is re-emitted
/// into the derivative and is present even after the derivative prunes. The
/// **unpruned** derivative is used to tell that imported operation (the first
/// matching operation over the node inputs) apart from a second emission, which
/// is a recomputation. A live recomputation reads its operands, so an
/// undeclared primal input is still an under-declaration; a rule that reads the
/// computed output instead must declare it. The mask is shared with the VJP, so
/// a value this direction does not read is not a leak here.
///
/// `tangent_output_count` is the number of leading derivative outputs that are
/// tangents; the trailing outputs are requested primals and do not make a read
/// on their own.
#[cfg(test)]
pub(crate) fn audit_jvp_fragment(
    source: &FrozenProgram,
    unpruned: &FrozenProgram,
    mask: &ResidualSpec,
    tangent_output_count: usize,
) -> ResidualAudit {
    let source_op = source
        .program
        .operations()
        .next()
        .expect("single-node source program");
    let n_inputs = source.program.inputs().len();
    let n_outputs = source_op.outputs().len();
    let inputs = unpruned.program.inputs();
    let operations: Vec<_> = unpruned.program.operations().collect();

    // The imported primal operation is the first operation with the same
    // payload over exactly the source inputs; any later match is a recompute.
    let matching: Vec<usize> = operations
        .iter()
        .enumerate()
        .filter(|(_, operation)| {
            same_op(source_op.op(), operation.op())
                && operation.inputs().len() == n_inputs
                && operation.inputs().iter().zip(inputs).all(|(a, b)| a == b)
        })
        .map(|(index, _)| index)
        .collect();
    let source_import = matching.first().copied();
    let recompute: Vec<bool> = (0..operations.len())
        .map(|index| matching.iter().skip(1).any(|&m| m == index))
        .collect();

    // Only reads reachable from a tangent output matter; the primitive program
    // also carries a requested primal output that the audit must not count.
    let mut live_values: std::collections::HashSet<ProgramValue> = unpruned
        .program
        .outputs()
        .iter()
        .take(tangent_output_count)
        .copied()
        .collect();
    let mut live = vec![false; operations.len()];
    for index in (0..operations.len()).rev() {
        if operations[index]
            .outputs()
            .iter()
            .any(|output| live_values.contains(output))
        {
            live[index] = true;
            live_values.extend(operations[index].inputs().iter().copied());
        }
    }

    let mark_input = |value: &ProgramValue, value_read: &mut [bool], limit: usize| {
        if let Some(position) = inputs
            .iter()
            .position(|input| input == value)
            .filter(|&position| position < limit)
        {
            value_read[position] = true;
        }
    };
    let mark_program_output =
        |value: &ProgramValue, read: &mut [bool], operation: SemanticOperationView<'_>| {
            if let Some(output) = operation
                .outputs()
                .iter()
                .position(|output| output == value)
            {
                read[output] = true;
            }
        };

    let mut value_read = vec![false; inputs.len()];
    let mut output_read = vec![false; n_outputs];
    let mut recomputed = vec![false; n_outputs];
    for index in 0..operations.len() {
        if !live[index] || Some(index) == source_import {
            continue;
        }
        let operation = &operations[index];
        let first = first_shape_operand(operation.op());
        if recompute[index] {
            // The recomputation reads the primal inputs it needs to rebuild the
            // output, exactly like the imported primal operation would.
            for (position, value) in operation.inputs().iter().enumerate() {
                if position < first {
                    mark_input(value, &mut value_read, n_inputs);
                }
            }
            for slot in recomputed.iter_mut().take(operation.outputs().len()) {
                *slot = true;
            }
            continue;
        }
        for (position, value) in operation.inputs().iter().enumerate() {
            if position >= first {
                continue;
            }
            mark_input(value, &mut value_read, n_inputs);
            if let Some(import) = source_import {
                mark_program_output(value, &mut output_read, operations[import]);
            }
        }
    }
    if let Some(import) = source_import {
        for value in unpruned.program.outputs().iter().take(tangent_output_count) {
            mark_program_output(value, &mut output_read, operations[import]);
        }
    }

    let mut audit = ResidualAudit::default();
    for (index, &read) in value_read.iter().enumerate().take(n_inputs) {
        if read && !mask.declares_input(index) {
            audit.undeclared_inputs.push(index);
        }
    }
    for output in 0..n_outputs {
        if (output_read[output] || recomputed[output]) && !mask.declares_output(output) {
            audit.undeclared_outputs.push(output);
        }
    }
    audit
}
