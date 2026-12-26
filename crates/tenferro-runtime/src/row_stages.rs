//! Elementwise prologue/epilogue stages of a prepared row executor
//! (tenferro-rs#3181 D4; `docs/design/nn-ops-speed.md` §1.9).
//!
//! A row executor (a `SoftmaxRow`/`NormRow`-style kernel: one reduction-backed
//! pass per row) may take an elementwise **prologue**, applied to its input, and
//! an elementwise **epilogue**, applied to its output. The native planner picks
//! them from the adjacent instructions of the execution program, which is built
//! after AD, so every backward read and every AD residual is already an
//! ordinary use in that program. A stage instruction is either a core
//! elementwise op or an extension that exposes a fusible elementwise body
//! (`ExtensionOp::fusible_elementwise_body`); both become one core elementwise
//! program through [`build_elementwise_fusion_plan`], the same builder the
//! elementwise regions use.
//!
//! Status: the planner and the executor are in place and tested here; the
//! `SoftmaxRow`/`NormRow` families that call them land with #3138 M2. Until the
//! `strided-nn` families accept a chunk stage, the executor evaluates a stage
//! as its own elementwise program before or after the row kernel (one extra
//! pass each), which keeps the stage results bit-identical to the
//! per-instruction path; folding the stage into the kernel's passes is the M2
//! kernel work and does not change this contract.
#![cfg_attr(
    not(test),
    allow(dead_code, reason = "row families that call this land with #3138 M2")
)]

use std::ops::Range;

use tenferro_ops::dim_expr::DimExpr;
use tenferro_tensor::backend::ElementwiseFusionPlan;
use tenferro_tensor::{Engine, Tensor, TensorRead};

use crate::exec::{ExecInstruction, ExecProgram};
use crate::fusible_body::{evaluate_elementwise_plan, spliceable_extension_body};
use crate::segment::{
    build_elementwise_fusion_plan, extension_body_matches_slot_shapes, program_slot_shapes,
};

/// The elementwise stages a prepared row executor applies around its kernel.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct RowStages {
    /// Applied to the row input before the kernel reads it.
    pub(crate) prologue: Option<ElementwiseFusionPlan>,
    /// Applied to the row output before it is published.
    pub(crate) epilogue: Option<ElementwiseFusionPlan>,
}

/// The stages the planner folded into one row instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RowStageSelection {
    /// Instructions folded as the prologue; empty when there is none.
    pub(crate) prologue: Range<usize>,
    /// Instructions folded as the epilogue; empty when there is none.
    pub(crate) epilogue: Range<usize>,
    /// Slot the staged row executor reads (the prologue's input, or the row's).
    pub(crate) input_slot: usize,
    /// Slot the staged row executor writes (the epilogue's output, or the row's).
    pub(crate) output_slot: usize,
    /// The stage programs.
    pub(crate) stages: RowStages,
}

/// Pick the prologue and epilogue of the row instruction at `row`.
///
/// The prologue is the longest run of unary elementwise instructions directly
/// before `row` that feeds its input; the epilogue the longest such run
/// directly after it that consumes its output. Every stage instruction must
/// share the row's dtype and read its operand as it is (no folded view).
/// Returns `None` when `row` is not a single-input, single-output instruction.
///
/// Keep-separate check (tenferro-rs#3181 D4): folding a stage leaves the value
/// between two folded instructions unmaterialized, so a value is folded away
/// only when its one reader is the next folded instruction and it is not a
/// program output. A value AD saved as a residual, a backward instruction
/// reads, or another forward consumer reads has a second use in this post-AD
/// program, so the stage stops there and the producer stays a separate
/// region. The check is [`UseCounts::only_read_by_next`], called at both walks.
pub(crate) fn select_row_stages(program: &ExecProgram, row: usize) -> Option<RowStageSelection> {
    let row_inst = program.instructions.get(row)?;
    if row_inst.input_slots.len() != 1
        || row_inst.output_slots.len() != 1
        || !row_inst.input_views.is_empty()
    {
        return None;
    }
    let uses = UseCounts::new(program);
    let slot_shapes = program_slot_shapes(program, None);

    // Prologue: walk back from the row's input.
    let mut start = row;
    let mut value = row_inst.input_slots[0];
    while let Some(previous) = start.checked_sub(1) {
        let inst = &program.instructions[previous];
        if inst.output_slots != [value]
            || !is_unary_stage(inst, row_inst, &slot_shapes)
            || !uses.only_read_by_next(value)
        {
            break;
        }
        value = inst.input_slots[0];
        start = previous;
    }
    let input_slot = value;

    // Epilogue: walk forward from the row's output.
    let mut end = row + 1;
    let mut value = row_inst.output_slots[0];
    while let Some(inst) = program.instructions.get(end) {
        if inst.input_slots != [value]
            || !is_unary_stage(inst, row_inst, &slot_shapes)
            || !uses.only_read_by_next(value)
        {
            break;
        }
        value = inst.output_slots[0];
        end += 1;
    }
    let output_slot = value;

    let prologue = start..row;
    let epilogue = row + 1..end;
    let stages = RowStages {
        prologue: stage_plan(
            program,
            prologue.clone(),
            input_slot,
            row_inst.input_slots[0],
        )?,
        epilogue: stage_plan(
            program,
            epilogue.clone(),
            row_inst.output_slots[0],
            output_slot,
        )?,
    };
    Some(RowStageSelection {
        prologue,
        epilogue,
        input_slot,
        output_slot,
        stages,
    })
}

/// A one-input, one-output elementwise instruction of the row's dtype.
fn is_unary_stage(
    inst: &ExecInstruction,
    row: &ExecInstruction,
    slot_shapes: &[Option<&[DimExpr]>],
) -> bool {
    if inst.dtype != row.dtype
        || inst.input_slots.len() != 1
        || inst.output_slots.len() != 1
        || !inst.input_views.is_empty()
    {
        return false;
    }
    inst.op.elementwise_fusion_op().is_some()
        || (spliceable_extension_body(inst).is_some()
            && extension_body_matches_slot_shapes(inst, slot_shapes, false))
}

/// The stage program for `range`, `Ok(None)` for an empty range. An outer
/// `None` means the builder rejected a non-empty stage, which the walk above
/// rules out; the caller then plans no stages at all.
#[allow(
    clippy::option_option,
    reason = "outer None: no plan; inner None: no stage"
)]
fn stage_plan(
    program: &ExecProgram,
    range: Range<usize>,
    input: usize,
    output: usize,
) -> Option<Option<ElementwiseFusionPlan>> {
    if range.is_empty() {
        return Some(None);
    }
    build_elementwise_fusion_plan(&program.instructions[range], &[input], &[output]).map(Some)
}

/// How often each slot is read, and whether it is a program output.
struct UseCounts {
    reads: Vec<usize>,
    program_output: Vec<bool>,
}

impl UseCounts {
    fn new(program: &ExecProgram) -> Self {
        let mut reads = vec![0usize; program.n_slots];
        let mut program_output = vec![false; program.n_slots];
        for inst in &program.instructions {
            for &slot in &inst.input_slots {
                if let Some(count) = reads.get_mut(slot) {
                    *count += 1;
                }
            }
        }
        for &slot in &program.output_slots {
            if let Some(output) = program_output.get_mut(slot) {
                *output = true;
            }
        }
        Self {
            reads,
            program_output,
        }
    }

    /// The keep-separate check: `slot` may stay unmaterialized only when the
    /// next folded instruction is its one reader and the program does not
    /// return it. A slot outside the counted range is treated as needed.
    fn only_read_by_next(&self, slot: usize) -> bool {
        self.reads.get(slot) == Some(&1) && self.program_output.get(slot) == Some(&false)
    }
}

/// A row kernel: one tensor in, one tensor out.
pub(crate) trait RowKernel {
    /// Run the kernel on `input`.
    fn run(
        &self,
        engine: &mut dyn Engine,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor>;
}

/// A row kernel with the elementwise stages the planner picked for it.
#[derive(Debug)]
pub(crate) struct PreparedRowExecutor<K> {
    kernel: K,
    stages: RowStages,
}

impl<K: RowKernel> PreparedRowExecutor<K> {
    pub(crate) fn new(kernel: K, stages: RowStages) -> Self {
        Self { kernel, stages }
    }

    pub(crate) fn stages(&self) -> &RowStages {
        &self.stages
    }

    /// Apply the prologue, the kernel, then the epilogue.
    pub(crate) fn run(
        &self,
        engine: &mut dyn Engine,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        let staged = match &self.stages.prologue {
            Some(prologue) => Some(single(evaluate_elementwise_plan(
                engine,
                std::slice::from_ref(&input),
                prologue,
            )?)?),
            None => None,
        };
        let row_input = staged.as_ref().map_or(input, TensorRead::from_tensor);
        let output = self.kernel.run(engine, row_input)?;
        match &self.stages.epilogue {
            Some(epilogue) => single(evaluate_elementwise_plan(
                engine,
                &[TensorRead::from_tensor(&output)],
                epilogue,
            )?),
            None => Ok(output),
        }
    }
}

fn single(mut outputs: Vec<Tensor>) -> tenferro_tensor::Result<Tensor> {
    match (outputs.pop(), outputs.is_empty()) {
        (Some(output), true) => Ok(output),
        _ => Err(tenferro_tensor::Error::invalid_argument(
            "row_stage",
            "plan",
            "a row stage program must have exactly one output",
        )),
    }
}

#[cfg(test)]
mod tests;
