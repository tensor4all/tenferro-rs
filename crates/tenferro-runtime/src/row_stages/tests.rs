use tenferro_cpu::CpuEngine;
use tenferro_tensor::backend::ElementwiseFusionOp;
use tenferro_tensor::fusible::FusibleOp;
use tenferro_tensor::{DType, Engine, Tensor, TensorRead};

use super::*;
use crate::exec::{ExecOp, ExecProgram};
use crate::fusible_body::tests::{bits, ext, inst, unary_fusible};

/// The row instruction: an extension without a body (a row family such as an
/// NN-crate softmax).
fn row(input: usize, output: usize) -> ExecInstruction {
    ext(None, vec![input], output)
}

fn program(instructions: Vec<ExecInstruction>, outputs: Vec<usize>, n_slots: usize) -> ExecProgram {
    ExecProgram {
        instructions,
        input_slots: vec![0],
        output_slots: outputs,
        n_slots,
        shape_guards: Vec::new(),
    }
}

/// `exp(x) -> 1`, `body(1) -> 2` (an extension with a fusible body),
/// `row(2) -> 3`, `neg(3) -> 4`, `abs(4) -> 5`.
fn chain(outputs: Vec<usize>) -> ExecProgram {
    program(
        vec![
            inst(ExecOp::Exp, vec![0], 1),
            ext(Some(unary_fusible(&[FusibleOp::Tanh])), vec![1], 2),
            row(2, 3),
            inst(ExecOp::Negate, vec![3], 4),
            inst(ExecOp::Abs, vec![4], 5),
        ],
        outputs,
        6,
    )
}

fn ops(plan: &Option<ElementwiseFusionPlan>) -> Vec<ElementwiseFusionOp> {
    plan.as_ref()
        .map(|plan| plan.ops().iter().map(|inst| inst.op()).collect())
        .unwrap_or_default()
}

#[test]
fn planner_folds_core_ops_and_extension_bodies_into_both_stages() {
    let selection = select_row_stages(&chain(vec![5]), 2).unwrap();
    assert_eq!(selection.prologue, 0..2);
    assert_eq!(selection.epilogue, 3..5);
    assert_eq!((selection.input_slot, selection.output_slot), (0, 5));
    assert_eq!(
        ops(&selection.stages.prologue),
        [ElementwiseFusionOp::Exp, ElementwiseFusionOp::Tanh]
    );
    assert_eq!(
        ops(&selection.stages.epilogue),
        [ElementwiseFusionOp::Negate, ElementwiseFusionOp::Abs]
    );
}

#[test]
fn planner_keeps_a_value_another_consumer_needs_outside_the_stage() {
    // `1` is also returned (an AD residual looks like this after AD): the
    // prologue stops at the extension, and `exp` stays its own region.
    let selection = select_row_stages(&chain(vec![5, 1]), 2).unwrap();
    assert_eq!(selection.prologue, 1..2);
    assert_eq!(selection.input_slot, 1);
    assert_eq!(ops(&selection.stages.prologue), [ElementwiseFusionOp::Tanh]);

    // The row output itself is read by a backward instruction: no epilogue.
    let mut backward = chain(vec![5, 6]);
    backward
        .instructions
        .push(inst(ExecOp::Multiply, vec![3, 0], 6));
    backward.n_slots = 7;
    let selection = select_row_stages(&backward, 2).unwrap();
    assert!(selection.epilogue.is_empty());
    assert_eq!(selection.output_slot, 3);
    assert_eq!(selection.stages.epilogue, None);

    // A value with a second forward reader is not folded either.
    let mut shared = chain(vec![5, 6]);
    shared.instructions.push(inst(ExecOp::Exp, vec![4], 6));
    shared.n_slots = 7;
    let selection = select_row_stages(&shared, 2).unwrap();
    assert_eq!(selection.epilogue, 3..4);
    assert_eq!(selection.output_slot, 4);
}

#[test]
fn planner_skips_non_stage_neighbours() {
    // A binary neighbour, a different dtype and an extension without a body
    // all end the walk.
    let mut binary = chain(vec![5]);
    binary.instructions[1] = inst(ExecOp::Add, vec![1, 0], 2);
    assert!(select_row_stages(&binary, 2).unwrap().prologue.is_empty());

    let mut other_dtype = chain(vec![5]);
    other_dtype.instructions[3].dtype = DType::F32;
    assert!(select_row_stages(&other_dtype, 2)
        .unwrap()
        .epilogue
        .is_empty());

    let mut opaque = chain(vec![5]);
    opaque.instructions[1] = ext(None, vec![1], 2);
    assert!(select_row_stages(&opaque, 2).unwrap().prologue.is_empty());

    // A row instruction must have one input and one output.
    let binary_row = program(vec![inst(ExecOp::Add, vec![0, 0], 1)], vec![1], 2);
    assert_eq!(select_row_stages(&binary_row, 0), None);
    assert_eq!(select_row_stages(&binary_row, 7), None);
}

/// Softmax over axis 0 through the engine's row hook.
struct Softmax;

impl RowKernel for Softmax {
    fn run(
        &self,
        engine: &mut dyn Engine,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        engine
            .softmax_row_read(input, None, 0, false)?
            .ok_or_else(|| {
                tenferro_tensor::Error::unsupported("softmax", "engine declined softmax")
            })
    }
}

#[test]
fn prepared_row_executor_applies_planned_stages_like_the_unfused_program() {
    let selection = select_row_stages(&chain(vec![5]), 2).unwrap();
    let executor = PreparedRowExecutor::new(Softmax, selection.stages.clone());
    assert_eq!(executor.stages(), &selection.stages);

    let mut cpu = CpuEngine::serial();
    let engine: &mut dyn Engine = &mut cpu;
    let values = (0..24)
        .map(|index| (index as f64) * 0.25 - 3.0)
        .collect::<Vec<_>>();
    let x = Tensor::from_vec_col_major(vec![6, 4], values).unwrap();
    let staged = executor.run(engine, TensorRead::from_tensor(&x)).unwrap();

    // The unfused program, one core kernel per instruction.
    let a = engine.exp_read(TensorRead::from_tensor(&x)).unwrap();
    let b = engine.tanh_read(TensorRead::from_tensor(&a)).unwrap();
    let c = Softmax.run(engine, TensorRead::from_tensor(&b)).unwrap();
    let d = engine.neg_read(TensorRead::from_tensor(&c)).unwrap();
    let e = engine.abs_read(TensorRead::from_tensor(&d)).unwrap();
    assert_eq!(bits(&staged), bits(&e));

    // Without stages the executor is the bare kernel.
    let bare = PreparedRowExecutor::new(Softmax, RowStages::default());
    let out = bare.run(engine, TensorRead::from_tensor(&b)).unwrap();
    assert_eq!(bits(&out), bits(&c));
}

#[test]
fn stage_program_with_two_outputs_is_rejected() {
    let two = ElementwiseFusionPlan::new(DType::F64, 1, vec![0, 0], Vec::new());
    let executor = PreparedRowExecutor::new(
        Softmax,
        RowStages {
            prologue: Some(two),
            epilogue: None,
        },
    );
    let mut cpu = CpuEngine::serial();
    let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    assert!(executor.run(&mut cpu, TensorRead::from_tensor(&x)).is_err());
}

#[test]
fn planner_skips_extension_whose_declared_shape_differs_from_input() {
    use tenferro_ops::{dim_expr::DimExpr, ShapeExtent};

    let shape_2x2 = vec![DimExpr::Const(2), DimExpr::Const(2)];
    let extents_2x2: Vec<ShapeExtent<DimExpr>> =
        shape_2x2.iter().cloned().map(ShapeExtent::exact).collect();

    // Prologue extension reading slot 1 (shape [4]) while declaring [2, 2].
    let mut bad_prologue = chain(vec![5]);
    bad_prologue.instructions[1].output_shapes = vec![shape_2x2.clone()].into_iter().collect();
    bad_prologue.instructions[1].output_extents = vec![extents_2x2.clone()].into_iter().collect();
    let selection = select_row_stages(&bad_prologue, 2).unwrap();
    assert!(
        selection.prologue.is_empty(),
        "shape-mismatched extension must not fold into row prologue"
    );

    // Epilogue extension reading row output slot 3 (shape [4]) while declaring [2, 2].
    let mut bad_epilogue = program(
        vec![
            inst(ExecOp::Exp, vec![0], 1),
            row(1, 2),
            ext(Some(unary_fusible(&[FusibleOp::Tanh])), vec![2], 3),
        ],
        vec![3],
        4,
    );
    bad_epilogue.instructions[2].output_shapes = vec![shape_2x2].into_iter().collect();
    bad_epilogue.instructions[2].output_extents = vec![extents_2x2].into_iter().collect();
    let selection = select_row_stages(&bad_epilogue, 1).unwrap();
    assert!(
        selection.epilogue.is_empty(),
        "shape-mismatched extension must not fold into row epilogue"
    );
}
