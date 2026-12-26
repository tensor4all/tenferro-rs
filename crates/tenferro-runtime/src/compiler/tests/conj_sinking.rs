use super::{
    conj_sinking, dim_shape, dot_conj_folding, eliminate_dead_code, make_exec_instr_with_meta,
    make_exec_program, resolve_slot_redirect, DType, DimExpr, DotGeneralConfig, Error,
    ExecInstruction, ExecOp, OptimizerConfig, ShapeExtent,
};
use crate::compiler::{
    collect_input_slot_meta, optimizer::optimize_exec_program, record_producer, slot_shape,
};
use std::sync::Arc;
use tenferro_ops::ext_op::{ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp};

#[derive(Clone, Debug)]
struct MixedOutputTypes;

impl ExtensionOp for MixedOutputTypes {
    fn family_id(&self) -> &'static str {
        "test.conj_sinking.mixed_output_types"
    }
    fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}
    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }
    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn input_count(&self) -> usize {
        1
    }
    fn output_count(&self) -> usize {
        2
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
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<tenferro_ops::SymDim>)>> {
        let shape = ctx.input_shape(0)?.to_vec();
        Ok(vec![(DType::I64, shape.clone()), (DType::C64, shape)])
    }
}

#[test]
fn metadata_lookup_borrows_input_and_instruction_shapes() {
    let shapes = [dim_shape(&[2, 3])];
    let instr = make_exec_instr_with_meta(
        ExecOp::Transpose { perm: vec![1, 0] },
        vec![0],
        vec![1],
        DType::C64,
        vec![dim_shape(&[3, 2])],
    );
    let program = make_exec_program(vec![instr], vec![0], vec![1], 2);
    let mut metadata = collect_input_slot_meta(&program, &[DType::C64]).unwrap();
    record_producer(
        &mut metadata,
        &program.instructions[0],
        0,
        &program.instructions,
        &shapes,
    )
    .unwrap();
    let input_shape = slot_shape(0, &metadata, &program.instructions, &shapes).unwrap();
    assert_eq!(input_shape, dim_shape(&[2, 3]));
    assert_eq!(input_shape.as_ptr(), shapes[0].as_ptr());
    let output_shape = slot_shape(1, &metadata, &program.instructions, &shapes).unwrap();
    assert_eq!(output_shape, dim_shape(&[3, 2]));
    assert_eq!(
        output_shape.as_ptr(),
        program.instructions[0].output_shapes[0].as_ptr()
    );
}

#[test]
fn emitted_conjugates_use_the_selected_extension_output_dtype_and_extents() {
    let shape = dim_shape(&[6, 2]);
    let extents = vec![
        ShapeExtent::Unknown,
        ShapeExtent::UpperBound(DimExpr::Const(2)),
    ];
    let mut extension = make_exec_instr_with_meta(
        ExecOp::Extension(Arc::new(MixedOutputTypes)),
        vec![0],
        vec![1, 2],
        DType::I64,
        vec![shape.clone(), shape.clone()],
    );
    extension.output_extents[1] = extents.clone();
    let transpose = make_exec_instr_with_meta(
        ExecOp::Transpose { perm: vec![1, 0] },
        vec![2],
        vec![3],
        DType::C64,
        vec![dim_shape(&[2, 6])],
    );
    let conj = make_exec_instr_with_meta(
        ExecOp::Conj,
        vec![3],
        vec![4],
        DType::C64,
        vec![dim_shape(&[2, 6])],
    );
    let mut program = make_exec_program(vec![extension, transpose, conj], vec![0], vec![1, 4], 5);

    conj_sinking(&mut program, &[DType::C64], std::slice::from_ref(&shape)).unwrap();
    eliminate_dead_code(&mut program);

    assert_eq!(program.instructions.len(), 3);
    let conj = &program.instructions[1];
    assert!(matches!(conj.op, ExecOp::Conj));
    assert_eq!(conj.input_slots, [2]);
    assert_eq!(conj.dtype, DType::C64);
    assert_eq!(conj.output_shapes[0], shape);
    assert_eq!(conj.output_extents[0], extents);
    assert_eq!(program.instructions[0].output_slots, [1, 2]);
    assert_eq!(program.instructions[2].output_slots, [4]);
}

#[test]
fn redirects_preserve_roots_chains_and_out_of_range_targets() {
    assert_eq!(resolve_slot_redirect(0, &[]).unwrap(), 0);
    assert_eq!(resolve_slot_redirect(usize::MAX, &[0]).unwrap(), usize::MAX);
    assert_eq!(resolve_slot_redirect(0, &[0, 1]).unwrap(), 0);
    assert_eq!(resolve_slot_redirect(0, &[1, 2, 3, 3]).unwrap(), 3);
    assert_eq!(resolve_slot_redirect(0, &[1, 8]).unwrap(), 8);
    let length = 1024;
    let mut redirect: Vec<_> = (1..=length).collect();
    redirect[length - 1] = length - 1;
    assert_eq!(resolve_slot_redirect(0, &redirect).unwrap(), length - 1);
}

#[test]
fn redirects_reject_cycles_after_a_prefix() {
    for redirect in [vec![1, 2, 1], vec![1, 2, 3, 1], vec![1, 0, 2, 3]] {
        let err = resolve_slot_redirect(0, &redirect).unwrap_err();
        assert!(
            matches!(err, Error::Internal(message) if message.contains("redirect cycle") && message.contains("slot 0"))
        );
    }
}

#[test]
fn repeated_operands_share_one_emitted_conjugate() {
    let shape = dim_shape(&[2, 3]);
    let add = make_exec_instr_with_meta(
        ExecOp::Add,
        vec![0, 0],
        vec![1],
        DType::C64,
        vec![shape.clone()],
    );
    let conj = make_exec_instr_with_meta(
        ExecOp::Conj,
        vec![1],
        vec![2],
        DType::C64,
        vec![shape.clone()],
    );
    let mut program = make_exec_program(vec![add, conj], vec![0], vec![2], 3);

    conj_sinking(&mut program, &[DType::C64], &[shape]).unwrap();
    eliminate_dead_code(&mut program);

    assert_eq!(program.instructions.len(), 2);
    assert!(matches!(program.instructions[0].op, ExecOp::Conj));
    assert_eq!(program.instructions[0].input_slots, [0]);
    let conjugated = program.instructions[0].output_slots[0];
    assert!(matches!(program.instructions[1].op, ExecOp::Add));
    assert_eq!(
        program.instructions[1].input_slots,
        [conjugated, conjugated]
    );
    assert_eq!(program.instructions[1].output_slots, [2]);
}

fn matrix_op(op: ExecOp, inputs: &[usize], output: usize) -> ExecInstruction {
    make_exec_instr_with_meta(
        op,
        inputs.to_vec(),
        vec![output],
        DType::C64,
        vec![dim_shape(&[2, 2])],
    )
}

fn matrix_dot() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

#[test]
fn conj_sinking_does_not_clone_dot_general_single_or_multi_use() -> crate::Result<()> {
    let shapes = [dim_shape(&[2, 2]), dim_shape(&[2, 2])];
    for op in [
        ExecOp::DotGeneral(matrix_dot()),
        ExecOp::DotGeneralWithConj {
            config: matrix_dot(),
            lhs_conj: false,
            rhs_conj: true,
        },
    ] {
        let dot = matrix_op(op, &[0, 1], 2);
        let conj = matrix_op(ExecOp::Conj, &[2], 3);
        let mut single = make_exec_program(vec![dot.clone(), conj.clone()], vec![0, 1], vec![3], 4);
        conj_sinking(&mut single, &[DType::C64; 2], &shapes)?;
        assert_eq!(
            single.instructions.len(),
            2,
            "sinking expanded a single-use contraction"
        );
        assert!(matches!(single.instructions[1].op, ExecOp::Conj));
        assert_eq!(single.instructions[1].input_slots, [2]);

        let consumer = matrix_op(ExecOp::DotGeneral(matrix_dot()), &[3, 0], 4);
        let mut shared = make_exec_program(vec![dot, conj, consumer], vec![0, 1], vec![2, 4], 5);
        conj_sinking(&mut shared, &[DType::C64; 2], &shapes)?;
        dot_conj_folding(&mut shared)?;
        eliminate_dead_code(&mut shared);
        assert_eq!(
            shared.instructions.len(),
            2,
            "shared dot must feed both outputs"
        );
        assert_eq!(shared.instructions[0].output_slots, [2]);
        assert_eq!(shared.instructions[1].input_slots, [2, 0]);
        assert!(matches!(
            shared.instructions[1].op,
            ExecOp::DotGeneralWithConj {
                lhs_conj: true,
                rhs_conj: false,
                ..
            }
        ));
    }
    Ok(())
}

#[test]
fn conj_sinking_does_not_clone_multi_use_add_or_transpose() -> crate::Result<()> {
    let shapes = [dim_shape(&[2, 2]), dim_shape(&[2, 2])];
    for producer in [
        matrix_op(ExecOp::Add, &[0, 1], 2),
        matrix_op(ExecOp::Transpose { perm: vec![1, 0] }, &[0], 2),
    ] {
        let conj = matrix_op(ExecOp::Conj, &[2], 3);
        let mut program = make_exec_program(
            vec![producer.clone(), conj.clone()],
            vec![0, 1],
            vec![2, 3],
            4,
        );
        conj_sinking(&mut program, &[DType::C64; 2], &shapes)?;
        assert_eq!(
            program.instructions.len(),
            2,
            "a program output is a live use"
        );
        assert!(matches!(program.instructions[1].op, ExecOp::Conj));
        assert_eq!(program.instructions[1].input_slots, [2]);

        let negate = matrix_op(ExecOp::Negate, &[2], 4);
        let mut two_live = make_exec_program(
            vec![producer.clone(), conj.clone(), negate.clone()],
            vec![0, 1],
            vec![3, 4],
            5,
        );
        conj_sinking(&mut two_live, &[DType::C64; 2], &shapes)?;
        assert_eq!(
            two_live.instructions.len(),
            3,
            "two live internal consumers must prevent producer cloning"
        );
        assert!(matches!(two_live.instructions[1].op, ExecOp::Conj));
        assert_eq!(two_live.instructions[1].input_slots, [2]);

        let mut with_dead =
            make_exec_program(vec![producer.clone(), conj, negate], vec![0, 1], vec![3], 5);
        conj_sinking(&mut with_dead, &[DType::C64; 2], &shapes)?;
        eliminate_dead_code(&mut with_dead);
        let expected_inputs = producer.input_slots.len();
        assert_eq!(
            with_dead.instructions.len(),
            expected_inputs + 1,
            "dead sibling consumer must not block single-use conj sinking"
        );
        for conj_instr in &with_dead.instructions[..expected_inputs] {
            assert!(matches!(conj_instr.op, ExecOp::Conj));
        }
        assert_eq!(
            with_dead.instructions[expected_inputs].output_slots,
            [3],
            "sunk producer should retain the live conj output slot after dead sibling removal"
        );
    }
    Ok(())
}

#[test]
fn conj_sinking_rejects_out_of_bounds_slots_and_skips_dead_conj() -> crate::Result<()> {
    let shape = [dim_shape(&[2, 2])];
    let bad_output = make_exec_program(vec![], vec![0], vec![5], 2);
    let err = conj_sinking(&mut bad_output.clone(), &[DType::C64], &shape).unwrap_err();
    assert!(
        matches!(err, Error::Internal(ref msg) if msg.contains("live-use output slot 5")),
        "out-of-bounds program output slot must fail liveness counting, got {err:?}"
    );

    let bad_instr_out =
        make_exec_program(vec![matrix_op(ExecOp::Conj, &[0], 4)], vec![0], vec![0], 2);
    let err = conj_sinking(&mut bad_instr_out.clone(), &[DType::C64], &shape).unwrap_err();
    assert!(
        matches!(err, Error::Internal(ref msg) if msg.contains("live-use instruction output slot 4")),
        "out-of-bounds instruction output slot must fail liveness counting, got {err:?}"
    );

    let bad_instr_in =
        make_exec_program(vec![matrix_op(ExecOp::Conj, &[4], 1)], vec![0], vec![1], 2);
    let err = conj_sinking(&mut bad_instr_in.clone(), &[DType::C64], &shape).unwrap_err();
    assert!(
        matches!(err, Error::Internal(ref msg) if msg.contains("live-use instruction input slot 4")),
        "out-of-bounds instruction input slot must fail liveness counting, got {err:?}"
    );

    // Dead Conj reading a single-live-use Transpose must not clone the Transpose.
    let transpose = matrix_op(ExecOp::Transpose { perm: vec![1, 0] }, &[0], 1);
    let live_neg = matrix_op(ExecOp::Negate, &[1], 2);
    let dead_conj = matrix_op(ExecOp::Conj, &[1], 3);
    let mut program = make_exec_program(vec![transpose, live_neg, dead_conj], vec![0], vec![2], 4);
    conj_sinking(&mut program, &[DType::C64], &shape)?;
    assert_eq!(
        program.instructions.len(),
        3,
        "dead conj must not clone a single-live-use producer"
    );
    assert!(matches!(program.instructions[2].op, ExecOp::Conj));
    assert_eq!(program.instructions[2].input_slots, [1]);
    Ok(())
}

#[test]
fn conj_sinking_cancels_double_conj_even_when_inner_conj_is_multi_use() -> crate::Result<()> {
    let inner = matrix_op(ExecOp::Conj, &[0], 1);
    let outer = matrix_op(ExecOp::Conj, &[1], 2);
    let mut program = make_exec_program(vec![inner, outer], vec![0], vec![1, 2], 3);
    conj_sinking(&mut program, &[DType::C64], &[dim_shape(&[2, 2])])?;
    eliminate_dead_code(&mut program);
    assert_eq!(program.output_slots, [1, 0]);
    assert_eq!(program.instructions.len(), 1);
    assert!(matches!(program.instructions[0].op, ExecOp::Conj));
    assert_eq!(program.instructions[0].output_slots, [1]);
    Ok(())
}

#[test]
fn conj_sinking_sinks_through_multi_hop_single_use_layout_chain() -> crate::Result<()> {
    let transpose = make_exec_instr_with_meta(
        ExecOp::Transpose {
            perm: vec![1, 0, 2],
        },
        vec![0],
        vec![2],
        DType::C64,
        vec![dim_shape(&[2, 2, 1])],
    );
    let reshape = matrix_op(
        ExecOp::Reshape {
            shape: dim_shape(&[2, 2]),
        },
        &[2],
        3,
    );
    let conj = matrix_op(ExecOp::Conj, &[3], 4);
    let dot = matrix_op(ExecOp::DotGeneral(matrix_dot()), &[4, 1], 5);
    let mut program =
        make_exec_program(vec![transpose, reshape, conj, dot], vec![0, 1], vec![5], 6);
    conj_sinking(
        &mut program,
        &[DType::C64; 2],
        &[dim_shape(&[2, 2, 1]), dim_shape(&[2, 2])],
    )?;
    // Check the live path before folding, which could also absorb a stalled Conj.
    let mut live = program.clone();
    eliminate_dead_code(&mut live);
    assert!(matches!(live.instructions[0].op, ExecOp::Conj));
    assert_eq!(live.instructions[0].input_slots, [0]);
    dot_conj_folding(&mut program)?;
    eliminate_dead_code(&mut program);
    assert_eq!(program.instructions.len(), 3);
    assert!(matches!(
        program.instructions[0].op,
        ExecOp::Transpose { .. }
    ));
    assert_eq!(program.instructions[0].input_slots, [0]);
    assert!(matches!(program.instructions[1].op, ExecOp::Reshape { .. }));
    assert!(matches!(
        program.instructions[2].op,
        ExecOp::DotGeneralWithConj {
            lhs_conj: true,
            rhs_conj: false,
            ..
        }
    ));
    Ok(())
}

#[test]
fn conj_sinking_keeps_complex_dot_chain_with_prefix_conjs_linear() -> crate::Result<()> {
    const L: usize = 20;
    let mut instructions = Vec::new();
    let mut outputs = Vec::new();
    let mut prefix = 0;
    for site in 1..=L {
        // Each site contributes a matrix and a branch that needs the conjugate prefix.
        let weight = L + 1 + instructions.len();
        let reshape = ExecOp::Reshape {
            shape: dim_shape(&[2, 2]),
        };
        instructions.push(matrix_op(reshape, &[site], weight));
        let dot = ExecOp::DotGeneral(matrix_dot());
        instructions.push(matrix_op(dot.clone(), &[prefix, weight], weight + 1));
        prefix = weight + 1;
        instructions.push(matrix_op(ExecOp::Conj, &[prefix], weight + 2));
        instructions.push(matrix_op(dot, &[weight + 2, 0], weight + 3));
        outputs.push(weight + 3);
    }
    outputs.push(prefix);
    let n_slots = L + 1 + instructions.len();
    let mut program = make_exec_program(instructions, (0..=L).collect(), outputs, n_slots);
    let mut shapes = vec![dim_shape(&[4]); L + 1];
    shapes[0] = dim_shape(&[2, 2]);
    optimize_exec_program(
        &mut program,
        &[DType::C64; L + 1],
        &shapes,
        OptimizerConfig::default(),
    )?;
    let count = program.instructions.len();
    assert!(
        count <= 3 * L + 5,
        "{count} instructions for {L} shared prefixes"
    );
    assert_eq!(
        program
            .instructions
            .iter()
            .filter(|i| matches!(i.op, ExecOp::DotGeneral(_)))
            .count(),
        L
    );
    assert_eq!(
        program
            .instructions
            .iter()
            .filter(|i| matches!(
                i.op,
                ExecOp::DotGeneralWithConj {
                    lhs_conj: true,
                    rhs_conj: false,
                    ..
                }
            ))
            .count(),
        L
    );
    Ok(())
}

#[test]
fn emitted_conjugates_preserve_input_metadata_for_supported_dtypes() {
    let shape = vec![
        DimExpr::add(DimExpr::Const(2), DimExpr::Const(3)),
        DimExpr::Const(4),
    ];
    for dtype in [DType::F32, DType::F64, DType::C32, DType::C64] {
        let mut program = make_exec_program(
            vec![
                make_exec_instr_with_meta(
                    ExecOp::Transpose { perm: vec![1, 0] },
                    vec![0],
                    vec![1],
                    dtype,
                    vec![dim_shape(&[4, 5])],
                ),
                make_exec_instr_with_meta(
                    ExecOp::Conj,
                    vec![1],
                    vec![2],
                    dtype,
                    vec![dim_shape(&[4, 5])],
                ),
            ],
            vec![0],
            vec![2],
            3,
        );
        conj_sinking(&mut program, &[dtype], std::slice::from_ref(&shape)).unwrap();
        eliminate_dead_code(&mut program);
        let conj = &program.instructions[0];
        assert!(matches!(conj.op, ExecOp::Conj));
        assert_eq!(conj.dtype, dtype);
        assert_eq!(conj.input_slots, [0]);
        assert_eq!(conj.output_shapes[0], shape);
        let expected: Vec<_> = shape.iter().cloned().map(ShapeExtent::exact).collect();
        assert_eq!(conj.output_extents[0], expected);
        assert_eq!(program.instructions[1].input_slots, conj.output_slots);
    }
}

#[test]
fn emitted_conjugates_preserve_instruction_extents_and_symbolic_shapes() {
    let shape = vec![
        DimExpr::InputDim {
            input_idx: 0,
            axis: 0,
        },
        DimExpr::Const(3),
    ];
    let extents = vec![
        ShapeExtent::UpperBound(DimExpr::Const(8)),
        ShapeExtent::Unknown,
    ];
    let mut exp = make_exec_instr_with_meta(
        ExecOp::Exp,
        vec![0],
        vec![1],
        DType::C64,
        vec![shape.clone()],
    );
    exp.output_extents = vec![extents.clone()].into_iter().collect();
    let transpose = make_exec_instr_with_meta(
        ExecOp::Transpose { perm: vec![1, 0] },
        vec![1],
        vec![2],
        DType::C64,
        vec![dim_shape(&[3, 8])],
    );
    let conj = make_exec_instr_with_meta(
        ExecOp::Conj,
        vec![2],
        vec![3],
        DType::C64,
        vec![dim_shape(&[3, 8])],
    );
    let mut program = make_exec_program(vec![exp, transpose, conj], vec![0], vec![3], 4);

    conj_sinking(&mut program, &[DType::C64], &[dim_shape(&[8, 3])]).unwrap();
    eliminate_dead_code(&mut program);

    assert_eq!(program.instructions.len(), 3);
    let conj = &program.instructions[1];
    assert!(matches!(conj.op, ExecOp::Conj));
    assert_eq!(conj.dtype, DType::C64);
    assert_eq!(conj.input_slots, [1]);
    assert_eq!(conj.output_shapes[0], shape);
    assert_eq!(conj.output_extents[0], extents);
    assert_eq!(program.instructions[2].input_slots, conj.output_slots);
}
