use super::*;
use crate::exec::{ExecInstruction, ExecOp, ExecProgram};
use tenferro_ops::{dim_expr::DimExpr, ShapeExtent};
use tenferro_tensor::backend::{ElementwiseFusionInputView, ElementwiseFusionOp};
use tenferro_tensor::{DType, Tensor};

fn dim_shape(shape: &[usize]) -> Vec<DimExpr> {
    shape.iter().copied().map(DimExpr::Const).collect()
}

fn exact_extents(shape: &[usize]) -> Vec<ShapeExtent<DimExpr>> {
    dim_shape(shape)
        .into_iter()
        .map(ShapeExtent::exact)
        .collect()
}

fn broadcast_with_shape(
    input: usize,
    output: usize,
    shape: &[usize],
    dims: Vec<usize>,
) -> ExecInstruction {
    ExecInstruction {
        op: ExecOp::BroadcastInDim {
            shape: dim_shape(shape),
            dims,
        },
        semantic_operation_index: None,
        input_slots: vec![input],
        output_slots: vec![output],
        dtype: DType::F64,
        output_shapes: vec![dim_shape(shape)].into_iter().collect(),
        output_extents: vec![exact_extents(shape)].into_iter().collect(),
        last_use: vec![true],
        input_views: Vec::new(),
        effectful: false,
    }
}

fn multiply_with_shape(lhs: usize, rhs: usize, output: usize, shape: &[usize]) -> ExecInstruction {
    ExecInstruction {
        op: ExecOp::Multiply,
        semantic_operation_index: None,
        input_slots: vec![lhs, rhs],
        output_slots: vec![output],
        dtype: DType::F64,
        output_shapes: vec![dim_shape(shape)].into_iter().collect(),
        output_extents: vec![exact_extents(shape)].into_iter().collect(),
        last_use: vec![true, true],
        input_views: Vec::new(),
        effectful: false,
    }
}

fn add_with_shape(lhs: usize, rhs: usize, output: usize, shape: &[usize]) -> ExecInstruction {
    ExecInstruction {
        op: ExecOp::Add,
        semantic_operation_index: None,
        input_slots: vec![lhs, rhs],
        output_slots: vec![output],
        dtype: DType::F64,
        output_shapes: vec![dim_shape(shape)].into_iter().collect(),
        output_extents: vec![exact_extents(shape)].into_iter().collect(),
        last_use: vec![true, true],
        input_views: Vec::new(),
        effectful: false,
    }
}

fn broadcast(input: usize, output: usize, dims: Vec<usize>) -> ExecInstruction {
    ExecInstruction {
        op: ExecOp::BroadcastInDim {
            shape: vec![DimExpr::Const(2), DimExpr::Const(2)],
            dims,
        },
        semantic_operation_index: None,
        input_slots: vec![input],
        output_slots: vec![output],
        dtype: DType::F64,
        output_shapes: vec![vec![DimExpr::Const(2), DimExpr::Const(2)]]
            .into_iter()
            .collect(),
        output_extents: vec![vec![
            ShapeExtent::exact(DimExpr::Const(2)),
            ShapeExtent::exact(DimExpr::Const(2)),
        ]]
        .into_iter()
        .collect(),
        last_use: vec![true],
        input_views: Vec::new(),
        effectful: false,
    }
}

fn multiply(lhs: usize, rhs: usize, output: usize) -> ExecInstruction {
    ExecInstruction {
        op: ExecOp::Multiply,
        semantic_operation_index: None,
        input_slots: vec![lhs, rhs],
        output_slots: vec![output],
        dtype: DType::F64,
        output_shapes: vec![vec![DimExpr::Const(2), DimExpr::Const(2)]]
            .into_iter()
            .collect(),
        output_extents: vec![vec![
            ShapeExtent::exact(DimExpr::Const(2)),
            ShapeExtent::exact(DimExpr::Const(2)),
        ]]
        .into_iter()
        .collect(),
        last_use: vec![true, true],
        input_views: Vec::new(),
        effectful: false,
    }
}

#[test]
fn fused_segment_with_a_foreign_input_dtype_declines_fusion() {
    // `Abs` on a complex input records the real result dtype, so an all-real
    // instruction chain can still read a complex region input. One fused kernel
    // requires every value to share the plan dtype, so the region must fall back
    // to per-instruction execution instead of reaching the backend.
    let program = ExecProgram {
        instructions: vec![
            ExecInstruction {
                op: ExecOp::Abs,
                semantic_operation_index: None,
                input_slots: vec![0],
                output_slots: vec![2],
                dtype: DType::F64,
                output_shapes: vec![dim_shape(&[2, 2])].into_iter().collect(),
                output_extents: vec![exact_extents(&[2, 2])].into_iter().collect(),
                last_use: vec![true],
                input_views: Vec::new(),
                effectful: false,
            },
            ExecInstruction {
                op: ExecOp::BroadcastInDim {
                    shape: dim_shape(&[]),
                    dims: vec![],
                },
                semantic_operation_index: None,
                input_slots: vec![1],
                output_slots: vec![3],
                dtype: DType::F64,
                output_shapes: vec![dim_shape(&[])].into_iter().collect(),
                output_extents: vec![exact_extents(&[])].into_iter().collect(),
                last_use: vec![true],
                input_views: Vec::new(),
                effectful: false,
            },
            multiply_with_shape(3, 2, 4, &[2, 2]),
        ],
        input_slots: vec![0, 1],
        output_slots: vec![4],
        n_slots: 5,
        shape_guards: Vec::new(),
    };
    let complex = Tensor::from_typed::<tenferro_tensor::Complex64>(
        tenferro_tensor::TypedTensor::from_vec_col_major(
            vec![2, 2],
            vec![
                num_complex::Complex64::new(3.0, 0.0),
                num_complex::Complex64::new(0.0, 0.0),
                num_complex::Complex64::new(0.0, 0.0),
                num_complex::Complex64::new(4.0, 0.0),
            ],
        )
        .unwrap(),
    );
    let scalar = Tensor::from_vec_col_major(vec![], vec![2.0_f64]).unwrap();

    let plan = build_elementwise_fusion_plan(&program.instructions, &[0, 1], &[4]).expect(
        "the mixed-dtype region must still build a plan for this test to cover the fallback",
    );
    assert!(
        !plan_matches_input_dtypes(&plan, &[&complex, &scalar]),
        "a complex region input must decline the single-dtype fused kernel"
    );
    assert!(
        plan_matches_input_dtypes(&plan, &[&scalar, &scalar]),
        "matching-dtype inputs keep the fused kernel eligible"
    );
}

#[test]
fn elementwise_fusion_plan_uses_dense_segment_value_ids() {
    let instructions = vec![
        add_with_shape(10, 20, 30, &[4]),
        multiply_with_shape(30, 10, 40, &[4]),
    ];

    let plan = build_elementwise_fusion_plan(&instructions, &[10, 20], &[40])
        .expect("add-multiply segment should build a fusion plan");

    assert_eq!(plan.dtype(), DType::F64);
    assert_eq!(plan.input_count(), 2);
    assert!(plan.input_views().iter().all(|view| view.is_identity()));
    assert_eq!(plan.outputs(), &[3]);
    assert_eq!(plan.ops().len(), 2);
    assert_eq!(plan.ops()[0].op(), ElementwiseFusionOp::Add);
    assert_eq!(plan.ops()[0].inputs(), &[0, 1]);
    assert_eq!(plan.ops()[1].op(), ElementwiseFusionOp::Multiply);
    assert_eq!(plan.ops()[1].inputs(), &[2, 0]);
}

#[test]
fn elementwise_fusion_plan_absorbs_broadcast_input_views() {
    let instructions = vec![
        broadcast_with_shape(0, 2, &[3, 2], vec![0]),
        broadcast_with_shape(1, 3, &[3, 2], vec![1]),
        multiply_with_shape(2, 3, 4, &[3, 2]),
    ];

    let plan = build_elementwise_fusion_plan(&instructions, &[0, 1], &[4])
        .expect("broadcast-multiply segment should build a fusion plan");

    assert_eq!(plan.input_count(), 2);
    assert_eq!(plan.outputs(), &[2]);
    assert_eq!(plan.ops().len(), 1);
    assert_eq!(plan.ops()[0].op(), ElementwiseFusionOp::Multiply);
    assert_eq!(plan.ops()[0].inputs(), &[0, 1]);
    assert_eq!(
        plan.input_views()[0],
        ElementwiseFusionInputView::broadcast_in_dim(vec![3, 2], vec![0])
    );
    assert_eq!(
        plan.input_views()[1],
        ElementwiseFusionInputView::broadcast_in_dim(vec![3, 2], vec![1])
    );
}

#[test]
fn segmenter_isolates_consecutive_broadcast_multiply_triples() {
    let program = ExecProgram {
        instructions: vec![
            broadcast(0, 4, vec![0]),
            broadcast(1, 5, vec![1]),
            multiply(4, 5, 6),
            broadcast(2, 7, vec![0]),
            broadcast(3, 8, vec![1]),
            multiply(7, 8, 9),
        ],
        input_slots: vec![0, 1, 2, 3],
        output_slots: vec![6, 9],
        n_slots: 10,
        shape_guards: Vec::new(),
    };

    let segments = segment_exec_program(&program, None);

    assert_eq!(segments.len(), 2);
    for segment in segments {
        assert!(matches!(
            segment,
            Segment::Fused { instructions, .. } if instructions.len() == 3
        ));
    }
}

#[test]
fn segmenter_keeps_broadcast_multiply_chain_when_outputs_are_reused() {
    let program = ExecProgram {
        instructions: vec![
            broadcast_with_shape(0, 2, &[3, 2], vec![0]),
            broadcast_with_shape(1, 3, &[3, 2], vec![1]),
            multiply_with_shape(2, 3, 4, &[3, 2]),
            add_with_shape(4, 2, 5, &[3, 2]),
        ],
        input_slots: vec![0, 1],
        output_slots: vec![5],
        n_slots: 6,
        shape_guards: Vec::new(),
    };

    let segments = segment_exec_program(&program, None);

    assert_eq!(segments.len(), 1);
    assert!(matches!(
        &segments[0],
        Segment::Fused { instructions, .. } if instructions.len() == 4
    ));
}

#[test]
fn segmenter_isolates_single_broadcast_multiply_pairs() {
    let program = ExecProgram {
        instructions: vec![
            broadcast(0, 4, vec![0]),
            multiply(4, 1, 5),
            broadcast(2, 6, vec![1]),
            multiply(3, 6, 7),
        ],
        input_slots: vec![0, 1, 2, 3],
        output_slots: vec![5, 7],
        n_slots: 8,
        shape_guards: Vec::new(),
    };

    let segments = segment_exec_program(&program, None);

    assert_eq!(segments.len(), 2);
    for segment in segments {
        assert!(matches!(
            segment,
            Segment::Fused { instructions, .. } if instructions.len() == 2
        ));
    }
}

#[test]
fn segment_use_summary_tracks_program_outputs_and_future_inputs() {
    let program = ExecProgram {
        instructions: vec![
            broadcast(0, 2, vec![0]),
            multiply(2, 1, 3),
            multiply(3, 1, 4),
        ],
        input_slots: vec![0, 1],
        output_slots: vec![4],
        n_slots: 5,
        shape_guards: Vec::new(),
    };

    let summary = SegmentUseSummary::new(&program);

    assert!(summary.is_program_output(4));
    assert!(!summary.is_program_output(3));
    assert!(!summary.is_used_at_or_after(0, 1));
    assert!(summary.is_used_at_or_after(1, 2));
    assert!(summary.is_used_at_or_after(3, 2));
    assert!(!summary.is_used_at_or_after(3, 3));
}

fn folded_broadcast_view(shape: &[usize], dims: Vec<usize>) -> InputView {
    InputView::BroadcastInDim {
        shape: dim_shape(shape),
        dims,
    }
}

#[test]
fn elementwise_fusion_plan_absorbs_folded_broadcast_views() {
    // The folded form of `broadcast, broadcast, multiply` (#2226): one
    // multiply whose input views carry the broadcasts.
    let mut multiply = multiply_with_shape(0, 1, 4, &[3, 2]);
    multiply.input_views = vec![
        (0, folded_broadcast_view(&[3, 2], vec![0])),
        (1, folded_broadcast_view(&[3, 2], vec![1])),
    ];
    let instructions = vec![multiply, add_with_shape(4, 4, 5, &[3, 2])];

    let plan = build_elementwise_fusion_plan(&instructions, &[0, 1], &[5])
        .expect("folded broadcast-multiply segment should build a fusion plan");

    assert_eq!(plan.input_count(), 2);
    assert_eq!(plan.ops().len(), 2);
    assert!(!plan.input_views()[0].is_identity());
    assert!(!plan.input_views()[1].is_identity());
}

#[test]
fn elementwise_fusion_plan_declines_other_folded_views() {
    let mut exp = ExecInstruction {
        op: ExecOp::Exp,
        semantic_operation_index: None,
        input_slots: vec![0],
        output_slots: vec![1],
        dtype: DType::F64,
        output_shapes: vec![dim_shape(&[2, 2])].into_iter().collect(),
        output_extents: vec![exact_extents(&[2, 2])].into_iter().collect(),
        last_use: vec![true],
        input_views: Vec::new(),
        effectful: false,
    };
    exp.input_views = vec![(0, InputView::Transpose { perm: vec![1, 0] })];
    let instructions = vec![exp, add_with_shape(1, 1, 2, &[2, 2])];

    assert!(build_elementwise_fusion_plan(&instructions, &[0], &[2]).is_none());
}

#[test]
fn elementwise_fusion_plan_declines_a_slot_read_with_and_without_a_view() {
    let mut multiply = multiply_with_shape(0, 1, 2, &[3, 2]);
    multiply.input_views = vec![(0, folded_broadcast_view(&[3, 2], vec![0]))];
    // The same region input read as it is by the next instruction.
    let instructions = vec![multiply, add_with_shape(2, 0, 3, &[3, 2])];

    assert!(build_elementwise_fusion_plan(&instructions, &[0, 1], &[3]).is_none());
}

#[test]
fn folded_broadcast_multiply_keeps_its_segment_boundary() {
    // `exp`, the folded broadcast-multiply, `triu`: the multiply is its own
    // segment as the unfolded triplet was, so the exp is not merged into a
    // candidate that the structural op would reject.
    let mut multiply = multiply_with_shape(2, 3, 4, &[3, 2]);
    multiply.input_views = vec![
        (0, folded_broadcast_view(&[3, 2], vec![0])),
        (1, folded_broadcast_view(&[3, 2], vec![1])),
    ];
    let program = ExecProgram {
        instructions: vec![
            ExecInstruction {
                op: ExecOp::Exp,
                semantic_operation_index: None,
                input_slots: vec![0],
                output_slots: vec![1],
                dtype: DType::F64,
                output_shapes: vec![dim_shape(&[2, 2])].into_iter().collect(),
                output_extents: vec![exact_extents(&[2, 2])].into_iter().collect(),
                last_use: vec![true],
                input_views: Vec::new(),
                effectful: false,
            },
            multiply,
            ExecInstruction {
                op: ExecOp::Triu { k: 0 },
                semantic_operation_index: None,
                input_slots: vec![1],
                output_slots: vec![5],
                dtype: DType::F64,
                output_shapes: vec![dim_shape(&[2, 2])].into_iter().collect(),
                output_extents: vec![exact_extents(&[2, 2])].into_iter().collect(),
                last_use: vec![true],
                input_views: Vec::new(),
                effectful: false,
            },
        ],
        input_slots: vec![0, 2, 3],
        output_slots: vec![4, 5],
        n_slots: 6,
        shape_guards: Vec::new(),
    };

    let segments = segment_exec_program(&program, None);

    assert_eq!(segments.len(), 3, "{segments:?}");
    assert!(segments.iter().all(
        |segment| matches!(segment, Segment::Fused { instructions, .. } if instructions.len() == 1)
    ));
}

#[test]
fn extension_with_mismatched_declared_shape_stays_an_ffi_boundary() {
    use crate::fusible_body::tests::{ext, inst, unary_fusible};
    use tenferro_tensor::fusible::{FusibleBody, FusibleOp};

    // Unary extension reading an instruction output of shape [4] while
    // declaring output shape [2, 2]: stays FFI even without program input shapes.
    let mut bad_unary = ext(Some(unary_fusible(&[FusibleOp::Exp])), vec![1], 2);
    bad_unary.output_shapes = vec![dim_shape(&[2, 2])].into_iter().collect();
    bad_unary.output_extents = vec![exact_extents(&[2, 2])].into_iter().collect();
    let program_from_inst = ExecProgram {
        instructions: vec![
            inst(ExecOp::Negate, vec![0], 1),
            bad_unary.clone(),
            inst(ExecOp::Abs, vec![2], 3),
        ],
        input_slots: vec![0],
        output_slots: vec![3],
        n_slots: 4,
        shape_guards: Vec::new(),
    };
    let segments = segment_exec_program(&program_from_inst, None);
    assert!(
        segments.iter().any(|s| matches!(s, Segment::Ffi)),
        "shape-mismatched extension after core op must stay Segment::Ffi, got {segments:?}"
    );
    assert!(
        build_elementwise_fusion_plan(&program_from_inst.instructions, &[0], &[3]).is_none(),
        "fusion plan builder must also reject shape-mismatched extension instructions"
    );

    // Binary extension reading direct program inputs [4] and [] while declaring []:
    // with program input shapes provided, slot 0 ([4]) != [] keeps it Segment::Ffi.
    let add_body = {
        let mut builder = FusibleBody::builder(DType::F64, 2);
        let lhs = builder.input(0).unwrap();
        let rhs = builder.input(1).unwrap();
        let sum = builder.apply(FusibleOp::Add, &[lhs, rhs]).unwrap();
        builder.finish(&[sum]).unwrap()
    };
    let mut bad_binary = ext(Some(add_body.clone()), vec![0, 1], 2);
    bad_binary.output_shapes = vec![dim_shape(&[])].into_iter().collect();
    bad_binary.output_extents = vec![exact_extents(&[])].into_iter().collect();
    let mut abs_scalar = inst(ExecOp::Abs, vec![2], 3);
    abs_scalar.output_shapes = vec![dim_shape(&[])].into_iter().collect();
    abs_scalar.output_extents = vec![exact_extents(&[])].into_iter().collect();
    let program_from_inputs = ExecProgram {
        instructions: vec![bad_binary, abs_scalar],
        input_slots: vec![0, 1],
        output_slots: vec![3],
        n_slots: 4,
        shape_guards: Vec::new(),
    };
    let input_shapes = vec![Some(dim_shape(&[4])), Some(dim_shape(&[]))];
    let segments = segment_exec_program(&program_from_inputs, Some(&input_shapes));
    assert!(
        matches!(segments.as_slice(), [Segment::Ffi, Segment::Fused { .. }]),
        "binary extension with unequal input/output shapes must stay FFI, got {segments:?}"
    );

    // Matching binary inputs [4] and [4] declaring [4] continue to fuse cleanly.
    let good_binary = ext(Some(add_body), vec![0, 1], 2);
    let good_program = ExecProgram {
        instructions: vec![good_binary, inst(ExecOp::Abs, vec![2], 3)],
        input_slots: vec![0, 1],
        output_slots: vec![3],
        n_slots: 4,
        shape_guards: Vec::new(),
    };
    let matching_shapes = vec![Some(dim_shape(&[4])), Some(dim_shape(&[4]))];
    let segments = segment_exec_program(&good_program, Some(&matching_shapes));
    let [Segment::Fused {
        instructions,
        input_slots,
        output_slots,
        ..
    }] = segments.as_slice()
    else {
        panic!("matching-shape binary extension must fuse into one segment, got {segments:?}");
    };
    let plan = build_elementwise_fusion_plan(instructions, input_slots, output_slots)
        .expect("matching-shape binary extension should build a fusion plan");
    assert_eq!(plan.ops().len(), 2);
}

#[test]
fn unknown_program_input_refuses_extension_splice_without_poisoning_known_sibling() {
    use crate::fusible_body::tests::{ext, inst, unary_fusible};
    use tenferro_tensor::fusible::FusibleOp;

    // Input 0 has unknown shape (`None`); input 1 has exact shape `[4]`.
    // An extension reading input 0 must stay `Segment::Ffi` while an extension
    // reading only input 1 (matching its declared `[4]` output) still fuses.
    let program = ExecProgram {
        instructions: vec![
            ext(Some(unary_fusible(&[FusibleOp::Exp])), vec![0], 2),
            ext(Some(unary_fusible(&[FusibleOp::Tanh])), vec![1], 3),
            inst(ExecOp::Abs, vec![3], 4),
        ],
        input_slots: vec![0, 1],
        output_slots: vec![2, 4],
        n_slots: 5,
        shape_guards: Vec::new(),
    };
    let mixed_input_shapes = vec![None, Some(dim_shape(&[4]))];
    let segments = segment_exec_program(&program, Some(&mixed_input_shapes));
    assert!(
        matches!(
            segments.as_slice(),
            [Segment::Ffi, Segment::Fused { instructions, .. }] if instructions.len() == 2
        ),
        "unknown input slot must block its extension from splicing while known sibling fuses, got {segments:?}"
    );
}
