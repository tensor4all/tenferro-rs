use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::shape_extent::ShapeExtent;
use tenferro_tensor::{DType, Placement};

use super::{predict_in_place_reshape, SlotLayout};
use crate::exec::{ExecInstruction, ExecOp};

fn owned_compact(dims: &[usize]) -> SlotLayout {
    let mut strides = Vec::with_capacity(dims.len());
    let mut stride = 1isize;
    for &dim in dims {
        strides.push(stride);
        stride *= isize::try_from(dim).unwrap();
    }
    SlotLayout {
        dtype: DType::F64,
        dims: dims.iter().copied().collect(),
        strides: strides.into_iter().collect(),
        offset_delta: 0,
        is_borrowed_read: false,
        host_only: true,
        placement: Placement::default(),
    }
}

fn last_use_reshape(shape: Vec<DimExpr>) -> ExecInstruction {
    ExecInstruction {
        op: ExecOp::Reshape {
            shape: shape.clone(),
        },
        semantic_operation_index: None,
        input_slots: vec![0],
        output_slots: vec![1],
        dtype: DType::F64,
        output_shapes: vec![shape.clone()].into_iter().collect(),
        output_extents: vec![shape.into_iter().map(ShapeExtent::exact).collect()]
            .into_iter()
            .collect(),
        last_use: vec![true],
        input_views: Vec::new(),
        effectful: false,
    }
}

#[test]
fn predicted_in_place_reshape_has_compact_output_layout() {
    let inst = last_use_reshape(vec![DimExpr::Const(6)]);
    let layout = predict_in_place_reshape(&inst, &[Some(owned_compact(&[2, 3]))])
        .expect("an owned compact last-use reshape runs in place");
    assert_eq!(layout.dims.as_slice(), &[6]);
    assert_eq!(layout.strides.as_slice(), &[1]);
    assert!(!layout.is_borrowed_read);
}

/// tenferro-rs#2874 stage 3 review: a reshape whose in-place result cannot be
/// predicted must not be classified `InPlaceReshape`, which would hide it from
/// `light_fallback_count`.
#[test]
fn unpredictable_reshape_is_not_classified_in_place() {
    let input = [Some(owned_compact(&[2, 3]))];

    // Shape expression that does not evaluate against the instruction inputs.
    let unevaluable = last_use_reshape(vec![DimExpr::InputDim {
        input_idx: 1,
        axis: 0,
    }]);
    assert!(predict_in_place_reshape(&unevaluable, &input).is_none());

    // Element-count mismatch.
    let mismatched = last_use_reshape(vec![DimExpr::Const(7)]);
    assert!(predict_in_place_reshape(&mismatched, &input).is_none());

    // Element counts agree (`2 * isize::MAX` fits `usize`) but the output's
    // compact strides overflow `isize`.
    let huge = usize::try_from(isize::MAX).unwrap();
    let overflowing = last_use_reshape(vec![DimExpr::Const(2), DimExpr::Const(huge)]);
    let mut flat = owned_compact(&[1]);
    flat.dims = [2 * huge].into_iter().collect();
    assert!(predict_in_place_reshape(&overflowing, &[Some(flat)]).is_none());

    // Unknown input layout.
    let compact = last_use_reshape(vec![DimExpr::Const(6)]);
    assert!(predict_in_place_reshape(&compact, &[None]).is_none());
}

/// The light engine falls back for random primitives, but still propagates the
/// declared output shape (and the fold-in `[2]`) to downstream slots.
#[test]
fn fallback_shape_inference_maps_random_ops() {
    use tenferro_core_ops::RngAlgorithm;

    use super::infer_fallback_output_dims;

    let shape = vec![DimExpr::Const(2), DimExpr::Const(3)];
    let instruction = |op: ExecOp| ExecInstruction {
        op,
        semantic_operation_index: None,
        input_slots: Vec::new(),
        output_slots: vec![0],
        dtype: DType::F64,
        output_shapes: Default::default(),
        output_extents: Default::default(),
        last_use: Vec::new(),
        input_views: Vec::new(),
        effectful: false,
    };
    let input = [Some(owned_compact(&[2, 3]))];
    let algorithm = RngAlgorithm::Philox4x32_10;

    let cases = [
        (
            ExecOp::RngSplit {
                algorithm,
                shape: shape.clone(),
            },
            vec![2, 3],
        ),
        (ExecOp::RngFoldIn { algorithm }, vec![2]),
        (
            ExecOp::RngUniform {
                algorithm,
                dtype: DType::F64,
                shape: shape.clone(),
            },
            vec![2, 3],
        ),
        (
            ExecOp::RngNormal {
                algorithm,
                dtype: DType::F64,
                shape: shape.clone(),
            },
            vec![2, 3],
        ),
        (
            ExecOp::RngInteger {
                algorithm,
                dtype: DType::I32,
                shape: shape.clone(),
            },
            vec![2, 3],
        ),
    ];
    for (op, expected) in cases {
        let dims = infer_fallback_output_dims(&instruction(op), &input)
            .expect("random primitive output shape is inferable");
        assert_eq!(dims.as_slice(), expected.as_slice());
    }
}

/// Fallback shape inference maps the remaining elementwise, structural and
/// reduction ops to their standard-op shapes.
#[test]
fn fallback_shape_inference_maps_elementwise_and_reduction_ops() {
    use tenferro_ops::std_tensor_op::StdTensorOp;

    use super::exec_op_to_std_for_shape;

    let input = [Some(owned_compact(&[2, 3]))];
    let cases = [
        (ExecOp::Add, StdTensorOp::Add),
        (ExecOp::Subtract, StdTensorOp::Sub),
        (ExecOp::Multiply, StdTensorOp::Mul),
        (ExecOp::Negate, StdTensorOp::Neg),
        (ExecOp::Conj, StdTensorOp::Conj),
        (ExecOp::Divide, StdTensorOp::Div),
        (ExecOp::Remainder, StdTensorOp::Rem),
        (ExecOp::Abs, StdTensorOp::Abs),
        (ExecOp::Sign, StdTensorOp::Sign),
        (ExecOp::Maximum, StdTensorOp::Maximum),
        (ExecOp::Minimum, StdTensorOp::Minimum),
        (ExecOp::Clamp, StdTensorOp::Clamp),
        (ExecOp::Exp, StdTensorOp::Exp),
        (ExecOp::Log, StdTensorOp::Log),
        (ExecOp::Sin, StdTensorOp::Sin),
        (ExecOp::Cos, StdTensorOp::Cos),
        (ExecOp::Tanh, StdTensorOp::Tanh),
        (ExecOp::Sqrt, StdTensorOp::Sqrt),
        (ExecOp::Rsqrt, StdTensorOp::Rsqrt),
        (ExecOp::Pow, StdTensorOp::Pow),
        (ExecOp::Expm1, StdTensorOp::Expm1),
        (ExecOp::Log1p, StdTensorOp::Log1p),
        (ExecOp::Erf, StdTensorOp::Erf),
        (ExecOp::Erfc, StdTensorOp::Erfc),
        (ExecOp::Xlogy, StdTensorOp::Xlogy),
        (ExecOp::Silu, StdTensorOp::Silu),
        (ExecOp::Softplus, StdTensorOp::Softplus),
        (ExecOp::Gelu, StdTensorOp::Gelu),
        (ExecOp::GeluTanh, StdTensorOp::GeluTanh),
        (
            ExecOp::ReduceSumSquares { axes: vec![0] },
            StdTensorOp::ReduceSumSquares { axes: vec![0] },
        ),
        (
            ExecOp::ReduceMax { axes: vec![0] },
            StdTensorOp::ReduceMax { axes: vec![0] },
        ),
        (
            ExecOp::ReduceMin { axes: vec![0] },
            StdTensorOp::ReduceMin { axes: vec![0] },
        ),
        (ExecOp::Triu { k: 1 }, StdTensorOp::Triu { k: 1 }),
        (
            ExecOp::Reverse { axes: vec![0] },
            StdTensorOp::Reverse { axes: vec![0] },
        ),
        (
            ExecOp::ShapeOf { axis: 0 },
            StdTensorOp::ShapeOf { axis: 0 },
        ),
        (
            ExecOp::PadToMatch { axis: 0 },
            StdTensorOp::PadToMatch { axis: 0 },
        ),
    ];
    for (op, expected) in cases {
        assert_eq!(
            exec_op_to_std_for_shape(&op, &input),
            Some(expected),
            "unexpected standard-op mapping for {op:?}"
        );
    }
    assert_eq!(
        exec_op_to_std_for_shape(&ExecOp::DynamicTruncate { axis: 0 }, &input),
        None
    );
}
