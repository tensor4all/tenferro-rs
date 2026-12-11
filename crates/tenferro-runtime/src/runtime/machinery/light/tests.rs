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
