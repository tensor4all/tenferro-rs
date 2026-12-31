mod common;

use tenferro_core::{
    op::{apply, Dim, Dims, Error, Meta, Metas, Op, Shapes},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{
    BinaryOp, BroadcastInDim, Concatenate, DotGeneral, DynamicSlice, DynamicTruncate,
    DynamicUpdateSlice, ExpandDims, ExtractDiag, Gather, IndexSelect, Map, MatMul, Norm, Pad,
    PadToMatch, Reduce, ReduceKind, Reshape, Scatter, Softmax, Squeeze, Transpose, UnaryOp,
};

#[test]
fn symbolic_inference_matches_concrete_inference_for_elementwise_ops() {
    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let x = Meta::new(DType::F64, Dims::from(&[n, Dim::new(2)][..]));
    let mut y = Metas::new();
    Map::unary(UnaryOp::Exp)
        .infer(&mut shapes, std::slice::from_ref(&x), &mut y)
        .unwrap();
    assert_eq!(y[0].dtype, DType::F64);
    assert_eq!(y[0].dims[0], n);
    assert_eq!(y[0].dims[1], Dim::new(2));

    let mut y = Metas::new();
    Map::binary(BinaryOp::Add)
        .infer(&mut shapes, &[x.clone(), x.clone()], &mut y)
        .unwrap();
    assert_eq!(y[0].dims[0], n);

    let scalar = Meta::new(DType::F64, Dims::new(&[]));
    let mut y = Metas::new();
    Map::binary(BinaryOp::Mul)
        .infer(&mut shapes, &[scalar, x.clone()], &mut y)
        .unwrap();
    assert_eq!(y[0].dims[0], n);

    let one = Meta::new(DType::F64, Dims::new(&[1, 2]));
    let mut y = Metas::new();
    Map::binary(BinaryOp::Add)
        .infer(&mut shapes, &[one, x.clone()], &mut y)
        .unwrap();
    assert_eq!(y[0].dims[0], n);

    let unknown = Meta::new(DType::F64, Dims::from(&[n, Dim::new(3)][..]));
    let mut y = Metas::new();
    assert!(Map::binary(BinaryOp::Add)
        .infer(&mut shapes, &[x, unknown], &mut y)
        .is_err());
}

#[test]
fn concrete_broadcast_shapes_and_errors_match() {
    let mut shapes = Shapes::new();
    let a = Meta::new(DType::F64, Dims::new(&[2, 1]));
    let b = Meta::new(DType::F64, Dims::new(&[1, 3]));
    let mut y = Metas::new();
    Map::binary(BinaryOp::Add)
        .infer(&mut shapes, &[a.clone(), b.clone()], &mut y)
        .unwrap();
    assert!(y[0].dims.is(&[2, 3]));

    let bad = Meta::new(DType::F64, Dims::new(&[3, 2]));
    let mut y = Metas::new();
    assert!(Map::binary(BinaryOp::Add)
        .infer(&mut shapes, &[a, bad], &mut y)
        .is_err());
}

#[test]
fn apply_reports_shape_dtype_and_arity_errors_before_writing() {
    let mut e = serial();
    let x = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let y = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    assert!(matches!(
        apply(&Map::binary(BinaryOp::Add), &mut e, [&x, &y]),
        Err(Error::Shape)
    ));
    let bools = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    assert!(matches!(
        apply(&Map::unary(UnaryOp::Exp), &mut e, [&bools]),
        Err(Error::Unsupported)
    ));
}

#[test]
fn symbolic_inference_covers_structural_indexing_and_dynamic_ops() {
    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let x = Meta::new(DType::F64, Dims::from(&[n, Dim::new(3), Dim::new(4)][..]));

    let mut y = Metas::new();
    Transpose::new([2, 0, 1])
        .infer(&mut shapes, std::slice::from_ref(&x), &mut y)
        .unwrap();
    assert_eq!(y[0].dims[0], Dim::new(4));
    assert_eq!(y[0].dims[1], n);
    assert_eq!(y[0].dims[2], Dim::new(3));

    let matrix = Meta::new(DType::F64, Dims::from(&[n, Dim::new(3)][..]));
    let mut y = Metas::new();
    ExpandDims::new([0, -1])
        .infer(&mut shapes, std::slice::from_ref(&matrix), &mut y)
        .unwrap();
    assert_eq!(y[0].dims.len(), 4);
    assert_eq!(y[0].dims[0], Dim::new(1));
    assert_eq!(y[0].dims[1], n);
    assert_eq!(y[0].dims[3], Dim::new(1));

    let unit = Meta::new(DType::F64, Dims::from(&[Dim::new(1), n, Dim::new(1)][..]));
    let mut y = Metas::new();
    Squeeze::new([0, -1])
        .infer(&mut shapes, std::slice::from_ref(&unit), &mut y)
        .unwrap();
    assert_eq!(y[0].dims.len(), 1);
    assert_eq!(y[0].dims[0], n);

    let mut y = Metas::new();
    Concatenate::new(0)
        .infer(&mut shapes, &[matrix.clone(), matrix.clone()], &mut y)
        .unwrap();
    assert_eq!(shapes.bind(&[3]).unwrap().extent(y[0].dims[0]).unwrap(), 6);
    assert_eq!(y[0].dims[1], Dim::new(3));

    let vector = Meta::new(DType::F64, Dims::from(&[n][..]));
    let mut y = Metas::new();
    Pad {
        edge_padding_low: vec![1],
        edge_padding_high: vec![2],
        interior_padding: vec![0],
    }
    .infer(&mut shapes, std::slice::from_ref(&vector), &mut y)
    .unwrap();
    assert_eq!(shapes.bind(&[3]).unwrap().extent(y[0].dims[0]).unwrap(), 6);

    let mut y = Metas::new();
    BroadcastInDim {
        shape: vec![2, 3],
        dims: vec![1],
    }
    .infer(
        &mut shapes,
        &[Meta::new(DType::F64, Dims::new(&[3]))],
        &mut y,
    )
    .unwrap();
    assert!(y[0].dims.is(&[2, 3]));

    let mut y = Metas::new();
    ExtractDiag::new(0, 1)
        .infer(&mut shapes, std::slice::from_ref(&matrix), &mut y)
        .unwrap();
    assert_eq!(y[0].dims.len(), 1);
    assert_eq!(shapes.bind(&[4]).unwrap().extent(y[0].dims[0]).unwrap(), 3);

    let operand = Meta::new(DType::F64, Dims::new(&[5]));
    let indices = Meta::new(DType::I64, Dims::from(&[n, Dim::new(1)][..]));
    let mut y = Metas::new();
    Gather {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    }
    .infer(&mut shapes, &[operand, indices], &mut y)
    .unwrap();
    assert_eq!(y[0].dims.len(), 1);
    assert_eq!(y[0].dims[0], n);

    let mut y = Metas::new();
    DynamicTruncate::new(0)
        .infer(
            &mut shapes,
            &[matrix.clone(), Meta::new(DType::I64, Dims::new(&[]))],
            &mut y,
        )
        .unwrap();
    assert_eq!(y[0].extent, tenferro_core::op::Extent::Deferred);
    assert_eq!(y[0].dims.len(), 2);
    assert!(y[0].dims[0].concrete().is_none());
    assert_eq!(y[0].dims[1], Dim::new(3));

    let mut shapes = Shapes::new();
    let m = shapes.symbolic().unwrap();
    let mut y = Metas::new();
    Reshape::new([6])
        .infer(
            &mut shapes,
            &[Meta::new(DType::F64, Dims::from(&[m, Dim::new(2)][..]))],
            &mut y,
        )
        .unwrap();
    assert_eq!(shapes.bind(&[3]).unwrap().extent(y[0].dims[0]).unwrap(), 6);

    let mut shapes = Shapes::new();
    let p = shapes.symbolic().unwrap();
    let vector = Meta::new(DType::F64, Dims::from(&[p][..]));
    let mut y = Metas::new();
    PadToMatch::new(0)
        .infer(
            &mut shapes,
            &[vector, Meta::new(DType::F64, Dims::new(&[4]))],
            &mut y,
        )
        .unwrap();
    assert_eq!(shapes.bind(&[2]).unwrap().extent(y[0].dims[0]).unwrap(), 4);
    assert_eq!(shapes.bind(&[6]).unwrap().extent(y[0].dims[0]).unwrap(), 6);
}

#[test]
fn symbolic_inference_records_index_vector_and_dynamic_extent_guards() {
    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::new(&[5]));
    let indices = Meta::new(DType::I64, Dims::from(&[n, Dim::new(5)][..]));
    let gather = Gather {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    };
    let mut y = Metas::new();
    assert!(matches!(
        gather.infer(&mut shapes, &[operand, indices], &mut y),
        Err(Error::Shape)
    ));

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::new(&[3, 4]));
    let indices = Meta::new(DType::I64, Dims::from(&[n][..]));
    let gather = Gather {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0, 1],
        start_index_map: vec![0, 1],
        index_vector_dim: 1,
        slice_sizes: vec![1, 1],
    };
    let mut y = Metas::new();
    assert!(matches!(
        gather.infer(&mut shapes, &[operand, indices], &mut y),
        Err(Error::Shape)
    ));

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::new(&[5]));
    let indices = Meta::new(DType::I64, Dims::from(&[n][..]));
    let gather = Gather {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 0,
        slice_sizes: vec![1],
    };
    let mut y = Metas::new();
    gather
        .infer(&mut shapes, &[operand, indices], &mut y)
        .unwrap();
    assert!(shapes.bind(&[2]).is_err());
    assert!(shapes.bind(&[1]).is_ok());

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::new(&[5]));
    let indices = Meta::new(DType::I64, Dims::from(&[n, Dim::new(5)][..]));
    let updates = Meta::new(DType::F64, Dims::from(&[n][..]));
    let scatter = Scatter {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    };
    let mut y = Metas::new();
    assert!(matches!(
        scatter.infer(&mut shapes, &[operand, indices, updates], &mut y),
        Err(Error::Shape)
    ));

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::new(&[3, 4]));
    let indices = Meta::new(DType::I64, Dims::from(&[n][..]));
    let updates = Meta::new(DType::F64, Dims::from(&[n][..]));
    let scatter = Scatter {
        update_window_dims: vec![],
        inserted_window_dims: vec![0, 1],
        scatter_dims_to_operand_dims: vec![0, 1],
        index_vector_dim: 1,
    };
    let mut y = Metas::new();
    assert!(matches!(
        scatter.infer(&mut shapes, &[operand, indices, updates], &mut y),
        Err(Error::Shape)
    ));

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::new(&[5]));
    let indices = Meta::new(DType::I64, Dims::from(&[n][..]));
    let updates = Meta::new(DType::F64, Dims::new(&[]));
    let scatter = Scatter {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 0,
    };
    let mut y = Metas::new();
    scatter
        .infer(&mut shapes, &[operand, indices, updates], &mut y)
        .unwrap();
    assert!(shapes.bind(&[2]).is_err());
    assert!(shapes.bind(&[1]).is_ok());

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let m = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::from(&[n][..]));
    let indices = Meta::new(DType::I64, Dims::new(&[1]));
    let updates = Meta::new(DType::F64, Dims::from(&[m][..]));
    let scatter = Scatter {
        update_window_dims: vec![0],
        inserted_window_dims: vec![],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 0,
    };
    let mut y = Metas::new();
    scatter
        .infer(&mut shapes, &[operand, indices, updates], &mut y)
        .unwrap();
    assert!(shapes.bind(&[3, 4]).is_err());
    assert!(shapes.bind(&[4, 3]).is_ok());

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::new(&[4]));
    let starts = Meta::new(DType::I64, Dims::from(&[n][..]));
    let mut y = Metas::new();
    DynamicSlice {
        slice_sizes: vec![1],
    }
    .infer(&mut shapes, &[operand, starts], &mut y)
    .unwrap();
    assert!(shapes.bind(&[2]).is_err());
    assert!(shapes.bind(&[1]).is_ok());

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::from(&[n][..]));
    let starts = Meta::new(DType::I64, Dims::new(&[1]));
    let mut y = Metas::new();
    DynamicSlice {
        slice_sizes: vec![2],
    }
    .infer(&mut shapes, &[operand, starts], &mut y)
    .unwrap();
    assert!(shapes.bind(&[1]).is_err());
    assert!(shapes.bind(&[2]).is_ok());

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::new(&[4]));
    let update = Meta::new(DType::F64, Dims::new(&[2]));
    let starts = Meta::new(DType::I64, Dims::from(&[n][..]));
    let mut y = Metas::new();
    DynamicUpdateSlice
        .infer(&mut shapes, &[operand, update, starts], &mut y)
        .unwrap();
    assert!(shapes.bind(&[2]).is_err());
    assert!(shapes.bind(&[1]).is_ok());

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::from(&[n][..]));
    let update = Meta::new(DType::F64, Dims::new(&[2]));
    let starts = Meta::new(DType::I64, Dims::new(&[1]));
    let mut y = Metas::new();
    DynamicUpdateSlice
        .infer(&mut shapes, &[operand, update, starts], &mut y)
        .unwrap();
    assert!(shapes.bind(&[1]).is_err());
    assert!(shapes.bind(&[2]).is_ok());

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::from(&[n][..]));
    let mut y = Metas::new();
    IndexSelect::new(0, [2])
        .infer(&mut shapes, std::slice::from_ref(&operand), &mut y)
        .unwrap();
    assert!(shapes.bind(&[2]).is_err());
    assert!(shapes.bind(&[3]).is_ok());

    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let operand = Meta::new(DType::F64, Dims::from(&[n][..]));
    let mut y = Metas::new();
    assert!(IndexSelect::new(0, [usize::MAX])
        .infer(&mut shapes, std::slice::from_ref(&operand), &mut y)
        .is_err());
}

#[test]
fn symbolic_inference_matches_concrete_inference_for_row_and_reduction_ops() {
    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let x = Meta::new(DType::F64, Dims::from(&[n, Dim::new(3)][..]));

    let mut y = Metas::new();
    Reduce::new(ReduceKind::Sum, vec![0])
        .infer(&mut shapes, std::slice::from_ref(&x), &mut y)
        .unwrap();
    assert_eq!(y[0].dims.len(), 1);
    assert_eq!(y[0].dims[0], Dim::new(3));

    let mut y = Metas::new();
    Softmax::plain(1)
        .infer(&mut shapes, std::slice::from_ref(&x), &mut y)
        .unwrap();
    assert_eq!(y[0].dims.len(), 2);
    assert_eq!(y[0].dims[0], n);

    let mut y = Metas::new();
    let mask = Meta::new(DType::Bool, Dims::from(&[Dim::new(1), Dim::new(3)][..]));
    Softmax::masked(0)
        .infer(&mut shapes, &[x.clone(), mask], &mut y)
        .unwrap();
    assert_eq!(y[0].dims[0], n);

    let mut y = Metas::new();
    let weight = Meta::new(DType::F64, Dims::from(&[n][..]));
    Norm::layer(0, 1e-5)
        .with_affine(true, false)
        .infer(&mut shapes, &[x.clone(), weight], &mut y)
        .unwrap();
    assert_eq!(y[0].dims[0], n);
    assert_eq!(y[0].dims[1], Dim::new(3));
}

#[test]
fn symbolic_contraction_inference_matches_concrete_shapes() {
    let mut shapes = Shapes::new();
    let m = shapes.symbolic().unwrap();
    let k = shapes.symbolic().unwrap();
    let n = shapes.symbolic().unwrap();
    let lhs = Meta::new(DType::F64, Dims::from(&[m, k][..]));
    let rhs = Meta::new(DType::F64, Dims::from(&[k, n][..]));
    let mut y = Metas::new();
    MatMul
        .infer(&mut shapes, &[lhs.clone(), rhs.clone()], &mut y)
        .unwrap();
    assert_eq!(y[0].dtype, DType::F64);
    assert_eq!(y[0].dims[0], m);
    assert_eq!(y[0].dims[1], n);

    let mut y = Metas::new();
    DotGeneral::new(&[1], &[0], &[], &[])
        .infer(&mut shapes, &[lhs, rhs], &mut y)
        .unwrap();
    assert_eq!(y[0].dims[0], m);
    assert_eq!(y[0].dims[1], n);

    let mut y = Metas::new();
    assert!(MatMul
        .infer(
            &mut shapes,
            &[
                Meta::new(DType::F64, Dims::new(&[2, 3])),
                Meta::new(DType::F64, Dims::new(&[2, 3])),
            ],
            &mut y,
        )
        .is_err());
}
