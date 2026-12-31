mod common;

use tenferro_core::{
    op::{apply, Dim, Dims, Error, Meta, Metas, Op, Shapes},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{
    BinaryOp, DotGeneral, Map, MatMul, Norm, Reduce, ReduceKind, Softmax, UnaryOp,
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
