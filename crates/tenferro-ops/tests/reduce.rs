mod common;

use common::{layouts, logical};
use num_complex::{Complex32, Complex64};
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into, run_into_with_modes, Dim, Dims, Error, Input, Meta, Metas, Op, Shapes},
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{Reduce, ReduceKind};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

fn reduce(kind: ReduceKind, axes: &[usize]) -> Reduce {
    Reduce::new(kind, axes.to_vec())
}

#[test]
fn reductions_cover_axes_dtypes_and_keepdims() {
    let mut e = engine();
    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let sum0 = apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&sum0), [3.0, 7.0, 11.0]);
    assert_eq!(sum0.layout().dims(), &[3]);
    let sum1 = apply(&reduce(ReduceKind::Sum, &[1]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&sum1), [9.0, 12.0]);
    let all = apply(&reduce(ReduceKind::Sum, &[0, 1]), &mut e, [&x]).unwrap();
    assert_eq!(all.layout().dims(), &[] as &[usize]);
    assert_eq!(logical::<f64>(&all), [21.0]);

    let max0 = apply(&reduce(ReduceKind::Max, &[0]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&max0), [2.0, 4.0, 6.0]);
    let min1 = apply(&reduce(ReduceKind::Min, &[1]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&min1), [1.0, 2.0]);
    let prod1 = apply(&reduce(ReduceKind::Prod, &[1]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&prod1), [15.0, 48.0]);
    let squares0 = apply(&reduce(ReduceKind::SumSquares, &[0]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&squares0), [5.0, 25.0, 61.0]);
    let mean1 = apply(&reduce(ReduceKind::Mean, &[1]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&mean1), [3.0, 4.0]);

    let keep = Reduce::new(ReduceKind::Sum, vec![1]).with_keepdims(true);
    assert_eq!(keep.kind(), ReduceKind::Sum);
    assert_eq!(keep.axes(), &[1]);
    assert!(keep.keeps_dims());
    let kept = apply(&keep, &mut e, [&x]).unwrap();
    assert_eq!(kept.layout().dims(), &[2, 1]);
    assert_eq!(logical::<f64>(&kept), [9.0, 12.0]);
    let keep_all = Reduce::new(ReduceKind::Max, vec![0, 1]).with_keepdims(true);
    let kept_all = apply(&keep_all, &mut e, [&x]).unwrap();
    assert_eq!(kept_all.layout().dims(), &[1, 1]);
    assert_eq!(logical::<f64>(&kept_all), [6.0]);

    let x32 = Tensor::new([2, 3], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let mean32 = apply(&reduce(ReduceKind::Mean, &[0]), &mut e, [&x32]).unwrap();
    assert_eq!(logical::<f32>(&mean32), [1.5, 3.5, 5.5]);

    let ints = Tensor::new([2, 2], &[i32::MAX, 1, i32::MAX, 2])
        .unwrap()
        .into_dyn();
    let isum = apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&ints]).unwrap();
    assert_eq!(logical::<i32>(&isum), [i32::MIN, i32::MAX.wrapping_add(2)]);
    let ints = Tensor::new([2, 2], &[i32::MIN, -1, i32::MAX, 2])
        .unwrap()
        .into_dyn();
    let iprod = apply(&reduce(ReduceKind::Prod, &[0]), &mut e, [&ints]).unwrap();
    assert_eq!(logical::<i32>(&iprod), [i32::MIN, -2]);
    let i64s = Tensor::new([2], &[i64::MAX, 2]).unwrap().into_dyn();
    let isum64 = apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&i64s]).unwrap();
    assert_eq!(logical::<i64>(&isum64), [i64::MIN.wrapping_add(1)]);
    let iprod64 = apply(&reduce(ReduceKind::Prod, &[0]), &mut e, [&i64s]).unwrap();
    assert_eq!(logical::<i64>(&iprod64), [-2]);

    let complex = Tensor::new([2], &[Complex64::new(1.0, 1.0), Complex64::new(2.0, 2.0)])
        .unwrap()
        .into_dyn();
    let csum = apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&complex]).unwrap();
    assert_eq!(logical::<Complex64>(&csum), [Complex64::new(3.0, 3.0)]);
    let cprod = apply(&reduce(ReduceKind::Prod, &[0]), &mut e, [&complex]).unwrap();
    assert_eq!(logical::<Complex64>(&cprod), [Complex64::new(0.0, 4.0)]);
    let cmean = apply(&reduce(ReduceKind::Mean, &[0]), &mut e, [&complex]).unwrap();
    assert_eq!(logical::<Complex64>(&cmean), [Complex64::new(1.5, 1.5)]);

    let c32 = Tensor::new([2], &[Complex32::new(1.0, 1.0), Complex32::new(2.0, 2.0)])
        .unwrap()
        .into_dyn();
    let csum32 = apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&c32]).unwrap();
    assert_eq!(logical::<Complex32>(&csum32), [Complex32::new(3.0, 3.0)]);
    let cmean32 = apply(&reduce(ReduceKind::Mean, &[0]), &mut e, [&c32]).unwrap();
    assert_eq!(logical::<Complex32>(&cmean32), [Complex32::new(1.5, 1.5)]);
}

#[test]
fn reduction_zero_axes_identities_and_empty_folds() {
    let mut e = engine();
    let empty = Tensor::from_host_buffer(
        Layout::new(&[0, 2], &[2, 1], 0).unwrap(),
        Vec::<f64>::new().into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let sum = apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&empty]).unwrap();
    assert_eq!(sum.layout().dims(), &[2]);
    assert_eq!(logical::<f64>(&sum), [0.0, 0.0]);
    let prod = apply(&reduce(ReduceKind::Prod, &[0]), &mut e, [&empty]).unwrap();
    assert_eq!(logical::<f64>(&prod), [1.0, 1.0]);
    let squares = apply(&reduce(ReduceKind::SumSquares, &[0]), &mut e, [&empty]).unwrap();
    assert_eq!(logical::<f64>(&squares), [0.0, 0.0]);
    let mean = apply(&reduce(ReduceKind::Mean, &[0]), &mut e, [&empty]).unwrap();
    assert!(logical::<f64>(&mean).iter().all(|v| v.is_nan()));
    assert!(matches!(
        apply(&reduce(ReduceKind::Max, &[0]), &mut e, [&empty]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(&reduce(ReduceKind::Min, &[0]), &mut e, [&empty]),
        Err(Error::Shape)
    ));

    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    for kind in [
        ReduceKind::Sum,
        ReduceKind::Prod,
        ReduceKind::Max,
        ReduceKind::Min,
        ReduceKind::Mean,
    ] {
        let out = apply(&reduce(kind, &[]), &mut e, [&x]).unwrap();
        assert_eq!(out.layout().dims(), &[2, 3]);
        assert_eq!(logical::<f64>(&out), logical::<f64>(&x));
        let kept = apply(&reduce(kind, &[]).with_keepdims(true), &mut e, [&x]).unwrap();
        assert_eq!(kept.layout().dims(), &[2, 3]);
    }
    let squares = apply(&reduce(ReduceKind::SumSquares, &[]), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&squares), [1.0, 4.0, 9.0, 16.0, 25.0, 36.0]);
}

#[test]
fn reductions_propagate_nan_honor_conjugation_and_read_strided_views() {
    let mut e = engine();
    let mixed = Tensor::new([3], &[1.0_f64, f64::NAN, 3.0])
        .unwrap()
        .into_dyn();
    let max = apply(&reduce(ReduceKind::Max, &[0]), &mut e, [&mixed]).unwrap();
    assert!(logical::<f64>(&max)[0].is_nan());
    let min = apply(&reduce(ReduceKind::Min, &[0]), &mut e, [&mixed]).unwrap();
    assert!(logical::<f64>(&min)[0].is_nan());

    let values = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    for view in layouts(&values) {
        let compact = Tensor::new([2, 3], &values).unwrap().into_dyn();
        let want = apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&compact]).unwrap();
        let got = apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&view]).unwrap();
        assert_eq!(logical::<f64>(&got), logical::<f64>(&want));
    }

    let complex = Tensor::new(
        [2, 2],
        &[
            Complex64::new(1.0, 2.0),
            Complex64::new(3.0, 4.0),
            Complex64::new(5.0, 6.0),
            Complex64::new(7.0, 8.0),
        ],
    )
    .unwrap()
    .into_dyn();
    let sum = apply(
        &reduce(ReduceKind::Sum, &[0]),
        &mut e,
        [Input::from(&complex).conj()],
    )
    .unwrap();
    assert_eq!(
        logical::<Complex64>(&sum),
        [Complex64::new(4.0, -6.0), Complex64::new(12.0, -14.0)]
    );
    let prod = apply(
        &reduce(ReduceKind::Prod, &[0]),
        &mut e,
        [Input::from(&complex).conj()],
    )
    .unwrap();
    let want_prod = apply(&reduce(ReduceKind::Prod, &[0]), &mut e, [&complex]).unwrap();
    assert_eq!(
        logical::<Complex64>(&prod),
        logical::<Complex64>(&want_prod)
            .into_iter()
            .map(|z| z.conj())
            .collect::<Vec<_>>()
    );
    let mean = apply(
        &reduce(ReduceKind::Mean, &[0]),
        &mut e,
        [Input::from(&complex).conj()],
    )
    .unwrap();
    assert_eq!(
        logical::<Complex64>(&mean),
        [Complex64::new(2.0, -3.0), Complex64::new(6.0, -7.0)]
    );
}

#[test]
fn reduction_destinations_stage_combine_and_refuse_bad_shapes() {
    let mut e = engine();
    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let op = reduce(ReduceKind::Sum, &[0]);

    let mut staged =
        Tensor::from_host_buffer(Layout::new(&[3], &[2], 0).unwrap(), vec![0.0_f64; 6].into())
            .ok()
            .unwrap()
            .into_dyn();
    run_into(&op, &mut e, [&x], std::slice::from_mut(&mut staged)).unwrap();
    assert_eq!(logical::<f64>(&staged), [3.0, 7.0, 11.0]);

    let mut combined = Tensor::new([3], &[10.0_f64, 20.0, 30.0])
        .unwrap()
        .into_dyn();
    run_into_with_modes(
        &op,
        &mut e,
        [&x],
        std::slice::from_mut(&mut combined),
        &[TargetMode::Combine {
            alpha: Coeff::real(1.0),
            beta: Coeff::real(1.0),
        }],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&combined), [13.0, 27.0, 41.0]);

    let mut wrong = Tensor::new([2], &[0.0_f64, 0.0]).unwrap().into_dyn();
    assert!(matches!(
        run_into(&op, &mut e, [&x], std::slice::from_mut(&mut wrong)),
        Err(Error::Shape)
    ));

    let bools = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    assert!(matches!(
        apply(&reduce(ReduceKind::Sum, &[0]), &mut e, [&bools]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&reduce(ReduceKind::Max, &[0]), &mut e, [&complex_2()]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&reduce(ReduceKind::SumSquares, &[0]), &mut e, [&i32s()]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&reduce(ReduceKind::Mean, &[0]), &mut e, [&i32s()]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&reduce(ReduceKind::Sum, &[2]), &mut e, [&x]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(&reduce(ReduceKind::Sum, &[0, 0]), &mut e, [&x]),
        Err(Error::Shape)
    ));
}

fn complex_2() -> Tensor {
    Tensor::new([2], &[Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)])
        .unwrap()
        .into_dyn()
}

fn i32s() -> Tensor {
    Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn()
}

#[test]
fn empty_complex_mean_and_scalar_reduction() {
    #[derive(Debug)]
    struct Host;
    impl tenferro_core::engine::Device for Host {}
    let mut e = tenferro_core::engine::Engine::new(Host);
    let mean = reduce(ReduceKind::Mean, &[0]);
    let x32 = Tensor::new([0], &[] as &[Complex32]).unwrap().into_dyn();
    let x64 = Tensor::new([0], &[] as &[Complex64]).unwrap().into_dyn();
    let y32 = apply(&mean, &mut e, [&x32]).unwrap();
    let y64 = apply(&mean, &mut e, [&x64]).unwrap();
    let val32 = logical::<Complex32>(&y32)[0];
    let val64 = logical::<Complex64>(&y64)[0];
    assert!(val32.re.is_nan() && val32.im == 0.0);
    assert!(val64.re.is_nan() && val64.im == 0.0);

    let scalar = Tensor::new([], &[Complex32::new(2.0, 3.0)])
        .unwrap()
        .into_dyn();
    let out = apply(
        &reduce(ReduceKind::Sum, &[]),
        &mut e,
        [Input::from(&scalar).conj()],
    )
    .unwrap();
    assert!(out.layout().dims().is_empty());
    assert_eq!(logical::<Complex32>(&out), [Complex32::new(2.0, -3.0)]);

    let x = Tensor::new([2], &[Complex32::new(1.0, 2.0), Complex32::new(3.0, 4.0)])
        .unwrap()
        .into_dyn();
    let out = apply(&mean, &mut e, [Input::from(&x).conj()]).unwrap();
    assert_eq!(logical::<Complex32>(&out), [Complex32::new(2.0, -3.0)]);
}

#[test]
fn extrema_inference_requires_a_nonempty_reduced_axis() {
    for kind in [ReduceKind::Max, ReduceKind::Min] {
        let op = reduce(kind, &[0]);
        let mut shapes = Shapes::new();
        let n = shapes.symbolic().unwrap();
        let mut y = Metas::default();
        assert!(matches!(
            op.infer(
                &mut shapes,
                &[Meta::new(
                    DType::F64,
                    Dims::from(&[Dim::new(0), Dim::new(2)][..])
                )],
                &mut y
            ),
            Err(Error::Shape)
        ));
        op.infer(
            &mut shapes,
            &[Meta::new(DType::F64, Dims::from(&[n, Dim::new(2)][..]))],
            &mut y,
        )
        .unwrap();
        assert_eq!(
            shapes.guards()[0].kind,
            tenferro_core::op::GuardKind::AtLeast
        );
        assert!(shapes.bind(&[1]).is_ok());
        assert!(matches!(shapes.bind(&[0]), Err(Error::Shape)));
    }
}

#[test]
fn reduction_symbolic_inference_keeps_extents_and_keepdims() {
    let mut shapes = Shapes::new();
    let n = shapes.symbolic().unwrap();
    let x = Meta::new(DType::F64, Dims::from(&[n, Dim::new(3)][..]));
    let mut y = Metas::new();
    reduce(ReduceKind::Sum, &[0])
        .infer(&mut shapes, std::slice::from_ref(&x), &mut y)
        .unwrap();
    assert_eq!(y[0].dims.len(), 1);
    assert_eq!(y[0].dims[0], Dim::new(3));

    let mut y = Metas::new();
    Reduce::new(ReduceKind::Mean, vec![1])
        .with_keepdims(true)
        .infer(&mut shapes, std::slice::from_ref(&x), &mut y)
        .unwrap();
    assert_eq!(y[0].dims.len(), 2);
    assert_eq!(y[0].dims[0], n);
    assert_eq!(y[0].dims[1], Dim::new(1));
}
