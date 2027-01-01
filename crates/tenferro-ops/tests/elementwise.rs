mod common;

use common::{layouts, logical, padded};
use num_complex::{Complex32, Complex64};
use std::slice::from_mut;
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into, run_into_with_modes, Error, Input},
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{BinaryOp, CompareDir, FillOp, Map, TernaryOp, UnaryOp};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

#[test]
fn basic_binary_arithmetic_covers_layouts_and_dtypes() {
    let mut e = engine();
    let x = [1.0_f64, -2.0, 3.0, 4.0, -5.0, 6.0];
    let y = [10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0];
    for op in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div] {
        let expected: Vec<f64> = match op {
            BinaryOp::Add => x.iter().zip(&y).map(|(a, b)| a + b).collect(),
            BinaryOp::Sub => x.iter().zip(&y).map(|(a, b)| a - b).collect(),
            BinaryOp::Mul => x.iter().zip(&y).map(|(a, b)| a * b).collect(),
            BinaryOp::Div => x.iter().zip(&y).map(|(a, b)| a / b).collect(),
            _ => unreachable!(),
        };
        let a = Tensor::new([2, 3], &x).unwrap().into_dyn();
        let b = Tensor::new([2, 3], &y).unwrap().into_dyn();
        let out = apply(&Map::binary(op), &mut e, [&a, &b]).unwrap();
        assert_eq!(logical::<f64>(&out), expected);
    }
    let x = [1_i32, -2, 3, 4, -5, 6];
    let y = [10_i32, 20, 30, 40, 50, 60];
    for op in [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Rem,
    ] {
        let expected: Vec<i32> = match op {
            BinaryOp::Add => x.iter().zip(&y).map(|(a, b)| a + b).collect(),
            BinaryOp::Sub => x.iter().zip(&y).map(|(a, b)| a - b).collect(),
            BinaryOp::Mul => x.iter().zip(&y).map(|(a, b)| a * b).collect(),
            BinaryOp::Div => x.iter().zip(&y).map(|(a, b)| a / b).collect(),
            BinaryOp::Rem => x.iter().zip(&y).map(|(a, b)| a % b).collect(),
            _ => unreachable!(),
        };
        let a = Tensor::new([2, 3], &x).unwrap().into_dyn();
        let b = Tensor::new([2, 3], &y).unwrap().into_dyn();
        let out = apply(&Map::binary(op), &mut e, [&a, &b]).unwrap();
        assert_eq!(logical::<i32>(&out), expected);
    }
}

#[test]
fn integer_arithmetic_wraps_and_unary_wraps() {
    let mut e = engine();
    let a = Tensor::new([3], &[i32::MAX, i32::MIN, 50])
        .unwrap()
        .into_dyn();
    let b = Tensor::new([3], &[1, -1, i32::MAX]).unwrap().into_dyn();
    let add = apply(&Map::binary(BinaryOp::Add), &mut e, [&a, &b]).unwrap();
    let sub = apply(&Map::binary(BinaryOp::Sub), &mut e, [&a, &b]).unwrap();
    let mul = apply(&Map::binary(BinaryOp::Mul), &mut e, [&a, &b]).unwrap();
    assert_eq!(logical::<i32>(&add), [i32::MIN, i32::MAX, -2_147_483_599]);
    assert_eq!(
        logical::<i32>(&sub),
        [2_147_483_646, -2_147_483_647, -2_147_483_597]
    );
    assert_eq!(logical::<i32>(&mul), [i32::MAX, i32::MIN, -50]);

    let input = Tensor::new([4], &[i32::MIN, -3, 0, 5]).unwrap().into_dyn();
    assert_eq!(
        logical::<i32>(&apply(&Map::unary(UnaryOp::Neg), &mut e, [&input]).unwrap()),
        [i32::MIN, 3, 0, -5]
    );
    assert_eq!(
        logical::<i32>(&apply(&Map::unary(UnaryOp::Abs), &mut e, [&input]).unwrap()),
        [i32::MIN, 3, 0, 5]
    );
    assert_eq!(
        logical::<i32>(&apply(&Map::unary(UnaryOp::Sign), &mut e, [&input]).unwrap()),
        [-1, -1, 0, 1]
    );

    let input = Tensor::new([4], &[i64::MIN, -2, 0, 7]).unwrap().into_dyn();
    assert_eq!(
        logical::<i64>(&apply(&Map::unary(UnaryOp::Neg), &mut e, [&input]).unwrap()),
        [i64::MIN, 2, 0, -7]
    );
    assert_eq!(
        logical::<i64>(&apply(&Map::unary(UnaryOp::Abs), &mut e, [&input]).unwrap()),
        [i64::MIN, 2, 0, 7]
    );
    assert_eq!(
        logical::<i64>(&apply(&Map::unary(UnaryOp::Sign), &mut e, [&input]).unwrap()),
        [-1, -1, 0, 1]
    );
}

#[test]
fn complex_abs_conj_and_sign_are_exact() {
    let mut e = engine();
    let values = [Complex64::new(3.0, 4.0), Complex64::new(-5.0, 12.0)];
    let input = Tensor::new([2], &values).unwrap().into_dyn();
    let abs = apply(&Map::unary(UnaryOp::Abs), &mut e, [&input]).unwrap();
    assert_eq!(abs.dtype(), DType::F64);
    assert_eq!(logical::<f64>(&abs), [5.0, 13.0]);
    let conj = apply(&Map::unary(UnaryOp::Conj), &mut e, [&input]).unwrap();
    assert_eq!(
        logical::<Complex64>(&conj),
        [Complex64::new(3.0, -4.0), Complex64::new(-5.0, -12.0)]
    );
    let sign = apply(&Map::unary(UnaryOp::Sign), &mut e, [&input]).unwrap();
    let got = logical::<Complex64>(&sign);
    assert!((got[0] - Complex64::new(0.6, 0.8)).norm() < 1e-15);
    assert!((got[1] - Complex64::new(-5.0 / 13.0, 12.0 / 13.0)).norm() < 1e-15);

    // Complex input conjugation is applied before the operation.
    let conj_abs = apply(
        &Map::unary(UnaryOp::Abs),
        &mut e,
        [Input::from(&input).conj()],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&conj_abs), [5.0, 13.0]);
    let conj_conj = apply(
        &Map::unary(UnaryOp::Conj),
        &mut e,
        [Input::from(&input).conj()],
    )
    .unwrap();
    assert_eq!(logical::<Complex64>(&conj_conj), values);
}

#[test]
fn integer_division_and_remainder_by_zero_are_refused() {
    let mut e = engine();
    for op in [BinaryOp::Div, BinaryOp::Rem] {
        let a = Tensor::new([2], &[4_i32, 8]).unwrap().into_dyn();
        let b = Tensor::new([2], &[2_i32, 0]).unwrap().into_dyn();
        let mut out = Tensor::new([2], &[9_i32, 9]).unwrap().into_dyn();
        let result = run_into(&Map::binary(op), &mut e, [&a, &b], from_mut(&mut out));
        assert!(result.is_err(), "{op:?}");
        assert_eq!(logical::<i32>(&out), [9, 9], "{op:?}");
    }
}

#[test]
fn maximum_and_minimum_propagate_nan_independently_of_order() {
    let mut e = engine();
    let a = Tensor::new([3], &[1.0_f64, f64::NAN, 3.0])
        .unwrap()
        .into_dyn();
    let b = Tensor::new([3], &[2.0_f64, 4.0, f64::NAN])
        .unwrap()
        .into_dyn();
    for op in [BinaryOp::Maximum, BinaryOp::Minimum] {
        let out = apply(&Map::binary(op), &mut e, [&a, &b]).unwrap();
        let got = logical::<f64>(&out);
        assert_eq!(
            got[0],
            if matches!(op, BinaryOp::Maximum) {
                2.0
            } else {
                1.0
            }
        );
        assert!(got[1].is_nan());
        assert!(got[2].is_nan());
        let out = apply(&Map::binary(op), &mut e, [&b, &a]).unwrap();
        let got = logical::<f64>(&out);
        assert!(got[1].is_nan());
        assert!(got[2].is_nan());
    }
}

#[test]
fn broadcasting_covers_general_and_scalar_shapes() {
    let mut e = engine();
    let a = Tensor::new([2, 1], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let b = Tensor::new([1, 3], &[10.0_f64, 20.0, 30.0])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::binary(BinaryOp::Add), &mut e, [&a, &b]).unwrap();
    assert_eq!(out.layout().dims(), &[2, 3]);
    assert_eq!(logical::<f64>(&out), [11.0, 12.0, 21.0, 22.0, 31.0, 32.0]);

    let scalar = Tensor::new([], &[2.0_f64]).unwrap().into_dyn();
    let out = apply(&Map::binary(BinaryOp::Mul), &mut e, [&a, &scalar]).unwrap();
    assert_eq!(logical::<f64>(&out), [2.0, 4.0]);
}

#[test]
fn rank_zero_real_scalar_promotes_against_complex_tensor() {
    let mut e = engine();
    let scalar = Tensor::new([], &[2.0_f64]).unwrap().into_dyn();
    let complex = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(-3.0, 0.5)])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::binary(BinaryOp::Add), &mut e, [&scalar, &complex]).unwrap();
    assert_eq!(
        logical::<Complex64>(&out),
        [Complex64::new(3.0, 2.0), Complex64::new(-1.0, 0.5)]
    );
    let out = apply(&Map::binary(BinaryOp::Sub), &mut e, [&complex, &scalar]).unwrap();
    assert_eq!(
        logical::<Complex64>(&out),
        [Complex64::new(-1.0, 2.0), Complex64::new(-5.0, 0.5)]
    );
    let scalar32 = Tensor::new([], &[2.0_f32]).unwrap().into_dyn();
    let complex32 = Tensor::new([1], &[Complex32::new(1.0, 2.0)])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::binary(BinaryOp::Mul), &mut e, [&scalar32, &complex32]).unwrap();
    assert_eq!(out.dtype(), DType::C32);
    assert_eq!(logical::<Complex32>(&out), [Complex32::new(2.0, 4.0)]);
}

#[test]
fn compare_clamp_and_select_match_their_scalar_definitions() {
    let mut e = engine();
    let a = Tensor::new([2, 1], &[1.0_f64, 5.0]).unwrap().into_dyn();
    let b = Tensor::new([1, 3], &[3.0_f64, 5.0, 0.0])
        .unwrap()
        .into_dyn();
    let eq = apply(
        &Map::binary(BinaryOp::Compare(CompareDir::Eq)),
        &mut e,
        [&a, &b],
    )
    .unwrap();
    assert_eq!(eq.dtype(), DType::Bool);
    assert_eq!(
        logical::<bool>(&eq),
        [false, false, false, true, false, false]
    );
    let gt = apply(
        &Map::binary(BinaryOp::Compare(CompareDir::Gt)),
        &mut e,
        [&a, &b],
    )
    .unwrap();
    assert_eq!(
        logical::<bool>(&gt),
        [false, true, false, false, true, true]
    );

    let complex = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)])
        .unwrap()
        .into_dyn();
    let same = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(0.0, 0.0)])
        .unwrap()
        .into_dyn();
    let out = apply(
        &Map::binary(BinaryOp::Compare(CompareDir::Eq)),
        &mut e,
        [&complex, &same],
    )
    .unwrap();
    assert_eq!(logical::<bool>(&out), [true, false]);
    assert!(apply(
        &Map::binary(BinaryOp::Compare(CompareDir::Lt)),
        &mut e,
        [&complex, &same]
    )
    .is_err());

    let x = Tensor::new([3], &[-2.0_f64, f64::NAN, 3.0])
        .unwrap()
        .into_dyn();
    let lo = Tensor::new([3], &[-1.0_f64; 3]).unwrap().into_dyn();
    let hi = Tensor::new([3], &[1.0_f64; 3]).unwrap().into_dyn();
    let clamped = apply(&Map::ternary(TernaryOp::Clamp), &mut e, [&x, &lo, &hi]).unwrap();
    let got = logical::<f64>(&clamped);
    assert_eq!(got[0], -1.0);
    assert!(got[1].is_nan());
    assert_eq!(got[2], 1.0);

    let cond = Tensor::new([2, 1], &[true, false]).unwrap().into_dyn();
    let t = Tensor::new([1, 2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let f = Tensor::new([1, 2], &[3.0_f64, 4.0]).unwrap().into_dyn();
    let selected = apply(
        &Map::ternary(TernaryOp::WhereSelect),
        &mut e,
        [&cond, &t, &f],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&selected), [1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn scale_and_fill_cover_dtypes_and_errors() {
    let mut e = engine();
    let x = Tensor::new([2, 3], &[1.0_f64, -2.0, 3.0, 4.0, -5.0, 6.0])
        .unwrap()
        .into_dyn();
    let scaled = apply(&Map::scale_real(2.5), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&scaled), [2.5, -5.0, 7.5, 10.0, -12.5, 15.0]);
    let ints = Tensor::new([2], &[2_i32, -3]).unwrap().into_dyn();
    let scaled = apply(&Map::scale_real(2.6), &mut e, [&ints]).unwrap();
    assert_eq!(logical::<i32>(&scaled), [6, -9]);
    assert!(apply(&Map::scale_real(f64::NAN), &mut e, [&ints]).is_err());

    let z = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(-3.0, 0.5)])
        .unwrap()
        .into_dyn();
    let scaled = apply(&Map::scale_complex(Complex64::new(0.0, 1.0)), &mut e, [&z]).unwrap();
    assert_eq!(
        logical::<Complex64>(&scaled),
        [Complex64::new(-2.0, 1.0), Complex64::new(-0.5, -3.0)]
    );
    let real = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    assert!(apply(
        &Map::scale_complex(Complex64::new(1.0, 0.0)),
        &mut e,
        [&real]
    )
    .is_err());

    let zeros = apply(&Map::fill(FillOp::Zeros), &mut e, [&x]).unwrap();
    assert_eq!(logical::<f64>(&zeros), [0.0; 6]);
    let ones = apply(&Map::fill(FillOp::Ones), &mut e, [&ints]).unwrap();
    assert_eq!(logical::<i32>(&ones), [1, 1]);
    let bools = Tensor::new([3], &[false, true, false]).unwrap().into_dyn();
    let ones = apply(&Map::fill(FillOp::Ones), &mut e, [&bools]).unwrap();
    assert_eq!(logical::<bool>(&ones), [true, true, true]);
    let zeros = apply(&Map::fill(FillOp::Zeros), &mut e, [&bools]).unwrap();
    assert_eq!(logical::<bool>(&zeros), [false, false, false]);
}

#[test]
fn destinations_overwrite_stage_and_combine_without_reading_beta_zero() {
    let mut e = engine();
    let x = [1.0_f64, -2.0, 3.0, 4.0, -5.0, 6.0];
    let op = Map::unary(UnaryOp::Neg);
    let input = Tensor::new([2, 3], &x).unwrap().into_dyn();

    // Compact caller destination overwrite.
    let mut y = Tensor::new([2, 3], &[0.0_f64; 6]).unwrap().into_dyn();
    run_into(&op, &mut e, [&input], from_mut(&mut y)).unwrap();
    assert_eq!(logical::<f64>(&y), [-1.0, 2.0, -3.0, -4.0, 5.0, -6.0]);

    // Padded caller destination overwrite: the padding stays untouched.
    let gap = 77.0;
    let mut y = padded(&[0.0; 6], gap);
    run_into(&op, &mut e, [&input], from_mut(&mut y)).unwrap();
    assert_eq!(logical::<f64>(&y), [-1.0, 2.0, -3.0, -4.0, 5.0, -6.0]);
    assert_eq!(y.map().unwrap().host::<f64>().unwrap().data()[2], gap);
    assert_eq!(y.map().unwrap().host::<f64>().unwrap().data()[5], gap);

    // beta == 0 never reads a NaN destination.
    let nan = f64::NAN;
    let mut y = padded(&[nan; 6], gap);
    let mode = [TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(0.0),
    }];
    run_into_with_modes(&op, &mut e, [&input], from_mut(&mut y), &mode).unwrap();
    assert_eq!(logical::<f64>(&y), [-1.0, 2.0, -3.0, -4.0, 5.0, -6.0]);

    // Combine reads the destination.
    let mut y = padded(&[10.0; 6], gap);
    let mode = [TargetMode::Combine {
        alpha: Coeff::real(2.0),
        beta: Coeff::real(1.0),
    }];
    run_into_with_modes(&op, &mut e, [&input], from_mut(&mut y), &mode).unwrap();
    assert_eq!(logical::<f64>(&y), [8.0, 14.0, 4.0, 2.0, 20.0, -2.0]);
}

#[test]
fn strided_inputs_match_compact_inputs() {
    let mut e = engine();
    let values = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    for operand in layouts(&values) {
        let out = apply(&Map::unary(UnaryOp::Neg), &mut e, [&operand]).unwrap();
        assert_eq!(
            logical::<f64>(&out),
            values.iter().map(|v| -v).collect::<Vec<_>>()
        );
        let out = apply(&Map::binary(BinaryOp::Add), &mut e, [&operand, &operand]).unwrap();
        assert_eq!(
            logical::<f64>(&out),
            values.iter().map(|v| v + v).collect::<Vec<_>>()
        );
    }
}

#[test]
fn unsupported_dtypes_and_arities_are_refused() {
    let mut e = engine();
    let bools = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    assert!(matches!(
        apply(&Map::binary(BinaryOp::Add), &mut e, [&bools, &bools]),
        Err(Error::Unsupported)
    ));
    let complex = Tensor::new([2], &[Complex64::new(1.0, 2.0); 2])
        .unwrap()
        .into_dyn();
    assert!(matches!(
        apply(&Map::binary(BinaryOp::Rem), &mut e, [&complex, &complex]),
        Err(Error::Unsupported)
    ));
    let x = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    assert!(matches!(
        apply(&Map::binary(BinaryOp::Add), &mut e, [&x]),
        Err(Error::Shape)
    ));
}

#[test]
fn unary_ops_cover_every_supported_dtype() {
    let mut e = engine();
    let f32_in = Tensor::new([3], &[-2.0_f32, 0.0, 3.0]).unwrap().into_dyn();
    assert_eq!(
        logical::<f32>(&apply(&Map::unary(UnaryOp::Neg), &mut e, [&f32_in]).unwrap()),
        [2.0, 0.0, -3.0]
    );
    assert_eq!(
        logical::<f32>(&apply(&Map::unary(UnaryOp::Sign), &mut e, [&f32_in]).unwrap()),
        [-1.0, 0.0, 1.0]
    );
    assert_eq!(
        logical::<f32>(&apply(&Map::unary(UnaryOp::Abs), &mut e, [&f32_in]).unwrap()),
        [2.0, 0.0, 3.0]
    );
    assert_eq!(
        logical::<f32>(&apply(&Map::unary(UnaryOp::Conj), &mut e, [&f32_in]).unwrap()),
        [-2.0, 0.0, 3.0]
    );

    let f64_in = Tensor::new([3], &[-2.0_f64, 0.0, 3.0]).unwrap().into_dyn();
    assert_eq!(
        logical::<f64>(&apply(&Map::unary(UnaryOp::Sign), &mut e, [&f64_in]).unwrap()),
        [-1.0, 0.0, 1.0]
    );
    assert_eq!(
        logical::<f64>(&apply(&Map::unary(UnaryOp::Abs), &mut e, [&f64_in]).unwrap()),
        [2.0, 0.0, 3.0]
    );

    let c32_in = Tensor::new(
        [3],
        &[
            Complex32::new(3.0, 4.0),
            Complex32::new(-5.0, 12.0),
            Complex32::new(0.0, 0.0),
        ],
    )
    .unwrap()
    .into_dyn();
    assert_eq!(
        logical::<f32>(&apply(&Map::unary(UnaryOp::Abs), &mut e, [&c32_in]).unwrap()),
        [5.0, 13.0, 0.0]
    );
    assert_eq!(
        logical::<Complex32>(&apply(&Map::unary(UnaryOp::Neg), &mut e, [&c32_in]).unwrap()),
        [
            Complex32::new(-3.0, -4.0),
            Complex32::new(5.0, -12.0),
            Complex32::new(0.0, 0.0)
        ]
    );
    assert_eq!(
        logical::<Complex32>(&apply(&Map::unary(UnaryOp::Conj), &mut e, [&c32_in]).unwrap()),
        [
            Complex32::new(3.0, -4.0),
            Complex32::new(-5.0, -12.0),
            Complex32::new(0.0, 0.0)
        ]
    );
    let sign = logical::<Complex32>(&apply(&Map::unary(UnaryOp::Sign), &mut e, [&c32_in]).unwrap());
    assert!((sign[0] - Complex32::new(0.6, 0.8)).norm() < 1e-6);
    assert!((sign[1] - Complex32::new(-5.0 / 13.0, 12.0 / 13.0)).norm() < 1e-6);
    assert_eq!(sign[2], Complex32::new(0.0, 0.0));

    let c64_in = Tensor::new([2], &[Complex64::new(3.0, 4.0), Complex64::new(0.0, 0.0)])
        .unwrap()
        .into_dyn();
    assert_eq!(
        logical::<Complex64>(&apply(&Map::unary(UnaryOp::Neg), &mut e, [&c64_in]).unwrap()),
        [Complex64::new(-3.0, -4.0), Complex64::new(0.0, 0.0)]
    );
    let sign = logical::<Complex64>(&apply(&Map::unary(UnaryOp::Sign), &mut e, [&c64_in]).unwrap());
    assert!((sign[0] - Complex64::new(0.6, 0.8)).norm() < 1e-15);
    assert_eq!(sign[1], Complex64::new(0.0, 0.0));
}

#[test]
fn binary_and_compare_cover_remaining_dtypes_and_directions() {
    let mut e = engine();
    let a = Tensor::new([3], &[1.0_f32, 2.0, 3.0]).unwrap().into_dyn();
    let b = Tensor::new([3], &[2.0_f32, 2.0, 1.0]).unwrap().into_dyn();
    for (dir, expected) in [
        (CompareDir::Eq, [false, true, false]),
        (CompareDir::Lt, [true, false, false]),
        (CompareDir::Le, [true, true, false]),
        (CompareDir::Gt, [false, false, true]),
        (CompareDir::Ge, [false, true, true]),
    ] {
        let out = apply(&Map::binary(BinaryOp::Compare(dir)), &mut e, [&a, &b]).unwrap();
        assert_eq!(logical::<bool>(&out), expected, "{dir:?}");
    }

    let a = Tensor::new([3], &[7_i64, -9, 4]).unwrap().into_dyn();
    let b = Tensor::new([3], &[2_i64, 4, -3]).unwrap().into_dyn();
    for (op, expected) in [
        (BinaryOp::Add, [9_i64, -5, 1]),
        (BinaryOp::Sub, [5, -13, 7]),
        (BinaryOp::Mul, [14, -36, -12]),
        (BinaryOp::Div, [3, -2, -1]),
        (BinaryOp::Rem, [1, -1, 1]),
        (BinaryOp::Maximum, [7, 4, 4]),
        (BinaryOp::Minimum, [2, -9, -3]),
    ] {
        let out = apply(&Map::binary(op), &mut e, [&a, &b]).unwrap();
        assert_eq!(logical::<i64>(&out), expected, "{op:?}");
    }
    let zero = Tensor::new([2], &[1_i64, 0]).unwrap().into_dyn();
    let values = Tensor::new([2], &[5_i64, 8]).unwrap().into_dyn();
    for op in [BinaryOp::Div, BinaryOp::Rem] {
        assert!(apply(&Map::binary(op), &mut e, [&values, &zero]).is_err());
    }

    let za_values = [Complex32::new(2.0, 1.0), Complex32::new(-1.0, 3.0)];
    let zb_values = [Complex32::new(1.0, -1.0), Complex32::new(2.0, 0.5)];
    let za = Tensor::new([2], &za_values).unwrap().into_dyn();
    let zb = Tensor::new([2], &zb_values).unwrap().into_dyn();
    for op in [BinaryOp::Add, BinaryOp::Sub, BinaryOp::Mul, BinaryOp::Div] {
        let out = apply(&Map::binary(op), &mut e, [&za, &zb]).unwrap();
        let got = logical::<Complex32>(&out);
        for (i, (g, (&a, &b))) in got.iter().zip(za_values.iter().zip(&zb_values)).enumerate() {
            let want = match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Mul => a * b,
                BinaryOp::Div => a / b,
                _ => unreachable!(),
            };
            assert!((*g - want).norm() < 1e-5, "{op:?} at {i}");
        }
    }
    let za = Tensor::new([2], &[Complex64::new(2.0, 1.0), Complex64::new(-1.0, 3.0)])
        .unwrap()
        .into_dyn();
    let zb = Tensor::new([2], &[Complex64::new(1.0, -1.0), Complex64::new(2.0, 0.5)])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::binary(BinaryOp::Div), &mut e, [&za, &zb]).unwrap();
    let got = logical::<Complex64>(&out);
    assert!((got[0] - Complex64::new(2.0, 1.0) / Complex64::new(1.0, -1.0)).norm() < 1e-12);
    assert!((got[1] - Complex64::new(-1.0, 3.0) / Complex64::new(2.0, 0.5)).norm() < 1e-12);
}

#[test]
fn broadcasting_above_eight_dimensions_uses_the_vector_path() {
    let mut e = engine();
    let rank9 = Tensor::new([1, 1, 1, 1, 1, 1, 1, 1, 2], &[1.0_f64, 2.0])
        .unwrap()
        .into_dyn();
    let scalar = Tensor::new([], &[10.0_f64]).unwrap().into_dyn();
    let out = apply(&Map::binary(BinaryOp::Add), &mut e, [&rank9, &scalar]).unwrap();
    assert_eq!(out.layout().dims().len(), 9);
    assert_eq!(logical::<f64>(&out), [11.0, 12.0]);
}

#[test]
fn scale_and_fill_cover_all_dtypes_and_validation_edges() {
    let mut e = engine();
    let f32_in = Tensor::new([2], &[1.0_f32, -2.0]).unwrap().into_dyn();
    let scaled = apply(&Map::scale_real(2.5), &mut e, [&f32_in]).unwrap();
    assert_eq!(logical::<f32>(&scaled), [2.5, -5.0]);

    let i64_in = Tensor::new([2], &[2_i64, -3]).unwrap().into_dyn();
    let scaled = apply(&Map::scale_real(2.6), &mut e, [&i64_in]).unwrap();
    assert_eq!(logical::<i64>(&scaled), [6, -9]);
    for factor in [f64::NAN, 1.0e19] {
        assert!(apply(&Map::scale_real(factor), &mut e, [&i64_in]).is_err());
    }
    let bools = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    assert!(apply(&Map::scale_real(1.0), &mut e, [&bools]).is_err());

    let c32_in = Tensor::new([2], &[Complex32::new(1.0, 2.0), Complex32::new(-3.0, 0.5)])
        .unwrap()
        .into_dyn();
    let scaled = apply(&Map::scale_real(2.0), &mut e, [&c32_in]).unwrap();
    assert_eq!(
        logical::<Complex32>(&scaled),
        [Complex32::new(2.0, 4.0), Complex32::new(-6.0, 1.0)]
    );
    let scaled = apply(
        &Map::scale_complex(Complex64::new(0.0, 1.0)),
        &mut e,
        [&c32_in],
    )
    .unwrap();
    assert_eq!(
        logical::<Complex32>(&scaled),
        [Complex32::new(-2.0, 1.0), Complex32::new(-0.5, -3.0)]
    );

    let c64_in = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(-3.0, 0.5)])
        .unwrap()
        .into_dyn();
    let scaled = apply(&Map::scale_real(2.0), &mut e, [&c64_in]).unwrap();
    assert_eq!(
        logical::<Complex64>(&scaled),
        [Complex64::new(2.0, 4.0), Complex64::new(-6.0, 1.0)]
    );

    let ones = apply(&Map::fill(FillOp::Ones), &mut e, [&c64_in]).unwrap();
    assert_eq!(
        logical::<Complex64>(&ones),
        [Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)]
    );
    let zeros = apply(&Map::fill(FillOp::Zeros), &mut e, [&c32_in]).unwrap();
    assert_eq!(
        logical::<Complex32>(&zeros),
        [Complex32::new(0.0, 0.0), Complex32::new(0.0, 0.0)]
    );
    let ones = apply(&Map::fill(FillOp::Ones), &mut e, [&i64_in]).unwrap();
    assert_eq!(logical::<i64>(&ones), [1, 1]);
}

#[test]
fn operand_conjugation_is_honored_across_operations() {
    let mut e = engine();
    let z = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(-3.0, 0.5)])
        .unwrap()
        .into_dyn();
    let w = Tensor::new([2], &[Complex64::new(2.0, -1.0), Complex64::new(0.5, 4.0)])
        .unwrap()
        .into_dyn();

    let sum = apply(
        &Map::binary(BinaryOp::Add),
        &mut e,
        [Input::from(&z).conj(), Input::from(&w).conj()],
    )
    .unwrap();
    let got = logical::<Complex64>(&sum);
    let zs = [Complex64::new(1.0, 2.0), Complex64::new(-3.0, 0.5)];
    let ws = [Complex64::new(2.0, -1.0), Complex64::new(0.5, 4.0)];
    for (g, (&zi, &wi)) in got.iter().zip(zs.iter().zip(&ws)) {
        assert!((*g - (zi.conj() + wi.conj())).norm() < 1e-12);
    }

    let cmp = apply(
        &Map::binary(BinaryOp::Compare(CompareDir::Eq)),
        &mut e,
        [Input::from(&z).conj(), Input::from(&z)],
    )
    .unwrap();
    assert_eq!(logical::<bool>(&cmp), [false, false]);

    let pow = apply(
        &Map::binary(BinaryOp::Pow),
        &mut e,
        [Input::from(&z).conj(), Input::from(&w).conj()],
    )
    .unwrap();
    let got = logical::<Complex64>(&pow);
    assert!((got[0] - Complex64::new(1.0, -2.0).powc(Complex64::new(2.0, 1.0))).norm() < 1e-12);
    assert!((got[1] - Complex64::new(-3.0, -0.5).powc(Complex64::new(0.5, -4.0))).norm() < 1e-12);

    let cond = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    let selected = apply(
        &Map::ternary(TernaryOp::WhereSelect),
        &mut e,
        [
            Input::from(&cond),
            Input::from(&z).conj(),
            Input::from(&w).conj(),
        ],
    )
    .unwrap();
    let got = logical::<Complex64>(&selected);
    assert_eq!(got, [Complex64::new(1.0, -2.0), Complex64::new(0.5, -4.0)]);

    let scaled = apply(&Map::scale_real(2.0), &mut e, [Input::from(&z).conj()]).unwrap();
    assert_eq!(
        logical::<Complex64>(&scaled),
        [Complex64::new(2.0, -4.0), Complex64::new(-6.0, -1.0)]
    );
    let scaled = apply(
        &Map::scale_complex(Complex64::new(0.0, 1.0)),
        &mut e,
        [Input::from(&z).conj()],
    )
    .unwrap();
    assert_eq!(
        logical::<Complex64>(&scaled),
        [Complex64::new(2.0, 1.0), Complex64::new(0.5, -3.0)]
    );

    let x = Tensor::new([2], &[1.0_f32, 3.0]).unwrap().into_dyn();
    let lo = Tensor::new([2], &[0.0_f32; 2]).unwrap().into_dyn();
    let hi = Tensor::new([2], &[2.0_f32; 2]).unwrap().into_dyn();
    let clamped = apply(&Map::ternary(TernaryOp::Clamp), &mut e, [&x, &lo, &hi]).unwrap();
    assert_eq!(logical::<f32>(&clamped), [1.0, 2.0]);
}

#[test]
fn direct_and_strided_paths_are_bit_identical_on_special_floats_and_long_arrays() {
    let mut e = engine();
    let specials = [
        0.0_f64,
        -0.0,
        1.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MIN_POSITIVE / 2.0,
    ];
    let rhs_specials = [
        -0.0_f64,
        0.0,
        2.5,
        -3.5,
        f64::NEG_INFINITY,
        f64::INFINITY,
        1.0,
        -f64::MIN_POSITIVE / 2.0,
    ];

    // Direct path (n = 8, 1024 boundary) and strided_kernel path (n = 1025 boundary, 2048).
    for n in [8usize, 1024, 1025, 2048] {
        let a_vals: Vec<f64> = specials.iter().copied().cycle().take(n).collect();
        let b_vals: Vec<f64> = rhs_specials.iter().copied().cycle().take(n).collect();
        let a = Tensor::new([n], &a_vals).unwrap().into_dyn();
        let b = Tensor::new([n], &b_vals).unwrap().into_dyn();

        let neg_out = apply(&Map::unary(UnaryOp::Neg), &mut e, [&a]).unwrap();
        let neg_got = logical::<f64>(&neg_out);
        for (i, (&got, &x)) in neg_got.iter().zip(&a_vals).enumerate() {
            assert_eq!(got.to_bits(), (-x).to_bits(), "neg n={n} idx={i}");
        }

        let add_out = apply(&Map::binary(BinaryOp::Add), &mut e, [&a, &b]).unwrap();
        let add_got = logical::<f64>(&add_out);
        for (i, (&got, (&x, &y))) in add_got.iter().zip(a_vals.iter().zip(&b_vals)).enumerate() {
            let want = x + y;
            if want.is_nan() {
                assert!(got.is_nan(), "add NaN n={n} idx={i}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "add n={n} idx={i}");
            }
        }

        let max_out = apply(&Map::binary(BinaryOp::Maximum), &mut e, [&a, &b]).unwrap();
        let max_got = logical::<f64>(&max_out);
        for (i, (&got, (&x, &y))) in max_got.iter().zip(a_vals.iter().zip(&b_vals)).enumerate() {
            if x.is_nan() || y.is_nan() {
                assert!(got.is_nan(), "max NaN n={n} idx={i}");
            } else {
                let want = strided_basic::nan_propagating_maximum(x, y);
                assert_eq!(got.to_bits(), want.to_bits(), "max n={n} idx={i}");
            }
        }
    }

    // Contiguous nonzero-offset sliced input with fresh output and caller destinations
    // (both compact and nonzero-offset contiguous).
    let base_a = Tensor::new(
        [6],
        &[
            10.0_f64,
            20.0,
            -0.0,
            40.0,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE / 2.0,
        ],
    )
    .unwrap()
    .into_dyn();
    let base_b = Tensor::new(
        [6],
        &[1.0_f64, 2.0, -0.0, -15.5, 1.0, f64::MIN_POSITIVE / 2.0],
    )
    .unwrap()
    .into_dyn();
    let sliced_a = base_a.slice(0, 2..6, 1).unwrap();
    let sliced_b = base_b.slice(0, 2..6, 1).unwrap();
    let expected_neg = [0.0_f64, -40.0, f64::INFINITY, -(f64::MIN_POSITIVE / 2.0)];
    let expected_add = [-0.0_f64, 24.5, f64::NEG_INFINITY, f64::MIN_POSITIVE];

    let out_neg = apply(&Map::unary(UnaryOp::Neg), &mut e, [&sliced_a]).unwrap();
    for (i, (&got, &want)) in logical::<f64>(&out_neg)
        .iter()
        .zip(&expected_neg)
        .enumerate()
    {
        assert_eq!(got.to_bits(), want.to_bits(), "sliced fresh neg idx={i}");
    }

    let mut compact_neg = Tensor::new([4], &[999.0_f64; 4]).unwrap().into_dyn();
    run_into(
        &Map::unary(UnaryOp::Neg),
        &mut e,
        [&sliced_a],
        from_mut(&mut compact_neg),
    )
    .unwrap();
    for (i, (&got, &want)) in logical::<f64>(&compact_neg)
        .iter()
        .zip(&expected_neg)
        .enumerate()
    {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "compact run_into neg idx={i}"
        );
    }

    let mut compact_add = Tensor::new([4], &[999.0_f64; 4]).unwrap().into_dyn();
    run_into(
        &Map::binary(BinaryOp::Add),
        &mut e,
        [&sliced_a, &sliced_b],
        from_mut(&mut compact_add),
    )
    .unwrap();
    for (i, (&got, &want)) in logical::<f64>(&compact_add)
        .iter()
        .zip(&expected_add)
        .enumerate()
    {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "compact run_into add idx={i}"
        );
    }

    let offset_layout = Layout::new(&[4], &[1], 2).unwrap();
    let mut offset_neg = Tensor::from_host_buffer(
        offset_layout.clone(),
        vec![77.0_f64, 88.0, 1.0, 2.0, 3.0, 4.0, 99.0].into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    run_into(
        &Map::unary(UnaryOp::Neg),
        &mut e,
        [&sliced_a],
        from_mut(&mut offset_neg),
    )
    .unwrap();
    for (i, (&got, &want)) in logical::<f64>(&offset_neg)
        .iter()
        .zip(&expected_neg)
        .enumerate()
    {
        assert_eq!(got.to_bits(), want.to_bits(), "offset run_into neg idx={i}");
    }

    let mut offset_add = Tensor::from_host_buffer(
        offset_layout,
        vec![77.0_f64, 88.0, 1.0, 2.0, 3.0, 4.0, 99.0].into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    run_into(
        &Map::binary(BinaryOp::Add),
        &mut e,
        [&sliced_a, &sliced_b],
        from_mut(&mut offset_add),
    )
    .unwrap();
    for (i, (&got, &want)) in logical::<f64>(&offset_add)
        .iter()
        .zip(&expected_add)
        .enumerate()
    {
        assert_eq!(got.to_bits(), want.to_bits(), "offset run_into add idx={i}");
    }

    // Broadcast empty output with a zero in a broadcast divisor is allowed.
    let empty = Tensor::new([0, 2], &[] as &[i32]).unwrap().into_dyn();
    let div_with_zero = Tensor::new([1, 2], &[2_i32, 0]).unwrap().into_dyn();
    let out = apply(
        &Map::binary(BinaryOp::Div),
        &mut e,
        [&empty, &div_with_zero],
    )
    .unwrap();
    assert_eq!(out.layout().dims(), &[0, 2]);
    assert!(logical::<i32>(&out).is_empty());

    // Multi-threaded CPU engine handles both small (direct) and large (threaded) Map calls.
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);
    for n in [4usize, 4096] {
        let xs: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 - 1.0).collect();
        let ys: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 + 2.0).collect();
        let tx = Tensor::new([n], &xs).unwrap().into_dyn();
        let ty = Tensor::new([n], &ys).unwrap().into_dyn();
        let out_neg = apply(&Map::unary(UnaryOp::Neg), &mut par, [&tx]).unwrap();
        let out_add = apply(&Map::binary(BinaryOp::Add), &mut par, [&tx, &ty]).unwrap();
        for (i, (&gn, &x)) in logical::<f64>(&out_neg).iter().zip(&xs).enumerate() {
            assert_eq!(gn.to_bits(), (-x).to_bits(), "par neg n={n} idx={i}");
        }
        for (i, (&ga, (&x, &y))) in logical::<f64>(&out_add)
            .iter()
            .zip(xs.iter().zip(&ys))
            .enumerate()
        {
            assert_eq!(ga.to_bits(), (x + y).to_bits(), "par add n={n} idx={i}");
        }
    }
}
