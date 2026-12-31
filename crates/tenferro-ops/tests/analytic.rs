mod common;

use common::{layouts, logical};
use num_complex::{Complex32, Complex64};
use tenferro_core::{
    op::{apply, Error, Input},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{BinaryOp, Map, UnaryOp};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() <= tol * scale
}

#[test]
fn real_unary_analytic_ops_match_scalar_definitions() {
    let mut e = engine();
    let xs = [-2.0_f64, -0.5, 0.25, 1.5, 3.0];
    let input = Tensor::new([xs.len()], &xs).unwrap().into_dyn();
    let ops = [
        (UnaryOp::Exp, (|x: f64| x.exp()) as fn(f64) -> f64),
        (UnaryOp::Log, |x| x.ln()),
        (UnaryOp::Expm1, |x| x.exp_m1()),
        (UnaryOp::Log1p, |x| x.ln_1p()),
        (UnaryOp::Sin, |x| x.sin()),
        (UnaryOp::Cos, |x| x.cos()),
        (UnaryOp::Tanh, |x| x.tanh()),
        (UnaryOp::Sqrt, |x| x.sqrt()),
        (UnaryOp::Rsqrt, |x| 1.0 / x.sqrt()),
    ];
    for (op, f) in ops {
        let out = apply(&Map::unary(op), &mut e, [&input]).unwrap();
        let got = logical::<f64>(&out);
        for (&x, &g) in xs.iter().zip(&got) {
            let want = f(x);
            assert!(close(g, want, 1e-12), "{op:?} at {x}: {g} vs {want}");
        }
    }
    let erf_input = Tensor::new([xs.len()], &xs).unwrap().into_dyn();
    for (op, f) in [
        (UnaryOp::Erf, libm::erf as fn(f64) -> f64),
        (UnaryOp::Erfc, libm::erfc),
    ] {
        let out = apply(&Map::unary(op), &mut e, [&erf_input]).unwrap();
        let got = logical::<f64>(&out);
        for (&x, &g) in xs.iter().zip(&got) {
            let want = f(x);
            assert!(close(g, want, 1e-12), "{op:?} at {x}: {g} vs {want}");
        }
    }
    let f32_input = Tensor::new([xs.len()], &xs.map(|x| x as f32))
        .unwrap()
        .into_dyn();
    let out = apply(&Map::unary(UnaryOp::Exp), &mut e, [&f32_input]).unwrap();
    for (&x, &g) in xs.iter().zip(&logical::<f32>(&out)) {
        assert!(close(g as f64, (x as f32).exp() as f64, 1e-6));
    }
}

#[test]
fn complex_analytic_ops_match_scalar_definitions() {
    let mut e = engine();
    let zs = [
        Complex64::new(1.0, 0.5),
        Complex64::new(-0.75, 1.25),
        Complex64::new(0.001, 0.002),
    ];
    let input = Tensor::new([zs.len()], &zs).unwrap().into_dyn();
    for op in [
        UnaryOp::Exp,
        UnaryOp::Log,
        UnaryOp::Expm1,
        UnaryOp::Log1p,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Tanh,
        UnaryOp::Sqrt,
        UnaryOp::Rsqrt,
    ] {
        let out = apply(&Map::unary(op), &mut e, [&input]).unwrap();
        let got = logical::<Complex64>(&out);
        for (&z, &g) in zs.iter().zip(&got) {
            let want = match op {
                UnaryOp::Exp => z.exp(),
                UnaryOp::Log => z.ln(),
                UnaryOp::Expm1 => {
                    let (x, y) = (z.re, z.im);
                    let e1 = x.exp_m1();
                    let s = (0.5 * y).sin();
                    Complex64::new(e1 * y.cos() - 2.0 * s * s, (e1 + 1.0) * y.sin())
                }
                UnaryOp::Log1p => {
                    let (x, y) = (z.re, z.im);
                    let w = 1.0 + x;
                    let r = w.hypot(y);
                    let re = if r < 1.5 {
                        ((x * (x + 2.0) + y * y) / (r + 1.0)).ln_1p()
                    } else {
                        r.ln()
                    };
                    Complex64::new(re, y.atan2(w))
                }
                UnaryOp::Sin => z.sin(),
                UnaryOp::Cos => z.cos(),
                UnaryOp::Tanh => z.tanh(),
                UnaryOp::Sqrt => z.sqrt(),
                UnaryOp::Rsqrt => Complex64::new(1.0, 0.0) / z.sqrt(),
                _ => unreachable!(),
            };
            assert!(
                (g - want).norm() <= 1e-12 * want.norm().max(1.0),
                "{op:?} at {z:?}: {g:?} vs {want:?}"
            );
        }
    }
    // expm1/log1p keep the leading small terms.
    let tiny = Tensor::new([1], &[Complex64::new(1e-12, 1e-12)])
        .unwrap()
        .into_dyn();
    let expm1 = apply(&Map::unary(UnaryOp::Expm1), &mut e, [&tiny]).unwrap();
    let got = logical::<Complex64>(&expm1)[0];
    assert!(got.re.abs() > 1e-13 && got.im.abs() > 1e-13);
    let log1p = apply(&Map::unary(UnaryOp::Log1p), &mut e, [&tiny]).unwrap();
    let got = logical::<Complex64>(&log1p)[0];
    assert!(got.re.abs() > 1e-13 && got.im.abs() > 1e-13);

    let z32 = Tensor::new([2], &[Complex32::new(1.0, 0.5), Complex32::new(-0.5, 1.0)])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::unary(UnaryOp::Exp), &mut e, [&z32]).unwrap();
    for (&z, &g) in [Complex32::new(1.0, 0.5), Complex32::new(-0.5, 1.0)]
        .iter()
        .zip(&logical::<Complex32>(&out))
    {
        let want = z.exp();
        assert!((g - want).norm() <= 1e-5);
    }
}

#[test]
fn analytic_unary_refuses_integer_and_unlisted_dtypes() {
    let mut e = engine();
    let ints = Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn();
    assert!(matches!(
        apply(&Map::unary(UnaryOp::Exp), &mut e, [&ints]),
        Err(Error::Unsupported)
    ));
    let complex = Tensor::new([1], &[Complex64::new(1.0, 1.0)])
        .unwrap()
        .into_dyn();
    assert!(matches!(
        apply(&Map::unary(UnaryOp::Erf), &mut e, [&complex]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&Map::unary(UnaryOp::Sigmoid), &mut e, [&complex]),
        Err(Error::Unsupported)
    ));
}

#[test]
fn pow_and_xlogy_match_definitions_and_refuse_negative_integer_exponents() {
    let mut e = engine();
    let a = Tensor::new([3], &[2.0_f64, 3.0, 4.0]).unwrap().into_dyn();
    let b = Tensor::new([3], &[3.0_f64, 0.5, -1.0]).unwrap().into_dyn();
    let out = apply(&Map::binary(BinaryOp::Pow), &mut e, [&a, &b]).unwrap();
    for (&x, (&y, g)) in [2.0_f64, 3.0, 4.0]
        .iter()
        .zip([3.0_f64, 0.5, -1.0].iter().zip(logical::<f64>(&out)))
    {
        assert!(close(g, x.powf(y), 1e-12));
    }
    let za = Tensor::new([2], &[Complex64::new(1.0, 1.0), Complex64::new(2.0, 0.0)])
        .unwrap()
        .into_dyn();
    let zb = Tensor::new([2], &[Complex64::new(2.0, 0.0), Complex64::new(0.5, 0.25)])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::binary(BinaryOp::Pow), &mut e, [&za, &zb]).unwrap();
    let got = logical::<Complex64>(&out);
    assert!((got[0] - Complex64::new(1.0, 1.0).powc(Complex64::new(2.0, 0.0))).norm() < 1e-12);
    assert!((got[1] - Complex64::new(2.0, 0.0).powc(Complex64::new(0.5, 0.25))).norm() < 1e-12);

    let base = Tensor::new([2], &[2_i32, 3]).unwrap().into_dyn();
    let exp = Tensor::new([2], &[3_i32, 2]).unwrap().into_dyn();
    let out = apply(&Map::binary(BinaryOp::Pow), &mut e, [&base, &exp]).unwrap();
    assert_eq!(logical::<i32>(&out), [8, 9]);
    let neg = Tensor::new([2], &[2_i32, -1]).unwrap().into_dyn();
    assert!(apply(&Map::binary(BinaryOp::Pow), &mut e, [&base, &neg]).is_err());

    let base64 = Tensor::new([3], &[2_i64, 2, -3]).unwrap().into_dyn();
    let exp64 = Tensor::new([3], &[1_i64 << 32, (1_i64 << 32) + 3, 3])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::binary(BinaryOp::Pow), &mut e, [&base64, &exp64]).unwrap();
    assert_eq!(logical::<i64>(&out), [0, 0, -27]);

    // A negative rank-0 exponent is refused even when the output is empty.
    let empty = Tensor::new([0], &[] as &[i64]).unwrap().into_dyn();
    let neg_scalar = Tensor::new([], &[-1_i64]).unwrap().into_dyn();
    assert!(matches!(
        apply(&Map::binary(BinaryOp::Pow), &mut e, [&empty, &neg_scalar]),
        Err(Error::Unsupported)
    ));
    let pos_scalar = Tensor::new([], &[2_i64]).unwrap().into_dyn();
    let out = apply(&Map::binary(BinaryOp::Pow), &mut e, [&empty, &pos_scalar]).unwrap();
    assert!(logical::<i64>(&out).is_empty());

    let a32 = Tensor::new([2], &[2.0_f32, 4.0]).unwrap().into_dyn();
    let b32 = Tensor::new([2], &[3.0_f32, 0.5]).unwrap().into_dyn();
    let out = apply(&Map::binary(BinaryOp::Pow), &mut e, [&a32, &b32]).unwrap();
    let got = logical::<f32>(&out);
    assert!(close(got[0] as f64, 8.0, 1e-6));
    assert!(close(got[1] as f64, 2.0, 1e-6));

    let za32 = Tensor::new([2], &[Complex32::new(1.0, 1.0), Complex32::new(2.0, 0.0)])
        .unwrap()
        .into_dyn();
    let zb32 = Tensor::new([2], &[Complex32::new(2.0, 0.0), Complex32::new(0.5, 0.25)])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::binary(BinaryOp::Pow), &mut e, [&za32, &zb32]).unwrap();
    let got = logical::<Complex32>(&out);
    assert!((got[0] - Complex32::new(1.0, 1.0).powc(Complex32::new(2.0, 0.0))).norm() < 1e-5);
    assert!((got[1] - Complex32::new(2.0, 0.0).powc(Complex32::new(0.5, 0.25))).norm() < 1e-5);

    let x = Tensor::new([4], &[0.0_f64, 2.0, -1.0, 0.0])
        .unwrap()
        .into_dyn();
    let y = Tensor::new([4], &[0.0_f64, 4.0, -1.0, f64::NAN])
        .unwrap()
        .into_dyn();
    let out = apply(&Map::binary(BinaryOp::Xlogy), &mut e, [&x, &y]).unwrap();
    let got = logical::<f64>(&out);
    assert_eq!(got[0], 0.0);
    assert!(close(got[1], 2.0 * 4.0_f64.ln(), 1e-12));
    assert!(got[2].is_nan());
    assert!(got[3].is_nan());
}

#[test]
fn activations_match_scalar_definitions_in_both_dtypes() {
    let mut e = engine();
    let n = 257;
    let xs: Vec<f64> = (0..n).map(|i| (i as f64 / n as f64) * 16.0 - 8.0).collect();
    let input = Tensor::new([n], &xs).unwrap().into_dyn();
    let input32 = Tensor::new([n], &xs.iter().map(|&v| v as f32).collect::<Vec<_>>())
        .unwrap()
        .into_dyn();
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    for op in [
        UnaryOp::Sigmoid,
        UnaryOp::Silu,
        UnaryOp::Softplus,
        UnaryOp::Gelu,
        UnaryOp::GeluTanh,
    ] {
        let reference = |x: f64| match op {
            UnaryOp::Sigmoid => sigmoid(x),
            UnaryOp::Silu => x * sigmoid(x),
            UnaryOp::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
            UnaryOp::Gelu => 0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2)),
            UnaryOp::GeluTanh => {
                let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            }
            _ => unreachable!(),
        };
        let out = apply(&Map::unary(op), &mut e, [&input]).unwrap();
        for (&x, &g) in xs.iter().zip(&logical::<f64>(&out)) {
            let want = reference(x);
            assert!(close(g, want, 1e-12), "{op:?} f64 at {x}: {g} vs {want}");
        }
        let out = apply(&Map::unary(op), &mut e, [&input32]).unwrap();
        for (&x, &g) in xs.iter().zip(&logical::<f32>(&out)) {
            let want = reference(x as f32 as f64);
            assert!(
                close(g as f64, want, 2e-6),
                "{op:?} f32 at {x}: {g} vs {want}"
            );
        }
    }
}

#[test]
fn analytic_ops_read_strided_inputs_and_honor_operand_conjugation() {
    let mut e = engine();
    let values = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    for operand in layouts(&values) {
        let out = apply(&Map::unary(UnaryOp::Sqrt), &mut e, [&operand]).unwrap();
        let got = logical::<f64>(&out);
        for (g, x) in got.iter().zip(&values) {
            assert!(close(*g, x.sqrt(), 1e-12));
        }
    }
    let z = Tensor::new(
        [2],
        &[Complex64::new(0.5, 0.25), Complex64::new(-1.0, 0.75)],
    )
    .unwrap()
    .into_dyn();
    let conj = apply(&Map::unary(UnaryOp::Exp), &mut e, [Input::from(&z).conj()]).unwrap();
    let got = logical::<Complex64>(&conj);
    for (&v, &g) in [Complex64::new(0.5, 0.25), Complex64::new(-1.0, 0.75)]
        .iter()
        .zip(&got)
    {
        let want = v.conj().exp();
        assert!((g - want).norm() < 1e-12);
    }
}

#[test]
fn real_analytic_scalar_fallback_matches_definitions_on_strided_inputs() {
    let mut e = engine();
    let xs = [0.25_f64, 0.5, 1.0, 1.5, 2.0, 3.0];
    let ops = [
        (UnaryOp::Exp, (|x: f64| x.exp()) as fn(f64) -> f64),
        (UnaryOp::Log, |x| x.ln()),
        (UnaryOp::Expm1, |x| x.exp_m1()),
        (UnaryOp::Log1p, |x| x.ln_1p()),
        (UnaryOp::Erf, libm::erf),
        (UnaryOp::Erfc, libm::erfc),
        (UnaryOp::Sin, |x| x.sin()),
        (UnaryOp::Cos, |x| x.cos()),
        (UnaryOp::Tanh, |x| x.tanh()),
        (UnaryOp::Sqrt, |x| x.sqrt()),
        (UnaryOp::Rsqrt, |x| 1.0 / x.sqrt()),
        (UnaryOp::Sigmoid, |x| 1.0 / (1.0 + (-x).exp())),
        (UnaryOp::Silu, |x| x / (1.0 + (-x).exp())),
        (UnaryOp::Softplus, |x| x.max(0.0) + (-x.abs()).exp().ln_1p()),
        (UnaryOp::Gelu, |x| {
            0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2))
        }),
        (UnaryOp::GeluTanh, |x| {
            let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        }),
    ];
    for operand in layouts(&xs) {
        for (op, f) in ops {
            let out = apply(&Map::unary(op), &mut e, [&operand]).unwrap();
            for (&x, &g) in xs.iter().zip(&logical::<f64>(&out)) {
                let want = f(x);
                assert!(close(g, want, 1e-12), "{op:?} at {x}: {g} vs {want}");
            }
        }
    }
    let xs32 = xs.map(|x| x as f32);
    for operand in layouts(&xs32) {
        for (op, f) in ops {
            let out = apply(&Map::unary(op), &mut e, [&operand]).unwrap();
            for (&x, &g) in xs32.iter().zip(&logical::<f32>(&out)) {
                let want = f(x as f64) as f32;
                assert!(
                    close(g as f64, want as f64, 2e-5),
                    "{op:?} f32 at {x}: {g} vs {want}"
                );
            }
        }
    }
}
