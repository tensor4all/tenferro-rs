//! Second derivatives through `svd` and `eigh`: traced and eager mode agree with
//! an exact reference (tenferro-rs#3434).
#![cfg(feature = "autodiff")]

use std::sync::Arc;

use tenferro_ad::{AdContext, EagerRuntime, EagerTensor};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::{EagerLinalgOps, TracedLinalgOps};
use tenferro_runtime::{DType, GraphCompiler, Tensor, TraceContext, TracedTensor};
use tenferro_tensor::TypedTensor;

use super::support;

fn ad_context() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap()
}

fn tensor(dtype: DType, shape: &[usize], data: &[f64]) -> Tensor {
    match dtype {
        DType::F32 => Tensor::from_typed::<f32>(
            TypedTensor::from_vec_col_major(
                shape.to_vec(),
                data.iter().map(|&x| x as f32).collect(),
            )
            .unwrap(),
        ),
        DType::F64 => Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(shape.to_vec(), data.to_vec()).unwrap(),
        ),
        other => panic!("unsupported test dtype {other:?}"),
    }
}

fn to_f64(tensor: &Tensor) -> Vec<f64> {
    match tensor.dtype() {
        DType::F32 => tensor
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&x| f64::from(x))
            .collect(),
        _ => tensor.as_slice::<f64>().unwrap().to_vec(),
    }
}

fn eager_f64(tensor: &EagerTensor) -> Vec<f64> {
    let value = tensor.value().unwrap();
    match tensor.dtype() {
        DType::F32 => value
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&x| f64::from(x))
            .collect(),
        _ => value.as_slice::<f64>().unwrap().to_vec(),
    }
}

fn eval(outputs: &[&TracedTensor]) -> Vec<Vec<f64>> {
    let program = GraphCompiler::new().compile(outputs, &[]).unwrap();
    let outputs = support::run_all(&program, &[]).unwrap();
    outputs.iter().map(to_f64).collect()
}

fn factor_shape(kind: &str, [m, n]: [usize; 2]) -> [usize; 2] {
    let k = m.min(n);
    if kind == "u" {
        [m, k]
    } else {
        [k, n]
    }
}

/// HVPs [FoR, RoF, RoR] of `sum(W .* F .* F)`, `F` the `u` or `vh` factor of `a`.
fn traced_factor(
    kind: &str,
    dtype: DType,
    shape: [usize; 2],
    a: &[f64],
    da: &[f64],
    w: &[f64],
) -> Vec<Vec<f64>> {
    let ad = ad_context();
    let trace = TraceContext::new();
    let input = |data: &[f64], shape: &[usize]| {
        trace
            .from_tensor_concrete_shape(tensor(dtype, shape, data))
            .unwrap()
    };
    let (a, da) = (input(a, &shape), input(da, &shape));
    let svd = a.svd().unwrap();
    let f = if kind == "u" { svd.u } else { svd.vh };
    let w = input(w, &factor_shape(kind, shape));
    let loss = f
        .mul(&f)
        .unwrap()
        .mul(&w)
        .unwrap()
        .reduce_sum(None)
        .unwrap();
    let g = ad.grad(&loss, &a).unwrap();
    let f_o_r = ad.jvp(&g, &a, &da).unwrap();
    let r_o_f = ad.grad(&ad.jvp(&loss, &a, &da).unwrap(), &a).unwrap();
    let r_o_r = ad
        .grad(&g.mul(&da).unwrap().reduce_sum(None).unwrap(), &a)
        .unwrap();
    eval(&[&f_o_r, &r_o_f, &r_o_r])
}

fn eager_factor(
    kind: &str,
    dtype: DType,
    shape: [usize; 2],
    a: &[f64],
    da: &[f64],
    w: &[f64],
) -> Vec<Vec<f64>> {
    let ctx: Arc<EagerRuntime> = EagerRuntime::with_ad_context(&ad_context()).unwrap();
    let a = ctx.variable_from(tensor(dtype, &shape, a)).unwrap();
    let da = ctx.constant_from(tensor(dtype, &shape, da)).unwrap();
    let w = ctx
        .constant_from(tensor(dtype, &factor_shape(kind, shape), w))
        .unwrap();
    let outputs: Vec<EagerTensor> = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let svd = s.svd(&a)?;
            let f = if kind == "u" { svd.u } else { svd.vh };
            let sq = s.mul(&f, &f)?;
            let weighted = s.mul(&sq, &w)?;
            let loss = s.reduce_sum(&weighted, None)?;
            let g = s.grad(&loss, &a)?;
            let f_o_r = s.jvp(&g, &a, &da)?;
            let dl = s.jvp(&loss, &a, &da)?;
            let r_o_f = s.grad(&dl, &a)?;
            let inner = s.mul(&g, &da)?;
            let inner = s.reduce_sum(&inner, None)?;
            let r_o_r = s.grad(&inner, &a)?;
            Ok::<_, tenferro_ad::Error>(vec![f_o_r, r_o_f, r_o_r])
        })
        .unwrap();
    outputs.iter().map(eager_f64).collect()
}

/// `d^2/ds^2 sum t(sigma(A0 + s D))` at `s = 0`, `t(k) = -softplus(-10 (k - 2)) / 10`.
fn traced_values(op: &str, dtype: DType, a0: &[f64], d: &[f64]) -> Vec<Vec<f64>> {
    let ad = ad_context();
    let trace = TraceContext::new();
    let input = |data: &[f64], shape: &[usize]| {
        trace
            .from_tensor_concrete_shape(tensor(dtype, shape, data))
            .unwrap()
    };
    let (a0, d) = (input(a0, &[2, 2]), input(d, &[2, 2]));
    let (s, one, two) = (
        input(&[0.0], &[]),
        input(&[1.0], &[]),
        input(&[2.0; 2], &[2]),
    );
    let k = a0
        .add(&s.broadcast_in_dim(&[2, 2], &[]).unwrap().mul(&d).unwrap())
        .unwrap();
    let v = match op {
        "svd" => k.svd().unwrap().s,
        _ => k.eigh().unwrap().values,
    };
    let loss = v
        .sub(&two)
        .unwrap()
        .scale_real(-10.0)
        .unwrap()
        .softplus()
        .unwrap()
        .scale_real(-0.1)
        .unwrap()
        .reduce_sum(None)
        .unwrap();
    let g = ad.grad(&loss, &s).unwrap();
    let f_o_r = ad.jvp(&g, &s, &one).unwrap();
    let r_o_f = ad.grad(&ad.jvp(&loss, &s, &one).unwrap(), &s).unwrap();
    let r_o_r = ad.grad(&g, &s).unwrap();
    eval(&[&f_o_r, &r_o_f, &r_o_r])
}

fn eager_values(op: &str, dtype: DType, a0: &[f64], d: &[f64]) -> Vec<Vec<f64>> {
    let ctx: Arc<EagerRuntime> = EagerRuntime::with_ad_context(&ad_context()).unwrap();
    let c = |data: &[f64], shape: &[usize]| ctx.constant_from(tensor(dtype, shape, data)).unwrap();
    let (a0, d, one, two) = (
        c(a0, &[2, 2]),
        c(d, &[2, 2]),
        c(&[1.0], &[]),
        c(&[2.0; 2], &[2]),
    );
    let x = ctx.variable_from(tensor(dtype, &[], &[0.0])).unwrap();
    let outputs: Vec<EagerTensor> = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let b = s.broadcast_in_dim(&x, &[2, 2], &[])?;
            let sd = s.mul(&b, &d)?;
            let k = s.add(&a0, &sd)?;
            let v = match op {
                "svd" => s.svd(&k)?.s,
                _ => s.eigh(&k)?.values,
            };
            let y = s.sub(&v, &two)?;
            let y = s.scale_real(&y, -10.0)?;
            let y = s.softplus(&y)?;
            let y = s.scale_real(&y, -0.1)?;
            let loss = s.reduce_sum(&y, None)?;
            let g = s.grad(&loss, &x)?;
            let f_o_r = s.jvp(&g, &x, &one)?;
            let dl = s.jvp(&loss, &x, &one)?;
            let r_o_f = s.grad(&dl, &x)?;
            let r_o_r = s.grad(&g, &x)?;
            Ok::<_, tenferro_ad::Error>(vec![f_o_r, r_o_f, r_o_r])
        })
        .unwrap();
    outputs.iter().map(eager_f64).collect()
}

/// Largest error relative to the largest expected entry.
///
/// Panics on a length mismatch or a non-finite entry on either side: `zip` skips
/// missing entries and `f64::max` skips NaN, so both would count as no error.
fn rel(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (name, values) in [("actual", actual), ("expected", expected)] {
        assert!(
            values.iter().all(|x| x.is_finite()),
            "non-finite {name} entry: {values:?}"
        );
    }
    let scale = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    actual
        .iter()
        .zip(expected)
        .fold(0.0_f64, |m, (a, e)| m.max((a - e).abs()))
        / scale
}

const DA: [f64; 9] = [0.3, -0.2, 0.5, 0.1, 0.4, -0.6, 0.7, -0.1, 0.2];
const W: [f64; 9] = [1.1, -0.4, 0.7, 0.3, 0.9, -0.5, -0.2, 0.6, 1.3];

/// A square factor has no orthogonal complement. A derivative built with
/// symbolic extents (eager) used to keep the complement term, whose roundoff the
/// zero singular value scaled by `1 / eps^2`: about 1e16 in f32, 1e7 in f64.
#[test]
fn svd_u_second_order_with_a_zero_singular_value_matches_the_exact_hvp() {
    // Singular values sqrt(3), 1, 0.
    let a = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    // Exact, from second-order perturbation of the eigenprojectors of `A A^T`
    // (eigenvalues 3, 1, 0) in rational arithmetic.
    let expected = [
        629.0 / 600.0,
        -53.0 / 75.0,
        -8.0 / 25.0,
        -787.0 / 1800.0,
        -47.0 / 90.0,
        -1157.0 / 1800.0,
        851.0 / 1800.0,
        5.0 / 72.0,
        97.0 / 450.0,
    ];
    for (dtype, tol) in [(DType::F32, 5.0e-6), (DType::F64, 1.0e-14)] {
        for (mode, hvps) in [
            ("traced", traced_factor("u", dtype, [3, 3], &a, &DA, &W)),
            ("eager", eager_factor("u", dtype, [3, 3], &a, &DA, &W)),
        ] {
            for (order, hvp) in ["FoR", "RoF", "RoR"].iter().zip(&hvps) {
                let err = rel(hvp, &expected);
                assert!(err <= tol, "{dtype:?} {mode} {order}: {err:e} {hvp:?}");
            }
        }
    }
}

/// The complement term must survive for a factor that has a complement. The
/// traced derivative knows the extents and has finite-difference coverage in
/// `traced_ad_explicit`; the eager one decides at run time.
#[test]
fn eager_svd_second_order_keeps_the_complement_of_a_rectangular_factor() {
    let a = [2.0, 0.1, -0.2, 0.5, 1.5, 0.3];
    for (kind, shape) in [("u", [3, 2]), ("vh", [2, 3])] {
        let traced = traced_factor(kind, DType::F64, shape, &a, &DA[..6], &W[..6]);
        let eager = eager_factor(kind, DType::F64, shape, &a, &DA[..6], &W[..6]);
        for (order, (eager, traced)) in ["FoR", "RoF", "RoR"].iter().zip(eager.iter().zip(&traced))
        {
            let err = rel(eager, traced);
            assert!(err <= 1.0e-12, "{kind} {order}: {err:e}");
        }
    }
}

/// The spectral values and the vectors of one derivative come from one
/// factorization. Traced AD used to differentiate `SvdVals` and factorize again
/// for the vectors, so `t'(sigma_i) - t'(sigma_j)` and the gap it is divided by
/// disagreed: 73 % error at a relative gap of 1e-5.
#[test]
fn nearly_repeated_f32_spectral_values_have_accurate_second_derivatives_in_both_modes() {
    let (c, s) = (0.8_f64, 0.6_f64);
    // Q = [[c, -s], [s, c]], D = Q [[0, 1], [1, 0]] Q^T, column major.
    let d = [-2.0 * c * s, c * c - s * s, c * c - s * s, 2.0 * c * s];
    let lam = 2.3;
    for (gap, tol) in [(1.0e-5, 2.0e-3), (1.0e-6, 2.0e-2)] {
        let (hi, lo) = (lam * (1.0 + gap / 2.0), lam * (1.0 - gap / 2.0));
        let a0 = [
            c * c * hi + s * s * lo,
            c * s * (hi - lo),
            c * s * (hi - lo),
            s * s * hi + c * c * lo,
        ];
        let dt = |k: f64| 1.0 / (1.0 + (10.0 * (k - 2.0)).exp());
        let expected = [2.0 * (dt(hi) - dt(lo)) / (hi - lo)];
        for op in ["svd", "eigh"] {
            for (mode, second) in [
                ("traced", traced_values(op, DType::F32, &a0, &d)),
                ("eager", eager_values(op, DType::F32, &a0, &d)),
            ] {
                for (order, value) in ["FoR", "RoF", "RoR"].iter().zip(&second) {
                    let err = rel(value, &expected);
                    assert!(err <= tol, "{op} {mode} {order} gap {gap:e}: {err:e}");
                }
            }
        }
    }
}

/// The structural half of the test above, independent of any kernel's accuracy.
#[test]
fn traced_gradient_through_spectral_values_factorizes_once() {
    use tenferro_runtime::program::SemanticOpRef;

    let ad = ad_context();
    for op in ["svd", "eigh"] {
        let trace = TraceContext::new();
        let a = trace
            .from_tensor_concrete_shape(tensor(DType::F64, &[2, 2], &[2.0, 0.2, 0.2, 4.0]))
            .unwrap();
        let values = match op {
            "svd" => a.svd().unwrap().s,
            _ => a.eigh().unwrap().values,
        };
        let loss = values.mul(&values).unwrap().reduce_sum(None).unwrap();
        let gradient = ad.grad(&loss, &a).unwrap();
        let program = trace.frozen_snapshot(&[gradient.trace_value()]).unwrap();
        let factorizations = program
            .program
            .operations()
            .filter(|operation| matches!(operation.op(), SemanticOpRef::Extension(_)))
            .count();
        assert_eq!(factorizations, 1, "{op}");
    }
}
