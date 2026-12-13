//! Core `erfc` and `xlogy` elementwise ops (#2692): values, special values,
//! broadcasting, fusion fallback, and AD (JVP/VJP/HVP + finite differences)
//! across concrete, traced, and eager surfaces in f32 and f64.

use std::sync::{Arc, OnceLock};

use crate::support::{cpu_runtime, RunTraced};
use num_complex::Complex64;
use tenferro_ad::{EagerRuntime, EagerTensor, TracedTensorAdExt};
use tenferro_runtime::{CoreOps, Runtime, Tensor, TraceContext, TracedTensor, TypedTensor};
use tenferro_tensor::Engine;

fn ctx() -> Arc<EagerRuntime> {
    static CTX: OnceLock<Arc<EagerRuntime>> = OnceLock::new();
    CTX.get_or_init(|| EagerRuntime::new().unwrap()).clone()
}

fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(cpu_runtime)
}

fn t64(shape: &[usize], data: Vec<f64>) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
}

fn t32(shape: &[usize], data: Vec<f32>) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
}

fn data64(tensor: &Tensor) -> Vec<f64> {
    tensor.as_slice::<f64>().unwrap().to_vec()
}

fn data32(tensor: &Tensor) -> Vec<f32> {
    tensor.as_slice::<f32>().unwrap().to_vec()
}

fn eager_value(tensor: &EagerTensor) -> Tensor {
    tensor
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(tensor)
        })
        .unwrap()
}

fn traced_value(tensor: &TracedTensor) -> Tensor {
    tensor.run_with(runtime()).unwrap()
}

fn with_session<R>(f: impl FnOnce(&mut dyn Engine) -> R + Send) -> R
where
    R: Send,
{
    let mut backend = tenferro_cpu::CpuEngine::serial();
    f(&mut backend)
}

fn assert_close_f64(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{what}[{i}]: expected NaN, got {a}");
        } else if e.is_infinite() {
            assert_eq!(a, e, "{what}[{i}]");
        } else {
            let tol = atol + rtol * e.abs();
            assert!(
                (a - e).abs() <= tol,
                "{what}[{i}]: actual={a}, expected={e}, tol={tol}"
            );
        }
    }
}

fn assert_close_f32(actual: &[f32], expected: &[f32], rtol: f32, atol: f32, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{what}[{i}]: expected NaN, got {a}");
        } else if e.is_infinite() {
            assert_eq!(a, e, "{what}[{i}]");
        } else {
            let tol = atol + rtol * e.abs();
            assert!(
                (a - e).abs() <= tol,
                "{what}[{i}]: actual={a}, expected={e}, tol={tol}"
            );
        }
    }
}

#[test]
fn erfc_values_symmetry_and_specials_on_all_surfaces_f64_and_f32() {
    let trace = TraceContext::new();
    let points = [
        0.0_f64,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let expected = [
        1.0_f64,
        0.157_299_207_050_285_13,
        2.0 - 0.157_299_207_050_285_13,
        0.479_500_122_186_953_5,
        2.0 - 0.479_500_122_186_953_5,
        0.004_677_734_981_047_266,
        2.0 - 0.004_677_734_981_047_266,
        0.0,
        2.0,
        f64::NAN,
    ];
    let n = points.len();
    let input = t64(&[n], points.to_vec());

    // Concrete Tensor & TypedTensor.
    let concrete = with_session(|s| input.erfc(s)).unwrap();
    assert_close_f64(
        &data64(&concrete),
        &expected,
        1e-14,
        1e-15,
        "concrete erfc f64",
    );

    let typed = TypedTensor::<f64>::from_vec_col_major(vec![n], points.to_vec()).unwrap();
    let typed_out = with_session(|s| typed.erfc(s)).unwrap();
    assert_close_f64(
        typed_out.host_data().unwrap(),
        &expected,
        1e-14,
        1e-15,
        "typed erfc f64",
    );

    // Traced (compiled + light kernel path).
    let xt = trace
        .from_tensor_concrete_shape(input.duplicate().unwrap())
        .unwrap();
    let yt = xt.erfc().unwrap();
    assert_close_f64(
        &data64(&traced_value(&yt)),
        &expected,
        1e-14,
        1e-15,
        "traced erfc f64",
    );

    // Compiled elementwise chain containing erfc (CPU fusion declines and runs unfused).
    let chain = xt.erfc().unwrap().exp().unwrap();
    let chain_expected: Vec<f64> = expected.iter().map(|&v| v.exp()).collect();
    assert_close_f64(
        &data64(&traced_value(&chain)),
        &chain_expected,
        1e-13,
        1e-14,
        "traced exp(erfc(x))",
    );

    // Eager.
    let eager = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let x = s.constant_from(input.duplicate()?)?;
            s.erfc(&x)
        })
        .unwrap();
    assert_close_f64(
        &data64(&eager_value(&eager)),
        &expected,
        1e-14,
        1e-15,
        "eager erfc f64",
    );

    // f32 across concrete, traced, and eager.
    let points32: Vec<f32> = points.iter().map(|&x| x as f32).collect();
    let expected32: Vec<f32> = expected.iter().map(|&x| x as f32).collect();
    let input32 = t32(&[n], points32);
    let concrete32 = with_session(|s| input32.erfc(s)).unwrap();
    assert_close_f32(
        &data32(&concrete32),
        &expected32,
        1e-6,
        1e-6,
        "concrete erfc f32",
    );

    let xt32 = trace
        .from_tensor_concrete_shape(input32.duplicate().unwrap())
        .unwrap();
    let yt32 = xt32.erfc().unwrap();
    assert_close_f32(
        &data32(&traced_value(&yt32)),
        &expected32,
        1e-6,
        1e-6,
        "traced erfc f32",
    );

    let eager32 = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let x = s.constant_from(input32.duplicate()?)?;
            s.erfc(&x)
        })
        .unwrap();
    assert_close_f32(
        &data32(&eager_value(&eager32)),
        &expected32,
        1e-6,
        1e-6,
        "eager erfc f32",
    );

    // Non-real dtypes are rejected on every surface.
    let complex = Tensor::from_vec_col_major(vec![1], vec![Complex64::new(0.5, 0.0)]).unwrap();
    assert!(with_session(|s| complex.erfc(s)).is_err());
    let tc = trace
        .from_tensor_concrete_shape(complex.duplicate().unwrap())
        .unwrap();
    assert!(tc.erfc().is_err());
    let eager_err = ctx().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        let x = s.constant_from(complex.duplicate()?)?;
        s.erfc(&x)
    });
    assert!(eager_err.is_err());
}

#[test]
fn xlogy_values_broadcast_and_specials_on_all_surfaces_f64_and_f32() {
    let trace = TraceContext::new();
    let a_vals = [
        0.0_f64,
        0.0,
        2.0,
        2.0,
        -3.0,
        0.0,
        0.0,
        0.0,
        0.0,
        2.0,
        -2.0,
        2.0,
        f64::NAN,
        f64::INFINITY,
        f64::INFINITY,
    ];
    let b_vals = [
        0.0_f64,
        2.0,
        1.0,
        std::f64::consts::E,
        2.0,
        f64::INFINITY,
        -1.0,
        f64::NEG_INFINITY,
        f64::NAN,
        0.0,
        0.0,
        -1.0,
        1.0,
        2.0,
        1.0,
    ];
    let expected = [
        0.0_f64,
        0.0,
        0.0,
        2.0,
        -3.0 * 2.0_f64.ln(),
        0.0,
        0.0, // xlogy(0, -1) = 0 (SciPy/PyTorch/JAX convention; non-NaN b)
        0.0, // xlogy(0, -inf) = 0 (non-NaN b)
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NAN,
        f64::NAN,
        f64::INFINITY,
        f64::NAN,
    ];
    let n = a_vals.len();
    let a = t64(&[n], a_vals.to_vec());
    let b = t64(&[n], b_vals.to_vec());

    // Concrete Tensor & TypedTensor.
    let concrete = with_session(|s| a.xlogy(&b, s)).unwrap();
    assert_close_f64(
        &data64(&concrete),
        &expected,
        1e-14,
        1e-15,
        "concrete xlogy f64",
    );

    let ta = TypedTensor::<f64>::from_vec_col_major(vec![n], a_vals.to_vec()).unwrap();
    let tb = TypedTensor::<f64>::from_vec_col_major(vec![n], b_vals.to_vec()).unwrap();
    let typed_out = with_session(|s| ta.xlogy(&tb, s)).unwrap();
    assert_close_f64(
        typed_out.host_data().unwrap(),
        &expected,
        1e-14,
        1e-15,
        "typed xlogy f64",
    );

    // Traced.
    let at = trace
        .from_tensor_concrete_shape(a.duplicate().unwrap())
        .unwrap();
    let bt = trace
        .from_tensor_concrete_shape(b.duplicate().unwrap())
        .unwrap();
    let yt = at.xlogy(&bt).unwrap();
    assert_close_f64(
        &data64(&traced_value(&yt)),
        &expected,
        1e-14,
        1e-15,
        "traced xlogy f64",
    );

    // Compiled elementwise chain containing xlogy (CPU fusion declines and runs unfused).
    let chain = (&at.xlogy(&bt).unwrap() + &at).unwrap();
    let chain_expected: Vec<f64> = expected.iter().zip(&a_vals).map(|(&v, &x)| v + x).collect();
    assert_close_f64(
        &data64(&traced_value(&chain)),
        &chain_expected,
        1e-14,
        1e-15,
        "traced xlogy(a, b) + a",
    );

    // Eager.
    let eager = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let ea = s.constant_from(a.duplicate()?)?;
            let eb = s.constant_from(b.duplicate()?)?;
            s.xlogy(&ea, &eb)
        })
        .unwrap();
    assert_close_f64(
        &data64(&eager_value(&eager)),
        &expected,
        1e-14,
        1e-15,
        "eager xlogy f64",
    );

    // f32 across concrete, traced, and eager.
    let a32 = t32(&[n], a_vals.iter().map(|&v| v as f32).collect());
    let b32 = t32(&[n], b_vals.iter().map(|&v| v as f32).collect());
    let expected32: Vec<f32> = expected.iter().map(|&v| v as f32).collect();
    let concrete32 = with_session(|s| a32.xlogy(&b32, s)).unwrap();
    assert_close_f32(
        &data32(&concrete32),
        &expected32,
        1e-6,
        1e-6,
        "concrete xlogy f32",
    );

    let at32 = trace
        .from_tensor_concrete_shape(a32.duplicate().unwrap())
        .unwrap();
    let bt32 = trace
        .from_tensor_concrete_shape(b32.duplicate().unwrap())
        .unwrap();
    assert_close_f32(
        &data32(&traced_value(&at32.xlogy(&bt32).unwrap())),
        &expected32,
        1e-6,
        1e-6,
        "traced xlogy f32",
    );

    let eager32 = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let ea = s.constant_from(a32.duplicate()?)?;
            let eb = s.constant_from(b32.duplicate()?)?;
            s.xlogy(&ea, &eb)
        })
        .unwrap();
    assert_close_f32(
        &data32(&eager_value(&eager32)),
        &expected32,
        1e-6,
        1e-6,
        "eager xlogy f32",
    );

    // Broadcast [2, 1] x [1, 3] -> [2, 3].
    let ba = t64(&[2, 1], vec![0.0, 2.0]);
    let bb = t64(&[1, 3], vec![0.0, 1.0, std::f64::consts::E]);
    let b_out = with_session(|s| ba.xlogy(&bb, s)).unwrap();
    assert_eq!(b_out.shape(), &[2, 3]);
    // Column-major: col0 = (0,0), (2,0); col1 = (0,1), (2,1); col2 = (0,e), (2,e).
    assert_close_f64(
        &data64(&b_out),
        &[0.0, f64::NEG_INFINITY, 0.0, 0.0, 0.0, 2.0],
        1e-14,
        1e-15,
        "broadcast xlogy f64",
    );

    // Reject non-real dtypes.
    let complex = Tensor::from_vec_col_major(vec![1], vec![Complex64::new(1.0, 0.0)]).unwrap();
    assert!(with_session(|s| complex.xlogy(&complex, s)).is_err());
    let tc = trace
        .from_tensor_concrete_shape(complex.duplicate().unwrap())
        .unwrap();
    assert!(tc.xlogy(&tc).is_err());
    let eager_err = ctx().with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
        let x = s.constant_from(complex.duplicate()?)?;
        s.xlogy(&x, &x)
    });
    assert!(eager_err.is_err());
}

#[test]
fn erfc_jvp_vjp_hvp_and_finite_differences_f64_and_f32() {
    let trace = TraceContext::new();
    let points = [-2.0_f64, -0.5, 0.0, 0.5, 1.0, 2.0];
    let n = points.len();
    let tangent_vals = [0.3_f64, -1.2, 0.7, 1.5, -0.4, 2.1];

    let exact_first: Vec<f64> = points
        .iter()
        .map(|&x| -std::f64::consts::FRAC_2_SQRT_PI * (-x * x).exp())
        .collect();
    let exact_second: Vec<f64> = points
        .iter()
        .map(|&x| 2.0 * std::f64::consts::FRAC_2_SQRT_PI * x * (-x * x).exp())
        .collect();

    // Central finite differences in f64.
    let h = 1.0e-6_f64;
    let xp = t64(&[n], points.iter().map(|&x| x + h).collect());
    let xm = t64(&[n], points.iter().map(|&x| x - h).collect());
    let fp = data64(&with_session(|s| xp.erfc(s)).unwrap());
    let fm = data64(&with_session(|s| xm.erfc(s)).unwrap());
    let fd_first: Vec<f64> = fp
        .iter()
        .zip(&fm)
        .map(|(&p, &m)| (p - m) / (2.0 * h))
        .collect();

    // Eager VJP.
    let x_var = ctx().variable_from(t64(&[n], points.to_vec())).unwrap();
    let loss = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let y = s.erfc(&x_var)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    let eager_grad = data64(
        &x_var
            .grad()
            .unwrap()
            .unwrap()
            .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
            .unwrap(),
    );
    assert_close_f64(
        &eager_grad,
        &exact_first,
        1e-13,
        1e-15,
        "eager erfc grad vs exact",
    );
    assert_close_f64(&eager_grad, &fd_first, 1e-7, 1e-8, "eager erfc grad vs FD");

    // Traced VJP, JVP, and HVP (forward-over-reverse).
    let xt = trace
        .from_tensor_concrete_shape(t64(&[n], points.to_vec()))
        .unwrap();
    let yt = xt.erfc().unwrap();
    let g = yt.reduce_sum(None).unwrap().grad(&xt).unwrap();
    let traced_grad = data64(&traced_value(&g));
    assert_close_f64(
        &traced_grad,
        &exact_first,
        1e-13,
        1e-15,
        "traced erfc grad vs exact",
    );
    assert_close_f64(
        &traced_grad,
        &fd_first,
        1e-7,
        1e-8,
        "traced erfc grad vs FD",
    );

    let vt = trace
        .from_tensor_concrete_shape(t64(&[n], tangent_vals.to_vec()))
        .unwrap();
    let jvp_out = data64(&traced_value(&yt.jvp(&xt, &vt).unwrap()));
    let expected_jvp: Vec<f64> = exact_first
        .iter()
        .zip(&tangent_vals)
        .map(|(&d, &v)| d * v)
        .collect();
    assert_close_f64(&jvp_out, &expected_jvp, 1e-13, 1e-15, "traced erfc jvp");

    let ones = trace
        .from_tensor_concrete_shape(t64(&[n], vec![1.0_f64; n]))
        .unwrap();
    let hvp_out = data64(&traced_value(&g.jvp(&xt, &ones).unwrap()));
    assert_close_f64(&hvp_out, &exact_second, 1e-12, 1e-14, "traced erfc hvp");

    // f32 finite-difference check on traced VJP and JVP.
    let points32: Vec<f32> = points.iter().map(|&x| x as f32).collect();
    let h32 = 1.0e-3_f32;
    let xp32 = t32(&[n], points32.iter().map(|&x| x + h32).collect());
    let xm32 = t32(&[n], points32.iter().map(|&x| x - h32).collect());
    let fp32 = data32(&with_session(|s| xp32.erfc(s)).unwrap());
    let fm32 = data32(&with_session(|s| xm32.erfc(s)).unwrap());
    let fd32: Vec<f32> = fp32
        .iter()
        .zip(&fm32)
        .map(|(&p, &m)| (p - m) / (2.0 * h32))
        .collect();

    let xt32 = trace
        .from_tensor_concrete_shape(t32(&[n], points32))
        .unwrap();
    let yt32 = xt32.erfc().unwrap();
    let g32 = data32(&traced_value(
        &yt32.reduce_sum(None).unwrap().grad(&xt32).unwrap(),
    ));
    let ones32 = trace
        .from_tensor_concrete_shape(t32(&[n], vec![1.0_f32; n]))
        .unwrap();
    let jvp32 = data32(&traced_value(&yt32.jvp(&xt32, &ones32).unwrap()));
    let exact32: Vec<f32> = exact_first.iter().map(|&v| v as f32).collect();
    assert_close_f32(&g32, &exact32, 1e-5, 1e-6, "traced erfc f32 grad vs exact");
    assert_close_f32(&g32, &fd32, 5e-3, 1e-3, "traced erfc f32 grad vs FD");
    assert_close_f32(&jvp32, &exact32, 1e-5, 1e-6, "traced erfc f32 jvp vs exact");
}

#[test]
fn xlogy_jvp_vjp_and_finite_differences_against_both_partials_f64_and_f32() {
    let trace = TraceContext::new();
    let a_vals = [-1.5_f64, 0.0, 0.7, 2.0, 3.5];
    let b_vals = [0.5_f64, 2.0, 1.0, 3.0, 0.25];
    let n = a_vals.len();

    let exact_da: Vec<f64> = b_vals.iter().map(|&b| b.ln()).collect();
    let exact_db: Vec<f64> = a_vals.iter().zip(&b_vals).map(|(&a, &b)| a / b).collect();

    // Central finite differences against both partials in f64.
    let h = 1.0e-6_f64;
    let a_plus = t64(&[n], a_vals.iter().map(|&x| x + h).collect());
    let a_minus = t64(&[n], a_vals.iter().map(|&x| x - h).collect());
    let b_t = t64(&[n], b_vals.to_vec());
    let fd_da: Vec<f64> = data64(&with_session(|s| a_plus.xlogy(&b_t, s)).unwrap())
        .iter()
        .zip(&data64(&with_session(|s| a_minus.xlogy(&b_t, s)).unwrap()))
        .map(|(&p, &m)| (p - m) / (2.0 * h))
        .collect();

    let a_t = t64(&[n], a_vals.to_vec());
    let b_plus = t64(&[n], b_vals.iter().map(|&x| x + h).collect());
    let b_minus = t64(&[n], b_vals.iter().map(|&x| x - h).collect());
    let fd_db: Vec<f64> = data64(&with_session(|s| a_t.xlogy(&b_plus, s)).unwrap())
        .iter()
        .zip(&data64(&with_session(|s| a_t.xlogy(&b_minus, s)).unwrap()))
        .map(|(&p, &m)| (p - m) / (2.0 * h))
        .collect();

    // Eager VJP for both inputs.
    let ea = ctx().variable_from(a_t.duplicate().unwrap()).unwrap();
    let eb = ctx().variable_from(b_t.duplicate().unwrap()).unwrap();
    let loss = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let y = s.xlogy(&ea, &eb)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    let eager_da = data64(
        &ea.grad()
            .unwrap()
            .unwrap()
            .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
            .unwrap(),
    );
    let eager_db = data64(
        &eb.grad()
            .unwrap()
            .unwrap()
            .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
            .unwrap(),
    );
    assert_close_f64(
        &eager_da,
        &exact_da,
        1e-13,
        1e-15,
        "eager xlogy d/da vs exact",
    );
    assert_close_f64(
        &eager_db,
        &exact_db,
        1e-13,
        1e-15,
        "eager xlogy d/db vs exact",
    );
    assert_close_f64(&eager_da, &fd_da, 1e-7, 1e-8, "eager xlogy d/da vs FD");
    assert_close_f64(&eager_db, &fd_db, 1e-7, 1e-8, "eager xlogy d/db vs FD");

    // Traced VJP & JVP for both partials.
    let at = trace.from_tensor_concrete_shape(a_t).unwrap();
    let bt = trace.from_tensor_concrete_shape(b_t).unwrap();
    let yt = at.xlogy(&bt).unwrap();
    let sum_y = yt.reduce_sum(None).unwrap();
    let ga = sum_y.grad(&at).unwrap();
    let gb = sum_y.grad(&bt).unwrap();
    assert_close_f64(
        &data64(&traced_value(&ga)),
        &fd_da,
        1e-7,
        1e-8,
        "traced xlogy d/da vs FD",
    );
    assert_close_f64(
        &data64(&traced_value(&gb)),
        &fd_db,
        1e-7,
        1e-8,
        "traced xlogy d/db vs FD",
    );

    let va_vals = [0.4_f64, -0.7, 1.2, 0.5, -1.3];
    let vb_vals = [-0.2_f64, 0.9, -0.6, 1.4, 0.3];
    let va = trace
        .from_tensor_concrete_shape(t64(&[n], va_vals.to_vec()))
        .unwrap();
    let vb = trace
        .from_tensor_concrete_shape(t64(&[n], vb_vals.to_vec()))
        .unwrap();
    let jvp_a = data64(&traced_value(&yt.jvp(&at, &va).unwrap()));
    let jvp_b = data64(&traced_value(&yt.jvp(&bt, &vb).unwrap()));
    let expected_jvp_a: Vec<f64> = exact_da
        .iter()
        .zip(&va_vals)
        .map(|(&d, &v)| d * v)
        .collect();
    let expected_jvp_b: Vec<f64> = exact_db
        .iter()
        .zip(&vb_vals)
        .map(|(&d, &v)| d * v)
        .collect();
    assert_close_f64(
        &jvp_a,
        &expected_jvp_a,
        1e-13,
        1e-15,
        "traced xlogy jvp wrt a",
    );
    assert_close_f64(
        &jvp_b,
        &expected_jvp_b,
        1e-13,
        1e-15,
        "traced xlogy jvp wrt b",
    );

    // Second-order AD (HVP) on nonzero interior points:
    // d^2/da^2 = 0, d^2/(da db) = 1/b, d^2/db^2 = -a/b^2.
    let ia = trace
        .from_tensor_concrete_shape(t64(&[3], vec![-1.5, 0.7, 2.0]))
        .unwrap();
    let ib = trace
        .from_tensor_concrete_shape(t64(&[3], vec![0.5, 1.0, 3.0]))
        .unwrap();
    let isum = ia.xlogy(&ib).unwrap().reduce_sum(None).unwrap();
    let iga = isum.grad(&ia).unwrap();
    let igb = isum.grad(&ib).unwrap();
    let ones3 = trace
        .from_tensor_concrete_shape(t64(&[3], vec![1.0; 3]))
        .unwrap();
    assert_close_f64(
        &data64(&traced_value(&iga.jvp(&ib, &ones3).unwrap())),
        &[1.0 / 0.5, 1.0 / 1.0, 1.0 / 3.0],
        1e-13,
        1e-15,
        "xlogy d2/(da db)",
    );
    assert_close_f64(
        &data64(&traced_value(&igb.jvp(&ib, &ones3).unwrap())),
        &[1.5 / 0.25, -0.7 / 1.0, -2.0 / 9.0],
        1e-13,
        1e-15,
        "xlogy d2/db2",
    );

    // f32 finite-difference check against both partials.
    let a32_vals: Vec<f32> = a_vals.iter().map(|&v| v as f32).collect();
    let b32_vals: Vec<f32> = b_vals.iter().map(|&v| v as f32).collect();
    let h32 = 1.0e-3_f32;
    let a32_p = t32(&[n], a32_vals.iter().map(|&x| x + h32).collect());
    let a32_m = t32(&[n], a32_vals.iter().map(|&x| x - h32).collect());
    let b32_t = t32(&[n], b32_vals.clone());
    let fd32_da: Vec<f32> = data32(&with_session(|s| a32_p.xlogy(&b32_t, s)).unwrap())
        .iter()
        .zip(&data32(&with_session(|s| a32_m.xlogy(&b32_t, s)).unwrap()))
        .map(|(&p, &m)| (p - m) / (2.0 * h32))
        .collect();
    let a32_t = t32(&[n], a32_vals);
    let b32_p = t32(&[n], b32_vals.iter().map(|&x| x + h32).collect());
    let b32_m = t32(&[n], b32_vals.iter().map(|&x| x - h32).collect());
    let fd32_db: Vec<f32> = data32(&with_session(|s| a32_t.xlogy(&b32_p, s)).unwrap())
        .iter()
        .zip(&data32(&with_session(|s| a32_t.xlogy(&b32_m, s)).unwrap()))
        .map(|(&p, &m)| (p - m) / (2.0 * h32))
        .collect();

    let at32 = trace.from_tensor_concrete_shape(a32_t).unwrap();
    let bt32 = trace.from_tensor_concrete_shape(b32_t).unwrap();
    let sum32 = at32.xlogy(&bt32).unwrap().reduce_sum(None).unwrap();
    let g32_a = data32(&traced_value(&sum32.grad(&at32).unwrap()));
    let g32_b = data32(&traced_value(&sum32.grad(&bt32).unwrap()));
    assert_close_f32(&g32_a, &fd32_da, 5e-3, 1e-3, "traced xlogy f32 d/da vs FD");
    assert_close_f32(&g32_b, &fd32_db, 5e-3, 1e-3, "traced xlogy f32 d/db vs FD");

    // Broadcast VJP: a [2, 1], b [1, 3] -> sum over [2, 3].
    let ba_vals = [0.5_f64, 2.0];
    let bb_vals = [0.5_f64, 1.5, 3.0];
    let bat = trace
        .from_tensor_concrete_shape(t64(&[2, 1], ba_vals.to_vec()))
        .unwrap();
    let bbt = trace
        .from_tensor_concrete_shape(t64(&[1, 3], bb_vals.to_vec()))
        .unwrap();
    let bsum = bat.xlogy(&bbt).unwrap().reduce_sum(None).unwrap();
    let bga = data64(&traced_value(&bsum.grad(&bat).unwrap()));
    let bgb = data64(&traced_value(&bsum.grad(&bbt).unwrap()));
    let sum_ln_b: f64 = bb_vals.iter().map(|&b| b.ln()).sum();
    let sum_a: f64 = ba_vals.iter().sum();
    assert_close_f64(
        &bga,
        &[sum_ln_b, sum_ln_b],
        1e-13,
        1e-15,
        "broadcast xlogy d/da",
    );
    assert_close_f64(
        &bgb,
        &[sum_a / 0.5, sum_a / 1.5, sum_a / 3.0],
        1e-13,
        1e-15,
        "broadcast xlogy d/db",
    );
}

#[test]
fn xlogy_zero_convention_gradients_avoid_nan_at_zero() {
    let trace = TraceContext::new();

    // Points: (0, 0), (0, 2), (2, 1).
    let a = t64(&[3], vec![0.0, 0.0, 2.0]);
    let b = t64(&[3], vec![0.0, 2.0, 1.0]);

    // Traced VJP with unit cotangent:
    // d/da = [log(0) = -inf, log(2), log(1) = 0]
    // d/db = [0 (NOT NaN!), 0, 2/1 = 2]
    let at = trace
        .from_tensor_concrete_shape(a.duplicate().unwrap())
        .unwrap();
    let bt = trace
        .from_tensor_concrete_shape(b.duplicate().unwrap())
        .unwrap();
    let yt = at.xlogy(&bt).unwrap();
    let sum = yt.reduce_sum(None).unwrap();
    let ga = data64(&traced_value(&sum.grad(&at).unwrap()));
    let gb = data64(&traced_value(&sum.grad(&bt).unwrap()));
    assert_eq!(ga[0], f64::NEG_INFINITY);
    assert!((ga[1] - 2.0_f64.ln()).abs() < 1e-15);
    assert_eq!(ga[2], 0.0);
    assert_eq!(gb, vec![0.0, 0.0, 2.0]);

    // Eager VJP matches at (0, 0) without producing NaN for d/db.
    let ea = ctx().variable_from(a.duplicate().unwrap()).unwrap();
    let eb = ctx().variable_from(b.duplicate().unwrap()).unwrap();
    let loss = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let y = s.xlogy(&ea, &eb)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    let eager_gb = data64(
        &eb.grad()
            .unwrap()
            .unwrap()
            .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
            .unwrap(),
    );
    assert_eq!(eager_gb, vec![0.0, 0.0, 2.0]);

    // JVP at (0, 0) along (da=0, db=1) gives 0 (not NaN); along (da=0, db=0) gives 0.
    let zeros = trace
        .from_tensor_concrete_shape(t64(&[3], vec![0.0, 0.0, 0.0]))
        .unwrap();
    let ones = trace
        .from_tensor_concrete_shape(t64(&[3], vec![1.0, 1.0, 1.0]))
        .unwrap();
    let jvp_zero_a = data64(&traced_value(&yt.jvp(&at, &zeros).unwrap()));
    assert_eq!(jvp_zero_a, vec![0.0, 0.0, 0.0]);
    let jvp_one_b = data64(&traced_value(&yt.jvp(&bt, &ones).unwrap()));
    assert_eq!(jvp_one_b, vec![0.0, 0.0, 2.0]);

    // f32 zero-convention VJP at (0, 0), (0, 2), (2, 1).
    let at32 = trace
        .from_tensor_concrete_shape(t32(&[3], vec![0.0_f32, 0.0, 2.0]))
        .unwrap();
    let bt32 = trace
        .from_tensor_concrete_shape(t32(&[3], vec![0.0_f32, 2.0, 1.0]))
        .unwrap();
    let sum32 = at32.xlogy(&bt32).unwrap().reduce_sum(None).unwrap();
    let ga32 = data32(&traced_value(&sum32.grad(&at32).unwrap()));
    let gb32 = data32(&traced_value(&sum32.grad(&bt32).unwrap()));
    assert_eq!(ga32[0], f32::NEG_INFINITY);
    assert!((ga32[1] - 2.0_f32.ln()).abs() < 1e-6);
    assert_eq!(ga32[2], 0.0_f32);
    assert_eq!(gb32, vec![0.0_f32, 0.0, 2.0]);
}

#[test]
fn erfc_large_argument_and_underflow_match_fixed_references() {
    let trace = TraceContext::new();
    // Fixed f64 references (IEEE 754 / standard high-precision values, not computed from
    // another code path):
    // - erfc(10)  = 2.0884875837625447e-45
    // - erfc(-10) = 2.0 (2 - 2.088e-45 rounds to 2.0 in f64)
    // - erfc(26)  = 5.663192408856143e-296 (near f64 underflow boundary)
    // - erfc(-26) = 2.0
    // - erfc(28)  = 0.0 (underflows to exact 0.0 in IEEE f64)
    // - erfc(-28) = 2.0
    let points = [10.0_f64, -10.0, 26.0, -26.0, 28.0, -28.0];
    let expected = [
        2.088_487_583_762_544_7e-45_f64,
        2.0,
        5.663_192_408_856_143e-296,
        2.0,
        0.0,
        2.0,
    ];
    let n = points.len();
    let input = t64(&[n], points.to_vec());

    let check_f64_large = |actual: &[f64], surface: &str| {
        assert_eq!(actual.len(), expected.len(), "{surface}: length");
        // erfc(10) against fixed reference 2.0884875837625447e-45.
        let tol10 = 1e-12 * expected[0];
        assert!(
            (actual[0] - expected[0]).abs() <= tol10,
            "{surface}: erfc(10) = {:e}, expected {:e} (tol={tol10:e})",
            actual[0],
            expected[0]
        );
        assert_eq!(actual[1], 2.0, "{surface}: erfc(-10)");
        // erfc(26) against fixed f64 reference (~5.663e-296, near the f64 underflow boundary).
        let tol26 = 1e-11 * expected[2];
        assert!(
            (actual[2] - expected[2]).abs() <= tol26,
            "{surface}: erfc(26) = {:e}, expected {:e} (tol={tol26:e})",
            actual[2],
            expected[2]
        );
        assert_eq!(actual[3], 2.0, "{surface}: erfc(-26)");
        assert_eq!(actual[4], 0.0, "{surface}: erfc(28) underflow");
        assert_eq!(actual[5], 2.0, "{surface}: erfc(-28)");
    };

    let concrete = with_session(|s| input.erfc(s)).unwrap();
    check_f64_large(&data64(&concrete), "concrete f64");

    let xt = trace
        .from_tensor_concrete_shape(input.duplicate().unwrap())
        .unwrap();
    let traced = traced_value(&xt.erfc().unwrap());
    check_f64_large(&data64(&traced), "traced f64");

    let eager = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let x = s.constant_from(input.duplicate()?)?;
            s.erfc(&x)
        })
        .unwrap();
    check_f64_large(&data64(&eager_value(&eager)), "eager f64");

    // f32 large-argument underflow: |x| = 26 underflows to exact 0.0 for +26 and saturates to 2.0 for -26.
    let input32 = t32(&[4], vec![26.0_f32, -26.0, 28.0, -28.0]);
    let expected32 = [0.0_f32, 2.0, 0.0, 2.0];
    assert_eq!(
        data32(&with_session(|s| input32.erfc(s)).unwrap()),
        expected32
    );
    let xt32 = trace
        .from_tensor_concrete_shape(input32.duplicate().unwrap())
        .unwrap();
    assert_eq!(data32(&traced_value(&xt32.erfc().unwrap())), expected32);
    let eager32 = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let x = s.constant_from(input32.duplicate()?)?;
            s.erfc(&x)
        })
        .unwrap();
    assert_eq!(data32(&eager_value(&eager32)), expected32);
}

#[test]
fn xlogy_broadcast_with_zero_lhs_preserves_shapes_in_jvp_and_vjp() {
    let trace = TraceContext::new();

    // Case 1: input-0 has shape [2, 1] with a 0.0 entry, input-1 and output have shape [2, 3].
    // Column-major b: col0 = (0.0, 0.5), col1 = (2.0, 2.0), col2 = (1.0, 4.0).
    // Row 0 pairs: (0, 0), (0, 2), (0, 1) -> d/db must be 0.0 (no NaN at (0, 0)).
    // Row 1 pairs: (2, 0.5), (2, 2), (2, 4) -> d/db = [4.0, 1.0, 0.5].
    let a1 = t64(&[2, 1], vec![0.0, 2.0]);
    let b1 = t64(&[2, 3], vec![0.0, 0.5, 2.0, 2.0, 1.0, 4.0]);
    let expected_db1 = [0.0_f64, 4.0, 0.0, 1.0, 0.0, 0.5];
    let expected_da1_row1 = 0.5_f64.ln() + 2.0_f64.ln() + 4.0_f64.ln();

    let at1 = trace
        .from_tensor_concrete_shape(a1.duplicate().unwrap())
        .unwrap();
    let bt1 = trace
        .from_tensor_concrete_shape(b1.duplicate().unwrap())
        .unwrap();
    let yt1 = at1.xlogy(&bt1).unwrap();

    // Traced JVP wrt b (tangent shape [2, 3], differs from input-0 shape [2, 1]).
    let db1_vals = [1.5_f64, -0.5, 2.0, 3.0, -1.0, 4.0];
    let dbt1 = trace
        .from_tensor_concrete_shape(t64(&[2, 3], db1_vals.to_vec()))
        .unwrap();
    let jvp_b1_t = traced_value(&yt1.jvp(&bt1, &dbt1).unwrap());
    assert_eq!(jvp_b1_t.shape(), &[2, 3]);
    let expected_jvp_b1: Vec<f64> = expected_db1
        .iter()
        .zip(&db1_vals)
        .map(|(&g, &t)| g * t)
        .collect();
    assert_close_f64(
        &data64(&jvp_b1_t),
        &expected_jvp_b1,
        1e-13,
        1e-15,
        "broadcast [2,1]x[2,3] xlogy jvp wrt b",
    );

    // Traced JVP wrt a (tangent shape [2, 1] with 0 at row 0 -> xlogy(0, 0) = 0, no NaN).
    let dat1 = trace
        .from_tensor_concrete_shape(t64(&[2, 1], vec![0.0, 1.5]))
        .unwrap();
    let jvp_a1_t = traced_value(&yt1.jvp(&at1, &dat1).unwrap());
    assert_eq!(jvp_a1_t.shape(), &[2, 3]);
    assert_close_f64(
        &data64(&jvp_a1_t),
        &[
            0.0,
            1.5 * 0.5_f64.ln(),
            0.0,
            1.5 * 2.0_f64.ln(),
            0.0,
            1.5 * 4.0_f64.ln(),
        ],
        1e-13,
        1e-15,
        "broadcast [2,1]x[2,3] xlogy jvp wrt a",
    );

    // Traced VJP: grad wrt b has shape [2, 3] with 0.0 at (0, 0); grad wrt a has shape [2, 1].
    let sum1 = yt1.reduce_sum(None).unwrap();
    let gb1_t = traced_value(&sum1.grad(&bt1).unwrap());
    assert_eq!(gb1_t.shape(), &[2, 3]);
    assert_close_f64(
        &data64(&gb1_t),
        &expected_db1,
        1e-13,
        1e-15,
        "broadcast [2,1]x[2,3] xlogy vjp wrt b",
    );
    let ga1_t = traced_value(&sum1.grad(&at1).unwrap());
    assert_eq!(ga1_t.shape(), &[2, 1]);
    let ga1 = data64(&ga1_t);
    assert_eq!(ga1[0], f64::NEG_INFINITY);
    assert!((ga1[1] - expected_da1_row1).abs() <= 1e-13);

    // Eager VJP for the same [2, 1] x [2, 3] broadcast with zero lhs.
    let ea1 = ctx().variable_from(a1).unwrap();
    let eb1 = ctx().variable_from(b1).unwrap();
    let loss1 = ctx()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let y = s.xlogy(&ea1, &eb1)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    loss1
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss1)
        })
        .unwrap();
    let eager_gb1 = eb1
        .grad()
        .unwrap()
        .unwrap()
        .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
        .unwrap();
    assert_eq!(eager_gb1.shape(), &[2, 3]);
    assert_close_f64(
        &data64(&eager_gb1),
        &expected_db1,
        1e-13,
        1e-15,
        "eager broadcast [2,1]x[2,3] xlogy vjp wrt b",
    );
    let eager_ga1 = ea1
        .grad()
        .unwrap()
        .unwrap()
        .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
        .unwrap();
    assert_eq!(eager_ga1.shape(), &[2, 1]);
    assert_eq!(data64(&eager_ga1)[0], f64::NEG_INFINITY);
    assert!((data64(&eager_ga1)[1] - expected_da1_row1).abs() <= 1e-13);

    // Case 2: two-sided broadcast [2, 1] x [1, 3] -> [2, 3] where input-0 has a 0.0 entry.
    let a2 = t64(&[2, 1], vec![0.0, 2.0]);
    let b2 = t64(&[1, 3], vec![0.5, 2.0, 4.0]);
    let at2 = trace
        .from_tensor_concrete_shape(a2.duplicate().unwrap())
        .unwrap();
    let bt2 = trace
        .from_tensor_concrete_shape(b2.duplicate().unwrap())
        .unwrap();
    let yt2 = at2.xlogy(&bt2).unwrap();
    let dbt2 = trace
        .from_tensor_concrete_shape(t64(&[1, 3], vec![1.0, 2.0, 3.0]))
        .unwrap();
    let jvp_b2_t = traced_value(&yt2.jvp(&bt2, &dbt2).unwrap());
    assert_eq!(jvp_b2_t.shape(), &[2, 3]);
    assert_close_f64(
        &data64(&jvp_b2_t),
        &[0.0, 4.0, 0.0, 2.0, 0.0, 1.5],
        1e-13,
        1e-15,
        "broadcast [2,1]x[1,3] xlogy jvp wrt b",
    );
    let sum2 = yt2.reduce_sum(None).unwrap();
    let gb2_t = traced_value(&sum2.grad(&bt2).unwrap());
    assert_eq!(gb2_t.shape(), &[1, 3]);
    assert_close_f64(
        &data64(&gb2_t),
        &[4.0, 1.0, 0.5],
        1e-13,
        1e-15,
        "broadcast [2,1]x[1,3] xlogy vjp wrt b",
    );
    let ga2_t = traced_value(&sum2.grad(&at2).unwrap());
    assert_eq!(ga2_t.shape(), &[2, 1]);
    assert_close_f64(
        &data64(&ga2_t),
        &[expected_da1_row1, expected_da1_row1],
        1e-13,
        1e-15,
        "broadcast [2,1]x[1,3] xlogy vjp wrt a",
    );

    // Case 3: rank-0 scalar input-0 = 0.0 broadcast against shape [3] containing 0.0.
    let a3 = t64(&[], vec![0.0]);
    let b3 = t64(&[3], vec![0.0, 2.0, 1.0]);
    let at3 = trace
        .from_tensor_concrete_shape(a3.duplicate().unwrap())
        .unwrap();
    let bt3 = trace
        .from_tensor_concrete_shape(b3.duplicate().unwrap())
        .unwrap();
    let yt3 = at3.xlogy(&bt3).unwrap();
    let ones3 = trace
        .from_tensor_concrete_shape(t64(&[3], vec![1.0, 1.0, 1.0]))
        .unwrap();
    let jvp_b3 = traced_value(&yt3.jvp(&bt3, &ones3).unwrap());
    assert_eq!(jvp_b3.shape(), &[3]);
    assert_eq!(data64(&jvp_b3), vec![0.0, 0.0, 0.0]);
    let gb3 = traced_value(&yt3.reduce_sum(None).unwrap().grad(&bt3).unwrap());
    assert_eq!(gb3.shape(), &[3]);
    assert_eq!(data64(&gb3), vec![0.0, 0.0, 0.0]);
}
