//! Autodiff tests for real-to-real (DCT/DST I–IV) and discrete Hartley (DHT)
//! transforms (#2651): JVP/VJP verified against central finite differences and
//! the real inner-product adjoint identity `Re <A v, g> == Re <v, A^T g>`,
//! plus `EagerFftOps` forward and reverse-mode parity.
#![cfg(feature = "autodiff")]

#[allow(dead_code)]
mod support;

use num_complex::Complex64;
use tenferro_ad::{AdContext, EagerRuntime};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{
    DhtOptions, DhtnOptions, EagerFftOps, FftOps, R2rKind, R2rNorm, R2rOptions, R2rnOptions,
    TracedFftOps,
};
use tenferro_runtime::{DType, GraphCompiler, Tensor, TraceContext, TracedTensor};

const ALL_R2R_KINDS: [R2rKind; 8] = [
    R2rKind::DctI,
    R2rKind::DctII,
    R2rKind::DctIII,
    R2rKind::DctIV,
    R2rKind::DstI,
    R2rKind::DstII,
    R2rKind::DstIII,
    R2rKind::DstIV,
];

const STEP: f64 = 1.0e-4;
const FINITE_DIFFERENCE_TOL: f64 = 1.0e-8;
const ADJOINT_IDENTITY_TOL: f64 = 1.0e-10;

fn ad() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(tenferro_fft::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap()
}

fn run(output: &TracedTensor) -> Tensor {
    let program = GraphCompiler::new().compile(&[output], &[]).unwrap();
    support::run_one(&program, &[]).unwrap()
}

fn values(tensor: &Tensor) -> Vec<Complex64> {
    match tensor.dtype() {
        DType::F64 => tensor
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|&v| Complex64::new(v, 0.0))
            .collect(),
        DType::C64 => tensor.as_slice::<Complex64>().unwrap().to_vec(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn grid(len: usize, seed: usize, complex: bool) -> Vec<Complex64> {
    (0..len)
        .map(|index| {
            let t = 0.37 * index as f64 + 1.1 * seed as f64;
            let im = if complex { (1.7 * t).cos() } else { 0.0 };
            Complex64::new(t.sin() + 0.25, im)
        })
        .collect()
}

fn traced(
    trace: &TraceContext,
    shape: &[usize],
    complex: bool,
    data: &[Complex64],
) -> TracedTensor {
    if complex {
        trace.from_vec_col_major(shape.to_vec(), data.to_vec())
    } else {
        let real: Vec<f64> = data.iter().map(|v| v.re).collect();
        trace.from_vec_col_major(shape.to_vec(), real)
    }
    .unwrap()
}

fn real_inner_product(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x.conj() * y).re).sum()
}

fn assert_close(actual: &[Complex64], expected: &[Complex64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).norm() <= tol * (1.0 + e.norm()),
            "{label}: index {i}: actual={a}, expected={e}"
        );
    }
}

fn check_linear_ad(
    label: &str,
    shape: &[usize],
    complex: bool,
    map: impl Fn(&TracedTensor) -> TracedTensor,
) {
    let len: usize = shape.iter().product();
    let base = grid(len, 1, complex);
    let tangent = grid(len, 2, complex);

    let trace = TraceContext::new();
    let x = traced(&trace, shape, complex, &base);
    let dx = traced(&trace, shape, complex, &tangent);
    let y = map(&x);
    let output = run(&y);
    let out_complex = output.dtype() == DType::C64;
    let cotangent = grid(output.shape().iter().product(), 3, out_complex);
    let g = traced(&trace, output.shape(), out_complex, &cotangent);

    let ad_ctx = ad();
    let jvp = values(&run(&ad_ctx.jvp(&y, &x, &dx).unwrap()));
    let vjp = values(&run(&ad_ctx.vjp(&y, &x, &g).unwrap()));

    // 1. Adjoint identity: Re <JVP(dx), g> == Re <dx, VJP(g)>.
    let lhs = real_inner_product(&jvp, &cotangent);
    let rhs = real_inner_product(&tangent, &vjp);
    assert!(
        (lhs - rhs).abs() <= ADJOINT_IDENTITY_TOL * (1.0 + lhs.abs() + rhs.abs()),
        "{label}: adjoint identity failed: lhs={lhs}, rhs={rhs}"
    );

    // 2. Central finite difference check for JVP.
    let eval = |data: &[Complex64]| -> Vec<Complex64> {
        let t = TraceContext::new();
        let inp = traced(&t, shape, complex, data);
        values(&run(&map(&inp)))
    };
    let plus: Vec<Complex64> = base
        .iter()
        .zip(&tangent)
        .map(|(b, v)| b + v * STEP)
        .collect();
    let minus: Vec<Complex64> = base
        .iter()
        .zip(&tangent)
        .map(|(b, v)| b - v * STEP)
        .collect();
    let fd_jvp: Vec<Complex64> = eval(&plus)
        .into_iter()
        .zip(eval(&minus))
        .map(|(p, m)| (p - m) / (2.0 * STEP))
        .collect();
    assert_close(
        &jvp,
        &fd_jvp,
        FINITE_DIFFERENCE_TOL,
        &format!("{label}: jvp vs fd"),
    );

    // 3. Central finite difference check for VJP on every coordinate.
    let units: &[Complex64] = if complex {
        &[Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)]
    } else {
        &[Complex64::new(1.0, 0.0)]
    };
    let mut fd_vjp = vec![Complex64::new(0.0, 0.0); len];
    for idx in 0..len {
        for &u in units {
            let mut p = base.clone();
            p[idx] += u * STEP;
            let mut m = base.clone();
            m[idx] -= u * STEP;
            let lp = real_inner_product(&cotangent, &eval(&p));
            let lm = real_inner_product(&cotangent, &eval(&m));
            fd_vjp[idx] += u * ((lp - lm) / (2.0 * STEP));
        }
    }
    assert_close(
        &vjp,
        &fd_vjp,
        FINITE_DIFFERENCE_TOL,
        &format!("{label}: vjp vs fd"),
    );
}

#[test]
fn r2r_all_kinds_jvp_and_vjp_match_finite_differences_and_adjoint_identity() {
    for kind in ALL_R2R_KINDS {
        let small_shape = if kind == R2rKind::DctI {
            vec![2]
        } else {
            vec![1]
        };
        for shape in [small_shape, vec![2, 5, 3]] {
            let axis = if shape.len() == 1 { 0 } else { 1 };
            for norm in [R2rNorm::None, R2rNorm::Inverse] {
                for complex in [false, true] {
                    let opts = R2rOptions::default().kind(kind).axis(axis).norm(norm);
                    let label = format!(
                        "r2r kind={kind:?} shape={shape:?} norm={norm:?} complex={complex}"
                    );
                    check_linear_ad(&label, &shape, complex, |x| x.r2r_with(&opts).unwrap());
                }
            }
        }
    }
}

#[test]
fn dht_and_dhtn_jvp_and_vjp_match_finite_differences_and_adjoint_identity() {
    for shape in [vec![1], vec![2, 5]] {
        let axis = if shape.len() == 1 { 0 } else { 1 };
        for norm in [R2rNorm::None, R2rNorm::Inverse] {
            for complex in [false, true] {
                let opts = DhtOptions::default().axis(axis).norm(norm);
                let label = format!("dht shape={shape:?} norm={norm:?} complex={complex}");
                check_linear_ad(&label, &shape, complex, |x| x.dht_with(&opts).unwrap());
            }
        }
    }

    // 2D DHTN with mixed crop (axis 0: 4 -> 3) and zero-pad (axis 1: 3 -> 5).
    for norm in [R2rNorm::None, R2rNorm::Inverse] {
        for complex in [false, true] {
            let opts = DhtnOptions::default()
                .axes(vec![0, 1])
                .shape(Some(vec![3, 5]))
                .norm(norm);
            let label = format!("dhtn crop+pad norm={norm:?} complex={complex}");
            check_linear_ad(&label, &[4, 3], complex, |x| x.dhtn_with(&opts).unwrap());
        }
    }
}

#[test]
fn r2rn_mixed_kinds_with_crop_and_pad_jvp_and_vjp() {
    for kinds in [
        vec![R2rKind::DctI, R2rKind::DstIII],
        vec![R2rKind::DctII, R2rKind::DstII],
    ] {
        for norm in [R2rNorm::None, R2rNorm::Inverse] {
            for complex in [false, true] {
                let opts = R2rnOptions::default()
                    .kinds(kinds.clone())
                    .axes(vec![0, 1])
                    .shape(Some(vec![3, 5]))
                    .norm(norm);
                let label =
                    format!("r2rn kinds={kinds:?} crop+pad norm={norm:?} complex={complex}");
                check_linear_ad(&label, &[5, 3], complex, |x| x.r2rn_with(&opts).unwrap());
            }
        }
    }
}

#[test]
fn eager_r2r_r2rn_dht_dhtn_forward_and_vjp_match_concrete_and_traced() {
    let mut engine = CpuEngine::serial();
    let ad_ctx = ad();
    let runtime = EagerRuntime::with_ad_context(&ad_ctx).unwrap();

    let x_data: Vec<f64> = grid(12, 7, false).into_iter().map(|z| z.re).collect();
    let g_data: Vec<f64> = grid(12, 9, false).into_iter().map(|z| z.re).collect();
    let x_tensor = Tensor::from_vec_col_major([3, 4], x_data.clone()).unwrap();
    let g_tensor = Tensor::from_vec_col_major([3, 4], g_data.clone()).unwrap();

    let r2r_opts = R2rOptions::default()
        .kind(R2rKind::DctI)
        .axis(1)
        .norm(R2rNorm::Inverse);
    let r2rn_opts = R2rnOptions::default()
        .kinds(vec![R2rKind::DctII, R2rKind::DstIII])
        .axes(vec![0, 1])
        .norm(R2rNorm::Inverse);
    let dht_opts = DhtOptions::default().axis(1).norm(R2rNorm::Inverse);
    let dhtn_opts = DhtnOptions::default().norm(R2rNorm::Inverse);

    // Concrete reference outputs.
    let c_r2r = x_tensor.r2r_with(&r2r_opts, &mut engine).unwrap();
    let c_r2rn = x_tensor.r2rn_with(&r2rn_opts, &mut engine).unwrap();
    let c_dht = x_tensor.dht_with(&dht_opts, &mut engine).unwrap();
    let c_dhtn = x_tensor.dhtn_with(&dhtn_opts, &mut engine).unwrap();

    // Traced VJP references.
    let trace = TraceContext::new();
    let tx = trace.from_vec_col_major([3, 4], x_data).unwrap();
    let tg = trace.from_vec_col_major([3, 4], g_data).unwrap();
    let tr_vjp_r2rn = run(&ad_ctx
        .vjp(&tx.r2rn_with(&r2rn_opts).unwrap(), &tx, &tg)
        .unwrap());
    let tr_vjp_dhtn = run(&ad_ctx
        .vjp(&tx.dhtn_with(&dhtn_opts).unwrap(), &tx, &tg)
        .unwrap());

    // Eager forward + VJP.
    let x = runtime.variable_from(x_tensor).unwrap();
    let g = runtime.constant_from(g_tensor).unwrap();
    let (e_r2r, e_r2rn, e_dht, e_dhtn, e_vjp_r2rn, e_vjp_dhtn) = runtime
        .with_eager_session(&mut engine, |s| {
            let y_r2r = s.r2r_with(&x, &r2r_opts)?;
            let y_r2rn = s.r2rn_with(&x, &r2rn_opts)?;
            let y_dht = s.dht_with(&x, &dht_opts)?;
            let y_dhtn = s.dhtn_with(&x, &dhtn_opts)?;

            let vjp_r2rn = s.vjp(&y_r2rn, &x, &g)?;
            let vjp_dhtn = s.vjp(&y_dhtn, &x, &g)?;
            Ok::<_, tenferro_ad::Error>((y_r2r, y_r2rn, y_dht, y_dhtn, vjp_r2rn, vjp_dhtn))
        })
        .unwrap();

    assert_eq!(
        e_r2r.value().unwrap().as_slice::<f64>().unwrap(),
        c_r2r.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        e_r2rn.value().unwrap().as_slice::<f64>().unwrap(),
        c_r2rn.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        e_dht.value().unwrap().as_slice::<f64>().unwrap(),
        c_dht.as_slice::<f64>().unwrap()
    );
    assert_eq!(
        e_dhtn.value().unwrap().as_slice::<f64>().unwrap(),
        c_dhtn.as_slice::<f64>().unwrap()
    );
    let e_vjp_r2rn_vals: Vec<Complex64> = e_vjp_r2rn
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    let e_vjp_dhtn_vals: Vec<Complex64> = e_vjp_dhtn
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    assert_close(
        &e_vjp_r2rn_vals,
        &values(&tr_vjp_r2rn),
        ADJOINT_IDENTITY_TOL,
        "eager vs traced r2rn vjp",
    );
    assert_close(
        &e_vjp_dhtn_vals,
        &values(&tr_vjp_dhtn),
        ADJOINT_IDENTITY_TOL,
        "eager vs traced dhtn vjp",
    );
}
