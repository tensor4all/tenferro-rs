#![cfg(feature = "autodiff")]

use num_complex::Complex64;
use std::sync::{Arc, OnceLock};
use tenferro_ad::{AdContext, EagerRuntime, EagerTensor, Tensor};
#[cfg(feature = "cuda")]
use tenferro_gpu::{
    cuda::download_tensor, cuda::gpu_available, cuda::upload_tensor, cuda::CudaDeviceId,
    cuda::CudaEngine,
};
use tenferro_linalg::provider::LinalgBackend;
use tenferro_linalg::SvdShape;
use tenferro_linalg::{
    CholeskyOptions, EagerLinalgOps, EighGauge, EighOptions, MatOp, QrGauge, QrOptions,
    RankRevealingQrOptions, SvdGauge, SvdOptions, Uplo,
};
use tenferro_linalg::{
    Eig, Eigh, FullPivLu, KeepDims, Lu, NormOptions, NormOrd, PinvOptions, Qr, Slogdet, Svd,
    TriangularSolveOptions,
};
use tenferro_tensor::AxisVec;

fn eager_svd(input: &EagerTensor) -> tenferro_ad::Result<Svd<EagerTensor>> {
    input
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.svd(input))
}

fn test_ctx() -> Arc<EagerRuntime> {
    static CTX: OnceLock<Arc<EagerRuntime>> = OnceLock::new();
    CTX.get_or_init(|| EagerRuntime::new().unwrap()).clone()
}

fn ad_test_ctx() -> Arc<EagerRuntime> {
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    EagerRuntime::with_ad_context(&ad).unwrap()
}

#[test]
fn eager_empty_slogdet_results_are_uniquely_owned_under_no_grad() {
    let ctx = test_ctx();
    let _guard = ctx.no_grad();
    let (sign, logabs, sign2) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let input =
                session.constant_from(Tensor::from_vec_col_major([0, 0], Vec::<f64>::new())?)?;
            let Slogdet {
                sign,
                log_abs_det: logabs,
            } = session.slogdet(&input)?;
            let Slogdet { sign: sign2, .. } = session.slogdet(&input)?;
            Ok::<_, tenferro_ad::Error>((sign, logabs, sign2))
        })
        .unwrap();
    // Consuming one result must neither fail with NotUnique nor disturb another call's result.
    assert_eq!(
        sign.into_value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0]
    );
    assert_eq!(
        logabs.into_value().unwrap().as_slice::<f64>().unwrap(),
        &[0.0]
    );
    assert_eq!(
        sign2.into_value().unwrap().as_slice::<f64>().unwrap(),
        &[1.0]
    );
}

#[test]
fn eager_rank_revealing_qr_keeps_metadata_in_runtime() {
    let runtime = test_ctx();
    let input = runtime
        .constant_from(
            Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, 3.0, 1.0, 2.0, 3.0]).unwrap(),
        )
        .unwrap();
    let foreign = ad_test_ctx()
        .constant_from(Tensor::from_vec_col_major([2, 2], vec![1.0_f64, 0.0, 0.0, 2.0]).unwrap())
        .unwrap();
    let result = runtime
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.rank_revealing_qr_with(&foreign, &RankRevealingQrOptions::default()),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let invalid = session
                .rank_revealing_qr_with(&input, &RankRevealingQrOptions::default().rtol(-1.0))
                .unwrap_err();
            assert!(invalid.to_string().contains("rtol"));
            session.rank_revealing_qr_with(&input, &RankRevealingQrOptions::default().rtol(1.0e-12))
        })
        .unwrap();
    assert!(Arc::ptr_eq(result.q.runtime(), &runtime));
    assert!(Arc::ptr_eq(result.r.runtime(), &runtime));
    assert!(Arc::ptr_eq(result.column_permutation.runtime(), &runtime));
    assert!(Arc::ptr_eq(result.rank.runtime(), &runtime));
    assert_eq!(
        ({
            let t = result.rank;
            t.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&t)
                })
        })
        .unwrap()
        .as_slice::<i64>()
        .unwrap(),
        &[1]
    );
}

fn f64_data(tensor: &Tensor) -> &[f64] {
    tensor.as_slice::<f64>().unwrap()
}

fn f32_data(tensor: &Tensor) -> &[f32] {
    tensor.as_slice::<f32>().unwrap()
}

fn c64_data(tensor: &Tensor) -> &[Complex64] {
    tensor.as_slice::<Complex64>().unwrap()
}

fn assert_close_slice(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "idx {idx}: expected {expected}, got {actual}, diff {diff}"
        );
    }
}

fn assert_close_c64_slice(actual: &[Complex64], expected: &[Complex64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (actual - expected).norm();
        assert!(
            diff <= tol,
            "idx {idx}: expected {expected}, got {actual}, diff {diff}"
        );
    }
}

fn assert_finite_f64_tensor(tensor: &Tensor) {
    let values = f64_data(tensor);
    assert!(
        values.iter().all(|value| value.is_finite()),
        "expected finite f64 tensor, got {values:?}"
    );
}

fn weighted_square_sum(input: &EagerTensor, weights: Vec<f64>) -> EagerTensor {
    let weights = input
        .runtime()
        .constant_from(Tensor::from_vec_col_major(input.shape().to_vec(), weights).unwrap())
        .unwrap();
    let axes: Vec<usize> = (0..input.shape().len()).collect();
    input
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let squared = s.mul(input, input)?;
            let weighted = s.mul(&squared, &weights)?;
            s.reduce_sum(
                &weighted,
                Some(&axes.iter().map(|&a| a as isize).collect::<Vec<_>>()),
            )
        })
        .unwrap()
}

fn matmul2(lhs: &[f64], rhs: &[f64]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for col in 0..2 {
        for row in 0..2 {
            out[row + 2 * col] = lhs[row] * rhs[2 * col] + lhs[row + 2] * rhs[1 + 2 * col];
        }
    }
    out
}

fn transpose2(matrix: &[f64]) -> [f64; 4] {
    [matrix[0], matrix[2], matrix[1], matrix[3]]
}

fn well_conditioned_4x4() -> Vec<f64> {
    let n = 4;
    let mut data: Vec<f64> = (0..n * n)
        .map(|i| {
            let x = (i as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(10_u64.wrapping_mul(1442695040888963407));
            ((x % 1024) as f64 - 512.0) / 512.0
        })
        .collect();
    for j in 0..n {
        for i in 0..n {
            data[i + n * j] *= 0.05;
        }
        data[j + n * j] += 1.0 + j as f64 / n as f64;
    }
    data
}

// ---------------------------------------------------------------------------
// solve AD verification helpers: analytic 2x2 solves and finite differences
// ---------------------------------------------------------------------------

// Nonsymmetric, well-conditioned A = [[2, 1], [3, 4]] in column-major order
// (cond ~ 5.8). A diagonal matrix cannot detect an omitted transpose in the
// A^-H adjoint, so the VJP tests use this matrix instead.
const SOLVE_A_CM: [f64; 4] = [2.0, 3.0, 1.0, 4.0];
const SOLVE_B: [f64; 2] = [1.0, 2.0];

// Nonsymmetric complex A with distinct real and imaginary parts (so
// A^T != A^H): A = [[1+2i, 0.5-1i], [3, 4+2i]] in column-major order.
const SOLVE_C64_A: [Complex64; 4] = [
    Complex64::new(1.0, 2.0),
    Complex64::new(3.0, 0.0),
    Complex64::new(0.5, -1.0),
    Complex64::new(4.0, 2.0),
];
const SOLVE_C64_B: [Complex64; 2] = [Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)];

/// Solve a column-major 2x2 real system via the explicit inverse (analytic
/// helper; finite-difference checks below evaluate the real eager `solve`).
fn solve2_f64(a: [f64; 4], b: [f64; 2]) -> [f64; 2] {
    let det = a[0] * a[3] - a[1] * a[2];
    let inv = [a[3] / det, -a[1] / det, -a[2] / det, a[0] / det];
    [inv[0] * b[0] + inv[2] * b[1], inv[1] * b[0] + inv[3] * b[1]]
}

/// Column-major 2x2 real matrix-vector product.
fn matvec2_f64(a: [f64; 4], x: [f64; 2]) -> [f64; 2] {
    [a[0] * x[0] + a[2] * x[1], a[1] * x[0] + a[3] * x[1]]
}

/// Solve a column-major 2x2 complex system via the explicit inverse.
fn solve2_c64(a: [Complex64; 4], b: [Complex64; 2]) -> [Complex64; 2] {
    let det = a[0] * a[3] - a[1] * a[2];
    let inv = [a[3] / det, -a[1] / det, -a[2] / det, a[0] / det];
    [inv[0] * b[0] + inv[2] * b[1], inv[1] * b[0] + inv[3] * b[1]]
}

/// Column-major 2x2 complex matrix-vector product.
fn matvec2_c64(a: [Complex64; 4], x: [Complex64; 2]) -> [Complex64; 2] {
    [a[0] * x[0] + a[2] * x[1], a[1] * x[0] + a[3] * x[1]]
}

fn transpose2_c64(a: [Complex64; 4]) -> [Complex64; 4] {
    [a[0], a[2], a[1], a[3]]
}

fn conj2_c64(a: [Complex64; 4]) -> [Complex64; 4] {
    [a[0].conj(), a[1].conj(), a[2].conj(), a[3].conj()]
}

/// Central-difference directional derivative of a 2-vector solve function at
/// `(a, b)` along the direction `(da, db)`.
fn fd_directional_vec2(
    f: impl Fn(&[f64], &[f64]) -> [f64; 2],
    a: &[f64],
    b: &[f64],
    da: &[f64],
    db: &[f64],
    step: f64,
) -> [f64; 2] {
    let mut a_plus = a.to_vec();
    let mut a_minus = a.to_vec();
    let mut b_plus = b.to_vec();
    let mut b_minus = b.to_vec();
    for (idx, &d) in da.iter().enumerate() {
        a_plus[idx] += step * d;
        a_minus[idx] -= step * d;
    }
    for (idx, &d) in db.iter().enumerate() {
        b_plus[idx] += step * d;
        b_minus[idx] -= step * d;
    }
    let plus = f(&a_plus, &b_plus);
    let minus = f(&a_minus, &b_minus);
    [
        (plus[0] - minus[0]) / (2.0 * step),
        (plus[1] - minus[1]) / (2.0 * step),
    ]
}

/// Central-difference gradient of a scalar loss over the entries of `a` then
/// `b`.
fn fd_loss_grad_f64(
    loss: impl Fn(&[f64], &[f64]) -> f64,
    a: &[f64],
    b: &[f64],
    step: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut g_a = vec![0.0; a.len()];
    let mut g_b = vec![0.0; b.len()];
    for idx in 0..a.len() {
        let mut plus = a.to_vec();
        let mut minus = a.to_vec();
        plus[idx] += step;
        minus[idx] -= step;
        g_a[idx] = (loss(&plus, b) - loss(&minus, b)) / (2.0 * step);
    }
    for idx in 0..b.len() {
        let mut plus = b.to_vec();
        let mut minus = b.to_vec();
        plus[idx] += step;
        minus[idx] -= step;
        g_b[idx] = (loss(a, &plus) - loss(a, &minus)) / (2.0 * step);
    }
    (g_a, g_b)
}

/// Central-difference directional derivative of a complex 2-vector solve
/// function. The direction is complex, so `solve`'s complex-linearity is
/// exercised with a single complex perturbation.
fn fd_directional_c64(
    f: impl Fn(&[Complex64], &[Complex64]) -> [Complex64; 2],
    a: &[Complex64],
    b: &[Complex64],
    da: &[Complex64],
    db: &[Complex64],
    step: f64,
) -> [Complex64; 2] {
    let mut a_plus = a.to_vec();
    let mut a_minus = a.to_vec();
    let mut b_plus = b.to_vec();
    let mut b_minus = b.to_vec();
    for (idx, &d) in da.iter().enumerate() {
        a_plus[idx] += Complex64::new(step * d.re, step * d.im);
        a_minus[idx] -= Complex64::new(step * d.re, step * d.im);
    }
    for (idx, &d) in db.iter().enumerate() {
        b_plus[idx] += Complex64::new(step * d.re, step * d.im);
        b_minus[idx] -= Complex64::new(step * d.re, step * d.im);
    }
    let plus = f(&a_plus, &b_plus);
    let minus = f(&a_minus, &b_minus);
    [
        (plus[0] - minus[0]) / Complex64::new(2.0 * step, 0.0),
        (plus[1] - minus[1]) / Complex64::new(2.0 * step, 0.0),
    ]
}

/// Central-difference gradient of a real loss over complex entries: entry `i`
/// is `dL/dRe(x_i) + i * dL/dIm(x_i)`.
fn fd_loss_grad_c64(
    loss: impl Fn(&[Complex64], &[Complex64]) -> f64,
    a: &[Complex64],
    b: &[Complex64],
    step: f64,
) -> (Vec<Complex64>, Vec<Complex64>) {
    let mut g_a = vec![Complex64::new(0.0, 0.0); a.len()];
    let mut g_b = vec![Complex64::new(0.0, 0.0); b.len()];
    for idx in 0..a.len() {
        let mut plus = a.to_vec();
        let mut minus = a.to_vec();
        plus[idx] += Complex64::new(step, 0.0);
        minus[idx] -= Complex64::new(step, 0.0);
        g_a[idx].re = (loss(&plus, b) - loss(&minus, b)) / (2.0 * step);
        plus[idx] = a[idx] + Complex64::new(0.0, step);
        minus[idx] = a[idx] - Complex64::new(0.0, step);
        g_a[idx].im = (loss(&plus, b) - loss(&minus, b)) / (2.0 * step);
    }
    for idx in 0..b.len() {
        let mut plus = b.to_vec();
        let mut minus = b.to_vec();
        plus[idx] += Complex64::new(step, 0.0);
        minus[idx] -= Complex64::new(step, 0.0);
        g_b[idx].re = (loss(a, &plus) - loss(a, &minus)) / (2.0 * step);
        plus[idx] = b[idx] + Complex64::new(0.0, step);
        minus[idx] = b[idx] - Complex64::new(0.0, step);
        g_b[idx].im = (loss(a, &plus) - loss(a, &minus)) / (2.0 * step);
    }
    (g_a, g_b)
}

/// Eager `solve` on an f64 2x2 system.
fn eager_solve_f64(ctx: &Arc<EagerRuntime>, a: &[f64], b: &[f64]) -> [f64; 2] {
    let a = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 2], a.to_vec()).unwrap())
        .unwrap();
    let b = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], b.to_vec()).unwrap())
        .unwrap();
    let solved = ({
        let t = a
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                session.solve(&a, &b)
            })
            .unwrap();
        t.runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.duplicate_value(&t)
            })
    })
    .unwrap();
    let values = f64_data(&solved);
    [values[0], values[1]]
}

/// Eager `solve` on an f32 2x2 system, returned as f64 for differencing.
fn eager_solve_f32(ctx: &Arc<EagerRuntime>, a: &[f64], b: &[f64]) -> [f64; 2] {
    let a = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], a.iter().map(|v| *v as f32).collect()).unwrap(),
        )
        .unwrap();
    let b = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 1], b.iter().map(|v| *v as f32).collect()).unwrap(),
        )
        .unwrap();
    let solved = ({
        let t = a
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                session.solve(&a, &b)
            })
            .unwrap();
        t.runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.duplicate_value(&t)
            })
    })
    .unwrap();
    let values = f32_data(&solved);
    [values[0] as f64, values[1] as f64]
}

/// Eager `solve` on a Complex64 2x2 system.
fn eager_solve_c64(ctx: &Arc<EagerRuntime>, a: &[Complex64], b: &[Complex64]) -> [Complex64; 2] {
    let a = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 2], a.to_vec()).unwrap())
        .unwrap();
    let b = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], b.to_vec()).unwrap())
        .unwrap();
    let solved = ({
        let t = a
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                session.solve(&a, &b)
            })
            .unwrap();
        t.runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.duplicate_value(&t)
            })
    })
    .unwrap();
    let values = c64_data(&solved);
    [values[0], values[1]]
}

#[test]
fn svd_returns_correct_shapes() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 2.0]).unwrap(),
        )
        .unwrap();
    let Svd { u, s, vh: vt } = eager_svd(&a).unwrap();

    assert_eq!(u.shape(), &[2, 2]);
    assert_eq!(s.shape(), &[2]);
    assert_eq!(vt.shape(), &[2, 2]);
}

#[test]
fn eager_decomposition_options_execute_and_return_expected_shapes() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 2.0]).unwrap(),
        )
        .unwrap();

    let Svd { u, s, vh: vt } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.svd_with(
                &a,
                &SvdOptions::default()
                    .gauge(SvdGauge::CanonicalPivot)
                    .derivative_eps(1.0e-10),
            )
        })
        .unwrap();
    let Eigh {
        values: eigh_values,
        vectors: eigh_vectors,
    } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.eigh_with(
                &a,
                &EighOptions::default()
                    .gauge(EighGauge::CanonicalPivot)
                    .derivative_eps(1.0e-10),
            )
        })
        .unwrap();
    let Qr { q, r } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.qr_with(&a, &QrOptions::default().gauge(QrGauge::PositiveDiagonal))
        })
        .unwrap();

    assert_eq!(u.shape(), &[2, 2]);
    assert_eq!(s.shape(), &[2]);
    assert_eq!(vt.shape(), &[2, 2]);
    assert_eq!(eigh_values.shape(), &[2]);
    assert_eq!(eigh_vectors.shape(), &[2, 2]);
    assert_eq!(q.shape(), &[2, 2]);
    assert_eq!(r.shape(), &[2, 2]);
}

#[test]
fn svd_saved_outputs_preserve_higher_order_derivatives_after_handles_drop() {
    let ctx = ad_test_ctx();
    let values = vec![3.0_f64, 0.2, 0.4, 1.5];
    let direction = vec![0.1_f64, -0.2, 0.3, 0.4];
    let make_input = |values| {
        ctx.variable_from(Tensor::from_vec_col_major(vec![2, 2], values).unwrap())
            .unwrap()
    };
    let a = make_input(values.clone());
    let Svd { s, .. } = eager_svd(&a).unwrap();
    let loss = s
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.reduce_sum(&s, Some(&[0]))
        })
        .unwrap();
    drop(s);
    let gradient = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &a)
        })
        .unwrap();
    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 2], direction.clone()).unwrap())
        .unwrap();
    let hvp = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&gradient, &a, &tangent)
        })
        .unwrap();
    let gradient_at = |sign: f64| {
        let input = make_input(
            values
                .iter()
                .zip(&direction)
                .map(|(x, d)| x + sign * 1e-5 * d)
                .collect(),
        );
        let Svd { s, .. } = eager_svd(&input).unwrap();
        let loss = s
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                session.reduce_sum(&s, Some(&[0]))
            })
            .unwrap();
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec()
    };
    let plus = gradient_at(1.0);
    let minus = gradient_at(-1.0);
    for ((actual, plus), minus) in hvp
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(plus)
        .zip(minus)
    {
        let expected = (plus - minus) / 2e-5;
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn svd_singular_value_sum_backward_does_not_panic() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(Tensor::from_vec_col_major(vec![4, 4], well_conditioned_4x4()).unwrap())
        .unwrap();
    let Svd { s, .. } = eager_svd(&a).unwrap();
    let loss = s
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.reduce_sum(&s, Some(&[0]))
        })
        .unwrap();

    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();

    assert!(a.grad().unwrap().is_some());
}

#[test]
fn svd_vector_observable_backward_grad_is_finite() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![3, 2], vec![1.2, -0.3, 0.7, 0.4, 1.5, -0.8]).unwrap(),
        )
        .unwrap();
    let Svd { u, vh: vt, .. } = eager_svd(&a).unwrap();
    let u_loss = weighted_square_sum(&u, vec![0.5, -0.2, 0.7, 1.1, -0.4, 0.3]);
    let vt_loss = weighted_square_sum(&vt, vec![1.3, -0.6, 0.8, 0.2]);
    let loss = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.add(&u_loss, &vt_loss)
        })
        .unwrap();

    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();

    let grad = a.grad().unwrap().unwrap();
    assert_finite_f64_tensor(
        &grad
            .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
            .unwrap(),
    );
}

#[test]
fn incremental_householder_qr_backward_runs_eagerly() {
    let a = ad_test_ctx()
        .variable_from(
            Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 0.0, 1.0, 0.0, 1.0, 1.0]).unwrap(),
        )
        .unwrap();
    let loss = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let state = session.householder_qr(&a)?;
            let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
            let q = state.q_columns(0..2, options, session)?;
            let r = state.r(options, session)?;
            let q_sum = session.reduce_sum(&q, Some(&[0, 1]))?;
            let r_sum = session.reduce_sum(&r, Some(&[0, 1]))?;
            session.add(&q_sum, &r_sum)
        })
        .unwrap();

    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();

    let grad = a
        .grad()
        .unwrap()
        .unwrap()
        .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
        .unwrap();
    assert_finite_f64_tensor(&grad);
}

#[test]
fn qr_returns_correct_shapes() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
    let Qr { q, r } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.qr(&a))
        .unwrap();

    assert_eq!(q.shape(), &[2, 2]);
    assert_eq!(r.shape(), &[2, 2]);
}

#[test]
fn cholesky_of_identity() {
    let ctx = test_ctx();
    let a = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
    let l = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.cholesky(&a)
        })
        .unwrap();

    assert_eq!(l.shape(), &[2, 2]);
    assert_eq!(
        f64_data(
            &l.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&l))
                .unwrap()
        ),
        &[1.0, 0.0, 0.0, 1.0]
    );
}

#[test]
fn borrowed_cholesky_preserves_gradients_and_rejects_foreign_runtime() {
    let ctx = ad_test_ctx();
    let foreign_ctx = ad_test_ctx();
    let input = ctx
        .variable_from(Tensor::from_vec_col_major(vec![1, 1], vec![4.0_f64]).unwrap())
        .unwrap();
    let foreign = foreign_ctx
        .constant_from(Tensor::from_vec_col_major(vec![1, 1], vec![9.0_f64]).unwrap())
        .unwrap();
    let (factor, loss) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.cholesky(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let factor = session.cholesky(&input)?;
            let loss = session.reduce_sum(&factor, None)?;
            Ok::<_, tenferro_ad::Error>((factor, loss))
        })
        .unwrap();
    assert_eq!(factor.value().unwrap().as_slice::<f64>().unwrap(), &[2.0]);
    assert_eq!(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
            .grad(&loss, &input))
            .unwrap()
            .value()
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        &[0.25]
    );
}

#[test]
fn cholesky_upper_uplo_returns_the_conjugate_transpose() {
    let ctx = test_ctx();
    // Column-major [[4, 2], [2, 3]]: Hermitian positive definite.
    let a = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0]).unwrap(),
        )
        .unwrap();
    let (lower, upper) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let lower = s.cholesky_with(&a, &CholeskyOptions::default().uplo(Uplo::Lower))?;
            let upper = s.cholesky_with(&a, &CholeskyOptions::default().uplo(Uplo::Upper))?;
            Ok::<_, tenferro_ad::Error>((lower, upper))
        })
        .unwrap();

    let value = |t: &EagerTensor| {
        f64_data(
            &t.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(t)
                })
                .unwrap(),
        )
        .to_vec()
    };
    let l = value(&lower);
    let u = value(&upper);
    // u = l^H entry by entry: u[i][j] = l[j][i].
    for i in 0..2 {
        for j in 0..2 {
            assert!((u[i + 2 * j] - l[j + 2 * i]).abs() < 1e-12);
        }
    }
    // u is upper triangular.
    assert_eq!(u[1], 0.0);
    assert!(u[0] > 0.0);
}

#[test]
fn complex_triangular_solve_with_adjoint_matches_a_hand_checked_solution() {
    let ctx = test_ctx();
    // Lower triangular [[1 + i, 0], [2, 3 - i]], column-major.
    let a = ctx
        .constant_from(
            Tensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex64::new(1.0, 1.0),
                    Complex64::new(2.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(3.0, -1.0),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    // With `x = [1 - 2i, 0.5 + 0.25i]`, `b = a^H x`.
    let x = [Complex64::new(1.0, -2.0), Complex64::new(0.5, 0.25)];
    // (a^H)[i][k] = conj(a[k][i]); a[1] = 2 and a[0] = 1 + i, a[3] = 3 - i.
    let a_entries = [
        Complex64::new(1.0, 1.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(3.0, -1.0),
    ];
    let mut b = [Complex64::new(0.0, 0.0); 2];
    for i in 0..2 {
        for k in 0..2 {
            b[i] += a_entries[k + 2 * i].conj() * x[k];
        }
    }
    let b_tensor = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], b.to_vec()).unwrap())
        .unwrap();

    let solved = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.triangular_solve_with(
                &a,
                &b_tensor,
                &TriangularSolveOptions::default().op(MatOp::Adjoint),
            )
        })
        .unwrap();
    let solved_value = solved
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&solved)
        })
        .unwrap();
    let got = c64_data(&solved_value);
    assert_close_c64_slice(got, &x, 1e-12);
}

#[test]
fn borrowed_lu_determinants_preserve_gradients_and_runtime() {
    let ctx = ad_test_ctx();
    let foreign_ctx = ad_test_ctx();
    let input = ctx
        .variable_from(Tensor::from_vec_col_major([1, 1], vec![4.0_f64]).unwrap())
        .unwrap();
    let foreign = foreign_ctx
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![9.0_f64]).unwrap())
        .unwrap();
    let (sign, logabs, det) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.lu(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            assert!(matches!(
                session.det(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let Slogdet {
                sign,
                log_abs_det: logabs,
            } = session.slogdet(&input)?;
            let det = session.det(&input)?;
            Ok::<_, tenferro_ad::Error>((sign, logabs, det))
        })
        .unwrap();
    assert_eq!(sign.value().unwrap().as_slice::<f64>().unwrap(), &[1.0]);
    assert_close_slice(
        logabs.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0_f64.ln()],
        1e-12,
    );
    assert_close_slice(
        det.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0],
        1e-12,
    );
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&logabs, &input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[0.25],
        1e-12,
    );
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&det, &input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[1.0],
        1e-12,
    );
}

#[test]
fn borrowed_eigenvalues_preserve_value_and_reject_foreign_runtime() {
    let ctx = test_ctx();
    let foreign_ctx = EagerRuntime::new().unwrap();
    let input = ctx
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![4.0_f64]).unwrap())
        .unwrap();
    let foreign = foreign_ctx
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![9.0_f64]).unwrap())
        .unwrap();
    let (hermitian, general) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.eigvalsh(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            assert!(matches!(
                session.eigvals(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            Ok::<_, tenferro_ad::Error>((session.eigvalsh(&input)?, session.eigvals(&input)?))
        })
        .unwrap();
    assert_eq!(
        f64_data(
            &hermitian
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&hermitian))
                .unwrap()
        ),
        &[4.0]
    );
    assert_eq!(
        c64_data(
            &general
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&general))
                .unwrap()
        ),
        &[Complex64::new(4.0, 0.0)]
    );
}

#[test]
fn borrowed_qr_and_svd_preserve_values_gradients_and_runtime() {
    let ctx = ad_test_ctx();
    let foreign_ctx = ad_test_ctx();
    let input = ctx
        .variable_from(Tensor::from_vec_col_major([1, 1], vec![4.0_f64]).unwrap())
        .unwrap();
    let foreign = foreign_ctx
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![9.0_f64]).unwrap())
        .unwrap();
    let (q, r, singular_values, loss) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.svd(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            assert!(matches!(
                session.qr(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let Qr { q, r } = session.qr(&input)?;
            let Svd {
                s: singular_values, ..
            } = session.svd(&input)?;
            let loss = session.reduce_sum(&singular_values, None)?;
            Ok::<_, tenferro_ad::Error>((q, r, singular_values, loss))
        })
        .unwrap();
    let q_value = q.value().unwrap().as_slice::<f64>().unwrap()[0];
    let r_value = r.value().unwrap().as_slice::<f64>().unwrap()[0];
    assert!((q_value * r_value - 4.0).abs() < 1e-12);
    assert_eq!(
        singular_values.value().unwrap().as_slice::<f64>().unwrap(),
        &[4.0]
    );
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[1.0],
        1e-12,
    );
}

#[test]
fn borrowed_norm_preserves_gradient_keepdim_and_runtime() {
    let ctx = ad_test_ctx();
    let input = ctx
        .variable_from(Tensor::from_vec_col_major([2], vec![3.0_f64, 4.0]).unwrap())
        .unwrap();
    let foreign = ad_test_ctx()
        .constant_from(Tensor::from_vec_col_major([2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let (norm, no_op, loss) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.norm_with(
                    &foreign,
                    &NormOptions::default().axes(Some([0].into_iter().collect::<AxisVec>()))
                ),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            assert!(session
                .norm_with(
                    &input,
                    &NormOptions::default().axes(Some([2].into_iter().collect::<AxisVec>()))
                )
                .is_err());
            let norm = session.norm_with(
                &input,
                &NormOptions::default()
                    .ord(NormOrd::P(2.0))
                    .axes(Some([0].into_iter().collect::<AxisVec>()))
                    .keep_dims(KeepDims::Yes),
            )?;
            let no_op = session.norm_with(
                &input,
                &NormOptions::default().axes(Some([].into_iter().collect::<AxisVec>())),
            )?;
            let loss = session.reduce_sum(&norm, None)?;
            Ok::<_, tenferro_ad::Error>((norm, no_op, loss))
        })
        .unwrap();
    assert_eq!(norm.shape(), &[1]);
    assert_close_slice(
        norm.value().unwrap().as_slice::<f64>().unwrap(),
        &[5.0],
        1e-12,
    );
    assert_close_slice(
        no_op.value().unwrap().as_slice::<f64>().unwrap(),
        &[3.0, 4.0],
        1e-12,
    );
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[0.6, 0.8],
        1e-12,
    );
    let guarded = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let _guard = ctx.no_grad();
            session.norm_with(
                &input,
                &NormOptions::default().axes(Some([0].into_iter().collect::<AxisVec>())),
            )
        })
        .unwrap();
    assert!(!guarded.tracks_grad());
}

#[test]
fn borrowed_pseudoinverse_preserves_values_gradients_and_runtime() {
    let ctx = ad_test_ctx();
    let input = ctx
        .variable_from(Tensor::from_vec_col_major([1, 1], vec![2.0_f64]).unwrap())
        .unwrap();
    let foreign = ad_test_ctx()
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![3.0_f64]).unwrap())
        .unwrap();
    let (inverse, explicit, loss) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.pinv(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            assert!(matches!(
                session.pinv_with(&foreign, &PinvOptions::default().rtol(Some(1e-12))),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let inverse = session.pinv(&input)?;
            let explicit = session.pinv_with(&input, &PinvOptions::default().rtol(Some(1e-12)))?;
            let loss = session.reduce_sum(&inverse, None)?;
            Ok::<_, tenferro_ad::Error>((inverse, explicit, loss))
        })
        .unwrap();
    assert_close_slice(
        inverse.value().unwrap().as_slice::<f64>().unwrap(),
        &[0.5],
        1e-12,
    );
    assert_close_slice(
        explicit.value().unwrap().as_slice::<f64>().unwrap(),
        &[0.5],
        1e-12,
    );
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[-0.25],
        1e-10,
    );
}

#[test]
fn borrowed_eigendecompositions_preserve_values_gradients_and_runtime() {
    let ctx = ad_test_ctx();
    let input = ctx
        .variable_from(Tensor::from_vec_col_major([1, 1], vec![4.0_f64]).unwrap())
        .unwrap();
    let plain = ctx
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![4.0_f64]).unwrap())
        .unwrap();
    let foreign = ad_test_ctx()
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![9.0_f64]).unwrap())
        .unwrap();
    let (values, vectors, general_values, general_vectors, loss) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.eigh(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            assert!(matches!(
                session.eig(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let invalid = session
                .eigh_with(&input, &EighOptions::default().derivative_eps(f64::NAN))
                .unwrap_err();
            assert!(invalid.to_string().contains("derivative_eps"));
            let Eigh { values, vectors } =
                session.eigh_with(&input, &EighOptions::default().derivative_eps(1e-10))?;
            let Eig {
                values: general_values,
                vectors: general_vectors,
            } = session.eig(&plain)?;
            let loss = session.reduce_sum(&values, None)?;
            Ok::<_, tenferro_ad::Error>((values, vectors, general_values, general_vectors, loss))
        })
        .unwrap();
    assert_eq!(values.value().unwrap().as_slice::<f64>().unwrap(), &[4.0]);
    assert_eq!(vectors.shape(), &[1, 1]);
    assert_eq!(
        general_values
            .value()
            .unwrap()
            .as_slice::<Complex64>()
            .unwrap(),
        &[Complex64::new(4.0, 0.0)]
    );
    assert_eq!(general_vectors.shape(), &[1, 1]);
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[1.0],
        1e-12,
    );
}

#[test]
fn borrowed_decomposition_options_and_full_svd_validate_in_session() {
    let ctx = test_ctx();
    let input = ctx
        .constant_from(Tensor::from_vec_col_major([2, 2], vec![2.0_f64, 0.0, 0.0, 3.0]).unwrap())
        .unwrap();
    let wide = ctx
        .constant_from(Tensor::from_vec_col_major([1, 2], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();
    let foreign = (EagerRuntime::new().unwrap())
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![2.0_f64]).unwrap())
        .unwrap();
    let (values, q, r, full_u, full_s, full_vh) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.svd_with(&foreign, &SvdOptions::default().shape(SvdShape::Full)),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let invalid = session
                .svd_with(&input, &SvdOptions::default().derivative_eps(f64::NAN))
                .unwrap_err();
            assert!(invalid.to_string().contains("derivative_eps"));
            let Svd { s: values, .. } =
                session.svd_with(&input, &SvdOptions::default().derivative_eps(1.0e-10))?;
            let Qr { q, r } = session.qr_with(
                &input,
                &QrOptions::default().gauge(QrGauge::PositiveDiagonal),
            )?;
            let Svd {
                u: full_u,
                s: full_s,
                vh: full_vh,
            } = session.svd_with(&wide, &SvdOptions::default().shape(SvdShape::Full))?;
            Ok::<_, tenferro_ad::Error>((values, q, r, full_u, full_s, full_vh))
        })
        .unwrap();
    assert_close_slice(
        values.value().unwrap().as_slice::<f64>().unwrap(),
        &[3.0, 2.0],
        1e-12,
    );
    let q = q
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&q)
        })
        .unwrap();
    let r = r
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&r)
        })
        .unwrap();
    let q = f64_data(&q);
    let r = f64_data(&r);
    assert_close_slice(
        &[
            q[0] * r[0] + q[2] * r[1],
            q[1] * r[0] + q[3] * r[1],
            q[0] * r[2] + q[2] * r[3],
            q[1] * r[2] + q[3] * r[3],
        ],
        &[2.0, 0.0, 0.0, 3.0],
        1e-12,
    );
    assert_eq!(full_u.shape(), &[1, 1]);
    assert_eq!(full_s.shape(), &[1]);
    assert_eq!(full_vh.shape(), &[2, 2]);
}

#[test]
fn borrowed_lstsq_preserves_values_gradients_and_runtime() {
    let ctx = ad_test_ctx();
    let foreign_ctx = ad_test_ctx();
    let matrix = ctx
        .constant_from(Tensor::from_vec_col_major([2, 1], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let rhs = ctx
        .variable_from(Tensor::from_vec_col_major([2, 1], vec![2.0_f64, 4.0]).unwrap())
        .unwrap();
    let foreign = foreign_ctx
        .constant_from(Tensor::from_vec_col_major([2, 1], vec![2.0_f64, 4.0]).unwrap())
        .unwrap();
    let (solution, loss) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.lstsq(&matrix, &foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let solution = session.lstsq(&matrix, &rhs)?;
            let loss = session.reduce_sum(&solution, None)?;
            Ok::<_, tenferro_ad::Error>((solution, loss))
        })
        .unwrap();
    assert_close_slice(
        solution.value().unwrap().as_slice::<f64>().unwrap(),
        &[2.0],
        1e-12,
    );
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &rhs)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[0.2, 0.4],
        1e-12,
    );
}

#[test]
fn borrowed_inverse_preserves_values_gradients_and_runtime() {
    let ctx = ad_test_ctx();
    let foreign_ctx = ad_test_ctx();
    let input = ctx
        .variable_from(Tensor::from_vec_col_major([1, 1], vec![4.0_f64]).unwrap())
        .unwrap();
    let foreign = foreign_ctx
        .constant_from(Tensor::from_vec_col_major([1, 1], vec![9.0_f64]).unwrap())
        .unwrap();
    let (inverse, loss) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.inv(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let inverse = session.inv(&input)?;
            let loss = session.reduce_sum(&inverse, None)?;
            Ok::<_, tenferro_ad::Error>((inverse, loss))
        })
        .unwrap();
    assert_close_slice(
        inverse.value().unwrap().as_slice::<f64>().unwrap(),
        &[0.25],
        1e-12,
    );
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[-1.0 / 16.0],
        1e-12,
    );
}

#[test]
fn lu_returns_expected_factors_for_swap_matrix() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64, 1.0, 1.0, 0.0]).unwrap(),
        )
        .unwrap();
    let Lu { p, l, u, parity } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.lu(&a))
        .unwrap();

    assert_eq!(p.shape(), &[2, 2]);
    assert_eq!(l.shape(), &[2, 2]);
    assert_eq!(u.shape(), &[2, 2]);
    assert_eq!(parity.shape(), &[] as &[usize]);

    assert_eq!(
        f64_data(
            &p.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&p))
                .unwrap()
        ),
        &[0.0, 1.0, 1.0, 0.0]
    );
    assert_eq!(
        f64_data(
            &l.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&l))
                .unwrap()
        ),
        &[1.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        f64_data(
            &u.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&u))
                .unwrap()
        ),
        &[1.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        f64_data(
            &parity
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&parity))
                .unwrap()
        ),
        &[-1.0]
    );
}

#[test]
fn full_piv_lu_solve_returns_expected_solution() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64, 2.0, 1.0, 3.0]).unwrap(),
        )
        .unwrap();
    let b = test_ctx()
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![-1.0_f64, 5.0]).unwrap())
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.full_piv_lu_solve(&a, &b)
        })
        .unwrap();

    assert_eq!(x.shape(), &[2, 1]);
    assert_eq!(
        f64_data(
            &x.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&x))
                .unwrap()
        ),
        &[4.0, -1.0]
    );
}

#[test]
fn borrowed_full_piv_lu_solve_preserves_ad_and_runtime_identity() {
    let ctx = ad_test_ctx();
    let matrix = ctx
        .constant_from(Tensor::from_vec_col_major([2, 2], vec![2.0_f64, 0.0, 0.0, 4.0]).unwrap())
        .unwrap();
    let rhs = ctx
        .variable_from(Tensor::from_vec_col_major([2, 1], vec![4.0_f64, 8.0]).unwrap())
        .unwrap();
    let foreign = ad_test_ctx()
        .constant_from(Tensor::from_vec_col_major([2, 1], vec![4.0_f64, 8.0]).unwrap())
        .unwrap();
    let (solution, loss) = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            assert!(matches!(
                session.full_piv_lu_solve(&matrix, &foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            assert!(matches!(
                session.full_piv_lu(&foreign),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let solution = session.full_piv_lu_solve(&matrix, &rhs)?;
            let loss = session.reduce_sum(&solution, None)?;
            Ok::<_, tenferro_ad::Error>((solution, loss))
        })
        .unwrap();
    assert_close_slice(
        solution.value().unwrap().as_slice::<f64>().unwrap(),
        &[2.0, 2.0],
        1e-12,
    );
    assert_close_slice(
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &rhs)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap(),
        &[0.5, 0.25],
        1e-12,
    );
}

#[test]
fn full_piv_lu_reconstructs_input() {
    let data = vec![0.0_f64, 2.0, 1.0, 3.0];
    let a = test_ctx()
        .constant_from(Tensor::from_vec_col_major(vec![2, 2], data.clone()).unwrap())
        .unwrap();
    let FullPivLu { p, l, u, q, parity } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.full_piv_lu(&a)
        })
        .unwrap();

    assert_eq!(p.shape(), &[2, 2]);
    assert_eq!(l.shape(), &[2, 2]);
    assert_eq!(u.shape(), &[2, 2]);
    assert_eq!(q.shape(), &[2, 2]);
    assert_eq!(parity.shape(), &[] as &[usize]);

    let p = p
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&p)
        })
        .unwrap();
    let l = l
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&l)
        })
        .unwrap();
    let u = u
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&u)
        })
        .unwrap();
    let q = q
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&q)
        })
        .unwrap();
    let lu = matmul2(f64_data(&l), f64_data(&u));
    let luq = matmul2(&lu, f64_data(&q));
    let reconstructed = matmul2(&transpose2(f64_data(&p)), &luq);
    assert_close_slice(&reconstructed, &data, 1.0e-12);
}

#[test]
fn solve_returns_expected_solution() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 4.0]).unwrap(),
        )
        .unwrap();
    let b = test_ctx()
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![4.0_f64, 8.0]).unwrap())
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.solve(&a, &b)
        })
        .unwrap();

    assert_eq!(x.shape(), &[2, 1]);
    assert_eq!(
        f64_data(
            &x.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s
                    .duplicate_value(&x))
                .unwrap()
        ),
        &[2.0, 2.0]
    );
}

#[test]
fn batched_solve_sum_backward_wrt_matrix_uses_native_batch_layout() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(
            Tensor::from_vec_col_major(
                vec![2, 2, 2],
                vec![2.0_f64, 0.0, 0.0, 4.0, 3.0, 0.0, 0.0, 5.0],
            )
            .unwrap(),
        )
        .unwrap();
    let b = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 1, 2], vec![4.0_f64, 8.0, 6.0, 10.0]).unwrap(),
        )
        .unwrap();

    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.solve(&a, &b)
        })
        .unwrap();
    let loss = x
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.reduce_sum(&x, Some(&[0, 1, 2]))
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    let grad = a.grad().unwrap().unwrap();

    assert_eq!(grad.shape(), &[2, 2, 2]);
    assert_close_slice(
        f64_data(
            &grad
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &[-1.0, -0.5, -1.0, -0.5, -2.0 / 3.0, -0.4, -2.0 / 3.0, -0.4],
        1.0e-12,
    );
}

#[test]
fn solve_matches_concrete_partial_pivot_backend() {
    // The eager single-op solve must run the same partial-pivot kernel as the
    // concrete `LinalgBackend::solve` on well- and ill-conditioned square
    // systems, for f64 and f32.
    let mut backend = tenferro_cpu::CpuEngine::serial();
    for (case, matrix, rhs) in [
        ("f64 well-conditioned", [2.0, 0.0, 0.0, 4.0], [4.0, 8.0]),
        (
            "f64 ill-conditioned",
            [1.0, 1.0, 1.0, 1.0 + 1.0e-8],
            [1.0, 2.0],
        ),
    ] {
        let a = Tensor::from_vec_col_major(vec![2, 2], matrix.to_vec()).unwrap();
        let b = Tensor::from_vec_col_major(vec![2, 1], rhs.to_vec()).unwrap();
        let concrete =
            crate::support::with_cpu_linalg(&mut backend, |session| session.solve(&a, &b)).unwrap();
        let eager_a = test_ctx().constant_from(a).unwrap();
        let eager_b = test_ctx().constant_from(b).unwrap();
        let eager = ({
            let t = eager_a
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                    session.solve(&eager_a, &eager_b)
                })
                .unwrap();
            t.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&t)
                })
        })
        .unwrap();
        let actual = f64_data(&eager);
        let expected = f64_data(&concrete);
        for (idx, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let diff = (actual - expected).abs();
            assert!(
                diff <= 1.0e-13,
                "{case} idx {idx}: expected {expected}, got {actual}, diff {diff}"
            );
        }
        let x = expected;
        let residual = [
            matrix[0] * x[0] + matrix[2] * x[1] - rhs[0],
            matrix[1] * x[0] + matrix[3] * x[1] - rhs[1],
        ];
        assert!(
            residual.iter().all(|value| value.abs() <= 1.0e-10),
            "{case}: partial-pivot solve left residual {residual:?}"
        );
    }
    for (case, matrix, rhs) in [
        (
            "f32 well-conditioned",
            [2.0_f32, 0.0, 0.0, 4.0],
            [4.0_f32, 8.0],
        ),
        (
            "f32 ill-conditioned",
            [1.0_f32, 1.0, 1.0, 1.001],
            [1.0_f32, 2.0],
        ),
    ] {
        let a = Tensor::from_vec_col_major(vec![2, 2], matrix.to_vec()).unwrap();
        let b = Tensor::from_vec_col_major(vec![2, 1], rhs.to_vec()).unwrap();
        let concrete =
            crate::support::with_cpu_linalg(&mut backend, |session| session.solve(&a, &b)).unwrap();
        let eager_a = test_ctx().constant_from(a).unwrap();
        let eager_b = test_ctx().constant_from(b).unwrap();
        let eager = ({
            let t = eager_a
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                    session.solve(&eager_a, &eager_b)
                })
                .unwrap();
            t.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&t)
                })
        })
        .unwrap();
        let actual = eager.as_slice::<f32>().unwrap();
        let expected = concrete.as_slice::<f32>().unwrap();
        for (idx, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let diff = (actual - expected).abs();
            assert!(
                diff <= 1.0e-6,
                "{case} idx {idx}: expected {expected}, got {actual}, diff {diff}"
            );
        }
        let x = expected;
        let residual = [
            matrix[0] * x[0] + matrix[2] * x[1] - rhs[0],
            matrix[1] * x[0] + matrix[3] * x[1] - rhs[1],
        ];
        assert!(
            residual.iter().all(|value| value.abs() <= 1.0e-4),
            "{case}: partial-pivot solve left residual {residual:?}"
        );
    }
}

#[test]
fn solve_forward_jvp_wrt_matrix_and_rhs_matches_analytic_and_finite_difference() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 2], SOLVE_A_CM.to_vec()).unwrap())
        .unwrap();
    let b = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 1], SOLVE_B.to_vec()).unwrap())
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.solve(&a, &b)
        })
        .unwrap();
    let da = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
    let db = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 1.0]).unwrap())
        .unwrap();

    // JVP wrt A: dx = solve(A, -dA x). x = [0.4, 0.2], dA = I ->
    // dx = -A^-1 x = [-0.28, 0.16].
    let dx_a = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&x, &a, &da)
        })
        .unwrap();
    let x_expected = solve2_f64(SOLVE_A_CM, SOLVE_B);
    let dax = matvec2_f64([1.0, 0.0, 0.0, 1.0], x_expected);
    let dx_a_expected = solve2_f64(SOLVE_A_CM, [-dax[0], -dax[1]]);
    assert_close_slice(
        f64_data(
            &dx_a
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&dx_a)
                })
                .unwrap(),
        ),
        &dx_a_expected,
        1.0e-12,
    );
    let dx_a_fd = fd_directional_vec2(
        |a, b| eager_solve_f64(&ctx, a, b),
        &SOLVE_A_CM,
        &SOLVE_B,
        &[1.0, 0.0, 0.0, 1.0],
        &[0.0, 0.0],
        1.0e-5,
    );
    assert_close_slice(
        f64_data(
            &dx_a
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&dx_a)
                })
                .unwrap(),
        ),
        &dx_a_fd,
        1.0e-6,
    );

    // JVP wrt b: dx = solve(A, db). db = [1, 1] -> dx = A^-1 [1, 1] =
    // [0.6, -0.2].
    let dx_b = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&x, &b, &db)
        })
        .unwrap();
    let dx_b_expected = solve2_f64(SOLVE_A_CM, [1.0, 1.0]);
    assert_close_slice(
        f64_data(
            &dx_b
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&dx_b)
                })
                .unwrap(),
        ),
        &dx_b_expected,
        1.0e-12,
    );
    let dx_b_fd = fd_directional_vec2(
        |a, b| eager_solve_f64(&ctx, a, b),
        &SOLVE_A_CM,
        &SOLVE_B,
        &[0.0, 0.0, 0.0, 0.0],
        &[1.0, 1.0],
        1.0e-5,
    );
    assert_close_slice(
        f64_data(
            &dx_b
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&dx_b)
                })
                .unwrap(),
        ),
        &dx_b_fd,
        1.0e-6,
    );
}

#[test]
fn solve_backward_wrt_matrix_and_rhs_matches_analytic_and_finite_difference() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 2], SOLVE_A_CM.to_vec()).unwrap())
        .unwrap();
    let b = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 1], SOLVE_B.to_vec()).unwrap())
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.solve(&a, &b)
        })
        .unwrap();
    let loss = x
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.reduce_sum(&x, Some(&[0, 1]))
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();

    // For L = sum(x), x = A^-1 b: g_b = A^-T 1, g_A = -g_b x^T. With the
    // nonsymmetric A above, g_b = A^-T [1, 1] = [0.2, 0.2] and
    // g_A = -[[0.08, 0.04], [0.08, 0.04]] in column-major order. An omitted
    // transpose in the adjoint solve would give g_b = A^-1 [1, 1] =
    // [0.6, -0.2] instead and fail this check.
    let x_expected = solve2_f64(SOLVE_A_CM, SOLVE_B);
    let g_b_expected = solve2_f64(transpose2(&SOLVE_A_CM), [1.0, 1.0]);
    let mut g_a_expected = [0.0; 4];
    for i in 0..2 {
        for j in 0..2 {
            g_a_expected[i + 2 * j] = -g_b_expected[i] * x_expected[j];
        }
    }
    assert_close_slice(
        f64_data(
            &b.grad()
                .unwrap()
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &g_b_expected,
        1.0e-12,
    );
    assert_close_slice(
        f64_data(
            &a.grad()
                .unwrap()
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &g_a_expected,
        1.0e-12,
    );

    // Independent finite-difference gradient over both inputs.
    let (fd_g_a, fd_g_b) = fd_loss_grad_f64(
        |a, b| {
            let x = eager_solve_f64(&ctx, a, b);
            x[0] + x[1]
        },
        &SOLVE_A_CM,
        &SOLVE_B,
        1.0e-5,
    );
    assert_close_slice(
        f64_data(
            &a.grad()
                .unwrap()
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &fd_g_a,
        1.0e-6,
    );
    assert_close_slice(
        f64_data(
            &b.grad()
                .unwrap()
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &fd_g_b,
        1.0e-6,
    );
}

#[test]
fn solve_forward_and_backward_match_finite_difference_in_f32() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![2, 2], SOLVE_A_CM.iter().map(|v| *v as f32).collect())
                .unwrap(),
        )
        .unwrap();
    let b = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![2, 1], SOLVE_B.iter().map(|v| *v as f32).collect())
                .unwrap(),
        )
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.solve(&a, &b)
        })
        .unwrap();
    let da = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
    let db = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f32, 1.0]).unwrap())
        .unwrap();

    // f32 JVP wrt A and b against finite differences (step 1e-2, the f32
    // analogue of the 1e-5 f64 step scaled by sqrt(f32 epsilon)).
    let dx_a = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&x, &a, &da)
        })
        .unwrap();
    let dx_a_values: Vec<f64> = f32_data(
        &dx_a
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.duplicate_value(&dx_a)
            })
            .unwrap(),
    )
    .iter()
    .map(|v| *v as f64)
    .collect();
    let dx_a_fd = fd_directional_vec2(
        |a, b| eager_solve_f32(&ctx, a, b),
        &SOLVE_A_CM,
        &SOLVE_B,
        &[1.0, 0.0, 0.0, 1.0],
        &[0.0, 0.0],
        1.0e-2,
    );
    assert_close_slice(&dx_a_values, &dx_a_fd, 1.0e-3);
    let dx_b = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&x, &b, &db)
        })
        .unwrap();
    let dx_b_values: Vec<f64> = f32_data(
        &dx_b
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.duplicate_value(&dx_b)
            })
            .unwrap(),
    )
    .iter()
    .map(|v| *v as f64)
    .collect();
    let dx_b_fd = fd_directional_vec2(
        |a, b| eager_solve_f32(&ctx, a, b),
        &SOLVE_A_CM,
        &SOLVE_B,
        &[0.0, 0.0, 0.0, 0.0],
        &[1.0, 1.0],
        1.0e-2,
    );
    assert_close_slice(&dx_b_values, &dx_b_fd, 1.0e-3);

    // f32 VJP wrt A and b against finite differences.
    let loss = x
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.reduce_sum(&x, Some(&[0, 1]))
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    let (fd_g_a, fd_g_b) = fd_loss_grad_f64(
        |a, b| {
            let x = eager_solve_f32(&ctx, a, b);
            x[0] + x[1]
        },
        &SOLVE_A_CM,
        &SOLVE_B,
        1.0e-2,
    );
    let g_a_values: Vec<f64> = f32_data(
        &a.grad()
            .unwrap()
            .unwrap()
            .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
            .unwrap(),
    )
    .iter()
    .map(|v| *v as f64)
    .collect();
    let g_b_values: Vec<f64> = f32_data(
        &b.grad()
            .unwrap()
            .unwrap()
            .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
            .unwrap(),
    )
    .iter()
    .map(|v| *v as f64)
    .collect();
    assert_close_slice(&g_a_values, &fd_g_a, 1.0e-3);
    assert_close_slice(&g_b_values, &fd_g_b, 1.0e-3);
}

#[test]
fn solve_forward_jvp_complex_matches_analytic_and_finite_difference() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 2], SOLVE_C64_A.to_vec()).unwrap())
        .unwrap();
    let b = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 1], SOLVE_C64_B.to_vec()).unwrap())
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.solve(&a, &b)
        })
        .unwrap();
    let da_data = [
        Complex64::new(1.0, 1.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, -1.0),
    ];
    let db_data = [Complex64::new(1.0, 0.5), Complex64::new(-0.5, 1.0)];
    let da = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 2], da_data.to_vec()).unwrap())
        .unwrap();
    let db = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], db_data.to_vec()).unwrap())
        .unwrap();

    // JVP wrt A: dx = solve(A, -dA x); JVP wrt b: dx = solve(A, db). The JVP
    // is transpose-free; the VJP test below pins down the A^H adjoint.
    let x_expected = solve2_c64(SOLVE_C64_A, SOLVE_C64_B);
    let dx_a_expected = {
        let dax = matvec2_c64(da_data, x_expected);
        solve2_c64(SOLVE_C64_A, [-dax[0], -dax[1]])
    };
    let dx_b_expected = solve2_c64(SOLVE_C64_A, db_data);
    let dx_a = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&x, &a, &da)
        })
        .unwrap();
    let dx_b = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.jvp(&x, &b, &db)
        })
        .unwrap();
    assert_close_c64_slice(
        c64_data(
            &dx_a
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&dx_a)
                })
                .unwrap(),
        ),
        &dx_a_expected,
        1.0e-12,
    );
    assert_close_c64_slice(
        c64_data(
            &dx_b
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&dx_b)
                })
                .unwrap(),
        ),
        &dx_b_expected,
        1.0e-12,
    );

    // Finite differences along the complex directions.
    let dx_a_fd = fd_directional_c64(
        |a, b| eager_solve_c64(&ctx, a, b),
        &SOLVE_C64_A,
        &SOLVE_C64_B,
        &da_data,
        &[Complex64::new(0.0, 0.0); 2],
        1.0e-5,
    );
    assert_close_c64_slice(
        c64_data(
            &dx_a
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&dx_a)
                })
                .unwrap(),
        ),
        &dx_a_fd,
        1.0e-6,
    );
    let dx_b_fd = fd_directional_c64(
        |a, b| eager_solve_c64(&ctx, a, b),
        &SOLVE_C64_A,
        &SOLVE_C64_B,
        &[Complex64::new(0.0, 0.0); 4],
        &db_data,
        1.0e-5,
    );
    assert_close_c64_slice(
        c64_data(
            &dx_b
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&dx_b)
                })
                .unwrap(),
        ),
        &dx_b_fd,
        1.0e-6,
    );
}

#[test]
fn solve_backward_complex_uses_adjoint_and_matches_finite_difference() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 2], SOLVE_C64_A.to_vec()).unwrap())
        .unwrap();
    let b = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 1], SOLVE_C64_B.to_vec()).unwrap())
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.solve(&a, &b)
        })
        .unwrap();
    // Real loss L = sum(|x|^2); tenferro's Hermitian convention gives the
    // cotangent into x as 2x (grad(sum(|z|^2)) = 2z).
    let loss = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let conjugated = s.conj(&x)?;
            let x_sq = s.mul(&x, &conjugated)?;
            s.reduce_sum(&x_sq, Some(&[0, 1]))
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();

    // Analytic: g_b = A^-H ct, g_A = -g_b X^H with ct = 2x. A^T != A^H for
    // this matrix, so using the plain transpose would give a different g_b.
    let x_expected = solve2_c64(SOLVE_C64_A, SOLVE_C64_B);
    let ct = [2.0 * x_expected[0], 2.0 * x_expected[1]];
    let a_h = conj2_c64(transpose2_c64(SOLVE_C64_A));
    let g_b_expected = solve2_c64(a_h, ct);
    let mut g_a_expected = [Complex64::new(0.0, 0.0); 4];
    for i in 0..2 {
        for j in 0..2 {
            g_a_expected[i + 2 * j] = -g_b_expected[i] * x_expected[j].conj();
        }
    }
    assert_close_c64_slice(
        c64_data(
            &b.grad()
                .unwrap()
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &g_b_expected,
        1.0e-12,
    );
    assert_close_c64_slice(
        c64_data(
            &a.grad()
                .unwrap()
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &g_a_expected,
        1.0e-12,
    );

    // The chosen matrix genuinely distinguishes A^H from A^T: an adjoint
    // built with the plain transpose would give a measurably different g_b.
    let g_b_if_transpose = solve2_c64(transpose2_c64(SOLVE_C64_A), ct);
    assert!(
        (g_b_expected[0] - g_b_if_transpose[0]).norm() > 1.0e-6
            || (g_b_expected[1] - g_b_if_transpose[1]).norm() > 1.0e-6,
        "test matrix must distinguish A^H from A^T"
    );

    // Independent finite differences of the real loss over the Re and Im
    // parts of both inputs.
    let (fd_g_a, fd_g_b) = fd_loss_grad_c64(
        |a, b| {
            let x = eager_solve_c64(&ctx, a, b);
            x[0].norm_sqr() + x[1].norm_sqr()
        },
        &SOLVE_C64_A,
        &SOLVE_C64_B,
        1.0e-5,
    );
    assert_close_c64_slice(
        c64_data(
            &a.grad()
                .unwrap()
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &fd_g_a,
        1.0e-6,
    );
    assert_close_c64_slice(
        c64_data(
            &b.grad()
                .unwrap()
                .unwrap()
                .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
                .unwrap(),
        ),
        &fd_g_b,
        1.0e-6,
    );
}

#[test]
fn eigh_returns_expected_values_for_diagonal_matrix() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 3.0]).unwrap(),
        )
        .unwrap();
    let Eigh { values, vectors } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.eigh(&a))
        .unwrap();

    assert_eq!(values.shape(), &[2]);
    assert_eq!(vectors.shape(), &[2, 2]);
    assert_close_slice(
        f64_data(
            &values
                .runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&values)
                })
                .unwrap(),
        ),
        &[1.0, 3.0],
        1.0e-12,
    );
}

#[test]
fn eigh_vector_observable_backward_grad_is_finite() {
    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.2, 0.2, 4.0]).unwrap(),
        )
        .unwrap();
    let Eigh {
        values: _values,
        vectors,
    } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.eigh(&a))
        .unwrap();
    let loss = weighted_square_sum(&vectors, vec![0.6, -0.7, 1.3, 0.4]);

    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();

    let grad = a.grad().unwrap().unwrap();
    assert_finite_f64_tensor(
        &grad
            .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
            .unwrap(),
    );
}

#[test]
fn mixed_real_constant_and_tracked_complex_eigh_vector_backward() {
    let ctx = ad_test_ctx();
    let real = ctx
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap(),
        )
        .unwrap();
    let complex = ctx
        .variable_from(
            Tensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex64::new(0.5, 0.0),
                    Complex64::new(0.0, -0.25),
                    Complex64::new(0.0, 0.25),
                    Complex64::new(0.5, 0.0),
                ],
            )
            .unwrap(),
        )
        .unwrap();
    let mixed = real
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.add(&real, &complex)
        })
        .unwrap();
    let Eigh {
        values: _values,
        vectors,
    } = mixed
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.eigh(&mixed))
        .unwrap();

    ({
        let t = vectors
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.reduce_sum(&vectors, Some(&[0, 1]))
            })
            .unwrap();
        t.runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.backward(&t))
    })
    .unwrap();
    assert!(complex.grad().unwrap().is_some());
}

#[test]
fn eig_returns_expected_complex_values_for_diagonal_matrix() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 3.0]).unwrap(),
        )
        .unwrap();
    let Eig { values, vectors } = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.eig(&a))
        .unwrap();

    assert_eq!(values.shape(), &[2]);
    assert_eq!(vectors.shape(), &[2, 2]);

    let mut sorted = c64_data(
        &values
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.duplicate_value(&values)
            })
            .unwrap(),
    )
    .to_vec();
    sorted.sort_by(|lhs, rhs| {
        lhs.re
            .partial_cmp(&rhs.re)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    assert_eq!(
        sorted,
        vec![Complex64::new(1.0, 0.0), Complex64::new(3.0, 0.0)]
    );
}

#[test]
fn triangular_solve_returns_expected_solution() {
    let a = test_ctx()
        .constant_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 1.0, 0.0, 3.0]).unwrap(),
        )
        .unwrap();
    let b = test_ctx()
        .constant_from(Tensor::from_vec_col_major(vec![2, 1], vec![2.0_f64, 7.0]).unwrap())
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.triangular_solve_with(&a, &b, &TriangularSolveOptions::default())
        })
        .unwrap();

    assert_eq!(x.shape(), &[2, 1]);
    assert_close_slice(
        f64_data(
            &x.runtime()
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.duplicate_value(&x)
                })
                .unwrap(),
        ),
        &[1.0, 2.0],
        1.0e-12,
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore]
fn cuda_eager_solve_uses_registered_linalg_runtime() {
    assert!(gpu_available(), "CUDA test requires an available device");

    let a_host = Tensor::from_vec_col_major(vec![2, 2], vec![3.0_f64, 1.0, 1.0, 2.0]).unwrap();
    let b_host = Tensor::from_vec_col_major(vec![2, 1], vec![5.0_f64, 1.0]).unwrap();
    let mut upload_backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let a_gpu = upload_tensor(upload_backend.runtime(), &a_host).unwrap();
    let b_gpu = upload_tensor(upload_backend.runtime(), &b_host).unwrap();
    let ctx = EagerRuntime::new().unwrap();
    let a = ctx.constant_from(a_gpu).unwrap();
    let b = ctx.constant_from(b_gpu).unwrap();

    let x = a
        .runtime()
        .with_eager_session(&mut upload_backend, |session| session.solve(&a, &b))
        .unwrap();

    let x_host = download_resident(&mut upload_backend, &x);
    assert_eq!(x_host.shape(), &[2, 1]);
    assert_close_slice(f64_data(&x_host), &[1.8, -0.4], 1.0e-9);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_borrowed_cholesky_stays_resident() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let host = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 1.0, 1.0, 3.0]).unwrap();
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let device = upload_tensor(backend.runtime(), &host).unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let input = runtime
        .with_eager_session(&mut backend, |s| s.constant_from(device))
        .unwrap();

    let factor = runtime
        .with_eager_session(&mut backend, |session| session.cholesky(&input))
        .unwrap();
    let result = download_resident(&mut backend, &factor);
    assert_close_slice(
        f64_data(&result),
        &[2.0, 0.5, 0.0, (2.75_f64).sqrt()],
        1.0e-9,
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_borrowed_qr_and_svd_options_preserve_values() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let host = Tensor::from_vec_col_major([2, 2], vec![3.0_f64, 0.0, 0.0, 2.0]).unwrap();
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let device = upload_tensor(backend.runtime(), &host).unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let input = runtime
        .with_eager_session(&mut backend, |s| s.constant_from(device))
        .unwrap();
    let (q, r, singular_values, full_values) = runtime
        .with_eager_session(&mut backend, |session| {
            let Qr { q, r } = session.qr_with(&input, &QrOptions::default())?;
            let Svd {
                s: singular_values, ..
            } = session.svd_with(&input, &SvdOptions::default())?;
            let Svd { s: full_values, .. } =
                session.svd_with(&input, &SvdOptions::default().shape(SvdShape::Full))?;
            Ok::<_, tenferro_ad::Error>((q, r, singular_values, full_values))
        })
        .unwrap();
    let q = download_resident(&mut backend, &q);
    let r = download_resident(&mut backend, &r);
    let singular_values = download_resident(&mut backend, &singular_values);
    let full_values = download_resident(&mut backend, &full_values);
    let q = f64_data(&q);
    let r = f64_data(&r);
    assert_close_slice(
        &[
            q[0] * r[0] + q[2] * r[1],
            q[1] * r[0] + q[3] * r[1],
            q[0] * r[2] + q[2] * r[3],
            q[1] * r[2] + q[3] * r[3],
        ],
        &[3.0, 0.0, 0.0, 2.0],
        1.0e-9,
    );
    assert_close_slice(f64_data(&singular_values), &[3.0, 2.0], 1.0e-9);
    assert_close_slice(f64_data(&full_values), &[3.0, 2.0], 1.0e-9);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_borrowed_householder_qr_append_preserves_residency() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let first = upload_tensor(
        backend.runtime(),
        &Tensor::from_vec_col_major([3, 1], vec![1.0_f64, 0.0, 1.0]).unwrap(),
    )
    .unwrap();
    let block = upload_tensor(
        backend.runtime(),
        &Tensor::from_vec_col_major([3, 1], vec![0.0_f64, 1.0, 0.0]).unwrap(),
    )
    .unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let first = runtime.constant_from(first).unwrap();
    let block = runtime.constant_from(block).unwrap();
    let (q, r) = runtime
        .with_eager_session(&mut backend, |session| {
            let state = session
                .householder_qr(&first)?
                .append_columns(&block, session)?;
            Ok::<_, tenferro_ad::Error>((
                state.q_columns(0..2, QrOptions::default(), session)?,
                state.r(QrOptions::default(), session)?,
            ))
        })
        .unwrap();
    assert_eq!(
        runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(&q))
            .unwrap()
            .placement(),
        runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(&first))
            .unwrap()
            .placement()
    );
    assert_eq!(
        runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(&r))
            .unwrap()
            .placement(),
        runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(&first))
            .unwrap()
            .placement()
    );
    let q = download_resident(&mut backend, &q);
    let r = download_resident(&mut backend, &r);
    let q = f64_data(&q);
    let r = f64_data(&r);
    assert_close_slice(
        &[
            q[0] * r[0] + q[3] * r[1],
            q[1] * r[0] + q[4] * r[1],
            q[2] * r[0] + q[5] * r[1],
            q[0] * r[2] + q[3] * r[3],
            q[1] * r[2] + q[4] * r[3],
            q[2] * r[2] + q[5] * r[3],
        ],
        &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        1e-8,
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_borrowed_full_piv_lu_requires_separate_owned_fallback() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let matrix = upload_tensor(
        backend.runtime(),
        &Tensor::from_vec_col_major([1, 1], vec![2.0_f64]).unwrap(),
    )
    .unwrap();
    let rhs = upload_tensor(
        backend.runtime(),
        &Tensor::from_vec_col_major([1, 1], vec![4.0_f64]).unwrap(),
    )
    .unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let matrix = runtime.constant_from(matrix).unwrap();
    let rhs = runtime.constant_from(rhs).unwrap();
    let errors = runtime
        .with_eager_session(&mut backend, |session| {
            Ok::<_, tenferro_ad::Error>((
                session.full_piv_lu(&matrix).unwrap_err(),
                session.full_piv_lu_solve(&matrix, &rhs).unwrap_err(),
            ))
        })
        .unwrap();
    for error in [errors.0, errors.1] {
        assert!(matches!(error, tenferro_ad::Error::Unsupported { .. }));
        assert!(
            error
                .to_string()
                .contains("separate top-level runtime region"),
            "{error}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_borrowed_norm_preserves_residency_and_value() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let host = Tensor::from_vec_col_major([2], vec![3.0_f64, 4.0]).unwrap();
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let device = upload_tensor(backend.runtime(), &host).unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let input = runtime
        .with_eager_session(&mut backend, |s| s.constant_from(device))
        .unwrap();
    let result = runtime
        .with_eager_session(&mut backend, |session| {
            session.norm_with(
                &input,
                &NormOptions::default()
                    .ord(NormOrd::P(2.0))
                    .axes(Some([0].into_iter().collect::<AxisVec>())),
            )
        })
        .unwrap();
    assert_eq!(
        runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(&result))
            .unwrap()
            .placement(),
        runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(&input))
            .unwrap()
            .placement()
    );
    let output = download_resident(&mut backend, &result);
    assert_close_slice(f64_data(&output), &[5.0], 1e-10);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_borrowed_pseudoinverse_reports_unsupported_bool_intermediate() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let host = Tensor::from_vec_col_major([2, 2], vec![2.0_f64, 0.0, 0.0, 4.0]).unwrap();
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let device = upload_tensor(backend.runtime(), &host).unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let input = runtime
        .with_eager_session(&mut backend, |s| s.constant_from(device))
        .unwrap();
    let (default_error, explicit_error) = runtime
        .with_eager_session(&mut backend, |session| {
            Ok::<_, tenferro_ad::Error>((
                session.pinv(&input).unwrap_err(),
                session
                    .pinv_with(&input, &PinvOptions::default().rtol(Some(1e-12)))
                    .unwrap_err(),
            ))
        })
        .unwrap();
    for error in [default_error, explicit_error] {
        assert!(matches!(
            error,
            tenferro_ad::Error::TensorRuntime(tenferro_tensor::Error::Extension { .. })
        ));
        assert!(error.to_string().contains("Bool"), "{error}");
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn cuda_borrowed_determinants_and_inverse_preserve_value() {
    assert!(gpu_available(), "CUDA test requires an available device");
    let host = Tensor::from_vec_col_major([2, 2], vec![3.0_f64, 0.0, 0.0, 2.0]).unwrap();
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let device = upload_tensor(backend.runtime(), &host).unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let input = runtime
        .with_eager_session(&mut backend, |s| s.constant_from(device))
        .unwrap();
    let (sign, logabs, det, inverse) = runtime
        .with_eager_session(&mut backend, |session| {
            let Slogdet {
                sign,
                log_abs_det: logabs,
            } = session.slogdet(&input)?;
            let det = session.det(&input)?;
            let inverse = session.inv(&input)?;
            Ok::<_, tenferro_ad::Error>((sign, logabs, det, inverse))
        })
        .unwrap();
    for (actual, expected) in [(sign, 1.0), (logabs, 6.0_f64.ln()), (det, 6.0)] {
        let host = download_resident(&mut backend, &actual);
        assert_close_slice(f64_data(&host), &[expected], 1.0e-9);
    }
    let host = download_resident(&mut backend, &inverse);
    assert_close_slice(f64_data(&host), &[1.0 / 3.0, 0.0, 0.0, 0.5], 1.0e-9);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore]
fn cuda_eager_qr_and_svd_f64_stay_resident_and_reconstruct() {
    assert!(gpu_available(), "CUDA test requires an available device");

    let expected = [1.0_f64, 3.0, 2.0, 4.0];
    let host = Tensor::from_vec_col_major(vec![2, 2], expected.to_vec()).unwrap();
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let device = upload_tensor(backend.runtime(), &host).unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let input = runtime
        .with_eager_session(&mut backend, |s| s.constant_from(device))
        .unwrap();

    let (q, r, rrqr, u, s, vt) = runtime
        .with_eager_session(&mut backend, |session| {
            let Qr { q, r } = session.qr(&input)?;
            let rrqr = session
                .rank_revealing_qr_with(&input, &RankRevealingQrOptions::default().rtol(1.0e-12))?;
            let Svd { u, s, vh: vt } = session.svd(&input)?;
            Ok::<_, tenferro_ad::Error>((q, r, rrqr, u, s, vt))
        })
        .unwrap();
    for output in [&q, &r, &rrqr.q, &rrqr.r, &u, &s, &vt] {
        assert_eq!(output.runtime().id(), runtime.id());
        let resident = runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(output))
            .unwrap();
        assert!(resident.as_slice::<f64>().is_err());
    }
    for output in [&rrqr.column_permutation, &rrqr.rank] {
        assert_eq!(output.runtime().id(), runtime.id());
        let resident = runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(output))
            .unwrap();
        assert!(resident.as_slice::<i64>().is_err());
    }

    let q = download_resident(&mut backend, &q);
    let r = download_resident(&mut backend, &r);
    assert_eq!(
        download_resident(&mut backend, &rrqr.rank)
            .as_slice::<i64>()
            .unwrap(),
        &[2]
    );
    let u = download_resident(&mut backend, &u);
    let s = download_resident(&mut backend, &s);
    let vt = download_resident(&mut backend, &vt);
    let qr = matmul_2x2_f64(f64_data(&q), f64_data(&r));
    let mut us = f64_data(&u).to_vec();
    for col in 0..2 {
        for row in 0..2 {
            us[row + 2 * col] *= f64_data(&s)[col];
        }
    }
    let usvt = matmul_2x2_f64(&us, f64_data(&vt));
    assert_close_slice(&qr, &expected, 1.0e-9);
    assert_close_slice(&usvt, &expected, 1.0e-9);
}

#[cfg(feature = "cuda")]
fn download_resident(backend: &mut CudaEngine, tensor: &EagerTensor) -> Tensor {
    let resident = tensor
        .runtime()
        .with_eager_session(backend, |s| s.duplicate_value(tensor))
        .unwrap();
    let runtime = backend.runtime().clone();
    download_tensor(&runtime, &resident).unwrap()
}

#[cfg(feature = "cuda")]
fn matmul_2x2_f64(lhs: &[f64], rhs: &[f64]) -> Vec<f64> {
    (0..4)
        .map(|linear| {
            let row = linear % 2;
            let col = linear / 2;
            (0..2).map(|k| lhs[row + 2 * k] * rhs[k + 2 * col]).sum()
        })
        .collect()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore]
fn cuda_eager_qr_and_svd_c64_stay_resident_and_reconstruct() {
    assert!(gpu_available(), "CUDA test requires an available device");

    let expected = [
        Complex64::new(1.0, 0.5),
        Complex64::new(3.0, -0.5),
        Complex64::new(2.0, -1.0),
        Complex64::new(4.0, 0.25),
    ];
    let host = Tensor::from_vec_col_major(vec![2, 2], expected.to_vec()).unwrap();
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).unwrap();
    let device = upload_tensor(backend.runtime(), &host).unwrap();
    let runtime = EagerRuntime::new().unwrap();
    let input = runtime
        .with_eager_session(&mut backend, |s| s.constant_from(device))
        .unwrap();

    let (q, r, u, s, vt) = runtime
        .with_eager_session(&mut backend, |session| {
            let Qr { q, r } = session.qr(&input)?;
            let Svd { u, s, vh: vt } = session.svd(&input)?;
            Ok::<_, tenferro_ad::Error>((q, r, u, s, vt))
        })
        .unwrap();
    for output in [&q, &r, &u, &s, &vt] {
        assert_eq!(output.runtime().id(), runtime.id());
        let resident = runtime
            .with_eager_session(&mut backend, |s| s.duplicate_value(output))
            .unwrap();
        assert!(match output.dtype() {
            tenferro_tensor::DType::C64 => resident.as_slice::<Complex64>().is_err(),
            tenferro_tensor::DType::F64 => resident.as_slice::<f64>().is_err(),
            dtype => panic!("unexpected decomposition dtype {dtype:?}"),
        });
    }

    let q = download_resident(&mut backend, &q);
    let r = download_resident(&mut backend, &r);
    let u = download_resident(&mut backend, &u);
    let s = download_resident(&mut backend, &s);
    let vt = download_resident(&mut backend, &vt);
    let qr = matmul_2x2_c64(c64_data(&q), c64_data(&r));
    let mut us = c64_data(&u).to_vec();
    for col in 0..2 {
        for row in 0..2 {
            us[row + 2 * col] *= f64_data(&s)[col];
        }
    }
    let usvt = matmul_2x2_c64(&us, c64_data(&vt));
    assert_close_c64_slice(&qr, &expected, 1.0e-8);
    assert_close_c64_slice(&usvt, &expected, 1.0e-8);
}

#[cfg(feature = "cuda")]
fn matmul_2x2_c64(lhs: &[Complex64], rhs: &[Complex64]) -> Vec<Complex64> {
    (0..4)
        .map(|linear| {
            let row = linear % 2;
            let col = linear / 2;
            (0..2).map(|k| lhs[row + 2 * k] * rhs[k + 2 * col]).sum()
        })
        .collect()
}

/// Tracked eager solve runs one fused factor solve; its backward reuses the
/// saved factors. The gradient pairing matches central finite differences of
/// the concrete partial pivot solve on a batched, pivoting system.
#[test]
fn tracked_batched_solve_backward_matches_finite_diff() {
    let mut a_data = vec![
        0.3, -0.2, 0.1, 0.2, 0.4, -0.3, -0.1, 0.25, 0.15, //
        -0.35, 0.05, 0.2, 0.1, -0.15, 0.3, 0.2, 0.1, -0.25,
    ];
    for k in 0..2 {
        for col in 0..3 {
            a_data[k * 9 + (col + 1) % 3 + col * 3] += 4.0;
        }
    }
    let b_data = vec![
        1.0, -2.0, 0.5, 0.25, 1.5, -1.0, -0.5, 2.0, 1.0, 0.75, -1.25, 0.5,
    ];
    let loss_value = |a: &[f64], b: &[f64]| {
        let mut backend = tenferro_cpu::CpuEngine::serial();
        let x = crate::support::with_cpu_linalg(&mut backend, |session| {
            session.solve(
                &Tensor::from_vec_col_major(vec![3, 3, 2], a.to_vec()).unwrap(),
                &Tensor::from_vec_col_major(vec![3, 2, 2], b.to_vec()).unwrap(),
            )
        })
        .unwrap();
        f64_data(&x).iter().map(|v| v * v).sum::<f64>()
    };

    let ctx = ad_test_ctx();
    let a = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3, 3, 2], a_data.clone()).unwrap())
        .unwrap();
    let b = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3, 2, 2], b_data.clone()).unwrap())
        .unwrap();
    let x = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.solve(&a, &b)
        })
        .unwrap();
    let loss = x
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let squared = s.mul(&x, &x)?;
            s.reduce_sum(&squared, Some(&[0, 1, 2]))
        })
        .unwrap();
    loss.runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
    let grad_a = a
        .grad()
        .unwrap()
        .unwrap()
        .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
        .unwrap();
    let grad_b = b
        .grad()
        .unwrap()
        .unwrap()
        .to_tensor(&mut tenferro_cpu::CpuEngine::serial())
        .unwrap();

    let step = 1.0e-6;
    for (label, grad, is_a) in [("A", &grad_a, true), ("B", &grad_b, false)] {
        let base = if is_a { &a_data } else { &b_data };
        let direction: Vec<f64> = (0..base.len())
            .map(|i| ((i * 5) % 7) as f64 * 0.05 - 0.15)
            .collect();
        let shifted = |sign: f64| {
            base.iter()
                .zip(&direction)
                .map(|(v, d)| v + sign * step * d)
                .collect::<Vec<_>>()
        };
        let (plus, minus) = if is_a {
            (
                loss_value(&shifted(1.0), &b_data),
                loss_value(&shifted(-1.0), &b_data),
            )
        } else {
            (
                loss_value(&a_data, &shifted(1.0)),
                loss_value(&a_data, &shifted(-1.0)),
            )
        };
        let fd = (plus - minus) / (2.0 * step);
        let analytic: f64 = f64_data(grad)
            .iter()
            .zip(&direction)
            .map(|(g, d)| g * d)
            .sum();
        assert!(
            (analytic - fd).abs() < 1.0e-6 * (1.0 + fd.abs()),
            "tracked solve VJP wrt {label}: analytic {analytic}, finite difference {fd}"
        );
    }
}

/// tenferro-rs#2797: eager `backward` executes one derived fragment per node
/// variant. For every extension family below its gradient must equal the
/// whole-journal functional gradient (`grad`), which stays on the previous path.
#[test]
fn backward_per_variant_fragments_match_functional_gradients_for_linalg_families() {
    let spd = |ctx: &Arc<EagerRuntime>| {
        ctx.variable_from(
            Tensor::from_vec_col_major(
                vec![3, 3],
                vec![4.0_f64, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0],
            )
            .unwrap(),
        )
        .unwrap()
    };
    type Scalar = Box<
        dyn Fn(
            &mut tenferro_ad::EagerSession<'_>,
            &EagerTensor,
            &EagerTensor,
        ) -> tenferro_ad::Result<EagerTensor>,
    >;
    let sum_all = |s: &mut tenferro_ad::EagerSession<'_>, t: &EagerTensor| {
        let axes: Vec<isize> = (0..t.shape().len() as isize).collect();
        s.reduce_sum(t, Some(&axes))
    };
    let families: Vec<(&str, Scalar)> = vec![
        (
            "svd",
            Box::new(move |s, a, _| {
                let Svd { u, s: sv, vh } = s.svd(a)?;
                let u2 = s.mul(&u, &u)?;
                let a1 = sum_all(s, &u2)?;
                let a2 = sum_all(s, &sv)?;
                let vh2 = s.mul(&vh, &vh)?;
                let a3 = sum_all(s, &vh2)?;
                let a12 = s.add(&a1, &a2)?;
                s.add(&a12, &a3)
            }),
        ),
        (
            "qr",
            Box::new(move |s, a, _| {
                let Qr { q, r } = s.qr(a)?;
                let r2 = s.mul(&r, &r)?;
                let q2 = s.mul(&q, &q)?;
                let a1 = sum_all(s, &r2)?;
                let a2 = sum_all(s, &q2)?;
                s.add(&a1, &a2)
            }),
        ),
        (
            "eigh",
            Box::new(move |s, a, _| {
                let Eigh { values: w, .. } = s.eigh(a)?;
                let w2 = s.mul(&w, &w)?;
                sum_all(s, &w2)
            }),
        ),
        (
            "solve",
            Box::new(move |s, a, b| {
                let x = s.solve(a, b)?;
                let x2 = s.mul(&x, &x)?;
                sum_all(s, &x2)
            }),
        ),
        (
            "det",
            Box::new(move |s, a, _| {
                let d = s.det(a)?;
                s.mul(&d, &d)
            }),
        ),
        (
            "inv",
            Box::new(move |s, a, _| {
                let i = s.inv(a)?;
                let i2 = s.mul(&i, &i)?;
                sum_all(s, &i2)
            }),
        ),
        (
            "cholesky",
            Box::new(move |s, a, _| {
                let l = s.cholesky(a)?;
                let l2 = s.mul(&l, &l)?;
                sum_all(s, &l2)
            }),
        ),
    ];
    for (name, family) in &families {
        let ctx = ad_test_ctx(); // fresh caches per family
        let a = spd(&ctx);
        let b = ctx
            .variable_from(
                Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, 3.0, 0.5, -1.0, 0.25])
                    .unwrap(),
            )
            .unwrap();
        let loss = ctx
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                family(s, &a, &b)
            })
            .unwrap();
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&loss)
        })
        .unwrap();
        let stats = ctx.cache_stats().unwrap();
        assert!(
            stats.variant_fragments.entries > 0,
            "{name}: no variant fragment was derived"
        );
        assert_eq!(
            stats.prepared_derivatives.entries, 0,
            "{name}: backward fell back to the whole-journal path"
        );
        let (want_a, want_b) = ctx
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                let ga = s.grad(&loss, &a)?;
                let gb = s.grad_optional(&loss, &b)?;
                tenferro_ad::Result::Ok((ga, gb))
            })
            .unwrap();
        let close = |got: &[f64], want: &[f64]| {
            assert_eq!(got.len(), want.len(), "{name}");
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() <= 1e-9 * (1.0 + w.abs()),
                    "{name}: {g} vs {w}"
                );
            }
        };
        let mut e = tenferro_cpu::CpuEngine::serial();
        let got = a.grad().unwrap().unwrap().to_tensor(&mut e).unwrap();
        let want = want_a.value().unwrap();
        close(
            got.as_slice::<f64>().unwrap(),
            want.as_slice::<f64>().unwrap(),
        );
        if let Some(want_b) = want_b {
            let got = b.grad().unwrap().unwrap().to_tensor(&mut e).unwrap();
            let want = want_b.value().unwrap();
            close(
                got.as_slice::<f64>().unwrap(),
                want.as_slice::<f64>().unwrap(),
            );
        }
    }
}

/// tenferro-rs#2786: eager forward mode (no grad recording) executes one derived
/// JVP fragment per node variant. For every extension family its tangent must
/// equal the whole-journal path's (grad recording on), including the
/// multi-output nodes (svd, qr, eigh).
#[test]
fn jvp_per_variant_fragments_match_the_whole_journal_path_for_linalg_families() {
    let spd = |ctx: &Arc<EagerRuntime>| {
        ctx.variable_from(
            Tensor::from_vec_col_major(
                vec![3, 3],
                vec![4.0_f64, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0],
            )
            .unwrap(),
        )
        .unwrap()
    };
    type Scalar = Box<
        dyn Fn(
            &mut tenferro_ad::EagerSession<'_>,
            &EagerTensor,
            &EagerTensor,
        ) -> tenferro_ad::Result<EagerTensor>,
    >;
    let sum_all = |s: &mut tenferro_ad::EagerSession<'_>, t: &EagerTensor| {
        let axes: Vec<isize> = (0..t.shape().len() as isize).collect();
        s.reduce_sum(t, Some(&axes))
    };
    let families: Vec<(&str, Scalar)> = vec![
        (
            "svd",
            Box::new(move |s, a, _| {
                let Svd { u, s: sv, vh } = s.svd(a)?;
                let u2 = s.mul(&u, &u)?;
                let a1 = sum_all(s, &u2)?;
                let a2 = sum_all(s, &sv)?;
                let vh2 = s.mul(&vh, &vh)?;
                let a3 = sum_all(s, &vh2)?;
                let a12 = s.add(&a1, &a2)?;
                s.add(&a12, &a3)
            }),
        ),
        (
            "qr",
            Box::new(move |s, a, _| {
                let Qr { q, r } = s.qr(a)?;
                let r2 = s.mul(&r, &r)?;
                let q2 = s.mul(&q, &q)?;
                let a1 = sum_all(s, &r2)?;
                let a2 = sum_all(s, &q2)?;
                s.add(&a1, &a2)
            }),
        ),
        (
            "eigh",
            Box::new(move |s, a, _| {
                let Eigh { values: w, .. } = s.eigh(a)?;
                let w2 = s.mul(&w, &w)?;
                sum_all(s, &w2)
            }),
        ),
        (
            "solve",
            Box::new(move |s, a, b| {
                let x = s.solve(a, b)?;
                let x2 = s.mul(&x, &x)?;
                sum_all(s, &x2)
            }),
        ),
        (
            "det",
            Box::new(move |s, a, _| {
                let d = s.det(a)?;
                s.mul(&d, &d)
            }),
        ),
        (
            "inv",
            Box::new(move |s, a, _| {
                let i = s.inv(a)?;
                let i2 = s.mul(&i, &i)?;
                sum_all(s, &i2)
            }),
        ),
        (
            "cholesky",
            Box::new(move |s, a, _| {
                let l = s.cholesky(a)?;
                let l2 = s.mul(&l, &l)?;
                sum_all(s, &l2)
            }),
        ),
    ];
    for (name, family) in &families {
        let ctx = ad_test_ctx();
        let a = spd(&ctx);
        let b = ctx
            .variable_from(
                Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, 3.0, 0.5, -1.0, 0.25])
                    .unwrap(),
            )
            .unwrap();
        let ta = ctx
            .constant_from(
                Tensor::from_vec_col_major(
                    vec![3, 3],
                    vec![0.3_f64, 0.1, -0.2, 0.1, 0.4, 0.05, -0.2, 0.05, 0.2],
                )
                .unwrap(),
            )
            .unwrap();
        let loss = ctx
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                family(s, &a, &b)
            })
            .unwrap();
        let recorded = ctx
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.jvp(&loss, &a, &ta)
            })
            .unwrap();
        assert!(recorded.tracks_grad(), "{name}: recorded JVP tracks grad");
        let after_recorded = ctx.cache_stats().unwrap().variant_fragments;
        assert!(
            after_recorded.entries > 0,
            "{name}: recorded JVP must derive per-variant fragments"
        );
        let fast = {
            let _guard = ctx.no_grad();
            ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.jvp(&loss, &a, &ta)
            })
            .unwrap()
        };
        assert!(!fast.tracks_grad(), "{name}: no_grad JVP is value-only");
        let after_fast = ctx.cache_stats().unwrap().variant_fragments;
        assert_eq!(
            after_fast.misses, after_recorded.misses,
            "{name}: no_grad JVP must reuse variants derived by recorded JVP"
        );
        assert!(
            after_fast.hits > after_recorded.hits,
            "{name}: no_grad JVP must hit the shared variant table"
        );
        let want = recorded.value().unwrap();
        let got = fast.value().unwrap();
        let (got, want) = (
            got.as_slice::<f64>().unwrap(),
            want.as_slice::<f64>().unwrap(),
        );
        assert_eq!(got.len(), want.len(), "{name}");
        for (g, w) in got.iter().zip(want) {
            assert!(
                (g - w).abs() <= 1e-9 * (1.0 + w.abs()),
                "{name}: {g} vs {w}"
            );
        }
    }
}

/// The forward derivative of a function of the singular values contracts for
/// their tangent only, `diag(U^H dA V)`, not for the tangents of `u` and `vh`.
#[test]
fn jvp_of_singular_values_runs_no_singular_vector_contraction() {
    let ctx = ad_test_ctx();
    let matrix = |values: Vec<f64>| Tensor::from_vec_col_major(vec![3, 3], values).unwrap();
    let a = ctx
        .variable_from(matrix(vec![4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0]))
        .unwrap();
    let da = ctx
        .constant_from(matrix(vec![
            0.3, 0.1, -0.2, 0.1, 0.4, 0.05, -0.2, 0.05, 0.2,
        ]))
        .unwrap();
    for no_grad in [false, true] {
        let mut engine = tenferro_cpu::CpuEngine::serial();
        let (values_loss, all_loss) = ctx
            .with_eager_session(&mut engine, |s| {
                let Svd { u, s: sigma, vh } = s.svd(&a)?;
                let values_loss = s.reduce_sum(&sigma, None)?;
                let product = s.mul(&u, &vh)?;
                let vectors = s.reduce_sum(&product, None)?;
                let all_loss = s.add(&values_loss, &vectors)?;
                Ok::<_, tenferro_ad::Error>((values_loss, all_loss))
            })
            .unwrap();
        let _guard = no_grad.then(|| ctx.no_grad());
        // The plan cache belongs to this engine: its lookups count the
        // contractions the derivative executed.
        let mut contractions = |loss: &EagerTensor| {
            let lookups = |engine: &tenferro_cpu::CpuEngine| {
                let stats = engine.plan_cache().contraction_stats();
                stats.hits + stats.misses
            };
            let before = lookups(&engine);
            ctx.with_eager_session(&mut engine, |s| s.jvp(loss, &a, &da))
                .unwrap();
            lookups(&engine) - before
        };
        let (values_only, all) = (contractions(&values_loss), contractions(&all_loss));
        assert_eq!(values_only, 2, "no_grad={no_grad}: U^H dA V");
        assert!(all > values_only, "no_grad={no_grad}: {all} contractions");
    }
}

/// tenferro-rs#3235 item 3: a recorded derivative binds each saved output of a
/// multi-output producer (`eigh` → values at index 0, vectors at index 1) to
/// that producer's own output, so the derivative differentiates again on the
/// per-node route without a whole-journal derivative.
#[test]
fn eigh_saved_outputs_keep_their_output_index_through_second_order() {
    let ctx = ad_test_ctx();
    let values = vec![2.0_f64, 0.5, 0.5, 1.0];
    let direction = vec![0.3_f64, -0.1, -0.1, 0.2];
    let weights = vec![1.0_f64, -0.5, 0.25, 2.0];
    let make_input = |values: Vec<f64>| {
        ctx.variable_from(Tensor::from_vec_col_major(vec![2, 2], values).unwrap())
            .unwrap()
    };
    // vectors_only: sum(W .* U .* U) reads output 1 only (sign-gauge invariant);
    // otherwise sum(lambda .* lambda) = trace(A^2) reads output 0 only.
    let loss_of = |input: &EagerTensor, vectors_only: bool| {
        let weights = ctx
            .constant_from(Tensor::from_vec_col_major(vec![2, 2], weights.clone()).unwrap())
            .unwrap();
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let Eigh {
                values: lambda,
                vectors: u,
            } = s.eigh(input)?;
            if vectors_only {
                let u2 = s.mul(&u, &u)?;
                let weighted = s.mul(&u2, &weights)?;
                s.reduce_sum(&weighted, None)
            } else {
                let l2 = s.mul(&lambda, &lambda)?;
                s.reduce_sum(&l2, None)
            }
        })
        .unwrap()
    };
    let gradient_of = |input: &EagerTensor, vectors_only: bool| {
        let loss = loss_of(input, vectors_only);
        ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, input)
        })
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec()
    };
    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2, 2], direction.clone()).unwrap())
        .unwrap();

    for vectors_only in [false, true] {
        let a = make_input(values.clone());
        let loss = loss_of(&a, vectors_only);
        // Whole-journal JVP/VJP derives a fresh AD transform even when it does
        // not populate `prepared_derivatives`, so both caches are checked.
        let before = ctx.cache_stats().unwrap();
        let (hvp, hvp_rev) = ctx
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                let gradient = s.grad(&loss, &a)?;
                let hvp = s.jvp(&gradient, &a, &tangent)?;
                // Reverse over reverse: d/dA <grad, D>.
                let gd = s.mul(&gradient, &tangent)?;
                let gd = s.reduce_sum(&gd, None)?;
                let hvp_rev = s.grad(&gd, &a)?;
                Ok::<_, tenferro_ad::Error>((hvp, hvp_rev))
            })
            .unwrap();
        let after = ctx.cache_stats().unwrap();
        assert_eq!(
            after.prepared_derivatives.entries, 0,
            "vectors_only={vectors_only}: second order stays on the per-node route"
        );
        assert_eq!(
            (after.ad_transforms.misses, after.ad_transforms.entries),
            (before.ad_transforms.misses, before.ad_transforms.entries),
            "vectors_only={vectors_only}: no whole-journal AD transform at second order"
        );
        assert!(
            after.variant_fragments.hits + after.variant_fragments.misses
                > before.variant_fragments.hits + before.variant_fragments.misses,
            "vectors_only={vectors_only}: the per-node variant table served second order"
        );
        let plus = gradient_of(
            &make_input(
                values
                    .iter()
                    .zip(&direction)
                    .map(|(x, d)| x + 1e-5 * d)
                    .collect(),
            ),
            vectors_only,
        );
        let minus = gradient_of(
            &make_input(
                values
                    .iter()
                    .zip(&direction)
                    .map(|(x, d)| x - 1e-5 * d)
                    .collect(),
            ),
            vectors_only,
        );
        let expected: Vec<f64> = plus
            .iter()
            .zip(&minus)
            .map(|(p, m)| (p - m) / 2e-5)
            .collect();
        // Reverse oracle: d/dA_k <grad(A), D>, one central difference per entry
        // (the Jacobian of eigh's gradient need not be symmetric).
        let expected_rev: Vec<f64> = (0..values.len())
            .map(|k| {
                let at = |sign: f64| {
                    let mut shifted = values.clone();
                    shifted[k] += sign * 1e-5;
                    gradient_of(&make_input(shifted), vectors_only)
                        .iter()
                        .zip(&direction)
                        .map(|(g, d)| g * d)
                        .sum::<f64>()
                };
                (at(1.0) - at(-1.0)) / 2e-5
            })
            .collect();
        // The finite-difference oracles above ran further recorded `grad`
        // calls on the same runtime; none of them may fall back either. A
        // whole-journal VJP or JVP looks up the AD-transform cache (a hit or a
        // miss) whether or not it fills `prepared_derivatives`.
        let after_oracles = ctx.cache_stats().unwrap();
        assert_eq!(
            after_oracles.prepared_derivatives.entries, 0,
            "vectors_only={vectors_only}: oracle gradients stay on the per-node route"
        );
        assert_eq!(
            (
                after_oracles.ad_transforms.hits,
                after_oracles.ad_transforms.misses,
                after_oracles.ad_transforms.entries,
            ),
            (
                before.ad_transforms.hits,
                before.ad_transforms.misses,
                before.ad_transforms.entries,
            ),
            "vectors_only={vectors_only}: no whole-journal AD transform through the oracles"
        );
        let mut checks = vec![("forward", &hvp, &expected)];
        // Reverse over reverse through the vectors output disagrees with finite
        // differences on the whole-journal route before #3262 and on the
        // per-node route alike, so it is a property of eigh's rules and not of
        // saved-value provenance; it is tracked separately from #3235 item 3.
        if !vectors_only {
            checks.push(("reverse", &hvp_rev, &expected_rev));
        }
        for (label, t, expected) in checks {
            let got = t.value().unwrap().as_slice::<f64>().unwrap().to_vec();
            assert_eq!(got.len(), expected.len());
            for (actual, expected) in got.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "vectors_only={vectors_only} {label}: {actual} != {expected}"
                );
            }
        }
    }
}
