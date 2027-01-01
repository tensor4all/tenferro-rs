use std::ops::{Add, Mul, Sub};

use num_complex::{Complex32, Complex64};
use tenferro_linalg::{HouseholderQr, LinalgOps, QrGauge, QrOptions};
use tenferro_tensor::{Tensor, TensorScalar};

/// The provider id the public CPU runtime registration reports.
fn cpu_provider_id() -> String {
    let engine = tenferro_cpu::CpuEngine::serial();
    tenferro_cpu::runtime_engine_registration(&engine)
        .expect("CPU runtime registration")
        .provider_device_identity()
        .provider_id()
        .as_str()
        .to_owned()
}

fn product(a: &[f64], rows: usize, inner: usize, b: &[f64], cols: usize) -> Vec<f64> {
    let mut output = vec![0.0; rows * cols];
    for col in 0..cols {
        for k in 0..inner {
            for row in 0..rows {
                output[row + col * rows] += a[row + k * rows] * b[k + col * inner];
            }
        }
    }
    output
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    let error = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    assert_eq!(actual.len(), expected.len());
    assert!(error < 1.0e-10, "maximum reconstruction error: {error}");
}

trait SampleScalar:
    TensorScalar + Copy + Default + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
    fn from_parts(real: f64, imaginary: f64) -> Self;
    fn from_real(value: f64) -> Self {
        Self::from_parts(value, 0.0)
    }
    fn magnitude(self) -> f64;
}

macro_rules! real_sample {
    ($scalar:ty) => {
        impl SampleScalar for $scalar {
            fn from_parts(real: f64, _imaginary: f64) -> Self {
                real as Self
            }
            fn magnitude(self) -> f64 {
                self.abs() as f64
            }
        }
    };
}
real_sample!(f32);
real_sample!(f64);

macro_rules! complex_sample {
    ($scalar:ty, $real:ty) => {
        impl SampleScalar for $scalar {
            fn from_parts(real: f64, imaginary: f64) -> Self {
                Self::new(real as $real, imaginary as $real)
            }
            fn magnitude(self) -> f64 {
                self.norm() as f64
            }
        }
    };
}
complex_sample!(Complex32, f32);
complex_sample!(Complex64, f64);

fn check_factor_dtype<T: SampleScalar>() {
    let values = [1.0, 2.0, 3.0, 2.0, -1.0, 4.0]
        .into_iter()
        .map(T::from_real)
        .collect::<Vec<_>>();
    let input = Tensor::from_vec_col_major(vec![3, 2], values.clone()).unwrap();
    let mut backend = tenferro_cpu::CpuEngine::serial();
    {
        let state = input.householder_qr(&mut backend).unwrap();
        let q = state
            .q_columns(0..2, QrOptions::default(), &mut backend)
            .unwrap();
        let r = state.r(QrOptions::default(), &mut backend).unwrap();
        let reconstructed = product_generic(
            q.as_slice::<T>().unwrap(),
            3,
            2,
            r.as_slice::<T>().unwrap(),
            2,
        );
        let error = reconstructed
            .iter()
            .zip(values)
            .map(|(actual, expected)| (*actual - expected).magnitude())
            .fold(0.0, f64::max);
        assert!(error < 2.0e-5, "maximum reconstruction error: {error}");
    };
}

fn product_generic<T: SampleScalar>(
    a: &[T],
    rows: usize,
    inner: usize,
    b: &[T],
    cols: usize,
) -> Vec<T> {
    let mut output = vec![T::default(); rows * cols];
    for col in 0..cols {
        for k in 0..inner {
            for row in 0..rows {
                output[row + col * rows] =
                    output[row + col * rows] + a[row + k * rows] * b[k + col * inner];
            }
        }
    }
    output
}

#[test]
fn compact_qr_reconstructs_all_supported_dtypes() {
    check_factor_dtype::<f32>();
    check_factor_dtype::<f64>();
    check_factor_dtype::<Complex32>();
    check_factor_dtype::<Complex64>();
}

fn check_append_dtype<T: SampleScalar>() {
    let a_values = [(1.0, 0.5), (2.0, -1.0), (3.0, 0.25)]
        .into_iter()
        .map(|(real, imaginary)| T::from_parts(real, imaginary))
        .collect::<Vec<_>>();
    let b_values = [(0.5, -0.75), (-1.0, 0.5), (2.0, 1.25)]
        .into_iter()
        .map(|(real, imaginary)| T::from_parts(real, imaginary))
        .collect::<Vec<_>>();
    let expected = [a_values.as_slice(), b_values.as_slice()].concat();
    let a = Tensor::from_vec_col_major(vec![3, 1], a_values).unwrap();
    let b = Tensor::from_vec_col_major(vec![3, 1], b_values).unwrap();
    let mut backend = tenferro_cpu::CpuEngine::serial();
    {
        let state = a
            .householder_qr(&mut backend)
            .unwrap()
            .append_columns(&b, &mut backend)
            .unwrap();
        let q = state
            .q_columns(0..2, QrOptions::default(), &mut backend)
            .unwrap();
        let r = state.r(QrOptions::default(), &mut backend).unwrap();
        let reconstructed = product_generic(
            q.as_slice::<T>().unwrap(),
            3,
            2,
            r.as_slice::<T>().unwrap(),
            2,
        );
        let error = reconstructed
            .iter()
            .zip(expected)
            .map(|(actual, expected)| (*actual - expected).magnitude())
            .fold(0.0, f64::max);
        assert!(
            error < 2.0e-5,
            "maximum append reconstruction error: {error}"
        );
    };
}

#[test]
fn compact_qr_append_reconstructs_all_supported_dtypes() {
    check_append_dtype::<f32>();
    check_append_dtype::<f64>();
    check_append_dtype::<Complex32>();
    check_append_dtype::<Complex64>();
}

#[test]
fn concrete_compact_qr_appends_and_reconstructs() -> Result<(), tenferro_tensor::Error> {
    let a =
        Tensor::from_vec_col_major(vec![4, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 2.0, 0.0, 1.0, 3.0])
            .unwrap();
    let b = Tensor::from_vec_col_major(
        vec![4, 2],
        vec![3.0_f64, -1.0, 2.0, 1.0, 0.5, 2.0, -2.0, 4.0],
    )
    .unwrap();
    let expected = [a.as_slice::<f64>().unwrap(), b.as_slice::<f64>().unwrap()].concat();
    let mut backend = tenferro_cpu::CpuEngine::serial();

    let state = a
        .householder_qr(&mut backend)?
        .append_columns(&b, &mut backend)?;
    // A handle renders its own surface without walking the factors it holds.
    let rendered = format!("{state:?}");
    assert!(rendered.contains("HouseholderQr"), "{rendered}");
    let q = state.q_columns(0..4, QrOptions::default(), &mut backend)?;
    let r = state.r(QrOptions::default(), &mut backend)?;
    assert_close(
        &product(q.as_slice::<f64>()?, 4, 4, r.as_slice::<f64>()?, 4),
        &expected,
    );
    Ok::<(), tenferro_tensor::Error>(())
}

#[test]
fn rank_deficient_zero_append_and_tall_to_wide_transition_reconstruct(
) -> Result<(), tenferro_tensor::Error> {
    let a = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 2.0, 3.0, 2.0, 4.0, 6.0]).unwrap();
    let empty = Tensor::from_vec_col_major(vec![3, 0], Vec::<f64>::new()).unwrap();
    let b =
        Tensor::from_vec_col_major(vec![3, 2], vec![0.0_f64, 1.0, -1.0, 2.0, 0.5, 3.0]).unwrap();
    let expected = [a.as_slice::<f64>().unwrap(), b.as_slice::<f64>().unwrap()].concat();
    let mut backend = tenferro_cpu::CpuEngine::serial();

    let state = a
        .householder_qr(&mut backend)?
        .append_columns(&empty, &mut backend)?
        .append_columns(&b, &mut backend)?;
    let q = state.q_columns(0..3, QrOptions::default(), &mut backend)?;
    let r = state.r(QrOptions::default(), &mut backend)?;
    assert_close(
        &product(q.as_slice::<f64>()?, 3, 3, r.as_slice::<f64>()?, 4),
        &expected,
    );
    Ok::<(), tenferro_tensor::Error>(())
}

#[test]
fn concrete_from_factors_requires_upper_trapezoidal_r() {
    let q =
        Tensor::from_vec_col_major(vec![4, 2], vec![1.0_f64, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0])
            .unwrap();
    let invalid_r = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 1.0, 3.0, 4.0]).unwrap();
    let mut backend = tenferro_cpu::CpuEngine::serial();

    {
        let error = HouseholderQr::<Tensor>::from_factors(&q, &invalid_r, &mut backend)
            .expect_err("non-trapezoidal R must be rejected");
        assert!(matches!(error, tenferro_tensor::Error::Validation { .. }));
    };
}

#[test]
fn traced_compact_qr_preserves_known_shapes() {
    let trace = tenferro_runtime::TraceContext::new();
    use tenferro_linalg::TracedLinalgOps;
    use tenferro_runtime::GraphCompiler;

    let a = trace
        .from_vec_col_major(vec![4, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 2.0, 0.0, 1.0, 3.0])
        .unwrap();
    let b = trace
        .from_vec_col_major(vec![4, 1], vec![3.0_f64, -1.0, 2.0, 1.0])
        .unwrap();
    let state = a.householder_qr().unwrap().append_columns(&b).unwrap();
    let q = state.q_columns(1..3, QrOptions::default()).unwrap();
    let r = state.r(QrOptions::default()).unwrap();
    let program = GraphCompiler::new().compile(&[&q, &r], &[]).unwrap();
    let outputs = super::support::run_all(&program, &[]).unwrap();
    assert_eq!(outputs[0].shape(), &[4, 2]);
    assert_eq!(outputs[1].shape(), &[3, 3]);
}

#[cfg(feature = "autodiff")]
#[test]
fn householder_qr_r_grad_matches_finite_difference() {
    let trace = tenferro_runtime::TraceContext::new();
    use tenferro_ad::AdContext;
    use tenferro_linalg::TracedLinalgOps;
    use tenferro_runtime::GraphCompiler;

    let values = vec![1.0_f64, 0.0, 1.0, 0.0, 1.0, 1.0];
    let a = trace
        .from_vec_col_major(vec![3, 2], values.clone())
        .unwrap();
    let r = a.householder_qr().unwrap().r(QrOptions::default()).unwrap();
    let loss = r.reduce_sum(None).unwrap();
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let grad = ad.grad(&loss, &a).unwrap();
    let program = GraphCompiler::new().compile(&[&grad], &[]).unwrap();
    let actual = super::support::run_all(&program, &[]).unwrap().remove(0);
    let actual = actual.as_slice::<f64>().unwrap();

    let scalar_loss = |data: Vec<f64>| {
        let input = Tensor::from_vec_col_major(vec![3, 2], data).unwrap();
        let mut backend = tenferro_cpu::CpuEngine::serial();
        {
            let r = input
                .householder_qr(&mut backend)
                .unwrap()
                .r(QrOptions::default(), &mut backend)
                .unwrap();
            r.as_slice::<f64>().unwrap().iter().sum::<f64>()
        }
    };
    let step = 1.0e-6;
    for (index, &gradient) in actual.iter().enumerate() {
        let mut plus = values.clone();
        let mut minus = values.clone();
        plus[index] += step;
        minus[index] -= step;
        let expected = (scalar_loss(plus) - scalar_loss(minus)) / (2.0 * step);
        assert!(
            (gradient - expected).abs() < 2.0e-5,
            "gradient[{index}] expected {expected}, got {gradient}"
        );
    }
}

#[cfg(feature = "autodiff")]
#[test]
fn householder_qr_two_appends_produce_all_input_gradients() {
    let trace = tenferro_runtime::TraceContext::new();
    use tenferro_ad::AdContext;
    use tenferro_linalg::{QrGauge, TracedLinalgOps};
    use tenferro_runtime::GraphCompiler;

    let a = trace
        .from_vec_col_major(vec![4, 1], vec![1.0_f64, 2.0, 0.0, -1.0])
        .unwrap();
    let b = trace
        .from_vec_col_major(vec![4, 1], vec![0.0_f64, 1.0, 2.0, 1.0])
        .unwrap();
    let c = trace
        .from_vec_col_major(vec![4, 1], vec![2.0_f64, -1.0, 1.0, 0.5])
        .unwrap();
    let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
    let state = a
        .householder_qr()
        .unwrap()
        .append_columns(&b)
        .unwrap()
        .append_columns(&c)
        .unwrap();
    let q = state.q_columns(0..3, options).unwrap();
    let r = state.r(options).unwrap();
    let loss = q
        .reduce_sum(Some(&[0, 1]))
        .unwrap()
        .add(&r.reduce_sum(Some(&[0, 1])).unwrap())
        .unwrap();
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let gradients = [
        ad.grad(&loss, &a).unwrap(),
        ad.grad(&loss, &b).unwrap(),
        ad.grad(&loss, &c).unwrap(),
    ];
    let refs = gradients.iter().collect::<Vec<_>>();
    let program = GraphCompiler::new().compile(&refs, &[]).unwrap();
    let outputs = super::support::run_all(&program, &[]).unwrap();
    for output in outputs {
        assert_eq!(output.shape(), &[4, 1]);
        assert!(output
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .all(|value| value.is_finite()));
    }
}

#[cfg(feature = "autodiff")]
#[test]
fn eager_compact_qr_executes_on_cpu() {
    use tenferro_ad::EagerRuntime;
    use tenferro_linalg::EagerLinalgOps;

    let runtime = EagerRuntime::new().unwrap();
    let a = runtime
        .constant_from(
            Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64, 0.0, 1.0, 0.0, 1.0, 1.0]).unwrap(),
        )
        .unwrap();
    let (r, q) = runtime
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let state = session.householder_qr(&a)?;
            Ok::<_, tenferro_ad::Error>((
                state.r(QrOptions::default(), session)?,
                state.q_columns(0..2, QrOptions::default(), session)?,
            ))
        })
        .unwrap();
    assert_eq!(r.shape(), &[2, 2]);
    assert_eq!(q.shape(), &[3, 2]);
}

#[cfg(feature = "autodiff")]
#[test]
fn eager_borrowed_compact_qr_append_import_and_ad() {
    use tenferro_ad::{AdContext, EagerRuntime, EagerTensor};
    use tenferro_linalg::{EagerLinalgOps, HouseholderQr};

    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let runtime = EagerRuntime::with_ad_context(&ad).unwrap();
    let a = runtime
        .variable_from(Tensor::from_vec_col_major([3, 1], vec![1.0_f64, 0.0, 1.0]).unwrap())
        .unwrap();
    let b = runtime
        .variable_from(Tensor::from_vec_col_major([3, 1], vec![0.0_f64, 1.0, 0.0]).unwrap())
        .unwrap();
    let foreign = (EagerRuntime::new().unwrap())
        .constant_from(Tensor::from_vec_col_major([3, 1], vec![0.0_f64, 1.0, 0.0]).unwrap())
        .unwrap();
    let (q, r, imported_r, loss) = runtime
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let state = session.householder_qr(&a)?;
            assert!(matches!(
                state.append_columns(&foreign, session),
                Err(tenferro_ad::Error::ContextMismatch { .. })
            ));
            let state = state.append_columns(&b, session)?;
            let q = state.q_columns(0..2, QrOptions::default(), session)?;
            let r = state.r(QrOptions::default(), session)?;
            let imported = HouseholderQr::<EagerTensor>::from_factors(&q, &r, session)?;
            let imported_r = imported.r(QrOptions::default(), session)?;
            let loss = session.reduce_sum(&r, None)?;
            Ok::<_, tenferro_ad::Error>((q, r, imported_r, loss))
        })
        .unwrap();
    assert_eq!(q.shape(), &[3, 2]);
    assert_eq!(r.shape(), &[2, 2]);
    assert_eq!(imported_r.shape(), &[2, 2]);
    let gradient = runtime
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &b)
        })
        .unwrap();
    let grad = gradient.value().unwrap();
    assert!(grad
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .all(|value| value.is_finite()));
}

// ---------------------------------------------------------------------------
// Full-Q width. Columns `k..m` of Q span the orthogonal complement of the
// input's column space, which the thin factor cannot represent. They come from
// the same compact reflectors, so no extra factorization is needed.
// ---------------------------------------------------------------------------

/// A tall, full-column-rank sample whose complement is two-dimensional.
fn tall_sample(m: usize, n: usize) -> Vec<f64> {
    (0..m * n)
        .map(|index| {
            let row = (index % m) as f64;
            let col = (index / m) as f64;
            1.0 + row * 1.25 - col * 0.5 + row * col * 0.125
        })
        .collect()
}

#[test]
fn full_q_columns_are_orthonormal_and_complete_the_thin_factor() {
    let (m, n) = (5_usize, 3_usize);
    let data = tall_sample(m, n);
    let provider = cpu_provider_id();
    let mut host = tenferro_cpu::CpuEngine::serial();
    let input = Tensor::from_vec_col_major(vec![m, n], data.clone()).unwrap();
    {
        let state = input.householder_qr(&mut host).unwrap();
        let full = state
            .q_columns(0..m, QrOptions::default(), &mut host)
            .unwrap();
        assert_eq!(full.shape(), &[m, m], "{provider}: full-Q shape");
        let full_data = full.as_slice::<f64>().unwrap();

        // `Qᵀ Q = I (m x m)`: the identity a thin factor cannot satisfy.
        for left in 0..m {
            for right in 0..m {
                let inner: f64 = (0..m)
                    .map(|row| full_data[row + left * m] * full_data[row + right * m])
                    .sum();
                let expected = if left == right { 1.0 } else { 0.0 };
                assert!(
                    (inner - expected).abs() < 1.0e-10,
                    "{provider}: column pair ({left}, {right}) inner product {inner}"
                );
            }
        }

        // The leading columns still are the thin factor.
        let thin = state
            .q_columns(0..n, QrOptions::default(), &mut host)
            .unwrap();
        assert_eq!(thin.shape(), &[m, n]);
        assert_close(thin.as_slice::<f64>().unwrap(), &full_data[..m * n]);

        // `Aᵀ Q[:, k..m] = 0`: the complement is the input's left nullspace.
        for col in n..m {
            for input_col in 0..n {
                let inner: f64 = (0..m)
                    .map(|row| data[row + input_col * m] * full_data[row + col * m])
                    .sum();
                assert!(
                    inner.abs() < 1.0e-10,
                    "{provider}: complement column {col} is not orthogonal to input column \
                     {input_col}: {inner}"
                );
            }
        }

        // A complement-only range is reachable directly.
        let complement = state
            .q_columns(n..m, QrOptions::default(), &mut host)
            .unwrap();
        assert_eq!(complement.shape(), &[m, m - n]);
        assert_close(
            complement.as_slice::<f64>().unwrap(),
            &full_data[n * m..m * m],
        );
    };
}

#[test]
fn full_q_positive_diagonal_gauge_fixes_only_the_thin_columns() {
    // The gauge is defined by R's diagonal, so it is a no-op for the
    // complement: the gauged and ungauged complement columns must be identical
    // while the leading columns may be re-phased.
    let (m, n) = (4_usize, 2_usize);
    let provider = cpu_provider_id();
    let mut host = tenferro_cpu::CpuEngine::serial();
    let input = Tensor::from_vec_col_major(vec![m, n], tall_sample(m, n)).unwrap();
    {
        let state = input.householder_qr(&mut host).unwrap();
        let raw = state
            .q_columns(0..m, QrOptions::default(), &mut host)
            .unwrap();
        let gauged = state
            .q_columns(
                0..m,
                QrOptions::default().gauge(tenferro_linalg::QrGauge::PositiveDiagonal),
                &mut host,
            )
            .unwrap();
        assert_eq!(gauged.shape(), &[m, m]);
        assert_close(
            &gauged.as_slice::<f64>().unwrap()[n * m..],
            &raw.as_slice::<f64>().unwrap()[n * m..],
        );

        // The gauged full factor is still orthonormal.
        let gauged_data = gauged.as_slice::<f64>().unwrap();
        for col in 0..m {
            let norm: f64 = (0..m).map(|row| gauged_data[row + col * m].powi(2)).sum();
            assert!(
                (norm - 1.0).abs() < 1.0e-10,
                "{provider}: gauged column {col} norm {norm}"
            );
        }
    };
}

#[test]
fn square_and_empty_full_q_ranges_stay_consistent() {
    let provider = cpu_provider_id();
    let mut host = tenferro_cpu::CpuEngine::serial();
    // Square input: full Q and thin Q coincide (k == m).
    let square = Tensor::from_vec_col_major(vec![3, 3], tall_sample(3, 3)).unwrap();
    {
        let state = square.householder_qr(&mut host).unwrap();
        let full = state
            .q_columns(0..3, QrOptions::default(), &mut host)
            .unwrap();
        assert_eq!(full.shape(), &[3, 3], "{provider}: square full-Q shape");

        // An empty range is still a valid request.
        let empty = state
            .q_columns(2..2, QrOptions::default(), &mut host)
            .unwrap();
        assert_eq!(empty.shape(), &[3, 0]);
    };

    // Wide input: k == m, so the full-Q width is m and there is no complement.
    let wide = Tensor::from_vec_col_major(vec![2, 4], tall_sample(2, 4)).unwrap();
    {
        let state = wide.householder_qr(&mut host).unwrap();
        let full = state
            .q_columns(0..2, QrOptions::default(), &mut host)
            .unwrap();
        assert_eq!(full.shape(), &[2, 2], "{provider}: wide full-Q shape");
    };
}

#[test]
fn q_column_ranges_past_the_full_q_width_are_rejected() {
    let (m, n) = (4_usize, 2_usize);
    let provider = cpu_provider_id();
    let mut host = tenferro_cpu::CpuEngine::serial();
    let input = Tensor::from_vec_col_major(vec![m, n], tall_sample(m, n)).unwrap();
    {
        let state = input.householder_qr(&mut host).unwrap();
        let error = state
            .q_columns(0..m + 1, QrOptions::default(), &mut host)
            .unwrap_err();
        assert!(
            format!("{error}").contains("range"),
            "{provider}: expected a range validation error, got {error}"
        );
        // An inverted range is still a range error, not a silent empty
        // result. `Range` is built explicitly because a literal `3..1`
        // trips the reversed-empty-range lint.
        let inverted = state
            .q_columns(
                std::ops::Range { start: 3, end: 1 },
                QrOptions::default(),
                &mut host,
            )
            .unwrap_err();
        assert!(format!("{inverted}").contains("range"));
    };
}

#[test]
fn traced_full_q_columns_carry_the_full_width_shape() {
    let trace = tenferro_runtime::TraceContext::new();
    use tenferro_linalg::TracedLinalgOps;
    use tenferro_runtime::GraphCompiler;

    let a = trace
        .from_vec_col_major(vec![4, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 2.0, 0.0, 1.0, 3.0])
        .unwrap();
    let state = a.householder_qr().unwrap();
    let full = state.q_columns(0..4, QrOptions::default()).unwrap();
    let complement = state.q_columns(2..4, QrOptions::default()).unwrap();
    let program = GraphCompiler::new()
        .compile(&[&full, &complement], &[])
        .unwrap();
    let outputs = super::support::run_all(&program, &[]).unwrap();
    assert_eq!(outputs[0].shape(), &[4, 4]);
    assert_eq!(outputs[1].shape(), &[4, 2]);

    // `Aᵀ Q[:, 2..4] = 0` through the traced surface too.
    let input = [1.0_f64, 2.0, 3.0, 4.0, 2.0, 0.0, 1.0, 3.0];
    let complement = outputs[1].as_slice::<f64>().unwrap();
    for col in 0..2 {
        for input_col in 0..2 {
            let inner: f64 = (0..4)
                .map(|row| input[row + input_col * 4] * complement[row + col * 4])
                .sum();
            assert!(inner.abs() < 1.0e-10, "traced complement residual {inner}");
        }
    }
}

#[cfg(feature = "autodiff")]
#[test]
fn differentiating_through_complement_q_columns_is_refused() {
    let trace = tenferro_runtime::TraceContext::new();
    use tenferro_ad::AdContext;
    use tenferro_linalg::TracedLinalgOps;

    // The complement basis is only defined up to a rotation inside the
    // nullspace, and the thin `dQ` this rule builds has no column there, so the
    // AD rule must refuse rather than return a silently wrong derivative.
    let a = trace
        .from_vec_col_major(vec![4, 2], vec![1.0_f64, 2.0, 3.0, 4.0, 2.0, 0.0, 1.0, 3.0])
        .unwrap();
    let state = a.householder_qr().unwrap();
    let q = state.q_columns(0..4, QrOptions::default()).unwrap();
    let loss = q.reduce_sum(Some(&[0, 1])).unwrap();
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let error = ad
        .grad(&loss, &a)
        .expect_err("full-Q differentiation must be refused");
    let text = format!("{error}");
    assert!(
        text.contains("householder_qr_q_columns"),
        "expected a typed q_columns AD refusal, got {text}"
    );

    // The thin range still differentiates.
    let thin = state.q_columns(0..2, QrOptions::default()).unwrap();
    let thin_loss = thin.reduce_sum(Some(&[0, 1])).unwrap();
    ad.grad(&thin_loss, &a)
        .expect("thin-Q differentiation must keep working");
}

/// A deterministic dense sample with full column rank for the `Q * B` checks.
fn apply_sample<T: SampleScalar>(rows: usize, cols: usize) -> Vec<T> {
    (0..rows * cols)
        .map(|index| {
            let real = ((index * 37) % 101) as f64 / 17.0 - 2.5;
            let imaginary = ((index * 53) % 89) as f64 / 23.0 - 1.9;
            T::from_parts(real, imaginary)
        })
        .collect()
}

/// `Q * B` equals the explicit thin `Q` times `B` for every gauge, and `Q * R` rebuilds the input.
fn check_apply_q_left_dtype<T: SampleScalar>(rows: usize, cols: usize, tolerance: f64) {
    let inner = rows.min(cols);
    let input =
        Tensor::from_vec_col_major(vec![rows, cols], apply_sample::<T>(rows, cols)).unwrap();
    let block_width = 3;
    let block_values = apply_sample::<T>(inner, block_width);
    let block = Tensor::from_vec_col_major(vec![inner, block_width], block_values.clone()).unwrap();
    let mut backend = tenferro_cpu::CpuEngine::serial();
    for gauge in [QrGauge::Raw, QrGauge::PositiveDiagonal] {
        let options = QrOptions::default().gauge(gauge);
        let state = input.householder_qr(&mut backend).unwrap();
        let q = state.q_columns(0..inner, options, &mut backend).unwrap();
        let r = state.r(options, &mut backend).unwrap();

        let applied = state.apply_q_left(&block, options, &mut backend).unwrap();
        assert_eq!(applied.shape(), &[rows, block_width]);
        let explicit = product_generic(
            q.as_slice::<T>().unwrap(),
            rows,
            inner,
            &block_values,
            block_width,
        );
        assert_max_error(
            applied.as_slice::<T>().unwrap(),
            &explicit,
            tolerance,
            "Q * B",
        );

        let rebuilt = state.apply_q_left(&r, options, &mut backend).unwrap();
        assert_eq!(rebuilt.shape(), &[rows, cols]);
        let input_values = apply_sample::<T>(rows, cols);
        assert_max_error(
            rebuilt.as_slice::<T>().unwrap(),
            &input_values,
            tolerance,
            "Q * R reconstruction",
        );
    }
}

fn assert_max_error<T: SampleScalar>(actual: &[T], expected: &[T], tolerance: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    let error = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (*actual - *expected).magnitude())
        .fold(0.0, f64::max);
    assert!(error < tolerance, "{what}: maximum error {error}");
}

#[test]
fn apply_q_left_matches_explicit_thin_q_for_all_dtypes_gauges_and_shapes() {
    for (rows, cols) in [(5, 3), (3, 5), (4, 4)] {
        check_apply_q_left_dtype::<f32>(rows, cols, 1.0e-4);
        check_apply_q_left_dtype::<f64>(rows, cols, 1.0e-10);
        check_apply_q_left_dtype::<Complex32>(rows, cols, 1.0e-4);
        check_apply_q_left_dtype::<Complex64>(rows, cols, 1.0e-10);
    }
}

#[test]
fn apply_q_left_accepts_zero_columns_and_rejects_malformed_blocks() {
    let input = Tensor::from_vec_col_major(vec![5, 3], apply_sample::<f64>(5, 3)).unwrap();
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let state = input.householder_qr(&mut backend).unwrap();
    let options = QrOptions::default();

    let empty = Tensor::from_vec_col_major(vec![3, 0], Vec::<f64>::new()).unwrap();
    let applied = state.apply_q_left(&empty, options, &mut backend).unwrap();
    assert_eq!(applied.shape(), &[5, 0]);

    let wrong_rows = Tensor::from_vec_col_major(vec![4, 1], apply_sample::<f64>(4, 1)).unwrap();
    let rank_one = Tensor::from_vec_col_major(vec![3], apply_sample::<f64>(3, 1)).unwrap();
    let wrong_dtype = Tensor::from_vec_col_major(vec![3, 1], apply_sample::<f32>(3, 1)).unwrap();
    for (label, block) in [
        ("rows must equal the thin width", &wrong_rows),
        ("rank must be two", &rank_one),
        ("dtype must match the state", &wrong_dtype),
    ] {
        let error = state
            .apply_q_left(block, options, &mut backend)
            .expect_err(label);
        assert!(
            format!("{error}").contains("apply_q_left"),
            "{label}: unexpected error {error}"
        );
    }
}

/// The truncated product `(Q U_R[:, :w]) diag(s_R[:w]) V_R[:, :w]ᴴ` equals the leading part of the
/// thin SVD of `data`, which is `rows x cols` with `rows >= cols`.
fn check_truncated_composition(data: &[f64], rows: usize, cols: usize) {
    let input = Tensor::from_vec_col_major(vec![rows, cols], data.to_vec()).unwrap();
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let options = QrOptions::default();
    let state = input.householder_qr(&mut backend).unwrap();
    let r = state.r(options, &mut backend).unwrap();
    let tenferro_linalg::Svd {
        u: u_r,
        s: s_r,
        vh: vh_r,
    } = r.svd(&mut backend).unwrap();
    let tenferro_linalg::Svd {
        u: u_ref,
        s: s_ref,
        vh: vh_ref,
    } = input.svd(&mut backend).unwrap();
    let inner = cols;
    let s_r = s_r.as_slice::<f64>().unwrap().to_vec();
    let s_ref = s_ref.as_slice::<f64>().unwrap().to_vec();
    let u_r = u_r.as_slice::<f64>().unwrap();
    let vh_r = vh_r.as_slice::<f64>().unwrap();
    let u_ref = u_ref.as_slice::<f64>().unwrap();
    let vh_ref = vh_ref.as_slice::<f64>().unwrap();

    for width in [1, inner / 2, inner] {
        let block =
            Tensor::from_vec_col_major(vec![inner, width], u_r[..inner * width].to_vec()).unwrap();
        let u = state.apply_q_left(&block, options, &mut backend).unwrap();
        let u = u.as_slice::<f64>().unwrap();
        let composed = truncated_product(u, &s_r, vh_r, inner, rows, cols, width);
        let reference = truncated_product(u_ref, &s_ref, vh_ref, inner, rows, cols, width);
        assert_max_error(&composed, &reference, 1.0e-9, "truncated reconstruction");

        // Isometry of the retained left factor: `Uᴴ U = I_w`.
        for left in 0..width {
            for right in 0..width {
                let inner_product: f64 = (0..rows)
                    .map(|row| u[row + left * rows] * u[row + right * rows])
                    .sum();
                let expected = if left == right { 1.0 } else { 0.0 };
                assert!((inner_product - expected).abs() < 1.0e-10);
            }
        }
    }
    assert_max_error(&s_r[..inner], &s_ref[..inner], 1.0e-10, "singular values");
}

/// `U[:, :w] diag(s[:w]) Vᴴ[:w, :]` for column-major `U` (`rows x inner`), `Vᴴ` (`inner x cols`).
fn truncated_product(
    u: &[f64],
    s: &[f64],
    vh: &[f64],
    inner: usize,
    rows: usize,
    cols: usize,
    width: usize,
) -> Vec<f64> {
    let scaled_u: Vec<f64> = (0..rows * width)
        .map(|index| u[index] * s[index / rows])
        .collect();
    let leading_vh: Vec<f64> = (0..width * cols)
        .map(|index| vh[(index % width) + (index / width) * inner])
        .collect();
    product_generic(&scaled_u, rows, width, &leading_vh, cols)
}

#[test]
fn truncated_svd_through_apply_q_left_matches_thin_svd_slice() {
    // Tall inputs at aspect ratios 2, 4 and 8.
    for ratio in [2, 4, 8] {
        let (rows, cols) = (4 * ratio, 4);
        check_truncated_composition(&apply_sample::<f64>(rows, cols), rows, cols);
    }
    // A wide input `W` (`p x q`, `p < q`) reaches the same path through its adjoint `Wᴴ`, which is tall.
    for ratio in [2, 4, 8] {
        let (p, q) = (4, 4 * ratio);
        let wide = apply_sample::<f64>(p, q);
        let adjoint: Vec<f64> = (0..q * p)
            .map(|index| wide[(index / q) + (index % q) * p])
            .collect();
        check_truncated_composition(&adjoint, q, p);
    }
}

/// Checks `tlinalg 0.17.2`'s `safmin` reflector lift through `tenferro-linalg`'s compact
/// `HouseholderQr` state (`compact_factor_into`):
/// - A `1 x 2` matrix with a subnormal head keeps exact bits instead of clearing the head to `0`.
/// - A `2 x 1` column with a tiny-normal head below `safmin` and a subnormal tail keeps the tail
///   contribution (`r = 1.25 * MIN_POSITIVE`, `q = [0.8, 0.6]`) instead of falling back to the
///   identity reflector (`q = [1, 0]`, `r = MIN_POSITIVE`).
/// - A `2 x 1` subnormal column `[tiny, tiny]` keeps a finite positive diagonal and unit `q`.
#[test]
fn compact_householder_qr_preserves_subnormal_and_tiny_columns() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let raw = QrOptions::default();
    let positive = QrOptions::default().gauge(QrGauge::PositiveDiagonal);

    // 1 x 2 subnormal head: exact bits preserved for f64, f32, Complex64, Complex32.
    {
        let tiny = f64::from_bits(1);
        let a = Tensor::from_vec_col_major(vec![1, 2], vec![tiny, 2.0]).unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        for options in [raw, positive] {
            let r = state.r(options, &mut backend).unwrap();
            let q = state.q_columns(0..1, options, &mut backend).unwrap();
            let r = r.as_slice::<f64>().unwrap();
            let q = q.as_slice::<f64>().unwrap();
            assert_eq!(r[0].to_bits(), tiny.to_bits());
            assert_eq!(r[1], 2.0);
            assert_eq!(q, &[1.0]);
        }
    }
    {
        let tiny = f32::from_bits(1);
        let a = Tensor::from_vec_col_major(vec![1, 2], vec![tiny, 2.0]).unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        for options in [raw, positive] {
            let r = state.r(options, &mut backend).unwrap();
            let q = state.q_columns(0..1, options, &mut backend).unwrap();
            let r = r.as_slice::<f32>().unwrap();
            let q = q.as_slice::<f32>().unwrap();
            assert_eq!(r[0].to_bits(), tiny.to_bits());
            assert_eq!(r[1], 2.0);
            assert_eq!(q, &[1.0]);
        }
    }
    {
        let tiny = Complex64::new(f64::from_bits(1), f64::from_bits(1));
        let a =
            Tensor::from_vec_col_major(vec![1, 2], vec![tiny, Complex64::new(2.0, 0.0)]).unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        let r = state.r(raw, &mut backend).unwrap();
        let q = state.q_columns(0..1, raw, &mut backend).unwrap();
        let r = r.as_slice::<Complex64>().unwrap();
        let q = q.as_slice::<Complex64>().unwrap();
        assert_eq!(r[0].re.to_bits(), tiny.re.to_bits());
        assert_eq!(r[0].im.to_bits(), tiny.im.to_bits());
        assert_eq!(r[1], Complex64::new(2.0, 0.0));
        assert_eq!(q, &[Complex64::new(1.0, 0.0)]);
    }
    {
        let tiny = Complex32::new(f32::from_bits(1), f32::from_bits(1));
        let a =
            Tensor::from_vec_col_major(vec![1, 2], vec![tiny, Complex32::new(2.0, 0.0)]).unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        let r = state.r(raw, &mut backend).unwrap();
        let q = state.q_columns(0..1, raw, &mut backend).unwrap();
        let r = r.as_slice::<Complex32>().unwrap();
        let q = q.as_slice::<Complex32>().unwrap();
        assert_eq!(r[0].re.to_bits(), tiny.re.to_bits());
        assert_eq!(r[0].im.to_bits(), tiny.im.to_bits());
        assert_eq!(r[1], Complex32::new(2.0, 0.0));
        assert_eq!(q, &[Complex32::new(1.0, 0.0)]);
    }

    // 2 x 1 tiny-normal head (< safmin) with subnormal tail: keeps tail contribution.
    {
        let a = Tensor::from_vec_col_major(
            vec![2, 1],
            vec![f64::MIN_POSITIVE, 0.75 * f64::MIN_POSITIVE],
        )
        .unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        let r = state.r(positive, &mut backend).unwrap();
        let q = state.q_columns(0..1, positive, &mut backend).unwrap();
        let r = r.as_slice::<f64>().unwrap()[0];
        let q = q.as_slice::<f64>().unwrap();
        let expected_r = 1.25 * f64::MIN_POSITIVE;
        assert!(
            (r - expected_r).abs() <= 8.0 * f64::EPSILON * expected_r,
            "{r:e}"
        );
        assert!((q[0] - 0.8).abs() <= 8.0 * f64::EPSILON, "{}", q[0]);
        assert!((q[1] - 0.6).abs() <= 8.0 * f64::EPSILON, "{}", q[1]);
    }
    {
        let a = Tensor::from_vec_col_major(
            vec![2, 1],
            vec![f32::MIN_POSITIVE, 0.75 * f32::MIN_POSITIVE],
        )
        .unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        let r = state.r(positive, &mut backend).unwrap();
        let q = state.q_columns(0..1, positive, &mut backend).unwrap();
        let r = r.as_slice::<f32>().unwrap()[0];
        let q = q.as_slice::<f32>().unwrap();
        let expected_r = 1.25 * f32::MIN_POSITIVE;
        assert!(
            (r - expected_r).abs() <= 8.0 * f32::EPSILON * expected_r,
            "{r:e}"
        );
        assert!((q[0] - 0.8).abs() <= 8.0 * f32::EPSILON, "{}", q[0]);
        assert!((q[1] - 0.6).abs() <= 8.0 * f32::EPSILON, "{}", q[1]);
    }
    {
        let a = Tensor::from_vec_col_major(
            vec![2, 1],
            vec![
                Complex64::new(f64::MIN_POSITIVE, 0.0),
                Complex64::new(0.75 * f64::MIN_POSITIVE, 0.0),
            ],
        )
        .unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        let r = state.r(positive, &mut backend).unwrap();
        let q = state.q_columns(0..1, positive, &mut backend).unwrap();
        let r = r.as_slice::<Complex64>().unwrap()[0];
        let q = q.as_slice::<Complex64>().unwrap();
        let expected_r = 1.25 * f64::MIN_POSITIVE;
        assert!(r.re.is_finite() && r.im == 0.0, "{r}");
        assert!(
            (r.re - expected_r).abs() <= 8.0 * f64::EPSILON * expected_r,
            "{r}"
        );
        assert!(
            (q[0] - Complex64::new(0.8, 0.0)).norm() <= 8.0 * f64::EPSILON,
            "{}",
            q[0]
        );
        assert!(
            (q[1] - Complex64::new(0.6, 0.0)).norm() <= 8.0 * f64::EPSILON,
            "{}",
            q[1]
        );
    }
    {
        let a = Tensor::from_vec_col_major(
            vec![2, 1],
            vec![
                Complex32::new(f32::MIN_POSITIVE, 0.0),
                Complex32::new(0.75 * f32::MIN_POSITIVE, 0.0),
            ],
        )
        .unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        let r = state.r(positive, &mut backend).unwrap();
        let q = state.q_columns(0..1, positive, &mut backend).unwrap();
        let r = r.as_slice::<Complex32>().unwrap()[0];
        let q = q.as_slice::<Complex32>().unwrap();
        let expected_r = 1.25 * f32::MIN_POSITIVE;
        assert!(r.re.is_finite() && r.im == 0.0, "{r}");
        assert!(
            (r.re - expected_r).abs() <= 8.0 * f32::EPSILON * expected_r,
            "{r}"
        );
        assert!(
            (q[0] - Complex32::new(0.8, 0.0)).norm() <= 8.0 * f32::EPSILON,
            "{}",
            q[0]
        );
        assert!(
            (q[1] - Complex32::new(0.6, 0.0)).norm() <= 8.0 * f32::EPSILON,
            "{}",
            q[1]
        );
    }

    // 2 x 1 subnormal column [tiny, tiny]: finite positive diagonal and unit Q.
    {
        let tiny = f64::from_bits(1);
        let a = Tensor::from_vec_col_major(vec![2, 1], vec![tiny, tiny]).unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        let r = state.r(positive, &mut backend).unwrap();
        let q = state.q_columns(0..1, positive, &mut backend).unwrap();
        let r = r.as_slice::<f64>().unwrap()[0];
        let q = q.as_slice::<f64>().unwrap();
        assert!(r.is_finite() && r > 0.0, "{r:e}");
        assert!(
            (q[0] * q[0] + q[1] * q[1] - 1.0).abs() <= 8.0 * f64::EPSILON,
            "{q:?}"
        );
    }
    {
        let tiny = f32::from_bits(1);
        let a = Tensor::from_vec_col_major(vec![2, 1], vec![tiny, tiny]).unwrap();
        let state = a.householder_qr(&mut backend).unwrap();
        let r = state.r(positive, &mut backend).unwrap();
        let q = state.q_columns(0..1, positive, &mut backend).unwrap();
        let r = r.as_slice::<f32>().unwrap()[0];
        let q = q.as_slice::<f32>().unwrap();
        assert!(r.is_finite() && r > 0.0, "{r:e}");
        assert!(
            (q[0] * q[0] + q[1] * q[1] - 1.0).abs() <= 8.0 * f32::EPSILON,
            "{q:?}"
        );
    }
}
