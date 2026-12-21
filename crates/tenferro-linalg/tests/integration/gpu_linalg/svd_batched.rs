//! The CUDA tests and cuda_svd_batched benchmark use the same fixtures and
//! untimed per-matrix checks. All products below are host reference products.

use faer::{linalg::matmul::matmul, Accum, Mat, MatRef, Par};
use num_complex::{Complex32, Complex64};
use tenferro_gpu::cuda::{download_tensor, upload_tensor, CudaEngine};
use tenferro_linalg::{provider::LinalgBackend, SvdDriver, SvdOptions};
use tenferro_tensor::{DType, MemoryKind, Tensor};

#[derive(Clone, Copy, Debug)]
pub(crate) enum Case {
    Dense,
    RankDeficient,
    Repeated,
    Geometric,
}

pub(crate) const STRESS: [Case; 3] = [Case::RankDeficient, Case::Repeated, Case::Geometric];

pub(crate) struct Batch {
    pub(crate) device: Tensor,
    input: Vec<Complex64>,
    spectrum: Option<Vec<f64>>,
}

fn complex_data(t: &Tensor) -> Vec<Complex64> {
    match t.dtype() {
        DType::F64 => t
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .copied()
            .map(Complex64::from)
            .collect(),
        DType::F32 => t
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&v| Complex64::from(f64::from(v)))
            .collect(),
        DType::C64 => t.as_slice::<Complex64>().unwrap().to_vec(),
        DType::C32 => t
            .as_slice::<Complex32>()
            .unwrap()
            .iter()
            .map(|v| Complex64::new(v.re.into(), v.im.into()))
            .collect(),
        other => panic!("invalid batched SVD operand {other:?}"),
    }
}

impl Batch {
    pub(crate) fn new(engine: &CudaEngine, dtype: DType, shape: &[usize], case: Case) -> Self {
        let n = shape[0];
        assert_eq!(n, shape[1]);
        let len = shape
            .iter()
            .try_fold(1usize, |size, &dim| size.checked_mul(dim))
            .expect("SVD batch size overflow");
        let decades = if matches!(dtype, DType::F32 | DType::C32) {
            5.0
        } else {
            12.0
        };
        let spectrum: Option<Vec<f64>> = match case {
            Case::Dense => None,
            Case::RankDeficient => Some(
                (0..n)
                    .map(|i| {
                        if i < n / 2 {
                            1.0 - i as f64 / n as f64
                        } else {
                            0.0
                        }
                    })
                    .collect(),
            ),
            Case::Repeated => Some((0..n).map(|i| if i < n / 2 { 1.0 } else { 0.5 }).collect()),
            Case::Geometric => Some(
                (0..n)
                    .map(|i| 10f64.powf(-decades * i as f64 / (n - 1) as f64))
                    .collect(),
            ),
        };
        let complex = matches!(dtype, DType::C32 | DType::C64);
        let data: Vec<Complex64> = if let Some(s) = &spectrum {
            assert!(n >= 2, "stress spectra require order at least two");
            // H diag(s) H for H = I - (2/n) 11ᵀ. A row phase varies by
            // batch and preserves the spectrum, including the zero tail.
            let h = 2.0 / n as f64;
            let offset = h * h * s.iter().sum::<f64>();
            (0..len)
                .map(|k| {
                    let (i, j, b) = (k % n, k / n % n, k / n / n);
                    let d = if i == j { s[i] } else { 0.0 };
                    let x = d - h * (s[i] + s[j]) + offset;
                    if complex {
                        Complex64::from_polar(1.0, (i + b) as f64 * 0.37) * x
                    } else {
                        Complex64::from(if (i + b).is_multiple_of(2) { x } else { -x })
                    }
                })
                .collect()
        } else {
            // Fixed-seed SplitMix64 draws in [-1,1), independent across matrices.
            let mut state = 0x3061_u64;
            let mut draw = || {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
            };
            (0..len)
                .map(|_| Complex64::new(draw(), if complex { draw() } else { 0.0 }))
                .collect()
        };
        let host = match dtype {
            DType::F64 => Tensor::from_vec_col_major(shape, data.iter().map(|z| z.re).collect()),
            DType::F32 => {
                Tensor::from_vec_col_major(shape, data.iter().map(|z| z.re as f32).collect())
            }
            DType::C64 => Tensor::from_vec_col_major(shape, data),
            DType::C32 => Tensor::from_vec_col_major(
                shape,
                data.iter()
                    .map(|z| Complex32::new(z.re as f32, z.im as f32))
                    .collect(),
            ),
            other => panic!("invalid batched SVD fixture {other:?}"),
        }
        .unwrap();
        Self {
            device: upload_tensor(engine.runtime(), &host).unwrap(),
            input: complex_data(&host),
            spectrum,
        }
    }

    /// Maximum across members of each Frobenius residual and absolute values-only difference.
    pub(crate) fn measure_accuracy(
        &self,
        engine: &mut CudaEngine,
        driver: SvdDriver,
        full: bool,
    ) -> ([f64; 4], Option<f64>) {
        self.measure_members(engine, driver, full, |_, _, _| {})
    }

    // Keep the values-only tolerance relative to each member's own largest singular value.
    fn measure_members(
        &self,
        engine: &mut CudaEngine,
        driver: SvdDriver,
        full: bool,
        mut check: impl FnMut(usize, [f64; 4], f64),
    ) -> ([f64; 4], Option<f64>) {
        let device = &self.device;
        let factors = if full {
            assert_eq!(driver, SvdDriver::Auto, "public full SVD uses Auto");
            engine.svd_full(device)
        } else {
            engine.svd_with_options(device, SvdOptions::default().driver(driver))
        }
        .unwrap();
        let values = engine.svd_values_with_driver(device, driver).unwrap();
        let shape = device.shape();
        let n = shape[0];
        let dtype = device.dtype();
        let real = match dtype {
            DType::F64 | DType::C64 => DType::F64,
            _ => DType::F32,
        };
        let mut max_s_err = self.spectrum.as_ref().map(|_| 0.0_f64);
        let read = |t: &Tensor, expected: &[usize], ty: DType| {
            assert_eq!(t.placement().memory_kind, MemoryKind::Device);
            assert_eq!(t.shape(), expected);
            assert_eq!(t.dtype(), ty);
            let data = complex_data(&download_tensor(engine.runtime(), t).unwrap());
            assert!(
                data.iter().all(|v| v.is_finite()),
                "nonfinite {driver:?} factor for {dtype:?} {shape:?}"
            );
            data
        };
        let u = read(&factors.u, shape, dtype);
        let vh = read(&factors.vh, shape, dtype);
        let s = read(&factors.s, &shape[1..], real);
        let values = read(&values, &shape[1..], real);
        let mut worst = [0.0_f64; 4];
        for (b, a) in self.input.chunks_exact(n * n).enumerate() {
            let span = b * n * n..(b + 1) * n * n;
            let a = MatRef::from_column_major_slice(a, n, n);
            let u = MatRef::from_column_major_slice(&u[span.clone()], n, n);
            let vh = MatRef::from_column_major_slice(&vh[span], n, n);
            let sigma = &s[b * n..(b + 1) * n];
            let only = &values[b * n..(b + 1) * n];
            for spectrum in [sigma, only] {
                assert!(
                    spectrum.iter().all(|x| x.re >= 0.0)
                        && spectrum.windows(2).all(|w| w[0].re >= w[1].re),
                    "{driver:?} {dtype:?} {shape:?} batch {b} invalid spectrum {spectrum:?}"
                );
                if let (Some(target), Some(max)) = (&self.spectrum, &mut max_s_err) {
                    for (x, y) in spectrum.iter().zip(target) {
                        *max = max.max((x.re - y).abs());
                    }
                }
            }
            let scaled = Mat::from_fn(n, n, |i, j| u[(i, j)] * sigma[j].re);
            let mut diff = a.to_owned();
            let mut gu = Mat::identity(n, n);
            let mut gv = Mat::identity(n, n);
            let minus_one = Complex64::from(-1.0);
            matmul(
                diff.as_mut(),
                Accum::Add,
                scaled.as_ref(),
                vh,
                minus_one,
                Par::Seq,
            );
            matmul(gu.as_mut(), Accum::Add, u.adjoint(), u, minus_one, Par::Seq);
            matmul(
                gv.as_mut(),
                Accum::Add,
                vh,
                vh.adjoint(),
                minus_one,
                Par::Seq,
            );
            let delta = sigma
                .iter()
                .zip(only)
                .map(|(x, y)| (x.re - y.re).abs())
                .fold(0.0, f64::max);
            let metrics = [
                diff.as_ref().norm_l2() / a.norm_l2(),
                gu.as_ref().norm_l2(),
                gv.as_ref().norm_l2(),
                delta,
            ];
            assert!(
                metrics.iter().all(|v| v.is_finite()),
                "nonfinite residual for {driver:?} {dtype:?} {shape:?} member {b}"
            );
            check(b, metrics, sigma[0].re);
            for (max, value) in worst.iter_mut().zip(metrics) {
                *max = max.max(value);
            }
        }
        (worst, max_s_err)
    }
}

#[test]
#[ignore = "requires CUDA; verifies dense batches, known spectra and boundary shapes"]
fn cuda_svd_batched_factors_and_values() {
    // The harness includes this file too. Keep thresholds local to this test.
    trait CheckBatch {
        fn assert_accuracy(&self, engine: &mut CudaEngine, driver: SvdDriver, full: bool);
    }
    impl CheckBatch for Batch {
        fn assert_accuracy(&self, engine: &mut CudaEngine, driver: SvdDriver, full: bool) {
            let shape = self.device.shape();
            let dtype = self.device.dtype();
            let tol = match dtype {
                DType::F64 | DType::C64 => 1e-12,
                DType::C32 if driver == SvdDriver::Auto => 1e-5,
                _ => 1e-4,
            };
            let (_, error) = self.measure_members(engine, driver, full, |b, metrics, smax| {
            assert!(
                metrics[..3].iter().all(|&v| v < tol) && metrics[3] < tol * smax,
                "{driver:?} {dtype:?} {shape:?} full={full} batch {b} [recon, orth_u, orth_v, delta_s]={metrics:?}, smax={smax:e}, tol={tol:e}"
            );
        });
            if let Some(err) = error {
                assert!(
                    err < tol,
                    "{driver:?} {dtype:?} {shape:?} maximum spectrum error {err:e}"
                );
            }
        }
    }

    let mut engine = CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(0)).unwrap();
    for dtype in [DType::F64, DType::F32, DType::C64, DType::C32] {
        let mut check = |shape: &[usize], case| {
            let batch = Batch::new(&engine, dtype, shape, case);
            for driver in [
                SvdDriver::Auto,
                SvdDriver::Fast,
                SvdDriver::Jacobi,
                SvdDriver::QrBased,
            ] {
                batch.assert_accuracy(&mut engine, driver, false);
            }
            batch.assert_accuracy(&mut engine, SvdDriver::Auto, true);
        };
        for n in [8, 16, 32] {
            for b in [2, 16, 64] {
                check(&[n, n, b], Case::Dense);
            }
        }
        check(&[8, 8, 3, 4], Case::Dense);
        for shape in [[8, 8, 0], [16, 16, 1], [33, 33, 2]] {
            check(&shape, Case::Dense);
        }
        for case in STRESS {
            check(&[16, 16, 16], case);
        }
    }
}

#[test]
#[ignore = "requires CUDA; verifies steady-state SVD transfers"]
fn cuda_svd_batched_steady_state_has_no_uploads() {
    let mut engine = CudaEngine::open(tenferro_gpu::cuda::CudaDeviceId::from_ordinal(0)).unwrap();
    let runtime = engine.runtime().clone();
    let batch = Batch::new(&engine, DType::C64, &[16, 16, 64], Case::Dense);
    let (_, target_error) = batch.measure_accuracy(&mut engine, SvdDriver::Auto, false);
    assert_eq!(target_error, None);
    engine.svd(&batch.device).unwrap();
    engine.svd_values(&batch.device).unwrap();
    runtime.synchronize().unwrap();
    let before = runtime.host_uploads();
    engine.svd(&batch.device).unwrap();
    runtime.synchronize().unwrap();
    assert_eq!(
        runtime.host_uploads() - before,
        0,
        "steady-state batched svd uploads"
    );
    engine.svd_values(&batch.device).unwrap();
    runtime.synchronize().unwrap();
    assert_eq!(
        runtime.host_uploads() - before,
        0,
        "steady-state batched svd_values uploads"
    );
}
