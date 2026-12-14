#![cfg(feature = "fftw")]

use std::num::NonZeroUsize;
use std::path::Path;

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions, Fftw, FftwError, FftwPlanning};
use tenferro_tensor::Tensor;

#[test]
fn missing_library_has_a_typed_error_with_its_name() {
    let directory = Path::new("/tenferro-test-missing-fftw");
    let error = Fftw::load_from(directory, FftwPlanning::Estimate, NonZeroUsize::MIN).unwrap_err();
    let FftwError::Load { library, .. } = error else {
        panic!("expected a library load error, got {error}");
    };
    assert_eq!(library.parent(), Some(directory));
    assert!(library
        .file_name()
        .unwrap()
        .to_string_lossy()
        .contains("fftw3"));
}

fn load(planning: FftwPlanning, threads: NonZeroUsize) -> Option<Fftw> {
    let directory = std::env::var_os("TENFERRO_TEST_FFTW_DIR");
    let result = match directory.as_deref() {
        Some(directory) => Fftw::load_from(Path::new(directory), planning, threads),
        None => Fftw::load(planning, threads),
    };
    match result {
        Ok(fftw) => Some(fftw),
        Err(error)
            if directory.is_none()
                && std::env::var_os("TENFERRO_TEST_REQUIRE_FFTW").is_none()
                && matches!(error, FftwError::Load { .. }) =>
        {
            eprintln!("FFTW integration requires a runtime: {error}");
            None
        }
        Err(error) => panic!("{error}"),
    }
}

macro_rules! parity {
    ($name:ident, $real:ty, $complex:ty, $tol:expr) => {
        #[test]
        fn $name() {
            let Some(provider) = load(FftwPlanning::Estimate, NonZeroUsize::MIN) else {
                return;
            };
            let mut fftw = CpuEngine::serial();
            provider.install(&mut fftw);
            let mut rustfft = CpuEngine::serial();
            let mut executor = FftExecutor::default();
            for n in [1, 4, 5] {
                let real: Vec<$real> = (0..2 * n)
                    .map(|i| ((i * 3 % 7) as $real - 2.0) / 5.0)
                    .collect();
                let x = Tensor::from_vec_col_major([2, n], real.clone()).unwrap();
                let z = Tensor::from_vec_col_major(
                    [2, n],
                    real.iter()
                        .enumerate()
                        .map(|(i, v)| <$complex>::new(*v, i as $real / 8.0))
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
                    let options = FftOptions::default().axis(1).n(Some(n)).norm(norm);
                    for (op, input) in [
                        (
                            FftExecutor::fft_with
                                as fn(
                                    &mut FftExecutor,
                                    &Tensor,
                                    &FftOptions,
                                    &mut dyn tenferro_tensor::Engine,
                                ) -> _,
                            &z,
                        ),
                        (FftExecutor::ifft_with, &z),
                        (FftExecutor::fft_with, &x),
                        (FftExecutor::rfft_with, &x),
                    ] {
                        let a = op(&mut executor, input, &options, &mut fftw).unwrap();
                        let b = op(&mut executor, input, &options, &mut rustfft).unwrap();
                        assert_eq!(a.shape(), b.shape());
                        for (a, b) in a
                            .as_slice::<$complex>()
                            .unwrap()
                            .iter()
                            .zip(b.as_slice::<$complex>().unwrap())
                        {
                            assert!((*a - *b).norm() < $tol, "{a} != {b}");
                        }
                    }
                    let spectrum = executor.rfft_with(&x, &options, &mut fftw).unwrap();
                    let a = executor.irfft_with(&spectrum, &options, &mut fftw).unwrap();
                    let b = executor
                        .irfft_with(&spectrum, &options, &mut rustfft)
                        .unwrap();
                    for ((a, b), expected) in a
                        .as_slice::<$real>()
                        .unwrap()
                        .iter()
                        .zip(b.as_slice::<$real>().unwrap())
                        .zip(&real)
                    {
                        assert!((a - b).abs() < $tol && (a - expected).abs() < $tol);
                    }
                }
            }
        }
    };
}
parity!(double_precision, f64, Complex64, 1e-12);
parity!(single_precision, f32, Complex32, 2e-6);

#[test]
fn measure_and_threaded_plans_are_reused_and_do_not_modify_input() {
    let Some(provider) = load(FftwPlanning::Measure, NonZeroUsize::new(2).unwrap()) else {
        return;
    };
    let mut engine = CpuEngine::serial();
    provider.install(&mut engine);
    let mut executor = FftExecutor::default();
    let x = Tensor::from_vec_col_major([4], vec![1.0_f64, 0.0, 0.0, 0.0]).unwrap();
    for hits in 0..2 {
        let y = executor
            .rfft_with(&x, &FftOptions::default(), &mut engine)
            .unwrap();
        assert_eq!(
            y.as_slice::<Complex64>().unwrap(),
            &[Complex64::new(1.0, 0.0); 3]
        );
        assert_eq!(x.as_slice::<f64>().unwrap(), &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(executor.cache_stats().entries, 1);
        assert_eq!(executor.cache_stats().hits, hits);
    }
}

#[test]
fn installed_reports_the_current_provider_settings() {
    let mut engine = CpuEngine::serial();
    assert!(Fftw::installed(&engine).is_none());
    engine.set_fft_provider(std::sync::Arc::new(()));
    assert!(Fftw::installed(&engine).is_none());

    for (planning, count) in [(FftwPlanning::Estimate, 1), (FftwPlanning::Measure, 2)] {
        let threads = NonZeroUsize::new(count).unwrap();
        let Some(provider) = load(planning, threads) else {
            return;
        };
        provider.install(&mut engine);
        let installed = Fftw::installed(&engine).unwrap();
        assert_eq!(installed.planning(), planning);
        assert_eq!(installed.threads(), threads);
    }
}

fn fftw_plan_count(engine: &mut CpuEngine) -> usize {
    use tenferro_runtime::{ExecutionEngine, ExtensionCacheSelector};

    let cache = engine.take_extension_caches();
    let entries = cache
        .stats(ExtensionCacheSelector::Cache {
            family_id: tenferro_fft::FFT_EXTENSION_FAMILY_ID,
            cache_name: "fftw-plans",
        })
        .entries;
    engine.restore_extension_caches(cache);
    entries
}

#[test]
fn traced_fft_selects_the_installed_provider() {
    use tenferro_fft::TracedFftOps;
    use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

    let Some(provider) = load(FftwPlanning::Estimate, NonZeroUsize::MIN) else {
        return;
    };
    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major([2], vec![Complex64::new(1.0, 0.0); 2])
        .unwrap();
    let program = GraphCompiler::new()
        .compile(&[&x.fft().unwrap()], &[])
        .unwrap();
    let mut engine = CpuEngine::serial();
    provider.install(&mut engine);
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            tenferro_fft::extension_module::<CpuEngine>(tenferro_cpu::runtime_engine_id().unwrap())
                .unwrap(),
        )
        .unwrap();
    let runtime = builder.build().unwrap();
    let prepared = runtime.prepare(&program, &[], &[engine.target()]).unwrap();
    let y = runtime
        .run(&mut [&mut engine], &prepared, &[])
        .unwrap()
        .pop()
        .unwrap()
        .into_tensor(&mut engine)
        .unwrap();
    assert_eq!(
        y.as_slice::<Complex64>().unwrap(),
        &[Complex64::new(2.0, 0.0), Complex64::new(0.0, 0.0)]
    );
    assert_eq!(fftw_plan_count(&mut engine), 1);
}

#[cfg(feature = "autodiff")]
#[test]
fn eager_in_place_fft_selects_the_installed_provider() {
    use tenferro_ad::EagerRuntime;
    use tenferro_fft::EagerFftOps;

    let Some(provider) = load(FftwPlanning::Estimate, NonZeroUsize::MIN) else {
        return;
    };
    let mut engine = CpuEngine::serial();
    provider.install(&mut engine);
    let runtime = EagerRuntime::new().unwrap();
    let x = runtime
        .constant_from(Tensor::from_vec_col_major([2], vec![Complex64::new(1.0, 0.0); 2]).unwrap())
        .unwrap();
    let y = runtime
        .with_eager_session(&mut engine, |session| {
            Ok::<_, tenferro_ad::Error>(session.fft_in_place(x, &FftOptions::default()))
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        y.value().unwrap().as_slice::<Complex64>().unwrap(),
        &[Complex64::new(2.0, 0.0), Complex64::new(0.0, 0.0)]
    );
    assert_eq!(fftw_plan_count(&mut engine), 1);
}

#[test]
fn threaded_provider_runs_many_lanes_in_parallel_jobs() {
    let Some(provider) = load(FftwPlanning::Estimate, NonZeroUsize::new(2).unwrap()) else {
        return;
    };
    let parallel = || CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    let mut fftw = parallel();
    assert!(
        fftw.num_threads() >= 2,
        "lane-parallel dispatch needs at least two engine threads"
    );
    provider.install(&mut fftw);
    let mut rustfft = parallel();
    // With FFTW installed, `fftw_plans` holds only FFTW plans.
    let mut fftw_plans = FftExecutor::default();
    let mut rustfft_plans = FftExecutor::default();
    // 4096 lanes of length 16 fill every engine thread, so they run as lane jobs
    // with a single-threaded plan; one short lane runs FFTW's threaded plan.
    for shape in [vec![16, 4096], vec![16]] {
        let len = shape.iter().product::<usize>();
        let x = Tensor::from_vec_col_major(
            shape,
            (0..len)
                .map(|i| Complex64::new((i % 7) as f64, (i % 3) as f64))
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let options = FftOptions::default().axis(0);
        let a = fftw_plans.fft_with(&x, &options, &mut fftw).unwrap();
        let b = rustfft_plans.fft_with(&x, &options, &mut rustfft).unwrap();
        for (a, b) in a
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .zip(b.as_slice::<Complex64>().unwrap())
        {
            assert!((*a - *b).norm() < 1e-12, "{a} != {b}");
        }
    }
    assert_eq!(
        fftw_plans.cache_stats().entries,
        2,
        "expected single-threaded and threaded length-16 plans"
    );
}

/// `FftExecutor::{fftn,ifftn}_in_place` (#2985) under the installed provider
/// repeat the pinned numpy values of `tests/fft_in_place.rs`. Skipped with a message when libfftw3 is absent.
#[test]
fn in_place_c2c_under_fftw_matches_pinned_numpy_values() {
    use tenferro_fft::FftnOptions;
    use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};
    let Some(provider) = load(FftwPlanning::Estimate, NonZeroUsize::MIN) else {
        eprintln!("skipping: libfftw3 is not installed");
        return;
    };
    let mut engine = CpuEngine::serial();
    provider.install(&mut engine);
    let mut executor = FftExecutor::default();
    let c = Complex64::new;
    // X = (re + 1j * im).reshape((3, 4), order='F')
    let re = [
        1.0, 2.0, 0.0, -1.0, 0.5, 3.0, -2.0, 1.0, 0.0, 1.5, -0.5, 2.0,
    ];
    let im = [
        0.0, -1.0, 0.5, 2.0, 1.0, 0.0, -1.5, 0.25, 1.0, -2.0, 0.0, 0.75,
    ];
    let x: Vec<_> = re.iter().zip(im).map(|(&r, i)| c(r, i)).collect();
    // numpy.fft.fftn(X).flatten(order='F')
    let fftn = [
        c(7.5, 1.0),
        c(-6.232050807568877, -1.0179491924311228),
        c(-2.767949192431123, -4.482050807568877),
        c(8.25, 0.25),
        c(5.725480947161671, 3.493430139592794),
        c(7.024519052838329, 8.256569860407206),
        c(-3.5, -2.5),
        c(-2.6650635094610964, -7.928203230275509),
        c(1.6650635094610964, 5.928203230275509),
        c(-0.25, -0.75),
        c(-2.024519052838329, -0.475480947161671),
        c(-0.725480947161671, -1.774519052838329),
    ];
    // numpy.fft.ifftn(X).flatten(order='F')
    let ifftn = [
        c(0.625, 0.08333333333333333),
        c(-0.23066243270259357, -0.37350423396407306),
        c(-0.5193375672974063, -0.08482909936926022),
        c(-0.020833333333333332, -0.0625),
        c(-0.060456745596805916, -0.1478765877365274),
        c(-0.16870992106986074, -0.03962341226347258),
        c(-0.29166666666666663, -0.20833333333333331),
        c(0.13875529245509136, 0.49401693585629236),
        c(-0.2220886257884247, -0.660683602522959),
        c(0.6875, 0.020833333333333332),
        c(0.5853765877365273, 0.6880474883672671),
        c(0.47712341226347255, 0.2911191782993995),
    ];
    for (inverse, expected) in [(false, &fftn), (true, &ifftn)] {
        let mut storage = x.clone();
        let view = TypedTensorViewMut::from_slice([3, 4], [1, 3], 0, &mut storage).unwrap();
        let data = TypedTensorWrite::from_view(view).into_tensor_write();
        if inverse {
            executor
                .ifftn_in_place(data, &FftnOptions::default(), &mut engine)
                .unwrap();
        } else {
            executor
                .fftn_in_place(data, &FftnOptions::default(), &mut engine)
                .unwrap();
        }
        for (a, e) in storage.iter().zip(expected.iter()) {
            assert!((a - e).norm() <= 1e-13 * (1.0 + e.norm()), "{a} != {e}");
        }
    }
    // Two lengths (3, 4) in two directions, planned once each by the provider.
    assert_eq!(executor.cache_stats().entries, 4);
}

/// Contiguous (unit-stride) in-place C2C FFTs under FFTW match out-of-place
/// FFTW `_into`, RustFFT in-place, and the round-trip identity across serial,
/// threaded-plan and parallel-lane execution.
#[test]
fn contiguous_in_place_c2c_under_fftw_matches_scratch_and_rustfft() {
    use tenferro_tensor::{Dest, TypedTensorViewMut, TypedTensorWrite};

    let Some(serial_provider) = load(FftwPlanning::Estimate, NonZeroUsize::MIN) else {
        eprintln!("skipping: libfftw3 is not installed");
        return;
    };
    let Some(threaded_provider) = load(FftwPlanning::Estimate, NonZeroUsize::new(2).unwrap())
    else {
        return;
    };

    let mut fftw_serial = CpuEngine::serial();
    serial_provider.install(&mut fftw_serial);
    let mut fftw_threaded = CpuEngine::serial();
    threaded_provider.install(&mut fftw_threaded);
    let mut fftw_team = CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    threaded_provider.install(&mut fftw_team);
    let mut rustfft = CpuEngine::serial();

    let shape = [1usize, 32, 1024];
    let strides = [1isize, 1, 32];
    let count = 32 * 1024;
    let ramp32: Vec<Complex32> = (0..count)
        .map(|i| {
            Complex32::new(
                ((i * 7) % 13) as f32 / 4.0 - 1.5,
                ((i * 5) % 11) as f32 / 8.0 - 0.5,
            )
        })
        .collect();
    let x32 = Tensor::from_vec_col_major(shape, ramp32.clone()).unwrap();
    let sentinel = Complex32::new(-77.5, 33.25);

    for fftw_engine in [&mut fftw_serial, &mut fftw_threaded, &mut fftw_team] {
        let mut fftw_exec = FftExecutor::default();
        let mut rustfft_exec = FftExecutor::default();
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let opts = FftOptions::default().axis(1).norm(norm);
            let mut into_out =
                Tensor::from_vec_col_major(shape, vec![Complex32::new(0.0, 0.0); count]).unwrap();
            fftw_exec
                .fft_into(&x32, &opts, fftw_engine, Dest::overwrite(&mut into_out))
                .unwrap();

            let mut rustfft_buf = ramp32.clone();
            let view = TypedTensorViewMut::from_slice(shape, strides, 0, &mut rustfft_buf).unwrap();
            rustfft_exec
                .fft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    &opts,
                    &mut rustfft,
                )
                .unwrap();

            let mut storage = vec![sentinel; 2];
            storage.extend_from_slice(&ramp32);
            storage.extend([sentinel; 2]);
            let view = TypedTensorViewMut::from_slice(shape, strides, 2, &mut storage).unwrap();
            fftw_exec
                .fft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    &opts,
                    fftw_engine,
                )
                .unwrap();
            assert_eq!(&storage[..2], &[sentinel; 2]);
            assert_eq!(&storage[2 + count..], &[sentinel; 2]);
            let actual = &storage[2..2 + count];
            for ((a, e_into), e_rustfft) in actual
                .iter()
                .zip(into_out.as_slice::<Complex32>().unwrap())
                .zip(&rustfft_buf)
            {
                assert!(
                    (a - e_into).norm() <= 1e-5 * (1.0 + e_into.norm()),
                    "fftw direct vs fftw into ({norm:?}): {a} != {e_into}"
                );
                assert!(
                    (a - e_rustfft).norm() <= 2e-5 * (1.0 + e_rustfft.norm()),
                    "fftw direct vs rustfft direct ({norm:?}): {a} != {e_rustfft}"
                );
            }

            let view = TypedTensorViewMut::from_slice(shape, strides, 2, &mut storage).unwrap();
            fftw_exec
                .ifft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    &opts,
                    fftw_engine,
                )
                .unwrap();
            assert_eq!(&storage[..2], &[sentinel; 2]);
            assert_eq!(&storage[2 + count..], &[sentinel; 2]);
            for (a, orig) in storage[2..2 + count].iter().zip(&ramp32) {
                assert!(
                    (a - orig).norm() <= 1e-5 * (1.0 + orig.norm()),
                    "fftw round-trip ({norm:?}): {a} != {orig}"
                );
            }
        }
    }
}

const R2R_KINDS: [tenferro_fft::R2rKind; 8] = {
    use tenferro_fft::R2rKind::*;
    [DctI, DctII, DctIII, DctIV, DstI, DstII, DstIII, DstIV]
};

/// Values of `tensor` as complex numbers, for comparisons across dtypes.
fn values(tensor: &Tensor) -> Vec<Complex64> {
    use tenferro_tensor::DType;
    match tensor.dtype() {
        DType::F64 => tensor
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|v| Complex64::new(*v, 0.0))
            .collect(),
        DType::F32 => tensor
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|v| Complex64::new(f64::from(*v), 0.0))
            .collect(),
        DType::C64 => tensor.as_slice::<Complex64>().unwrap().to_vec(),
        DType::C32 => tensor
            .as_slice::<Complex32>()
            .unwrap()
            .iter()
            .map(|v| Complex64::new(f64::from(v.re), f64::from(v.im)))
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn assert_close(actual: &Tensor, expected: &Tensor, tol: f64, ctx: &str) {
    assert_eq!(actual.shape(), expected.shape(), "{ctx}");
    assert_eq!(actual.dtype(), expected.dtype(), "{ctx}");
    for (a, e) in values(actual).iter().zip(values(expected)) {
        assert!(
            (a - e).norm() <= tol * (1.0 + e.norm()),
            "{ctx}: {a} != {e}"
        );
    }
}

/// Every R2R kind and DHT, through FFTW, against the RustFFT path, for f32,
/// f64, C32 and C64 input, both axes (contiguous and strided lanes), both
/// norms, lengths from the minimum up, and cropping and zero padding.
#[test]
fn fftw_r2r_and_dht_match_the_rustfft_path() {
    use tenferro_fft::{DhtOptions, FftOps, R2rKind, R2rNorm, R2rOptions};

    let Some(provider) = load(FftwPlanning::Estimate, NonZeroUsize::MIN) else {
        return;
    };
    let mut fftw = CpuEngine::serial();
    provider.install(&mut fftw);
    let mut rustfft = CpuEngine::serial();
    for len in [1usize, 2, 3, 5, 8] {
        let count = 3 * len;
        let real: Vec<f64> = (0..count)
            .map(|i| ((i * 7 % 11) as f64 - 4.0) / 3.0)
            .collect();
        let complex: Vec<Complex64> = real
            .iter()
            .enumerate()
            .map(|(i, v)| Complex64::new(*v, (i % 5) as f64 / 4.0 - 0.5))
            .collect();
        let inputs = [
            (
                Tensor::from_vec_col_major([3, len], real.clone()).unwrap(),
                1e-12,
            ),
            (
                Tensor::from_vec_col_major(
                    [3, len],
                    real.iter().map(|v| *v as f32).collect::<Vec<_>>(),
                )
                .unwrap(),
                2e-5,
            ),
            (
                Tensor::from_vec_col_major([3, len], complex.clone()).unwrap(),
                1e-12,
            ),
            (
                Tensor::from_vec_col_major(
                    [3, len],
                    complex
                        .iter()
                        .map(|v| Complex32::new(v.re as f32, v.im as f32))
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
                2e-5,
            ),
        ];
        for (x, tol) in &inputs {
            for axis in [0isize, 1] {
                let axis_len = if axis == 0 { 3 } else { len };
                for n in [None, Some(axis_len + 1), Some(axis_len.max(3) - 1)] {
                    for norm in [R2rNorm::None, R2rNorm::Inverse] {
                        let ctx = format!("{:?} len {len} axis {axis} n {n:?} {norm:?}", x.dtype());
                        let transform_len = n.unwrap_or(axis_len);
                        for kind in R2R_KINDS {
                            if kind == R2rKind::DctI && transform_len < 2 {
                                continue;
                            }
                            let options =
                                R2rOptions::default().kind(kind).axis(axis).n(n).norm(norm);
                            assert_close(
                                &x.r2r_with(&options, &mut fftw).unwrap(),
                                &x.r2r_with(&options, &mut rustfft).unwrap(),
                                *tol,
                                &format!("{ctx} {kind:?}"),
                            );
                        }
                        let options = DhtOptions::default().axis(axis).n(n).norm(norm);
                        assert_close(
                            &x.dht_with(&options, &mut fftw).unwrap(),
                            &x.dht_with(&options, &mut rustfft).unwrap(),
                            *tol,
                            &format!("{ctx} Dht"),
                        );
                    }
                }
            }
        }
    }
}

/// FFTW's unnormalized definitions on hand-computed values, and the DCT-I
/// length rule.
#[test]
fn fftw_r2r_and_dht_match_pinned_values() {
    use tenferro_fft::{DhtOptions, FftOps, R2rKind, R2rOptions};
    use tenferro_tensor::{ErrorKind, ValidationKind};

    let Some(provider) = load(FftwPlanning::Estimate, NonZeroUsize::MIN) else {
        return;
    };
    let mut engine = CpuEngine::serial();
    provider.install(&mut engine);
    let r2r = |data: Vec<f64>, kind: R2rKind, engine: &mut CpuEngine| {
        let len = data.len();
        Tensor::from_vec_col_major([len], data)
            .unwrap()
            .r2r_with(&R2rOptions::default().kind(kind), engine)
    };
    let root3 = 3.0_f64.sqrt();
    for (data, kind, expected) in [
        // y_k = x_0 + (-1)^k x_{n-1} + 2 sum_{j=1}^{n-2} x_j cos(pi j k / (n - 1))
        (vec![1.0, 2.0, 3.0], R2rKind::DctI, vec![8.0, -2.0, 0.0]),
        // y_k = 2 sum_j x_j sin(pi (j + 1)(k + 1) / (n + 1))
        (vec![1.0, 2.0], R2rKind::DstI, vec![3.0 * root3, -root3]),
        // y_k = 2 sum_j x_j cos(pi (j + 1/2) k / n), here of a constant
        (vec![1.0; 4], R2rKind::DctII, vec![8.0, 0.0, 0.0, 0.0]),
        // length 1: DCT-II/III double, DCT-IV gives 2 cos(pi/4) x, DST-III x
        (vec![1.5], R2rKind::DctII, vec![3.0]),
        (vec![1.5], R2rKind::DctIII, vec![1.5]),
        (
            vec![1.5],
            R2rKind::DctIV,
            vec![3.0 * std::f64::consts::FRAC_1_SQRT_2],
        ),
        (vec![1.5], R2rKind::DstIII, vec![1.5]),
    ] {
        let y = r2r(data.clone(), kind, &mut engine).unwrap();
        for (a, e) in y.as_slice::<f64>().unwrap().iter().zip(&expected) {
            assert!(
                (a - e).abs() <= 1e-14 * (1.0 + e.abs()),
                "{kind:?} of {data:?}: {a} != {e}"
            );
        }
    }
    // H_k = sum_j x_j (cos + sin)(2 pi j k / n)
    let y = Tensor::from_vec_col_major([4], vec![1.0_f64, 2.0, 3.0, 4.0])
        .unwrap()
        .dht_with(&DhtOptions::default(), &mut engine)
        .unwrap();
    for (a, e) in y
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip([10.0, -4.0, -2.0, 0.0])
    {
        assert!((a - e).abs() <= 1e-14 * (1.0 + e.abs()), "DHT: {a} != {e}");
    }
    assert_eq!(
        r2r(vec![1.0], R2rKind::DctI, &mut engine)
            .unwrap_err()
            .kind(),
        ErrorKind::Validation(ValidationKind::InvalidArgument)
    );
}

/// One plan per kind, length and precision in the executor's cache:
/// `R2rNorm::None` and `Inverse` share it, repeated calls reuse it, and the
/// input is not modified. (A one-shot `FftOps` call plans into a cache owned
/// by that call, so it leaves nothing behind to count.)
#[test]
fn fftw_r2r_plans_are_cached_per_kind_and_length() {
    use tenferro_fft::{DhtOptions, R2rKind, R2rNorm, R2rOptions};

    let Some(provider) = load(FftwPlanning::Measure, NonZeroUsize::MIN) else {
        return;
    };
    let mut engine = CpuEngine::serial();
    provider.install(&mut engine);
    let mut executor = FftExecutor::default();
    let data: Vec<f64> = (0..6).map(|i| i as f64 - 2.5).collect();
    let x = Tensor::from_vec_col_major([6], data.clone()).unwrap();
    let dct2 = R2rOptions::default().kind(R2rKind::DctII);
    let first = executor.r2r_with(&x, &dct2, &mut engine).unwrap();
    assert_eq!(executor.cache_stats().entries, 1);
    assert_eq!(executor.cache_stats().hits, 0);
    let scaled = executor
        .r2r_with(&x, &dct2.norm(R2rNorm::Inverse), &mut engine)
        .unwrap();
    assert_eq!(executor.cache_stats().entries, 1);
    assert_eq!(executor.cache_stats().hits, 1);
    for (a, b) in first
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(scaled.as_slice::<f64>().unwrap())
    {
        // DCT-II's logical DFT length is 2n.
        assert!(
            (a / 12.0 - b).abs() <= 1e-15 * (1.0 + b.abs()),
            "{a} / 12 != {b}"
        );
    }
    assert_eq!(
        executor
            .r2r_with(&x, &dct2, &mut engine)
            .unwrap()
            .as_slice::<f64>()
            .unwrap(),
        first.as_slice::<f64>().unwrap()
    );
    assert_eq!(x.as_slice::<f64>().unwrap(), data.as_slice());
    assert_eq!(executor.cache_stats().entries, 1);
    assert_eq!(executor.cache_stats().hits, 2);
    executor
        .r2r_with(
            &x,
            &R2rOptions::default().kind(R2rKind::DctIII),
            &mut engine,
        )
        .unwrap();
    assert_eq!(executor.cache_stats().entries, 2);
    executor
        .r2r_with(&x, &dct2.n(Some(5)), &mut engine)
        .unwrap();
    assert_eq!(executor.cache_stats().entries, 3);
    executor
        .dht_with(&x, &DhtOptions::default(), &mut engine)
        .unwrap();
    assert_eq!(executor.cache_stats().entries, 4);
    let x32 = Tensor::from_vec_col_major([6], data.iter().map(|v| *v as f32).collect::<Vec<_>>())
        .unwrap();
    executor.r2r_with(&x32, &dct2, &mut engine).unwrap();
    assert_eq!(executor.cache_stats().entries, 5);
    assert_eq!(executor.cache_stats().hits, 2);
    // Nothing went to the engine's own store.
    assert_eq!(fftw_plan_count(&mut engine), 0);
}

/// Threaded FFTW plans on a serial engine, lane jobs on a team engine, the
/// executor's `_into`, and the traced path all give the RustFFT values.
#[test]
fn fftw_r2r_on_every_surface_and_threading_matches_rustfft() {
    use tenferro_fft::{
        DhtnOptions, FftOps, R2rKind, R2rNorm, R2rOptions, R2rnOptions, TracedFftOps,
    };
    use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};
    use tenferro_tensor::Dest;

    let Some(threaded) = load(FftwPlanning::Estimate, NonZeroUsize::new(2).unwrap()) else {
        return;
    };
    let mut rustfft = CpuEngine::serial();
    let shape = [16usize, 4096];
    let data: Vec<f64> = (0..shape[0] * shape[1])
        .map(|i| ((i * 13 % 17) as f64 - 8.0) / 9.0)
        .collect();
    let x = Tensor::from_vec_col_major(shape, data.clone()).unwrap();
    let options = R2rOptions::default()
        .kind(R2rKind::DstII)
        .axis(0)
        .norm(R2rNorm::Inverse);
    let expected = x.r2r_with(&options, &mut rustfft).unwrap();

    // A serial engine runs threaded plans; a team engine runs lane jobs.
    let mut serial = CpuEngine::serial();
    threaded.install(&mut serial);
    assert_close(
        &x.r2r_with(&options, &mut serial).unwrap(),
        &expected,
        1e-12,
        "threaded plans",
    );
    let mut team = CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    threaded.install(&mut team);
    assert_close(
        &x.r2r_with(&options, &mut team).unwrap(),
        &expected,
        1e-12,
        "lane jobs",
    );

    let mut executor = FftExecutor::default();
    let mut dst = Tensor::from_vec_col_major(shape, vec![77.0_f64; data.len()]).unwrap();
    executor
        .r2r_into(&x, &options, &mut serial, Dest::overwrite(&mut dst))
        .unwrap();
    assert_close(&dst, &expected, 1e-12, "r2r_into");
    let small = Tensor::from_vec_col_major([4, 4], data[..16].to_vec()).unwrap();
    let mut dst = Tensor::from_vec_col_major([4, 4], vec![77.0_f64; 16]).unwrap();
    executor
        .dhtn_into(
            &small,
            &DhtnOptions::default(),
            &mut serial,
            Dest::overwrite(&mut dst),
        )
        .unwrap();
    assert_close(
        &dst,
        &small
            .dhtn_with(&DhtnOptions::default(), &mut rustfft)
            .unwrap(),
        1e-12,
        "dhtn_into",
    );
    assert_close(
        &small
            .r2rn_with(&R2rnOptions::default(), &mut serial)
            .unwrap(),
        &small
            .r2rn_with(&R2rnOptions::default(), &mut rustfft)
            .unwrap(),
        1e-12,
        "r2rn",
    );

    let trace = TraceContext::new();
    let tx = trace
        .from_vec_col_major([4, 4], data[..16].to_vec())
        .unwrap();
    let program = GraphCompiler::new()
        .compile(&[&tx.r2r().unwrap()], &[])
        .unwrap();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&serial).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            tenferro_fft::extension_module::<CpuEngine>(tenferro_cpu::runtime_engine_id().unwrap())
                .unwrap(),
        )
        .unwrap();
    let runtime = builder.build().unwrap();
    let prepared = runtime.prepare(&program, &[], &[serial.target()]).unwrap();
    let traced = runtime.run(&mut [&mut serial], &prepared, &[]).unwrap();
    assert_close(
        &traced.into_iter().next().unwrap().into_owned().unwrap(),
        &small
            .r2r_with(&R2rOptions::default(), &mut rustfft)
            .unwrap(),
        1e-12,
        "traced r2r",
    );
}

/// Borrowed in-place R2R (all 8 DCT/DST kinds) and DHT under serial FFTW,
/// threaded FFTW, and parallel-lane team engines: matches `_into` and RustFFT
/// across F32/F64/C32/C64, leading and strided axes, offset views with
/// sentinels, length-1 (including DHT bit preservation), and populates the
/// executor's `fftw-plans` cache without touching `rustfft-plans`.
#[test]
fn fftw_r2r_and_dht_in_place_match_into_rustfft_and_use_native_plans() {
    use tenferro_fft::{DhtOptions, R2rKind, R2rNorm, R2rOptions};
    use tenferro_tensor::{Dest, TensorWrite, TypedTensorViewMut, TypedTensorWrite};

    let Some(serial_provider) = load(FftwPlanning::Estimate, NonZeroUsize::MIN) else {
        return;
    };
    let Some(threaded_provider) = load(FftwPlanning::Estimate, NonZeroUsize::new(2).unwrap())
    else {
        return;
    };

    let mut fftw_serial = CpuEngine::serial();
    serial_provider.install(&mut fftw_serial);
    let mut fftw_threaded = CpuEngine::serial();
    threaded_provider.install(&mut fftw_threaded);
    let mut fftw_team = CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    threaded_provider.install(&mut fftw_team);
    let mut rustfft = CpuEngine::serial();

    // 1. All 8 R2R kinds + DHT across F64, F32, C64, C32, lengths 1, 5, 8, unit-stride & strided.
    let mut fftw_exec = FftExecutor::default();
    let mut rustfft_exec = FftExecutor::default();
    for len in [1usize, 5, 8] {
        let count = 3 * len;
        let real64: Vec<f64> = (0..count)
            .map(|i| ((i * 7 % 11) as f64 - 4.0) / 3.0)
            .collect();
        let real32: Vec<f32> = real64.iter().map(|&v| v as f32).collect();
        let comp64: Vec<Complex64> = real64
            .iter()
            .enumerate()
            .map(|(i, &v)| Complex64::new(v, (i % 5) as f64 / 4.0 - 0.5))
            .collect();
        let comp32: Vec<Complex32> = comp64
            .iter()
            .map(|v| Complex32::new(v.re as f32, v.im as f32))
            .collect();
        let inputs = [
            (Tensor::from_vec_col_major([3, len], real64).unwrap(), 1e-12),
            (Tensor::from_vec_col_major([3, len], real32).unwrap(), 2e-5),
            (Tensor::from_vec_col_major([3, len], comp64).unwrap(), 1e-12),
            (Tensor::from_vec_col_major([3, len], comp32).unwrap(), 2e-5),
        ];
        for (x, tol) in &inputs {
            for axis in [0isize, 1] {
                let axis_len = if axis == 0 { 3 } else { len };
                for norm in [R2rNorm::None, R2rNorm::Inverse] {
                    for kind in R2R_KINDS {
                        if kind == R2rKind::DctI && axis_len < 2 {
                            continue;
                        }
                        let opts = R2rOptions::default().kind(kind).axis(axis).norm(norm);
                        let mut fftw_ip = x.duplicate().unwrap();
                        fftw_exec
                            .r2r_in_place(
                                TensorWrite::from_tensor(&mut fftw_ip),
                                &opts,
                                &mut fftw_serial,
                            )
                            .unwrap();
                        let mut rust_ip = x.duplicate().unwrap();
                        rustfft_exec
                            .r2r_in_place(
                                TensorWrite::from_tensor(&mut rust_ip),
                                &opts,
                                &mut rustfft,
                            )
                            .unwrap();
                        assert_close(
                            &fftw_ip,
                            &rust_ip,
                            *tol,
                            &format!(
                                "fftw in-place {:?} {kind:?} len={len} axis={axis} {norm:?}",
                                x.dtype()
                            ),
                        );
                    }
                    let dht_opts = DhtOptions::default().axis(axis).norm(norm);
                    let mut fftw_ip = x.duplicate().unwrap();
                    fftw_exec
                        .dht_in_place(
                            TensorWrite::from_tensor(&mut fftw_ip),
                            &dht_opts,
                            &mut fftw_serial,
                        )
                        .unwrap();
                    let mut rust_ip = x.duplicate().unwrap();
                    rustfft_exec
                        .dht_in_place(
                            TensorWrite::from_tensor(&mut rust_ip),
                            &dht_opts,
                            &mut rustfft,
                        )
                        .unwrap();
                    assert_close(
                        &fftw_ip,
                        &rust_ip,
                        *tol,
                        &format!(
                            "fftw in-place {:?} DHT len={len} axis={axis} {norm:?}",
                            x.dtype()
                        ),
                    );
                }
            }
        }
    }

    // 2. Native FFTW plan caching: fresh executor records plans in `fftw-plans` and
    //    reuses one plan across `R2rNorm::None` and `R2rNorm::Inverse`.
    let mut cache_exec = FftExecutor::default();
    let mut buf64 = Tensor::from_vec_col_major([16], vec![1.0_f64; 16]).unwrap();
    let mut buf32 = Tensor::from_vec_col_major([16], vec![1.0_f32; 16]).unwrap();
    let dct2 = R2rOptions::default().kind(R2rKind::DctII);
    cache_exec
        .r2r_in_place(
            TensorWrite::from_tensor(&mut buf64),
            &dct2,
            &mut fftw_serial,
        )
        .unwrap();
    assert_eq!(cache_exec.cache_stats().entries, 1);
    assert_eq!(cache_exec.cache_stats().hits, 0);
    cache_exec
        .r2r_in_place(
            TensorWrite::from_tensor(&mut buf64),
            &dct2.norm(R2rNorm::Inverse),
            &mut fftw_serial,
        )
        .unwrap();
    assert_eq!(cache_exec.cache_stats().entries, 1);
    assert_eq!(cache_exec.cache_stats().hits, 1);
    cache_exec
        .r2r_in_place(
            TensorWrite::from_tensor(&mut buf32),
            &dct2,
            &mut fftw_serial,
        )
        .unwrap();
    assert_eq!(cache_exec.cache_stats().entries, 2);
    cache_exec
        .dht_in_place(
            TensorWrite::from_tensor(&mut buf64),
            &DhtOptions::default(),
            &mut fftw_serial,
        )
        .unwrap();
    assert_eq!(cache_exec.cache_stats().entries, 3);
    // Nothing went to the engine's own store.
    assert_eq!(fftw_plan_count(&mut fftw_serial), 0);

    // 3. Length-1 DHT preserves -0.0 and NaN payload bits under FFTW too.
    let nan = f64::from_bits(0x7ff8_0000_0000_0077);
    let special = vec![-0.0_f64, nan, 2.5];
    let mut t_special = Tensor::from_vec_col_major([1, 3], special.clone()).unwrap();
    cache_exec
        .dht_in_place(
            TensorWrite::from_tensor(&mut t_special),
            &DhtOptions::default().axis(0).norm(R2rNorm::Inverse),
            &mut fftw_serial,
        )
        .unwrap();
    assert_eq!(
        t_special
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        special.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // 4. Parallel multi-job & threaded FFTW on leading [32, 2048] axis 0 and
    //    strided [128, 32, 16] axis 1 with offset views and sentinels.
    let sentinel = -88.25_f64;
    for (shape, strides, axis) in [
        (&[32usize, 2048][..], &[1isize, 32][..], 0isize),
        (&[128, 32, 16][..], &[1, 128, 4096][..], 1isize),
    ] {
        let count: usize = shape.iter().product();
        let data: Vec<f64> = (0..count)
            .map(|i| ((i * 13 % 17) as f64 - 8.0) / 9.0)
            .collect();
        let x = Tensor::from_vec_col_major(shape.to_vec(), data.clone()).unwrap();
        let opts = R2rOptions::default()
            .kind(R2rKind::DstII)
            .axis(axis)
            .norm(R2rNorm::Inverse);
        let mut expected =
            Tensor::from_vec_col_major(shape.to_vec(), vec![0.0_f64; count]).unwrap();
        rustfft_exec
            .r2r_into(&x, &opts, &mut rustfft, Dest::overwrite(&mut expected))
            .unwrap();

        for engine in [&mut fftw_serial, &mut fftw_threaded, &mut fftw_team] {
            let mut exec = FftExecutor::default();
            let mut storage = vec![sentinel; 2];
            storage.extend_from_slice(&data);
            storage.extend([sentinel; 3]);
            let view = TypedTensorViewMut::from_slice(shape, strides, 2, &mut storage).unwrap();
            exec.r2r_in_place(
                TypedTensorWrite::from_view(view).into_tensor_write(),
                &opts,
                engine,
            )
            .unwrap();
            assert_eq!(&storage[..2], &[sentinel; 2]);
            assert_eq!(&storage[2 + count..], &[sentinel; 3]);
            for (&a, &e) in storage[2..2 + count]
                .iter()
                .zip(expected.as_slice::<f64>().unwrap())
            {
                assert!(
                    (a - e).abs() <= 1e-12 * (1.0 + e.abs()),
                    "fftw parallel/threaded r2r_in_place shape={shape:?} axis={axis}: {a} != {e}"
                );
            }
        }
    }
}
