//! `FftExecutor::{fftn,ifftn,fft,ifft}_in_place` (#2985) against the FFTW
//! definitions, the out-of-place `_into` forms, and the validation contract.
//!
//! Definitions (FFTW, per transformed axis of length `N`):
//! forward `y[k] = s * sum_n x[n] exp(-2 pi i n k / N)`, inverse
//! `x[n] = s * sum_k y[k] exp(+2 pi i n k / N)`. With the default
//! `FftNorm::Backward`, `s = 1` forward and `s = 1 / N` inverse; `Forward`
//! swaps them and `Ortho` uses `1 / sqrt(N)` both ways. The pinned values come
//! from numpy 2.0.2 (`numpy.fft`, whose definitions are FFTW's), printed with
//! `repr` and flattened in column-major (`order='F'`) to match tenferro.

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftExecutor, FftNorm, FftOptions, FftnOptions};
use tenferro_tensor::{Dest, ErrorKind, Tensor, TensorWrite, TypedTensorViewMut, TypedTensorWrite};

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// The 3x4 grid `X`, column-major:
/// `re = [1, 2, 0, -1, 0.5, 3, -2, 1, 0, 1.5, -0.5, 2]`,
/// `im = [0, -1, 0.5, 2, 1, 0, -1.5, 0.25, 1, -2, 0, 0.75]`,
/// `X = (re + 1j * im).reshape((3, 4), order='F')`.
fn grid() -> Vec<Complex64> {
    let re = [
        1.0, 2.0, 0.0, -1.0, 0.5, 3.0, -2.0, 1.0, 0.0, 1.5, -0.5, 2.0,
    ];
    let im = [
        0.0, -1.0, 0.5, 2.0, 1.0, 0.0, -1.5, 0.25, 1.0, -2.0, 0.0, 0.75,
    ];
    re.iter().zip(im).map(|(&r, i)| c(r, i)).collect()
}

/// `numpy.fft.fftn(X).flatten(order='F')`
const FFTN_BACKWARD: [(f64, f64); 12] = [
    (7.5, 1.0),
    (-6.232050807568877, -1.0179491924311228),
    (-2.767949192431123, -4.482050807568877),
    (8.25, 0.25),
    (5.725480947161671, 3.493430139592794),
    (7.024519052838329, 8.256569860407206),
    (-3.5, -2.5),
    (-2.6650635094610964, -7.928203230275509),
    (1.6650635094610964, 5.928203230275509),
    (-0.25, -0.75),
    (-2.024519052838329, -0.475480947161671),
    (-0.725480947161671, -1.774519052838329),
];

/// `numpy.fft.ifftn(X).flatten(order='F')` (carries the `1/12` factor)
const IFFTN_BACKWARD: [(f64, f64); 12] = [
    (0.625, 0.08333333333333333),
    (-0.23066243270259357, -0.37350423396407306),
    (-0.5193375672974063, -0.08482909936926022),
    (-0.020833333333333332, -0.0625),
    (-0.060456745596805916, -0.1478765877365274),
    (-0.16870992106986074, -0.03962341226347258),
    (-0.29166666666666663, -0.20833333333333331),
    (0.13875529245509136, 0.49401693585629236),
    (-0.2220886257884247, -0.660683602522959),
    (0.6875, 0.020833333333333332),
    (0.5853765877365273, 0.6880474883672671),
    (0.47712341226347255, 0.2911191782993995),
];

/// `numpy.fft.fftn(X, norm='ortho').flatten(order='F')`
const FFTN_ORTHO: [(f64, f64); 12] = [
    (2.165063509461097, 0.2886751345948129),
    (-1.799038105676658, -0.2938566201357355),
    (-0.7990381056766581, -1.2938566201357355),
    (2.3815698604072066, 0.07216878364870323),
    (1.6528039830419323, 1.0084664157445258),
    (2.0278039830419323, 2.383466415744526),
    (-1.0103629710818451, -0.7216878364870323),
    (-0.7693375672974064, -2.288675134594813),
    (0.48066243270259357, 1.7113248654051871),
    (-0.07216878364870323, -0.2165063509461097),
    (-0.5844283100678678, -0.1372595264191645),
    (-0.20942831006786775, -0.5122595264191646),
];

/// `numpy.fft.ifftn(X, norm='forward').flatten(order='F')` (no `1/N`)
const IFFTN_FORWARD: [(f64, f64); 12] = [
    (7.5, 1.0),
    (-2.767949192431123, -4.482050807568877),
    (-6.232050807568877, -1.0179491924311228),
    (-0.25, -0.75),
    (-0.725480947161671, -1.774519052838329),
    (-2.024519052838329, -0.475480947161671),
    (-3.5, -2.5),
    (1.6650635094610964, 5.928203230275509),
    (-2.6650635094610964, -7.928203230275509),
    (8.25, 0.25),
    (7.024519052838329, 8.256569860407206),
    (5.725480947161671, 3.493430139592794),
];

/// `x7 = [1, -0.5, 2, 0.25, -1, 3, 0.5] + 1j * [0, 1, -1, 0.5, 2, -0.25, 0]`
fn odd_input() -> Vec<Complex64> {
    let re = [1.0, -0.5, 2.0, 0.25, -1.0, 3.0, 0.5];
    let im = [0.0, 1.0, -1.0, 0.5, 2.0, -0.25, 0.0];
    re.iter().zip(im).map(|(&r, i)| c(r, i)).collect()
}

/// `numpy.fft.fft(x7)`
const FFT7: [(f64, f64); 7] = [
    (5.25, 2.25),
    (-0.03706807919943278, -0.13637647969901545),
    (-1.4993737506841085, 3.9807481817178463),
    (3.8422051924567486, -3.8032410886943735),
    (4.726474227065059, -0.6700258215388708),
    (-6.445549631128182, 0.9440811294192406),
    (1.1633120414899176, -2.565185921204827),
];

/// `numpy.fft.fft(x5)` with
/// `x5 = [1, 2, -1, 0.5, 0] + 1j * [0.5, 0, 1, -1, 2]` (exact in f32)
const FFT5: [(f64, f64); 5] = [
    (2.5, 2.5),
    (1.2959999579320078, 0.09759883459829766),
    (-3.8502260231126217, -3.720189267777571),
    (2.3051410512378845, 1.4841212902777814),
    (2.7490850139427296, 2.138469142901492),
];

fn pinned(values: &[(f64, f64)]) -> Vec<Complex64> {
    values.iter().map(|&(re, im)| c(re, im)).collect()
}

#[track_caller]
fn assert_close(actual: &[Complex64], expected: &[Complex64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).norm() <= tol * (1.0 + e.norm()),
            "element {index}: {a} != {e}"
        );
    }
}

/// The FFTW forward/inverse definition evaluated directly on a column-major
/// grid, transforming every axis: an oracle independent of any FFT library.
fn direct_dft(values: &[Complex64], shape: &[usize], inverse: bool) -> Vec<Complex64> {
    let sign = if inverse { 1.0 } else { -1.0 };
    let count = values.len();
    let index = |mut flat: usize| {
        shape
            .iter()
            .map(|&n| {
                let i = flat % n;
                flat /= n;
                i
            })
            .collect::<Vec<_>>()
    };
    let total: usize = shape.iter().product();
    let scale = if inverse { 1.0 / total as f64 } else { 1.0 };
    (0..count)
        .map(|k| {
            let k = index(k);
            (0..count)
                .map(|n| {
                    let phase: f64 = index(n)
                        .iter()
                        .zip(&k)
                        .zip(shape)
                        .map(|((&n, &k), &len)| (n * k % len) as f64 / len as f64)
                        .sum();
                    values[n]
                        * Complex64::from_polar(1.0, sign * 2.0 * std::f64::consts::PI * phase)
                })
                .sum::<Complex64>()
                * scale
        })
        .collect()
}

fn run_n(
    values: &[Complex64],
    shape: &[usize],
    options: &FftnOptions,
    inverse: bool,
) -> Vec<Complex64> {
    let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), values.to_vec()).unwrap();
    let mut executor = FftExecutor::default();
    let mut engine = CpuEngine::serial();
    let data = TensorWrite::from_tensor(&mut tensor);
    if inverse {
        executor.ifftn_in_place(data, options, &mut engine).unwrap();
    } else {
        executor.fftn_in_place(data, options, &mut engine).unwrap();
    }
    tensor.as_slice::<Complex64>().unwrap().to_vec()
}

#[test]
fn fftn_in_place_matches_numpy_fftn_and_the_fftw_definition() {
    let x = grid();
    let y = run_n(&x, &[3, 4], &FftnOptions::default(), false);
    assert_close(&y, &pinned(&FFTN_BACKWARD), 1e-14);
    assert_close(&y, &direct_dft(&x, &[3, 4], false), 1e-13);
}

#[test]
fn ifftn_in_place_matches_numpy_ifftn_with_the_one_over_n_factor() {
    let x = grid();
    let y = run_n(&x, &[3, 4], &FftnOptions::default(), true);
    assert_close(&y, &pinned(&IFFTN_BACKWARD), 1e-14);
    assert_close(&y, &direct_dft(&x, &[3, 4], true), 1e-13);
    // Backward normalization: the inverse alone carries 1/N, so the DC term is the mean.
    let mean = x.iter().sum::<Complex64>() / 12.0;
    assert!((y[0] - mean).norm() < 1e-15, "{} != {mean}", y[0]);
}

#[test]
fn every_norm_matches_numpy() {
    let x = grid();
    let ortho = run_n(
        &x,
        &[3, 4],
        &FftnOptions::default().norm(FftNorm::Ortho),
        false,
    );
    assert_close(&ortho, &pinned(&FFTN_ORTHO), 1e-14);
    let forward = run_n(
        &x,
        &[3, 4],
        &FftnOptions::default().norm(FftNorm::Forward),
        true,
    );
    assert_close(&forward, &pinned(&IFFTN_FORWARD), 1e-14);
    // `Forward` puts 1/N on the forward transform.
    let scaled = run_n(
        &x,
        &[3, 4],
        &FftnOptions::default().norm(FftNorm::Forward),
        false,
    );
    let expected: Vec<_> = pinned(&FFTN_BACKWARD).iter().map(|v| v / 12.0).collect();
    assert_close(&scaled, &expected, 1e-14);
}

#[test]
fn complex32_fft_in_place_matches_numpy() {
    let re = [1.0_f32, 2.0, -1.0, 0.5, 0.0];
    let im = [0.5_f32, 0.0, 1.0, -1.0, 2.0];
    let x: Vec<_> = re
        .iter()
        .zip(im)
        .map(|(&r, i)| Complex32::new(r, i))
        .collect();
    let mut tensor = Tensor::from_vec_col_major([5], x.clone()).unwrap();
    let mut executor = FftExecutor::default();
    let mut engine = CpuEngine::serial();
    executor
        .fft_in_place(
            TensorWrite::from_tensor(&mut tensor),
            &FftOptions::default(),
            &mut engine,
        )
        .unwrap();
    let y: Vec<_> = tensor
        .as_slice::<Complex32>()
        .unwrap()
        .iter()
        .map(|v| c(f64::from(v.re), f64::from(v.im)))
        .collect();
    assert_close(&y, &pinned(&FFT5), 1e-6);
    executor
        .ifft_in_place(
            TensorWrite::from_tensor(&mut tensor),
            &FftOptions::default(),
            &mut engine,
        )
        .unwrap();
    for (a, e) in tensor.as_slice::<Complex32>().unwrap().iter().zip(&x) {
        assert!((a - e).norm() < 1e-6, "{a} != {e}");
    }
}

#[test]
fn odd_length_matches_numpy_and_round_trips_in_place() {
    let x = odd_input();
    let mut storage = x.clone();
    let mut executor = FftExecutor::default();
    let mut engine = CpuEngine::serial();
    fn write(storage: &mut [Complex64]) -> TensorWrite<'_> {
        TypedTensorWrite::from_view(TypedTensorViewMut::from_slice([7], [1], 0, storage).unwrap())
            .into_tensor_write()
    }
    // `n` equal to the existing length is accepted.
    executor
        .fft_in_place(
            write(&mut storage),
            &FftOptions::default().n(Some(7)),
            &mut engine,
        )
        .unwrap();
    assert_close(&storage, &pinned(&FFT7), 1e-14);
    assert_close(&storage, &direct_dft(&x, &[7], false), 1e-13);
    executor
        .ifft_in_place(write(&mut storage), &FftOptions::default(), &mut engine)
        .unwrap();
    assert_close(&storage, &x, 1e-15);
}

fn ramp(count: usize) -> Vec<Complex64> {
    (0..count)
        .map(|i| {
            c(
                ((i * 7) % 13) as f64 / 4.0 - 1.5,
                ((i * 5) % 11) as f64 / 8.0 - 0.5,
            )
        })
        .collect()
}

fn check_parity(engine: &mut CpuEngine, shape: &[usize], axes: &[isize]) {
    let count: usize = shape.iter().product();
    let x = Tensor::from_vec_col_major(shape.to_vec(), ramp(count)).unwrap();
    let options = FftnOptions::default().axes(axes.to_vec());
    let mut executor = FftExecutor::default();
    for inverse in [false, true] {
        let mut expected =
            Tensor::from_vec_col_major(shape.to_vec(), vec![c(0.0, 0.0); count]).unwrap();
        let mut actual = x.duplicate().unwrap();
        let data = TensorWrite::from_tensor(&mut actual);
        if inverse {
            executor
                .ifftn_into(&x, &options, engine, Dest::overwrite(&mut expected))
                .unwrap();
            executor.ifftn_in_place(data, &options, engine).unwrap();
        } else {
            executor
                .fftn_into(&x, &options, engine, Dest::overwrite(&mut expected))
                .unwrap();
            executor.fftn_in_place(data, &options, engine).unwrap();
        }
        assert_close(
            actual.as_slice::<Complex64>().unwrap(),
            expected.as_slice::<Complex64>().unwrap(),
            1e-13,
        );
    }
}

#[test]
fn multi_axis_in_place_matches_fftn_into_on_serial_and_parallel_grids() {
    let mut serial = CpuEngine::serial();
    for axes in [&[0, 2][..], &[2, 0], &[0, 1, 2], &[-1, 1], &[1]] {
        check_parity(&mut serial, &[4, 3, 5], axes);
    }
    // Above the 32768-element lane-parallel threshold.
    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    let mut parallel = CpuEngine::new(pool);
    check_parity(&mut parallel, &[64, 32, 32], &[0, 1, 2]);
    check_parity(&mut parallel, &[64, 32, 32], &[1, 2]);
}

#[test]
fn borrowed_view_writes_only_its_offset_span() {
    let sentinel = c(-99.0, 99.0);
    let x = grid();
    let mut storage = vec![sentinel; 3];
    storage.extend_from_slice(&x);
    storage.extend([sentinel; 2]);
    let view = TypedTensorViewMut::from_slice([3, 4], [1, 3], 3, &mut storage).unwrap();
    let mut executor = FftExecutor::default();
    executor
        .fftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &FftnOptions::default(),
            &mut CpuEngine::serial(),
        )
        .unwrap();
    assert_eq!(&storage[..3], &[sentinel; 3]);
    assert_eq!(&storage[15..], &[sentinel; 2]);
    assert_close(&storage[3..15], &pinned(&FFTN_BACKWARD), 1e-14);
}

#[track_caller]
fn assert_rejected(shape: &[usize], options: &FftnOptions, message: &str) {
    let count: usize = shape.iter().product();
    let x = ramp(count);
    let mut tensor = Tensor::from_vec_col_major(shape.to_vec(), x.clone()).unwrap();
    let error = FftExecutor::default()
        .fftn_in_place(
            TensorWrite::from_tensor(&mut tensor),
            options,
            &mut CpuEngine::serial(),
        )
        .unwrap_err();
    assert!(matches!(error.kind(), ErrorKind::Validation(_)), "{error}");
    assert!(error.to_string().contains(message), "{error}");
    let after = tensor.as_slice::<Complex64>().unwrap();
    assert!(
        after
            .iter()
            .zip(&x)
            .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()),
        "a rejected call wrote the caller's data"
    );
}

#[test]
fn invalid_requests_are_rejected_before_any_write() {
    // A later axis is out of range: the first must not have run.
    assert_rejected(&[3, 4], &FftnOptions::default().axes(vec![0, 2]), "axis");
    assert_rejected(
        &[3, 4],
        &FftnOptions::default().axes(vec![1, -1]),
        "repeated",
    );
    // `shape` may only repeat the existing extents.
    assert_rejected(
        &[3, 4],
        &FftnOptions::default()
            .axes(vec![0, 1])
            .shape(Some(vec![3, 8])),
        "cannot change a length",
    );
    assert_rejected(
        &[3, 4],
        &FftnOptions::default().axes(vec![0, 1]).shape(Some(vec![3])),
        "requested lengths",
    );
    // A selected zero extent.
    assert_rejected(&[3, 0], &FftnOptions::default(), "must be positive");
}

#[test]
fn shape_option_equal_to_the_extents_is_accepted() {
    let x = grid();
    let y = run_n(
        &x,
        &[3, 4],
        &FftnOptions::default().shape(Some(vec![3, 4])),
        false,
    );
    assert_close(&y, &pinned(&FFTN_BACKWARD), 1e-14);
}

#[test]
fn unselected_zero_extent_is_a_validated_no_op() {
    let mut tensor = Tensor::from_vec_col_major([0, 3], Vec::<Complex64>::new()).unwrap();
    let mut executor = FftExecutor::default();
    executor
        .fftn_in_place(
            TensorWrite::from_tensor(&mut tensor),
            &FftnOptions::default().axes(vec![1]),
            &mut CpuEngine::serial(),
        )
        .unwrap();
    assert_eq!(tensor.shape(), &[0, 3]);
}

#[test]
fn wrong_dtype_rank_zero_and_strided_views_are_rejected_unchanged() {
    let mut executor = FftExecutor::default();
    let mut engine = CpuEngine::serial();

    let mut real = Tensor::from_vec_col_major([2], vec![1.0_f64, 2.0]).unwrap();
    let error = executor
        .fftn_in_place(
            TensorWrite::from_tensor(&mut real),
            &FftnOptions::default(),
            &mut engine,
        )
        .unwrap_err();
    assert!(error.to_string().contains("C32 or C64"), "{error}");
    assert_eq!(real.as_slice::<f64>().unwrap(), &[1.0, 2.0]);

    let mut scalar = Tensor::from_vec_col_major(Vec::<usize>::new(), vec![c(1.0, 2.0)]).unwrap();
    let error = executor
        .fft_in_place(
            TensorWrite::from_tensor(&mut scalar),
            &FftOptions::default(),
            &mut engine,
        )
        .unwrap_err();
    assert!(matches!(error.kind(), ErrorKind::Validation(_)), "{error}");
    assert_eq!(scalar.as_slice::<Complex64>().unwrap(), &[c(1.0, 2.0)]);

    // Row-major 2x2: a valid view that is not compact column-major.
    let x = grid()[..4].to_vec();
    let mut storage = x.clone();
    let view = TypedTensorViewMut::from_slice([2, 2], [2, 1], 0, &mut storage).unwrap();
    let error = executor
        .fftn_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &FftnOptions::default(),
            &mut engine,
        )
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported, "{error}");
    assert!(
        error.to_string().contains("compact column-major"),
        "{error}"
    );
    assert_eq!(storage, x);
}

#[test]
fn contiguous_axis_in_place_matches_fft_into_and_round_trips() {
    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    let mut engines = [CpuEngine::serial(), CpuEngine::new(pool)];
    let shape = [1usize, 32, 1024];
    let strides = [1isize, 1, 32];
    let count = 32 * 1024;
    let one = Complex32::new(1.0, 0.0);

    // Exact issue #3087 impulse shape + round-trip identity with offset sentinels.
    let mut impulse = vec![Complex32::new(0.0, 0.0); count];
    for line in impulse.chunks_exact_mut(shape[1]) {
        line[0] = one;
    }
    let sentinel = Complex32::new(-123.5, 45.25);
    let offset = 3usize;
    let tail = 5usize;
    for engine in &mut engines {
        let mut executor = FftExecutor::default();
        let opts = FftOptions::default().axis(1);
        let mut storage = vec![sentinel; offset];
        storage.extend_from_slice(&impulse);
        storage.extend([sentinel; 5]);
        for _ in 0..2 {
            let view =
                TypedTensorViewMut::from_slice(shape, strides, offset as isize, &mut storage)
                    .unwrap();
            executor
                .fft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    &opts,
                    engine,
                )
                .unwrap();
            assert_eq!(&storage[..offset], &[sentinel; 3]);
            assert_eq!(&storage[offset + count..], &[sentinel; 5]);
            assert!(storage[offset..offset + count].iter().all(|&z| z == one));

            let view =
                TypedTensorViewMut::from_slice(shape, strides, offset as isize, &mut storage)
                    .unwrap();
            executor
                .ifft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    &opts,
                    engine,
                )
                .unwrap();
            assert_eq!(&storage[..offset], &[sentinel; 3]);
            assert_eq!(&storage[offset + count..], &[sentinel; 5]);
            assert_eq!(&storage[offset..offset + count], impulse.as_slice());
        }
        assert_eq!(storage.len(), offset + count + tail);

        // Numeric parity against fft_into / ifft_into across all norms (C32 & C64).
        let ramp32: Vec<Complex32> = (0..count)
            .map(|i| {
                Complex32::new(
                    ((i * 7) % 13) as f32 / 4.0 - 1.5,
                    ((i * 5) % 11) as f32 / 8.0 - 0.5,
                )
            })
            .collect();
        let x32 = Tensor::from_vec_col_major(shape, ramp32.clone()).unwrap();
        let mut expected32 =
            Tensor::from_vec_col_major(shape, vec![Complex32::new(0.0, 0.0); count]).unwrap();
        for norm in [FftNorm::Backward, FftNorm::Forward, FftNorm::Ortho] {
            let opts = FftOptions::default().axis(1).norm(norm);
            let mut actual = ramp32.clone();
            let view = TypedTensorViewMut::from_slice(shape, strides, 0, &mut actual).unwrap();
            executor
                .fft_into(&x32, &opts, engine, Dest::overwrite(&mut expected32))
                .unwrap();
            executor
                .fft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    &opts,
                    engine,
                )
                .unwrap();
            for (a, e) in actual
                .iter()
                .zip(expected32.as_slice::<Complex32>().unwrap())
            {
                assert!((a - e).norm() <= 1e-5 * (1.0 + e.norm()), "{a} != {e}");
            }

            let mut actual_inv = ramp32.clone();
            let view = TypedTensorViewMut::from_slice(shape, strides, 0, &mut actual_inv).unwrap();
            executor
                .ifft_into(&x32, &opts, engine, Dest::overwrite(&mut expected32))
                .unwrap();
            executor
                .ifft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    &opts,
                    engine,
                )
                .unwrap();
            for (a, e) in actual_inv
                .iter()
                .zip(expected32.as_slice::<Complex32>().unwrap())
            {
                assert!((a - e).norm() <= 1e-5 * (1.0 + e.norm()), "{a} != {e}");
            }

            // Round-trip: forward then inverse with the same norm recovers the input.
            let view = TypedTensorViewMut::from_slice(shape, strides, 0, &mut actual).unwrap();
            executor
                .ifft_in_place(
                    TypedTensorWrite::from_view(view).into_tensor_write(),
                    &opts,
                    engine,
                )
                .unwrap();
            for (a, e) in actual.iter().zip(&ramp32) {
                assert!((a - e).norm() <= 1e-5 * (1.0 + e.norm()), "{a} != {e}");
            }
        }
    }
}
