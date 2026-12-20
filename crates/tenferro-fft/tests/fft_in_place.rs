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
use tenferro_fft::{
    DhtOptions, FftExecutor, FftNorm, FftOptions, FftnOptions, R2rKind, R2rNorm, R2rOptions,
};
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
fn strided_in_place_matches_rustfft_across_partial_job_blocks() {
    // 791 pairs, seven consecutive pairs per block. Splitting four ways
    // puts both ends of an interior job inside blocks.
    let shape = [14, 24, 113];
    let mut engine = CpuEngine::new(tenferro_cpu::Pool::builder().threads(4).build().unwrap());
    assert_eq!(engine.num_threads(), 4);
    let mut executor = FftExecutor::default();
    let mut planner = rustfft::FftPlanner::new();
    let input = ramp(shape.iter().product());
    for inverse in [false, true] {
        let (plan, norm) = if inverse {
            (planner.plan_fft_inverse(24), FftNorm::Forward)
        } else {
            (planner.plan_fft_forward(24), FftNorm::Backward)
        };
        let options = FftnOptions::default().axes(vec![1]).norm(norm);
        let mut reference = input.clone();
        let mut line = [c(0., 0.); 24];
        let mut scratch = vec![c(0., 0.); plan.get_inplace_scratch_len()];
        for block in reference.as_chunks_mut::<{ 14 * 24 }>().0 {
            for start in 0..14 {
                for (v, &x) in line.iter_mut().zip(block[start..].iter().step_by(14)) {
                    *v = x;
                }
                plan.process_with_scratch(&mut line, &mut scratch);
                for (x, v) in block[start..].iter_mut().step_by(14).zip(line) {
                    *x = v;
                }
            }
        }
        let sentinel = c(-99., 77.);
        let mut actual = vec![sentinel; input.len() + 2];
        actual[1..=input.len()].copy_from_slice(&input);
        let view = TypedTensorViewMut::from_slice(shape, [1, 14, 336], 1, &mut actual).unwrap();
        let data = TypedTensorWrite::from_view(view).into_tensor_write();
        if inverse {
            executor
                .ifftn_in_place(data, &options, &mut engine)
                .unwrap();
        } else {
            executor.fftn_in_place(data, &options, &mut engine).unwrap();
        }
        assert_eq!(actual[0], sentinel);
        assert_eq!(actual[input.len() + 1], sentinel);
        for (i, (a, b)) in actual[1..=input.len()].iter().zip(&reference).enumerate() {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits()),
                "inverse={inverse}, index={i}"
            );
        }
    }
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

fn direct_r2r_1d(x: &[f64], kind: R2rKind, norm: R2rNorm) -> Vec<f64> {
    use std::f64::consts::PI;
    let n = x.len();
    let nf = n as f64;
    let mut y = vec![0.0_f64; n];
    match kind {
        R2rKind::DctI => {
            let denom = (n - 1) as f64;
            for (k, out) in y.iter_mut().enumerate() {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let mut sum = x[0] + sign * x[n - 1];
                for (j, &xj) in x.iter().enumerate().take(n - 1).skip(1) {
                    sum += 2.0 * xj * (PI * (j * k) as f64 / denom).cos();
                }
                *out = sum;
            }
        }
        R2rKind::DctII => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * (j as f64 + 0.5) * k as f64 / nf).cos();
                }
                *out = sum;
            }
        }
        R2rKind::DctIII => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = x[0];
                for (j, &xj) in x.iter().enumerate().skip(1) {
                    sum += 2.0 * xj * (PI * j as f64 * (k as f64 + 0.5) / nf).cos();
                }
                *out = sum;
            }
        }
        R2rKind::DctIV => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * (j as f64 + 0.5) * (k as f64 + 0.5) / nf).cos();
                }
                *out = sum;
            }
        }
        R2rKind::DstI => {
            let denom = (n + 1) as f64;
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * ((j + 1) * (k + 1)) as f64 / denom).sin();
                }
                *out = sum;
            }
        }
        R2rKind::DstII => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * (j as f64 + 0.5) * (k + 1) as f64 / nf).sin();
                }
                *out = sum;
            }
        }
        R2rKind::DstIII => {
            for (k, out) in y.iter_mut().enumerate() {
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                let mut sum = sign * x[n - 1];
                for (j, &xj) in x.iter().enumerate().take(n - 1) {
                    sum += 2.0 * xj * (PI * (j + 1) as f64 * (k as f64 + 0.5) / nf).sin();
                }
                *out = sum;
            }
        }
        R2rKind::DstIV => {
            for (k, out) in y.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (j, &xj) in x.iter().enumerate() {
                    sum += 2.0 * xj * (PI * (j as f64 + 0.5) * (k as f64 + 0.5) / nf).sin();
                }
                *out = sum;
            }
        }
    }
    if norm == R2rNorm::Inverse {
        let logical = kind.checked_logical_dft_len(n).unwrap() as f64;
        for out in &mut y {
            *out /= logical;
        }
    }
    y
}

fn direct_dht_1d(x: &[f64], norm: R2rNorm) -> Vec<f64> {
    use std::f64::consts::TAU;
    let n = x.len();
    let nf = n as f64;
    let mut y = vec![0.0_f64; n];
    for (k, out) in y.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            let angle = TAU * (j * k) as f64 / nf;
            sum += xj * (angle.cos() + angle.sin());
        }
        *out = if norm == R2rNorm::Inverse {
            sum / nf
        } else {
            sum
        };
    }
    y
}

fn direct_along_axis_real(
    input: &[f64],
    shape: &[usize],
    axis: usize,
    f: impl Fn(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let n = shape[axis];
    let stride: usize = shape[..axis].iter().product();
    let block = stride * n;
    let mut output = vec![0.0_f64; input.len()];
    let mut lane = vec![0.0_f64; n];
    for outer in 0..input.len() / block {
        for inner in 0..stride {
            let base = outer * block + inner;
            for (j, slot) in lane.iter_mut().enumerate() {
                *slot = input[base + j * stride];
            }
            let transformed = f(&lane);
            for (k, &val) in transformed.iter().enumerate() {
                output[base + k * stride] = val;
            }
        }
    }
    output
}

fn real_ramp(count: usize) -> Vec<f64> {
    (0..count)
        .map(|i| ((i * 11) % 19) as f64 / 4.0 - 2.25)
        .collect()
}

#[track_caller]
fn assert_real_close(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}");
    for (idx, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol * (1.0 + e.abs()),
            "{ctx}: element {idx}: {a} != {e}"
        );
    }
}

#[test]
fn r2r_and_dht_in_place_match_direct_formulas_and_into_across_dtypes_and_axes() {
    let mut serial = CpuEngine::serial();
    let mut executor = FftExecutor::default();

    // Cover odd & even lengths on both leading (unit-stride) and non-leading (strided) axes.
    for (shape, axis) in [
        (&[6usize, 5][..], 0isize),
        (&[7, 4][..], 0),
        (&[3, 6, 4][..], 1),
        (&[3, 7, 2][..], -2),
        (&[3, 4, 5][..], -1),
    ] {
        let norm_axis = if axis < 0 {
            (shape.len() as isize + axis) as usize
        } else {
            axis as usize
        };
        let axis_len = shape[norm_axis];
        let count: usize = shape.iter().product();
        let x64 = real_ramp(count);
        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let z64 = ramp(count);
        let z32: Vec<Complex32> = z64
            .iter()
            .map(|v| Complex32::new(v.re as f32, v.im as f32))
            .collect();

        let t_f64 = Tensor::from_vec_col_major(shape.to_vec(), x64.clone()).unwrap();
        let t_f32 = Tensor::from_vec_col_major(shape.to_vec(), x32.clone()).unwrap();
        let t_c64 = Tensor::from_vec_col_major(shape.to_vec(), z64.clone()).unwrap();
        let t_c32 = Tensor::from_vec_col_major(shape.to_vec(), z32.clone()).unwrap();

        for norm in [R2rNorm::None, R2rNorm::Inverse] {
            for kind in ALL_R2R_KINDS {
                let opts = R2rOptions::default()
                    .kind(kind)
                    .axis(axis)
                    .n(Some(axis_len))
                    .norm(norm);
                let direct_real = direct_along_axis_real(&x64, shape, norm_axis, |lane| {
                    direct_r2r_1d(lane, kind, norm)
                });
                let direct_c_re = direct_along_axis_real(
                    &z64.iter().map(|v| v.re).collect::<Vec<_>>(),
                    shape,
                    norm_axis,
                    |lane| direct_r2r_1d(lane, kind, norm),
                );
                let direct_c_im = direct_along_axis_real(
                    &z64.iter().map(|v| v.im).collect::<Vec<_>>(),
                    shape,
                    norm_axis,
                    |lane| direct_r2r_1d(lane, kind, norm),
                );
                let direct_c64: Vec<Complex64> = direct_c_re
                    .into_iter()
                    .zip(direct_c_im)
                    .map(|(re, im)| c(re, im))
                    .collect();

                // F64
                let mut out_f64 =
                    Tensor::from_vec_col_major(shape.to_vec(), vec![0.0_f64; count]).unwrap();
                executor
                    .r2r_into(&t_f64, &opts, &mut serial, Dest::overwrite(&mut out_f64))
                    .unwrap();
                let mut ip_f64 = t_f64.duplicate().unwrap();
                executor
                    .r2r_in_place(TensorWrite::from_tensor(&mut ip_f64), &opts, &mut serial)
                    .unwrap();
                let ctx = format!("F64 {kind:?} {norm:?} shape={shape:?} axis={axis}");
                assert_real_close(
                    ip_f64.as_slice::<f64>().unwrap(),
                    out_f64.as_slice::<f64>().unwrap(),
                    1e-13,
                    &format!("{ctx} vs into"),
                );
                assert_real_close(
                    ip_f64.as_slice::<f64>().unwrap(),
                    &direct_real,
                    1e-12,
                    &format!("{ctx} vs direct"),
                );

                // Paired inverse round-trip when starting from unscaled forward.
                if norm == R2rNorm::None {
                    let inv_opts = R2rOptions::default()
                        .kind(kind.inverse_kind())
                        .axis(axis)
                        .norm(R2rNorm::Inverse);
                    executor
                        .r2r_in_place(
                            TensorWrite::from_tensor(&mut ip_f64),
                            &inv_opts,
                            &mut serial,
                        )
                        .unwrap();
                    assert_real_close(
                        ip_f64.as_slice::<f64>().unwrap(),
                        &x64,
                        1e-12,
                        &format!("{ctx} round-trip"),
                    );
                }

                // F32
                let mut out_f32 =
                    Tensor::from_vec_col_major(shape.to_vec(), vec![0.0_f32; count]).unwrap();
                executor
                    .r2r_into(&t_f32, &opts, &mut serial, Dest::overwrite(&mut out_f32))
                    .unwrap();
                let mut ip_f32 = t_f32.duplicate().unwrap();
                executor
                    .r2r_in_place(TensorWrite::from_tensor(&mut ip_f32), &opts, &mut serial)
                    .unwrap();
                let ip32_as64: Vec<f64> = ip_f32
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let out32_as64: Vec<f64> = out_f32
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                assert_real_close(&ip32_as64, &out32_as64, 1e-6, &format!("F32 {ctx} vs into"));
                assert_real_close(
                    &ip32_as64,
                    &direct_real,
                    2e-5,
                    &format!("F32 {ctx} vs direct"),
                );

                // C64
                let mut out_c64 =
                    Tensor::from_vec_col_major(shape.to_vec(), vec![c(0.0, 0.0); count]).unwrap();
                executor
                    .r2r_into(&t_c64, &opts, &mut serial, Dest::overwrite(&mut out_c64))
                    .unwrap();
                let mut ip_c64 = t_c64.duplicate().unwrap();
                executor
                    .r2r_in_place(TensorWrite::from_tensor(&mut ip_c64), &opts, &mut serial)
                    .unwrap();
                assert_close(
                    ip_c64.as_slice::<Complex64>().unwrap(),
                    out_c64.as_slice::<Complex64>().unwrap(),
                    1e-13,
                );
                assert_close(ip_c64.as_slice::<Complex64>().unwrap(), &direct_c64, 1e-12);

                // C32
                let mut out_c32 = Tensor::from_vec_col_major(
                    shape.to_vec(),
                    vec![Complex32::new(0.0, 0.0); count],
                )
                .unwrap();
                executor
                    .r2r_into(&t_c32, &opts, &mut serial, Dest::overwrite(&mut out_c32))
                    .unwrap();
                let mut ip_c32 = t_c32.duplicate().unwrap();
                executor
                    .r2r_in_place(TensorWrite::from_tensor(&mut ip_c32), &opts, &mut serial)
                    .unwrap();
                let ip_c32_as64: Vec<Complex64> = ip_c32
                    .as_slice::<Complex32>()
                    .unwrap()
                    .iter()
                    .map(|v| c(f64::from(v.re), f64::from(v.im)))
                    .collect();
                let out_c32_as64: Vec<Complex64> = out_c32
                    .as_slice::<Complex32>()
                    .unwrap()
                    .iter()
                    .map(|v| c(f64::from(v.re), f64::from(v.im)))
                    .collect();
                assert_close(&ip_c32_as64, &out_c32_as64, 1e-6);
                assert_close(&ip_c32_as64, &direct_c64, 2e-5);
            }

            // DHT: exact equality for f64 vs dht_into, plus direct formula & round-trip.
            let dht_opts = DhtOptions::default()
                .axis(axis)
                .n(Some(axis_len))
                .norm(norm);
            let direct_dht =
                direct_along_axis_real(&x64, shape, norm_axis, |lane| direct_dht_1d(lane, norm));

            let mut out_f64 =
                Tensor::from_vec_col_major(shape.to_vec(), vec![0.0_f64; count]).unwrap();
            executor
                .dht_into(
                    &t_f64,
                    &dht_opts,
                    &mut serial,
                    Dest::overwrite(&mut out_f64),
                )
                .unwrap();
            let mut ip_f64 = t_f64.duplicate().unwrap();
            executor
                .dht_in_place(
                    TensorWrite::from_tensor(&mut ip_f64),
                    &dht_opts,
                    &mut serial,
                )
                .unwrap();
            // Exact equality for f64 Hartley in-place vs out-of-place.
            assert_eq!(
                ip_f64.as_slice::<f64>().unwrap(),
                out_f64.as_slice::<f64>().unwrap(),
                "f64 DHT in-place != dht_into for shape={shape:?} axis={axis} {norm:?}"
            );
            assert_real_close(
                ip_f64.as_slice::<f64>().unwrap(),
                &direct_dht,
                1e-12,
                &format!("F64 DHT direct shape={shape:?} axis={axis} {norm:?}"),
            );
            if norm == R2rNorm::None {
                let inv = DhtOptions::default().axis(axis).norm(R2rNorm::Inverse);
                executor
                    .dht_in_place(TensorWrite::from_tensor(&mut ip_f64), &inv, &mut serial)
                    .unwrap();
                assert_real_close(
                    ip_f64.as_slice::<f64>().unwrap(),
                    &x64,
                    1e-12,
                    "F64 DHT round-trip",
                );
            }

            // F32, C64, C32 DHT vs dht_into
            let mut out_f32 =
                Tensor::from_vec_col_major(shape.to_vec(), vec![0.0_f32; count]).unwrap();
            executor
                .dht_into(
                    &t_f32,
                    &dht_opts,
                    &mut serial,
                    Dest::overwrite(&mut out_f32),
                )
                .unwrap();
            let mut ip_f32 = t_f32.duplicate().unwrap();
            executor
                .dht_in_place(
                    TensorWrite::from_tensor(&mut ip_f32),
                    &dht_opts,
                    &mut serial,
                )
                .unwrap();
            assert_eq!(
                ip_f32.as_slice::<f32>().unwrap(),
                out_f32.as_slice::<f32>().unwrap(),
                "f32 DHT in-place != dht_into"
            );

            let mut out_c64 =
                Tensor::from_vec_col_major(shape.to_vec(), vec![c(0.0, 0.0); count]).unwrap();
            executor
                .dht_into(
                    &t_c64,
                    &dht_opts,
                    &mut serial,
                    Dest::overwrite(&mut out_c64),
                )
                .unwrap();
            let mut ip_c64 = t_c64.duplicate().unwrap();
            executor
                .dht_in_place(
                    TensorWrite::from_tensor(&mut ip_c64),
                    &dht_opts,
                    &mut serial,
                )
                .unwrap();
            assert_eq!(
                ip_c64.as_slice::<Complex64>().unwrap(),
                out_c64.as_slice::<Complex64>().unwrap(),
                "c64 DHT in-place != dht_into"
            );

            let mut out_c32 =
                Tensor::from_vec_col_major(shape.to_vec(), vec![Complex32::new(0.0, 0.0); count])
                    .unwrap();
            executor
                .dht_into(
                    &t_c32,
                    &dht_opts,
                    &mut serial,
                    Dest::overwrite(&mut out_c32),
                )
                .unwrap();
            let mut ip_c32 = t_c32.duplicate().unwrap();
            executor
                .dht_in_place(
                    TensorWrite::from_tensor(&mut ip_c32),
                    &dht_opts,
                    &mut serial,
                )
                .unwrap();
            assert_eq!(
                ip_c32.as_slice::<Complex32>().unwrap(),
                out_c32.as_slice::<Complex32>().unwrap(),
                "c32 DHT in-place != dht_into"
            );
        }
    }
}

#[test]
fn r2r_and_dht_in_place_offset_views_with_sentinels_and_parallel_jobs() {
    let pool = tenferro_cpu::Pool::builder().threads(4).build().unwrap();
    let mut engines = [CpuEngine::serial(), CpuEngine::new(pool)];
    let sentinel = -999.25_f64;

    // Leading axis `[32, 9]` axis 0 (unit-stride), non-leading `[3, 32, 5]` axis 1 (strided),
    // and parallel multi-job `[32, 2048]` axis 0 and `[128, 32, 16]` axis 1 (> MIN_PARALLEL_ELEMENTS).
    let cases: &[(&[usize], &[isize], isize)] = &[
        (&[32, 9], &[1, 32], 0),
        (&[3, 32, 5], &[1, 3, 96], 1),
        (&[32, 2048], &[1, 32], 0),
        (&[128, 32, 16], &[1, 128, 4096], 1),
    ];

    for (shape, strides, axis) in cases {
        let count: usize = shape.iter().product();
        let data = real_ramp(count);
        let input = Tensor::from_vec_col_major(shape.to_vec(), data.clone()).unwrap();
        let offset = 3usize;
        let tail = 4usize;

        for engine in &mut engines {
            let mut executor = FftExecutor::default();
            for kind in [
                R2rKind::DctII,
                R2rKind::DctIII,
                R2rKind::DstII,
                R2rKind::DstIII,
            ] {
                for norm in [R2rNorm::None, R2rNorm::Inverse] {
                    let opts = R2rOptions::default().kind(kind).axis(*axis).norm(norm);
                    let mut expected =
                        Tensor::from_vec_col_major(shape.to_vec(), vec![0.0_f64; count]).unwrap();
                    executor
                        .r2r_into(&input, &opts, engine, Dest::overwrite(&mut expected))
                        .unwrap();

                    let mut storage = vec![sentinel; offset];
                    storage.extend_from_slice(&data);
                    storage.extend(std::iter::repeat_n(sentinel, tail));
                    let view = TypedTensorViewMut::from_slice(
                        *shape,
                        *strides,
                        offset as isize,
                        &mut storage,
                    )
                    .unwrap();
                    executor
                        .r2r_in_place(
                            TypedTensorWrite::from_view(view).into_tensor_write(),
                            &opts,
                            engine,
                        )
                        .unwrap();
                    assert_eq!(&storage[..offset], &[sentinel; 3]);
                    assert_eq!(&storage[offset + count..], &[sentinel; 4]);
                    assert_real_close(
                        &storage[offset..offset + count],
                        expected.as_slice::<f64>().unwrap(),
                        1e-13,
                        &format!("r2r {kind:?} {norm:?} shape={shape:?} axis={axis}"),
                    );
                }
            }

            for norm in [R2rNorm::None, R2rNorm::Inverse] {
                let opts = DhtOptions::default().axis(*axis).norm(norm);
                let mut expected =
                    Tensor::from_vec_col_major(shape.to_vec(), vec![0.0_f64; count]).unwrap();
                executor
                    .dht_into(&input, &opts, engine, Dest::overwrite(&mut expected))
                    .unwrap();

                let mut storage = vec![sentinel; offset];
                storage.extend_from_slice(&data);
                storage.extend(std::iter::repeat_n(sentinel, tail));
                let view =
                    TypedTensorViewMut::from_slice(*shape, *strides, offset as isize, &mut storage)
                        .unwrap();
                executor
                    .dht_in_place(
                        TypedTensorWrite::from_view(view).into_tensor_write(),
                        &opts,
                        engine,
                    )
                    .unwrap();
                assert_eq!(&storage[..offset], &[sentinel; 3]);
                assert_eq!(&storage[offset + count..], &[sentinel; 4]);
                assert_eq!(
                    &storage[offset..offset + count],
                    expected.as_slice::<f64>().unwrap(),
                    "f64 DHT exact equality failed for shape={shape:?} axis={axis} {norm:?}"
                );
            }
        }
    }
}

#[test]
fn r2r_and_dht_in_place_length_one_and_empty_batches() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();

    // Length-1 R2R (all kinds except DctI) on unit-stride [1, 4] axis 0 and strided [3, 1, 5] axis 1.
    for (shape, axis) in [(&[1usize, 4][..], 0isize), (&[3, 1, 5][..], 1)] {
        let count: usize = shape.iter().product();
        let data = real_ramp(count);
        let input = Tensor::from_vec_col_major(shape.to_vec(), data.clone()).unwrap();
        let z_data = ramp(count);
        let z_input = Tensor::from_vec_col_major(shape.to_vec(), z_data.clone()).unwrap();
        for kind in ALL_R2R_KINDS {
            if kind == R2rKind::DctI {
                let mut untouched = input.duplicate().unwrap();
                let err = executor
                    .r2r_in_place(
                        TensorWrite::from_tensor(&mut untouched),
                        &R2rOptions::default().kind(R2rKind::DctI).axis(axis),
                        &mut engine,
                    )
                    .unwrap_err();
                assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
                assert_eq!(untouched.as_slice::<f64>().unwrap(), data.as_slice());
                continue;
            }
            for norm in [R2rNorm::None, R2rNorm::Inverse] {
                let opts = R2rOptions::default().kind(kind).axis(axis).norm(norm);
                let mut expected =
                    Tensor::from_vec_col_major(shape.to_vec(), vec![0.0_f64; count]).unwrap();
                executor
                    .r2r_into(&input, &opts, &mut engine, Dest::overwrite(&mut expected))
                    .unwrap();
                let mut actual = input.duplicate().unwrap();
                executor
                    .r2r_in_place(TensorWrite::from_tensor(&mut actual), &opts, &mut engine)
                    .unwrap();
                assert_real_close(
                    actual.as_slice::<f64>().unwrap(),
                    expected.as_slice::<f64>().unwrap(),
                    1e-13,
                    &format!("len-1 real {kind:?} {norm:?} shape={shape:?}"),
                );

                let mut z_expected =
                    Tensor::from_vec_col_major(shape.to_vec(), vec![c(0.0, 0.0); count]).unwrap();
                executor
                    .r2r_into(
                        &z_input,
                        &opts,
                        &mut engine,
                        Dest::overwrite(&mut z_expected),
                    )
                    .unwrap();
                let mut z_actual = z_input.duplicate().unwrap();
                executor
                    .r2r_in_place(TensorWrite::from_tensor(&mut z_actual), &opts, &mut engine)
                    .unwrap();
                assert_close(
                    z_actual.as_slice::<Complex64>().unwrap(),
                    z_expected.as_slice::<Complex64>().unwrap(),
                    1e-13,
                );
            }
        }
    }

    // Length-1 DHT preserves -0.0 and NaN payload bits bit-for-bit.
    let nan64 = f64::from_bits(0x7ff8_0000_0000_002a);
    let special64 = vec![-0.0_f64, nan64, 3.5, -1.25];
    for (shape, axis) in [(&[1usize, 4][..], 0isize), (&[2, 1, 2][..], 1)] {
        for norm in [R2rNorm::None, R2rNorm::Inverse] {
            let mut t = Tensor::from_vec_col_major(shape.to_vec(), special64.clone()).unwrap();
            executor
                .dht_in_place(
                    TensorWrite::from_tensor(&mut t),
                    &DhtOptions::default().axis(axis).norm(norm),
                    &mut engine,
                )
                .unwrap();
            let got: Vec<u64> = t
                .as_slice::<f64>()
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let want: Vec<u64> = special64.iter().map(|v| v.to_bits()).collect();
            assert_eq!(got, want, "len-1 DHT altered special f64 bits");
        }
    }
    let nan32 = f32::from_bits(0x7fc0_0015);
    let special_c32 = vec![Complex32::new(-0.0, nan32), Complex32::new(nan32, -0.0)];
    let mut tc = Tensor::from_vec_col_major([1, 2], special_c32.clone()).unwrap();
    executor
        .dht_in_place(
            TensorWrite::from_tensor(&mut tc),
            &DhtOptions::default().axis(0).norm(R2rNorm::Inverse),
            &mut engine,
        )
        .unwrap();
    for (a, b) in tc.as_slice::<Complex32>().unwrap().iter().zip(&special_c32) {
        assert_eq!(a.re.to_bits(), b.re.to_bits());
        assert_eq!(a.im.to_bits(), b.im.to_bits());
    }

    // Empty batches: valid unselected zero extent is a no-op; invalid requests still fail.
    let mut empty = Tensor::from_vec_col_major([0, 4], Vec::<f64>::new()).unwrap();
    executor
        .r2r_in_place(
            TensorWrite::from_tensor(&mut empty),
            &R2rOptions::default().kind(R2rKind::DctII).axis(1),
            &mut engine,
        )
        .unwrap();
    executor
        .dht_in_place(
            TensorWrite::from_tensor(&mut empty),
            &DhtOptions::default().axis(1).n(Some(4)),
            &mut engine,
        )
        .unwrap();
    assert_eq!(empty.shape(), &[0, 4]);

    // Invalid requests on empty batches must still return Validation.
    let err = executor
        .r2r_in_place(
            TensorWrite::from_tensor(&mut empty),
            &R2rOptions::default().axis(0),
            &mut engine,
        )
        .unwrap_err();
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");

    let err = executor
        .dht_in_place(
            TensorWrite::from_tensor(&mut empty),
            &DhtOptions::default().axis(1).n(Some(5)),
            &mut engine,
        )
        .unwrap_err();
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");

    let mut empty_len1 = Tensor::from_vec_col_major([0, 1], Vec::<f64>::new()).unwrap();
    let err = executor
        .r2r_in_place(
            TensorWrite::from_tensor(&mut empty_len1),
            &R2rOptions::default().kind(R2rKind::DctI).axis(1),
            &mut engine,
        )
        .unwrap_err();
    assert!(matches!(err.kind(), ErrorKind::Validation(_)), "{err}");
}

#[test]
fn r2r_and_dht_in_place_validation_and_unsupported_leave_data_unchanged() {
    let mut engine = CpuEngine::serial();
    let mut executor = FftExecutor::default();

    // Rank 0
    let mut scalar = Tensor::from_vec_col_major(Vec::<usize>::new(), vec![2.5_f64]).unwrap();
    for res in [
        executor.r2r_in_place(
            TensorWrite::from_tensor(&mut scalar),
            &R2rOptions::default(),
            &mut engine,
        ),
        executor.dht_in_place(
            TensorWrite::from_tensor(&mut scalar),
            &DhtOptions::default(),
            &mut engine,
        ),
    ] {
        assert!(matches!(res.unwrap_err().kind(), ErrorKind::Validation(_)));
        assert_eq!(scalar.as_slice::<f64>().unwrap(), &[2.5]);
    }

    // Invalid axis and resizing `n`
    let orig = vec![1.0_f64, -2.0, 3.5, 4.25, -5.0, 6.0];
    let mut mat = Tensor::from_vec_col_major([2, 3], orig.clone()).unwrap();
    for res in [
        executor.r2r_in_place(
            TensorWrite::from_tensor(&mut mat),
            &R2rOptions::default().axis(2),
            &mut engine,
        ),
        executor.r2r_in_place(
            TensorWrite::from_tensor(&mut mat),
            &R2rOptions::default().axis(-3),
            &mut engine,
        ),
        executor.r2r_in_place(
            TensorWrite::from_tensor(&mut mat),
            &R2rOptions::default().axis(1).n(Some(4)),
            &mut engine,
        ),
        executor.dht_in_place(
            TensorWrite::from_tensor(&mut mat),
            &DhtOptions::default().axis(0).n(Some(3)),
            &mut engine,
        ),
    ] {
        assert!(matches!(res.unwrap_err().kind(), ErrorKind::Validation(_)));
        assert_eq!(mat.as_slice::<f64>().unwrap(), orig.as_slice());
    }

    // Unsupported dtype (I32)
    let mut ints = Tensor::from_vec_col_major([4], vec![1_i32, 2, 3, 4]).unwrap();
    for res in [
        executor.r2r_in_place(
            TensorWrite::from_tensor(&mut ints),
            &R2rOptions::default(),
            &mut engine,
        ),
        executor.dht_in_place(
            TensorWrite::from_tensor(&mut ints),
            &DhtOptions::default(),
            &mut engine,
        ),
    ] {
        assert_eq!(res.unwrap_err().kind(), ErrorKind::Unsupported);
        assert_eq!(ints.as_slice::<i32>().unwrap(), &[1, 2, 3, 4]);
    }

    // Noncompact (row-major) view
    let mut storage = orig[..4].to_vec();
    let view = TypedTensorViewMut::from_slice([2, 2], [2, 1], 0, &mut storage).unwrap();
    let err = executor
        .r2r_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &R2rOptions::default(),
            &mut engine,
        )
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(storage, orig[..4]);

    let view = TypedTensorViewMut::from_slice([2, 2], [2, 1], 0, &mut storage).unwrap();
    let err = executor
        .dht_in_place(
            TypedTensorWrite::from_view(view).into_tensor_write(),
            &DhtOptions::default(),
            &mut engine,
        )
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported, "{err}");
    assert_eq!(storage, orig[..4]);

    // Unknown installed FFT provider returns RuntimeState even on an empty batch.
    let mut bad_provider_engine = CpuEngine::serial();
    bad_provider_engine.set_fft_provider(std::sync::Arc::new(()));
    let mut empty = Tensor::from_vec_col_major([0, 4], Vec::<f64>::new()).unwrap();
    for res in [
        executor.r2r_in_place(
            TensorWrite::from_tensor(&mut mat),
            &R2rOptions::default(),
            &mut bad_provider_engine,
        ),
        executor.dht_in_place(
            TensorWrite::from_tensor(&mut mat),
            &DhtOptions::default(),
            &mut bad_provider_engine,
        ),
        executor.r2r_in_place(
            TensorWrite::from_tensor(&mut empty),
            &R2rOptions::default().axis(1),
            &mut bad_provider_engine,
        ),
        executor.dht_in_place(
            TensorWrite::from_tensor(&mut empty),
            &DhtOptions::default().axis(1),
            &mut bad_provider_engine,
        ),
    ] {
        assert_eq!(res.unwrap_err().kind(), ErrorKind::RuntimeState);
    }
    assert_eq!(mat.as_slice::<f64>().unwrap(), orig.as_slice());
}
