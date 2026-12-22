//! `rocm_fft::fft` against a CPU DFT, on a real AMD device.
//!
//! Every device test is `#[ignore]`d (run with `--ignored`) so a machine without ROCm reports
//! "ignored", not a pass. Inputs are deterministic
//! (`complex_f32(n, 0.5)`). The oracle is the discrete Fourier transform by definition: one
//! `Complex64` DFT matrix per axis, applied with the CPU matrix product.
//!
//! Metric: normwise error `max|a-b| / max|b|` over complex entries. Tolerance `1e-5` for f32
//! (about 84 eps, eps = 1.19e-7): a size-N f32 FFT accumulates O(log2 N) roundings, and the
//! Complex64 oracle's own error is negligible at that scale.
#![cfg(feature = "rocm")]

use num_complex::{Complex32, Complex64};
use tenferro_cpu::CpuEngine;
use tenferro_linalg::rocm_fft::{fft, Direction, Norm, RocmFftError};
use tenferro_runtime::CoreOps;
use tenferro_tensor::Tensor;

const TOL: f64 = 1.0e-5;

fn complex_f32(n: usize, seed: f32) -> Vec<Complex32> {
    (0..n)
        .map(|i| {
            let v = seed + i as f32 * 0.375;
            Complex32::new(v, 0.25 - v * 0.5)
        })
        .collect()
}

/// Normwise error of `a` against `b`.
fn err(a: &[Complex32], b: &[Complex32]) -> f64 {
    let d = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from((*x - *y).norm()))
        .fold(0.0, f64::max);
    let s = b.iter().map(|y| f64::from(y.norm())).fold(0.0, f64::max);
    d / s
}

/// The `n x n` DFT matrix, scaled by `1/n` for the inverse (`Norm::Backward`).
fn dft_matrix(n: usize, inverse: bool) -> Tensor {
    let (sign, scale) = if inverse {
        (1.0, 1.0 / n as f64)
    } else {
        (-1.0, 1.0)
    };
    let data: Vec<Complex64> = (0..n * n)
        .map(|i| {
            let turns = ((i % n) * (i / n) % n) as f64 / n as f64;
            Complex64::from_polar(scale, sign * std::f64::consts::TAU * turns)
        })
        .collect();
    Tensor::from_vec_col_major(vec![n, n], data).unwrap()
}

/// DFT over all axes of a column-major rank-1 or rank-2 array.
fn cpu_fft(shape: &[usize], v: &[Complex32], inverse: bool) -> Vec<Complex32> {
    let mut cpu = CpuEngine::serial();
    let (rows, cols) = match *shape {
        [n] => (n, 1),
        [n0, n1] => (n0, n1),
        _ => panic!("unsupported oracle rank: {shape:?}"),
    };
    let wide: Vec<Complex64> = v
        .iter()
        .map(|z| Complex64::new(z.re.into(), z.im.into()))
        .collect();
    let x = Tensor::from_vec_col_major(vec![rows, cols], wide).unwrap();
    let mut y = dft_matrix(rows, inverse).matmul(&x, &mut cpu).unwrap();
    if shape.len() == 2 {
        // The DFT matrix is symmetric, so the second axis is a right multiplication.
        y = y.matmul(&dft_matrix(cols, inverse), &mut cpu).unwrap();
    }
    y.as_slice::<Complex64>()
        .unwrap()
        .iter()
        .map(|z| Complex32::new(z.re as f32, z.im as f32))
        .collect()
}

fn case(shape: &[usize]) {
    let n: usize = shape.iter().product();
    let x = complex_f32(n, 0.5);
    let gf = fft(shape, &x, Direction::Forward, Norm::Backward).expect("rocm forward");
    let cf = cpu_fft(shape, &x, false);
    let e_fwd = err(&gf.data, &cf);
    // Inverse of the CPU forward result: isolates the inverse transform.
    let gi = fft(shape, &cf, Direction::Inverse, Norm::Backward).expect("rocm inverse");
    let e_inv = err(&gi.data, &cpu_fft(shape, &cf, true));
    // Round trip entirely on the GPU: ifft(fft(x)) against x.
    let rt = fft(shape, &gf.data, Direction::Inverse, Norm::Backward).unwrap();
    let e_rt = err(&rt.data, &x);
    println!(
        "shape {shape:?} {} : forward |gpu-cpu| {e_fwd:e}, inverse {e_inv:e}, round-trip |ifft(fft(x))-x| {e_rt:e} (tol {TOL:e})",
        gf.report.rocfft_version
    );
    assert_eq!(gf.report.route, "rocfft");
    assert!(e_fwd <= TOL && e_inv <= TOL && e_rt <= TOL);
}

#[test]
#[ignore = "needs ROCm, rocFFT and an AMD device; run with --ignored"]
fn c2c_1d_len4_matches_cpu() {
    case(&[4]);
}

#[test]
#[ignore = "needs ROCm, rocFFT and an AMD device; run with --ignored"]
fn c2c_1d_len1024_matches_cpu() {
    case(&[1024]);
}

#[test]
#[ignore = "needs ROCm, rocFFT and an AMD device; run with --ignored"]
fn c2c_2d_3x4_matches_cpu() {
    case(&[3, 4]);
}

#[test]
#[ignore = "needs ROCm, rocFFT and an AMD device; run with --ignored"]
fn c2c_2d_64x48_matches_cpu() {
    case(&[64, 48]);
}

#[test]
#[ignore = "needs ROCm, rocFFT and an AMD device; run with --ignored"]
fn known_values_len4() {
    let x = [1.0, 2.0, 3.0, 4.0].map(|r| Complex32::new(r, 0.0));
    let y = fft(&[4], &x, Direction::Forward, Norm::Backward)
        .unwrap()
        .data;
    let want = [
        Complex32::new(10.0, 0.0),
        Complex32::new(-2.0, 2.0),
        Complex32::new(-2.0, 0.0),
        Complex32::new(-2.0, -2.0),
    ];
    assert!(err(&y, &want) <= 1e-6);
}

#[test]
fn shape_errors_do_not_depend_on_the_machine() {
    let x = [Complex32::new(0.0, 0.0); 3];
    assert!(matches!(
        fft(&[4], &x, Direction::Forward, Norm::Backward),
        Err(RocmFftError::Shape(_))
    ));
    assert!(matches!(
        fft::<Complex32>(&[0], &[], Direction::Forward, Norm::Backward),
        Err(RocmFftError::Shape(_))
    ));
}
