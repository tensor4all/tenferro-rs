//! `rocm_fft::fft` against the CPU FFT route, on a real AMD device.
//!
//! Every device test is `#[ignore]`d (run with `--ignored`) so a machine without ROCm reports
//! "ignored", not a pass. Inputs are the generator of `tenferro-fft/tests/cuda_fft/common.rs`
//! (`complex_f32(shape, 0.5)`) and the shapes `[4]` and `[3, 4]` of its CUDA tests, so the two
//! providers can be compared by reading the same inputs. The oracle is the CPU `fft`/`ifft`/`fftn`.
//!
//! Metric: normwise error `max|a-b| / max|b|` over complex entries. Tolerance `1e-5` for f32
//! (about 84 eps, eps = 1.19e-7): different implementations round differently (radix choice, twiddle
//! tables, fused multiply-add), and a size-N transform accumulates O(log2 N) roundings, so f32
//! results agree to a few eps times log2 N, not bitwise. The CUDA tests use the same `1e-5`.
#![cfg(feature = "rocm")]

use num_complex::Complex32;
use tenferro_cpu::CpuEngine;
use tenferro_fft::{FftNorm, FftOps, FftOptions, FftnOptions};
use tenferro_linalg::rocm_fft::{fft, Direction, Norm, RocmFftError};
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

fn tensor(shape: &[usize], v: &[Complex32]) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), v.to_vec()).unwrap()
}

fn cpu_fft(shape: &[usize], v: &[Complex32], inverse: bool) -> Vec<Complex32> {
    let mut cpu = CpuEngine::serial();
    let t = tensor(shape, v);
    let out = match (shape.len(), inverse) {
        (1, false) => t.fft_with(
            &FftOptions::default().axis(-1).norm(FftNorm::Backward),
            &mut cpu,
        ),
        (1, true) => t.ifft_with(
            &FftOptions::default().axis(-1).norm(FftNorm::Backward),
            &mut cpu,
        ),
        (_, false) => t.fftn_with(&FftnOptions::default().norm(FftNorm::Backward), &mut cpu),
        (_, true) => t.ifftn_with(&FftnOptions::default().norm(FftNorm::Backward), &mut cpu),
    }
    .unwrap();
    out.as_slice::<Complex32>().unwrap().to_vec()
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
