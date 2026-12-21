//! `rocm_fft::fft` on a real AMD device.
//!
//! Every device test is `#[ignore]`d (run with `--ignored`) so a machine without ROCm reports
//! "ignored", not a pass.
#![cfg(feature = "rocm")]

use num_complex::Complex32;
use tenferro_linalg::rocm_fft::{fft, Direction, Norm, RocmFftError};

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
