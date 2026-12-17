//! Benchmark of the truncated-SVD composition that `HouseholderQr::apply_q_left` enables
//! (tensor4all/tensor4all-rs#1830, slice 1).
//!
//! The input `A` is `m x n` real with `m = ratio * n`, and the retained width is `r`. Every arm
//! returns the truncated left factor, an `m x r` matrix:
//! - `thin_svd`: `svd(A)`, then the leading `r` columns of `U`.
//! - `thin_svd_repeat`: the `thin_svd` arm measured again, as the noise floor.
//! - `qr_svd_apply`: `householder_qr(A)`, `r(options)`, `svd(R)`, then `apply_q_left` on the leading
//!   `r` columns of `U_R`. `Q` is never materialized.
//! - `qr_svd_explicit_q`: the same, except `q_columns(0..n)` materializes `Q` and a `dot_general`
//!   multiplies it by the leading `r` columns of `U_R`.
//!
//! The timed region runs from the input tensor to the returned `m x r` factor, including the
//! column copies that take the leading `r` columns. The engine is serial, asserted to have one
//! thread, and each arm consumes its non-returned outputs through `black_box`. Inputs are built
//! outside the timed region.
//!
//! Usage: `householder_apply_q_left [n:ratio:num:den]` runs one case, with `r = n * num / den`,
//! and prints one tab-separated row per arm. Without an argument it runs the full grid.

use std::env;
use std::hint::black_box;
use std::time::{Duration, Instant};

use tenferro_cpu::CpuEngine;
use tenferro_linalg::provider::LinalgBackend;
use tenferro_linalg::{LinalgOps, QrOptions, Svd};
use tenferro_tensor::{DotGeneralConfig, Tensor, TensorRead};

const SAMPLES: usize = 9;
const TARGET_SAMPLE: Duration = Duration::from_millis(20);
const WIDTHS: [usize; 3] = [32, 64, 128];
const ASPECT_RATIOS: [usize; 3] = [2, 4, 8];
/// Retained fractions `r / n` as `(numerator, denominator)`, including `r = n`.
const FRACTIONS: [(usize, usize); 4] = [(1, 4), (1, 2), (3, 4), (1, 1)];

#[derive(Clone, Copy)]
enum Arm {
    ThinSvd,
    ThinSvdRepeat,
    QrSvdApply,
    QrSvdExplicitQ,
}

impl Arm {
    const ALL: [Self; 4] = [
        Self::ThinSvd,
        Self::ThinSvdRepeat,
        Self::QrSvdApply,
        Self::QrSvdExplicitQ,
    ];

    const fn name(self) -> &'static str {
        match self {
            Self::ThinSvd => "thin_svd",
            Self::ThinSvdRepeat => "thin_svd_repeat",
            Self::QrSvdApply => "qr_svd_apply",
            Self::QrSvdExplicitQ => "qr_svd_explicit_q",
        }
    }
}

/// A deterministic dense real sample with entries in `[-1, 1)`, full rank with high probability.
fn sample_matrix(rows: usize, cols: usize) -> Vec<f64> {
    (0..rows * cols)
        .map(|index| {
            let mut state = (index as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            state ^= state >> 31;
            (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        })
        .collect()
}

/// The first `width` columns of a column-major `rows x cols` tensor.
fn leading_columns(tensor: &Tensor, rows: usize, width: usize) -> Tensor {
    let data = tensor.as_slice::<f64>().unwrap();
    Tensor::from_vec_col_major(vec![rows, width], data[..rows * width].to_vec()).unwrap()
}

/// `lhs * rhs` for matrices with `lhs` columns equal to `rhs` rows.
fn matmul<B: LinalgBackend>(backend: &mut B, lhs: &Tensor, rhs: &Tensor) -> Tensor {
    let config = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    backend
        .dot_general_read(
            TensorRead::from_tensor(lhs),
            TensorRead::from_tensor(rhs),
            &config,
        )
        .unwrap()
}

/// The truncated left factor (`m x width`) of the input under one arm.
fn run_arm(arm: Arm, input: &Tensor, width: usize, backend: &mut CpuEngine) -> Tensor {
    let (rows, cols) = (input.shape()[0], input.shape()[1]);
    let options = QrOptions::default();
    match arm {
        Arm::ThinSvd | Arm::ThinSvdRepeat => {
            let Svd { u, s, vh } = input.svd(backend).unwrap();
            black_box((&s, &vh));
            leading_columns(&u, rows, width)
        }
        Arm::QrSvdApply => {
            let state = input.householder_qr(backend).unwrap();
            let r = state.r(options, backend).unwrap();
            let Svd { u, s, vh } = r.svd(backend).unwrap();
            black_box((&s, &vh));
            let block = leading_columns(&u, cols, width);
            state.apply_q_left(&block, options, backend).unwrap()
        }
        Arm::QrSvdExplicitQ => {
            let state = input.householder_qr(backend).unwrap();
            let r = state.r(options, backend).unwrap();
            let Svd { u, s, vh } = r.svd(backend).unwrap();
            black_box((&s, &vh));
            let block = leading_columns(&u, cols, width);
            let q = state.q_columns(0..cols, options, backend).unwrap();
            matmul(backend, &q, &block)
        }
    }
}

/// Median and minimum nanoseconds per call, and the number of calls per sample.
fn time_arm(mut call: impl FnMut() -> Tensor) -> (f64, f64, u32) {
    for _ in 0..2 {
        black_box(call());
    }
    let start = Instant::now();
    black_box(call());
    let single = start.elapsed().max(Duration::from_nanos(1));
    let batch = (TARGET_SAMPLE.as_nanos() / single.as_nanos()).max(1) as u32;
    let mut per_call: Vec<f64> = (0..SAMPLES)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..batch {
                black_box(call());
            }
            start.elapsed().as_nanos() as f64 / f64::from(batch)
        })
        .collect();
    per_call.sort_by(f64::total_cmp);
    (per_call[SAMPLES / 2], per_call[0], batch)
}

/// `(n, ratio, num, den)` for each case of the requested grid or the one named on the command line.
fn cases(argument: Option<&str>) -> Vec<(usize, usize, usize, usize)> {
    if let Some(argument) = argument {
        let parts: Vec<usize> = argument
            .split(':')
            .map(|part| part.parse().expect("case is n:ratio:num:den"))
            .collect();
        assert_eq!(parts.len(), 4, "case is n:ratio:num:den");
        return vec![(parts[0], parts[1], parts[2], parts[3])];
    }
    let mut grid = Vec::new();
    for n in WIDTHS {
        for ratio in ASPECT_RATIOS {
            for (num, den) in FRACTIONS {
                grid.push((n, ratio, num, den));
            }
        }
    }
    grid
}

fn main() {
    let argument = env::args().nth(1);
    let mut backend = CpuEngine::serial();
    assert_eq!(backend.num_threads(), 1, "the benchmark is serial");
    println!("arm\tn\tratio\tm\tr\tr_over_n\tmedian_ns\tmin_ns\tsamples\tcalls_per_sample");
    for (n, ratio, num, den) in cases(argument.as_deref()) {
        let (rows, width) = (ratio * n, (n * num / den).max(1));
        let input = Tensor::from_vec_col_major(vec![rows, n], sample_matrix(rows, n)).unwrap();
        for arm in Arm::ALL {
            let (median, min, batch) = time_arm(|| run_arm(arm, &input, width, &mut backend));
            println!(
                "{}\t{n}\t{ratio}\t{rows}\t{width}\t{:.4}\t{median:.0}\t{min:.0}\t{SAMPLES}\t{batch}",
                arm.name(),
                width as f64 / n as f64,
            );
        }
    }
}
