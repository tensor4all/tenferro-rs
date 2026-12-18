//! CUDA compact-Householder `q_columns` and `r` projection benchmark (#3110).
//!
//! Measures steady-state host API call plus device synchronization with matched
//! `ops_per_sample` per case, reporting per-operation median, Q1, Q3, IQR,
//! min, and max in microseconds alongside untimed correctness residuals:
//! - exact shape and finiteness checks on all outputs,
//! - full gauge-matched `||Q_thin * R - A||_max` reconstruction and
//!   `||Q_thin^H * Q_thin - I||_max` orthogonality checks via `faer::Mat`,
//! - strictly lower `R` zeroing and `PositiveDiagonal` diagonal positivity, and
//! - exact column-range equality against full `Q` (`0..m`) for `q_columns` cases.
//!
//! Setup (deterministic input generation, upload, compact QR state construction,
//! and untimed numerical checks) is outside the timed loop.

use std::env;
use std::fs;
use std::hint::black_box;
use std::ops::Range;
use std::time::Instant;

use faer::Mat;
use num_complex::Complex64;
use serde::Serialize;
use tenferro_gpu::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_linalg::{HouseholderQr, LinalgOps, QrGauge, QrOptions};
use tenferro_tensor::{DType, Tensor};

const DEFAULT_Q_OPS_PER_SAMPLE: usize = 64;
const DEFAULT_R_OPS_PER_SAMPLE: usize = 128;
const DEFAULT_WARMUPS: usize = 5;
const DEFAULT_SAMPLES: usize = 40;
const NUMERICAL_TOL: f64 = 1.0e-10;

#[derive(Clone, Copy)]
enum CaseKind {
    QColumns { start: usize, end: usize },
    R,
}

#[derive(Clone, Copy)]
struct CaseSpec {
    name: &'static str,
    dtype: DType,
    rows: usize,
    cols: usize,
    gauge: QrGauge,
    kind: CaseKind,
}

const CASES: &[CaseSpec] = &[
    CaseSpec {
        name: "householder_q_columns_prefix_f64_512x256",
        dtype: DType::F64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::Raw,
        kind: CaseKind::QColumns { start: 0, end: 8 },
    },
    CaseSpec {
        name: "householder_r_default_f64_512x256",
        dtype: DType::F64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::Raw,
        kind: CaseKind::R,
    },
    CaseSpec {
        name: "householder_q_columns_prefix_posdiag_f64_512x256",
        dtype: DType::F64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::PositiveDiagonal,
        kind: CaseKind::QColumns { start: 0, end: 8 },
    },
    CaseSpec {
        name: "householder_q_columns_interior_f64_512x256",
        dtype: DType::F64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::Raw,
        kind: CaseKind::QColumns { start: 64, end: 72 },
    },
    CaseSpec {
        name: "householder_q_columns_full_thin_f64_512x256",
        dtype: DType::F64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::Raw,
        kind: CaseKind::QColumns { start: 0, end: 256 },
    },
    CaseSpec {
        name: "householder_q_columns_complement_f64_512x256",
        dtype: DType::F64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::Raw,
        kind: CaseKind::QColumns {
            start: 256,
            end: 264,
        },
    },
    CaseSpec {
        name: "householder_r_posdiag_f64_512x256",
        dtype: DType::F64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::PositiveDiagonal,
        kind: CaseKind::R,
    },
    CaseSpec {
        name: "householder_q_columns_prefix_c64_512x256",
        dtype: DType::C64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::Raw,
        kind: CaseKind::QColumns { start: 0, end: 8 },
    },
    CaseSpec {
        name: "householder_r_default_c64_512x256",
        dtype: DType::C64,
        rows: 512,
        cols: 256,
        gauge: QrGauge::Raw,
        kind: CaseKind::R,
    },
];

struct Config {
    q_ops_per_sample: usize,
    r_ops_per_sample: usize,
    warmups: usize,
    samples: usize,
    filter: Option<String>,
    json: bool,
}

#[derive(Serialize)]
struct CaseRecord {
    case: &'static str,
    dtype: &'static str,
    rows: usize,
    cols: usize,
    ops_per_sample: usize,
    warmups: usize,
    samples: usize,
    cpu_affinity: Option<String>,
    median_us: f64,
    q1_us: f64,
    q3_us: f64,
    iqr_us: f64,
    min_us: f64,
    max_us: f64,
    recon_err: f64,
    ortho_err: f64,
    structure_or_slice_err: f64,
    max_abs_err: f64,
    per_op_samples_us: Vec<f64>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) / ((1_u64 << 52) as f64) - 1.0
    }
}

fn process_affinity() -> Option<String> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:\t"))
        .map(str::to_owned)
}

fn host_matrix(dtype: DType, rows: usize, cols: usize) -> Tensor {
    let mut rng = SplitMix64::new(0x5EED_3110_0000_0001);
    let count = rows * cols;
    match dtype {
        DType::F64 => {
            let data: Vec<f64> = (0..count).map(|_| rng.next_uniform()).collect();
            Tensor::from_vec_col_major(vec![rows, cols], data).expect("host f64 benchmark matrix")
        }
        DType::C64 => {
            let data: Vec<Complex64> = (0..count)
                .map(|_| Complex64::new(rng.next_uniform(), rng.next_uniform()))
                .collect();
            Tensor::from_vec_col_major(vec![rows, cols], data).expect("host c64 benchmark matrix")
        }
        other => panic!("unsupported benchmark dtype {other:?}"),
    }
}

fn dtype_label(dtype: DType) -> &'static str {
    match dtype {
        DType::F64 => "f64",
        DType::C64 => "c64",
        other => panic!("unsupported benchmark dtype label {other:?}"),
    }
}

fn parse_args() -> Result<Config, String> {
    let mut config = Config {
        q_ops_per_sample: DEFAULT_Q_OPS_PER_SAMPLE,
        r_ops_per_sample: DEFAULT_R_OPS_PER_SAMPLE,
        warmups: DEFAULT_WARMUPS,
        samples: DEFAULT_SAMPLES,
        filter: None,
        json: false,
    };
    let args: Vec<String> = env::args().skip(1).filter(|arg| arg != "--bench").collect();
    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--q-ops" => {
                let value = args.get(idx + 1).ok_or("--q-ops requires a value")?;
                config.q_ops_per_sample = value
                    .parse()
                    .map_err(|_| format!("invalid --q-ops: {value}"))?;
                idx += 2;
            }
            "--r-ops" => {
                let value = args.get(idx + 1).ok_or("--r-ops requires a value")?;
                config.r_ops_per_sample = value
                    .parse()
                    .map_err(|_| format!("invalid --r-ops: {value}"))?;
                idx += 2;
            }
            "--warmups" => {
                let value = args.get(idx + 1).ok_or("--warmups requires a value")?;
                config.warmups = value
                    .parse()
                    .map_err(|_| format!("invalid --warmups: {value}"))?;
                idx += 2;
            }
            "--samples" => {
                let value = args.get(idx + 1).ok_or("--samples requires a value")?;
                config.samples = value
                    .parse()
                    .map_err(|_| format!("invalid --samples: {value}"))?;
                idx += 2;
            }
            "--filter" => {
                let value = args.get(idx + 1).ok_or("--filter requires a value")?;
                config.filter = Some(value.clone());
                idx += 2;
            }
            "--json" => {
                config.json = true;
                idx += 1;
            }
            other => return Err(format!("unknown option: {other}")),
        }
    }
    if config.q_ops_per_sample == 0 || config.r_ops_per_sample == 0 || config.samples == 0 {
        return Err("ops per sample and samples must be positive".into());
    }
    Ok(config)
}

fn quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = p * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn assert_shape_and_finite(label: &str, dtype: DType, tensor: &Tensor, expected_shape: &[usize]) {
    assert_eq!(
        tensor.dtype(),
        dtype,
        "{label}: dtype mismatch ({:?} vs {dtype:?})",
        tensor.dtype()
    );
    assert_eq!(
        tensor.shape(),
        expected_shape,
        "{label}: shape mismatch ({:?} vs {expected_shape:?})",
        tensor.shape()
    );
    match dtype {
        DType::F64 => {
            let slice = tensor.as_slice::<f64>().expect("f64 tensor data");
            assert_eq!(
                slice.len(),
                expected_shape.iter().product::<usize>(),
                "{label}: element count mismatch"
            );
            for (idx, &v) in slice.iter().enumerate() {
                assert!(v.is_finite(), "{label}: non-finite f64 entry at {idx}: {v}");
            }
        }
        DType::C64 => {
            let slice = tensor.as_slice::<Complex64>().expect("c64 tensor data");
            assert_eq!(
                slice.len(),
                expected_shape.iter().product::<usize>(),
                "{label}: element count mismatch"
            );
            for (idx, &v) in slice.iter().enumerate() {
                assert!(
                    v.re.is_finite() && v.im.is_finite(),
                    "{label}: non-finite c64 entry at {idx}: {v}"
                );
            }
        }
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn tensor_to_mat_c64(dtype: DType, tensor: &Tensor) -> Mat<Complex64> {
    let rows = tensor.shape()[0];
    let cols = tensor.shape()[1];
    match dtype {
        DType::F64 => {
            let slice = tensor.as_slice::<f64>().expect("f64 matrix slice");
            Mat::from_fn(rows, cols, |r, c| Complex64::new(slice[r + c * rows], 0.0))
        }
        DType::C64 => {
            let slice = tensor.as_slice::<Complex64>().expect("c64 matrix slice");
            Mat::from_fn(rows, cols, |r, c| slice[r + c * rows])
        }
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn max_mat_diff(label: &str, lhs: &Mat<Complex64>, rhs: &Mat<Complex64>) -> f64 {
    assert_eq!(lhs.nrows(), rhs.nrows(), "{label}: row count mismatch");
    assert_eq!(lhs.ncols(), rhs.ncols(), "{label}: col count mismatch");
    let mut max_err = 0.0_f64;
    for col in 0..lhs.ncols() {
        for row in 0..lhs.nrows() {
            let diff = (lhs[(row, col)] - rhs[(row, col)]).norm();
            assert!(
                diff.is_finite(),
                "{label}: non-finite difference at ({row}, {col})"
            );
            max_err = max_err.max(diff);
        }
    }
    max_err
}

fn max_slice_diff(
    label: &str,
    dtype: DType,
    actual: &Tensor,
    full: &Tensor,
    range: Range<usize>,
    m: usize,
) -> f64 {
    let width = range.end - range.start;
    assert_shape_and_finite(label, dtype, actual, &[m, width]);
    assert_shape_and_finite(label, dtype, full, &[m, m]);
    let mut max_err = 0.0_f64;
    match dtype {
        DType::F64 => {
            let a = actual.as_slice::<f64>().expect("f64 sub-Q slice");
            let f =
                &full.as_slice::<f64>().expect("f64 full-Q slice")[range.start * m..range.end * m];
            assert_eq!(a.len(), f.len(), "{label}: sub-Q length mismatch");
            for (idx, (&x, &y)) in a.iter().zip(f).enumerate() {
                let diff = (x - y).abs();
                assert!(
                    diff.is_finite(),
                    "{label}: non-finite f64 diff at {idx}: {x} vs {y}"
                );
                max_err = max_err.max(diff);
            }
        }
        DType::C64 => {
            let a = actual.as_slice::<Complex64>().expect("c64 sub-Q slice");
            let f = &full.as_slice::<Complex64>().expect("c64 full-Q slice")
                [range.start * m..range.end * m];
            assert_eq!(a.len(), f.len(), "{label}: sub-Q length mismatch");
            for (idx, (&x, &y)) in a.iter().zip(f).enumerate() {
                let diff = (x - y).norm();
                assert!(
                    diff.is_finite(),
                    "{label}: non-finite c64 diff at {idx}: {x} vs {y}"
                );
                max_err = max_err.max(diff);
            }
        }
        other => panic!("unsupported dtype {other:?}"),
    }
    max_err
}

fn max_r_structure_err(label: &str, dtype: DType, r: &Tensor, gauge: QrGauge) -> f64 {
    let k = r.shape()[0];
    let n = r.shape()[1];
    let mut max_err = 0.0_f64;
    match dtype {
        DType::F64 => {
            let vals = r.as_slice::<f64>().expect("f64 r slice");
            for col in 0..n {
                for row in (col + 1)..k {
                    let v = vals[row + col * k].abs();
                    assert!(v.is_finite(), "{label}: non-finite lower R({row}, {col})");
                    max_err = max_err.max(v);
                }
            }
            if gauge == QrGauge::PositiveDiagonal {
                for i in 0..k {
                    let diag = vals[i + i * k];
                    assert!(diag.is_finite(), "{label}: non-finite R({i}, {i})");
                    if diag < 0.0 {
                        max_err = max_err.max(-diag);
                    }
                }
            }
        }
        DType::C64 => {
            let vals = r.as_slice::<Complex64>().expect("c64 r slice");
            for col in 0..n {
                for row in (col + 1)..k {
                    let v = vals[row + col * k].norm();
                    assert!(v.is_finite(), "{label}: non-finite lower R({row}, {col})");
                    max_err = max_err.max(v);
                }
            }
            if gauge == QrGauge::PositiveDiagonal {
                for i in 0..k {
                    let diag = vals[i + i * k];
                    assert!(
                        diag.re.is_finite() && diag.im.is_finite(),
                        "{label}: non-finite R({i}, {i})"
                    );
                    max_err = max_err.max(diag.im.abs());
                    if diag.re < 0.0 {
                        max_err = max_err.max(-diag.re);
                    }
                }
            }
        }
        other => panic!("unsupported dtype {other:?}"),
    }
    max_err
}

fn verify_case_numerics(
    backend: &mut CudaEngine,
    spec: CaseSpec,
    host_a: &Tensor,
    state: &HouseholderQr<Tensor>,
    options: QrOptions,
) -> (f64, f64, f64) {
    let m = spec.rows;
    let n = spec.cols;
    let k = m.min(n);

    // Every case verifies gauge-matched `Q_thin * R == A`, `Q_thin^H * Q_thin == I_k`,
    // and R's upper-trapezoidal / gauge structure outside timing so an all-zero or
    // malformed factor can never pass.
    let q_thin_dev = state
        .q_columns(0..k, options, backend)
        .expect("untimed Q_thin");
    let r_dev = state.r(options, backend).expect("untimed R");
    let q_thin_host = download_tensor(backend.runtime(), &q_thin_dev).expect("download Q_thin");
    let r_host = download_tensor(backend.runtime(), &r_dev).expect("download R");
    assert_shape_and_finite(spec.name, spec.dtype, &q_thin_host, &[m, k]);
    assert_shape_and_finite(spec.name, spec.dtype, &r_host, &[k, n]);

    let a_mat = tensor_to_mat_c64(spec.dtype, host_a);
    let q_thin_mat = tensor_to_mat_c64(spec.dtype, &q_thin_host);
    let r_mat = tensor_to_mat_c64(spec.dtype, &r_host);
    let recon_mat = q_thin_mat.as_ref() * r_mat.as_ref();
    let recon_err = max_mat_diff(spec.name, &recon_mat, &a_mat);

    let eye_k = Mat::from_fn(k, k, |r, c| {
        if r == c {
            Complex64::new(1.0, 0.0)
        } else {
            Complex64::new(0.0, 0.0)
        }
    });
    let gram_k = q_thin_mat.as_ref().adjoint() * q_thin_mat.as_ref();
    let mut ortho_err = max_mat_diff(spec.name, &gram_k, &eye_k);
    let mut structure_or_slice_err =
        max_r_structure_err(spec.name, spec.dtype, &r_host, spec.gauge);

    if let CaseKind::QColumns { start, end } = spec.kind {
        let full_dev = state
            .q_columns(0..m, options, backend)
            .expect("untimed full Q");
        let sub_dev = state
            .q_columns(start..end, options, backend)
            .expect("untimed sub Q");
        let full_host = download_tensor(backend.runtime(), &full_dev).expect("download full Q");
        let sub_host = download_tensor(backend.runtime(), &sub_dev).expect("download sub Q");
        let slice_err = max_slice_diff(spec.name, spec.dtype, &sub_host, &full_host, start..end, m);
        let full_mat = tensor_to_mat_c64(spec.dtype, &full_host);
        let eye_m = Mat::from_fn(m, m, |r, c| {
            if r == c {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            }
        });
        let gram_m = full_mat.as_ref().adjoint() * full_mat.as_ref();
        ortho_err = ortho_err.max(max_mat_diff(spec.name, &gram_m, &eye_m));
        structure_or_slice_err = structure_or_slice_err.max(slice_err);
    }

    (recon_err, ortho_err, structure_or_slice_err)
}

fn run_case(backend: &mut CudaEngine, spec: CaseSpec, config: &Config) -> CaseRecord {
    let host_a = host_matrix(spec.dtype, spec.rows, spec.cols);
    let device_a = upload_tensor(backend.runtime(), &host_a).expect("upload benchmark matrix");
    let state: HouseholderQr<Tensor> = device_a
        .householder_qr(backend)
        .expect("build compact QR state");
    let options = QrOptions::default().gauge(spec.gauge);

    let (recon_err, ortho_err, structure_or_slice_err) =
        verify_case_numerics(backend, spec, &host_a, &state, options);
    let max_abs_err = recon_err.max(ortho_err).max(structure_or_slice_err);
    assert!(
        max_abs_err.is_finite() && max_abs_err < NUMERICAL_TOL,
        "{}: untimed correctness check failed (recon={recon_err:.3e}, ortho={ortho_err:.3e}, struct_or_slice={structure_or_slice_err:.3e})",
        spec.name
    );

    let ops_per_sample = match spec.kind {
        CaseKind::QColumns { .. } => config.q_ops_per_sample,
        CaseKind::R => config.r_ops_per_sample,
    };

    let total_iters = config.warmups + config.samples;
    let mut per_op_samples_us = Vec::with_capacity(config.samples);
    for iter in 0..total_iters {
        backend.runtime().synchronize().expect("pre-sample sync");
        let t0 = Instant::now();
        for _ in 0..ops_per_sample {
            let out = match spec.kind {
                CaseKind::QColumns { start, end } => state
                    .q_columns(start..end, options, backend)
                    .expect("q_columns"),
                CaseKind::R => state.r(options, backend).expect("r"),
            };
            black_box(out);
        }
        backend.runtime().synchronize().expect("post-sample sync");
        let elapsed_us = t0.elapsed().as_secs_f64() * 1.0e6;
        if iter >= config.warmups {
            per_op_samples_us.push(elapsed_us / (ops_per_sample as f64));
        }
    }

    let mut sorted = per_op_samples_us.clone();
    sorted.sort_by(f64::total_cmp);
    let q1_us = quantile(&sorted, 0.25);
    let median_us = quantile(&sorted, 0.50);
    let q3_us = quantile(&sorted, 0.75);
    let iqr_us = q3_us - q1_us;
    let min_us = sorted[0];
    let max_us = sorted[sorted.len() - 1];

    CaseRecord {
        case: spec.name,
        dtype: dtype_label(spec.dtype),
        rows: spec.rows,
        cols: spec.cols,
        ops_per_sample,
        warmups: config.warmups,
        samples: config.samples,
        cpu_affinity: process_affinity(),
        median_us,
        q1_us,
        q3_us,
        iqr_us,
        min_us,
        max_us,
        recon_err,
        ortho_err,
        structure_or_slice_err,
        max_abs_err,
        per_op_samples_us,
    }
}

fn main() {
    let config = parse_args().unwrap_or_else(|error| panic!("{error}"));
    assert!(
        gpu_available(),
        "cuda_householder_qr_projection requires an available CUDA GPU"
    );
    let mut backend = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA device 0");
    let mut records = Vec::new();
    for &spec in CASES {
        if let Some(filter) = &config.filter
            && !spec.name.contains(filter.as_str())
        {
            continue;
        }
        records.push(run_case(&mut backend, spec, &config));
    }
    if config.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&records).expect("serialize benchmark records")
        );
    } else {
        println!(
            "{:<52} {:>4} {:>6} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "case", "ops", "n", "median_us", "iqr_us", "q1_us", "q3_us", "max_err"
        );
        for rec in &records {
            println!(
                "{:<52} {:>4} {:>6} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>10.2e}",
                rec.case,
                rec.ops_per_sample,
                rec.samples,
                rec.median_us,
                rec.iqr_us,
                rec.q1_us,
                rec.q3_us,
                rec.max_abs_err
            );
        }
    }
}
