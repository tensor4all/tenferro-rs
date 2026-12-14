//! CUDA compact-Householder `q_columns` and `r` projection benchmark (#3110).
//!
//! Measures steady-state host API call plus device synchronization with matched
//! `ops_per_sample` per case, reporting per-operation median, Q1, Q3, IQR,
//! min, and max in microseconds alongside untimed correctness residuals against
//! full Q (`0..m`) and R.
//!
//! Setup (deterministic input generation, upload, compact QR state construction,
//! and untimed numerical checks) is outside the timed loop.

use std::env;
use std::hint::black_box;
use std::ops::Range;
use std::time::Instant;

use num_complex::Complex64;
use serde::Serialize;
use tenferro_gpu::cuda::{download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine};
use tenferro_linalg::{HouseholderQr, LinalgOps, QrGauge, QrOptions};
use tenferro_tensor::{DType, Tensor};

const DEFAULT_Q_OPS_PER_SAMPLE: usize = 64;
const DEFAULT_R_OPS_PER_SAMPLE: usize = 128;
const DEFAULT_WARMUPS: usize = 5;
const DEFAULT_SAMPLES: usize = 40;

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
    median_us: f64,
    q1_us: f64,
    q3_us: f64,
    iqr_us: f64,
    min_us: f64,
    max_us: f64,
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

fn host_matrix(dtype: DType, rows: usize, cols: usize) -> Tensor {
    let mut rng = SplitMix64::new(0x5EED_3110_0000_0001);
    let count = rows * cols;
    match dtype {
        DType::F64 => {
            let data: Vec<f64> = (0..count).map(|_| rng.next_uniform()).collect();
            Tensor::from_vec_col_major(vec![rows, cols], data).expect("host f64 matrix")
        }
        DType::C64 => {
            let data: Vec<Complex64> = (0..count)
                .map(|_| Complex64::new(rng.next_uniform(), rng.next_uniform()))
                .collect();
            Tensor::from_vec_col_major(vec![rows, cols], data).expect("host c64 matrix")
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

fn max_slice_diff(
    dtype: DType,
    actual: &Tensor,
    full: &Tensor,
    range: Range<usize>,
    m: usize,
) -> f64 {
    match dtype {
        DType::F64 => {
            let a = actual.as_slice::<f64>().expect("f64 slice");
            let f =
                &full.as_slice::<f64>().expect("f64 full slice")[range.start * m..range.end * m];
            a.iter()
                .zip(f)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max)
        }
        DType::C64 => {
            let a = actual.as_slice::<Complex64>().expect("c64 slice");
            let f = &full.as_slice::<Complex64>().expect("c64 full slice")
                [range.start * m..range.end * m];
            a.iter()
                .zip(f)
                .map(|(x, y)| (*x - *y).norm())
                .fold(0.0_f64, f64::max)
        }
        other => panic!("unsupported dtype {other:?}"),
    }
}

fn max_r_lower_and_diag_err(dtype: DType, r: &Tensor, gauge: QrGauge) -> f64 {
    let k = r.shape()[0];
    let n = r.shape()[1];
    let mut max_err = 0.0_f64;
    match dtype {
        DType::F64 => {
            let vals = r.as_slice::<f64>().expect("f64 r slice");
            for col in 0..n {
                for row in (col + 1)..k {
                    max_err = max_err.max(vals[row + col * k].abs());
                }
            }
            if gauge == QrGauge::PositiveDiagonal {
                for i in 0..k {
                    let diag = vals[i + i * k];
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
                    max_err = max_err.max(vals[row + col * k].norm());
                }
            }
            if gauge == QrGauge::PositiveDiagonal {
                for i in 0..k {
                    let diag = vals[i + i * k];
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

fn run_case(backend: &mut CudaEngine, spec: CaseSpec, config: &Config) -> CaseRecord {
    let host_a = host_matrix(spec.dtype, spec.rows, spec.cols);
    let device_a = upload_tensor(backend.runtime(), &host_a).expect("upload benchmark matrix");
    let state: HouseholderQr<Tensor> = device_a
        .householder_qr(backend)
        .expect("build compact QR state");
    let options = QrOptions::default().gauge(spec.gauge);

    // Untimed numerical check against full Q or R structural invariants.
    let max_abs_err = match spec.kind {
        CaseKind::QColumns { start, end } => {
            let full_dev = state
                .q_columns(0..spec.rows, options, backend)
                .expect("untimed full Q");
            let sub_dev = state
                .q_columns(start..end, options, backend)
                .expect("untimed sub Q");
            let full_host = download_tensor(backend.runtime(), &full_dev).expect("download full Q");
            let sub_host = download_tensor(backend.runtime(), &sub_dev).expect("download sub Q");
            max_slice_diff(spec.dtype, &sub_host, &full_host, start..end, spec.rows)
        }
        CaseKind::R => {
            let r_dev = state.r(options, backend).expect("untimed R");
            let r_host = download_tensor(backend.runtime(), &r_dev).expect("download R");
            max_r_lower_and_diag_err(spec.dtype, &r_host, spec.gauge)
        }
    };
    assert!(
        max_abs_err < 1.0e-10,
        "{}: untimed correctness check failed (max_abs_err={max_abs_err:.3e})",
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
        median_us,
        q1_us,
        q3_us,
        iqr_us,
        min_us,
        max_us,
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
