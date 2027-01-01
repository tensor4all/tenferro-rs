//! Prototype benchmark for #3527: fresh output first touch and page faults.
//!
//! Usage: first_touch_bench <dot|add> <threads> <fresh|kept> <mib_csv> [reps]

use tenferro_cpu::{CpuEngine, Pool};
use tenferro_tensor::{
    DType, DotGeneralConfig, ElementwiseReadOp, Tensor, TensorDot, TensorElementwise, TensorRead,
    TensorWrite,
};

#[cfg(target_os = "linux")]
fn ru_minflt() -> i64 {
    let stat = std::fs::read_to_string("/proc/self/stat").expect("read /proc/self/stat");
    let (_, after_comm) = stat
        .rsplit_once(')')
        .expect("/proc/self/stat has a comm field");
    // Field 10 of /proc/self/stat is minflt; after the comm field it is the
    // eighth whitespace-separated field (state, ppid, pgrp, session, tty_nr,
    // tpgid, flags, minflt).
    after_comm
        .split_whitespace()
        .nth(7)
        .and_then(|value| value.parse::<i64>().ok())
        .expect("/proc/self/stat has a minflt field")
}

#[cfg(not(target_os = "linux"))]
fn ru_minflt() -> i64 {
    eprintln!("first_touch_bench counts minor faults via /proc/self/stat and runs on Linux only");
    std::process::exit(2);
}

fn engine(threads: usize, fresh: bool) -> CpuEngine {
    let mut engine = if threads <= 1 {
        CpuEngine::serial()
    } else {
        CpuEngine::new(
            Pool::builder()
                .threads(threads)
                .build()
                .expect("benchmark pool"),
        )
    };
    if fresh {
        engine.set_buffer_pool_limit_bytes(0);
    }
    engine
}

fn dot_shape(bytes: usize) -> (usize, usize, usize) {
    let m = 500usize;
    let k = 2000usize;
    let n = (bytes / (m * std::mem::size_of::<f64>())).max(1);
    (m, k, n)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let op = args.get(1).map(String::as_str).unwrap_or("dot");
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    let output_mode = args.get(3).map(String::as_str).unwrap_or("fresh");
    let mibs: Vec<usize> = args
        .get(4)
        .map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 4, 16, 64, 256, 1024]);
    let reps: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(3);
    let fresh = output_mode != "kept";
    let page = 4096usize;

    let mode = std::env::var("TENFERRO_FIRST_TOUCH_MODE").unwrap_or_else(|_| "default".into());
    let min_bytes =
        std::env::var("TENFERRO_FIRST_TOUCH_MIN_BYTES").unwrap_or_else(|_| "default".into());
    println!(
        "# op={op} threads={threads} output_mode={output_mode} first_touch_mode={mode} min_bytes={min_bytes}"
    );
    println!("op,threads,output_mode,bytes,minflt,minflt_per_page,min_ms,median_ms");

    for mib in mibs {
        let bytes = mib * 1024 * 1024;
        let (m, k, n) = dot_shape(bytes);
        let (lhs, rhs) = if op == "dot" {
            (
                Tensor::from_vec_col_major(vec![m, k], vec![1.0_f64; m * k]).unwrap(),
                Tensor::from_vec_col_major(vec![k, n], vec![1.0_f64; k * n]).unwrap(),
            )
        } else {
            (
                Tensor::from_vec_col_major(vec![m, n], vec![1.0_f64; m * n]).unwrap(),
                Tensor::from_vec_col_major(vec![m, n], vec![1.0_f64; m * n]).unwrap(),
            )
        };
        let mut engine = engine(threads, fresh);
        let config = DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        let mut kept = if fresh {
            None
        } else {
            Some(Tensor::from_vec_col_major(vec![m, n], vec![0.0_f64; m * n]).unwrap())
        };

        // Warm up plans and input pages outside the measurement.
        let run_once = |engine: &mut CpuEngine, kept: &mut Option<Tensor>| {
            if op == "dot" {
                let l = TensorRead::from_tensor(&lhs);
                let r = TensorRead::from_tensor(&rhs);
                if let Some(out) = kept.as_mut() {
                    engine
                        .dot_general_read_into(l, r, &config, TensorWrite::from_tensor(out))
                        .unwrap();
                } else {
                    let out = engine.dot_general_read(l, r, &config).unwrap();
                    std::hint::black_box(&out);
                }
            } else {
                let a = TensorRead::from_tensor(&lhs);
                let b = TensorRead::from_tensor(&rhs);
                if let Some(out) = kept.as_mut() {
                    engine
                        .elementwise_read_into(
                            ElementwiseReadOp::Add,
                            &[a, b],
                            TensorWrite::from_tensor(out),
                        )
                        .unwrap();
                } else {
                    let out = engine.add_read(a, b).unwrap();
                    std::hint::black_box(&out);
                }
            }
        };

        run_once(&mut engine, &mut kept);

        let mut samples: Vec<(i64, f64)> = Vec::with_capacity(reps);
        for _ in 0..reps {
            let f0 = ru_minflt();
            let t0 = std::time::Instant::now();
            run_once(&mut engine, &mut kept);
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let f1 = ru_minflt();
            samples.push((f1 - f0, ms));
        }
        samples.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let min_ms = samples[0].1;
        let median_ms = samples[samples.len() / 2].1;
        let mut flts: Vec<i64> = samples.iter().map(|s| s.0).collect();
        flts.sort();
        let minflt = flts[flts.len() / 2];
        let pages = bytes.div_ceil(page) as f64;
        println!(
            "{op},{threads},{output_mode},{bytes},{minflt},{:.2},{:.2},{:.2}",
            minflt as f64 / pages,
            min_ms,
            median_ms
        );
        let _ = (lhs.dtype(), rhs.dtype(), DType::F64);
    }
}
