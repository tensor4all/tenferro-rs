//! #2769: per-call cost of `dot_general_read_into` on small compact rank-2 operands.
//!
//! `n x n` times `n x n`, f64 and c64, owned operands and output, serial engine,
//! called through `&mut dyn Engine` as a downstream solver does. Reports the
//! median over `SAMPLES` batches of `CALLS` calls, in ns per call. Run pinned:
//! `taskset -c 2 cargo bench -p tenferro-cpu --bench dot_general_small_into`.

use num_complex::Complex64;
use std::hint::black_box;
use std::time::Instant;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{DotGeneralConfig, Engine, Tensor, TensorRead, TensorWrite};

const SIDES: [usize; 4] = [2, 4, 8, 16];
const SAMPLES: usize = 15;
const CALLS: usize = 20_000;

fn config() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

fn f64_tensor(n: usize, salt: f64) -> Tensor {
    let v = (0..n * n)
        .map(|i| ((i * 7 + 3) % 11) as f64 * 0.25 + salt)
        .collect();
    Tensor::from_vec_col_major(vec![n, n], v).unwrap()
}

fn c64_tensor(n: usize, salt: f64) -> Tensor {
    let v = (0..n * n)
        .map(|i| {
            Complex64::new(
                ((i * 7 + 3) % 11) as f64 * 0.25 + salt,
                ((i * 5 + 1) % 13) as f64 * 0.125,
            )
        })
        .collect();
    Tensor::from_vec_col_major(vec![n, n], v).unwrap()
}

fn f32_tensor(n: usize, salt: f32) -> Tensor {
    let v = (0..n * n)
        .map(|i| ((i * 7 + 3) % 11) as f32 * 0.25 + salt)
        .collect();
    Tensor::from_vec_col_major(vec![n, n], v).unwrap()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn measure(engine: &mut dyn Engine, a: &Tensor, b: &Tensor, out: &mut Tensor) -> f64 {
    let cfg = config();
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES + 2 {
        let start = Instant::now();
        for _ in 0..CALLS {
            engine
                .dot_general_read_into(
                    TensorRead::from_tensor(black_box(a)),
                    TensorRead::from_tensor(black_box(b)),
                    &cfg,
                    TensorWrite::from_tensor(black_box(&mut *out)),
                )
                .unwrap();
        }
        samples.push(start.elapsed().as_nanos() as f64 / CALLS as f64);
    }
    // The first two batches warm the plan cache and the caches of the host.
    median(samples.split_off(2))
}

fn main() {
    println!("dtype,n,ns_per_call");
    for n in SIDES {
        let mut engine = CpuEngine::serial();
        let (a, b) = (f64_tensor(n, 0.1), f64_tensor(n, -0.2));
        let mut out = Tensor::from_vec_col_major(vec![n, n], vec![0.0_f64; n * n]).unwrap();
        println!("f64,{n},{:.1}", measure(&mut engine, &a, &b, &mut out));
    }
    for n in SIDES {
        let mut engine = CpuEngine::serial();
        let (a, b) = (c64_tensor(n, 0.1), c64_tensor(n, -0.2));
        let mut out =
            Tensor::from_vec_col_major(vec![n, n], vec![Complex64::default(); n * n]).unwrap();
        println!("c64,{n},{:.1}", measure(&mut engine, &a, &b, &mut out));
    }
    // f32 is outside the lock-free L1 table, so it measures the general path
    // (shared plan-cache lookups).
    for n in SIDES {
        let mut engine = CpuEngine::serial();
        let (a, b) = (f32_tensor(n, 0.1), f32_tensor(n, -0.2));
        let mut out = Tensor::from_vec_col_major(vec![n, n], vec![0.0_f32; n * n]).unwrap();
        println!("f32,{n},{:.1}", measure(&mut engine, &a, &b, &mut out));
    }
}
