//! #2769: per-call cost of the eager small-operand paths that share the view
//! and layout costs: the general (non-L1) `dot_general_read_into` route (f32,
//! and rank-3 f64), `add_read`, `scale_read_into` and `reduce_sum_read`.
//!
//! Serial engine, owned operands, median over `SAMPLES` batches of `CALLS`
//! calls in ns per call. Run pinned:
//! `taskset -c 2 cargo bench -p tenferro-cpu --bench eager_small_ops`.

use std::hint::black_box;
use std::time::Instant;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    ContractionScalar, DotGeneralConfig, Engine, Tensor, TensorRead, TensorWrite,
};

const SAMPLES: usize = 15;
const CALLS: usize = 20_000;

/// `EAGER_SMALL_OPS_ONLY=<op>` restricts the run to one row family and
/// `EAGER_SMALL_OPS_CALLS=<n>` shortens the batch (for instruction profiling).
fn wanted(op: &str) -> bool {
    std::env::var("EAGER_SMALL_OPS_ONLY").map_or(true, |only| only == op)
}

fn calls() -> usize {
    std::env::var("EAGER_SMALL_OPS_CALLS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(CALLS)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn time(mut call: impl FnMut()) -> f64 {
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES + 2 {
        let start = Instant::now();
        for _ in 0..calls() {
            call();
        }
        samples.push(start.elapsed().as_nanos() as f64 / calls() as f64);
    }
    median(samples.split_off(2))
}

fn matmul_cfg() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

fn batched_cfg() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1usize].as_slice().into(),
        rhs_contracting_dims: [0usize].as_slice().into(),
        lhs_batch_dims: [2usize].as_slice().into(),
        rhs_batch_dims: [2usize].as_slice().into(),
    }
}

fn f32_mat(n: usize, salt: f32) -> Tensor {
    let v = (0..n * n)
        .map(|i| ((i * 7 + 3) % 11) as f32 * 0.25 + salt)
        .collect();
    Tensor::from_vec_col_major(vec![n, n], v).unwrap()
}

fn f64_cube(n: usize, salt: f64) -> Tensor {
    let v = (0..n * n * 2)
        .map(|i| ((i * 7 + 3) % 11) as f64 * 0.25 + salt)
        .collect();
    Tensor::from_vec_col_major(vec![n, n, 2], v).unwrap()
}

fn main() {
    println!("op,n,ns_per_call");
    for n in [2usize, 4, 8, 16].into_iter().filter(|_| wanted("dot")) {
        let mut engine = CpuEngine::serial();
        let e: &mut dyn Engine = &mut engine;
        let (a, b) = (f32_mat(n, 0.1), f32_mat(n, -0.2));
        let mut out = Tensor::from_vec_col_major(vec![n, n], vec![0.0_f32; n * n]).unwrap();
        let cfg = matmul_cfg();
        let ns = time(|| {
            e.dot_general_read_into(
                TensorRead::from_tensor(black_box(&a)),
                TensorRead::from_tensor(black_box(&b)),
                &cfg,
                TensorWrite::from_tensor(black_box(&mut out)),
            )
            .unwrap();
        });
        println!("dot_f32,{n},{ns:.1}");
    }
    for n in [2usize, 4, 8, 16].into_iter().filter(|_| wanted("dot")) {
        let mut engine = CpuEngine::serial();
        let e: &mut dyn Engine = &mut engine;
        let (a, b) = (f64_cube(n, 0.1), f64_cube(n, -0.2));
        let mut out = Tensor::from_vec_col_major(vec![n, n, 2], vec![0.0_f64; n * n * 2]).unwrap();
        let cfg = batched_cfg();
        let ns = time(|| {
            e.dot_general_read_into(
                TensorRead::from_tensor(black_box(&a)),
                TensorRead::from_tensor(black_box(&b)),
                &cfg,
                TensorWrite::from_tensor(black_box(&mut out)),
            )
            .unwrap();
        });
        println!("dot_f64_rank3_batched,{n},{ns:.1}");
    }
    let n = 4;
    let mut engine = CpuEngine::serial();
    let e: &mut dyn Engine = &mut engine;
    let (a, b) = (f32_mat(n, 0.1), f32_mat(n, -0.2));
    let ns = if !wanted("add") {
        0.0
    } else {
        time(|| {
            black_box(
                e.add_read(
                    TensorRead::from_tensor(black_box(&a)),
                    TensorRead::from_tensor(black_box(&b)),
                )
                .unwrap(),
            );
        })
    };
    println!("add,{n},{ns:.1}");
    let mut out = Tensor::from_vec_col_major(vec![n, n], vec![0.0_f32; n * n]).unwrap();
    let ns = if !wanted("scale") {
        0.0
    } else {
        time(|| {
            e.scale_read_into(
                ContractionScalar::F32(2.0),
                TensorRead::from_tensor(black_box(&a)),
                TensorWrite::from_tensor(black_box(&mut out)),
            )
            .unwrap();
        })
    };
    println!("scale_real,{n},{ns:.1}");
    let ns = if !wanted("reduce") {
        0.0
    } else {
        time(|| {
            black_box(
                e.reduce_sum_read(TensorRead::from_tensor(black_box(&a)), &[0, 1])
                    .unwrap(),
            );
        })
    };
    println!("reduce_sum,{n},{ns:.1}");
}
