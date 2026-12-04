//! tenferro-rs#2779 materialization probe: wall time of the eager paths the
//! issue says copy a whole tensor, on a compact owned `[784,128]` f32 value.
//!
//! Run pinned, one thing at a time:
//!
//! ```text
//! taskset -c 2 cargo run --release -p tenferro-ad --bench eager_materialization_probe
//! ```

use std::hint::black_box;
use std::time::Instant;

use tenferro_ad::EagerRuntime;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::Tensor;

fn cpu_now() -> String {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    stat.rsplit(')')
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(36)
        .unwrap_or("?")
        .to_string()
}

fn median_us(mut f: impl FnMut(), iters: usize, samples: usize) -> f64 {
    for _ in 0..iters {
        f();
    }
    let mut v: Vec<f64> = (0..samples)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..iters {
                f();
            }
            t.elapsed().as_nanos() as f64 / iters as f64 / 1e3
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    println!("cpu_at_start={}", cpu_now());
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let data = || -> Vec<f32> { (0..784 * 128).map(|i| (i % 17) as f32 * 0.05).collect() };

    let leaf_us = median_us(
        || {
            let leaf = ctx
                .variable_from(Tensor::from_vec_col_major(vec![784, 128], data()).expect("tensor"))
                .expect("leaf");
            black_box(leaf);
        },
        50,
        15,
    );
    println!("variable_from_784x128_f32_us={leaf_us:.2}");

    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![784, 128], data()).expect("tensor"))
        .expect("leaf");

    let transposed = ctx
        .with_eager_session(&mut engine, |s| s.transpose(&x, &[1, 0]))
        .unwrap();
    let transpose_us = median_us(
        || {
            let t = ctx
                .with_eager_session(&mut engine, |s| s.transpose(&x, &[1, 0]))
                .unwrap();
            black_box(t);
        },
        50,
        15,
    );
    println!("transpose_784x128_f32_us={transpose_us:.2}");

    let reshaped = ctx
        .with_eager_session(&mut engine, |s| s.reshape(&x, [128 * 784]))
        .unwrap();
    let reshape_us = median_us(
        || {
            let r = ctx
                .with_eager_session(&mut engine, |s| s.reshape(&x, [128 * 784]))
                .unwrap();
            black_box(r);
        },
        50,
        15,
    );
    println!("reshape_784x128_f32_us={reshape_us:.2}");

    let config = tenferro_tensor::SliceConfig {
        starts: vec![0, 0],
        limits: vec![128, 64],
        strides: vec![1, 1],
    };
    let sliced = ctx
        .with_eager_session(&mut engine, |s| s.slice(&transposed, config.clone()))
        .unwrap();
    let slice_us = median_us(
        || {
            let s = ctx
                .with_eager_session(&mut engine, |s| s.slice(&transposed, config.clone()))
                .unwrap();
            black_box(s);
        },
        50,
        15,
    );
    println!("slice_transposed_784x128_f32_us={slice_us:.2}");

    let broadcast_us = median_us(
        || {
            let b = ctx
                .with_eager_session(&mut engine, |s| {
                    s.broadcast_in_dim(&x, &[3, 784, 128], &[1, 2])
                })
                .unwrap();
            black_box(b);
        },
        50,
        15,
    );
    println!("broadcast_in_dim_784x128_f32_us={broadcast_us:.2}");

    // A tracked op with one untracked input: the constant leaf must not copy.
    let untracked = ctx
        .constant_from(Tensor::from_vec_col_major(vec![784, 128], data()).expect("tensor"))
        .expect("constant");
    let mul_us = median_us(
        || {
            let p = ctx
                .with_eager_session(&mut engine, |s| s.mul(&x, &untracked))
                .unwrap();
            black_box(p);
        },
        50,
        15,
    );
    println!("tracked_mul_with_untracked_input_784x128_f32_us={mul_us:.2}");

    println!(
        "shapes transposed={:?} reshaped={:?} sliced={:?} untracked={:?}",
        transposed.shape(),
        reshaped.shape(),
        sliced.shape(),
        ctx.with_eager_session(&mut engine, |s| s.broadcast_in_dim(
            &untracked,
            &[3, 784, 128],
            &[1, 2]
        ))
        .unwrap()
        .shape()
    );
}
