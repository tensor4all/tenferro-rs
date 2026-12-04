//! Copies in the eager tracked path (tenferro-rs#2778, #2781): tracked `add` and
//! `backward` on `[784,128]` f32 variables, with the removed copies counted at
//! their source. Run pinned: `taskset -c 2 cargo bench -p tenferro-ad --bench eager_tracked_copies`.

use std::hint::black_box;
use std::time::Instant;
use tenferro_ad::{eager_materialization_counts as counts, EagerRuntime, Tensor};
use tenferro_cpu::CpuEngine;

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
    let mk = |salt: f32| {
        let data = (0..784 * 128)
            .map(|i| (i % 17) as f32 * 0.05 + salt)
            .collect();
        ctx.variable_from(Tensor::from_vec_col_major(vec![784, 128], data).unwrap())
            .unwrap()
    };
    let (a, b) = (mk(0.1), mk(0.2));
    let mut engine = CpuEngine::serial();

    let c0 = counts();
    ctx.with_eager_session(&mut engine, |s| s.add(&a, &b))
        .unwrap();
    let add_copies = counts().since(c0).total();
    println!(
        "tracked_add_materializations calls={} bytes={}",
        add_copies.0, add_copies.1
    );
    let add_us = median_us(
        || {
            black_box(
                ctx.with_eager_session(&mut engine, |s| s.add(&a, &b))
                    .unwrap(),
            );
        },
        200,
        15,
    );
    println!("tracked_add_784x128_f32_us={add_us:.2}");

    let loss = ctx
        .with_eager_session(&mut engine, |s| {
            let p = s.mul(&a, &b)?;
            s.reduce_sum(&p, Some(&[0, 1]))
        })
        .unwrap();
    let c0 = counts();
    ctx.clear_grads().unwrap();
    ctx.with_eager_session(&mut engine, |s| s.backward(&loss))
        .unwrap();
    let backward_copies = counts().since(c0).total();
    println!(
        "first_backward_materializations calls={} bytes={}",
        backward_copies.0, backward_copies.1
    );
    let bw_us = median_us(
        || {
            ctx.clear_grads().unwrap();
            ctx.with_eager_session(&mut engine, |s| s.backward(&loss))
                .unwrap();
        },
        100,
        15,
    );
    println!("backward_784x128_f32_us={bw_us:.2}");

    // #2780 item 0: a small backward while many unrelated tensors are alive.
    for live in [0usize, 1_000, 10_000] {
        let ctx = EagerRuntime::new().unwrap();
        let _unrelated: Vec<_> = (0..live)
            .map(|i| {
                ctx.variable_from(Tensor::from_vec_col_major(vec![2], vec![i as f32, 1.0]).unwrap())
                    .unwrap()
            })
            .collect();
        let x = ctx
            .variable_from(Tensor::from_vec_col_major(vec![4], vec![0.1f32; 4]).unwrap())
            .unwrap();
        let w = ctx
            .variable_from(Tensor::from_vec_col_major(vec![4], vec![0.2f32; 4]).unwrap())
            .unwrap();
        let mut engine = CpuEngine::serial();
        let loss = ctx
            .with_eager_session(&mut engine, |s| {
                let p = s.mul(&x, &w)?;
                s.reduce_sum(&p, Some(&[0]))
            })
            .unwrap();
        let us = median_us(
            || {
                // Clear only the two leaves: `clear_grads()` itself sweeps every live slot and
                // would hide what `backward` costs.
                x.clear_grad().unwrap();
                w.clear_grad().unwrap();
                ctx.with_eager_session(&mut engine, |s| s.backward(&loss))
                    .unwrap();
            },
            50,
            15,
        );
        println!("small_backward_live_{live}_us={us:.2}");
    }
    println!("cpu_at_end={}", cpu_now());
}
