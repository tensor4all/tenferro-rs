//! Eager backward over the rules whose residual declaration tenferro-rs#2782
//! completed: `rem`, `sqrt`, `rsqrt`, `pow`, `maximum`, `minimum`,
//! `reduce_prod`, `reduce_max`, `reduce_min`.
//!
//! Single-threaded. With `RESIDUAL_BENCH_DUMP=<path>` the gradients (as f64 bit
//! patterns, one per line) are written once before timing, so two builds can be
//! compared for correctness.

use std::env;
use std::fmt::Write as _;
use std::sync::Arc;

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};

fn tensor(n: usize, seed: usize, lo: f64, hi: f64) -> Tensor {
    let data = (0..n)
        .map(|i| lo + (hi - lo) * (((i * 37 + seed * 101 + 13) % 997) as f64 / 997.0))
        .collect();
    Tensor::from_vec_col_major(vec![n], data).unwrap()
}

struct Fixture {
    ctx: Arc<EagerRuntime>,
    leaves: Vec<EagerTensor>,
    loss: EagerTensor,
}

/// The graph under test: all rules, the one named by `RESIDUAL_BENCH_OP`, or
/// all but the comma-separated `RESIDUAL_BENCH_SKIP`.
fn fixture(n: usize) -> Fixture {
    let only = env::var("RESIDUAL_BENCH_OP").ok();
    let skip = env::var("RESIDUAL_BENCH_SKIP").unwrap_or_default();
    let on = |name: &str| {
        only.as_deref().is_none_or(|o| o == name) && !skip.split(',').any(|k| k == name)
    };
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx.variable_from(tensor(n, 1, 0.5, 2.5)).unwrap();
    let y = ctx.variable_from(tensor(n, 2, 0.5, 2.5)).unwrap();
    let w = ctx.variable_from(tensor(n, 3, 0.5, 2.5)).unwrap();
    let near_one = ctx.variable_from(tensor(n, 4, 0.97, 1.03)).unwrap();
    let loss = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            let z = s.add(&x, &y)?; // handle dropped on return
            let xy = s.mul(&x, &y)?;
            let yw = s.mul(&y, &w)?;
            let xw = s.add(&x, &w)?;
            let mut terms: Vec<EagerTensor> = Vec::new();
            if on("rem") {
                terms.push(s.rem(&z, &w)?);
            }
            if on("sqrt") {
                terms.push(s.sqrt(&xy)?);
            }
            if on("rsqrt") {
                terms.push(s.rsqrt(&xw)?);
            }
            let t4 = s.pow(&w, &y)?;
            if on("pow") {
                terms.push(t4.clone());
            }
            let t5 = s.maximum(&x, &yw)?;
            if on("maximum") {
                terms.push(t5.clone());
            }
            if on("minimum") {
                terms.push(s.minimum(&t4, &t5)?);
            }
            let mut total = None;
            for t in &terms {
                let r = s.reduce_sum(t, None)?;
                total = Some(match total {
                    None => r,
                    Some(acc) => s.add(&acc, &r)?,
                });
            }
            for (name, r) in [
                ("reduce_prod", s.reduce_prod(&near_one, None)?),
                ("reduce_max", s.reduce_max(&xy, None)?),
                ("reduce_min", s.reduce_min(&yw, None)?),
            ] {
                if on(name) {
                    total = Some(match total {
                        None => r,
                        Some(acc) => s.add(&acc, &r)?,
                    });
                }
            }
            tenferro_ad::Result::Ok(total.expect("at least one rule selected"))
        })
        .unwrap();
    Fixture {
        ctx,
        leaves: vec![x, y, w, near_one],
        loss,
    }
}

fn run_backward(f: &Fixture) {
    f.ctx.clear_grads().unwrap();
    f.loss
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.backward(&f.loss)
        })
        .unwrap();
}

fn dump(f: &Fixture, n: usize, out: &mut String) {
    run_backward(f);
    for (index, leaf) in f.leaves.iter().enumerate() {
        let Some(grad) = leaf.grad().unwrap() else {
            continue;
        };
        for g in grad.as_slice::<f64>().unwrap() {
            writeln!(out, "{n} {index} {:016x}", g.to_bits()).unwrap();
        }
    }
}

fn bench(c: &mut Criterion) {
    let sizes = [16usize, 1024];
    let fixtures: Vec<_> = sizes.iter().map(|&n| (n, fixture(n))).collect();
    if let Ok(path) = env::var("RESIDUAL_BENCH_DUMP") {
        let mut out = String::new();
        for (n, f) in &fixtures {
            dump(f, *n, &mut out);
        }
        std::fs::write(path, out).unwrap();
    }
    let mut group = c.benchmark_group("tenferro_ad/eager_residual_rules/threads_1");
    for (n, f) in &fixtures {
        run_backward(f);
        group.bench_function(BenchmarkId::new("backward", n), |b| {
            b.iter(|| {
                run_backward(black_box(f));
                black_box(f.leaves.iter().filter_map(|l| l.grad().unwrap()).count());
            })
        });
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
