//! Norm family forward and backward (`vjp`), tracked eager and traced.
//!
//! Only public entry points are used, so the same file also runs on a revision
//! that records the primitive composite. `eager_vjp_input` differentiates with
//! respect to `x` and `eager_vjp_params` with respect to `weight` and `bias`.
//! `TENFERRO_BENCH_THREADS` sets the CPU engine's thread count (default 1):
//! `TENFERRO_BENCH_THREADS=8 cargo bench -p tenferro-ad --bench norm_row`.

use std::env;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use tenferro_ad::{EagerRuntime, Tensor, TracedTensorAdExt};
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext};

const EPS: f64 = 1e-5;
const CASES: &[([usize; 2], isize)] = &[([1024, 1024], 0), ([1024, 1024], 1), ([262_144, 4], 0)];

fn bench_threads() -> usize {
    env::var("TENFERRO_BENCH_THREADS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&threads| threads > 0)
        .unwrap_or(1)
}

fn values(shape: &[usize], step: f64, single: bool) -> Tensor {
    let len: usize = shape.iter().product();
    let data = (0..len).map(|i| (i as f64 * step).sin() * 3.0);
    if single {
        Tensor::from_vec_col_major(shape.to_vec(), data.map(|v| v as f32).collect()).unwrap()
    } else {
        Tensor::from_vec_col_major(shape.to_vec(), data.collect::<Vec<f64>>()).unwrap()
    }
}

fn bench_norm_row(c: &mut Criterion) {
    let threads = bench_threads();
    let mut engine = CpuEngine::new(Pool::builder().threads(threads).build().unwrap());
    assert_eq!(engine.num_threads(), threads);
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();
    let eager = EagerRuntime::new().unwrap();

    for &(shape, axis) in CASES {
        let n = shape[axis as usize];
        for (dtype, single) in [("f32", true), ("f64", false)] {
            let x = eager.variable_from(values(&shape, 0.37, single)).unwrap();
            let dy = eager.constant_from(values(&shape, 0.71, single)).unwrap();
            let w = eager.variable_from(values(&[n], 0.13, single)).unwrap();
            let b = eager.variable_from(values(&[n], 0.29, single)).unwrap();
            for (name, center) in [("layer_norm", true), ("rms_norm", false)] {
                let mut group = c.benchmark_group(format!(
                    "norm_row/t{threads}/{name}/{dtype}/{}x{}/axis{axis}",
                    shape[0], shape[1]
                ));
                group.sample_size(20);
                let forward = |engine: &mut CpuEngine| {
                    eager
                        .with_eager_session(engine, |s| {
                            if center {
                                s.layer_norm(&x, axis, Some(&w), Some(&b), EPS)
                            } else {
                                s.rms_norm(&x, axis, Some(&w), None, EPS)
                            }
                        })
                        .unwrap()
                };
                group.bench_function("eager_forward", |bench| {
                    bench.iter(|| black_box(forward(&mut engine)));
                });
                let y = forward(&mut engine);
                group.bench_function("eager_vjp_input", |bench| {
                    bench.iter(|| {
                        let dx = eager.with_eager_session(&mut engine, |s| s.vjp(&y, &x, &dy));
                        black_box(dx.unwrap())
                    });
                });
                group.bench_function("eager_vjp_params", |bench| {
                    bench.iter(|| {
                        let dw = eager.with_eager_session(&mut engine, |s| s.vjp(&y, &w, &dy));
                        black_box(dw.unwrap())
                    });
                });

                let trace = TraceContext::new();
                let leaf = |t: Tensor| trace.from_tensor_concrete_shape(t).unwrap();
                let xt = leaf(values(&shape, 0.37, single));
                let dyt = leaf(values(&shape, 0.71, single));
                let wt = leaf(values(&[n], 0.13, single));
                let bt = leaf(values(&[n], 0.29, single));
                let yt = if center {
                    xt.layer_norm(axis, Some(&wt), Some(&bt), EPS)
                } else {
                    xt.rms_norm(axis, Some(&wt), None, EPS)
                }
                .unwrap();
                let dxt = yt.vjp(&xt, &dyt).unwrap();
                let dwt = yt.vjp(&wt, &dyt).unwrap();
                for (id, outputs) in [
                    ("traced_forward", vec![&yt]),
                    ("traced_forward_backward", vec![&yt, &dxt, &dwt]),
                ] {
                    let program = GraphCompiler::new().compile(&outputs, &[]).unwrap();
                    let target = engine.target();
                    let prepared = runtime.prepare(&program, &[], &[target]).unwrap();
                    group.bench_function(id, |bench| {
                        bench.iter(|| {
                            let engines: &mut [&mut dyn ExecutionEngine] = &mut [&mut engine];
                            black_box(runtime.run(engines, &prepared, &[]).unwrap());
                        });
                    });
                }
                group.finish();
            }
        }
    }
}

criterion_group!(benches, bench_norm_row);
criterion_main!(benches);
