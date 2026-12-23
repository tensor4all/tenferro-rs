//! Softmax family forward and backward (`vjp`), tracked eager and traced.
//!
//! Only public entry points are used, so the same file also runs on a revision
//! that records the primitive composite. `TENFERRO_BENCH_THREADS` sets the CPU
//! engine's thread count (default 1):
//! `TENFERRO_BENCH_THREADS=8 cargo bench -p tenferro-ad --bench softmax_row`.

use std::env;
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion};
use tenferro_ad::{EagerRuntime, Tensor, TracedTensorAdExt};
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_runtime::{ExecutionEngine, GraphCompiler, Runtime, TraceContext, TracedTensor};

const CASES: &[([usize; 2], isize)] = &[([1024, 1024], 0), ([1024, 1024], 1), ([262_144, 4], 0)];
/// Name, log form, masked form.
const FORMS: &[(&str, bool, bool)] = &[
    ("softmax", false, false),
    ("log_softmax", true, false),
    ("masked_softmax", false, true),
    ("masked_log_softmax", true, true),
];

fn bench_threads() -> usize {
    env::var("TENFERRO_BENCH_THREADS")
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&threads| threads > 0)
        .unwrap_or(1)
}

/// Fixed inputs of one shape: `x`, the cotangent, and the mask (one in five out).
struct Inputs {
    x: Tensor,
    dy: Tensor,
    mask: Tensor,
}

fn inputs(shape: [usize; 2], single: bool) -> Inputs {
    let len = shape[0] * shape[1];
    let values = |step: f64| -> Tensor {
        let data = (0..len).map(|i| (i as f64 * step).sin() * 3.0);
        if single {
            Tensor::from_vec_col_major(shape.to_vec(), data.map(|v| v as f32).collect()).unwrap()
        } else {
            Tensor::from_vec_col_major(shape.to_vec(), data.collect::<Vec<f64>>()).unwrap()
        }
    };
    let mask = (0..len).map(|i| i % 5 != 0).collect::<Vec<bool>>();
    Inputs {
        x: values(0.37),
        dy: values(0.71),
        mask: Tensor::from_vec_col_major(shape.to_vec(), mask).unwrap(),
    }
}

fn traced(x: &TracedTensor, mask: &TracedTensor, axis: isize, form: (bool, bool)) -> TracedTensor {
    match form {
        (false, false) => x.softmax(axis),
        (true, false) => x.log_softmax(axis),
        (false, true) => x.masked_softmax(mask, axis),
        (true, true) => x.masked_log_softmax(mask, axis),
    }
    .unwrap()
}

fn bench_softmax_row(c: &mut Criterion) {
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
        for (dtype, single) in [("f32", true), ("f64", false)] {
            let data = inputs(shape, single);
            let x = eager.variable_from(data.x).unwrap();
            let dy = eager.constant_from(data.dy).unwrap();
            let mask = eager.constant_from(data.mask).unwrap();
            for &(name, log, masked) in FORMS {
                let mut group = c.benchmark_group(format!(
                    "softmax_row/t{threads}/{name}/{dtype}/{}x{}/axis{axis}",
                    shape[0], shape[1]
                ));
                group.sample_size(20);
                let forward = |engine: &mut CpuEngine| {
                    eager
                        .with_eager_session(engine, |s| match (log, masked) {
                            (false, false) => s.softmax(&x, axis),
                            (true, false) => s.log_softmax(&x, axis),
                            (false, true) => s.masked_softmax(&x, &mask, axis),
                            (true, true) => s.masked_log_softmax(&x, &mask, axis),
                        })
                        .unwrap()
                };
                group.bench_function("eager_forward", |b| {
                    b.iter(|| black_box(forward(&mut engine)));
                });
                let y = forward(&mut engine);
                group.bench_function("eager_backward", |b| {
                    b.iter(|| {
                        let dx = eager.with_eager_session(&mut engine, |s| s.vjp(&y, &x, &dy));
                        black_box(dx.unwrap())
                    });
                });

                let trace = TraceContext::new();
                let data = inputs(shape, single);
                let leaf = |t: Tensor| trace.from_tensor_concrete_shape(t).unwrap();
                let (xt, dyt, mt) = (leaf(data.x), leaf(data.dy), leaf(data.mask));
                let yt = traced(&xt, &mt, axis, (log, masked));
                let dxt = yt.vjp(&xt, &dyt).unwrap();
                for (id, outputs) in [
                    ("traced_forward", vec![&yt]),
                    ("traced_forward_backward", vec![&yt, &dxt]),
                ] {
                    let program = GraphCompiler::new().compile(&outputs, &[]).unwrap();
                    let target = engine.target();
                    let prepared = runtime.prepare(&program, &[], &[target]).unwrap();
                    group.bench_function(id, |b| {
                        b.iter(|| {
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

criterion_group!(benches, bench_softmax_row);
criterion_main!(benches);
