//! #2796 / #2791: end-to-end cost of one run of a prepared program.
//!
//! Prepared chains of `exp`/`tanh` on `[4]` f32 (1, 4, 16 ops) are run through
//! `Runtime::run` and `Runtime::run_cached`, and compared against the same
//! kernels called directly on one engine. `prepare` is paid once, outside the
//! timed region. Run pinned:
//! `taskset -c 2 cargo bench -p tenferro-runtime --bench run_entry`.

use std::hint::black_box;
use std::time::Instant;
use tenferro_cpu::CpuEngine;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    CoreOps, DType, ExecutionEngine, GraphCompiler, Runtime, Tensor, TensorRead,
};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn per_call_ns(mut f: impl FnMut()) -> f64 {
    for _ in 0..2000 {
        f();
    }
    median(
        (0..21)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..2000 {
                    f();
                }
                t.elapsed().as_nanos() as f64 / 2000.0
            })
            .collect(),
    )
}

fn main() {
    println!("ops,run_ns,run_cached_ns,direct_ns,run_minus_direct_ns,cached_minus_direct_ns");
    for n_ops in [1usize, 4, 16] {
        let mut b = SemanticProgramBuilder::new();
        let x = b
            .input(ProgramInputSpec::new(DType::F32, vec![DimExpr::Const(4)]))
            .unwrap();
        let mut v = x;
        for i in 0..n_ops {
            let op = if i % 2 == 0 {
                CoreSemanticOp::Exp
            } else {
                CoreSemanticOp::Tanh
            };
            v = b.add_op(op, &[v]).unwrap()[0];
        }
        let frozen = b.finish(&[v]).unwrap();
        let graph = GraphCompiler::new()
            .compile_frozen_program(&frozen)
            .unwrap();
        let mut rb = Runtime::builder();
        let mut engine = CpuEngine::serial();
        rb.register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
            .unwrap();
        let rt = rb.build().unwrap();
        let input = Tensor::from_vec_col_major(vec![4], vec![0.1f32, 0.2, 0.3, 0.4]).unwrap();
        let reads = [TensorRead::from_tensor(&input)];
        let target = engine.target();
        let prepared = rt
            .prepare(&graph, &reads, std::slice::from_ref(&target))
            .unwrap();

        let run = per_call_ns(|| {
            black_box(rt.run(&mut [&mut engine], &prepared, &reads).unwrap());
        });
        let cached = per_call_ns(|| {
            black_box(rt.run_cached(&mut engine, &prepared, &reads).unwrap());
        });
        let direct = per_call_ns(|| {
            let mut t = input.exp(&mut engine).unwrap();
            for i in 1..n_ops {
                t = if i % 2 == 0 {
                    t.exp(&mut engine)
                } else {
                    t.tanh(&mut engine)
                }
                .unwrap();
            }
            black_box(t);
        });
        println!(
            "{n_ops},{run:.0},{cached:.0},{direct:.0},{:.0},{:.0}",
            run - direct,
            cached - direct
        );
    }
}
