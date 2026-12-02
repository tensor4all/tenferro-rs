//! #2772: cost of `Runtime::prepare` on a prepared-plan cache hit.
//!
//! One fixed small program (three `dot_general`s and a `reduce_sum`, the shape
//! of the issue's training-step reproducer) is prepared once outside the timed
//! region; the timed region calls `prepare` again on the same `CompiledGraph`,
//! which the runtime's prepared-plan cache answers. A true miss (cache cleared
//! before every call) is measured for reference. The printed `hits`/`misses`
//! are read after the hit arm, before the miss arm starts clearing per call, so
//! they describe the arm the hit number comes from. Run pinned:
//! `taskset -c 2 cargo bench -p tenferro-runtime --bench prepare_hit`.

use std::hint::black_box;
use std::time::Instant;
use tenferro_cpu::CpuEngine;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    DType, DotGeneralConfig, ExecutionEngine, GraphCompiler, Runtime, Tensor, TensorRead,
};
use tinyvec::tiny_vec;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn per_call_ns(mut f: impl FnMut(), iterations: usize) -> f64 {
    for _ in 0..200 {
        f();
    }
    median(
        (0..21)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..iterations {
                    f();
                }
                t.elapsed().as_nanos() as f64 / iterations as f64
            })
            .collect(),
    )
}

/// A rank-2 matrix product of `[a, b] x [b, c]`.
fn matmul() -> CoreSemanticOp {
    CoreSemanticOp::DotGeneral {
        config: DotGeneralConfig {
            lhs_contracting_dims: tiny_vec!([usize; 4] => 1),
            rhs_contracting_dims: tiny_vec!([usize; 4] => 0),
            lhs_batch_dims: tiny_vec!([usize; 4]),
            rhs_batch_dims: tiny_vec!([usize; 4]),
        },
    }
}

fn main() {
    let shape = |rows: usize, cols: usize| vec![DimExpr::Const(rows), DimExpr::Const(cols)];
    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(DType::F32, shape(8, 4)))
        .unwrap();
    let w1 = b
        .input(ProgramInputSpec::new(DType::F32, shape(4, 3)))
        .unwrap();
    let w2 = b
        .input(ProgramInputSpec::new(DType::F32, shape(3, 3)))
        .unwrap();
    let w3 = b
        .input(ProgramInputSpec::new(DType::F32, shape(3, 2)))
        .unwrap();
    let h1 = b.add_op(matmul(), &[x, w1]).unwrap()[0];
    let h2 = b.add_op(matmul(), &[h1, w2]).unwrap()[0];
    let h3 = b.add_op(matmul(), &[h2, w3]).unwrap()[0];
    let loss = b
        .add_op(CoreSemanticOp::ReduceSum { axes: vec![0, 1] }, &[h3])
        .unwrap()[0];
    let frozen = b.finish(&[loss]).unwrap();
    let graph = GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap();

    let mut rb = Runtime::builder();
    let engine = CpuEngine::serial();
    rb.register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let rt = rb.build().unwrap();
    let tensor = |shape: &[usize]| {
        let n: usize = shape.iter().product();
        Tensor::from_vec_col_major(shape.to_vec(), vec![0.25f32; n]).unwrap()
    };
    let inputs = [
        tensor(&[8, 4]),
        tensor(&[4, 3]),
        tensor(&[3, 3]),
        tensor(&[3, 2]),
    ];
    let reads: Vec<TensorRead<'_>> = inputs.iter().map(TensorRead::from_tensor).collect();
    let target = engine.target();
    let targets = std::slice::from_ref(&target);

    let prepared = rt.prepare(&graph, &reads, targets).unwrap();
    let warm = per_call_ns(
        || {
            black_box(rt.prepare(&graph, &reads, targets).unwrap());
        },
        50,
    );
    // Read the counters before the miss arm: clearing the cache before every
    // call there zeroes the hit count, so reading after it would report the
    // hit arm as `hits=0`.
    let stats = rt.cache_stats().unwrap().prepared_plans;
    let miss = per_call_ns(
        || {
            rt.clear_prepared_cache().unwrap();
            black_box(rt.prepare(&graph, &reads, targets).unwrap());
        },
        50,
    );
    println!("prepare_hit_ns,prepare_miss_ns,entries,hits,misses");
    println!(
        "{warm:.0},{miss:.0},{},{},{}",
        stats.entries, stats.hits, stats.misses
    );
    drop(black_box(prepared));
}
