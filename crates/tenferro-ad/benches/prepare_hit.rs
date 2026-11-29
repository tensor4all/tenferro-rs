//! #2788: `Runtime::prepare` cost on a cache hit.
//!
//! Three VJP programs (elementwise chain, `sum(tanh(exp(x*x)))`, a 3-layer MLP)
//! are compiled once, then `prepare` is timed (a) cold on a fresh runtime,
//! (b) on a hit for the same `CompiledGraph`, (c) on a hit for a structurally
//! identical re-built graph. Run pinned:
//! `taskset -c 2 cargo bench -p tenferro-ad --bench prepare_hit`.

use std::hint::black_box;
use std::time::Instant;
use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
use tenferro_ad::semantic_transform::semantic_vjp;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramInputSpec, SemanticProgramBuilder,
};
use tenferro_runtime::{
    CompiledGraph, DType, ExecutionEngine, GraphCompiler, Runtime, Tensor, TensorRead,
};
use tenferro_tensor::DotGeneralConfig;

const N: usize = 8;

/// A source program and the shapes of its inputs.
type Case = (FrozenProgram, Vec<Vec<usize>>);
/// Builds one source program.
type Maker = fn() -> Case;

fn input(
    b: &mut SemanticProgramBuilder,
    shape: &[usize],
) -> tenferro_runtime::program::ProgramValue {
    b.input(ProgramInputSpec::new(
        DType::F64,
        shape.iter().map(|&d| DimExpr::Const(d)).collect::<Vec<_>>(),
    ))
    .unwrap()
}

fn matvec() -> CoreSemanticOp {
    CoreSemanticOp::DotGeneral {
        config: DotGeneralConfig {
            lhs_contracting_dims: [1usize].as_slice().into(),
            rhs_contracting_dims: [0usize].as_slice().into(),
            lhs_batch_dims: Default::default(),
            rhs_batch_dims: Default::default(),
        },
    }
}

fn chain64() -> Case {
    let mut b = SemanticProgramBuilder::new();
    let mut v = input(&mut b, &[N]);
    let x = v;
    for i in 0..64 {
        let op = [
            CoreSemanticOp::Sin,
            CoreSemanticOp::Cos,
            CoreSemanticOp::Tanh,
        ][i % 3]
            .clone();
        v = b.add_op(op, &[v]).unwrap()[0];
    }
    let s = b
        .add_op(CoreSemanticOp::ReduceSum { axes: vec![0] }, &[v])
        .unwrap()[0];
    let _ = x;
    (b.finish(&[s]).unwrap(), vec![vec![N]])
}

fn tanh_exp_square() -> Case {
    let mut b = SemanticProgramBuilder::new();
    let x = input(&mut b, &[N]);
    let sq = b.add_op(CoreSemanticOp::Mul, &[x, x]).unwrap()[0];
    let e = b.add_op(CoreSemanticOp::Exp, &[sq]).unwrap()[0];
    let t = b.add_op(CoreSemanticOp::Tanh, &[e]).unwrap()[0];
    let s = b
        .add_op(CoreSemanticOp::ReduceSum { axes: vec![0] }, &[t])
        .unwrap()[0];
    (b.finish(&[s]).unwrap(), vec![vec![N]])
}

fn mlp() -> Case {
    let mut b = SemanticProgramBuilder::new();
    let x = input(&mut b, &[N]);
    let (w1, w2, w3) = (
        input(&mut b, &[N, N]),
        input(&mut b, &[N, N]),
        input(&mut b, &[N, N]),
    );
    let mut h = x;
    for w in [w1, w2, w3] {
        let z = b.add_op(matvec(), &[w, h]).unwrap()[0];
        h = b.add_op(CoreSemanticOp::Tanh, &[z]).unwrap()[0];
    }
    let s = b
        .add_op(CoreSemanticOp::ReduceSum { axes: vec![0] }, &[h])
        .unwrap()[0];
    (
        b.finish(&[s]).unwrap(),
        vec![vec![N], vec![N, N], vec![N, N], vec![N, N]],
    )
}

fn vjp_graph(source: &FrozenProgram, n_inputs: usize) -> CompiledGraph {
    let rules = SemanticExtensionRuleSet::new();
    let vjp = semantic_vjp(source, &vec![true; n_inputs], &[true], &rules).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(vjp.frozen())
        .unwrap()
}

fn new_runtime() -> Runtime {
    let mut rb = Runtime::builder();
    rb.register_engine(
        tenferro_cpu::runtime_engine_registration(&tenferro_cpu::CpuEngine::serial()).unwrap(),
    )
    .unwrap();
    rb.build().unwrap()
}

fn tensors(shapes: &[Vec<usize>]) -> Vec<Tensor> {
    let mut v: Vec<Tensor> = shapes
        .iter()
        .map(|s| {
            let n: usize = s.iter().product();
            Tensor::from_vec_col_major(s.clone(), (0..n).map(|i| 0.1 + i as f64 * 0.01).collect())
                .unwrap()
        })
        .collect();
    v.push(Tensor::from_vec_col_major(Vec::<usize>::new(), vec![1.0f64]).unwrap()); // seed
    v
}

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

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    println!("cpu_at_start={}", cpu_now());
    println!("graph,prepared_commands_hint,cold_us,same_graph_hit_us,rebuilt_graph_hit_us");
    let cases: [(&str, Maker); 3] = [
        ("chain64_vjp", chain64),
        ("tanh_exp_square_vjp", tanh_exp_square),
        ("mlp3_vjp", mlp),
    ];
    for (name, make) in cases {
        let (source, shapes) = make();
        let data = tensors(&shapes);
        let reads: Vec<TensorRead<'_>> = data.iter().map(TensorRead::from_tensor).collect();
        let target = tenferro_cpu::CpuEngine::serial().target();
        // (a) cold: fresh runtime and graph each time.
        let cold: Vec<f64> = (0..15)
            .map(|_| {
                let rt = new_runtime();
                let g = vjp_graph(&source, shapes.len());
                let t = Instant::now();
                black_box(
                    rt.prepare(&g, &reads, std::slice::from_ref(&target))
                        .unwrap(),
                );
                t.elapsed().as_nanos() as f64 / 1e3
            })
            .collect();
        // (b) same graph hit.
        let rt = new_runtime();
        let g = vjp_graph(&source, shapes.len());
        rt.prepare(&g, &reads, std::slice::from_ref(&target))
            .unwrap();
        let hit: Vec<f64> = (0..15)
            .map(|_| {
                let t = Instant::now();
                for _ in 0..200 {
                    black_box(
                        rt.prepare(&g, &reads, std::slice::from_ref(&target))
                            .unwrap(),
                    );
                }
                t.elapsed().as_nanos() as f64 / 200.0 / 1e3
            })
            .collect();
        // (c) structurally identical graphs rebuilt from the same source.
        let graphs: Vec<CompiledGraph> =
            (0..201).map(|_| vjp_graph(&source, shapes.len())).collect();
        rt.prepare(&graphs[0], &reads, std::slice::from_ref(&target))
            .unwrap();
        let rebuilt: Vec<f64> = (0..15)
            .map(|s| {
                let t = Instant::now();
                for g in &graphs[1 + (s % 2)..][..100] {
                    black_box(
                        rt.prepare(g, &reads, std::slice::from_ref(&target))
                            .unwrap(),
                    );
                }
                t.elapsed().as_nanos() as f64 / 100.0 / 1e3
            })
            .collect();
        println!(
            "{name},-,{:.1},{:.2},{:.2}",
            median(cold),
            median(hit),
            median(rebuilt)
        );
    }
    println!("cpu_at_end={}", cpu_now());
}
