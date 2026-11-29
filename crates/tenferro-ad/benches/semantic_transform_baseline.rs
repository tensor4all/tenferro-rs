//! #2798 phase A: uncached semantic JVP/VJP transform cost on prebuilt graphs.
//!
//! Times `semantic_jvp` / `semantic_vjp` directly (no `AdContext` cache, no
//! compile, no execution). Graph setup is outside the timer. Each graph is
//! verified once, outside the timer, with the dot-product identity
//! `<v, J u> == <J^T v, u>` and a checksum that must be identical across
//! revisions (derivative rules / runtime held fixed).
//!
//! Run pinned to a P-core, e.g.: `taskset -c 2 cargo bench -p tenferro-ad
//! --bench semantic_transform_baseline`. The bench prints the allowed-CPU list
//! and the CPU it actually ran on (`/proc/self/stat` field 39) before and after.

use std::hint::black_box;
use std::time::Instant;

use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
use tenferro_ad::semantic_transform::{semantic_jvp, semantic_vjp};
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramInputSpec, SemanticProgramBuilder,
};
use tenferro_runtime::{DType, ExecutionEngine, GraphCompiler, Runtime, Tensor, TensorRead};

const LEN: usize = 8;

fn chain(n: usize) -> FrozenProgram {
    let ops = [
        CoreSemanticOp::Exp,
        CoreSemanticOp::Log,
        CoreSemanticOp::Neg,
    ];
    let mut b = SemanticProgramBuilder::new();
    let mut v = b
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(LEN)]))
        .unwrap();
    for i in 0..n {
        v = b.add_op(ops[i % 3].clone(), &[v]).unwrap()[0];
    }
    b.finish(&[v]).unwrap()
}

/// `stages` diamonds that fan out and rejoin with Jacobian ~1 (so the
/// derivative neither vanishes nor overflows): u = sin x + cos x;
/// x' = (x + u) - u. Both `x` and `u` have two consumers.
fn branch_join(stages: usize) -> FrozenProgram {
    let mut b = SemanticProgramBuilder::new();
    let mut x = b
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(LEN)]))
        .unwrap();
    for _ in 0..stages {
        let s = b.add_op(CoreSemanticOp::Sin, &[x]).unwrap()[0];
        let c = b.add_op(CoreSemanticOp::Cos, &[x]).unwrap()[0];
        let u = b.add_op(CoreSemanticOp::Add, &[s, c]).unwrap()[0];
        let y = b.add_op(CoreSemanticOp::Add, &[x, u]).unwrap()[0];
        x = b.add_op(CoreSemanticOp::Sub, &[y, u]).unwrap()[0];
    }
    b.finish(&[x]).unwrap()
}

fn run(runtime: &Runtime, p: &FrozenProgram, ins: &[&Tensor]) -> Vec<f64> {
    let compiled = GraphCompiler::new().compile_frozen_program(p).unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let reads: Vec<TensorRead<'_>> = ins.iter().map(|t| TensorRead::from_tensor(t)).collect();
    let target = engine.target();
    let prepared = runtime
        .prepare(&compiled, &reads, std::slice::from_ref(&target))
        .unwrap();
    let outs = runtime.run(&mut [&mut engine], &prepared, &reads).unwrap();
    let t = outs
        .into_iter()
        .next()
        .unwrap()
        .into_tensor(&mut engine)
        .unwrap();
    t.as_slice::<f64>().unwrap().to_vec()
}

fn vec_tensor(seed: f64) -> Tensor {
    let d = (0..LEN)
        .map(|i| 0.3 + seed * (i as f64 + 1.0) * 0.07)
        .collect();
    Tensor::from_vec_col_major(vec![LEN], d).unwrap()
}

fn verify(rules: &SemanticExtensionRuleSet, p: &FrozenProgram) -> (f64, f64) {
    let mut rb = Runtime::builder();
    rb.register_engine(
        tenferro_cpu::runtime_engine_registration(&tenferro_cpu::CpuEngine::serial()).unwrap(),
    )
    .unwrap();
    let runtime = rb.build().unwrap();
    let (x, u, v) = (vec_tensor(1.0), vec_tensor(-0.5), vec_tensor(0.8));
    let jvp = semantic_jvp(p, &[true], rules).unwrap();
    let vjp = semantic_vjp(p, &[true], &[true], rules).unwrap();
    let ju = run(&runtime, jvp.frozen(), &[&x, &u]);
    let jtv = run(&runtime, vjp.frozen(), &[&x, &v]);
    let lhs: f64 = ju
        .iter()
        .zip(v.as_slice::<f64>().unwrap())
        .map(|(a, b)| a * b)
        .sum();
    let rhs: f64 = jtv
        .iter()
        .zip(u.as_slice::<f64>().unwrap())
        .map(|(a, b)| a * b)
        .sum();
    let check: f64 = ju.iter().chain(jtv.iter()).sum();
    assert!(
        (lhs - rhs).abs() <= 1e-9 * lhs.abs().max(1.0),
        "dot-product identity failed: {lhs} vs {rhs}"
    );
    (lhs, check)
}

fn median_ns(mut f: impl FnMut(), iters: usize, samples: usize) -> f64 {
    for _ in 0..iters.min(20) {
        f();
    }
    let mut v: Vec<f64> = (0..samples)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..iters {
                f();
            }
            t.elapsed().as_nanos() as f64 / iters as f64
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn cpu_now() -> String {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let after = stat.rsplit(')').next().unwrap_or("");
    // fields after ")" start at field 3; processor is field 39 -> index 36.
    after.split_whitespace().nth(36).unwrap_or("?").to_string()
}

fn allowed() -> String {
    std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find(|l| l.starts_with("Cpus_allowed_list"))
        .unwrap_or("")
        .to_string()
}

fn slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (sx, sy) = points
        .iter()
        .fold((0.0, 0.0), |a, p| (a.0 + p.0, a.1 + p.1));
    let (sxx, sxy) = points
        .iter()
        .fold((0.0, 0.0), |a, p| (a.0 + p.0 * p.0, a.1 + p.0 * p.1));
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

/// One graph family: name, builder, sizes, and nodes per size unit.
struct Suite {
    name: &'static str,
    build: fn(usize) -> FrozenProgram,
    sizes: &'static [usize],
    nodes_per: usize,
}

fn main() {
    let rules = SemanticExtensionRuleSet::new();
    println!("{} cpu_at_start={}", allowed(), cpu_now());
    let mut cpus = vec![cpu_now()];
    let suites = [
        Suite {
            name: "chain",
            build: chain,
            sizes: &[8, 32, 128, 512, 2048],
            nodes_per: 1,
        },
        Suite {
            name: "branch_join",
            build: branch_join,
            sizes: &[2, 8, 32, 128, 410],
            nodes_per: 5,
        },
    ];
    println!("graph,n_param,nodes,jvp_us,vjp_us,checksum,dot_identity");
    for Suite {
        name,
        build,
        sizes,
        nodes_per,
    } in suites
    {
        let (mut jp, mut vp) = (vec![], vec![]);
        for &n in sizes {
            let p = build(n);
            let nodes = n * nodes_per;
            let (dot, check) = verify(&rules, &p);
            let iters = (200_000 / nodes.max(1)).clamp(3, 2000);
            let j = median_ns(
                || {
                    black_box(semantic_jvp(black_box(&p), &[true], &rules).unwrap());
                },
                iters,
                11,
            );
            let v = median_ns(
                || {
                    black_box(semantic_vjp(black_box(&p), &[true], &[true], &rules).unwrap());
                },
                iters,
                11,
            );
            println!(
                "{name},{n},{nodes},{:.2},{:.2},{check:.15e},{dot:.15e}",
                j / 1e3,
                v / 1e3
            );
            jp.push((nodes as f64, j));
            vp.push((nodes as f64, v));
            cpus.push(cpu_now());
        }
        println!(
            "# {name} slope_ns_per_node jvp={:.1} vjp={:.1}",
            slope(&jp),
            slope(&vp)
        );
    }
    cpus.sort();
    cpus.dedup();
    println!("# cpus_observed={cpus:?} {}", allowed());
}
