//! tenferro-rs#2788: `prepare` lowers once per program, looks up before
//! lowering, and answers a repeat without hashing or comparing structure.
//!
//! Every number is counted where the work happens: the lowering
//! (`prepare_lowering_count`), the optimizer pipeline
//! (`prepare_optimizer_run_count`), the prepared-plan key digest
//! (`prepare_compact_digest_count`), structural equality
//! (`prepare_exact_eq_count`), the frozen-program compile entry
//! (`frozen_program_compile_count`, tenferro-rs#3235) and the `Runtime::prepare`
//! entry (`runtime_prepare_count`, tenferro-rs#3235).

use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    frozen_program_compile_count as frozen_compiles, prepare_compact_digest_count as digests,
    prepare_exact_eq_count as exact_eqs, prepare_lowering_count as lowerings,
    prepare_optimizer_run_count as optimizer_runs, runtime_prepare_count as runtime_prepares,
    DType, ExecutionEngine, GraphCompiler, Runtime, Tensor, TensorRead,
};

fn graph() -> tenferro_runtime::CompiledGraph {
    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(4)]))
        .unwrap();
    let sq = b.add_op(CoreSemanticOp::Mul, &[x, x]).unwrap()[0];
    let t = b.add_op(CoreSemanticOp::Tanh, &[sq]).unwrap()[0];
    let frozen = b.finish(&[t]).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap()
}

fn runtime() -> Runtime {
    let mut rb = Runtime::builder();
    rb.register_engine(
        tenferro_cpu::runtime_engine_registration(&tenferro_cpu::CpuEngine::serial()).unwrap(),
    )
    .unwrap();
    rb.build().unwrap()
}

#[test]
fn a_second_prepare_of_the_same_graph_does_not_lower_again() {
    let rt = runtime();
    let g = graph();
    let x = Tensor::from_vec_col_major(vec![4], vec![0.1f64, 0.2, 0.3, 0.4]).unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let target = tenferro_cpu::CpuEngine::serial().target();

    let before = lowerings();
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();
    let first = lowerings() - before;
    assert_eq!(first, 1, "the first prepare lowers exactly once");

    let before = lowerings();
    for _ in 0..5 {
        rt.prepare(&g, &reads, std::slice::from_ref(&target))
            .unwrap();
    }
    assert_eq!(lowerings() - before, 0, "repeat prepares of the same graph");
}

#[test]
fn clearing_the_prepared_cache_does_not_force_a_relowering_of_the_same_program() {
    let rt = runtime();
    let g = graph();
    let x = Tensor::from_vec_col_major(vec![4], vec![0.1f64, 0.2, 0.3, 0.4]).unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let target = tenferro_cpu::CpuEngine::serial().target();
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();
    rt.clear_prepared_cache().unwrap();
    let before = lowerings();
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();
    assert_eq!(lowerings() - before, 0);
}

/// The acceptance of tenferro-rs#2788: a repeat prepare of the same
/// `CompiledGraph` does no work at all beyond the pre-lookup checks, and a
/// structurally identical re-traced graph skips the lowering but confirms the
/// match once.
#[test]
fn a_repeat_prepare_does_no_lowering_optimizing_hashing_or_structural_comparison() {
    let rt = runtime();
    let g = graph();
    let x = Tensor::from_vec_col_major(vec![4], vec![0.1f64, 0.2, 0.3, 0.4]).unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let target = tenferro_cpu::CpuEngine::serial().target();
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();

    let (before_lowerings, before_optimizer_runs) = (lowerings(), optimizer_runs());
    let (before_digests, before_exact_eqs) = (digests(), exact_eqs());
    for _ in 0..5 {
        rt.prepare(&g, &reads, std::slice::from_ref(&target))
            .unwrap();
    }
    assert_eq!(lowerings() - before_lowerings, 0, "repeat prepares lower");
    assert_eq!(
        optimizer_runs() - before_optimizer_runs,
        0,
        "repeat prepares optimize"
    );
    assert_eq!(digests() - before_digests, 0, "repeat prepares digest");
    assert_eq!(
        exact_eqs() - before_exact_eqs,
        0,
        "repeat prepares compare structure"
    );

    // A structurally identical re-traced graph is a different program object,
    // so it is confirmed with one structural comparison and no lowering.
    let retraced = graph();
    let (before_lowerings, before_optimizer_runs) = (lowerings(), optimizer_runs());
    let (before_digests, before_exact_eqs) = (digests(), exact_eqs());
    rt.prepare(&retraced, &reads, std::slice::from_ref(&target))
        .unwrap();
    assert_eq!(
        lowerings() - before_lowerings,
        0,
        "a re-traced graph is not lowered again"
    );
    assert_eq!(optimizer_runs() - before_optimizer_runs, 0);
    assert_eq!(digests() - before_digests, 0, "the lookup happens first");
    assert_eq!(exact_eqs() - before_exact_eqs, 1, "one confirmation");

    // The confirmed match is recorded against the re-traced program, so
    // preparing that same graph again is a pointer-identity hit.
    let (before_lowerings, before_exact_eqs) = (lowerings(), exact_eqs());
    rt.prepare(&retraced, &reads, std::slice::from_ref(&target))
        .unwrap();
    assert_eq!(lowerings() - before_lowerings, 0);
    assert_eq!(
        exact_eqs() - before_exact_eqs,
        0,
        "a recorded re-traced graph is not compared again"
    );
}

/// tenferro-rs#3235: `frozen_program_compile_count` counts one per
/// `GraphCompiler::compile_frozen_program` call, and `Runtime::prepare` never
/// compiles a frozen program, so the eager AD warm-path assertions that read it
/// observe the compile entry and nothing else.
#[test]
fn frozen_program_compiles_are_counted_at_the_compile_entry_only() {
    let before = frozen_compiles();
    let g = graph();
    assert_eq!(frozen_compiles() - before, 1, "one compile per call");
    let _second = graph();
    assert_eq!(frozen_compiles() - before, 2, "a re-trace compiles again");

    let rt = runtime();
    let x = Tensor::from_vec_col_major(vec![4], vec![0.1f64, 0.2, 0.3, 0.4]).unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let target = tenferro_cpu::CpuEngine::serial().target();
    let before = frozen_compiles();
    for _ in 0..3 {
        rt.prepare(&g, &reads, std::slice::from_ref(&target))
            .unwrap();
    }
    assert_eq!(frozen_compiles() - before, 0, "prepare does not compile");
}

/// tenferro-rs#3235: `runtime_prepare_count` counts every `Runtime::prepare`
/// entry call — both cache misses and cache hits — so warm eager AD assertions
/// cannot miss an accidental cache-hit `Runtime::prepare`.
#[test]
fn runtime_prepares_are_counted_at_the_prepare_entry_for_misses_and_hits() {
    let rt = runtime();
    let g = graph();
    let x = Tensor::from_vec_col_major(vec![4], vec![0.1f64, 0.2, 0.3, 0.4]).unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let target = tenferro_cpu::CpuEngine::serial().target();

    let before_miss = runtime_prepares();
    let stats_before_miss = rt.cache_stats().unwrap().prepared_plans;
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();
    assert_eq!(
        runtime_prepares() - before_miss,
        1,
        "cache-miss prepare counts once"
    );
    let stats_after_miss = rt.cache_stats().unwrap().prepared_plans;
    assert!(
        stats_after_miss.preparations > stats_before_miss.preparations,
        "cache-miss prepare invokes prepared-plan preparation"
    );
    assert_eq!(
        stats_after_miss.hits - stats_before_miss.hits,
        0,
        "cold prepare misses the prepared-plan cache"
    );

    let before_hit = runtime_prepares();
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();
    assert_eq!(
        runtime_prepares() - before_hit,
        1,
        "cache-hit prepare still counts once at the Runtime::prepare entry"
    );
    let stats_after_hit = rt.cache_stats().unwrap().prepared_plans;
    assert_eq!(stats_after_hit.hits - stats_after_miss.hits, 1);
    assert_eq!(
        stats_after_hit.preparations - stats_after_miss.preparations,
        0,
        "cache-hit prepare leaves prepared_plans.preparations unchanged"
    );
}
