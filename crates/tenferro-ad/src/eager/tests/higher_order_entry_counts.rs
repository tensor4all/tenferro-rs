//! Per-order entry-point counts for recorded higher-order eager AD
//! (tenferro-rs#3235, acceptance gate 2).
//!
//! The aggregate test in `higher_order.rs` checks cache statistics over a whole
//! warm run. These tests snapshot the counters around **each** derivative call,
//! so a single order that silently fell back (or re-derived, re-compiled,
//! re-lowered, re-optimized or re-prepared) fails on its own line. Prepare,
//! lowering, optimizer and frozen-compile counts are thread-local and counted at
//! the entry that does the work in `tenferro-runtime`; the engine here is
//! `CpuEngine::serial()`, so every counted call runs on the test thread.

use std::sync::Arc;

use tenferro_cpu::CpuEngine;

use crate::eager::semantic::SemanticValue;
use crate::{EagerRuntime, EagerTensor, Error, Tensor};

fn scalar(v: f64) -> Tensor {
    Tensor::from_vec_col_major(vec![], vec![v]).unwrap()
}

fn vals(t: &EagerTensor) -> Vec<f64> {
    t.value().unwrap().as_slice::<f64>().unwrap().to_vec()
}

fn assert_close(t: &EagerTensor, expected: f64, label: &str) {
    let got = vals(t);
    assert_eq!(got.len(), 1, "{label}: expected a scalar");
    assert!(
        (got[0] - expected).abs() <= 1e-11 * expected.abs().max(1.0),
        "{label}: got {}, expected {expected}",
        got[0]
    );
}

fn has_program_node(root: &SemanticValue) -> bool {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![root.clone()];
    while let Some(v) = stack.pop() {
        if !seen.insert(v.node_id()) {
            continue;
        }
        if v.is_program() {
            return true;
        }
        stack.extend(v.child_values().iter().cloned());
    }
    false
}

/// Every counter the per-node path must leave unchanged on a warm call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    whole_journal_replays: usize,
    ad_transform_misses: u64,
    prepared_derivative_misses: u64,
    variant_fragment_misses: u64,
    runtime_prepares: u64,
    lowerings: u64,
    optimizer_runs: u64,
    frozen_compiles: u64,
}

impl Counts {
    fn take(ctx: &EagerRuntime) -> Self {
        let stats = ctx.cache_stats().unwrap();
        Self {
            whole_journal_replays: ctx.semantic_replay_count(),
            ad_transform_misses: stats.ad_transforms.misses,
            prepared_derivative_misses: stats.prepared_derivatives.misses,
            variant_fragment_misses: stats.variant_fragments.misses,
            runtime_prepares: tenferro_runtime::runtime_prepare_count(),
            lowerings: tenferro_runtime::prepare_lowering_count(),
            optimizer_runs: tenferro_runtime::prepare_optimizer_run_count(),
            frozen_compiles: tenferro_runtime::frozen_program_compile_count(),
        }
    }
}

/// Run `call`, then assert that it did none of the work the warm per-node path
/// must skip, that the result tracks gradients (unless `value_only`) and that
/// its recorded graph holds ordinary eager nodes only.
fn warm_step(
    ctx: &Arc<EagerRuntime>,
    label: &str,
    value_only: bool,
    call: impl FnOnce() -> crate::Result<EagerTensor>,
) -> EagerTensor {
    let hits_before = ctx.cache_stats().unwrap().variant_fragments.hits;
    let before = Counts::take(ctx);
    let out = call().unwrap_or_else(|e| panic!("{label}: {e}"));
    let after = Counts::take(ctx);
    assert_eq!(after, before, "{label}: warm call did entry-point work");
    assert!(
        ctx.cache_stats().unwrap().variant_fragments.hits > hits_before,
        "{label}: warm call must hit the shared variant table"
    );
    if value_only {
        assert!(!out.tracks_grad(), "{label}: value-only result tracks grad");
        assert!(
            out.semantic.is_none(),
            "{label}: value-only result has history"
        );
    } else {
        assert!(
            out.tracks_grad(),
            "{label}: recorded result must track grad"
        );
        let sem = out
            .semantic
            .as_ref()
            .unwrap_or_else(|| panic!("{label}: recorded result has no graph"));
        assert!(
            !has_program_node(sem),
            "{label}: recorded derivative contains a SemanticNode::Program"
        );
    }
    out
}

/// x^3 at x: first through third derivatives on every forward/reverse
/// composition, recorded at orders 1-2 and value-only (under `no_grad`) at the
/// final order.
fn cube_chain(
    ctx: &Arc<EagerRuntime>,
    engine: &mut CpuEngine,
    x_val: f64,
    seed_val: f64,
    check: bool,
) {
    let x = ctx.variable_from(scalar(x_val)).unwrap();
    let v = ctx.constant_from(scalar(seed_val)).unwrap();
    let step =
        |label: &str, value_only: bool, f: &mut dyn FnMut() -> crate::Result<EagerTensor>| {
            if check {
                warm_step(ctx, label, value_only, f)
            } else {
                f().unwrap()
            }
        };
    ctx.with_eager_session(engine, |s| {
        let x2 = s.mul(&x, &x)?;
        let y = s.mul(&x2, &x)?;

        // Order 1.
        let dy = step("grad y", false, &mut || s.grad(&y, &x));
        let jy = step("jvp y", false, &mut || s.jvp(&y, &x, &v));
        let vy = step("vjp y", false, &mut || s.vjp(&y, &x, &v));
        // Order 2: the recorded derivative is the next input graph.
        let rr = step("grad grad", false, &mut || s.grad(&dy, &x));
        let fr = step("jvp grad", false, &mut || s.jvp(&dy, &x, &v));
        let rf = step("grad jvp", false, &mut || s.grad(&jy, &x));
        let ff = step("jvp jvp", false, &mut || s.jvp(&jy, &x, &v));
        let rv = step("vjp vjp", false, &mut || s.vjp(&vy, &x, &v));
        // Order 3, value-only final pass.
        let (d3r, d3f, d3o) = {
            let _guard = ctx.no_grad();
            (
                step("no_grad grad^3", true, &mut || s.grad(&rr, &x)),
                step("no_grad jvp^3", true, &mut || s.jvp(&ff, &x, &v)),
                step("no_grad grad_optional^3", true, &mut || {
                    Ok(s.grad_optional(&rf, &x)?.expect("active"))
                }),
            )
        };
        if check {
            let (xv, sv) = (x_val, seed_val);
            assert_close(&dy, 3.0 * xv * xv, "dy");
            assert_close(&jy, 3.0 * xv * xv * sv, "jy");
            assert_close(&vy, 3.0 * xv * xv * sv, "vy");
            assert_close(&rr, 6.0 * xv, "rr");
            assert_close(&fr, 6.0 * xv * sv, "fr");
            assert_close(&rf, 6.0 * xv * sv, "rf");
            assert_close(&ff, 6.0 * xv * sv * sv, "ff");
            assert_close(&rv, 6.0 * xv * sv * sv, "rv");
            assert_close(&d3r, 6.0, "d3 reverse");
            assert_close(&d3f, 6.0 * sv * sv * sv, "d3 forward");
            assert_close(&d3o, 6.0 * sv, "d3 optional");
        }
        Ok::<_, Error>(())
    })
    .unwrap();
}

#[test]
fn every_warm_order_skips_replay_transform_compile_lowering_optimizer_and_prepare() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();

    // Cold/miss control: the first chain derives variants, which compiles their
    // fragments. This proves the frozen-compile counter observes the variant
    // derivation entry, so the zero deltas below are not vacuous.
    let cold = Counts::take(&ctx);
    cube_chain(&ctx, &mut engine, 3.0, 2.0, false);
    let warmed = Counts::take(&ctx);
    assert!(
        warmed.variant_fragment_misses > cold.variant_fragment_misses,
        "cold control must derive variants"
    );
    assert!(
        warmed.frozen_compiles > cold.frozen_compiles,
        "cold control must compile derived fragments"
    );
    assert_eq!(
        warmed.whole_journal_replays, cold.whole_journal_replays,
        "even the cold chain must not replay the journal"
    );

    // Warm: changed inputs and seeds rebind on each call; every single call is
    // checked for zero entry-point work.
    cube_chain(&ctx, &mut engine, 5.0, -4.0, true);
    cube_chain(&ctx, &mut engine, -1.5, 0.5, true);
}

#[test]
fn forced_fallback_is_observed_by_the_same_counters() {
    // Positive control for the counters themselves: a derivative of a
    // `SemanticNode::Program` takes the whole-journal path, which replays and
    // (on a cold prepared-derivative cache) compiles a frozen program.
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0)).unwrap();
    let y = ctx
        .with_eager_session(&mut engine, |s| s.mul(&x, &x))
        .unwrap();
    let one = ctx.constant_from(scalar(1.0)).unwrap();
    let program_dy = crate::eager::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &one)
        .unwrap()
        .pop()
        .flatten()
        .unwrap();
    assert!(program_dy.semantic.as_ref().unwrap().is_program());

    let before = Counts::take(&ctx);
    let d2 = ctx
        .with_eager_session(&mut engine, |s| s.grad(&program_dy, &x))
        .unwrap();
    let after = Counts::take(&ctx);
    assert_close(&d2, 2.0, "fallback second derivative");
    assert!(
        after.whole_journal_replays > before.whole_journal_replays,
        "fallback must replay the journal"
    );
    assert!(
        after.frozen_compiles > before.frozen_compiles,
        "cold fallback must compile a frozen program"
    );
}

#[test]
fn cache_hit_runtime_prepare_increments_entry_counter() {
    // Positive control for `Counts::runtime_prepares`: a cache-miss
    // `Runtime::prepare` counts once, and a repeat cache-hit `Runtime::prepare`
    // still increments the entry counter once even though
    // `prepared_plans.preparations`, lowerings and optimizer runs stay
    // unchanged.
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let target = ctx.ensure_engine(&mut engine).unwrap();

    let mut builder = tenferro_runtime::program::SemanticProgramBuilder::new();
    let x = builder
        .input(tenferro_runtime::program::ProgramInputSpec::new(
            tenferro_runtime::DType::F64,
            [] as [tenferro_ops::dim_expr::DimExpr; 0],
        ))
        .unwrap();
    let y = builder
        .add_op(tenferro_runtime::program::CoreSemanticOp::Mul, &[x, x])
        .unwrap()[0];
    let frozen = builder.finish(&[y]).unwrap();
    let graph = tenferro_runtime::GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap();

    let input = scalar(3.0);
    let reads = [tenferro_runtime::TensorRead::from_tensor(&input)];

    let before_miss = Counts::take(&ctx);
    let stats_before_miss = ctx.runtime.cache_stats().unwrap().prepared_plans;
    ctx.runtime
        .prepare(&graph, &reads, std::slice::from_ref(&target))
        .unwrap();
    let after_miss = Counts::take(&ctx);
    let stats_after_miss = ctx.runtime.cache_stats().unwrap().prepared_plans;
    assert_eq!(
        after_miss.runtime_prepares - before_miss.runtime_prepares,
        1,
        "cache-miss Runtime::prepare must count once"
    );
    assert!(
        stats_after_miss.preparations > stats_before_miss.preparations,
        "cache-miss Runtime::prepare must invoke cache-miss preparation"
    );
    assert_eq!(
        stats_after_miss.hits - stats_before_miss.hits,
        0,
        "cold prepare must miss the cache"
    );
    assert_eq!(
        after_miss.lowerings - before_miss.lowerings,
        1,
        "cold prepare must lower once"
    );

    let before_hit = Counts::take(&ctx);
    let stats_before_hit = ctx.runtime.cache_stats().unwrap().prepared_plans;
    ctx.runtime
        .prepare(&graph, &reads, std::slice::from_ref(&target))
        .unwrap();
    let after_hit = Counts::take(&ctx);
    let stats_after_hit = ctx.runtime.cache_stats().unwrap().prepared_plans;
    assert_eq!(
        after_hit.runtime_prepares - before_hit.runtime_prepares,
        1,
        "cache-hit Runtime::prepare must still increment the entry counter"
    );
    assert_eq!(
        stats_after_hit.hits - stats_before_hit.hits,
        1,
        "repeat prepare must hit the prepared-plan cache"
    );
    assert_eq!(
        stats_after_hit.preparations - stats_before_hit.preparations,
        0,
        "cache-hit prepare must not increment cache-miss preparations"
    );
    assert_eq!(
        after_hit.lowerings - before_hit.lowerings,
        0,
        "cache-hit prepare must not lower"
    );
    assert_eq!(
        after_hit.optimizer_runs - before_hit.optimizer_runs,
        0,
        "cache-hit prepare must not optimize"
    );
}
