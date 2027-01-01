//! Non-timed "Count before you time" path verification for `Map`, `MatMul`,
//! `Reduce`, `Slice`, `Reshape`, `Softmax`, and `Norm`.
//!
//! Run with default runtime settings and the non-default `path-counters`
//! feature:
//! ```text
//! env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS cargo run --release --locked \
//!     -p tenferro-ops --features path-counters --example ops_path_counts
//! ```
//!
//! Counts how often the new fast paths actually execute for every shape
//! measured by the CPU overhead gate harnesses, plus explicit control shapes
//! where the fast path must record zero hits.

use tenferro_core::{layout::Layout, op::apply, tensor::Tensor};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{
    path_counters::{reset, snapshot},
    BinaryOp, DotGeneral, Map, MatMul, Norm, Reduce, ReduceKind, Reshape, Slice, Softmax, UnaryOp,
};

fn make_vec(n: usize, salt: f64) -> Tensor {
    let values: Vec<f64> = (0..n).map(|i| i as f64 * 0.5 + salt).collect();
    Tensor::new([n], &values)
        .expect("vec tensor")
        .cast()
        .expect("dyn tensor")
}

fn make_matrix(rows: usize, cols: usize, salt: f64) -> Tensor {
    let values: Vec<f64> = (0..rows * cols)
        .map(|i| ((i * 7 + 3) % 13) as f64 * 0.25 + salt)
        .collect();
    Tensor::new([rows, cols], &values)
        .expect("matrix tensor")
        .cast()
        .expect("dyn tensor")
}

fn count_map_row(
    op_name: &str,
    shape: &str,
    kind: &str,
    calls: usize,
    expect_direct: bool,
    mut run_once: impl FnMut(),
) {
    reset();
    for _ in 0..calls {
        run_once();
    }
    let c = snapshot();
    let total = c.map_direct + c.map_strided;
    assert_eq!(total, calls as u64, "{op_name} {shape} total mismatch");
    if expect_direct {
        assert_eq!(
            c.map_direct, calls as u64,
            "{op_name} {shape} expected direct"
        );
        assert_eq!(c.map_strided, 0, "{op_name} {shape} expected 0 strided");
    } else {
        assert_eq!(c.map_direct, 0, "{op_name} {shape} expected 0 direct");
        assert_eq!(
            c.map_strided, calls as u64,
            "{op_name} {shape} expected strided"
        );
    }
    let direct_pct = 100.0 * c.map_direct as f64 / total as f64;
    let strided_pct = 100.0 * c.map_strided as f64 / total as f64;
    println!(
        "| `{op_name}` | `{shape}` | {kind} | {total} | {} ({direct_pct:.1}%) | {} ({strided_pct:.1}%) |",
        c.map_direct, c.map_strided
    );
}

#[allow(clippy::too_many_arguments)]
fn count_matmul_row(
    shape: &str,
    kind: &str,
    warmup_iters: usize,
    measured_iters: usize,
    calls_per_iter: usize,
    expect_compact: bool,
    expect_lent_in_measured: bool,
    mut run_iter: impl FnMut(&mut tenferro_core::engine::Engine),
) {
    let mut engine = serial();
    let warmup_calls = (warmup_iters * calls_per_iter) as u64;
    let measured_calls = (measured_iters * calls_per_iter) as u64;
    let total_calls = warmup_calls + measured_calls;

    reset();
    for _ in 0..warmup_iters {
        run_iter(&mut engine);
    }
    let stats_after_warmup = engine.plan_cache().stats();

    for _ in 0..measured_iters {
        run_iter(&mut engine);
    }
    let c = snapshot();
    let stats_total = engine.plan_cache().stats();

    assert_eq!(
        c.matmul_compact_key + c.contraction_general_key,
        total_calls,
        "{shape} total contraction calls mismatch"
    );
    if expect_compact {
        assert_eq!(
            c.matmul_compact_key, total_calls,
            "{shape} expected compact"
        );
        assert_eq!(c.contraction_general_key, 0, "{shape} expected 0 general");
    } else {
        assert_eq!(c.matmul_compact_key, 0, "{shape} expected 0 compact");
        assert_eq!(
            c.contraction_general_key, total_calls,
            "{shape} expected general"
        );
    }

    let total_locked_hits = stats_total.hits;
    let total_misses = stats_total.misses;
    let total_lent_hits = total_calls
        .checked_sub(total_locked_hits + total_misses)
        .expect("lent hits underflow");

    let measured_locked_hits = stats_total.hits - stats_after_warmup.hits;
    let measured_misses = stats_total.misses - stats_after_warmup.misses;
    let measured_lent_hits = measured_calls
        .checked_sub(measured_locked_hits + measured_misses)
        .expect("measured lent hits underflow");

    assert_eq!(
        measured_misses, 0,
        "{shape} should have 0 misses after warmup"
    );
    if expect_lent_in_measured {
        assert_eq!(
            measured_lent_hits, measured_calls,
            "{shape} expected 100% lent hits in measured window"
        );
        assert_eq!(measured_locked_hits, 0);
    } else {
        assert_eq!(
            measured_lent_hits, 0,
            "{shape} expected 0 lent hits in alternating window"
        );
        assert_eq!(measured_locked_hits, measured_calls);
    }

    let compact_pct = 100.0 * c.matmul_compact_key as f64 / total_calls as f64;
    let general_pct = 100.0 * c.contraction_general_key as f64 / total_calls as f64;
    let lent_pct = 100.0 * total_lent_hits as f64 / total_calls as f64;
    let locked_pct = 100.0 * total_locked_hits as f64 / total_calls as f64;
    println!(
        "| `{shape}` | {kind} | {total_calls} | {} ({compact_pct:.1}%) | {} ({general_pct:.1}%) | {total_lent_hits} ({lent_pct:.1}%) | {total_locked_hits} ({locked_pct:.1}%) | {total_misses} | {measured_lent_hits}/{measured_calls} |",
        c.matmul_compact_key, c.contraction_general_key
    );
}

#[allow(clippy::too_many_arguments)]
fn count_reduce_row(
    shape: &str,
    role: &str,
    warmup: usize,
    measured: usize,
    expect_cached: bool,
    mut run_once: impl FnMut(&mut tenferro_core::engine::Engine),
) {
    let mut engine = serial();
    let total = (warmup + measured) as u64;
    reset();
    for _ in 0..warmup {
        run_once(&mut engine);
    }
    let after_warmup = engine.plan_cache().stats();
    for _ in 0..measured {
        run_once(&mut engine);
    }
    let c = snapshot();
    let total_stats = engine.plan_cache().stats();
    assert_eq!(c.reduce_cached_plan + c.reduce_fallback, total);
    if expect_cached {
        assert_eq!(c.reduce_cached_plan, total, "{shape} expected cached");
        assert_eq!(c.reduce_fallback, 0, "{shape} expected 0 fallback");
        assert_eq!(total_stats.misses, 1, "{shape} expected 1 cache miss");
        assert_eq!(
            total_stats.misses - after_warmup.misses,
            0,
            "{shape} expected 0 measured misses"
        );
        assert_eq!(
            total_stats.hits - after_warmup.hits,
            0,
            "{shape} expected 100% lent hits in measured window"
        );
    } else {
        assert_eq!(c.reduce_cached_plan, 0, "{shape} expected 0 cached");
        assert_eq!(c.reduce_fallback, total, "{shape} expected fallback");
        assert_eq!(total_stats.cached, 0, "{shape} expected 0 cached plans");
    }
    let lent = if expect_cached {
        total - total_stats.hits - total_stats.misses
    } else {
        0
    };
    println!(
        "| `Reduce` | `{shape}` | {role} | {total} | {} | {} | {lent} | {} |",
        c.reduce_cached_plan, c.reduce_fallback, total_stats.misses
    );
}

#[allow(clippy::too_many_arguments)]
fn count_slice_row(
    shape: &str,
    role: &str,
    warmup: usize,
    measured: usize,
    expected_mode: &str,
    mut run_once: impl FnMut(&mut tenferro_core::engine::Engine),
) {
    let mut engine = serial();
    let total = (warmup + measured) as u64;
    reset();
    for _ in 0..warmup {
        run_once(&mut engine);
    }
    let after_warmup = engine.plan_cache().stats();
    for _ in 0..measured {
        run_once(&mut engine);
    }
    let c = snapshot();
    let total_stats = engine.plan_cache().stats();
    assert_eq!(
        c.slice_direct + c.slice_cached_plan + c.slice_fallback,
        total
    );
    match expected_mode {
        "direct" => {
            assert_eq!(c.slice_direct, total, "{shape} expected direct");
            assert_eq!(c.slice_cached_plan, 0);
            assert_eq!(c.slice_fallback, 0);
            assert_eq!(total_stats.cached, 0);
        }
        "cached" => {
            assert_eq!(c.slice_direct, 0);
            assert_eq!(c.slice_cached_plan, total, "{shape} expected cached");
            assert_eq!(c.slice_fallback, 0);
            assert_eq!(total_stats.misses, 1);
            assert_eq!(total_stats.misses - after_warmup.misses, 0);
            assert_eq!(total_stats.hits - after_warmup.hits, 0);
        }
        "fallback" => {
            assert_eq!(c.slice_direct, 0);
            assert_eq!(c.slice_cached_plan, 0);
            assert_eq!(c.slice_fallback, total, "{shape} expected fallback");
            assert_eq!(total_stats.cached, 0);
        }
        _ => unreachable!(),
    }
    println!(
        "| `Slice` | `{shape}` | {role} | {total} | {} | {} | {} | {} |",
        c.slice_direct, c.slice_cached_plan, c.slice_fallback, total_stats.misses
    );
}

fn count_two_way_row(
    op_name: &str,
    shape: &str,
    role: &str,
    calls: usize,
    expect_fast: bool,
    read_counts: fn() -> (u64, u64),
    mut run_once: impl FnMut(),
) {
    reset();
    for _ in 0..calls {
        run_once();
    }
    let (fast, fallback) = read_counts();
    let total = fast + fallback;
    assert_eq!(total, calls as u64, "{op_name} {shape} total mismatch");
    if expect_fast {
        assert_eq!(fast, calls as u64, "{op_name} {shape} expected fast");
        assert_eq!(fallback, 0, "{op_name} {shape} expected 0 fallback");
    } else {
        assert_eq!(fast, 0, "{op_name} {shape} expected 0 fast");
        assert_eq!(
            fallback, calls as u64,
            "{op_name} {shape} expected fallback"
        );
    }
    println!("| `{op_name}` | `{shape}` | {role} | {total} | {fast} | {fallback} |");
}

fn main() {
    let neg_op = Map::unary(UnaryOp::Neg);
    let add_op = Map::binary(BinaryOp::Add);
    let blocks = 30usize;

    println!("### Map path counts (`ops_cpu_overhead_gate` shapes + controls)");
    println!();
    println!("| Op | Shape | Role | Calls | Direct flat-slice hits | `strided_kernel` hits |");
    println!("|---|---|---|---:|---:|---:|");

    for (n, warmup, reps, expect_direct, role) in [
        (4usize, 200usize, 2000usize, true, "measured (direct)"),
        (64, 200, 300, true, "measured (direct)"),
        (1024, 200, 100, true, "measured (direct)"),
        (16384, 40, 40, false, "control (> DIRECT_LIMIT)"),
        (262144, 10, 10, false, "control (> DIRECT_LIMIT)"),
    ] {
        let a = make_vec(n, 1.0);
        let mut engine = serial();
        count_map_row(
            "neg",
            &format!("n={n}"),
            role,
            warmup + blocks * reps,
            expect_direct,
            || {
                let _ = apply(&neg_op, &mut engine, [&a]).expect("neg");
            },
        );
    }

    {
        let base = make_vec(128, 1.0);
        let strided = base.slice(0, 0..128, 2).expect("strided slice");
        let mut engine = serial();
        count_map_row(
            "neg",
            "n=64 (stride=2)",
            "control (strided)",
            200,
            false,
            || {
                let _ = apply(&neg_op, &mut engine, [&strided]).expect("strided neg");
            },
        );
    }

    for (n, warmup, reps, expect_direct, role) in [
        (4usize, 200usize, 2000usize, true, "measured (direct)"),
        (64, 200, 300, true, "measured (direct)"),
        (1024, 100, 100, true, "measured (direct)"),
        (16384, 40, 40, false, "control (> DIRECT_LIMIT)"),
        (262144, 10, 10, false, "control (> DIRECT_LIMIT)"),
    ] {
        let a = make_vec(n, 1.0);
        let b = make_vec(n, -3.0);
        let mut engine = serial();
        count_map_row(
            "add",
            &format!("n={n}"),
            role,
            warmup + blocks * reps,
            expect_direct,
            || {
                let _ = apply(&add_op, &mut engine, [&a, &b]).expect("add");
            },
        );
    }

    {
        let base_a = make_vec(128, 1.0);
        let base_b = make_vec(128, -3.0);
        let strided_a = base_a.slice(0, 0..128, 2).expect("strided slice a");
        let strided_b = base_b.slice(0, 0..128, 2).expect("strided slice b");
        let mut engine = serial();
        count_map_row(
            "add",
            "n=64 (stride=2)",
            "control (strided)",
            200,
            false,
            || {
                let _ = apply(&add_op, &mut engine, [&strided_a, &strided_b]).expect("strided add");
            },
        );
    }
    {
        let col = make_matrix(64, 1, 1.0);
        let row = make_matrix(1, 16, -2.0);
        let mut engine = serial();
        count_map_row(
            "add",
            "64x1 + 1x16 -> 64x16",
            "control (broadcast)",
            200,
            false,
            || {
                let _ = apply(&add_op, &mut engine, [&col, &row]).expect("broadcast add");
            },
        );
    }

    println!();
    println!(
        "### MatMul path and plan-cache counts (`contraction_cpu_overhead_gate` shapes + controls)"
    );
    println!();
    println!(
        "| Shape | Role | Calls (warmup+meas) | Compact `MatMulKey` | General `ContractionKey` | Lent-plan hits (`plan_with_workspace`) | Locked `PlanCache` hits | `PlanCache` misses | Measured-window lent |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|");

    let op = MatMul;
    for (n, reps) in [(2usize, 2000usize), (4, 1000), (8, 500), (16, 200)] {
        let a = make_matrix(n, n, 0.5);
        let b = make_matrix(n, n, -0.25);
        count_matmul_row(
            &format!("{n}x{n}"),
            "measured (compact)",
            200,
            blocks * reps,
            1,
            true,
            true,
            |engine| {
                let _ = apply(&op, engine, [&a, &b]).expect("matmul");
            },
        );
    }

    {
        let a1 = make_matrix(2, 2, 0.5);
        let b1 = make_matrix(2, 2, -0.25);
        let a2 = make_matrix(3, 2, 0.75);
        let b2 = make_matrix(2, 2, 0.125);
        count_matmul_row(
            "alt_2x2_3x2",
            "measured (compact, alternating)",
            200,
            blocks * 1000,
            2,
            true,
            false,
            |engine| {
                let _ = apply(&op, engine, [&a1, &b1]).expect("matmul 2x2");
                let _ = apply(&op, engine, [&a2, &b2]).expect("matmul 3x2");
            },
        );
    }

    {
        let a4 = make_matrix(4, 4, 0.5);
        let b4 = make_matrix(4, 4, -0.25);
        let a4_t = a4.t();
        count_matmul_row(
            "4x4_transposed_lhs",
            "control (general: transposed)",
            200,
            1000,
            1,
            false,
            true,
            |engine| {
                let _ = apply(&op, engine, [&a4_t, &b4]).expect("transposed matmul");
            },
        );

        let padded_buf: Vec<f64> = (0..20).map(|i| i as f64 * 0.25 + 0.5).collect();
        let a4_padded = Tensor::from_host_buffer(
            Layout::new(&[4, 4], &[1, 5], 0).expect("padded layout"),
            padded_buf.into(),
        )
        .ok()
        .expect("padded tensor")
        .into_dyn();
        count_matmul_row(
            "4x4_padded_lhs",
            "control (general: padded)",
            200,
            1000,
            1,
            false,
            true,
            |engine| {
                let _ = apply(&op, engine, [&a4_padded, &b4]).expect("padded matmul");
            },
        );

        let vals_a: Vec<f64> = (0..16).map(|i| i as f64 * 0.25 + 0.5).collect();
        let vals_b: Vec<f64> = (0..16).map(|i| i as f64 * 0.125 - 0.25).collect();
        let a_batched = Tensor::new([4, 4, 1], &vals_a)
            .expect("batched a")
            .into_dyn();
        let b_batched = Tensor::new([4, 4, 1], &vals_b)
            .expect("batched b")
            .into_dyn();
        let batched_op = DotGeneral::new(&[1], &[0], &[2], &[2]);
        count_matmul_row(
            "4x4x1_batch_axis",
            "control (general: size-1 batch)",
            200,
            1000,
            1,
            false,
            true,
            |engine| {
                let _ = apply(&batched_op, engine, [&a_batched, &b_batched])
                    .expect("batched contraction");
            },
        );
    }

    println!();
    println!("### Reduce path and plan-cache counts");
    println!();
    println!("| Op | Shape | Role | Calls | Cached plan | Fallback | Lent hits | Cache misses |");
    println!("|---|---|---|---:|---:|---:|---:|---:|");

    let reduce_sum = Reduce::new(ReduceKind::Sum, [0]);
    let reduce_kd = Reduce::new(ReduceKind::Sum, [0]).with_keepdims(true);
    for (n, warmup, measured) in [
        (4usize, 20, 200),
        (64, 20, 200),
        (1024, 20, 100),
        (16384, 10, 40),
        (262144, 5, 10),
    ] {
        let x = make_vec(n, 1.0);
        count_reduce_row(
            &format!("sum n={n}"),
            "measured (cached plan)",
            warmup,
            measured,
            true,
            |e| {
                let _ = apply(&reduce_sum, e, [&x]).expect("reduce sum");
            },
        );
    }
    {
        let x = make_vec(64, 1.0);
        count_reduce_row(
            "sum keepdims n=64",
            "measured (cached plan)",
            20,
            200,
            true,
            |e| {
                let _ = apply(&reduce_kd, e, [&x]).expect("reduce keepdims");
            },
        );
        let base = make_vec(128, 1.0);
        let strided = base.slice(0, 0..128, 2).expect("strided slice");
        count_reduce_row(
            "sum n=64 (stride=2)",
            "control (strided fallback)",
            20,
            100,
            false,
            |e| {
                let _ = apply(&reduce_sum, e, [&strided]).expect("strided reduce");
            },
        );
    }

    println!();
    println!("### Slice path and plan-cache counts");
    println!();
    println!("| Op | Shape | Role | Calls | Direct 1D | Cached plan | Fallback | Cache misses |");
    println!("|---|---|---|---:|---:|---:|---:|---:|");

    for (n, warmup, measured, mode, role) in [
        (4usize, 20, 200, "direct", "measured (direct 1D)"),
        (64, 20, 200, "direct", "measured (direct 1D)"),
        (1024, 20, 100, "direct", "measured (direct 1D)"),
        (
            16384,
            10,
            40,
            "cached",
            "measured (cached plan > DIRECT_LIMIT)",
        ),
        (
            262144,
            5,
            10,
            "cached",
            "measured (cached plan > DIRECT_LIMIT)",
        ),
    ] {
        let x = make_vec(n, 1.0);
        let op = Slice::new([0], [n], [2]);
        count_slice_row(&format!("step2 n={n}"), role, warmup, measured, mode, |e| {
            let _ = apply(&op, e, [&x]).expect("slice");
        });
    }
    {
        let x2d = make_matrix(8, 8, 1.0);
        let op2d = Slice::new([0, 0], [8, 8], [2, 2]);
        count_slice_row(
            "2D 8x8 step=[2,2]",
            "measured (cached plan rank>1)",
            20,
            100,
            "cached",
            |e| {
                let _ = apply(&op2d, e, [&x2d]).expect("slice 2d");
            },
        );
        let base = make_vec(128, 1.0);
        let strided = base.slice(0, 0..128, 2).expect("strided slice");
        let op = Slice::new([0], [64], [2]);
        count_slice_row(
            "n=64 (stride=2)",
            "control (strided fallback)",
            20,
            100,
            "fallback",
            |e| {
                let _ = apply(&op, e, [&strided]).expect("strided slice");
            },
        );
    }

    println!();
    println!("### Reshape, Softmax, and Norm path counts");
    println!();
    println!("| Op | Shape | Role | Calls | Direct hits | Fallback hits |");
    println!("|---|---|---|---:|---:|---:|");

    for (n, calls, expect_fast, role) in [
        (4usize, 200, true, "measured (direct)"),
        (64, 200, true, "measured (direct)"),
        (1024, 100, true, "measured (direct)"),
        (16384, 40, false, "control (> DIRECT_LIMIT)"),
        (262144, 10, false, "control (> DIRECT_LIMIT)"),
    ] {
        let x = make_vec(n, 1.0);
        let op = Reshape::new([2, n / 2]);
        let mut engine = serial();
        count_two_way_row(
            "Reshape",
            &format!("n={n}"),
            role,
            calls,
            expect_fast,
            || {
                let c = snapshot();
                (c.reshape_direct, c.reshape_strided)
            },
            || {
                let _ = apply(&op, &mut engine, [&x]).expect("reshape");
            },
        );
    }
    {
        let base = make_vec(128, 1.0);
        let strided = base.slice(0, 0..128, 2).expect("strided");
        let op = Reshape::new([2, 32]);
        let mut engine = serial();
        count_two_way_row(
            "Reshape",
            "n=64 (stride=2)",
            "control (strided)",
            100,
            false,
            || {
                let c = snapshot();
                (c.reshape_direct, c.reshape_strided)
            },
            || {
                let _ = apply(&op, &mut engine, [&strided]).expect("strided reshape");
            },
        );
    }

    let sm_op = Softmax::plain(0);
    for (n, calls) in [
        (4usize, 200),
        (64, 200),
        (1024, 50),
        (16384, 10),
        (262144, 3),
    ] {
        let x = make_vec(n, 1.0);
        let mut engine = serial();
        count_two_way_row(
            "Softmax",
            &format!("n={n}"),
            "measured (direct)",
            calls,
            true,
            || {
                let c = snapshot();
                (c.softmax_direct, c.softmax_fallback)
            },
            || {
                let _ = apply(&sm_op, &mut engine, [&x]).expect("softmax");
            },
        );
    }
    {
        let base = make_vec(128, 1.0);
        let strided = base.slice(0, 0..128, 2).expect("strided");
        let mut engine = serial();
        count_two_way_row(
            "Softmax",
            "n=64 (stride=2)",
            "control (strided)",
            100,
            false,
            || {
                let c = snapshot();
                (c.softmax_direct, c.softmax_fallback)
            },
            || {
                let _ = apply(&sm_op, &mut engine, [&strided]).expect("strided softmax");
            },
        );
        let x = make_vec(64, 1.0);
        let mask_vals: Vec<bool> = (0..64).map(|i| i % 4 != 0).collect();
        let mask = Tensor::new([64], &mask_vals).expect("mask").into_dyn();
        let masked_op = Softmax::masked(0);
        count_two_way_row(
            "Softmax",
            "n=64 (masked)",
            "control (masked)",
            100,
            false,
            || {
                let c = snapshot();
                (c.softmax_direct, c.softmax_fallback)
            },
            || {
                let _ = apply(&masked_op, &mut engine, [&x, &mask]).expect("masked softmax");
            },
        );
    }

    let norm_op = Norm::layer(0, 1e-5);
    for (n, calls) in [
        (4usize, 200),
        (64, 200),
        (1024, 100),
        (16384, 20),
        (262144, 5),
    ] {
        let x = make_vec(n, 1.0);
        let mut engine = serial();
        count_two_way_row(
            "Norm",
            &format!("n={n}"),
            "measured (direct)",
            calls,
            true,
            || {
                let c = snapshot();
                (c.norm_direct, c.norm_fallback)
            },
            || {
                let _ = apply(&norm_op, &mut engine, [&x]).expect("norm");
            },
        );
    }
    {
        let base = make_vec(128, 1.0);
        let strided = base.slice(0, 0..128, 2).expect("strided");
        let mut engine = serial();
        count_two_way_row(
            "Norm",
            "n=64 (stride=2)",
            "control (strided)",
            100,
            false,
            || {
                let c = snapshot();
                (c.norm_direct, c.norm_fallback)
            },
            || {
                let _ = apply(&norm_op, &mut engine, [&strided]).expect("strided norm");
            },
        );
        let x = make_vec(64, 1.0);
        let w = make_vec(64, 1.0);
        let affine_op = Norm::layer(0, 1e-5).with_affine(true, false);
        count_two_way_row(
            "Norm",
            "n=64 (affine)",
            "control (affine)",
            100,
            false,
            || {
                let c = snapshot();
                (c.norm_direct, c.norm_fallback)
            },
            || {
                let _ = apply(&affine_op, &mut engine, [&x, &w]).expect("affine norm");
            },
        );
    }
}
