//! Non-timed "Count before you time" path verification for `Map` and `MatMul`.
//!
//! Run with default runtime settings and the non-default `path-counters`
//! feature:
//! ```text
//! env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS cargo run --release --locked \
//!     -p tenferro-ops --features path-counters --example ops_path_counts
//! ```
//!
//! Counts how often the new fast paths actually execute for every shape
//! measured by `ops_cpu_overhead_gate` and `contraction_cpu_overhead_gate`,
//! plus explicit control shapes where the fast path must record zero hits.

use tenferro_core::{layout::Layout, op::apply, tensor::Tensor};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{
    path_counters::{reset, snapshot},
    BinaryOp, DotGeneral, Map, MatMul, UnaryOp,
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

    // Strided control for `neg` (n = 64 <= DIRECT_LIMIT, step-2 slice).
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

    // Strided and broadcast controls for `add` (both <= DIRECT_LIMIT elements).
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

    // General controls where compact MatMulKey count must be 0.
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
}
