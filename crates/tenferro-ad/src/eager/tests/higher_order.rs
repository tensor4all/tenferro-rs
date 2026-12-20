//! Higher-order eager AD and per-node path counting tests (tenferro-rs#3235).

use std::collections::HashSet;
use std::sync::Arc;

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_ops::std_tensor_op::StdTensorOp;

use crate::eager::semantic::SemanticValue;
use crate::{EagerRuntime, EagerTensor, Error, Tensor};

fn scalar(v: f64) -> Tensor {
    Tensor::from_vec_col_major(vec![], vec![v]).unwrap()
}

fn vals(t: &EagerTensor) -> Vec<f64> {
    t.value().unwrap().as_slice::<f64>().unwrap().to_vec()
}

fn assert_close(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: len mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-11 * e.abs().max(1.0),
            "{label}[{i}]: got {a}, expected {e}"
        );
    }
}

/// Walk a `SemanticValue` DAG and return `(has_program_node, op_node_ids_matching)`.
fn inspect_graph(root: &SemanticValue, match_op: Option<&StdTensorOp>) -> (bool, HashSet<usize>) {
    let mut visited = HashSet::new();
    let mut stack = vec![root.clone()];
    let mut has_program = false;
    let mut matching_ops = HashSet::new();
    while let Some(v) = stack.pop() {
        if !visited.insert(v.node_id()) {
            continue;
        }
        if v.is_program() {
            has_program = true;
        }
        if match_op.is_some_and(|target| v.op_parts().is_some_and(|parts| parts.op == target)) {
            matching_ops.insert(v.node_id());
        }
        stack.extend(v.child_values().iter().cloned());
    }
    (has_program, matching_ops)
}

fn assert_no_program_nodes(t: &EagerTensor, label: &str) {
    let sem = t
        .semantic
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: expected recorded semantic graph"));
    let (has_program, _) = inspect_graph(sem, None);
    assert!(
        !has_program,
        "{label}: recorded derivative must contain ordinary eager nodes only, found SemanticNode::Program"
    );
}

#[test]
fn x_cubed_all_four_compositions_third_order_and_final_backward() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0)).unwrap();
    let v1 = ctx.constant_from(scalar(1.0)).unwrap();
    let v2 = ctx.constant_from(scalar(2.0)).unwrap();
    let v3 = ctx.constant_from(scalar(3.0)).unwrap();

    // Build x^3 and compute all first, second (RoR, FoR, RoF, FoF), and third derivatives.
    let (dy, d2_ror, d2_for, d2_rof, d2_fof, d3_ror, d3_fof, d3_mixed1, d3_mixed2, jvp_y) = ctx
        .with_eager_session(&mut engine, |s| {
            let x2 = s.mul(&x, &x)?;
            let y = s.mul(&x2, &x)?;
            drop(x2); // dropped intermediate handle must not break higher-order AD

            // 1st order at x = 3: 3*x^2 = 27
            let dy = s.grad(&y, &x)?;
            let vjp_y = s.vjp(&y, &x, &v2)?;
            let jvp_y = s.jvp(&y, &x, &v2)?;
            assert_close(&vals(&dy), &[27.0], "1st grad(x^3)");
            assert_close(&vals(&vjp_y), &[54.0], "1st vjp(x^3, 2)");
            assert_close(&vals(&jvp_y), &[54.0], "1st jvp(x^3, 2)");
            drop(y);

            // 2nd order at x = 3: 6*x = 18
            let d2_ror = s.grad(&dy, &x)?;
            let d2_for = s.jvp(&dy, &x, &v2)?;
            let d2_rof = s.grad(&jvp_y, &x)?;
            let d2_fof = s.jvp(&jvp_y, &x, &v3)?;

            // 3rd order at x = 3: 6
            let d3_ror = s.grad(&d2_ror, &x)?;
            let d3_fof = s.jvp(&d2_fof, &x, &v1)?;
            let d3_mixed1 = s.jvp(&d2_ror, &x, &v2)?;
            let d3_mixed2 = s.grad(&d2_for, &x)?;

            Ok::<_, Error>((
                dy, d2_ror, d2_for, d2_rof, d2_fof, d3_ror, d3_fof, d3_mixed1, d3_mixed2, jvp_y,
            ))
        })
        .unwrap();

    assert_close(&vals(&d2_ror), &[18.0], "RoR");
    assert_close(&vals(&d2_for), &[36.0], "FoR");
    assert_close(&vals(&d2_rof), &[36.0], "RoF");
    assert_close(&vals(&d2_fof), &[108.0], "FoF");
    assert_close(&vals(&d3_ror), &[6.0], "3rd RoRoR");
    assert_close(&vals(&d3_fof), &[36.0], "3rd FoFoF (6 * 2 * 3 * 1)");
    assert_close(&vals(&d3_mixed1), &[12.0], "3rd FoRoR");
    assert_close(&vals(&d3_mixed2), &[12.0], "3rd RoFoR");

    // Every recorded derivative is composed of ordinary eager nodes (zero Program nodes).
    for (label, t) in [
        ("dy", &dy),
        ("jvp_y", &jvp_y),
        ("d2_ror", &d2_ror),
        ("d2_for", &d2_for),
        ("d2_rof", &d2_rof),
        ("d2_fof", &d2_fof),
        ("d3_ror", &d3_ror),
        ("d3_fof", &d3_fof),
        ("d3_mixed1", &d3_mixed1),
        ("d3_mixed2", &d3_mixed2),
    ] {
        assert!(t.tracks_grad(), "{label} must track grad");
        assert_no_program_nodes(t, label);
    }

    // Functional calls never touch leaf gradient slots.
    assert!(x.grad().unwrap().is_none());

    // Final `backward` on a recorded derivative accumulates into `x.grad()`.
    ctx.with_eager_session(&mut engine, |s| s.backward(&dy))
        .unwrap();
    assert_close(
        x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[18.0],
        "backward(dy)",
    );
    x.clear_grad().unwrap();
    ctx.with_eager_session(&mut engine, |s| s.backward(&d2_ror))
        .unwrap();
    assert_close(
        x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[6.0],
        "backward(d2_ror)",
    );
    x.clear_grad().unwrap();
    ctx.with_eager_session(&mut engine, |s| s.backward(&jvp_y))
        .unwrap();
    assert_close(
        x.grad().unwrap().unwrap().as_slice::<f64>().unwrap(),
        &[36.0],
        "backward(jvp_y)",
    );
}

#[test]
fn per_node_path_runs_at_each_order_with_zero_replays_transforms_and_prepares() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();

    // Helper: run 1st, 2nd (all 4 compositions), and 3rd order on x^3 with given value & seed.
    let run_cube = |ctx: &Arc<EagerRuntime>, engine: &mut CpuEngine, x_val: f64, seed_val: f64| {
        let x = ctx.variable_from(scalar(x_val)).unwrap();
        let v = ctx.constant_from(scalar(seed_val)).unwrap();
        ctx.with_eager_session(engine, |s| {
            let x2 = s.mul(&x, &x)?;
            let y = s.mul(&x2, &x)?;
            let dy = s.grad(&y, &x)?;
            let jy = s.jvp(&y, &x, &v)?;
            let ror = s.grad(&dy, &x)?;
            let for_ = s.jvp(&dy, &x, &v)?;
            let rof = s.grad(&jy, &x)?;
            let fof = s.jvp(&jy, &x, &v)?;
            let d3_rev = s.grad(&ror, &x)?;
            let d3_fwd = s.jvp(&fof, &x, &v)?;
            Ok::<_, Error>((dy, jy, ror, for_, rof, fof, d3_rev, d3_fwd))
        })
        .unwrap()
    };

    // Cold/miss control: first run derives variants on a cold runtime.
    let cold_before = ctx.cache_stats().unwrap().variant_fragments.misses;
    let _ = run_cube(&ctx, &mut engine, 3.0, 2.0);
    let cold_after = ctx.cache_stats().unwrap().variant_fragments.misses;
    assert!(
        cold_after > cold_before,
        "cold control must record variant fragment misses"
    );

    // Warm run with DIFFERENT input value and DIFFERENT seed (checks rebinding + zero work).
    let replays_before = ctx.semantic_replay_count();
    let ad_before = ctx.cache_stats().unwrap().ad_transforms;
    let pd_before = ctx.cache_stats().unwrap().prepared_derivatives;
    let vf_before = ctx.cache_stats().unwrap().variant_fragments;
    let prep_before = ctx.runtime.cache_stats().unwrap().prepared_plans;

    let (dy, jy, ror, for_, rof, fof, d3_rev, d3_fwd) = run_cube(&ctx, &mut engine, 5.0, -4.0);
    assert_close(&vals(&dy), &[75.0], "warm x=5 dy");
    assert_close(&vals(&jy), &[-300.0], "warm x=5,v=-4 jy");
    assert_close(&vals(&ror), &[30.0], "warm x=5 ror");
    assert_close(&vals(&for_), &[-120.0], "warm x=5,v=-4 for");
    assert_close(&vals(&rof), &[-120.0], "warm x=5,v=-4 rof");
    assert_close(&vals(&fof), &[480.0], "warm x=5,v=-4 fof");
    assert_close(&vals(&d3_rev), &[6.0], "warm x=5 d3_rev");
    assert_close(&vals(&d3_fwd), &[-384.0], "warm x=5,v=-4 d3_fwd");

    assert_eq!(ctx.semantic_replay_count(), replays_before, "zero replays");
    assert_eq!(
        ctx.cache_stats().unwrap().ad_transforms.misses,
        ad_before.misses,
        "zero fresh AD transforms"
    );
    assert_eq!(
        ctx.cache_stats().unwrap().prepared_derivatives.entries,
        0,
        "zero whole-journal prepared derivatives"
    );
    assert_eq!(
        ctx.cache_stats().unwrap().prepared_derivatives.misses,
        pd_before.misses,
        "zero prepared derivative misses"
    );
    let vf_after = ctx.cache_stats().unwrap().variant_fragments;
    assert_eq!(
        vf_after.misses, vf_before.misses,
        "zero new variant derivations on warm higher-order run"
    );
    assert!(
        vf_after.hits > vf_before.hits,
        "warm higher-order run must hit variant table"
    );
    assert_eq!(
        ctx.runtime
            .cache_stats()
            .unwrap()
            .prepared_plans
            .preparations,
        prep_before.preparations,
        "zero Runtime::prepare calls on warm recorded higher-order run"
    );

    // Changed graph topology reusing the exact same warmed variants (`Mul`, `Add`):
    // f(x) = x^3 + x^2 => f'(x) = 3x^2 + 2x, f''(x) = 6x + 2, f'''(x) = 6.
    // Warm the 2-active-input Add variants once, then verify a second distinct
    // topology (`x*(x + x*x) + x*x`) reuses them with zero misses/replays/prepares.
    let topo_a = |engine: &mut CpuEngine, x_val: f64| {
        let x = ctx.variable_from(scalar(x_val)).unwrap();
        let v = ctx.constant_from(scalar(1.0)).unwrap();
        ctx.with_eager_session(engine, |s| {
            let x2 = s.mul(&x, &x)?;
            let x3 = s.mul(&x2, &x)?;
            let y = s.add(&x3, &x2)?;
            let d1 = s.grad(&y, &x)?;
            let d2 = s.jvp(&d1, &x, &v)?;
            let d3 = s.grad(&d2, &x)?;
            Ok::<_, Error>((d1, d2, d3))
        })
        .unwrap()
    };
    let _ = topo_a(&mut engine, 2.0);

    let replays_t = ctx.semantic_replay_count();
    let vf_t = ctx.cache_stats().unwrap().variant_fragments;
    let prep_t = ctx.runtime.cache_stats().unwrap().prepared_plans;

    // Different topology using the exact same warmed variants (`Mul`, `Add`):
    // f(x) = (x*x + x*x) * x + x*x = 2*x^3 + x^2
    // f'(2) = 28, f''(2) = 26, f'''(2) = 12.
    let x = ctx.variable_from(scalar(2.0)).unwrap();
    let v = ctx.constant_from(scalar(1.0)).unwrap();
    let (d1, d2, d3) = ctx
        .with_eager_session(&mut engine, |s| {
            let x2 = s.mul(&x, &x)?;
            let doubled = s.add(&x2, &x2)?;
            let prod = s.mul(&doubled, &x)?;
            let y = s.add(&prod, &x2)?;
            let d1 = s.grad(&y, &x)?;
            let d2 = s.jvp(&d1, &x, &v)?;
            let d3 = s.grad(&d2, &x)?;
            Ok::<_, Error>((d1, d2, d3))
        })
        .unwrap();
    assert_close(&vals(&d1), &[28.0], "changed topology d1");
    assert_close(&vals(&d2), &[26.0], "changed topology d2");
    assert_close(&vals(&d3), &[12.0], "changed topology d3");
    assert_eq!(ctx.semantic_replay_count(), replays_t, "zero replays");
    assert_eq!(
        ctx.cache_stats().unwrap().variant_fragments.misses,
        vf_t.misses,
        "changed topology reuses warmed variants with zero misses"
    );
    assert!(ctx.cache_stats().unwrap().variant_fragments.hits > vf_t.hits);
    assert_eq!(
        ctx.runtime
            .cache_stats()
            .unwrap()
            .prepared_plans
            .preparations,
        prep_t.preparations,
        "changed topology performs zero Runtime::prepare calls"
    );
}

#[test]
fn exp_and_tanh_higher_order_reuse_saved_producers_without_recomputing() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();

    for (use_tanh, op) in [(false, StdTensorOp::Exp), (true, StdTensorOp::Tanh)] {
        let x_val = 0.4_f64;
        let x = ctx.variable_from(scalar(x_val)).unwrap();
        let v = ctx.constant_from(scalar(1.0)).unwrap();
        let y = ctx
            .with_eager_session(
                &mut engine,
                |s| if use_tanh { s.tanh(&x) } else { s.exp(&x) },
            )
            .unwrap();
        let primal_node_id = y.semantic.as_ref().unwrap().node_id();

        let replays_before = ctx.semantic_replay_count();
        let (dy_grad, dy_jvp, d2_ror, d2_for, d2_rof, d2_fof) = ctx
            .with_eager_session(&mut engine, |s| {
                let dy_grad = s.grad(&y, &x)?;
                let dy_jvp = s.jvp(&y, &x, &v)?;
                let d2_ror = s.grad(&dy_grad, &x)?;
                let d2_for = s.jvp(&dy_grad, &x, &v)?;
                let d2_rof = s.grad(&dy_jvp, &x)?;
                let d2_fof = s.jvp(&dy_jvp, &x, &v)?;
                Ok::<_, Error>((dy_grad, dy_jvp, d2_ror, d2_for, d2_rof, d2_fof))
            })
            .unwrap();
        assert_eq!(ctx.semantic_replay_count(), replays_before, "zero replays");

        let (want1, want2) = if use_tanh {
            let t = x_val.tanh();
            let d1 = 1.0 - t * t;
            let d2 = -2.0 * t * d1;
            (d1, d2)
        } else {
            let e = x_val.exp();
            (e, e)
        };
        assert_close(&vals(&dy_grad), &[want1], "1st grad");
        assert_close(&vals(&dy_jvp), &[want1], "1st jvp");
        assert_close(&vals(&d2_ror), &[want2], "2nd RoR");
        assert_close(&vals(&d2_for), &[want2], "2nd FoR");
        assert_close(&vals(&d2_rof), &[want2], "2nd RoF");
        assert_close(&vals(&d2_fof), &[want2], "2nd FoF");

        // Every recorded derivative must reference ONLY the original primal
        // Exp/Tanh producer node (zero duplicated Exp/Tanh nodes, zero Program nodes).
        for (label, t) in [
            ("dy_grad", &dy_grad),
            ("dy_jvp", &dy_jvp),
            ("d2_ror", &d2_ror),
            ("d2_for", &d2_for),
            ("d2_rof", &d2_rof),
            ("d2_fof", &d2_fof),
        ] {
            let (has_program, ops) = inspect_graph(t.semantic.as_ref().unwrap(), Some(&op));
            assert!(!has_program, "{label}: no Program nodes");
            assert_eq!(
                ops.len(),
                1,
                "{label}: must reuse the single original {op:?} producer, found {} nodes",
                ops.len()
            );
            assert!(
                ops.contains(&primal_node_id),
                "{label}: must reference the original primal {op:?} node"
            );
        }
    }
}

#[test]
fn broadcast_reduction_and_complex_higher_order_use_per_node_path() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();

    // Broadcast + reduction: f(x, b) = sum((x + b)^2) with x: [2, 3], b: [1, 3].
    let x = ctx
        .variable_from(
            Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap(),
        )
        .unwrap();
    let b = ctx
        .variable_from(Tensor::from_vec_col_major(vec![1, 3], vec![0.5_f64, -1.0, 2.0]).unwrap())
        .unwrap();
    let vb = ctx
        .constant_from(Tensor::from_vec_col_major(vec![1, 3], vec![1.0_f64, 2.0, 3.0]).unwrap())
        .unwrap();

    let replays_before = ctx.semantic_replay_count();
    let (df_dx, df_db, cross_hvp, cross_rev) = ctx
        .with_eager_session(&mut engine, |s| {
            let sum = s.add(&x, &b)?;
            let sq = s.mul(&sum, &sum)?;
            let loss = s.reduce_sum(&sq, None)?;
            let df_dx = s.grad(&loss, &x)?;
            let df_db = s.grad(&loss, &b)?;
            // d/db (df/dx) * vb = 2 * broadcast(vb)
            let cross_hvp = s.jvp(&df_dx, &b, &vb)?;
            // d/dx (sum(df/db)) = 2 * ones([2, 3])
            let db_sum = s.reduce_sum(&df_db, None)?;
            let cross_rev = s.grad(&db_sum, &x)?;
            Ok::<_, Error>((df_dx, df_db, cross_hvp, cross_rev))
        })
        .unwrap();
    assert_eq!(ctx.semantic_replay_count(), replays_before, "zero replays");
    assert_no_program_nodes(&df_dx, "broadcast df_dx");
    assert_no_program_nodes(&df_db, "broadcast df_db");
    assert_no_program_nodes(&cross_hvp, "broadcast cross_hvp");
    assert_no_program_nodes(&cross_rev, "broadcast cross_rev");
    // Col-major [2, 3]: col0=[1+0.5, 2+0.5]*2=[3,5], col1=[2,6], col2=[14,16]
    assert_close(&vals(&df_dx), &[3.0, 5.0, 4.0, 6.0, 14.0, 16.0], "df_dx");
    assert_close(&vals(&df_db), &[8.0, 10.0, 30.0], "df_db");
    assert_close(
        &vals(&cross_hvp),
        &[2.0, 2.0, 4.0, 4.0, 6.0, 6.0],
        "cross_hvp",
    );
    assert_close(&vals(&cross_rev), &[2.0; 6], "cross_rev");

    // Complex c64 higher-order: f(z) = sum(z * z) with z = [1+2i, 3-i], v = [1+i, -2+i].
    // f'(z) = 2z (Wirtinger: VJP with seed 1 gives conj(2z) = 2*conj(z));
    // JVP(f, z, v) = 2*z*v, JVP(JVP(f, z, v), z, v) = 2*v*v.
    let z_vals = vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)];
    let v_vals = vec![Complex64::new(1.0, 1.0), Complex64::new(-2.0, 1.0)];
    let z = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], z_vals.clone()).unwrap())
        .unwrap();
    let vz = ctx
        .constant_from(Tensor::from_vec_col_major(vec![2], v_vals.clone()).unwrap())
        .unwrap();
    let replays_c = ctx.semantic_replay_count();
    let (dz, j1, j2) = ctx
        .with_eager_session(&mut engine, |s| {
            let sq = s.mul(&z, &z)?;
            let loss = s.reduce_sum(&sq, None)?;
            let dz = s.grad(&loss, &z)?;
            let j1 = s.jvp(&sq, &z, &vz)?;
            let j2 = s.jvp(&j1, &z, &vz)?;
            Ok::<_, Error>((dz, j1, j2))
        })
        .unwrap();
    assert_eq!(
        ctx.semantic_replay_count(),
        replays_c,
        "zero complex replays"
    );
    assert_no_program_nodes(&dz, "complex dz");
    assert_no_program_nodes(&j1, "complex j1");
    assert_no_program_nodes(&j2, "complex j2");
    let got_dz = dz.value().unwrap();
    let got_dz = got_dz.as_slice::<Complex64>().unwrap();
    let got_j1 = j1.value().unwrap();
    let got_j1 = got_j1.as_slice::<Complex64>().unwrap();
    let got_j2 = j2.value().unwrap();
    let got_j2 = got_j2.as_slice::<Complex64>().unwrap();
    for i in 0..2 {
        let want_dz = (z_vals[i] * 2.0).conj();
        let want_j1 = z_vals[i] * v_vals[i] * 2.0;
        let want_j2 = v_vals[i] * v_vals[i] * 2.0;
        assert!((got_dz[i] - want_dz).norm() < 1e-11);
        assert!((got_j1[i] - want_j1).norm() < 1e-11);
        assert!((got_j2[i] - want_j2).norm() < 1e-11);
    }
}

#[test]
fn missing_saved_output_falls_back_without_accumulating_functional_results() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(0.0)).unwrap();
    let seed = ctx.constant_from(scalar(2.0)).unwrap();
    let y = ctx.with_eager_session(&mut engine, |s| s.exp(&x)).unwrap();

    // Warm both directions with a valid residual, then remove only the trace
    // from a clone. A cache hit must not supply another call's saved value.
    ctx.with_eager_session(&mut engine, |s| {
        assert_eq!(vals(&s.grad(&y, &x)?), [1.0]);
        assert_eq!(vals(&s.jvp(&y, &x, &seed)?), [2.0]);
        Ok::<_, Error>(())
    })
    .unwrap();
    let mut without_residual = y.clone();
    without_residual.trace = None;
    ctx.with_eager_session(&mut engine, |s| {
        let before = ctx.semantic_replay_count();
        assert_eq!(vals(&s.grad(&without_residual, &x)?), [1.0]);
        assert!(ctx.semantic_replay_count() > before);
        let before = ctx.semantic_replay_count();
        assert_eq!(vals(&s.jvp(&without_residual, &x, &seed)?), [2.0]);
        assert!(ctx.semantic_replay_count() > before);
        assert!(x.grad()?.is_none());
        s.backward(&without_residual)?;
        assert_eq!(x.grad()?.unwrap().as_slice::<f64>().unwrap(), &[1.0]);
        s.backward_with(&without_residual, &seed)?;
        assert_eq!(x.grad()?.unwrap().as_slice::<f64>().unwrap(), &[3.0]);
        Ok::<_, Error>(())
    })
    .unwrap();
}

#[test]
fn no_grad_contract_holds_on_both_per_node_and_forced_fallback_routes() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0)).unwrap();
    let v = ctx.constant_from(scalar(2.0)).unwrap();
    let y = ctx
        .with_eager_session(&mut engine, |s| s.mul(&x, &x))
        .unwrap();

    // 1. Per-node route under `no_grad`: zero replays, value-only results.
    let replays_per_node = ctx.semantic_replay_count();
    let (ng_g, ng_vjp, ng_jvp) = {
        let _guard = ctx.no_grad();
        ctx.with_eager_session(&mut engine, |s| {
            Ok::<_, Error>((s.grad(&y, &x)?, s.vjp(&y, &x, &v)?, s.jvp(&y, &x, &v)?))
        })
        .unwrap()
    };
    assert_eq!(
        ctx.semantic_replay_count(),
        replays_per_node,
        "per-node route under no_grad must not replay"
    );
    for (label, t, want) in [
        ("per-node grad", &ng_g, 6.0),
        ("per-node vjp", &ng_vjp, 12.0),
        ("per-node jvp", &ng_jvp, 12.0),
    ] {
        assert_close(&vals(t), &[want], label);
        assert!(!t.tracks_grad(), "{label}: tracks_grad must be false");
        assert!(t.semantic.is_none(), "{label}: no semantic history");
        assert!(
            ctx.with_eager_session(&mut engine, |s| s.grad_optional(t, &x))
                .unwrap()
                .is_none(),
            "{label}: disconnected after exit"
        );
    }

    // 2. Forced whole-journal fallback under `no_grad`: create a genuine
    // `SemanticNode::Program` via `semantic_eager_vjp_many` outside `no_grad`,
    // then differentiate it under `no_grad`. `post_order` rejects Program nodes,
    // forcing the whole-journal path on every derivative call.
    let one = ctx.constant_from(scalar(1.0)).unwrap();
    let program_dy = crate::eager::semantic_eager_vjp_many(&ctx, &mut engine, &y, &[&x], &one)
        .unwrap()
        .pop()
        .flatten()
        .unwrap();
    assert!(
        program_dy.semantic.as_ref().unwrap().is_program(),
        "setup must produce a SemanticNode::Program to force fallback"
    );

    let replays_fallback = ctx.semantic_replay_count();
    let (fb_g, fb_g_opt, fb_vjp, fb_vjp_opt, fb_jvp, fb_jvp_opt) = {
        let _guard = ctx.no_grad();
        ctx.with_eager_session(&mut engine, |s| {
            Ok::<_, Error>((
                s.grad(&program_dy, &x)?,
                s.grad_optional(&program_dy, &x)?.unwrap(),
                s.vjp(&program_dy, &x, &v)?,
                s.vjp_optional(&program_dy, &x, &v)?.unwrap(),
                s.jvp(&program_dy, &x, &v)?,
                s.jvp_optional(&program_dy, &x, &v)?.unwrap(),
            ))
        })
        .unwrap()
    };
    assert!(
        ctx.semantic_replay_count() >= replays_fallback + 6,
        "forced fallback calls must exercise the whole-journal path"
    );
    for (label, t, want) in [
        ("fallback grad", &fb_g, 2.0),
        ("fallback grad_optional", &fb_g_opt, 2.0),
        ("fallback vjp", &fb_vjp, 4.0),
        ("fallback vjp_optional", &fb_vjp_opt, 4.0),
        ("fallback jvp", &fb_jvp, 4.0),
        ("fallback jvp_optional", &fb_jvp_opt, 4.0),
    ] {
        assert_close(&vals(t), &[want], label);
        assert!(!t.tracks_grad(), "{label}: tracks_grad must be false");
        assert!(t.semantic.is_none(), "{label}: no semantic history");
        assert!(
            ctx.with_eager_session(&mut engine, |s| s.grad_optional(t, &x))
                .unwrap()
                .is_none(),
            "{label}: disconnected after exit"
        );
    }
    // Original `program_dy` was never detached in place.
    assert!(program_dy.tracks_grad());
    let still_diff = ctx
        .with_eager_session(&mut engine, |s| s.grad(&program_dy, &x))
        .unwrap();
    assert!(still_diff.tracks_grad());
    assert_close(&vals(&still_diff), &[2.0], "program_dy after exit");
}
