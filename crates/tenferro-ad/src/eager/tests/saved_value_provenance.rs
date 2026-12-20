//! Saved-value provenance in recorded eager derivatives (tenferro-rs#3235,
//! implementation item 3).
//!
//! A recorded `grad` / `vjp` / `jvp` binds every saved primal value to the
//! semantic value of its producer (node and output index) instead of a fresh
//! constant, keeps a subgraph that several primal consumers share as one node,
//! keeps dependencies on leaves other than `wrt`, and records each reverse
//! fan-in as an ordinary `Add` node. These tests pin those properties on the
//! per-node route: every case asserts that no whole-journal replay ran.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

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

/// Every distinct node reachable from `t`'s recorded graph, keyed by node id.
fn graph_nodes(t: &EagerTensor) -> HashMap<usize, SemanticValue> {
    let root = t
        .semantic
        .as_ref()
        .expect("recorded derivative carries a semantic graph");
    let mut nodes = HashMap::new();
    let mut stack = vec![root.clone()];
    while let Some(value) = stack.pop() {
        if nodes.contains_key(&value.node_id()) {
            continue;
        }
        assert!(
            !value.is_program(),
            "recorded derivative must contain ordinary eager nodes only"
        );
        stack.extend(value.child_values().iter().cloned());
        nodes.insert(value.node_id(), value);
    }
    nodes
}

fn op_node_ids(nodes: &HashMap<usize, SemanticValue>, op: &StdTensorOp) -> HashSet<usize> {
    nodes
        .iter()
        .filter(|(_, v)| v.op_parts().is_some_and(|parts| parts.op == op))
        .map(|(&id, _)| id)
        .collect()
}

fn node_id(t: &EagerTensor) -> usize {
    t.semantic.as_ref().unwrap().node_id()
}

/// Whole-journal fallback counters at one point of a test.
struct RouteBaseline {
    replays: usize,
    ad_transform_hits: u64,
    ad_transform_misses: u64,
}

fn route_baseline(ctx: &Arc<EagerRuntime>) -> RouteBaseline {
    RouteBaseline {
        replays: ctx.semantic_replay_count(),
        ad_transform_hits: ctx.cache_stats().unwrap().ad_transforms.hits,
        ad_transform_misses: ctx.cache_stats().unwrap().ad_transforms.misses,
    }
}

/// Whole-journal fallback did not run since `before`: no replay, no AD
/// transform lookup (neither a hit nor a miss) and no prepared whole-program
/// derivative.
fn assert_per_node_route(ctx: &Arc<EagerRuntime>, before: &RouteBaseline, label: &str) {
    assert_eq!(
        ctx.semantic_replay_count(),
        before.replays,
        "{label}: zero whole-journal replays"
    );
    let stats = ctx.cache_stats().unwrap();
    assert_eq!(
        (stats.ad_transforms.hits, stats.ad_transforms.misses),
        (before.ad_transform_hits, before.ad_transform_misses),
        "{label}: zero whole-journal AD transform lookups"
    );
    assert_eq!(
        stats.prepared_derivatives.entries, 0,
        "{label}: zero whole-journal prepared derivatives"
    );
}

#[test]
fn shared_exp_subgraph_stays_one_node_and_its_three_uses_fan_in_by_recorded_adds() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x_val = 0.3_f64;
    let x = ctx.variable_from(scalar(x_val)).unwrap();
    let v = ctx.constant_from(scalar(1.0)).unwrap();

    // y = e*e + e with e = exp(x): e has three consumers in the primal graph.
    let (e, y) = ctx
        .with_eager_session(&mut engine, |s| {
            let e = s.exp(&x)?;
            let m = s.mul(&e, &e)?;
            let y = s.add(&m, &e)?;
            Ok::<_, Error>((e, y))
        })
        .unwrap();
    let exp_id = node_id(&e);
    let x_id = node_id(&x);
    drop(e);

    let base = route_baseline(&ctx);
    let (dy, d2_ror, d2_for) = ctx
        .with_eager_session(&mut engine, |s| {
            let dy = s.grad(&y, &x)?;
            let d2_ror = s.grad(&dy, &x)?;
            let d2_for = s.jvp(&dy, &x, &v)?;
            Ok::<_, Error>((dy, d2_ror, d2_for))
        })
        .unwrap();
    assert_per_node_route(&ctx, &base, "shared exp");

    let e2 = (2.0 * x_val).exp();
    let e1 = x_val.exp();
    assert_close(&vals(&dy), &[2.0 * e2 + e1], "dy");
    assert_close(&vals(&d2_ror), &[4.0 * e2 + e1], "d2 RoR");
    assert_close(&vals(&d2_for), &[4.0 * e2 + e1], "d2 FoR");

    let nodes = graph_nodes(&dy);
    // The saved value e is bound to its producer: one Exp node, the primal one,
    // which still depends on the original leaf x.
    assert_eq!(
        op_node_ids(&nodes, &StdTensorOp::Exp),
        HashSet::from([exp_id]),
        "dy must reference the single primal exp node"
    );
    let exp_node = &nodes[&exp_id];
    assert_eq!(exp_node.child_values()[0].node_id(), x_id);
    // e receives three cotangent contributions (two from `m = e*e`, one from
    // `y = m + e`); the two fan-in additions are ordinary recorded Add nodes.
    // The primal graph's own Add (y) is not reachable from dy.
    let adds = op_node_ids(&nodes, &StdTensorOp::Add);
    assert_eq!(
        adds.len(),
        2,
        "dy must record the two fan-in additions at e"
    );
    assert!(!adds.contains(&node_id(&y)));

    // The second-order derivatives keep reusing the same producer.
    for (label, t) in [("d2 RoR", &d2_ror), ("d2 FoR", &d2_for)] {
        assert_eq!(
            op_node_ids(&graph_nodes(t), &StdTensorOp::Exp),
            HashSet::from([exp_id]),
            "{label} must reference the single primal exp node"
        );
    }
    // Functional calls never write leaf gradient slots.
    assert!(x.grad().unwrap().is_none());
}

#[test]
fn fan_in_of_a_repeated_operand_is_a_recorded_add_that_differentiates_again() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0)).unwrap();
    let v = ctx.constant_from(scalar(2.0)).unwrap();
    let y = ctx
        .with_eager_session(&mut engine, |s| s.mul(&x, &x))
        .unwrap();

    let base = route_baseline(&ctx);
    let (dy, vy, d2_grad, d2_jvp, d2_of_vjp) = ctx
        .with_eager_session(&mut engine, |s| {
            let dy = s.grad(&y, &x)?;
            let vy = s.vjp(&y, &x, &v)?;
            let d2_grad = s.grad(&dy, &x)?;
            let d2_jvp = s.jvp(&dy, &x, &v)?;
            let d2_of_vjp = s.grad(&vy, &x)?;
            Ok::<_, Error>((dy, vy, d2_grad, d2_jvp, d2_of_vjp))
        })
        .unwrap();
    assert_per_node_route(&ctx, &base, "x*x");

    assert_close(&vals(&dy), &[6.0], "grad(x*x)");
    assert_close(&vals(&vy), &[12.0], "vjp(x*x, v=2)");
    assert_close(&vals(&d2_grad), &[2.0], "grad(grad(x*x))");
    assert_close(&vals(&d2_jvp), &[4.0], "jvp(grad(x*x), v=2)");
    // The seed is independent: d/dx (2 * 2x) = 4.
    assert_close(&vals(&d2_of_vjp), &[4.0], "grad(vjp(x*x, v=2))");

    // The two contributions from x*x meet in exactly one recorded Add whose
    // inputs are the two Mul contributions, each reading the leaf x itself.
    for (label, t) in [("dy", &dy), ("vy", &vy)] {
        let nodes = graph_nodes(t);
        let adds = op_node_ids(&nodes, &StdTensorOp::Add);
        assert_eq!(adds.len(), 1, "{label}: one fan-in Add");
        let root = t.semantic.as_ref().unwrap();
        assert!(
            adds.contains(&root.node_id()),
            "{label}: the fan-in Add is the derivative's producer"
        );
        let x_id = node_id(&x);
        for contribution in root.child_values() {
            let parts = contribution.op_parts().expect("contribution is an op");
            assert_eq!(parts.op, &StdTensorOp::Mul, "{label}: contribution");
            assert!(
                parts.inputs.iter().any(|input| input.node_id() == x_id),
                "{label}: each contribution reads the leaf x"
            );
        }
    }
    assert!(x.grad().unwrap().is_none());
}

#[test]
fn dependencies_on_leaves_other_than_wrt_survive_into_the_derivative() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0)).unwrap();
    let z = ctx.variable_from(scalar(5.0)).unwrap();
    let w = ctx.constant_from(scalar(2.0)).unwrap();

    let base = route_baseline(&ctx);
    let (dx, dxz, dxz_jvp, dxx) = ctx
        .with_eager_session(&mut engine, |s| {
            // p = x*z*z: d/dx = z^2, d/dz (z^2) = 2z.
            let xz = s.mul(&x, &z)?;
            let p = s.mul(&xz, &z)?;
            let dx = s.grad(&p, &x)?;
            let dxz = s.grad(&dx, &z)?;
            let dxz_jvp = s.jvp(&dx, &z, &w)?;
            let dxx = s.grad_optional(&dx, &x)?;
            Ok::<_, Error>((dx, dxz, dxz_jvp, dxx))
        })
        .unwrap();
    assert_per_node_route(&ctx, &base, "x*z*z");

    assert_close(&vals(&dx), &[25.0], "d/dx");
    assert_close(&vals(&dxz), &[10.0], "d/dz d/dx");
    assert_close(&vals(&dxz_jvp), &[20.0], "jvp_z(d/dx, w=2)");
    // dx = z^2 does not depend on x: absent, not zero.
    assert!(dxx.is_none(), "d/dx d/dx is absent");

    // dx reads the leaf z itself, not a detached copy of its value.
    let nodes = graph_nodes(&dx);
    assert!(nodes.contains_key(&node_id(&z)), "dx must depend on leaf z");
    assert!(!nodes.contains_key(&node_id(&x)), "dx must not depend on x");

    // grad(grad(x*z, x), z) = 1 although only x was requested first.
    let one = ctx
        .with_eager_session(&mut engine, |s| {
            let p = s.mul(&x, &z)?;
            let dx = s.grad(&p, &x)?;
            s.grad(&dx, &z)
        })
        .unwrap();
    // The final mixed partial and the derivative it differentiates stay on the
    // per-node route too.
    assert_per_node_route(&ctx, &base, "grad(grad(x*z, x), z)");
    assert_close(&vals(&one), &[1.0], "grad(grad(x*z, x), z)");
    assert!(x.grad().unwrap().is_none());
    assert!(z.grad().unwrap().is_none());
}

#[test]
fn backward_on_a_recorded_derivative_only_accumulates_into_leaf_slots() {
    let ctx = EagerRuntime::new().unwrap();
    let mut engine = CpuEngine::serial();
    let x = ctx.variable_from(scalar(3.0)).unwrap();
    let z = ctx.variable_from(scalar(2.0)).unwrap();

    // f = x^3 * z: df/dx = 3 x^2 z = 54, then backward(df/dx) writes
    // d/dx = 6 x z = 36 and d/dz = 3 x^2 = 27 into the leaf slots.
    let base = route_baseline(&ctx);
    let dx = ctx
        .with_eager_session(&mut engine, |s| {
            let x2 = s.mul(&x, &x)?;
            let x3 = s.mul(&x2, &x)?;
            let f = s.mul(&x3, &z)?;
            s.grad(&f, &x)
        })
        .unwrap();
    assert_per_node_route(&ctx, &base, "recorded df/dx");
    assert_close(&vals(&dx), &[54.0], "df/dx");
    assert!(x.grad().unwrap().is_none(), "grad leaves x's slot empty");
    assert!(z.grad().unwrap().is_none(), "grad leaves z's slot empty");

    ctx.with_eager_session(&mut engine, |s| s.backward(&dx))
        .unwrap();
    assert_per_node_route(&ctx, &base, "first backward(df/dx)");
    let gx = x.grad().unwrap().expect("x accumulated");
    let gz = z.grad().unwrap().expect("z accumulated");
    assert_close(
        gx.as_slice::<f64>().unwrap(),
        &[36.0],
        "x slot after backward(df/dx)",
    );
    assert_close(
        gz.as_slice::<f64>().unwrap(),
        &[27.0],
        "z slot after backward(df/dx)",
    );
    // A second backward accumulates; it does not overwrite.
    ctx.with_eager_session(&mut engine, |s| s.backward(&dx))
        .unwrap();
    assert_per_node_route(&ctx, &base, "second backward(df/dx)");
    let gx = x.grad().unwrap().expect("x accumulated");
    assert_close(
        gx.as_slice::<f64>().unwrap(),
        &[72.0],
        "x slot after two backwards",
    );
}
