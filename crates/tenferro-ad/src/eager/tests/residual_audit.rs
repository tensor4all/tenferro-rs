//! Residual-declaration gate (tenferro-rs#2782): for every core primitive the
//! eager VJP derives, what the derived program reads must equal what the
//! residual mask declares.

use std::collections::BTreeSet;

use tenferro_core_ops::all_primitive_descriptors;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_tensor::DType;

use crate::eager::variants::derive_vjp;
use crate::EagerRuntime;

struct Case {
    kind: &'static str,
    op: StdTensorOp,
    shapes: Vec<Vec<usize>>,
    dtypes: Vec<DType>,
}

fn same(kind: &'static str, op: StdTensorOp, arity: usize, shape: &[usize]) -> Case {
    Case {
        kind,
        op,
        shapes: vec![shape.to_vec(); arity],
        dtypes: vec![DType::F64; arity],
    }
}

fn cases() -> Vec<Case> {
    let v = [3usize];
    let m = [3usize, 3];
    let unary = [
        ("neg", StdTensorOp::Neg),
        ("conj", StdTensorOp::Conj),
        ("abs", StdTensorOp::Abs),
        ("sign", StdTensorOp::Sign),
        ("exp", StdTensorOp::Exp),
        ("log", StdTensorOp::Log),
        ("sin", StdTensorOp::Sin),
        ("cos", StdTensorOp::Cos),
        ("tanh", StdTensorOp::Tanh),
        ("sqrt", StdTensorOp::Sqrt),
        ("rsqrt", StdTensorOp::Rsqrt),
        ("expm1", StdTensorOp::Expm1),
        ("log1p", StdTensorOp::Log1p),
        ("erf", StdTensorOp::Erf),
    ];
    let binary = [
        ("add", StdTensorOp::Add),
        ("sub", StdTensorOp::Sub),
        ("mul", StdTensorOp::Mul),
        ("div", StdTensorOp::Div),
        ("rem", StdTensorOp::Rem),
        ("maximum", StdTensorOp::Maximum),
        ("minimum", StdTensorOp::Minimum),
        ("pow", StdTensorOp::Pow),
    ];
    let mut cases = Vec::new();
    for (kind, op) in unary {
        cases.push(same(kind, op, 1, &v));
    }
    for (kind, op) in binary {
        cases.push(same(kind, op, 2, &v));
    }
    cases.push(same("clamp", StdTensorOp::Clamp, 3, &v));
    cases.push(Case {
        kind: "select",
        op: StdTensorOp::Select,
        shapes: vec![v.to_vec(); 3],
        dtypes: vec![DType::Bool, DType::F64, DType::F64],
    });
    for (kind, op) in [
        ("reduce_sum", StdTensorOp::ReduceSum { axes: vec![0] }),
        (
            "reduce_sum_squares",
            StdTensorOp::ReduceSumSquares { axes: vec![0] },
        ),
        ("reduce_prod", StdTensorOp::ReduceProd { axes: vec![0] }),
        ("reduce_max", StdTensorOp::ReduceMax { axes: vec![0] }),
        ("reduce_min", StdTensorOp::ReduceMin { axes: vec![0] }),
        ("transpose", StdTensorOp::Transpose { perm: vec![1, 0] }),
        (
            "reshape",
            StdTensorOp::Reshape {
                to_shape: vec![DimExpr::Const(9)],
            },
        ),
        (
            "broadcast_in_dim",
            StdTensorOp::BroadcastInDim {
                shape: vec![DimExpr::Const(3), DimExpr::Const(3)],
                dims: vec![0],
            },
        ),
        (
            "extract_diag",
            StdTensorOp::ExtractDiag {
                axis_a: 0,
                axis_b: 1,
            },
        ),
        ("tril", StdTensorOp::Tril { k: 0 }),
        ("triu", StdTensorOp::Triu { k: 0 }),
        ("reverse", StdTensorOp::Reverse { axes: vec![0] }),
    ] {
        let shape: &[usize] = match kind {
            "reduce_sum" | "reduce_sum_squares" | "reduce_prod" | "reduce_max" | "reduce_min"
            | "broadcast_in_dim" | "reverse" => &v,
            _ => &m,
        };
        cases.push(same(kind, op, 1, shape));
    }
    cases.push(same(
        "embed_diag",
        StdTensorOp::EmbedDiag {
            axis_a: 0,
            axis_b: 1,
        },
        1,
        &v,
    ));
    cases
}

/// Primitives the sweep does not construct. Each is exercised, and its
/// declaration enforced, by the `debug_assert!` in `derive_fragment_inner` while
/// the eager integration tests run; see `eager::tests::variants`.
const NOT_SWEPT: &[&str] = &[
    "dot_general",
    "convert",
    "constant",
    "compare",
    "gather",
    "gather_dynamic_slice_sizes",
    "scatter",
    "slice",
    "dynamic_slice",
    "dynamic_update_slice",
    "pad",
    "concatenate",
    "shape_of",
    "dynamic_truncate",
    "pad_to_match",
];

/// Audit every activity pattern of one case. Returns the union of
/// under-declarations and the leaks common to all patterns (a value one
/// activity pattern does not read, like `Mul`'s unused factor of an inactive
/// operand, is not a leak of the rule).
fn audit_case(ctx: &EagerRuntime, case: &Case) -> crate::eager::residual_audit::ResidualAudit {
    let sigs: Vec<(DType, u8)> = case
        .dtypes
        .iter()
        .zip(&case.shapes)
        .map(|(&d, s)| (d, s.len() as u8))
        .collect();
    let shapes: Option<Box<[Box<[usize]>]>> =
        Some(case.shapes.iter().map(|s| s.clone().into()).collect());
    let n = sigs.len();
    let mut total = crate::eager::residual_audit::ResidualAudit::default();
    let mut unread_in: Option<BTreeSet<usize>> = None;
    let mut unread_out: Option<BTreeSet<usize>> = None;
    for active in 1u64..(1 << n) {
        let saved: Vec<usize> = {
            let mask = crate::eager::residuals::residual_mask_for_test(ctx, &case.op);
            (0..1).filter(|&o| mask.declares_output(o)).collect()
        };
        let (_, _, audit) = derive_vjp(ctx, &case.op, &sigs, &shapes, active, 1, &saved)
            .unwrap_or_else(|e| panic!("{}: derivation failed: {e}", case.kind));
        total.undeclared_inputs.extend(&audit.undeclared_inputs);
        total.undeclared_outputs.extend(&audit.undeclared_outputs);
        let ui: BTreeSet<usize> = audit.unread_inputs.iter().copied().collect();
        let uo: BTreeSet<usize> = audit.unread_outputs.iter().copied().collect();
        unread_in = Some(match unread_in {
            None => ui,
            Some(p) => &p & &ui,
        });
        unread_out = Some(match unread_out {
            None => uo,
            Some(p) => &p & &uo,
        });
    }
    total.undeclared_inputs.sort_unstable();
    total.undeclared_inputs.dedup();
    total.undeclared_outputs.sort_unstable();
    total.undeclared_outputs.dedup();
    total.unread_inputs = unread_in.unwrap_or_default().into_iter().collect();
    total.unread_outputs = unread_out.unwrap_or_default().into_iter().collect();
    total
}

/// Every swept primitive declares what its VJP reads.
#[test]
fn no_core_vjp_reads_an_undeclared_primal() {
    let ctx = EagerRuntime::new().unwrap();
    let mut failures = Vec::new();
    for case in cases() {
        let audit = audit_case(&ctx, &case);
        if !audit.is_sound() {
            failures.push(format!("{}: {audit:?}", case.kind));
        }
    }
    assert!(
        failures.is_empty(),
        "under-declared residuals:\n{}",
        failures.join("\n")
    );
}

/// Nothing declared is kept for nothing (a declared-but-unread residual).
#[test]
fn no_core_residual_is_declared_but_never_read() {
    let ctx = EagerRuntime::new().unwrap();
    let mut leaks = Vec::new();
    for case in cases() {
        let audit = audit_case(&ctx, &case);
        if !audit.unread_inputs.is_empty() || !audit.unread_outputs.is_empty() {
            leaks.push(format!("{}: {audit:?}", case.kind));
        }
    }
    assert!(
        leaks.is_empty(),
        "declared but unread residuals:\n{}",
        leaks.join("\n")
    );
}

/// A new primitive must be added to the sweep or named in `NOT_SWEPT`.
#[test]
fn every_primitive_is_swept_or_named() {
    let swept: BTreeSet<&str> = cases().iter().map(|c| c.kind).collect();
    let named: BTreeSet<&str> = NOT_SWEPT.iter().copied().collect();
    let missing: Vec<&str> = all_primitive_descriptors()
        .iter()
        .map(|d| d.name)
        .filter(|name| !swept.contains(name) && !named.contains(name))
        .collect();
    assert!(
        missing.is_empty(),
        "primitives neither swept nor in NOT_SWEPT: {missing:?}"
    );
}

// -- end to end: the per-node path runs with the intermediate handle dropped --

use crate::{EagerSession, Tensor};
use tenferro_cpu::CpuEngine;

fn leaf(ctx: &std::sync::Arc<EagerRuntime>, values: &[f64]) -> crate::EagerTensor {
    ctx.variable_from(Tensor::from_vec_col_major(vec![values.len()], values.to_vec()).unwrap())
        .unwrap()
}

fn grad(x: &crate::EagerTensor) -> Vec<f64> {
    x.grad()
        .unwrap()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec()
}

/// Run `f(a + b)` with the `a + b` handle dropped before backward, once through
/// `backward` (per-node fragments) and once through the functional `grad` (the
/// whole-journal replay). Returns both gradients of `a` and the replay count
/// `backward` itself caused.
fn drop_intermediate(
    values: (&[f64], &[f64]),
    f: impl Fn(&mut EagerSession<'_>, &crate::EagerTensor) -> crate::Result<crate::EagerTensor>,
) -> (Vec<f64>, Vec<f64>, usize) {
    let ctx = EagerRuntime::new().unwrap();
    let a = leaf(&ctx, values.0);
    let b = leaf(&ctx, values.1);
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let z = s.add(&a, &b)?; // dropped when this closure returns
            let y = f(s, &z)?;
            s.reduce_sum(&y, None)
        })
        .unwrap();
    let want = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| s.grad(&loss, &a))
        .unwrap()
        .value()
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec();
    let replays = ctx.semantic_replay_count();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    (grad(&a), want, ctx.semantic_replay_count() - replays)
}

fn assert_close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-12 * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

/// `rem` reads both operands; before #2782 it declared none, so with the
/// `x + y` handle dropped the per-node path gave up and replayed the journal.
#[test]
fn rem_backward_runs_per_node_with_the_intermediate_dropped() {
    let ctx = EagerRuntime::new().unwrap();
    let x = leaf(&ctx, &[3.0, -4.0, 2.3]);
    let y = leaf(&ctx, &[4.5, -3.5, 3.0]);
    let w = leaf(&ctx, &[2.0, 2.0, 1.5]);
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let z = s.add(&x, &y)?; // 7.5, -7.5, 5.3
            let r = s.rem(&z, &w)?;
            s.reduce_sum(&r, None)
        })
        .unwrap();
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| s.backward(&loss))
        .unwrap();
    assert_eq!(ctx.semantic_replay_count(), 0, "no whole-journal replay");
    assert_close(&grad(&x), &[1.0, 1.0, 1.0]);
    assert_close(&grad(&y), &[1.0, 1.0, 1.0]);
    // d/dw = -trunc(z / w) = -3, +3, -3
    assert_close(&grad(&w), &[-3.0, 3.0, -3.0]);
}

/// The rules whose VJP used to recompute their primal output now read the saved
/// one; the gradient is unchanged and no replay happens.
#[test]
fn output_reading_rules_match_the_whole_journal_gradient_without_replay() {
    let a = [0.4, 1.3, 2.2];
    let b = [0.9, 0.3, 0.7];
    type F = fn(&mut EagerSession<'_>, &crate::EagerTensor) -> crate::Result<crate::EagerTensor>;
    let cases: [(&str, F); 7] = [
        ("sqrt", |s, z| s.sqrt(z)),
        ("rsqrt", |s, z| s.rsqrt(z)),
        ("reduce_prod", |s, z| s.reduce_prod(z, None)),
        ("reduce_max", |s, z| s.reduce_max(z, None)),
        ("reduce_min", |s, z| s.reduce_min(z, None)),
        ("pow", |s, z| s.pow(z, z)),
        ("maximum", |s, z| {
            let shifted = s.exp(z)?;
            s.maximum(z, &shifted)
        }),
    ];
    for (name, f) in cases {
        let (got, want, replays) = drop_intermediate((&a, &b), f);
        assert_eq!(replays, 0, "{name}: backward fell back to the journal");
        assert_close(&got, &want);
    }
}

/// Each recorded operation node carries the concrete dtype and shape of its
/// outputs, taken from the executed result at record time, so a rule can read
/// the metadata of any value without replaying the journal (tenferro-rs#2782,
/// recorded by #2814).
#[test]
fn recorded_nodes_carry_the_concrete_output_meta() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3, 2], vec![0.1_f64; 6]).unwrap())
        .unwrap();
    let w = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2, 4], vec![0.2_f64; 8]).unwrap())
        .unwrap();
    let (h, e, r) = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let h = s.matmul(&x, &w)?;
            let e = s.exp(&h)?;
            let r = s.reduce_sum(&e, Some(&[0]))?;
            crate::Result::Ok((h, e, r))
        })
        .unwrap();
    for t in [&h, &e, &r] {
        let parts = t.semantic.as_ref().unwrap().op_parts().unwrap();
        let meta = parts.meta.expect("meta recorded at trace time");
        assert_eq!(meta.len(), parts.outputs as usize);
        assert_eq!(meta[0].dtype, t.dtype());
        assert_eq!(&*meta[0].shape, t.shape());
    }
}
