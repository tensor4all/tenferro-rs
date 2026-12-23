//! Residual-declaration gate (tenferro-rs#2782): for every core primitive the
//! eager VJP derives, what the derived program reads must equal what the
//! residual mask declares.

use std::any::Any;
use std::collections::BTreeSet;
use std::hash::Hasher;
use std::sync::Arc;

use computegraph::GraphOperation;
use tenferro_core_ops::all_primitive_descriptors;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_runtime::extension::{
    ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionShapeContext,
};
use tenferro_runtime::program::{
    CoreSemanticOp, ProgramInputSpec, SemanticOpRef, SemanticProgramBuilder,
};
use tenferro_tensor::DType;

use crate::eager::residual_audit::ResidualAudit;
use crate::eager::variants::{derive_jvp, derive_vjp};
use crate::extension::ExtensionOp;
use crate::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRuleSet,
    SemanticLinearTransposeRequest, SemanticLinearTransposeRule, SemanticPrimalVjpRequest,
    SemanticPrimalVjpRule,
};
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
        ("erfc", StdTensorOp::Erfc),
        ("sigmoid", StdTensorOp::Sigmoid),
        ("silu", StdTensorOp::Silu),
        ("softplus", StdTensorOp::Softplus),
        ("gelu", StdTensorOp::Gelu),
        ("gelu_tanh", StdTensorOp::GeluTanh),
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
        ("xlogy", StdTensorOp::Xlogy),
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
        (
            "softmax",
            StdTensorOp::Softmax {
                axis: 0,
                log: false,
                masked: false,
            },
        ),
        (
            "softmax",
            StdTensorOp::Softmax {
                axis: 0,
                log: true,
                masked: false,
            },
        ),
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
    for log in [false, true] {
        cases.push(Case {
            kind: "softmax",
            op: StdTensorOp::Softmax {
                axis: 0,
                log,
                masked: true,
            },
            shapes: vec![m.to_vec(), v.to_vec()],
            dtypes: vec![DType::F64, DType::Bool],
        });
        for masked in [false, true] {
            let mut shapes = vec![m.to_vec(); 2];
            let mut dtypes = vec![DType::F64; 2];
            if masked {
                shapes.push(v.to_vec());
                dtypes.push(DType::Bool);
            }
            cases.push(Case {
                kind: "softmax_vjp",
                op: StdTensorOp::SoftmaxVjp {
                    axis: 0,
                    log,
                    masked,
                },
                shapes,
                dtypes,
            });
        }
    }
    for center in [false, true] {
        for (weight, bias) in [(false, false), (true, false), (false, true), (true, true)] {
            let params = usize::from(weight) + usize::from(bias);
            let mut shapes = vec![m.to_vec()];
            shapes.extend(vec![v.to_vec(); params]);
            cases.push(Case {
                kind: "norm_row",
                dtypes: vec![DType::F64; shapes.len()],
                shapes,
                op: StdTensorOp::NormRow {
                    axis: 0,
                    eps: 1e-5,
                    center,
                    weight,
                    bias,
                },
            });
            // `x, dy[, mean], inv`, and the weight of the input VJP.
            let mut shapes = vec![m.to_vec(); 2];
            shapes.extend(vec![v.to_vec(); 1 + usize::from(center)]);
            if weight || bias {
                cases.push(Case {
                    kind: "norm_row_vjp_params",
                    dtypes: vec![DType::F64; shapes.len()],
                    shapes: shapes.clone(),
                    op: StdTensorOp::NormRowVjpParams {
                        axis: 0,
                        center,
                        weight,
                        bias,
                    },
                });
            }
            if !bias {
                shapes.extend(weight.then(|| v.to_vec()));
                cases.push(Case {
                    kind: "norm_row_vjp_input",
                    dtypes: vec![DType::F64; shapes.len()],
                    shapes,
                    op: StdTensorOp::NormRowVjpInput {
                        axis: 0,
                        center,
                        weight,
                    },
                });
            }
        }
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
    // Random operations are non-differentiable and have no AD rule to sweep
    // (#2714); their residual spec is empty and checked by the internal-ops
    // residual-mask test.
    "rng_split",
    "rng_fold_in",
    "rng_uniform",
    "rng_normal",
    "rng_integer",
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
    let outputs = case.op.output_count();
    let saved: Vec<usize> = {
        let mask = crate::eager::residuals::residual_mask_for_test(ctx, &case.op);
        (0..outputs).filter(|&o| mask.declares_output(o)).collect()
    };
    let patterns = (1u64..(1 << n)).flat_map(|inputs| {
        (1u64..(1 << outputs)).map(move |active_outputs| (inputs, active_outputs))
    });
    for (active, active_outputs) in patterns {
        let (_, _, audit) = derive_vjp(
            ctx,
            &case.op,
            &sigs,
            &shapes,
            active,
            active_outputs,
            &saved,
        )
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

/// Audit every activity pattern of one case in forward mode. The shared mask
/// need not be minimal for the JVP; only an undeclared read is a failure.
fn audit_jvp_case(ctx: &EagerRuntime, case: &Case) -> crate::eager::residual_audit::ResidualAudit {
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
    for active in 1u64..(1 << n) {
        let (_, _, audit) = derive_jvp(ctx, &case.op, &sigs, &shapes, active, u64::MAX)
            .unwrap_or_else(|e| panic!("{}: JVP derivation failed: {e}", case.kind));
        total.undeclared_inputs.extend(&audit.undeclared_inputs);
        total.undeclared_outputs.extend(&audit.undeclared_outputs);
    }
    total.undeclared_inputs.sort_unstable();
    total.undeclared_inputs.dedup();
    total.undeclared_outputs.sort_unstable();
    total.undeclared_outputs.dedup();
    total
}

/// Every swept primitive's JVP reads only declared primals (or recomputes
/// only what the shared mask declares).
#[test]
fn no_core_jvp_reads_an_undeclared_primal() {
    let ctx = EagerRuntime::new().unwrap();
    let mut failures = Vec::new();
    for case in cases() {
        let audit = audit_jvp_case(&ctx, &case);
        if !audit.is_sound() {
            failures.push(format!("{}: {audit:?}", case.kind));
        }
    }
    assert!(
        failures.is_empty(),
        "under-declared forward residuals:\n{}",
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
    inner: impl Fn(
        &mut EagerSession<'_>,
        &crate::EagerTensor,
        &crate::EagerTensor,
    ) -> crate::Result<crate::EagerTensor>,
    f: impl Fn(&mut EagerSession<'_>, &crate::EagerTensor) -> crate::Result<crate::EagerTensor>,
) -> (Vec<f64>, Vec<f64>, usize) {
    let ctx = EagerRuntime::new().unwrap();
    let a = leaf(&ctx, values.0);
    let b = leaf(&ctx, values.1);
    let loss = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let z = inner(s, &a, &b)?; // dropped when this closure returns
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
        let (got, want, replays) = drop_intermediate((&a, &b), |s, x, y| s.add(x, y), f);
        assert_eq!(replays, 0, "{name}: backward fell back to the journal");
        assert_close(&got, &want);
    }
}

/// Forward mode drops the same intermediate: `exp(x + y)` and `tanh(x * y)`
/// stay per-node, use the computed primal output instead of emitting the
/// transcendental a second time, and replay nothing.
#[test]
fn exp_and_tanh_jvp_use_the_primal_output_with_the_intermediate_dropped() {
    let a_values = [0.3_f64, -0.4];
    let b_values = [0.7_f64, 0.2];
    for tanh in [false, true] {
        let ctx = EagerRuntime::new().unwrap();
        let a = leaf(&ctx, &a_values);
        let b = leaf(&ctx, &b_values);
        let tangent = ctx
            .constant_from(
                Tensor::from_vec_col_major(vec![a_values.len()], vec![1.0_f64; a_values.len()])
                    .unwrap(),
            )
            .unwrap();
        let loss = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let z = if tanh { s.mul(&a, &b)? } else { s.add(&a, &b)? };
                let y = if tanh { s.tanh(&z)? } else { s.exp(&z)? };
                let loss = s.reduce_sum(&y, None)?;
                drop(z);
                drop(y);
                crate::Result::Ok(loss)
            })
            .unwrap();
        let replays = ctx.semantic_replay_count();
        let _guard = ctx.no_grad();
        let dy = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| s.jvp(&loss, &a, &tangent))
            .unwrap();
        let got = dy.value().unwrap().as_slice::<f64>().unwrap();
        let want: f64 = a_values
            .iter()
            .zip(b_values)
            .map(|(&a, b)| {
                if tanh {
                    let tanh = (a * b).tanh();
                    (1.0 - tanh * tanh) * b
                } else {
                    (a + b).exp()
                }
            })
            .sum();
        assert!(
            (got[0] - want).abs() <= 1e-12 * want.abs().max(1.0),
            "tanh={tanh}: {got:?} vs {want}"
        );
        assert_eq!(
            ctx.semantic_replay_count(),
            replays,
            "tanh={tanh}: no whole-journal replay"
        );
    }
}

/// Forward mode of the output-reading unary rules keeps exactly the imported
/// primal operation; before #2782 it emitted a second exp/tanh/sqrt/rsqrt for
/// the coefficient.
#[test]
fn analytic_unary_jvp_does_not_emit_a_second_primal_operation() {
    let ctx = EagerRuntime::new().unwrap();
    let sigs = [(DType::F64, 1)];
    let shapes: Option<Box<[Box<[usize]>]>> = Some(vec![vec![3usize].into()].into());
    for (op, want) in [
        (StdTensorOp::Exp, CoreSemanticOp::Exp),
        (StdTensorOp::Tanh, CoreSemanticOp::Tanh),
        (StdTensorOp::Sqrt, CoreSemanticOp::Sqrt),
        (StdTensorOp::Rsqrt, CoreSemanticOp::Rsqrt),
    ] {
        let (derivative, _, audit) = derive_jvp(&ctx, &op, &sigs, &shapes, 1, 1)
            .unwrap_or_else(|e| panic!("{op:?}: JVP derivation failed: {e}"));
        assert!(audit.is_sound(), "{op:?}: {audit:?}");
        let emitted = derivative
            .frozen()
            .program
            .operations()
            .filter(
                |operation| matches!(operation.op(), SemanticOpRef::Core(core) if *core == want),
            )
            .count();
        assert_eq!(emitted, 1, "{op:?}: emitted {emitted} primal operations");
    }
}

const SPECIAL_FAMILY: &str = "tenferro-tests.special.v1";

/// One payload of a single extension family, like `tenferro-special`'s
/// `Lgamma`/`Digamma` pair: same family id, different operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecialOp {
    Lgamma,
    Digamma,
}

impl ExtensionOp for SpecialOp {
    fn family_id(&self) -> &'static str {
        SPECIAL_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(match self {
            Self::Lgamma => 0,
            Self::Digamma => 1,
        });
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>() == Some(self)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<tenferro_ops::SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

#[derive(Debug)]
struct SpecialVjpRule;

impl SemanticPrimalVjpRule for SpecialVjpRule {
    fn family_id(&self) -> &'static str {
        SPECIAL_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = request
            .op()
            .as_any()
            .downcast_ref::<SpecialOp>()
            .copied()
            .ok_or_else(|| SemanticAdError::Unsupported {
                family_id: SPECIAL_FAMILY,
                role: SemanticAdRuleRole::PrimalVjp,
                message: "unexpected special payload".into(),
            })?;
        if op != SpecialOp::Lgamma {
            return Err(SemanticAdError::Unsupported {
                family_id: SPECIAL_FAMILY,
                role: SemanticAdRuleRole::PrimalVjp,
                message: "test rule only differentiates Lgamma".into(),
            });
        }
        if !request.active_inputs()[0] {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        }
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        };
        let x = request.primal_input_value(0)?;
        let gradient = builder.add_extension(Arc::new(SpecialOp::Digamma), &[x])?[0];
        let dx = builder.add_op(CoreSemanticOp::Mul, &[cotangent, gradient])?[0];
        Ok(vec![AdValue::Value(dx)].into_boxed_slice())
    }
}

/// `Digamma(x)` is not a recomputed `Lgamma(x)`: the audit matches extension
/// operations by payload, not only by family id. The `Lgamma` VJP emits
/// `Digamma(x) * cotangent` over the declared input, so its audit is sound and
/// leaves nothing undeclared or unread.
#[test]
fn extension_payload_identity_distinguishes_lgamma_from_digamma() {
    let rules = SemanticExtensionRuleSet::new()
        .with_primal_vjp(Arc::new(SpecialVjpRule))
        .unwrap();
    let ad = crate::AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();
    let sigs = [(DType::F64, 1)];
    let shapes: Option<Box<[Box<[usize]>]>> = Some(vec![vec![3usize].into()].into());
    let op = StdTensorOp::Extension(Arc::new(SpecialOp::Lgamma));
    let (derivative, _, audit) = derive_vjp(&ctx, &op, &sigs, &shapes, 1, 1, &[])
        .unwrap_or_else(|e| panic!("Lgamma VJP derivation failed: {e}"));
    assert_eq!(
        audit,
        ResidualAudit::default(),
        "Lgamma VJP audit: {audit:?}"
    );
    let emitted_digamma = derivative.frozen().program.operations().any(|operation| {
        matches!(
            operation.op(),
            SemanticOpRef::Extension(op)
                if op.as_any().downcast_ref::<SpecialOp>() == Some(&SpecialOp::Digamma)
        )
    });
    assert!(emitted_digamma, "the Lgamma VJP must emit Digamma");
}

const MASKED_FAMILY: &str = "tenferro-tests.masked-output.v1";

/// Two payloads of one family where only `ReemitsOutput` reads primal output 0
/// as a residual, like `tenferro-special`'s I0e/I1e family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskedOp {
    ReemitsOutput,
    InputOnly,
}

impl ExtensionOp for MaskedOp {
    fn family_id(&self) -> &'static str {
        MASKED_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(match self {
            Self::ReemitsOutput => 0,
            Self::InputOnly => 1,
        });
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>() == Some(self)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(*self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<tenferro_ops::SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }
}

#[derive(Debug)]
struct MaskedVjpRule;

impl SemanticPrimalVjpRule for MaskedVjpRule {
    fn family_id(&self) -> &'static str {
        MASKED_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn residual_mask_for_op(&self, op: &dyn ExtensionOp) -> ResidualSpec {
        match op.as_any().downcast_ref::<MaskedOp>() {
            Some(MaskedOp::ReemitsOutput) => ResidualSpec::output(0),
            _ => self.residual_mask(),
        }
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = request
            .op()
            .as_any()
            .downcast_ref::<MaskedOp>()
            .copied()
            .ok_or_else(|| SemanticAdError::Unsupported {
                family_id: MASKED_FAMILY,
                role: SemanticAdRuleRole::PrimalVjp,
                message: "unexpected masked payload".into(),
            })?;
        let expected_mask = match op {
            MaskedOp::ReemitsOutput => ResidualSpec::output(0),
            MaskedOp::InputOnly => ResidualSpec::input(0),
        };
        assert_eq!(request.residual_mask(), expected_mask, "{op:?}");
        if !request.active_inputs()[0] {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        }
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        };
        let primal = match op {
            MaskedOp::ReemitsOutput => request.primal_output_value(0)?,
            MaskedOp::InputOnly => request.primal_input_value(0)?,
        };
        let dx = builder.add_op(CoreSemanticOp::Mul, &[primal, cotangent])?[0];
        Ok(vec![AdValue::Value(dx)].into_boxed_slice())
    }
}

#[derive(Debug)]
struct MaskedTransposeRule;

impl SemanticLinearTransposeRule for MaskedTransposeRule {
    fn family_id(&self) -> &'static str {
        MASKED_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn residual_mask_for_op(&self, op: &dyn ExtensionOp) -> ResidualSpec {
        match op.as_any().downcast_ref::<MaskedOp>() {
            Some(MaskedOp::ReemitsOutput) => ResidualSpec::output(0),
            _ => self.residual_mask(),
        }
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = request
            .op()
            .as_any()
            .downcast_ref::<MaskedOp>()
            .copied()
            .ok_or_else(|| SemanticAdError::Unsupported {
                family_id: MASKED_FAMILY,
                role: SemanticAdRuleRole::LinearTranspose,
                message: "unexpected masked payload".into(),
            })?;
        let expected_mask = match op {
            MaskedOp::ReemitsOutput => ResidualSpec::output(0),
            MaskedOp::InputOnly => ResidualSpec::input(0),
        };
        assert_eq!(request.residual_mask(), expected_mask, "{op:?}");
        if !request.active_inputs()[0] {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        }
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        };
        let primal = match op {
            MaskedOp::ReemitsOutput => request.primal_output_value(0)?,
            MaskedOp::InputOnly => request.primal_input_value(0)?,
        };
        let dx = builder.add_op(CoreSemanticOp::Mul, &[primal, cotangent])?[0];
        Ok(vec![AdValue::Value(dx)].into_boxed_slice())
    }
}

/// Linear-transpose dispatch also passes the payload-specific mask into the
/// request for each payload of the family.
#[test]
fn extension_residual_mask_for_op_applies_to_linear_transpose_dispatch() {
    for (payload, declares_output) in [
        (MaskedOp::ReemitsOutput, true),
        (MaskedOp::InputOnly, false),
    ] {
        let mut source = SemanticProgramBuilder::new();
        let source_input = source
            .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
            .unwrap();
        let source_output = source
            .add_extension(Arc::new(payload), &[source_input])
            .unwrap()[0];
        let source = source.finish(&[source_output]).unwrap();
        let operation = source.program.operations().next().unwrap();

        let mut builder = SemanticProgramBuilder::new();
        let primal_input = builder
            .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
            .unwrap();
        let primal_output = builder
            .add_op(CoreSemanticOp::Neg, &[primal_input])
            .unwrap()[0];
        let cotangent = builder
            .add_op(CoreSemanticOp::Neg, &[primal_output])
            .unwrap()[0];
        let rules = SemanticExtensionRuleSet::new()
            .with_linear_transpose(Arc::new(MaskedTransposeRule))
            .unwrap();
        let transposed = rules
            .linear_transpose_operation(
                operation,
                &[primal_input],
                &[primal_output],
                &[AdValue::Value(cotangent)],
                &[true],
                &[],
                &mut builder,
            )
            .unwrap_or_else(|e| panic!("{payload:?} linear transpose failed: {e}"));
        assert_eq!(transposed.len(), 1);
        assert_eq!(
            MaskedTransposeRule
                .residual_mask_for_op(&payload)
                .declares_output(0),
            declares_output,
            "{payload:?}"
        );
    }
}

/// A payload-aware rule declares output 0 only for the payload that reads it,
/// without widening the family mask; rules that keep the old family-wide
/// declaration are unchanged.
#[test]
fn extension_residual_mask_can_depend_on_the_op_payload() {
    let rules = SemanticExtensionRuleSet::new()
        .with_primal_vjp(Arc::new(MaskedVjpRule))
        .unwrap();
    let ad = crate::AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();
    let sigs = [(DType::F64, 1)];
    let shapes: Option<Box<[Box<[usize]>]>> = Some(vec![vec![3usize].into()].into());

    for (payload, declares_input, declares_output) in [
        (MaskedOp::ReemitsOutput, false, true),
        (MaskedOp::InputOnly, true, false),
    ] {
        let op = StdTensorOp::Extension(Arc::new(payload));
        let mask = crate::eager::residuals::residual_mask_for_test(&ctx, &op);
        assert_eq!(mask.declares_input(0), declares_input, "{payload:?}");
        assert_eq!(mask.declares_output(0), declares_output, "{payload:?}");
        let saved_outputs: Vec<usize> = (0..1).filter(|&o| mask.declares_output(o)).collect();
        let (_, _, audit) = derive_vjp(&ctx, &op, &sigs, &shapes, 1, 1, &saved_outputs)
            .unwrap_or_else(|e| panic!("{payload:?} VJP derivation failed: {e}"));
        assert_eq!(audit, ResidualAudit::default(), "{payload:?}: {audit:?}");
    }

    // Recording saves output 0 for `ReemitsOutput` only.
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap())
        .unwrap();
    let y = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.exp(&x))
        .unwrap();
    for (payload, saves_output) in [
        (MaskedOp::ReemitsOutput, true),
        (MaskedOp::InputOnly, false),
    ] {
        let op = StdTensorOp::Extension(Arc::new(payload));
        let x_sem = x.semantic.clone().unwrap();
        let sem = crate::eager::semantic::SemanticValue::op(
            op.clone(),
            vec![x_sem.clone()].into_boxed_slice(),
            1,
        );
        let inputs = [(&x_sem, x.retained_record())];
        let outputs = [y.retained_record().clone()];
        crate::eager::residuals::save_recorded_node_residuals(
            &ctx,
            &op,
            sem.node_arc(),
            &inputs,
            &outputs,
        )
        .unwrap();
        let crate::eager::semantic::SemanticNode::Op { saved, .. } = sem.node_arc().as_ref() else {
            panic!("recorded node must be an op");
        };
        let saved = saved.get().expect("residuals initialized");
        if saves_output {
            assert_eq!(saved.as_slice().len(), 1, "{payload:?}");
            assert!(matches!(
                saved.as_slice()[0].target,
                crate::eager::semantic::SavedTarget::Output(0)
            ));
        } else {
            assert!(saved.as_slice().is_empty(), "{payload:?}");
        }
    }

    // A rule that only implements the family-wide method keeps its old mask
    // for every payload.
    let legacy_rules = SemanticExtensionRuleSet::new()
        .with_primal_vjp(Arc::new(SpecialVjpRule))
        .unwrap();
    let legacy_ad = crate::AdContext::builder()
        .with_semantic_extension_rules(legacy_rules)
        .unwrap()
        .build()
        .unwrap();
    let legacy_ctx = EagerRuntime::with_ad_context(&legacy_ad).unwrap();
    for payload in [SpecialOp::Lgamma, SpecialOp::Digamma] {
        let op = StdTensorOp::Extension(Arc::new(payload));
        assert_eq!(
            crate::eager::residuals::residual_mask_for_test(&legacy_ctx, &op),
            ResidualSpec::input(0),
            "{payload:?}"
        );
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
