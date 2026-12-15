//! The five activations as single semantic ops (#3138 Step 2): the trace records one
//! node per activation, and the direct API, the eager session (untracked and tracked)
//! and traced programs all reach the one CPU activation kernel and agree bit for bit.

use std::sync::{Arc, OnceLock};

use crate::support::{cpu_runtime, RunTraced};
use tenferro_ad::{EagerRuntime, EagerSession, EagerTensor, TracedTensorAdExt};
use tenferro_cpu::cpu_activation_kernel_count;
use tenferro_runtime::program::{CoreSemanticOp, SemanticOpRef};
use tenferro_runtime::{CoreOps, DType, Runtime, Tensor, TraceContext, TracedTensor};

fn ctx() -> Arc<EagerRuntime> {
    static CTX: OnceLock<Arc<EagerRuntime>> = OnceLock::new();
    CTX.get_or_init(|| EagerRuntime::new().unwrap()).clone()
}

fn runtime() -> &'static Runtime {
    static RUNTIME: OnceLock<Runtime> = OnceLock::new();
    RUNTIME.get_or_init(cpu_runtime)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Act {
    Sigmoid,
    Silu,
    Softplus,
    Gelu,
    GeluTanh,
}

const ACTS: [Act; 5] = [
    Act::Sigmoid,
    Act::Silu,
    Act::Softplus,
    Act::Gelu,
    Act::GeluTanh,
];

fn core_op(act: Act) -> CoreSemanticOp {
    match act {
        Act::Sigmoid => CoreSemanticOp::Sigmoid,
        Act::Silu => CoreSemanticOp::Silu,
        Act::Softplus => CoreSemanticOp::Softplus,
        Act::Gelu => CoreSemanticOp::Gelu,
        Act::GeluTanh => CoreSemanticOp::GeluTanh,
    }
}

fn traced_act(act: Act, x: &TracedTensor) -> TracedTensor {
    match act {
        Act::Sigmoid => x.sigmoid(),
        Act::Silu => x.silu(),
        Act::Softplus => x.softplus(),
        Act::Gelu => x.gelu(),
        Act::GeluTanh => x.gelu_tanh(),
    }
    .unwrap()
}

fn eager_act(
    s: &mut EagerSession<'_>,
    act: Act,
    x: &EagerTensor,
) -> tenferro_ad::Result<EagerTensor> {
    match act {
        Act::Sigmoid => s.sigmoid(x),
        Act::Silu => s.silu(x),
        Act::Softplus => s.softplus(x),
        Act::Gelu => s.gelu(x),
        Act::GeluTanh => s.gelu_tanh(x),
    }
}

fn direct_act(act: Act, x: &Tensor) -> Tensor {
    let mut engine = tenferro_cpu::CpuEngine::serial();
    match act {
        Act::Sigmoid => x.sigmoid(&mut engine),
        Act::Silu => x.silu(&mut engine),
        Act::Softplus => x.softplus(&mut engine),
        Act::Gelu => x.gelu(&mut engine),
        Act::GeluTanh => x.gelu_tanh(&mut engine),
    }
    .unwrap()
}

fn input(dtype: DType) -> Tensor {
    let points: Vec<f64> = (0..67).map(|i| f64::from(i) * 0.37 - 12.0).collect();
    match dtype {
        DType::F32 => Tensor::from_vec_col_major(
            vec![points.len()],
            points.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        )
        .unwrap(),
        _ => Tensor::from_vec_col_major(vec![points.len()], points).unwrap(),
    }
}

/// Run `f` and return its value with the number of CPU activation-kernel entries it made.
fn counted<R>(f: impl FnOnce() -> R) -> (R, u64) {
    let before = cpu_activation_kernel_count();
    let value = f();
    (value, cpu_activation_kernel_count() - before)
}

fn bits(tensor: &Tensor) -> Vec<u64> {
    match tensor.dtype() {
        DType::F32 => tensor
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|v| u64::from(v.to_bits()))
            .collect(),
        _ => tensor
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect(),
    }
}

/// The trace holds the activation itself: one core node, none of the primitives the
/// composite formula is built from.
#[test]
fn each_activation_is_one_node_in_the_trace() {
    for act in ACTS {
        let trace = TraceContext::new();
        let x = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
        let y = traced_act(act, &x);
        let snapshot = trace.frozen_snapshot(&[y.trace_value()]).unwrap();
        let ops: Vec<CoreSemanticOp> = snapshot
            .program
            .operations()
            .filter_map(|operation| match operation.op() {
                SemanticOpRef::Core(op) => Some(op.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(ops, vec![core_op(act)], "{act:?}: {ops:?}");
    }
}

/// The derivative graph of an activation is built from its own rule: reverse mode
/// emits no compare/select (the composite's branch), and runs.
#[test]
fn the_gradient_graph_uses_the_activation_rule_not_the_composite() {
    for act in ACTS {
        let trace = TraceContext::new();
        let x = trace.from_tensor_concrete_shape(input(DType::F64)).unwrap();
        let g = traced_act(act, &x)
            .reduce_sum(None)
            .unwrap()
            .grad(&x)
            .unwrap();
        let snapshot = trace.frozen_snapshot(&[g.trace_value()]).unwrap();
        for operation in snapshot.program.operations() {
            assert!(
                !matches!(
                    operation.op(),
                    SemanticOpRef::Core(CoreSemanticOp::Compare(_) | CoreSemanticOp::Select)
                ),
                "{act:?}: the gradient graph holds a composite branch"
            );
        }
        let value = g.run_with(runtime()).unwrap();
        assert_eq!(value.shape(), &[67]);
    }
}

/// Direct call, untracked eager, tracked eager and a traced program each enter the one
/// CPU activation kernel exactly once per forward activation, and their outputs are the
/// same bits (one implementation, not merely close values).
#[test]
fn direct_eager_and_trace_reach_the_same_kernel_with_the_same_bits() {
    for dtype in [DType::F64, DType::F32] {
        for act in ACTS {
            let x = input(dtype);

            let (direct, entries) = counted(|| direct_act(act, &x));
            assert_eq!(entries, 1, "{act:?} {dtype:?}: direct call");

            let (untracked, entries) = counted(|| {
                ctx()
                    .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                        let input = s.constant_from(x.duplicate()?)?;
                        let y = eager_act(s, act, &input)?;
                        s.duplicate_value(&y)
                    })
                    .unwrap()
            });
            assert_eq!(entries, 1, "{act:?} {dtype:?}: untracked eager");

            let variable = ctx().variable_from(x.duplicate().unwrap()).unwrap();
            let (tracked, entries) = counted(|| {
                ctx()
                    .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                        let y = eager_act(s, act, &variable)?;
                        s.duplicate_value(&y)
                    })
                    .unwrap()
            });
            assert_eq!(entries, 1, "{act:?} {dtype:?}: tracked eager");

            let trace = TraceContext::new();
            let xt = trace
                .from_tensor_concrete_shape(x.duplicate().unwrap())
                .unwrap();
            let yt = traced_act(act, &xt);
            let (traced, entries) = counted(|| yt.run_with(runtime()).unwrap());
            assert_eq!(entries, 1, "{act:?} {dtype:?}: traced program");

            let want = bits(&direct);
            assert_eq!(bits(&untracked), want, "{act:?} {dtype:?}: untracked eager");
            assert_eq!(bits(&tracked), want, "{act:?} {dtype:?}: tracked eager");
            assert_eq!(bits(&traced), want, "{act:?} {dtype:?}: traced program");
        }
    }
}

/// A traced activation between two elementwise ops still runs its own kernel on the CPU
/// (the fused CPU region declines it, `docs/design/nn-ops-speed.md` §3.1 item 5), with
/// the chain's values.
#[test]
fn an_activation_inside_a_cpu_elementwise_chain_runs_its_kernel_once() {
    for act in ACTS {
        let trace = TraceContext::new();
        let x = trace.from_tensor_concrete_shape(input(DType::F64)).unwrap();
        let doubled = (&x + &x).unwrap();
        let y = (&traced_act(act, &doubled) * &x).unwrap();
        let (value, entries) = counted(|| y.run_with(runtime()).unwrap());
        assert_eq!(entries, 1, "{act:?}");
        let host = input(DType::F64);
        let doubled = {
            let mut engine = tenferro_cpu::CpuEngine::serial();
            host.add(&host, &mut engine).unwrap()
        };
        let activated = direct_act(act, &doubled);
        let want = {
            let mut engine = tenferro_cpu::CpuEngine::serial();
            activated.mul(&host, &mut engine).unwrap()
        };
        assert_eq!(bits(&value), bits(&want), "{act:?}");
    }
}

/// `sigmoid'(x)` is `sigmoid(x) * sigmoid(-x)`, accurate in the right tail where
/// `1 - sigmoid(x)` would round to zero.
#[test]
fn sigmoid_gradient_keeps_its_right_tail() {
    let trace = TraceContext::new();
    let points = vec![20.0_f64, 40.0, 700.0];
    let x = trace
        .from_tensor_concrete_shape(Tensor::from_vec_col_major(vec![3], points.clone()).unwrap())
        .unwrap();
    let g = x
        .sigmoid()
        .unwrap()
        .reduce_sum(None)
        .unwrap()
        .grad(&x)
        .unwrap()
        .run_with(runtime())
        .unwrap();
    for (&got, &x) in g.as_slice::<f64>().unwrap().iter().zip(&points) {
        let want = (-x).exp() / (1.0 + (-x).exp()).powi(2);
        assert!(want > 0.0);
        assert!(
            ((got - want) / want).abs() < 1e-12,
            "sigmoid'({x}) = {got}, want {want}"
        );
    }
}
