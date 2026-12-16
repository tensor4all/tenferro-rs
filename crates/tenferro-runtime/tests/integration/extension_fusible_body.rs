// `ExtensionOp::fusible_elementwise_body` (tenferro-rs#3181 D4, spec
// `docs/spec/extension-op.md` Section 4): the native planner splices the body
// into an adjacent elementwise region, and the standalone kernel built from
// the same constructor gives bit-identical results.

use std::any::Any;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    apply, define_extension_runtime, execute_fusible_body, ExtensionAliasDeclaration,
    ExtensionEffectDeclaration, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{
    CompiledGraph, DType, ExecutionEngine, ExtensionExecutionContext, GraphCompiler, Runtime,
    SymDim, Tensor, TensorRead, TraceContext, TracedTensor,
};
use tenferro_tensor::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};
use tenferro_tensor::Engine;

const FUSIBLE_FAMILY: &str = "tenferro-tests.fusible-body.v1";
const OPAQUE_FAMILY: &str = "tenferro-tests.opaque-body.v1";

/// Above the CPU fused executor's 16 Ki-element floor, so regions fuse.
const FUSED_LEN: usize = 32 * 1024;
/// Below that floor: the engine declines fusion and both paths run per op.
const PER_OP_LEN: usize = 1000;

static FUSIBLE_CALLS: AtomicUsize = AtomicUsize::new(0);
static OPAQUE_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Tests that read a call counter run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// The one constructor of `x * tanh(x) + exp(-x)`, shared by the standalone
/// kernel and the splice.
fn body(dtype: DType) -> ElementwiseFusionPlan {
    ElementwiseFusionPlan::new(
        dtype,
        1,
        vec![5],
        vec![
            ElementwiseFusionInst::new(ElementwiseFusionOp::Tanh, vec![0]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Multiply, vec![0, 1]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Negate, vec![0]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Exp, vec![3]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Add, vec![2, 4]),
        ],
    )
}

macro_rules! unary_op {
    ($name:ident, $family:expr, $fusible:expr) => {
        #[derive(Clone, Debug)]
        struct $name;

        impl ExtensionOp for $name {
            fn family_id(&self) -> &'static str {
                $family
            }
            fn payload_hash(&self, state: &mut dyn Hasher) {
                state.write_u8(0);
            }
            fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
                other.as_any().is::<Self>()
            }
            fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
                Arc::new(self.clone())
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
            ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
                Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
            }
            fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
                ($fusible && dtype == DType::F64).then(|| body(dtype))
            }
        }
    };
}

unary_op!(FusibleOp, FUSIBLE_FAMILY, true);
unary_op!(OpaqueOp, OPAQUE_FAMILY, false);

fn execute_fusible<B: Engine + ?Sized>(
    op: &FusibleOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    FUSIBLE_CALLS.fetch_add(1, Ordering::SeqCst);
    execute_fusible_body(op, inputs, context.backend_mut())
}

/// The same arithmetic as the body, without exposing it to the planner.
fn execute_opaque<B: Engine + ?Sized>(
    _op: &OpaqueOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    OPAQUE_CALLS.fetch_add(1, Ordering::SeqCst);
    execute_fusible_body(&FusibleOp, inputs, context.backend_mut())
}

mod fusible_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = FusibleRuntime,
        family_id = FUSIBLE_FAMILY,
        op_type = FusibleOp,
        execute_reads = execute_fusible,
    }
}

mod opaque_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = OpaqueRuntime,
        family_id = OPAQUE_FAMILY,
        op_type = OpaqueOp,
        execute_reads = execute_opaque,
    }
}

fn runtime(engine: &CpuEngine) -> Runtime {
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            fusible_runtime::extension_module::<CpuEngine>(engine_id.clone()).unwrap(),
        )
        .unwrap();
    builder
        .install_extension_module(opaque_runtime::extension_module::<CpuEngine>(engine_id).unwrap())
        .unwrap();
    builder.build().unwrap()
}

fn compile(len: usize, build: impl FnOnce(&TracedTensor) -> Vec<TracedTensor>) -> CompiledGraph {
    let trace = TraceContext::new();
    let input = trace.input_concrete_shape(DType::F64, &[len]).unwrap();
    let outputs = build(&input);
    let refs = outputs.iter().collect::<Vec<_>>();
    GraphCompiler::new().compile(&refs, &[&input]).unwrap()
}

fn run(
    runtime: &Runtime,
    engine: &mut CpuEngine,
    program: &CompiledGraph,
    input: &Tensor,
) -> Vec<Tensor> {
    let reads = [TensorRead::from_tensor(input)];
    let target = engine.target();
    let prepared = runtime
        .prepare(program, &reads, std::slice::from_ref(&target))
        .unwrap();
    runtime
        .run(&mut [&mut *engine], &prepared, &reads)
        .unwrap()
        .into_iter()
        .map(|output| output.into_tensor(engine).unwrap())
        .collect()
}

fn input(len: usize) -> Tensor {
    let values = (0..len)
        .map(|index| (index as f64 / len as f64) * 6.0 - 3.0 + 1.0e-3 * (index % 7) as f64)
        .collect::<Vec<_>>();
    Tensor::from_vec_col_major(vec![len], values).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u64> {
    tensor
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn fusible(x: &TracedTensor) -> TracedTensor {
    apply(Arc::new(FusibleOp), &[x]).unwrap().remove(0)
}

/// Run the standalone kernel on `-x` and the spliced region `ext(neg(x))` on
/// `x`, and compare bitwise. `neg` is exact, so the two see the same operand.
fn standalone_and_spliced_agree(len: usize) {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let x = input(len);
    let negated = Tensor::from_vec_col_major(
        vec![len],
        x.as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|value| -value)
            .collect(),
    )
    .unwrap();

    let standalone_program = compile(len, |x| vec![fusible(x)]);
    let spliced_program = compile(len, |x| vec![fusible(&x.neg().unwrap())]);

    let calls = FUSIBLE_CALLS.load(Ordering::SeqCst);
    let standalone = run(&runtime, &mut engine, &standalone_program, &negated).remove(0);
    assert_eq!(
        FUSIBLE_CALLS.load(Ordering::SeqCst),
        calls + 1,
        "a lone extension runs as its own command"
    );
    let spliced = run(&runtime, &mut engine, &spliced_program, &x).remove(0);
    let spliced_calls = FUSIBLE_CALLS.load(Ordering::SeqCst) - calls - 1;
    if len >= FUSED_LEN {
        assert_eq!(
            spliced_calls, 0,
            "the body is spliced into the neg region, so the extension kernel never runs"
        );
    } else {
        assert_eq!(
            spliced_calls, 1,
            "a declined region falls back to per-instruction dispatch, extension included"
        );
    }
    assert_eq!(bits(&standalone), bits(&spliced));

    // The same arithmetic outside the hook, for a numerical sanity check.
    for (out, value) in spliced
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(x.as_slice::<f64>().unwrap())
    {
        let operand = -value;
        let expected = operand * operand.tanh() + (-operand).exp();
        assert!((out - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
    }
}

#[test]
fn fusible_body_standalone_and_spliced_are_bit_identical_when_fused() {
    standalone_and_spliced_agree(FUSED_LEN);
}

#[test]
fn fusible_body_standalone_and_spliced_are_bit_identical_per_op() {
    standalone_and_spliced_agree(PER_OP_LEN);
}

#[test]
fn extension_without_body_stays_a_boundary() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let program = compile(FUSED_LEN, |x| {
        let y = apply(Arc::new(OpaqueOp), &[&x.neg().unwrap()])
            .unwrap()
            .remove(0);
        vec![y.exp().unwrap()]
    });
    let before = OPAQUE_CALLS.load(Ordering::SeqCst);
    run(&runtime, &mut engine, &program, &input(FUSED_LEN));
    assert_eq!(OPAQUE_CALLS.load(Ordering::SeqCst), before + 1);
}

/// A spliced extension output that another consumer (here the program
/// output, as an AD residual would be) still reads stays materialized.
#[test]
fn spliced_body_keeps_a_value_another_consumer_needs() {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let x = input(FUSED_LEN);
    let program = compile(FUSED_LEN, |x| {
        let y = fusible(&x.neg().unwrap());
        let z = y.exp().unwrap();
        vec![y, z]
    });
    let before = FUSIBLE_CALLS.load(Ordering::SeqCst);
    let outputs = run(&runtime, &mut engine, &program, &x);
    assert_eq!(FUSIBLE_CALLS.load(Ordering::SeqCst), before);

    let only_y = compile(FUSED_LEN, |x| vec![fusible(&x.neg().unwrap())]);
    let reference = run(&runtime, &mut engine, &only_y, &x).remove(0);
    assert_eq!(bits(&outputs[0]), bits(&reference));
    for (z, y) in outputs[1]
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(outputs[0].as_slice::<f64>().unwrap())
    {
        assert!((z - y.exp()).abs() <= 1.0e-12 * y.exp().abs().max(1.0));
    }
}
