// `ExtensionOp::fusible_elementwise_body` under a real AD pass (tenferro-rs#3182,
// design #3181 D4, spec `docs/spec/extension-op.md` Section 4 "Fusible
// elementwise body"). The native planner splices the body after AD, on the
// execution program, where the value the AD rule saved (the extension output,
// read again by the backward multiply) is an ordinary use. When another
// consumer also needs that value (the program returns it), it stays a region
// output: splicing must not fold it away.

use std::any::Any;
use std::hash::Hasher;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticExtensionRuleSet, SemanticPrimalVjpRequest,
    SemanticPrimalVjpRule,
};
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    apply, define_extension_runtime, execute_fusible_body, ExtensionAliasDeclaration,
    ExtensionEffectDeclaration, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::program::{CoreSemanticOp, SemanticProgramBuilder};
use tenferro_runtime::{
    DType, ExecutionEngine, ExtensionExecutionContext, GraphCompiler, Runtime, SymDim, Tensor,
    TensorRead, TraceContext, TracedTensor,
};
use tenferro_tensor::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};
use tenferro_tensor::Engine;

const FUSIBLE_FAMILY: &str = "tenferro-ad.test.fusible-exp.v1";
const OPAQUE_FAMILY: &str = "tenferro-ad.test.opaque-exp.v1";

/// Above the CPU fused executor's 16 Ki-element floor, so regions fuse.
const FUSED_LEN: usize = 32 * 1024;

static FUSIBLE_CALLS: AtomicUsize = AtomicUsize::new(0);
static OPAQUE_CALLS: AtomicUsize = AtomicUsize::new(0);
/// Tests that read a call counter run one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

/// The one constructor of `y = exp(x)`, shared by the standalone kernel
/// (`execute_fusible_body`) and the planner's splice.
fn body(dtype: DType) -> ElementwiseFusionPlan {
    ElementwiseFusionPlan::new(
        dtype,
        1,
        vec![1],
        vec![ElementwiseFusionInst::new(
            ElementwiseFusionOp::Exp,
            vec![0],
        )],
    )
}

macro_rules! exp_op {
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

exp_op!(FusibleExp, FUSIBLE_FAMILY, true);
exp_op!(OpaqueExp, OPAQUE_FAMILY, false);

fn execute_fusible<B: Engine + ?Sized>(
    op: &FusibleExp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    FUSIBLE_CALLS.fetch_add(1, Ordering::SeqCst);
    execute_fusible_body(op, inputs, context.backend_mut())
}

/// The same arithmetic as the body, hidden from the planner: the reference.
fn execute_opaque<B: Engine + ?Sized>(
    _op: &OpaqueExp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    OPAQUE_CALLS.fetch_add(1, Ordering::SeqCst);
    execute_fusible_body(&FusibleExp, inputs, context.backend_mut())
}

mod fusible_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = FusibleRuntime,
        family_id = FUSIBLE_FAMILY,
        op_type = FusibleExp,
        execute_reads = execute_fusible,
    }
}

mod opaque_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = OpaqueRuntime,
        family_id = OPAQUE_FAMILY,
        op_type = OpaqueExp,
        execute_reads = execute_opaque,
    }
}

/// `d exp(x) = ct * y`: the rule saves the extension's output `y`.
#[derive(Debug)]
struct ExpRule(&'static str);

impl SemanticPrimalVjpRule for ExpRule {
    fn family_id(&self) -> &'static str {
        self.0
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::output(0)
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(vec![AdValue::Absent].into_boxed_slice());
        };
        let saved = request.primal_output_value(0)?;
        let dx = builder.add_op(CoreSemanticOp::Mul, &[cotangent, saved])?[0];
        Ok(vec![AdValue::Value(dx)].into_boxed_slice())
    }
}

fn ad_context() -> AdContext {
    let rules = SemanticExtensionRuleSet::new()
        .with_primal_vjp(Arc::new(ExpRule(FUSIBLE_FAMILY)))
        .unwrap()
        .with_primal_vjp(Arc::new(ExpRule(OPAQUE_FAMILY)))
        .unwrap();
    AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap()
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

const COTANGENT: f64 = 1.5;

/// Compile `y = ext(-x)` with `dx = vjp(y, x, ct)`. After AD the extension
/// output `y` is the residual the rule saved: the backward multiply reads it.
/// With `return_y` the program also returns `y`, so a second consumer needs
/// it; without, the backward multiply is its only reader.
fn forward_and_vjp(op: Arc<dyn ExtensionOp>, return_y: bool) -> tenferro_runtime::CompiledGraph {
    let trace = TraceContext::new();
    let x = trace
        .input_concrete_shape(DType::F64, &[FUSED_LEN])
        .unwrap();
    let y = apply(op, &[&x.neg().unwrap()]).unwrap().remove(0);
    let ct = trace
        .from_vec_col_major(vec![FUSED_LEN], vec![COTANGENT; FUSED_LEN])
        .unwrap();
    let dx = ad_context().vjp(&y, &x, &ct).unwrap();
    let outputs: Vec<&TracedTensor> = if return_y { vec![&y, &dx] } else { vec![&dx] };
    GraphCompiler::new().compile(&outputs, &[&x]).unwrap()
}

fn run(
    runtime: &Runtime,
    engine: &mut CpuEngine,
    program: &tenferro_runtime::CompiledGraph,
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

fn input() -> Tensor {
    let values = (0..FUSED_LEN)
        .map(|index| (index as f64 / FUSED_LEN as f64) * 4.0 - 2.0 + 1.0e-3 * (index % 7) as f64)
        .collect::<Vec<_>>();
    Tensor::from_vec_col_major(vec![FUSED_LEN], values).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u64> {
    tensor
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

fn calls() -> usize {
    FUSIBLE_CALLS.load(Ordering::SeqCst) + OPAQUE_CALLS.load(Ordering::SeqCst)
}

/// Run the spliced program and the program where the extension stays a
/// boundary, and require bitwise-equal outputs.
fn spliced_matches_boundary(return_y: bool) -> Vec<Tensor> {
    let _serial = SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let x = input();

    let before = calls();
    let spliced = run(
        &runtime,
        &mut engine,
        &forward_and_vjp(Arc::new(FusibleExp), return_y),
        &x,
    );
    assert_eq!(
        calls(),
        before,
        "after AD the body is spliced into the elementwise region, so the extension kernel never runs"
    );

    let before = calls();
    let reference = run(
        &runtime,
        &mut engine,
        &forward_and_vjp(Arc::new(OpaqueExp), return_y),
        &x,
    );
    assert!(
        calls() > before,
        "without a body the extension stays a boundary and runs its own kernel"
    );

    assert_eq!(spliced.len(), reference.len());
    for (k, (spliced, reference)) in spliced.iter().zip(&reference).enumerate() {
        let a = spliced.as_slice::<f64>().unwrap();
        let b = reference.as_slice::<f64>().unwrap();
        let n = a
            .iter()
            .zip(b)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        let m = a
            .iter()
            .zip(b)
            .map(|(p, q)| (p.to_bits() as i64 - q.to_bits() as i64).abs())
            .max()
            .unwrap();
        eprintln!(
            "DIAG out {k}: {n} differ, max ulp {m}; first {:?} vs {:?}",
            &a[..3],
            &b[..3]
        );
        assert_eq!(bits(spliced), bits(reference));
    }

    // d/dx exp(-x) = -exp(-x).
    let dx = spliced.last().unwrap();
    for (grad, value) in dx
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(x.as_slice::<f64>().unwrap())
    {
        let expected = -COTANGENT * (-value).exp();
        assert!((grad - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
    }
    spliced
}

/// The AD-saved `y` is also returned: folding it into the region would drop
/// a value another consumer needs, so it stays a region output and the
/// returned `y` is bitwise the boundary program's `y`.
#[test]
fn spliced_body_keeps_the_ad_saved_value_another_consumer_needs() {
    let outputs = spliced_matches_boundary(true);
    for (y, value) in outputs[0]
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(input().as_slice::<f64>().unwrap())
    {
        let expected = (-value).exp();
        assert!((y - expected).abs() <= 1.0e-12 * expected.abs().max(1.0));
    }
}

/// The backward multiply is the saved `y`'s only reader: the splice may keep
/// it inside the region, and the gradient is still bitwise the boundary one.
#[test]
fn spliced_body_under_vjp_matches_the_boundary_gradient() {
    spliced_matches_boundary(false);
}

mod zz {
    use super::*;
    use tenferro_tensor::backend::{
        ElementwiseFusionInst as I, ElementwiseFusionOp as O, ElementwiseFusionPlan as P,
        TensorFusion as _TF,
    };
    #[test]
    fn zz_scratch() {
        let n = 32 * 1024;
        let xs: Vec<f64> = (0..n)
            .map(|i| (i as f64 / n as f64) * 4.0 - 2.0 + 1.0e-3 * (i % 7) as f64)
            .collect();
        let x = Tensor::from_vec_col_major(vec![n], xs.clone()).unwrap();
        let nx = Tensor::from_vec_col_major(vec![n], xs.iter().map(|v| -v).collect()).unwrap();
        let ct = Tensor::from_vec_col_major(vec![n], vec![1.5; n]).unwrap();
        let mut e = CpuEngine::serial();
        let a = e
            .execute_elementwise_fusion(
                &[&nx],
                &P::new(DType::F64, 1, vec![1], vec![I::new(O::Exp, vec![0])]),
            )
            .unwrap()
            .unwrap()
            .remove(0);
        let b = e
            .execute_elementwise_fusion(
                &[&x],
                &P::new(
                    DType::F64,
                    1,
                    vec![2],
                    vec![I::new(O::Negate, vec![0]), I::new(O::Exp, vec![1])],
                ),
            )
            .unwrap()
            .unwrap()
            .remove(0);
        let c = e
            .execute_elementwise_fusion(
                &[&x, &ct],
                &P::new(
                    DType::F64,
                    2,
                    vec![3, 4],
                    vec![
                        I::new(O::Negate, vec![0]),
                        I::new(O::Exp, vec![2]),
                        I::new(O::Multiply, vec![1, 3]),
                    ],
                ),
            )
            .unwrap()
            .unwrap()
            .remove(0);
        let d = e
            .execute_elementwise_fusion(
                &[&nx, &ct],
                &P::new(
                    DType::F64,
                    2,
                    vec![2, 3],
                    vec![I::new(O::Exp, vec![0]), I::new(O::Multiply, vec![1, 2])],
                ),
            )
            .unwrap()
            .unwrap()
            .remove(0);
        let libm: Vec<f64> = xs.iter().map(|v| (-v).exp()).collect();
        let diff = |p: &Tensor, q: &[f64]| {
            p.as_slice::<f64>()
                .unwrap()
                .iter()
                .zip(q)
                .filter(|(u, v)| u.to_bits() != v.to_bits())
                .count()
        };
        let core = tenferro_tensor::backend::TensorAnalytic::exp_read(
            &mut e,
            tenferro_tensor::TensorRead::from_tensor(&nx),
        )
        .unwrap();
        eprintln!(
            "SCR core-vs-libm {} core-vs-b {}",
            diff(&core, &libm),
            diff(&core, b.as_slice::<f64>().unwrap())
        );
        let av = a.as_slice::<f64>().unwrap().to_vec();
        eprintln!(
            "SCR a-vs-libm {} b-vs-a {} c-vs-a {} d-vs-a {} b-vs-libm {}",
            diff(&a, &libm),
            diff(&b, &av),
            diff(&c, &av),
            diff(&d, &av),
            diff(&b, &libm)
        );
    }
}
