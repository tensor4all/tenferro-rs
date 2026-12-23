//! `-softmax(tanh(x))` with `tanh` behind an extension boundary, forward and
//! differentiated, for `F32` and `F64`.
//!
//! An NN activation is an extension node that `tenferro-xla` reaches through
//! [`ExtensionOp::lower_to_standard_ops`], while softmax and its VJP are the
//! core `Softmax` / `SoftmaxVjp` semantic ops. Both routes are the ones a user
//! program takes; only the activation family here is local to the test.

use std::any::Any;
use std::sync::Arc;

use computegraph::graph::GraphBuilder;
use computegraph::types::{OperationRole, ValueRef};
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticExtensionRuleSet, SemanticPrimalVjpRequest,
    SemanticPrimalVjpRule,
};
use tenferro_ad::AdContext;
use tenferro_runtime::extension::{
    apply, ExtensionLoweringResult, ExtensionOp, ExtensionStandardLowering,
};
use tenferro_runtime::program::{CoreSemanticOp, SemanticProgramBuilder};
use tenferro_runtime::{
    CompiledGraph, DType, GraphCompiler, StdTensorOp, SymDim, TraceContext, TracedTensor,
};
use tenferro_xla::kernel_count::count_unfused_stablehlo_ops;
use tenferro_xla::lower_compiled_to_stablehlo;

const FAMILY: &str = "test.nn_tanh.v1";

#[derive(Clone, Debug)]
struct TanhExtension;

impl ExtensionOp for TanhExtension {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}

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

    fn semantic_effects(&self) -> tenferro_ops::ext_op::ExtensionEffectDeclaration<'_> {
        tenferro_ops::ext_op::ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> tenferro_ops::ext_op::ExtensionAliasDeclaration<'_> {
        tenferro_ops::ext_op::ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }

    fn lower_to_standard_ops(
        &self,
        builder: &mut GraphBuilder<StdTensorOp>,
        inputs: &[ValueRef<StdTensorOp>],
        _input_dtypes: &[DType],
        _input_shapes: &[&[SymDim]],
    ) -> ExtensionLoweringResult {
        let output =
            builder.add_operation(StdTensorOp::Tanh, inputs.to_vec(), OperationRole::Primary)[0];
        Ok(ExtensionStandardLowering::Lowered(vec![ValueRef::Local(
            output,
        )]))
    }
}

/// `dx = dy - dy * tanh(x)^2`, saving only `x`.
#[derive(Debug)]
struct TanhVjp;

impl SemanticPrimalVjpRule for TanhVjp {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(0)
    }

    fn primal_vjp(
        &self,
        request: SemanticPrimalVjpRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok([AdValue::Absent].into());
        };
        let x = request.primal_input_value(0)?;
        let tanh = builder.add_op(CoreSemanticOp::Tanh, &[x])?[0];
        let square = builder.add_op(CoreSemanticOp::Mul, &[tanh, tanh])?[0];
        let scaled = builder.add_op(CoreSemanticOp::Mul, &[cotangent, square])?[0];
        let result = builder.add_op(CoreSemanticOp::Sub, &[cotangent, scaled])?[0];
        Ok([AdValue::Value(result)].into())
    }
}

fn tanh_extension(x: &TracedTensor) -> TracedTensor {
    apply(Arc::new(TanhExtension), &[x]).unwrap().remove(0)
}

fn core_tanh(x: &TracedTensor) -> TracedTensor {
    x.tanh().unwrap()
}

/// `y = -softmax(activation(x))` along axis 0 and, if `differentiate`, the VJP
/// of `y` against a second input `dy`.
fn chain(
    dtype: DType,
    activation: fn(&TracedTensor) -> TracedTensor,
    differentiate: bool,
) -> CompiledGraph {
    let ad = AdContext::builder()
        .with_semantic_extension_rules(
            SemanticExtensionRuleSet::new()
                .with_primal_vjp(Arc::new(TanhVjp))
                .unwrap(),
        )
        .unwrap()
        .build()
        .unwrap();
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(dtype, &[4, 8]).unwrap();
    let dy = trace.input_concrete_shape(dtype, &[4, 8]).unwrap();
    let y = activation(&x).softmax(0).unwrap().neg().unwrap();
    let mut compiler = GraphCompiler::new();
    if differentiate {
        let dx = ad.vjp(&y, &x, &dy).unwrap();
        compiler.compile(&[&y, &dx], &[&x, &dy]).unwrap()
    } else {
        compiler.compile(&[&y], &[&x]).unwrap()
    }
}

#[test]
fn extension_tanh_into_core_softmax_lowers_like_the_core_chain() {
    for dtype in [DType::F32, DType::F64] {
        let extension =
            lower_compiled_to_stablehlo(&chain(dtype, tanh_extension, false)).unwrap();
        let core = lower_compiled_to_stablehlo(&chain(dtype, core_tanh, false)).unwrap();

        // The extension boundary leaves no trace in the module.
        assert_eq!(extension.as_str(), core.as_str(), "{dtype:?}");
        assert_eq!(count_unfused_stablehlo_ops(&extension), 13);
    }
}

#[test]
fn differentiated_extension_chain_lowers_both_vjps() {
    for dtype in [DType::F32, DType::F64] {
        let module = lower_compiled_to_stablehlo(&chain(dtype, tanh_extension, true)).unwrap();
        let text = module.as_str();

        assert!(!text.contains("nn_tanh"), "{text}");
        assert!(text.contains("stablehlo.tanh"), "{text}");
        assert!(text.contains("applies stablehlo.maximum across dimensions = [0]"));
        assert!(text.contains("stablehlo.negate"), "{text}");
        // Three sums: the forward, the copy of the forward that the VJP
        // recomputes, and the `sum(y * dy)` of `SoftmaxVjp`.
        assert_eq!(
            text.matches("applies stablehlo.add across dimensions = [0]")
                .count(),
            3,
            "{text}"
        );
    }
}

/// The values of the lowered extension chain, forward and differentiated,
/// against the native CPU run of the core chain.
#[cfg(feature = "pjrt")]
#[test]
fn pjrt_matches_cpu_for_the_extension_chain_when_configured() {
    use tenferro_tensor::Tensor;
    use tenferro_xla::{XlaExecutor, TENFERRO_PJRT_PLUGIN_ENV};

    let _guard = super::pjrt_env_lock();
    let executor = std::env::var_os(TENFERRO_PJRT_PLUGIN_ENV)
        .filter(|path| !path.is_empty())
        .map(|_| XlaExecutor::from_env().unwrap());
    assert!(
        executor.is_some() || std::env::var_os("TENFERRO_REQUIRE_GPU").is_none(),
        "required PJRT execution needs {TENFERRO_PJRT_PLUGIN_ENV}"
    );

    let x: Vec<f64> = (0..32).map(|i| f64::from(i) * 0.25 - 4.0).collect();
    let dy: Vec<f64> = (0..32).map(|i| f64::from(i % 5) * 0.5 - 1.0).collect();
    for dtype in [DType::F32, DType::F64] {
        let tensor = |values: &[f64]| match dtype {
            DType::F32 => Tensor::from_vec_col_major(
                vec![4, 8],
                values.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            )
            .unwrap(),
            _ => Tensor::from_vec_col_major(vec![4, 8], values.to_vec()).unwrap(),
        };
        let (x, dy) = (tensor(&x), tensor(&dy));
        // The CPU reference runs without a plugin too, so this half is always
        // exercised.
        let expected = run_on_cpu(&chain(dtype, core_tanh, true), &[&x, &dy]);
        assert_eq!(expected.len(), 2);

        let Some(executor) = &executor else {
            continue;
        };
        let forward = executor
            .run_compiled_with_inputs(&chain(dtype, tanh_extension, false), &[&x])
            .unwrap();
        assert_close(&forward, &expected[0]);
        let outputs = executor
            .compile_compiled(&chain(dtype, tanh_extension, true))
            .unwrap()
            .run_many(&[&x, &dy])
            .unwrap();
        assert_eq!(outputs.len(), 2);
        for (actual, expected) in outputs.iter().zip(&expected) {
            assert_close(actual, expected);
        }
    }
}

#[cfg(feature = "pjrt")]
fn run_on_cpu(
    program: &CompiledGraph,
    inputs: &[&tenferro_tensor::Tensor],
) -> Vec<tenferro_tensor::Tensor> {
    use tenferro_runtime::{ExecutionEngine, Runtime, TensorRead};

    let mut engine = tenferro_cpu::CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
        .unwrap();
    let runtime = builder.build().unwrap();
    let reads: Vec<TensorRead<'_>> = inputs
        .iter()
        .map(|input| TensorRead::from_tensor(input))
        .collect();
    let prepared = runtime
        .prepare(program, &reads, &[engine.target()])
        .unwrap();
    let outputs = runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap();
    outputs
        .into_iter()
        .map(|output| output.into_tensor(&mut engine).unwrap())
        .collect()
}

#[cfg(feature = "pjrt")]
fn assert_close(actual: &tenferro_tensor::Tensor, expected: &tenferro_tensor::Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    let (values, references, tolerance): (Vec<f64>, Vec<f64>, f64) = match expected.dtype() {
        DType::F32 => {
            let widen = |t: &tenferro_tensor::Tensor| {
                t.as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect()
            };
            (widen(actual), widen(expected), 1.0e-5)
        }
        _ => (
            actual.as_slice::<f64>().unwrap().to_vec(),
            expected.as_slice::<f64>().unwrap().to_vec(),
            1.0e-12,
        ),
    };
    for (index, (value, reference)) in values.iter().zip(&references).enumerate() {
        assert!(
            (value - reference).abs() <= tolerance,
            "value {index}: actual={value}, expected={reference}"
        );
    }
}
