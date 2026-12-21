use std::any::Any;
use std::sync::Arc;

use computegraph::graph::GraphBuilder;
use computegraph::{OperationRole, ValueRef};
use tenferro_ops::ext_op::{ExtensionLoweringResult, ExtensionStandardLowering};
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_runtime::extension::{apply, ExtensionOp};
use tenferro_runtime::program::SemanticProgramBuilder;
use tenferro_runtime::{DType, DotGeneralConfig, GraphCompiler, SymDim};
use tenferro_xla::lower_to_stablehlo;

#[test]
fn lowers_elementwise_reduce_and_static_shapes() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let y = (&x + &x).unwrap().reduce_sum(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("func.func @main(%arg0: tensor<2x3xf64>) -> tensor<3xf64>"));
    assert!(text.contains("stablehlo.add %arg0, %arg0 : tensor<2x3xf64>"));
    assert!(text.contains("stablehlo.reduce("));
    assert!(text.contains("applies stablehlo.add across dimensions = [0]"));
    assert!(text.contains("return %"));
}

#[test]
fn lowers_sum_squares_to_multiply_then_reduce() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let y = x.reduce_sum_squares(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.multiply %arg0, %arg0 : tensor<2x3xf64>"));
    assert!(text.contains("applies stablehlo.add across dimensions = [0]"));
    assert!(text.contains("-> tensor<3xf64>"));
}

#[test]
fn lowers_phase_one_real_elementwise_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
    let unary = x
        .abs()
        .unwrap()
        .exp()
        .unwrap()
        .log()
        .unwrap()
        .sin()
        .unwrap()
        .cos()
        .unwrap()
        .tanh()
        .unwrap()
        .sqrt()
        .unwrap()
        .rsqrt()
        .unwrap()
        .expm1()
        .unwrap()
        .log1p()
        .unwrap();
    let divided = unary.div(&x).unwrap();
    let powered = divided.pow(&x).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&powered], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.abs %arg0 : tensor<4xf64>"));
    assert!(text.contains("stablehlo.exponential %"));
    assert!(text.contains("stablehlo.log %"));
    assert!(text.contains("stablehlo.sine %"));
    assert!(text.contains("stablehlo.cosine %"));
    assert!(text.contains("stablehlo.tanh %"));
    assert!(text.contains("stablehlo.sqrt %"));
    assert!(text.contains("stablehlo.rsqrt %"));
    assert!(text.contains("stablehlo.exponential_minus_one %"));
    assert!(text.contains("stablehlo.log_plus_one %"));
    assert!(text.contains("stablehlo.divide %"));
    assert!(text.contains("stablehlo.power %"));
    assert!(text.contains("-> tensor<4xf64>"));
}

#[test]
fn lowers_structural_ops_and_convert() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F32, &[3]).unwrap();
    let y = x
        .broadcast_in_dim(&[2, 3], &[1])
        .unwrap()
        .transpose(&[1, 0])
        .unwrap()
        .reshape([6])
        .unwrap()
        .convert(DType::F64)
        .unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.broadcast_in_dim %arg0, dims = [1]"));
    assert!(text.contains("stablehlo.transpose"));
    assert!(text.contains("dims = [1, 0]"));
    assert!(text.contains("stablehlo.reshape"));
    assert!(text.contains("stablehlo.convert"));
    assert!(text.contains("return %"));
    assert!(text.contains("tensor<6xf64>"));
}

#[test]
fn lowers_unbatched_dot_general() {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[3, 4]).unwrap();
    let product = lhs
        .dot_general(
            &rhs,
            DotGeneralConfig {
                lhs_contracting_dims: [1].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            },
        )
        .unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&product], &[&lhs, &rhs]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.dot_general %arg0, %arg1"));
    assert!(text.contains("contracting_dims = [1] x [0]"));
    assert!(text.contains("-> tensor<2x4xf64>"));
}

#[test]
fn batched_dot_general_transposes_stablehlo_batch_first_result() {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[5, 2, 3]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[5, 3, 4]).unwrap();
    let product = lhs
        .dot_general(
            &rhs,
            DotGeneralConfig {
                lhs_contracting_dims: [2].as_slice().into(),
                rhs_contracting_dims: [1].as_slice().into(),
                lhs_batch_dims: [0].as_slice().into(),
                rhs_batch_dims: [0].as_slice().into(),
            },
        )
        .unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&product], &[&lhs, &rhs]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("batching_dims = [0] x [0]"));
    assert!(text.contains("-> tensor<5x2x4xf64>"));
    assert!(text.contains("stablehlo.transpose"));
    assert!(text.contains("dims = [1, 2, 0]"));
    assert!(text.contains("-> tensor<2x4x5xf64>"));
}

#[test]
fn equal_extent_batched_dot_general_still_transposes_batch_last_result() {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[2, 2, 2]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[2, 2, 2]).unwrap();
    let product = lhs
        .dot_general(
            &rhs,
            DotGeneralConfig {
                lhs_contracting_dims: [2].as_slice().into(),
                rhs_contracting_dims: [1].as_slice().into(),
                lhs_batch_dims: [0].as_slice().into(),
                rhs_batch_dims: [0].as_slice().into(),
            },
        )
        .unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&product], &[&lhs, &rhs]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.dot_general"));
    assert!(text.contains("stablehlo.transpose"));
    assert!(text.contains("dims = [1, 2, 0]"));
}

#[test]
fn lowers_multi_output_program_and_special_scalar_constants() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let scaled_nan = x.scale_real(f64::NAN).unwrap();
    let scaled_neg_inf = x.scale_real(f64::NEG_INFINITY).unwrap();
    let scaled_pos_inf = x.scale_real(f64::INFINITY).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&scaled_nan, &scaled_neg_inf, &scaled_pos_inf], &[])
        .unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains(
        "func.func @main(%arg0: tensor<2xf64>) -> (tensor<2xf64>, tensor<2xf64>, tensor<2xf64>)"
    ));
    assert!(text.contains("stablehlo.constant dense<0x7ff8000000000000> : tensor<f64>"));
    assert!(text.contains("stablehlo.constant dense<0xfff0000000000000> : tensor<f64>"));
    assert!(text.contains("stablehlo.constant dense<0x7ff0000000000000> : tensor<f64>"));
    assert_eq!(text.matches("stablehlo.multiply").count(), 3);
    assert!(text.contains("return %"));
    assert!(text.contains(": tensor<2xf64>, tensor<2xf64>, tensor<2xf64>"));
}

#[test]
fn lowers_f32_scalar_constant() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f32, 2.0])
        .unwrap();
    let scaled = x.scale_real(2.5).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&scaled], &[]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.constant dense<2.50000000e0> : tensor<f32>"));
    assert!(text.contains("stablehlo.multiply"));
}

#[test]
fn lowers_empty_output_program_to_unit_return() {
    // `GraphCompiler::compile` requires at least one output because it takes
    // the trace from the first value, so a zero-output program is built directly.
    let program = SemanticProgramBuilder::new().finish(&[]).unwrap();

    let module = lower_to_stablehlo(&program.program).unwrap();
    let text = module.as_str();

    assert!(text.contains("func.func @main() -> ()"));
    assert!(text.contains("    return\n"));
}

#[test]
fn lowers_sub_maximum_and_reduce_max_as_standard_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let difference = lhs.sub(&rhs).unwrap();
    let maximum = lhs.maximum(&rhs).unwrap();
    let reduced = lhs.reduce_max(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&difference, &maximum, &reduced], &[&lhs, &rhs])
        .unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.subtract %arg0, %arg1 : tensor<2x3xf64>"));
    assert!(text.contains("stablehlo.maximum %arg0, %arg1 : tensor<2x3xf64>"));
    // StableHLO `maximum` is IEEE-754 maximum and propagates NaN.
    assert!(!text.contains("stablehlo.compare"));
    assert!(!text.contains("stablehlo.select"));
    assert!(text.contains("stablehlo.constant dense<0xfff0000000000000> : tensor<f64>"));
    assert!(text.contains("applies stablehlo.maximum across dimensions = [0]"));
    assert!(text.contains(": (tensor<2x3xf64>, tensor<f64>) -> tensor<3xf64>"));
}

#[test]
fn lowers_f32_reduce_max_with_f32_negative_infinity_identity() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F32, &[2, 3]).unwrap();
    let y = x.reduce_max(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.constant dense<0xff800000> : tensor<f32>"));
    assert!(text.contains("applies stablehlo.maximum across dimensions = [0]"));
    assert!(text.contains(": (tensor<2x3xf32>, tensor<f32>) -> tensor<3xf32>"));
}

#[test]
fn lowers_stable_softmax_through_standard_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let y = x.softmax(0).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("applies stablehlo.maximum across dimensions = [0]"));
    assert!(text.contains("applies stablehlo.add across dimensions = [0]"));
    assert!(text.contains("stablehlo.maximum"));
    assert!(text.contains("stablehlo.subtract"));
    assert!(text.contains("stablehlo.exponential"));
    assert!(text.contains("stablehlo.divide"));
    assert!(text.contains("stablehlo.constant dense<0xfff0000000000000> : tensor<f64>"));
    assert!(text.contains(&format!(
        "stablehlo.constant dense<{:.8e}> : tensor<f64>",
        f64::MIN
    )));
    assert!(text.contains(&format!(
        "stablehlo.constant dense<{:.8e}> : tensor<f64>",
        f64::MIN_POSITIVE
    )));
}

#[test]
fn lowers_sigmoid_silu_and_gelu_tanh_as_single_semantic_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let sigmoid = x.sigmoid().unwrap();
    let silu = x.silu().unwrap();
    let gelu_tanh = x.gelu_tanh().unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&sigmoid, &silu, &gelu_tanh], &[&x])
        .unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.logistic %arg0 : tensor<3xf64>"));
    assert!(text.contains("stablehlo.tanh"));
    // The tanh-approximation constants are emitted at full f64 precision.
    assert!(text.contains(&format!(
        "dense<{:e}>",
        std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2
    )));
    assert!(text.contains("dense<4.4715e-2> : tensor<3xf64>"));
    // No compare/select: the activations are not decomposed by the trace.
    assert!(!text.contains("stablehlo.compare"));
    assert!(!text.contains("stablehlo.select"));
}

#[derive(Clone, Debug)]
struct ChainMatmulExtension;

impl ExtensionOp for ChainMatmulExtension {
    fn family_id(&self) -> &'static str {
        "test.chain_matmul.v1"
    }

    fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>().is_some()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        3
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
        let dtype = ctx.input_dtype(0)?;
        let rows = ctx.input_shape(0)?[0].clone();
        let cols = ctx.input_shape(2)?[1].clone();
        Ok(vec![(dtype, vec![rows, cols])])
    }

    fn lower_to_standard_ops(
        &self,
        builder: &mut GraphBuilder<StdTensorOp>,
        inputs: &[ValueRef<StdTensorOp>],
        _input_dtypes: &[DType],
        _input_shapes: &[&[SymDim]],
    ) -> ExtensionLoweringResult {
        let matmul = DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: [].as_slice().into(),
            rhs_batch_dims: [].as_slice().into(),
        };
        let first = builder.add_operation(
            StdTensorOp::DotGeneral {
                config: matmul.clone(),
            },
            vec![inputs[0].clone(), inputs[1].clone()],
            OperationRole::Primary,
        );
        let second = builder.add_operation(
            StdTensorOp::DotGeneral { config: matmul },
            vec![ValueRef::Local(first[0]), inputs[2].clone()],
            OperationRole::Primary,
        );
        Ok(ExtensionStandardLowering::Lowered(vec![ValueRef::Local(
            second[0],
        )]))
    }
}

#[test]
fn lowers_extension_with_standard_op_lowering_to_stablehlo() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let b = trace.input_concrete_shape(DType::F64, &[3, 4]).unwrap();
    let c = trace.input_concrete_shape(DType::F64, &[4, 2]).unwrap();
    let outputs = apply(Arc::new(ChainMatmulExtension), &[&a, &b, &c]).unwrap();
    let y = outputs.into_iter().next().unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&a, &b, &c]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert_eq!(text.matches("stablehlo.dot_general").count(), 2);
    assert!(!text.contains("test.chain_matmul.v1"));
    assert!(text.contains("-> tensor<2x2xf64>"));
}
