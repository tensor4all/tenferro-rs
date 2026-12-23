use std::any::Any;
use std::sync::Arc;

use computegraph::graph::GraphBuilder;
use computegraph::types::{OperationRole, ValueRef};
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::extension::{
    apply, ExtensionLoweringResult, ExtensionOp, ExtensionStandardLowering,
};
use tenferro_runtime::{DType, GraphCompiler, StdTensorOp, SymDim, TraceContext};
use tenferro_xla::kernel_count::count_unfused_stablehlo_ops;
use tenferro_xla::lower_to_stablehlo;

/// `-(lhs - rhs)`: two inputs and two standard instructions, so the lowering has
/// to keep the operand order and connect one instruction to the next.
#[derive(Clone, Debug)]
struct NegatedDifference;

impl ExtensionOp for NegatedDifference {
    fn family_id(&self) -> &'static str {
        "test.negated_difference.v1"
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
        2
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
        let difference =
            builder.add_operation(StdTensorOp::Sub, inputs.to_vec(), OperationRole::Primary)[0];
        let negated = builder.add_operation(
            StdTensorOp::Neg,
            vec![ValueRef::Local(difference)],
            OperationRole::Primary,
        )[0];
        Ok(ExtensionStandardLowering::Lowered(vec![ValueRef::Local(
            negated,
        )]))
    }
}

/// Out-of-tree NN activation shape (`gelu_tanh`) lowering through
/// `ExtensionOp::lower_to_standard_ops` using scalar constants, broadcasts,
/// multiplies, adds, and tanh.
#[derive(Clone, Debug)]
struct GeluTanhExtension;

impl ExtensionOp for GeluTanhExtension {
    fn family_id(&self) -> &'static str {
        "test.nn_gelu_tanh.v1"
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
        input_dtypes: &[DType],
        input_shapes: &[&[SymDim]],
    ) -> ExtensionLoweringResult {
        if input_dtypes[0] != DType::F64 {
            return Ok(ExtensionStandardLowering::Unsupported);
        }
        let Some(concrete_shape) = input_shapes[0]
            .iter()
            .map(|dim| dim.constant_value())
            .collect::<Option<Vec<usize>>>()
        else {
            return Ok(ExtensionStandardLowering::Unsupported);
        };
        let dim_exprs = DimExpr::from_concrete(&concrete_shape);
        let splat = |builder: &mut GraphBuilder<StdTensorOp>, value: f64| {
            let scalar =
                builder.add_operation(StdTensorOp::constant(value), vec![], OperationRole::Primary)
                    [0];
            let broadcast = builder.add_operation(
                StdTensorOp::BroadcastInDim {
                    shape: dim_exprs.clone(),
                    dims: vec![],
                },
                vec![ValueRef::Local(scalar)],
                OperationRole::Primary,
            )[0];
            ValueRef::Local(broadcast)
        };

        let x = inputs[0].clone();
        let x2 = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::Mul,
                vec![x.clone(), x.clone()],
                OperationRole::Primary,
            )[0],
        );
        let x3 = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::Mul,
                vec![x2, x.clone()],
                OperationRole::Primary,
            )[0],
        );
        let c = splat(builder, 0.044_715);
        let cx3 = ValueRef::Local(
            builder.add_operation(StdTensorOp::Mul, vec![x3, c], OperationRole::Primary)[0],
        );
        let poly = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::Add,
                vec![x.clone(), cx3],
                OperationRole::Primary,
            )[0],
        );
        let k = splat(
            builder,
            std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2,
        );
        let inner = ValueRef::Local(
            builder.add_operation(StdTensorOp::Mul, vec![poly, k], OperationRole::Primary)[0],
        );
        let t = ValueRef::Local(
            builder.add_operation(StdTensorOp::Tanh, vec![inner], OperationRole::Primary)[0],
        );
        let one = splat(builder, 1.0);
        let gate = ValueRef::Local(
            builder.add_operation(StdTensorOp::Add, vec![one, t], OperationRole::Primary)[0],
        );
        let gated = ValueRef::Local(
            builder.add_operation(StdTensorOp::Mul, vec![x, gate], OperationRole::Primary)[0],
        );
        let half = splat(builder, 0.5);
        let out =
            builder.add_operation(StdTensorOp::Mul, vec![gated, half], OperationRole::Primary)[0];
        Ok(ExtensionStandardLowering::Lowered(vec![ValueRef::Local(
            out,
        )]))
    }
}

/// Out-of-tree stable softmax along axis 0 lowering through
/// `ExtensionOp::lower_to_standard_ops` using `ReduceMax`, NaN-propagating
/// `Maximum`, `Sub`, `Exp`, `ReduceSum`, `Div`, `BroadcastInDim`, and scalar
/// `Constant` ops (matching `tenferro-runtime/src/composite.rs`).
#[derive(Clone, Debug)]
struct StableSoftmaxAxis0Extension;

impl ExtensionOp for StableSoftmaxAxis0Extension {
    fn family_id(&self) -> &'static str {
        "test.nn_stable_softmax_axis0.v1"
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
        input_dtypes: &[DType],
        input_shapes: &[&[SymDim]],
    ) -> ExtensionLoweringResult {
        if input_dtypes[0] != DType::F64 || input_shapes[0].len() < 2 {
            return Ok(ExtensionStandardLowering::Unsupported);
        }
        let Some(shape) = input_shapes[0]
            .iter()
            .map(|dim| dim.constant_value())
            .collect::<Option<Vec<usize>>>()
        else {
            return Ok(ExtensionStandardLowering::Unsupported);
        };
        let reduced = &shape[1..];
        let keep: Vec<usize> = (1..shape.len()).collect();
        let full_dims = DimExpr::from_concrete(&shape);
        let reduced_dims = DimExpr::from_concrete(reduced);

        let splat_reduced = |builder: &mut GraphBuilder<StdTensorOp>, value: f64| {
            let scalar =
                builder.add_operation(StdTensorOp::constant(value), vec![], OperationRole::Primary)
                    [0];
            ValueRef::Local(
                builder.add_operation(
                    StdTensorOp::BroadcastInDim {
                        shape: reduced_dims.clone(),
                        dims: vec![],
                    },
                    vec![ValueRef::Local(scalar)],
                    OperationRole::Primary,
                )[0],
            )
        };

        let x = inputs[0].clone();
        let max = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::ReduceMax { axes: vec![0] },
                vec![x.clone()],
                OperationRole::Primary,
            )[0],
        );
        let floor = splat_reduced(builder, f64::MIN);
        let safe_max = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::Maximum,
                vec![max, floor],
                OperationRole::Primary,
            )[0],
        );
        let safe_max_full = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::BroadcastInDim {
                    shape: full_dims.clone(),
                    dims: keep.clone(),
                },
                vec![safe_max],
                OperationRole::Primary,
            )[0],
        );
        let shifted = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::Sub,
                vec![x, safe_max_full],
                OperationRole::Primary,
            )[0],
        );
        let exp = ValueRef::Local(
            builder.add_operation(StdTensorOp::Exp, vec![shifted], OperationRole::Primary)[0],
        );
        let sum = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::ReduceSum { axes: vec![0] },
                vec![exp.clone()],
                OperationRole::Primary,
            )[0],
        );
        let tiny = splat_reduced(builder, f64::MIN_POSITIVE);
        let safe_sum = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::Maximum,
                vec![sum, tiny],
                OperationRole::Primary,
            )[0],
        );
        let safe_sum_full = ValueRef::Local(
            builder.add_operation(
                StdTensorOp::BroadcastInDim {
                    shape: full_dims,
                    dims: keep,
                },
                vec![safe_sum],
                OperationRole::Primary,
            )[0],
        );
        let out = builder.add_operation(
            StdTensorOp::Div,
            vec![exp, safe_sum_full],
            OperationRole::Primary,
        )[0];
        Ok(ExtensionStandardLowering::Lowered(vec![ValueRef::Local(
            out,
        )]))
    }
}

#[test]
fn lowers_extension_through_its_standard_ops() {
    let trace = TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let output = apply(Arc::new(NegatedDifference), &[&lhs, &rhs])
        .unwrap()
        .remove(0);
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&output], &[&lhs, &rhs]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    // Follow the SSA names: subtract -> negate -> return.
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let (difference, _) = lines
        .iter()
        .find_map(|line| line.split_once(" = stablehlo.subtract %arg0, %arg1 : "))
        .unwrap_or_else(|| panic!("no subtraction of the inputs in order: {text}"));
    let negation = format!(" = stablehlo.negate {difference} : ");
    let (negated, _) = lines
        .iter()
        .find_map(|line| line.split_once(&negation))
        .unwrap_or_else(|| panic!("negation does not consume {difference}: {text}"));
    let returned = format!("return {negated} : ");
    assert!(
        lines.iter().any(|line| line.starts_with(&returned)),
        "module does not return {negated}: {text}"
    );
    assert_eq!(text.matches("stablehlo.negate").count(), 1, "{text}");
    assert!(!text.contains("negated_difference"), "{text}");
}

#[test]
fn lowers_nn_gelu_tanh_extension_through_standard_ops() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[4, 8]).unwrap();
    let output = apply(Arc::new(GeluTanhExtension), &[&x]).unwrap().remove(0);
    let program = GraphCompiler::new().compile(&[&output], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.tanh"));
    assert!(text.contains("stablehlo.multiply"));
    assert!(text.contains("stablehlo.add"));
    assert!(!text.contains("nn_gelu_tanh"), "{text}");
    // 4 scalar broadcasts + 6 multiplies + 2 adds + 1 tanh = 13 non-constant StableHLO ops.
    assert_eq!(count_unfused_stablehlo_ops(&module), 13);
}

#[test]
fn lowers_nn_stable_softmax_extension_through_reduce_max_maximum_and_sub() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[4, 8]).unwrap();
    let ext_out = apply(Arc::new(StableSoftmaxAxis0Extension), &[&x])
        .unwrap()
        .remove(0);
    let core_out = x.softmax(0).unwrap();

    let mut compiler = GraphCompiler::new();
    let ext_program = compiler.compile(&[&ext_out], &[&x]).unwrap();
    let core_program = compiler.compile(&[&core_out], &[&x]).unwrap();

    let ext_module = lower_to_stablehlo(ext_program.program()).unwrap();
    let core_module = lower_to_stablehlo(core_program.program()).unwrap();
    let text = ext_module.as_str();

    assert!(text.contains("applies stablehlo.maximum across dimensions = [0]"));
    assert!(text.contains("stablehlo.constant dense<0xfff0000000000000> : tensor<f64>"));
    assert!(text.contains("stablehlo.maximum"));
    assert!(text.contains("stablehlo.subtract"));
    assert!(text.contains("stablehlo.exponential"));
    assert!(text.contains("applies stablehlo.add across dimensions = [0]"));
    assert!(text.contains("stablehlo.divide"));
    assert!(!text.contains("nn_stable_softmax"), "{text}");
    assert_eq!(
        count_unfused_stablehlo_ops(&ext_module),
        count_unfused_stablehlo_ops(&core_module)
    );
    assert_eq!(count_unfused_stablehlo_ops(&ext_module), 11);
}
