use std::any::Any;
use std::sync::Arc;

use computegraph::graph::GraphBuilder;
use computegraph::types::{OperationRole, ValueRef};
use tenferro_runtime::extension::{
    apply, ExtensionLoweringResult, ExtensionOp, ExtensionStandardLowering,
};
use tenferro_runtime::{DType, GraphCompiler, StdTensorOp, SymDim, TraceContext};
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
