use std::any::Any;
use std::sync::Arc;

use tenferro_runtime::extension::{apply, ExtensionOp};
use tenferro_runtime::{DType, GraphCompiler, SymDim};
use tenferro_xla::{lower_to_stablehlo, Error};

#[derive(Clone, Debug)]
struct RuntimeOnlyExtension;

impl ExtensionOp for RuntimeOnlyExtension {
    fn family_id(&self) -> &'static str {
        "test.runtime_only.v1"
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
}

#[test]
fn rejects_i64_dtype_before_emitting_mlir() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::I64, &[2]).unwrap();
    let y = (&x + &x).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let err = lower_to_stablehlo(program.program()).unwrap_err();

    assert!(matches!(
        err,
        Error::UnsupportedDType {
            dtype: DType::I64,
            ..
        }
    ));
}

#[test]
fn rejects_dynamic_upper_bound_extents() {
    let trace = tenferro_runtime::TraceContext::new();
    let data = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
    let size = trace.input_concrete_shape(DType::F64, &[]).unwrap();
    let y = data.dynamic_truncate(&size, 0).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&data, &size]).unwrap();

    let err = lower_to_stablehlo(program.program()).unwrap_err();

    assert!(matches!(
        err,
        Error::NonStaticShape {
            op: "DynamicTruncate",
            kind: "an upper bound",
            ..
        }
    ));
}

#[test]
fn rejects_unsupported_static_op() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let y = x.minimum(&x).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let err = lower_to_stablehlo(program.program()).unwrap_err();

    assert!(matches!(err, Error::UnsupportedOp { op: "Minimum", .. }));
}

#[test]
fn rejects_erf_explicitly_instead_of_emitting_chlo() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let y = x.erf().unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let err = lower_to_stablehlo(program.program()).unwrap_err();

    assert!(matches!(
        err,
        Error::UnsupportedOp {
            op: "Erf",
            reason
        } if reason.contains("chlo.erf")
    ));
}

#[test]
fn rejects_erfc_explicitly_instead_of_emitting_chlo() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let y = x.erfc().unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let err = lower_to_stablehlo(program.program()).unwrap_err();

    assert!(matches!(
        err,
        Error::UnsupportedOp {
            op: "Erfc",
            reason
        } if reason.contains("chlo.erfc")
    ));
}

#[test]
fn rejects_xlogy_explicitly() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let b = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let y = a.xlogy(&b).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&a, &b]).unwrap();

    let err = lower_to_stablehlo(program.program()).unwrap_err();

    assert!(matches!(err, Error::UnsupportedOp { op: "Xlogy", .. }));
}

#[test]
fn rejects_extension_without_standard_op_lowering() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let outputs = apply(Arc::new(RuntimeOnlyExtension), &[&x]).unwrap();
    let y = outputs.into_iter().next().unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let err = lower_to_stablehlo(program.program()).unwrap_err();

    assert!(matches!(
        err,
        Error::UnsupportedOp {
            op: "test.runtime_only.v1",
            reason: "extension does not provide a standard-op lowering for exact static shapes"
        }
    ));
}

#[test]
fn rejects_softplus_and_gelu_explicitly() {
    for (name, expected) in [("softplus", "Softplus"), ("gelu", "Gelu")] {
        let trace = tenferro_runtime::TraceContext::new();
        let x = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
        let y = if name == "softplus" {
            x.softplus().unwrap()
        } else {
            x.gelu().unwrap()
        };
        let mut compiler = GraphCompiler::new();
        let program = compiler.compile(&[&y], &[&x]).unwrap();

        let err = lower_to_stablehlo(program.program()).unwrap_err();

        assert!(
            matches!(err, Error::UnsupportedOp { op, .. } if op == expected),
            "{name}: {err:?}"
        );
    }
}

/// Lowers to its operand, which is wrong as soon as there is a sub-program:
/// the expansion never sees the callee.
#[derive(Clone, Debug)]
struct CallingExtension;

impl ExtensionOp for CallingExtension {
    fn family_id(&self) -> &'static str {
        "test.calling.v1"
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

    fn subprogram_count(&self) -> usize {
        1
    }

    fn infer_subprogram_inputs(
        &self,
        _index: usize,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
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
        Ok(ctx.subprogram_outputs(0)?.to_vec())
    }

    fn lower_to_standard_ops(
        &self,
        _builder: &mut computegraph::graph::GraphBuilder<tenferro_ops::std_tensor_op::StdTensorOp>,
        inputs: &[computegraph::types::ValueRef<tenferro_ops::std_tensor_op::StdTensorOp>],
        _input_dtypes: &[DType],
        _input_shapes: &[&[SymDim]],
    ) -> tenferro_ops::ext_op::ExtensionLoweringResult {
        Ok(tenferro_ops::ext_op::ExtensionStandardLowering::Lowered(
            vec![inputs[0].clone()],
        ))
    }
}

#[test]
fn rejects_an_operation_with_sub_programs_instead_of_dropping_them() {
    let callee = tenferro_runtime::TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        Ok(vec![(&inputs[0] + &inputs[0])?])
    })
    .unwrap();
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let outputs = trace
        .add_extension_with_subprograms(Arc::new(CallingExtension), &[x.trace_value()], &[&callee])
        .unwrap();
    let y = trace.derive_tensor(outputs[0]).unwrap();
    let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();

    let err = lower_to_stablehlo(program.program()).unwrap_err();

    assert!(
        matches!(
            err,
            Error::UnsupportedOp {
                op: "Extension",
                ..
            }
        ),
        "{err:?}"
    );
}
