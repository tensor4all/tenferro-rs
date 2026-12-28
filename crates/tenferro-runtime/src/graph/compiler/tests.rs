use super::*;
use crate::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;
use tenferro_ops::{
    ext_op::{ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp},
    SymDim,
};
use tenferro_tensor::DType;

#[test]
fn compile_publishes_semantic_program_and_separate_default_bindings() {
    let trace = crate::TraceContext::new();
    let input = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let output = input.neg().unwrap();

    let program = GraphCompiler::new().compile(&[&output], &[]).unwrap();

    assert_eq!(program.program().inputs().len(), 1);
    assert_eq!(program.program().outputs().len(), 1);
    assert_eq!(program.program().operations().count(), 1);
    assert_eq!(program.bindings().len(), 1);
    assert_eq!(
        program
            .program()
            .value_metadata(program.program().inputs()[0])
            .unwrap()
            .shape(),
        &[ShapeExtent::Exact(DimExpr::Const(2))]
    );
    assert_eq!(
        program
            .program()
            .value_metadata(program.program().outputs()[0])
            .unwrap()
            .dtype(),
        DType::F64
    );
}

#[test]
fn compiler_options_constructor_keeps_the_given_options() {
    let options = CompilerOptions {
        optimizer: crate::OptimizerConfig {
            dot_decomposer: true,
            ..crate::OptimizerConfig::default()
        },
    };
    let compiler = GraphCompiler::with_compiler_options(options);
    assert!(compiler.compiler_options().optimizer.dot_decomposer);
    assert!(compiler.extension_caches().is_empty());
}

#[test]
fn compile_refuses_outputs_from_two_contexts() {
    let first = crate::TraceContext::new();
    let second = crate::TraceContext::new();
    let left = first
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap()
        .neg()
        .unwrap();
    let right = second
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap()
        .neg()
        .unwrap();

    let error = GraphCompiler::new()
        .compile(&[&left, &right], &[])
        .unwrap_err();
    assert!(error.to_string().contains("different contexts"), "{error}");
}

#[test]
fn compile_preserves_symbolic_default_input_extent_identity() {
    let trace = crate::TraceContext::new();
    let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let input = trace.from_tensor_symbolic_shape(tensor).unwrap();
    let output = input.neg().unwrap();

    let program = GraphCompiler::new().compile(&[&output], &[]).unwrap();

    assert!(matches!(
        program
            .program()
            .value_metadata(program.program().inputs()[0])
            .unwrap()
            .shape(),
        [ShapeExtent::Exact(DimExpr::InputDim {
            input_idx: 0,
            axis: 0
        })]
    ));
}

#[test]
fn compile_frozen_program_rejects_static_unbound_shape_guard_mismatch() {
    let mut builder = SemanticProgramBuilder::new();
    let lhs = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(2)]))
        .unwrap();
    let rhs = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
        .unwrap();
    let output = builder.add_op(CoreSemanticOp::Neg, &[lhs]).unwrap()[0];
    builder
        .add_shape_guards_to_output(
            output,
            [ProgramShapeGuard::new(
                ProgramShapeRelation::Equal,
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                },
                DimExpr::InputDim {
                    input_idx: 1,
                    axis: 0,
                },
            )],
        )
        .unwrap();
    let frozen = builder.finish(&[output]).unwrap();

    let err = GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap_err();

    assert!(matches!(
        err,
        Error::ShapeConstraintViolation {
            lhs_value: 2,
            rhs_value: 3,
            ..
        }
    ));
    let _ = rhs;
}

#[test]
fn compile_frozen_program_defers_dynamic_unbound_shape_guard() {
    let mut builder = SemanticProgramBuilder::new();
    let lhs = builder
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(2)]))
        .unwrap();
    let rhs = builder
        .input(ProgramInputSpec::from_metadata(
            ProgramValueMetadata::from_extents(DType::F64, [ShapeExtent::Unknown]),
        ))
        .unwrap();
    let output = builder.add_op(CoreSemanticOp::Neg, &[lhs]).unwrap()[0];
    builder
        .add_shape_guards_to_output(
            output,
            [ProgramShapeGuard::new(
                ProgramShapeRelation::Equal,
                DimExpr::InputDim {
                    input_idx: 0,
                    axis: 0,
                },
                DimExpr::InputDim {
                    input_idx: 1,
                    axis: 0,
                },
            )],
        )
        .unwrap();
    let frozen = builder.finish(&[output]).unwrap();

    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap();
    let _ = rhs;
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PrunableTestOp {
    pruned: bool,
}

impl ExtensionOp for PrunableTestOp {
    fn family_id(&self) -> &'static str {
        "tenferro-runtime.test-prunable.v1"
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(u8::from(self.pruned));
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|that| self == that)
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
        if self.pruned {
            1
        } else {
            3
        }
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }

    fn infer_output_meta(
        &self,
        ctx: &mut tenferro_ops::ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let dtype = ctx.input_dtype(0)?;
        let shape = ctx.input_shape(0)?.to_vec();
        Ok((0..self.output_count())
            .map(|_| (dtype, shape.clone()))
            .collect())
    }

    fn prune_outputs(&self, live_outputs: &[bool]) -> Option<Arc<dyn ExtensionOp>> {
        (!self.pruned && live_outputs == [false, true, false])
            .then(|| Arc::new(Self { pruned: true }) as Arc<dyn ExtensionOp>)
    }
}

#[test]
fn compile_prunes_extension_outputs_with_replacement_op() {
    let trace = crate::TraceContext::new();
    let input = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let outputs =
        crate::extension::apply(Arc::new(PrunableTestOp { pruned: false }), &[&input]).unwrap();

    let program = GraphCompiler::new().compile(&[&outputs[1]], &[]).unwrap();
    let staging = stage_semantic_program(program.program(), program.compiler_options()).unwrap();
    let pruned_instruction = staging
        .instructions
        .iter()
        .find_map(|inst| match &inst.op {
            crate::exec::ExecOp::Extension(op)
                if op.family_id() == "tenferro-runtime.test-prunable.v1" =>
            {
                Some((
                    inst.output_slots.clone(),
                    format!("{op:?}"),
                    op.output_count(),
                ))
            }
            _ => None,
        })
        .expect("compiled program should contain the test extension");

    assert_eq!(pruned_instruction.0.len(), 1);
    assert!(pruned_instruction.1.contains("pruned: true"));
    assert_eq!(pruned_instruction.2, 1);
}

/// Derivative rules read the dead outputs as residuals (tenferro-rs#3434).
#[test]
fn ad_snapshot_keeps_the_extension_outputs_a_compile_prunes() {
    let trace = crate::TraceContext::new();
    let input = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let outputs =
        crate::extension::apply(Arc::new(PrunableTestOp { pruned: false }), &[&input]).unwrap();

    let source = trace.ad_snapshot(&[outputs[1].trace_value()]).unwrap();
    let pruned = trace.frozen_snapshot(&[outputs[1].trace_value()]).unwrap();

    let output_counts = |frozen: &crate::program::FrozenProgram| -> Vec<usize> {
        frozen
            .program
            .operations()
            .map(|operation| operation.outputs().len())
            .collect()
    };
    assert_eq!(output_counts(&source), [3]);
    assert_eq!(output_counts(&pruned), [1]);
}

/// `finish` + `compile_traced_graph` keeps the same input keys, order and
/// pruning as `compile_many` (#2552 S4); before, the finish route compiled
/// with no input keys.
#[test]
fn finish_route_and_compile_many_agree_on_input_keys_and_pruning() {
    let trace = crate::TraceContext::new();
    let a = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let unused = trace
        .from_vec_col_major(vec![2], vec![9.0_f64, 9.0])
        .unwrap();
    let b = trace
        .from_vec_col_major(vec![2], vec![3.0_f64, 4.0])
        .unwrap();
    let c = b.mul(&a).unwrap();
    let _ = unused.neg().unwrap();

    let many = GraphCompiler::new().compile(&[&c], &[]).unwrap();
    let graph = trace.finish(&[c.trace_value()]).unwrap();
    let finished = GraphCompiler::new().compile_traced_graph(&graph).unwrap();

    assert_eq!(finished.input_keys(), many.input_keys());
    assert_eq!(finished.input_count(), many.input_count());
    assert_eq!(finished.input_count(), 2, "the unused input is pruned");
    let unused_key = unused.input_key().expect("bound input has a key");
    assert!(!finished.input_keys().contains(&unused_key));
}

#[test]
fn compiled_graph_input_keys_preserve_order_for_binary_graph() {
    let trace = crate::TraceContext::new();
    let a = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let b = trace
        .from_vec_col_major(vec![2], vec![3.0_f64, 4.0])
        .unwrap();
    let a_key = a.input_key().expect("concrete traced tensor has input key");
    let b_key = b.input_key().expect("concrete traced tensor has input key");
    let c = a.mul(&b).unwrap();

    let program = GraphCompiler::new().compile(&[&c], &[]).unwrap();

    assert_eq!(program.input_count(), 2);
    assert_eq!(program.input_keys().len(), 2);
    let keys: Vec<_> = program.input_keys().to_vec();
    assert!(keys.contains(&a_key), "input_keys must contain a's key");
    assert!(keys.contains(&b_key), "input_keys must contain b's key");
    // input_key_index maps each key to its position
    assert_eq!(
        program.input_key_index(&a_key),
        keys.iter().position(|k| k == &a_key)
    );
    assert_eq!(
        program.input_key_index(&b_key),
        keys.iter().position(|k| k == &b_key)
    );
}

fn c(v: usize) -> Box<DimExpr> {
    Box::new(DimExpr::Const(v))
}

fn dim_exprs(a: usize, b: usize) -> Vec<DimExpr> {
    vec![
        DimExpr::Add(c(a), c(b)),
        DimExpr::Sub(c(a), c(b)),
        DimExpr::Mul(c(a), c(b)),
        DimExpr::FloorDiv(c(a), c(b)),
        DimExpr::Min(c(a), c(b)),
        DimExpr::Max(c(a), c(b)),
    ]
}

#[test]
fn static_dim_expr_evaluates_every_operator_without_inputs() {
    let results: Vec<_> = dim_exprs(7, 2)
        .iter()
        .map(|e| evaluate_static_dim_expr(e).unwrap())
        .collect();
    assert_eq!(
        results,
        vec![Some(9), Some(5), Some(14), Some(3), Some(2), Some(7)]
    );
}

#[test]
fn static_dim_expr_with_inputs_matches_without_inputs_for_constants() {
    for expr in dim_exprs(9, 4) {
        assert_eq!(
            evaluate_static_dim_expr_with_inputs(&expr, &[]).unwrap(),
            evaluate_static_dim_expr_without_inputs(&expr).unwrap()
        );
    }
}

#[test]
fn static_dim_expr_without_inputs_is_unknown_when_an_input_dim_is_involved() {
    let input = || {
        Box::new(DimExpr::InputDim {
            input_idx: 0,
            axis: 0,
        })
    };
    for build in [
        DimExpr::Add as fn(Box<DimExpr>, Box<DimExpr>) -> DimExpr,
        DimExpr::Sub,
        DimExpr::Mul,
        DimExpr::FloorDiv,
        DimExpr::Min,
        DimExpr::Max,
    ] {
        assert_eq!(
            evaluate_static_dim_expr_without_inputs(&build(input(), c(1))).unwrap(),
            None
        );
        assert_eq!(
            evaluate_static_dim_expr_without_inputs(&build(c(1), input())).unwrap(),
            None
        );
        assert_eq!(
            evaluate_static_dim_expr_with_inputs(&build(input(), c(1)), &[None]).unwrap(),
            None
        );
        assert_eq!(
            evaluate_static_dim_expr_with_inputs(&build(c(1), input()), &[None]).unwrap(),
            None
        );
    }
}

#[test]
fn static_dim_expr_reports_arithmetic_errors() {
    let max = usize::MAX;
    for (expr, expected) in [
        (
            DimExpr::Add(c(max), c(1)),
            DimExprEvalError::AddOverflow { lhs: max, rhs: 1 },
        ),
        (
            DimExpr::Sub(c(1), c(2)),
            DimExprEvalError::SubUnderflow { lhs: 1, rhs: 2 },
        ),
        (
            DimExpr::Mul(c(max), c(2)),
            DimExprEvalError::MulOverflow { lhs: max, rhs: 2 },
        ),
        (
            DimExpr::FloorDiv(c(3), c(0)),
            DimExprEvalError::FloorDivByZero { lhs: 3, rhs: 0 },
        ),
    ] {
        assert_eq!(
            evaluate_static_dim_expr_without_inputs(&expr).unwrap_err(),
            expected
        );
        assert_eq!(
            evaluate_static_dim_expr_with_inputs(&expr, &[]).unwrap_err(),
            expected
        );
        assert!(matches!(
            evaluate_static_dim_expr(&expr),
            Err(Error::ShapeConstraintEvaluation { .. })
        ));
        assert!(matches!(
            evaluate_bound_shape_guard_expression("test.family", ShapeRelation::Equal, &expr, &[]),
            Err(Error::ShapeConstraintEvaluation { .. })
        ));
    }
}

#[test]
fn static_dim_expr_with_inputs_reports_bad_input_references() {
    let shapes = [Some(vec![4_usize, 5])];
    let dim = |input_idx, axis| DimExpr::InputDim { input_idx, axis };
    assert_eq!(
        evaluate_static_dim_expr_with_inputs(&dim(0, 1), &shapes).unwrap(),
        Some(5)
    );
    assert_eq!(
        evaluate_static_dim_expr_with_inputs(&dim(0, 2), &shapes).unwrap_err(),
        DimExprEvalError::AxisOutOfBounds {
            input_idx: 0,
            axis: 2,
            rank: 2
        }
    );
    assert_eq!(
        evaluate_static_dim_expr_with_inputs(&dim(3, 0), &shapes).unwrap_err(),
        DimExprEvalError::InputOutOfBounds {
            input_idx: 3,
            input_count: 1
        }
    );
}

#[test]
fn graph_compiler_default_debug_and_cache_accessors() {
    let mut compiler = GraphCompiler::default();
    assert_eq!(compiler.cache_stats(), compiler.cache_stats());
    assert!(compiler.extension_caches_mut().is_empty());
    let debug = format!("{compiler:?}");
    assert!(debug.contains("GraphCompiler"));
    assert!(debug.contains("compiler_options"));
}
