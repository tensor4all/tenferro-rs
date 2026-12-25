//! Attaching sub-programs to extension operations
//! (`docs/design/subprograms.md`).

use std::{any::Any, error::Error as StdError, hash::Hasher, sync::Arc};

use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    self, define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffect,
    ExtensionEffectAccess, ExtensionEffectDeclaration, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::program::{
    ProgramBuildError, ProgramImport, ProgramInputSpec, ProgramValue, SemanticProgramBuilder,
    Subprogram, SubprogramCallError,
};
use tenferro_runtime::{
    DType, DimExpr, ExecutionEngine, ExtensionExecutionContext, GraphCompiler, InputSignature,
    PrepareCapability, RecordedProgram, Runtime, SymDim, Tensor, TensorRead, TraceContext,
};
use tenferro_tensor::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};
use tenferro_tensor::Engine;

const FAMILY: &str = "tenferro-tests.apply.v1";

/// `Apply` calls its sub-program on its operands and returns the result;
/// the other variants are the callers and callees the errors need.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum Apply {
    /// The parameter has the operand's metadata.
    Same,
    /// Same, and offers an elementwise body the planner could splice.
    Fusible,
    /// Same, but the payload forgets `infer_subprogram_inputs`.
    Unstated,
    /// An operation without sub-programs that declares an effect.
    Effect,
    /// An operation without sub-programs that returns its first operand and
    /// requires both operands to have the same length.
    Match,
}

impl ExtensionOp for Apply {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_u8(*self as u8);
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
        match self {
            Self::Match => 2,
            Self::Same | Self::Fusible | Self::Unstated | Self::Effect => 1,
        }
    }

    fn output_count(&self) -> usize {
        1
    }

    fn subprogram_count(&self) -> usize {
        match self {
            Self::Same | Self::Fusible | Self::Unstated => 1,
            Self::Effect | Self::Match => 0,
        }
    }

    fn infer_subprogram_inputs(
        &self,
        _index: usize,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        if *self == Self::Unstated {
            return Err(tenferro_tensor::Error::invalid_argument(
                FAMILY,
                "subprogram",
                "unstated",
            ));
        }
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        match self {
            Self::Effect => Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())]),
            Self::Match => {
                ctx.require_axes_equal((0, 0), (1, 0))?;
                Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
            }
            Self::Same | Self::Fusible | Self::Unstated => Ok(ctx.subprogram_outputs(0)?.to_vec()),
        }
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        const WRITE: &[ExtensionEffect] = &[ExtensionEffect {
            family: "tenferro-tests.apply-log.v1",
            key: 0,
            access: ExtensionEffectAccess::Write,
        }];
        match self {
            Self::Effect => ExtensionEffectDeclaration::Declared(WRITE),
            Self::Same | Self::Fusible | Self::Unstated | Self::Match => {
                ExtensionEffectDeclaration::Declared(&[])
            }
        }
    }

    fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
        (*self == Self::Fusible).then(|| {
            ElementwiseFusionPlan::new(
                dtype,
                1,
                vec![1],
                vec![ElementwiseFusionInst::new(
                    ElementwiseFusionOp::Negate,
                    vec![0],
                )],
            )
        })
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

define_extension_runtime!(
    runtime = ApplyRuntime,
    family_id = FAMILY,
    op_type = Apply,
    execute_with_subprograms = execute_with_subprograms,
);

/// Call the sub-program on the operands, or return the first operand.
fn execute_with_subprograms(
    _: &Apply,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>> {
    if context.subprogram_count() == 1 {
        return context.run_subprogram(0, inputs);
    }
    let input = inputs[0].as_slice::<f64>()?;
    Ok(vec![Tensor::from_vec_col_major(
        inputs[0].shape(),
        input.to_vec(),
    )?])
}

/// The same operation with a provider that knows nothing about sub-programs.
mod without_support {
    use super::*;

    define_extension_runtime!(
        runtime = IgnoringRuntime,
        family_id = FAMILY,
        op_type = Apply,
        execute_reads = execute_reads,
    );

    fn execute_reads<B: Engine + ?Sized>(
        _: &Apply,
        inputs: &[TensorRead<'_>],
        _: &mut ExtensionExecutionContext<'_, B>,
    ) -> tenferro_tensor::Result<Vec<Tensor>> {
        let input = inputs[0].as_slice::<f64>()?;
        Ok(vec![Tensor::from_vec_col_major(
            inputs[0].shape(),
            input.to_vec(),
        )?])
    }
}

fn runtime_without_support(engine: &CpuEngine) -> Runtime {
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            without_support::extension_module::<CpuEngine>(engine.target().engine_id().clone())
                .unwrap(),
        )
        .unwrap();
    builder.build().unwrap()
}

pub(super) fn runtime(engine: &CpuEngine) -> Runtime {
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            extension_module::<CpuEngine>(engine.target().engine_id().clone()).unwrap(),
        )
        .unwrap();
    builder.build().unwrap()
}

fn square() -> RecordedProgram {
    TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        Ok(vec![inputs[0].mul(&inputs[0])?])
    })
    .unwrap()
}

fn twice() -> RecordedProgram {
    TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        Ok(vec![inputs[0].add(&inputs[0])?])
    })
    .unwrap()
}

/// Returns `x`, and requires it to be as long as a captured constant of
/// length three.
fn as_long_as_three_entries() -> RecordedProgram {
    TraceContext::record(&[(DType::F64, 1)], |trace, inputs| {
        let c = trace.from_vec_col_major(vec![3], vec![2.0_f64, 3.0, 5.0])?;
        Ok(extension::apply(Arc::new(Apply::Match), &[&inputs[0], &c])?)
    })
    .unwrap()
}

fn input(builder: &mut SemanticProgramBuilder, dtype: DType, shape: &[DimExpr]) -> ProgramValue {
    builder
        .input(ProgramInputSpec::new(dtype, shape.to_vec()))
        .unwrap()
}

fn symbolic(input_idx: usize) -> DimExpr {
    DimExpr::InputDim { input_idx, axis: 0 }
}

fn attach(
    op: Apply,
    dtype: DType,
    shape: &[DimExpr],
    callees: &[Subprogram],
) -> Result<(), ProgramBuildError> {
    let mut builder = SemanticProgramBuilder::new();
    let x = input(&mut builder, dtype, shape);
    builder
        .add_extension_with_subprograms(Arc::new(op), &[x], callees)
        .map(drop)
}

fn call_error(result: Result<(), ProgramBuildError>) -> SubprogramCallError {
    match result {
        Err(ProgramBuildError::Subprogram(error)) => error,
        other => panic!("expected a sub-program error, got {other:?}"),
    }
}

#[test]
fn a_call_at_symbolic_extents_takes_its_output_from_the_callee() {
    let square = square();
    let mut builder = SemanticProgramBuilder::new();
    let x = input(&mut builder, DType::F64, &[symbolic(0)]);
    let outputs = builder
        .add_extension_with_subprograms(Arc::new(Apply::Same), &[x], &[square.subprogram().clone()])
        .unwrap();
    let program = builder.finish(&outputs).unwrap().program;

    let operation = program.operations().next().unwrap();
    assert_eq!(operation.subprogram_count(), 1);
    assert_eq!(operation.inputs().len(), 1);
    let meta = program.value_metadata(outputs[0]).unwrap();
    assert_eq!(meta.dtype(), DType::F64);
    assert_eq!(
        meta.shape(),
        [tenferro_runtime::ShapeExtent::Exact(symbolic(0))]
    );
}

#[test]
fn the_identity_of_a_program_covers_its_callees() {
    let build = |callee: &RecordedProgram| {
        let mut builder = SemanticProgramBuilder::new();
        let x = input(&mut builder, DType::F64, &[symbolic(0)]);
        let outputs = builder
            .add_extension_with_subprograms(
                Arc::new(Apply::Same),
                &[x],
                &[callee.subprogram().clone()],
            )
            .unwrap();
        builder.finish(&outputs).unwrap().program
    };
    let first = build(&square());
    let same = build(&square());
    let other = build(&twice());
    assert!(first.semantic_eq(&same));
    assert_eq!(first.semantic_fingerprint(), same.semantic_fingerprint());
    assert!(!first.semantic_eq(&other));
    assert_ne!(first.semantic_fingerprint(), other.semantic_fingerprint());
}

#[test]
fn calls_that_do_not_fit_are_rejected_at_build_time() {
    let square = square().subprogram().clone();
    let callees = std::slice::from_ref(&square);

    assert!(matches!(
        call_error(attach(Apply::Same, DType::F64, &[symbolic(0)], &[])),
        SubprogramCallError::Count {
            expected: 1,
            actual: 0,
            ..
        }
    ));
    assert!(matches!(
        call_error(attach(Apply::Same, DType::F32, &[symbolic(0)], callees)),
        SubprogramCallError::DType {
            index: 0,
            input: 0,
            expected: DType::F64,
            actual: DType::F32,
        }
    ));
    assert!(matches!(
        call_error(attach(
            Apply::Same,
            DType::F64,
            &[DimExpr::Const(2), DimExpr::Const(2)],
            callees,
        )),
        SubprogramCallError::Rank {
            expected: 1,
            actual: 2,
            ..
        }
    ));
    let error = attach(Apply::Unstated, DType::F64, &[symbolic(0)], callees).unwrap_err();
    assert!(error.to_string().contains("unstated"), "{error}");

    let effectful = TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        Ok(extension::apply(Arc::new(Apply::Effect), &[&inputs[0]])?)
    })
    .unwrap();
    assert!(matches!(
        call_error(attach(
            Apply::Same,
            DType::F64,
            &[symbolic(0)],
            &[effectful.subprogram().clone()],
        )),
        SubprogramCallError::Effectful { index: 0 }
    ));
}

#[test]
fn captures_are_operands_and_their_extents_bind_the_parameters() {
    let callee = as_long_as_three_entries();
    let attach_with_capture = |shape: &[DimExpr]| {
        let mut builder = SemanticProgramBuilder::new();
        let x = input(&mut builder, DType::F64, shape);
        let c = input(&mut builder, DType::F64, &[DimExpr::Const(3)]);
        let outputs = builder.add_extension_with_subprograms(
            Arc::new(Apply::Same),
            &[x, c],
            &[callee.subprogram().clone()],
        )?;
        Ok::<_, ProgramBuildError>(builder.finish(&outputs).unwrap().program)
    };

    // The callee needs `len(x) == len(c)`: two different constants cannot
    // hold, and a symbolic extent is checked when the program is prepared.
    assert!(matches!(
        attach_with_capture(&[DimExpr::Const(4)]),
        Err(ProgramBuildError::Subprogram(
            SubprogramCallError::Extent { .. }
        ))
    ));
    assert_eq!(
        attach_with_capture(&[DimExpr::Const(3)])
            .unwrap()
            .shape_guards()
            .len(),
        0
    );
    assert!(!attach_with_capture(&[symbolic(0)])
        .unwrap()
        .shape_guards()
        .is_empty());

    // Without the capture operand the arity does not match.
    assert!(matches!(
        attach(
            Apply::Same,
            DType::F64,
            &[symbolic(0)],
            &[callee.subprogram().clone()],
        ),
        Err(ProgramBuildError::Arity {
            expected: 2,
            actual: 1,
        })
    ));
}

#[test]
fn tracing_appends_the_captures_of_a_recording() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let outputs = trace
        .add_extension_with_subprograms(
            Arc::new(Apply::Same),
            &[x.trace_value()],
            &[&as_long_as_three_entries()],
        )
        .unwrap();
    let graph = trace.finish(&outputs).unwrap();
    let operation = graph.program().operations().next().unwrap();
    assert_eq!(operation.inputs().len(), 2);
}

#[test]
fn import_validates_calls_against_the_destination_operands() {
    let mut source = SemanticProgramBuilder::new();
    let x = input(&mut source, DType::F64, &[symbolic(0)]);
    let outputs = source
        .add_extension_with_subprograms(
            Arc::new(Apply::Same),
            &[x],
            &[square().subprogram().clone()],
        )
        .unwrap();
    let frozen = source.finish(&outputs).unwrap();
    let source_input = frozen.program.inputs()[0];

    let import_onto = |dtype| {
        let mut destination = SemanticProgramBuilder::new();
        let value = input(&mut destination, dtype, &[DimExpr::Const(2)]);
        let imported = destination.import(ProgramImport {
            program: frozen.program.as_ref(),
            bindings: Some(&frozen.bindings),
            roots: frozen.program.outputs(),
            input_map: &[(source_input, value)],
        })?;
        let roots = imported.roots().to_vec();
        Ok::<_, ProgramBuildError>(destination.finish(&roots).unwrap().program)
    };

    let program = import_onto(DType::F64).unwrap();
    assert_eq!(program.operations().next().unwrap().subprogram_count(), 1);
    assert!(matches!(
        import_onto(DType::F32),
        Err(ProgramBuildError::Subprogram(
            SubprogramCallError::DType { .. }
        ))
    ));
}

#[test]
fn entry_points_without_sub_programs_reject_a_payload_that_needs_them() {
    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let error = extension::apply(Arc::new(Apply::Same), &[&x]).unwrap_err();
    assert!(
        error.to_string().contains("carries 1 sub-programs, got 0"),
        "{error}"
    );
}

/// The provider of `Apply` is a plain `execute_reads` one, which would return
/// its operand without running the call.
#[test]
fn a_provider_that_cannot_run_sub_programs_is_rejected_at_preparation(
) -> Result<(), Box<dyn StdError>> {
    // The second case is long enough for the fused executor, which must not
    // splice the elementwise body in and so skip the call.
    for (op, len) in [(Apply::Same, 2), (Apply::Fusible, 32 * 1024)] {
        let trace = TraceContext::new();
        let x = trace.input_symbolic_shape(DType::F64, 1)?;
        let outputs =
            trace.add_extension_with_subprograms(Arc::new(op), &[x.trace_value()], &[&square()])?;
        let y = trace.derive_tensor(outputs[0])?.tanh()?;
        let graph = GraphCompiler::new().compile(&[&y], &[&x])?;

        let engine = CpuEngine::serial();
        let runtime = runtime_without_support(&engine);
        let tensor = Tensor::from_vec_col_major(vec![len], vec![3.0_f64; len])?;
        let reads = [TensorRead::from_tensor(&tensor)];
        let error = runtime
            .prepare(&graph, &reads, &[engine.target()])
            .map(drop)
            .unwrap_err();
        let message = format!("{error:?}");
        assert!(
            message.contains("Unsupported") && message.contains(FAMILY),
            "{op:?}: {message}"
        );
    }
    Ok(())
}

/// The fusible case is long enough for the fused executor, which would negate
/// the operand instead of squaring it if it spliced the body in.
#[test]
fn a_call_runs_its_callee_and_is_not_fused_away() -> Result<(), Box<dyn StdError>> {
    for (op, len) in [(Apply::Same, 2), (Apply::Fusible, 32 * 1024)] {
        let trace = TraceContext::new();
        let x = trace.input_symbolic_shape(DType::F64, 1)?;
        let outputs =
            trace.add_extension_with_subprograms(Arc::new(op), &[x.trace_value()], &[&square()])?;
        let y = trace.derive_tensor(outputs[0])?.neg()?;
        let graph = GraphCompiler::new().compile(&[&y], &[&x])?;

        let mut engine = CpuEngine::serial();
        let runtime = runtime(&engine);
        let tensor = Tensor::from_vec_col_major(vec![len], vec![3.0_f64; len])?;
        let reads = [TensorRead::from_tensor(&tensor)];
        let prepared = runtime.prepare(&graph, &reads, &[engine.target()])?;
        let results = runtime.run(
            &mut [&mut engine as &mut dyn ExecutionEngine],
            &prepared,
            &reads,
        )?;
        assert_eq!(
            results[0].read().as_slice::<f64>()?,
            vec![-9.0; len],
            "{op:?}"
        );
    }
    Ok(())
}

/// The immediate (eager) and destination entries have no program to carry a
/// sub-program, so neither may hand out a plan that would run without it.
#[test]
fn immediate_and_destination_preparation_reject_a_payload_with_sub_programs(
) -> Result<(), Box<dyn StdError>> {
    let engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let tensor = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0])?;
    let signature = InputSignature::from_reads(&[TensorRead::from_tensor(&tensor)])?;
    let target = engine.target();

    let capability =
        runtime.prepare_extension_immediate(target.engine_id(), &Apply::Same, &signature)?;
    assert!(
        matches!(capability, PrepareCapability::Unsupported(_)),
        "{capability:?}"
    );

    let error = runtime
        .prepare_extension_destination(&target, &Apply::Same, &signature)
        .map(drop)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("with sub-programs is not supported"),
        "{error}"
    );
    Ok(())
}

/// Nothing about a program without calls depends on this feature.
#[test]
fn an_empty_list_of_sub_programs_is_a_plain_extension_operation() {
    let build = |with_list: bool| {
        let mut builder = SemanticProgramBuilder::new();
        let x = input(&mut builder, DType::F64, &[symbolic(0)]);
        let op = Arc::new(Apply::Effect);
        let outputs = if with_list {
            builder.add_extension_with_subprograms(op, &[x], &[])
        } else {
            builder.add_extension(op, &[x])
        }
        .unwrap();
        builder.finish(&outputs).unwrap().program
    };
    let plain = build(false);
    let listed = build(true);
    assert!(plain.semantic_eq(&listed));
    assert_eq!(plain.semantic_fingerprint(), listed.semantic_fingerprint());
    assert_eq!(listed.operations().next().unwrap().subprogram_count(), 0);
}
