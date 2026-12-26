//! Running sub-programs from inside an extension command
//! (`docs/design/subprograms.md`, "Execution").

use std::{
    any::Any,
    error::Error as StdError,
    hash::Hasher,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Arc,
};

use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    self, define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
    ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{
    DType, Error, ErrorPhase, ExecutionEngine, ExtensionCacheKey, ExtensionExecutionContext,
    GraphCompiler, RecordedProgram, Runtime, SymDim, Tensor, TensorRead, TraceContext,
};
use tenferro_tensor::{TensorView, TensorWrite, TypedTensorView, ValidationError};

const FAMILY: &str = "tenferro-tests.call.v1";
const RUNS: ExtensionCacheKey = ExtensionCacheKey::new(FAMILY, "runs", 0);
/// One entry per trip count, so that nested callers do not share one.
const fn calls(times: u8) -> ExtensionCacheKey {
    ExtensionCacheKey::new(FAMILY, "calls", times as u64)
}

/// The first three variants call their sub-program; `Tally` and `Fragile` are
/// what the callees are made of.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Call {
    /// `x <- callee(x, captures...)`, this many times.
    Iterate(u8),
    /// Calls the sub-program once in a way that does not fit it, or in the one
    /// way that does when the slot is not strided.
    Misuse(Misuse),
    /// Declares what its sub-program returns, and answers as told.
    Forward(Answer),
    /// Returns how often it has run on this engine, in every entry.
    Tally,
    /// Returns `x`; fails on a negative first entry and panics on NaN.
    Fragile,
}

/// What the kernel of `Call::Forward` returns.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Answer {
    /// The outputs of the sub-program.
    Declared,
    /// One entry more than declared.
    WrongShape,
    /// `F32` of the declared shape.
    WrongDType,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Misuse {
    Index,
    InputCount,
    InputType,
    InputShape,
    InputLayout,
    OutputCount,
    OutputType,
    OutputShape,
}

impl ExtensionOp for Call {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write(format!("{self:?}").as_bytes());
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
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn subprogram_count(&self) -> usize {
        match self {
            Self::Iterate(_) | Self::Misuse(_) | Self::Forward(_) => 1,
            Self::Tally | Self::Fragile => 0,
        }
    }

    fn infer_subprogram_inputs(
        &self,
        _index: usize,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        match self {
            Self::Forward(_) => Ok(ctx.subprogram_outputs(0)?.to_vec()),
            _ => Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())]),
        }
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

define_extension_runtime!(
    runtime = CallRuntime,
    family_id = FAMILY,
    op_type = Call,
    execute_with_subprograms = execute,
);

fn count(context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>) -> u32 {
    let (_, caches) = context.parts_mut();
    caches.get::<u32>(&RUNS).copied().unwrap_or(0)
}

fn execute(
    op: &Call,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>> {
    let shape = inputs[0].shape().to_vec();
    let values = inputs[0].as_slice::<f64>()?.to_vec();
    match *op {
        Call::Tally => {
            let runs = count(context) + 1;
            context.parts_mut().1.put(RUNS, runs, 4);
            let entries = vec![f64::from(runs); values.len()];
            Ok(vec![Tensor::from_vec_col_major(shape, entries)?])
        }
        Call::Fragile => {
            assert!(!values[0].is_nan(), "the callee panics on NaN");
            if values[0] < 0.0 {
                return Err(tenferro_tensor::Error::invalid_argument(
                    FAMILY,
                    "x",
                    "the callee rejects negative entries",
                )
                .into());
            }
            Ok(vec![Tensor::from_vec_col_major(shape, values)?])
        }
        Call::Iterate(times) => {
            context.parts_mut().1.put(calls(times), times, 1);
            let len = values.len();
            let mut current = Tensor::from_vec_col_major(shape.clone(), values)?;
            let mut next = Tensor::from_vec_col_major(shape, vec![0.0_f64; len])?;
            for _ in 0..times {
                let mut arguments = vec![TensorRead::from_tensor(&current)];
                arguments.extend(inputs[1..].iter().cloned());
                context.run_subprogram_into(
                    0,
                    &arguments,
                    [TensorWrite::from_tensor(&mut next)],
                )?;
                std::mem::swap(&mut current, &mut next);
            }
            // The caller's own entries are still there after the calls.
            assert_eq!(context.parts_mut().1.get::<u8>(&calls(times)), Some(&times));
            Ok(vec![current])
        }
        Call::Forward(answer) => {
            let len = values.len();
            Ok(match answer {
                Answer::Declared => context.run_subprogram(0, inputs)?,
                Answer::WrongShape => {
                    vec![Tensor::from_vec_col_major(
                        vec![len + 1],
                        vec![0.0_f64; len + 1],
                    )?]
                }
                Answer::WrongDType => {
                    vec![Tensor::from_vec_col_major(shape, vec![0.0_f32; len])?]
                }
            })
        }
        Call::Misuse(misuse) => {
            let good = inputs[0].clone();
            let len = values.len();
            let narrow = Tensor::from_vec_col_major(vec![len], vec![0.0_f32; len])?;
            let long = Tensor::from_vec_col_major(vec![len + 1], vec![0.0_f64; len + 1])?;
            let spread = vec![1.0_f64; 2 * len];
            let strided = TypedTensorView::from_slice([len], [2], 0, &spread)?;
            let arguments = match misuse {
                Misuse::InputCount => vec![good.clone(), good],
                Misuse::InputType => vec![TensorRead::from_tensor(&narrow)],
                Misuse::InputShape => vec![TensorRead::from_tensor(&long)],
                Misuse::InputLayout => vec![TensorRead::from_view(TensorView::F64(strided))],
                _ => vec![good],
            };
            let mut first = Tensor::from_vec_col_major(vec![len], vec![7.0_f64; len])?;
            let mut second = Tensor::from_vec_col_major(vec![len], vec![0.0_f64; len])?;
            let mut narrow_out = Tensor::from_vec_col_major(vec![len], vec![0.0_f32; len])?;
            let mut long_out = Tensor::from_vec_col_major(vec![len + 1], vec![0.0_f64; len + 1])?;
            let outputs = match misuse {
                Misuse::OutputCount => vec![
                    TensorWrite::from_tensor(&mut first),
                    TensorWrite::from_tensor(&mut second),
                ],
                Misuse::OutputType => vec![TensorWrite::from_tensor(&mut narrow_out)],
                Misuse::OutputShape => vec![TensorWrite::from_tensor(&mut long_out)],
                _ => vec![TensorWrite::from_tensor(&mut first)],
            };
            let index = usize::from(misuse == Misuse::Index);
            let result = context.run_subprogram_into(index, &arguments, outputs);
            assert_eq!(
                first.as_slice::<f64>()?,
                vec![7.0; len],
                "nothing is written"
            );
            result.map(|()| vec![first])
        }
    }
}

fn runtime(engine: &CpuEngine) -> Runtime {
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

/// `x -> op(x)`.
fn unary(op: Call) -> RecordedProgram {
    TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        extension::apply(Arc::new(op), &[&inputs[0]])
    })
    .unwrap()
}

/// `x -> op(x, callee)`.
fn calling(op: Call, callee: &RecordedProgram) -> RecordedProgram {
    TraceContext::record(&[(DType::F64, 1)], |trace, inputs| {
        let outputs = trace
            .add_extension_with_subprograms(Arc::new(op), &[inputs[0].trace_value()], &[callee])
            .unwrap();
        Ok(vec![trace.derive_tensor(outputs[0])?])
    })
    .unwrap()
}

fn square() -> RecordedProgram {
    TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        Ok(vec![inputs[0].mul(&inputs[0])?])
    })
    .unwrap()
}

/// One engine and runtime, and `op(x, callee)` run on them.
struct Host {
    engine: CpuEngine,
    runtime: Runtime,
}

impl Host {
    fn new() -> Self {
        let engine = CpuEngine::serial();
        let runtime = runtime(&engine);
        Self { engine, runtime }
    }

    fn run(
        &mut self,
        op: Call,
        callee: &RecordedProgram,
        values: &[f64],
    ) -> tenferro_runtime::Result<Vec<f64>> {
        let result = self.run_tensor(op, callee, values)?;
        Ok(result.as_slice::<f64>()?.to_vec())
    }

    fn run_tensor(
        &mut self,
        op: Call,
        callee: &RecordedProgram,
        values: &[f64],
    ) -> tenferro_runtime::Result<Tensor> {
        let trace = TraceContext::new();
        let x = trace.input_symbolic_shape(DType::F64, 1)?;
        let outputs = trace
            .add_extension_with_subprograms(Arc::new(op), &[x.trace_value()], &[callee])
            .unwrap();
        let y = trace.derive_tensor(outputs[0])?;
        let graph = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();
        let tensor = Tensor::from_vec_col_major(vec![values.len()], values.to_vec())?;
        let reads = [TensorRead::from_tensor(&tensor)];
        let prepared = self
            .runtime
            .prepare(&graph, &reads, &[self.engine.target()])?;
        let mut results = self.runtime.run(
            &mut [&mut self.engine as &mut dyn ExecutionEngine],
            &prepared,
            &reads,
        )?;
        Ok(results.remove(0).into_tensor(&mut self.engine)?)
    }
}

#[test]
fn every_outer_size_runs_callees_prepared_for_it() -> Result<(), Box<dyn StdError>> {
    let mut host = Host::new();
    let square = square();
    for _ in 0..2 {
        assert_eq!(
            host.run(Call::Iterate(2), &square, &[2.0, 3.0])?,
            [16.0, 81.0]
        );
        assert_eq!(
            host.run(Call::Iterate(2), &square, &[2.0, 3.0, 4.0])?,
            [16.0, 81.0, 256.0]
        );
    }
    Ok(())
}

#[test]
fn a_callee_may_call_a_callee() -> Result<(), Box<dyn StdError>> {
    let mut host = Host::new();
    let fourth = calling(Call::Iterate(2), &square());
    assert_eq!(
        host.run(Call::Iterate(1), &fourth, &[2.0, 3.0])?,
        [16.0, 81.0]
    );
    assert_eq!(host.run(Call::Iterate(2), &fourth, &[2.0])?, [65536.0]);
    Ok(())
}

/// A captured value is an operand of the call, and reaches every iteration.
#[test]
fn captures_are_passed_on_to_the_callee() -> Result<(), Box<dyn StdError>> {
    let callee = TraceContext::record(&[(DType::F64, 1)], |trace, inputs| {
        let c = trace.from_vec_col_major(vec![2], vec![10.0_f64, 100.0])?;
        Ok(vec![inputs[0].add(&c)?])
    })?;
    let mut host = Host::new();
    assert_eq!(
        host.run(Call::Iterate(3), &callee, &[1.0, 2.0])?,
        [31.0, 302.0]
    );
    Ok(())
}

/// The declared output is what the callee returns, here of another dtype than
/// the operand, at the extents of each run.
#[test]
fn output_metadata_taken_from_the_callee_is_checked_at_every_outer_size(
) -> Result<(), Box<dyn StdError>> {
    let narrowing = TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        Ok(vec![inputs[0].cast(DType::F32)?])
    })?;
    let mut host = Host::new();
    for values in [&[1.0, 2.0][..], &[3.0, 4.0, 5.0]] {
        let result = host.run_tensor(Call::Forward(Answer::Declared), &narrowing, values)?;
        assert_eq!(result.shape(), [values.len()]);
        let expected: Vec<f32> = values.iter().map(|&value| value as f32).collect();
        assert_eq!(result.as_slice::<f32>()?, expected);
    }
    Ok(())
}

/// The output check of an operation without sub-programs holds for one with a
/// sub-program and a capture too.
#[test]
fn a_kernel_that_breaks_the_declared_output_is_rejected() -> Result<(), Box<dyn StdError>> {
    let shifted = TraceContext::record(&[(DType::F64, 1)], |trace, inputs| {
        let c = trace.from_vec_col_major(vec![2], vec![10.0_f64, 100.0])?;
        Ok(vec![inputs[0].add(&c)?])
    })?;
    let mut host = Host::new();
    assert_eq!(
        host.run(Call::Forward(Answer::Declared), &shifted, &[1.0, 2.0])?,
        [11.0, 102.0]
    );
    for (answer, expected) in [
        (
            Answer::WrongShape,
            "output 0 shape mismatch: expected [2], got [3]",
        ),
        (
            Answer::WrongDType,
            "output 0 dtype mismatch: expected F64, got F32",
        ),
    ] {
        let error = host
            .run(Call::Forward(answer), &shifted, &[1.0, 2.0])
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::Validation {
                    op: "extension",
                    phase: ErrorPhase::Execution,
                    source: ValidationError::InvalidArgument {
                        argument: "outputs",
                        ..
                    },
                }
            ),
            "{answer:?}: {error:?}"
        );
        let message = error.to_string();
        assert!(message.contains(FAMILY), "{answer:?}: {message}");
        assert!(message.contains(expected), "{answer:?}: {message}");
    }
    Ok(())
}

/// The callee's cache entry lives in the store of the outer engine: it survives
/// from one call to the next, and from one run to the next.
#[test]
fn calls_keep_the_extension_cache_of_the_engine() -> Result<(), Box<dyn StdError>> {
    let mut host = Host::new();
    let tally = unary(Call::Tally);
    assert_eq!(host.run(Call::Iterate(5), &tally, &[0.0])?, [5.0]);
    assert_eq!(host.run(Call::Iterate(5), &tally, &[0.0])?, [10.0]);
    Ok(())
}

#[test]
fn a_failing_callee_leaves_the_engine_and_its_caches_usable() -> Result<(), Box<dyn StdError>> {
    let mut host = Host::new();
    let tally = unary(Call::Tally);
    let fragile = calling(Call::Iterate(1), &unary(Call::Fragile));
    assert_eq!(host.run(Call::Iterate(1), &tally, &[0.0])?, [1.0]);

    let error = host.run(Call::Iterate(1), &fragile, &[-1.0]).unwrap_err();
    assert!(error.to_string().contains("negative entries"), "{error}");
    assert_eq!(host.run(Call::Iterate(1), &tally, &[0.0])?, [2.0]);
    Ok(())
}

/// A panic breaks the engine, as for any extension command, and the store that
/// was lent to the nested run is back on it.
#[test]
fn a_panicking_callee_gives_the_store_back_and_breaks_the_engine() -> Result<(), Box<dyn StdError>>
{
    let mut host = Host::new();
    let tally = unary(Call::Tally);
    let fragile = calling(Call::Iterate(1), &unary(Call::Fragile));
    assert_eq!(host.run(Call::Iterate(1), &tally, &[0.0])?, [1.0]);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        host.run(Call::Iterate(2), &fragile, &[f64::NAN])
    }));
    assert!(panicked.is_err());

    let error = host.run(Call::Iterate(1), &tally, &[0.0]).unwrap_err();
    assert!(error.to_string().contains("engine is broken"), "{error}");
    let mut caches = ExecutionEngine::take_extension_caches(&mut host.engine);
    // The entry from before, and the one the panicking command wrote before
    // its first call.
    assert_eq!(caches.get::<u32>(&RUNS), Some(&1));
    assert_eq!(caches.get::<u8>(&calls(2)), Some(&2));
    Ok(())
}

#[test]
fn a_call_that_does_not_fit_its_callee_is_an_invalid_argument() {
    let square = square();
    for (misuse, expected) in [
        (Misuse::Index, "sub-program 1 does not exist"),
        (Misuse::InputCount, "takes 1 inputs, got 2"),
        (Misuse::InputType, "input 0 is F32[2]"),
        (Misuse::InputShape, "input 0 is F64[3]"),
        (
            Misuse::InputLayout,
            "not a compact column-major host tensor",
        ),
        (Misuse::OutputCount, "has 1 outputs, got 2"),
        (Misuse::OutputType, "destination is F32[2]"),
        (Misuse::OutputShape, "destination is F64[3]"),
    ] {
        let error = Host::new()
            .run(Call::Misuse(misuse), &square, &[2.0, 3.0])
            .unwrap_err();
        assert!(
            matches!(
                error,
                Error::Validation {
                    source: ValidationError::InvalidArgument { .. },
                    ..
                }
            ),
            "{misuse:?}: {error:?}"
        );
        assert!(error.to_string().contains(expected), "{misuse:?}: {error}");
    }
}
