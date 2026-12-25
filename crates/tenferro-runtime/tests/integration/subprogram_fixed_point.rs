//! The fixture `fixture.fixed_point_solve.v1`: an extension that solves
//! `(I - A) x = b` by iterating `x <- b + A x`, with the operator `A x` given
//! as a sub-program (`docs/design/subprograms.md`).
//!
//! The operator is a chain of contractions followed by a small extension that
//! keeps an entry in the extension cache, so a callee here runs core
//! operations, a nested extension and its cache.

use std::{any::Any, error::Error as StdError, hash::Hasher, sync::Arc};

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    self, define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
    ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::{
    DType, ExecutionEngine, ExtensionCacheKey, ExtensionExecutionContext, GraphCompiler,
    RecordedProgram, Runtime, SymDim, Tensor, TensorRead, TensorScalar, TraceContext,
};
use tenferro_tensor::TensorWrite;

const FAMILY: &str = "fixture.fixed_point_solve.v1";
const APPLICATIONS: ExtensionCacheKey = ExtensionCacheKey::new(FAMILY, "applications", 0);
/// The operator below has norm at most 1/2, so 60 steps reach rounding error.
const ITERATIONS: usize = 60;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
enum Fixture {
    /// `(b, captures...) -> x` with `x = b + A x`; the sub-program is `x -> A x`.
    Solve,
    /// Returns its operand and counts how often it has been applied.
    Counted,
}

impl ExtensionOp for Fixture {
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
        1
    }

    fn output_count(&self) -> usize {
        1
    }

    fn subprogram_count(&self) -> usize {
        usize::from(*self == Self::Solve)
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
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

define_extension_runtime!(
    runtime = FixtureRuntime,
    family_id = FAMILY,
    op_type = Fixture,
    execute_with_subprograms = execute,
);

fn execute(
    op: &Fixture,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>> {
    match (op, inputs[0].dtype()) {
        (Fixture::Counted, _) => {
            let (engine, caches) = context.parts_mut();
            let count = caches.get::<usize>(&APPLICATIONS).copied().unwrap_or(0);
            caches.put(APPLICATIONS, count + 1, size_of::<usize>());
            Ok(vec![engine.to_contiguous_read(inputs[0].clone())?])
        }
        (Fixture::Solve, DType::F64) => solve::<f64>(inputs, context),
        (Fixture::Solve, _) => solve::<Complex64>(inputs, context),
    }
}

fn solve<T>(
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>>
where
    T: TensorScalar + std::ops::Add<Output = T>,
{
    let shape = inputs[0].shape().to_vec();
    let b = inputs[0].as_slice::<T>()?;
    let mut x = Tensor::from_vec_col_major(shape.clone(), b.to_vec())?;
    let mut ax = Tensor::from_vec_col_major(shape, b.to_vec())?;
    for _ in 0..ITERATIONS {
        let mut arguments = vec![TensorRead::from_tensor(&x)];
        arguments.extend(inputs[1..].iter().cloned());
        context.run_subprogram_into(0, &arguments, [TensorWrite::from_tensor(&mut ax)])?;
        let next = x
            .as_typed_mut::<T>()
            .expect("created with this scalar type")
            .host_data_mut()?;
        for ((next, &b), &ax) in next.iter_mut().zip(b).zip(ax.as_slice::<T>()?) {
            *next = b + ax;
        }
    }
    Ok(vec![x])
}

/// `x -> M_1 (M_2 (... (M_k x)))`, then `Counted`. The matrices are captured.
fn operator<T: TensorScalar>(n: usize, matrices: &[Vec<T>]) -> RecordedProgram {
    TraceContext::record(&[(T::dtype(), 2)], |trace, inputs| {
        let mut value = inputs[0].clone();
        for matrix in matrices.iter().rev() {
            let matrix = trace.from_vec_col_major(vec![n, n], matrix.clone())?;
            value = matrix.matmul(&value)?;
        }
        Ok(extension::apply(Arc::new(Fixture::Counted), &[&value])?)
    })
    .unwrap()
}

/// An `n x n` matrix, column major, whose column and row sums of magnitudes
/// are at most 1/2.
fn contraction(n: usize, seed: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| (((k * 7 + seed * 3) % 11) as f64 - 5.0) / (10.0 * n as f64))
        .collect()
}

/// `b = x - M_1 ... M_k x`, computed by hand.
fn right_hand_side<T>(n: usize, matrices: &[Vec<T>], x: &[T]) -> Vec<T>
where
    T: Copy + num_traits::Zero + std::ops::Mul<Output = T> + std::ops::Sub<Output = T>,
{
    let mut ax = x.to_vec();
    for matrix in matrices.iter().rev() {
        ax = (0..n)
            .map(|row| (0..n).fold(T::zero(), |sum, col| sum + matrix[row + n * col] * ax[col]))
            .collect();
    }
    x.iter().zip(ax).map(|(&x, ax)| x - ax).collect()
}

struct Host {
    engine: CpuEngine,
    runtime: Runtime,
}

impl Host {
    fn new() -> Self {
        let engine = CpuEngine::serial();
        let mut builder = Runtime::builder();
        builder
            .register_engine(tenferro_cpu::runtime_engine_registration(&engine).unwrap())
            .unwrap();
        builder
            .install_extension_module(
                extension_module::<CpuEngine>(engine.target().engine_id().clone()).unwrap(),
            )
            .unwrap();
        let runtime = builder.build().unwrap();
        Self { engine, runtime }
    }

    fn solve<T: TensorScalar>(
        &mut self,
        operator: &RecordedProgram,
        b: Vec<T>,
    ) -> Result<Vec<T>, Box<dyn StdError>> {
        let trace = TraceContext::new();
        let x = trace.input_symbolic_shape(T::dtype(), 2)?;
        let outputs = trace.add_extension_with_subprograms(
            Arc::new(Fixture::Solve),
            &[x.trace_value()],
            &[operator],
        )?;
        let y = trace.derive_tensor(outputs[0])?;
        let graph = GraphCompiler::new().compile(&[&y], &[&x])?;
        let tensor = Tensor::from_vec_col_major(vec![b.len(), 1], b)?;
        let reads = [TensorRead::from_tensor(&tensor)];
        let prepared = self
            .runtime
            .prepare(&graph, &reads, &[self.engine.target()])?;
        let results = self.runtime.run(
            &mut [&mut self.engine as &mut dyn ExecutionEngine],
            &prepared,
            &reads,
        )?;
        Ok(results[0].read().as_slice::<T>()?.to_vec())
    }

    /// How often the operator has been applied on this engine.
    fn applications(&mut self) -> usize {
        let mut caches = ExecutionEngine::take_extension_caches(&mut self.engine);
        let count = caches.get::<usize>(&APPLICATIONS).copied().unwrap_or(0);
        ExecutionEngine::restore_extension_caches(&mut self.engine, caches);
        count
    }
}

#[test]
fn a_fixed_point_solve_through_a_sub_program_matches_the_real_solution(
) -> Result<(), Box<dyn StdError>> {
    let mut host = Host::new();
    // One recording per size, since the captured matrices fix it; the two
    // sizes and the longer chain share the outer program shape.
    for (n, factors) in [(3, 1), (5, 1), (8, 3)] {
        let matrices: Vec<Vec<f64>> = (0..factors).map(|seed| contraction(n, seed)).collect();
        let x: Vec<f64> = (0..n).map(|i| 1.0 + i as f64).collect();
        let b = right_hand_side(n, &matrices, &x);
        let before = host.applications();

        let solved = host.solve(&operator(n, &matrices), b)?;

        for (solved, x) in solved.iter().zip(&x) {
            assert!((solved - x).abs() < 1e-12, "{n}: {solved} != {x}");
        }
        // The callee's cache entry survived every call and the outer run.
        assert_eq!(host.applications(), before + ITERATIONS);
    }
    Ok(())
}

#[test]
fn a_fixed_point_solve_through_a_sub_program_matches_the_complex_solution(
) -> Result<(), Box<dyn StdError>> {
    let mut host = Host::new();
    for (n, factors) in [(4, 1), (6, 2)] {
        let matrices: Vec<Vec<Complex64>> = (0..factors)
            .map(|seed| {
                contraction(n, seed)
                    .into_iter()
                    .zip(contraction(n, seed + 5))
                    .map(|(re, im)| Complex64::new(re, im) * 0.5)
                    .collect()
            })
            .collect();
        let x: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new(1.0 + i as f64, 0.5 - i as f64))
            .collect();
        let b = right_hand_side(n, &matrices, &x);

        let solved = host.solve(&operator(n, &matrices), b)?;

        for (solved, x) in solved.iter().zip(&x) {
            assert!((solved - x).norm() < 1e-12, "{n}: {solved} != {x}");
        }
    }
    Ok(())
}
