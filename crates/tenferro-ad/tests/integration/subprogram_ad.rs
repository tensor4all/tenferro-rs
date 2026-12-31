//! AD through a sub-program (tenferro-rs#3345): the fixture
//! `tenferro-ad.test.fixed-point-solve.v1` solves `(I - A(theta)) x = b` by
//! iterating `x <- b + A(theta) x`, with the operator given as a sub-program.
//!
//! Its rules are implicit differentiation at the solution:
//!
//! - JVP: `(I - A) dx = db + dA x`, where `dA x` is the operator's JVP in
//!   `theta`;
//! - VJP: `(I - A^H) l = ct_x`, then `ct_b = l` and `ct_theta` is the operator's
//!   VJP in `theta` with cotangent `l`.

use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use num_complex::Complex64;
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRuleSet,
    SemanticLinearTransposeRequest, SemanticLinearTransposeRule, SemanticLinearizeRequest,
    SemanticLinearizeResult, SemanticLinearizeRule, SubprogramAd,
};
use tenferro_ad::semantic_transform::{SemanticAdProgram, SemanticAdTransformError};
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp,
    ExtensionShapeContext,
};
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramInputSpec, ProgramValue, SemanticProgramBuilder,
    Subprogram,
};
use tenferro_runtime::{
    DType, ExecutionEngine, ExtensionExecutionContext, GraphCompiler, RecordedProgram, Runtime,
    SymDim, Tensor, TensorRead, TensorScalar, TraceContext,
};
use tenferro_tensor::TensorWrite;

const FAMILY: &str = "tenferro-ad.test.fixed-point-solve.v1";
/// The operators below have norm at most 1/2, so 60 steps reach rounding error.
const ITERATIONS: usize = 60;
const N: usize = 4;

/// `(b, theta..., captures...) -> x` with `x = b + A(theta) x`. The sub-program
/// is `(x, theta...) -> A(theta) x`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Solve {
    operator_parameters: usize,
}

impl ExtensionOp for Solve {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn payload_hash(&self, state: &mut dyn Hasher) {
        state.write_usize(self.operator_parameters);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().downcast_ref::<Self>() == Some(self)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn input_count(&self) -> usize {
        1 + self.operator_parameters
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
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        // `x` has the metadata of `b`.
        (0..self.input_count())
            .map(|input| Ok((ctx.input_dtype(input)?, ctx.input_shape(input)?.to_vec())))
            .collect()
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
    runtime = SolveRuntime,
    family_id = FAMILY,
    op_type = Solve,
    execute_with_subprograms = execute,
);

fn execute(
    _op: &Solve,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>> {
    match inputs[0].dtype() {
        DType::F64 => solve::<f64>(inputs, context),
        _ => solve::<Complex64>(inputs, context),
    }
}

fn solve<T: Scalar>(
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, dyn ExecutionEngine + '_>,
) -> tenferro_runtime::Result<Vec<Tensor>> {
    let shape = inputs[0].shape().to_vec();
    let b = inputs[0].as_slice::<T>()?;
    let mut x = Tensor::from_vec_col_major(shape.clone(), b.to_vec())?;
    let mut ax = Tensor::from_vec_col_major(shape, b.to_vec())?;
    for _ in 0..ITERATIONS {
        let mut arguments = vec![TensorRead::from_tensor(&x)];
        arguments.extend(inputs[1..].iter().cloned());
        context.run_subprogram_into(0, &arguments, [TensorWrite::from_tensor(&mut ax)])?;
        let next = b
            .iter()
            .zip(ax.as_slice::<T>()?)
            .map(|(&b, &ax)| b + ax)
            .collect();
        x = Tensor::from_vec_col_major(x.shape().to_vec(), next)?;
    }
    Ok(vec![x])
}

/// Implicit differentiation of [`Solve`].
#[derive(Debug)]
struct SolveRule;

fn failed(role: SemanticAdRuleRole) -> impl Fn(SemanticAdTransformError) -> SemanticAdError {
    move |source| match source {
        SemanticAdTransformError::Extension(source) => source,
        source => SemanticAdError::Rule {
            family_id: FAMILY,
            role,
            source: Box::new(source),
        },
    }
}

/// Apply a derivative program once: its inputs are `inputs` and then `seeds`.
fn apply_derivative(
    builder: &mut SemanticProgramBuilder,
    derivative: SemanticAdProgram,
    inputs: &[ProgramValue],
    seeds: &[ProgramValue],
) -> Result<Vec<AdValue>, SemanticAdTransformError> {
    let outputs = derivative.derivative_output_indices().to_vec();
    let program = derivative.into_subprogram()?;
    let arguments: Vec<_> = inputs.iter().chain(seeds).copied().collect();
    let values = builder.inline(program.subprogram(), &arguments)?;
    Ok(outputs
        .into_iter()
        .map(|output| output.map_or(AdValue::Absent, |index| AdValue::Value(values[index])))
        .collect())
}

/// `(l, theta..., captures...) -> A(theta)^H l`, all of them parameters.
fn adjoint_operator(
    ad: SubprogramAd<'_>,
    operator: &Subprogram,
) -> Result<Option<Subprogram>, SemanticAdTransformError> {
    let program = operator.program();
    let mut active = vec![false; program.inputs().len()];
    active[0] = true;
    let pullback = ad.vjp(operator, &active, &[true])?;

    let mut builder = SemanticProgramBuilder::new();
    let inputs = program
        .inputs()
        .iter()
        .map(|&input| {
            let metadata = program.value_metadata(input)?.clone();
            Ok(builder.input(ProgramInputSpec::from_metadata(metadata))?)
        })
        .collect::<Result<Vec<_>, SemanticAdTransformError>>()?;
    // `A` is linear in `x`, so its pullback does not read the value of `x`:
    // `l`, which has the same metadata, stands in for it.
    let cotangents = apply_derivative(&mut builder, pullback, &inputs, &inputs[..1])?;
    let Some(output) = cotangents[0].value() else {
        return Ok(None);
    };
    let adjoint = Subprogram::close(builder.finish(&[output])?)?;
    Ok(Some(adjoint.subprogram().clone()))
}

impl SemanticLinearizeRule for SolveRule {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let operator = &request.subprograms()[0];
        let x = request.primal_outputs()[0];
        let (db, operator_tangents) = request.tangent_inputs().split_first().expect("b");
        let mut right_hand_side = db.value();

        let seeds: Vec<_> = operator_tangents.iter().filter_map(|t| t.value()).collect();
        if !seeds.is_empty() {
            let mut active = vec![false];
            active.extend(operator_tangents.iter().map(|t| t.value().is_some()));
            let mut inputs = vec![x];
            inputs.extend_from_slice(&request.primal_inputs()[1..]);
            let role = SemanticAdRuleRole::Linearize;
            let jvp = request
                .subprogram_ad()
                .jvp(operator, &active)
                .map_err(failed(role))?;
            let da_x = apply_derivative(builder, jvp, &inputs, &seeds).map_err(failed(role))?[0];
            right_hand_side = match (right_hand_side, da_x.value()) {
                (Some(db), Some(da_x)) => {
                    Some(builder.add_op(CoreSemanticOp::Add, &[db, da_x])?[0])
                }
                (db, da_x) => db.or(da_x),
            };
        }
        let Some(right_hand_side) = right_hand_side else {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        };
        let mut operands = vec![right_hand_side];
        operands.extend_from_slice(&request.primal_inputs()[1..]);
        let dx = builder.add_extension_with_subprograms(
            request.op().clone_arc(),
            &operands,
            request.subprograms(),
        )?[0];
        Ok(SemanticLinearizeResult::new([AdValue::Value(dx)], []))
    }
}

impl SemanticLinearTransposeRule for SolveRule {
    fn family_id(&self) -> &'static str {
        FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs().with_all_outputs()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let role = SemanticAdRuleRole::LinearTranspose;
        let active = request.active_inputs();
        let mut result = vec![AdValue::Absent; active.len()];
        let Some(cotangent) = request.cotangent_outputs()[0].value() else {
            return Ok(result.into());
        };
        let operator = &request.subprograms()[0];
        let operator_inputs = (1..active.len())
            .map(|input| request.primal_input_value(input))
            .collect::<Result<Vec<_>, _>>()?;

        let adjoint = adjoint_operator(request.subprogram_ad(), operator).map_err(failed(role))?;
        let solution = match adjoint {
            Some(adjoint) => {
                let op = Solve {
                    operator_parameters: operator_inputs.len(),
                };
                let mut operands = vec![cotangent];
                operands.extend(&operator_inputs);
                builder.add_extension_with_subprograms(Arc::new(op), &operands, &[adjoint])?[0]
            }
            None => cotangent,
        };
        if active[0] {
            result[0] = AdValue::Value(solution);
        }
        if active[1..].contains(&true) {
            let mut operator_active = active.to_vec();
            operator_active[0] = false;
            let pullback = request
                .subprogram_ad()
                .vjp(operator, &operator_active, &[true])
                .map_err(failed(role))?;
            let mut inputs = vec![request.primal_output_value(0)?];
            inputs.extend(&operator_inputs);
            let cotangents =
                apply_derivative(builder, pullback, &inputs, &[solution]).map_err(failed(role))?;
            result[1..].copy_from_slice(&cotangents[1..]);
        }
        Ok(result.into())
    }
}

fn ad_context() -> AdContext {
    let rules = SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(SolveRule))
        .unwrap()
        .with_linear_transpose(Arc::new(SolveRule))
        .unwrap();
    AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap()
}

trait Scalar: TensorScalar + std::ops::Add<Output = Self> + std::fmt::Debug {
    fn of(value: Complex64) -> Self;
    fn wide(self) -> Complex64;
}

impl Scalar for f64 {
    fn of(value: Complex64) -> Self {
        value.re
    }
    fn wide(self) -> Complex64 {
        self.into()
    }
}

impl Scalar for Complex64 {
    fn of(value: Complex64) -> Self {
        value
    }
    fn wide(self) -> Complex64 {
        self
    }
}

type Values = Vec<Complex64>;

/// Deterministic entries of magnitude below 0.75; real for `f64`.
fn sample<T: Scalar>(len: usize, seed: usize) -> Values {
    (0..len)
        .map(|k| {
            let part = |shift: usize| ((k * 7 + seed * 3 + shift) % 11) as f64 / 10.0 - 0.5;
            T::of(Complex64::new(part(0), part(4))).wide()
        })
        .collect()
}

/// A matrix with row and column sums of magnitudes at most 3/4.
fn matrix<T: Scalar>(seed: usize) -> Values {
    sample::<T>(N * N, seed)
        .into_iter()
        .map(|value| value / N as f64)
        .collect()
}

/// `(x, theta) -> C theta (theta x)`, quadratic in `theta`. `C` is captured.
fn operator<T: Scalar>() -> RecordedProgram {
    TraceContext::record(&[(T::dtype(), 2), (T::dtype(), 2)], |trace, inputs| {
        let capture = matrix::<T>(9).into_iter().map(T::of).collect();
        let capture = trace.from_vec_col_major(vec![N, N], capture)?;
        let (x, theta) = (&inputs[0], &inputs[1]);
        Ok(vec![capture.matmul(&theta.matmul(&theta.matmul(x)?)?)?])
    })
    .unwrap()
}

/// `(b, theta, C) -> x`, or `sum |x|^2` with `loss`.
fn program<T: Scalar>(loss: bool) -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let inputs: Vec<_> = shapes()
        .iter()
        .map(|shape| {
            let extents = shape.iter().map(|&extent| extent.into());
            builder
                .input(ProgramInputSpec::new(T::dtype(), extents))
                .unwrap()
        })
        .collect();
    let op = Solve {
        operator_parameters: 1,
    };
    let mut output = builder
        .add_extension_with_subprograms(
            Arc::new(op),
            &inputs,
            &[operator::<T>().subprogram().clone()],
        )
        .unwrap()[0];
    if loss {
        let conjugate = builder.add_op(CoreSemanticOp::Conj, &[output]).unwrap()[0];
        let square = builder
            .add_op(CoreSemanticOp::Mul, &[conjugate, output])
            .unwrap()[0];
        let sum = CoreSemanticOp::ReduceSum { axes: vec![0, 1] };
        output = builder.add_op(sum, &[square]).unwrap()[0];
    }
    builder.finish(&[output]).unwrap()
}

fn shapes() -> [Vec<usize>; 3] {
    [vec![N, 1], vec![N, N], vec![N, N]]
}

/// A point, or a direction, in `(b, theta, C)`.
fn point<T: Scalar>(seed: usize) -> Vec<Values> {
    vec![
        sample::<T>(N, seed),
        matrix::<T>(seed + 1),
        matrix::<T>(seed + 2),
    ]
}

fn moved(point: &[Values], direction: &[Values], step: f64) -> Vec<Values> {
    point
        .iter()
        .zip(direction)
        .map(|(p, d)| p.iter().zip(d).map(|(p, d)| p + d * step).collect())
        .collect()
}

/// Run a program whose inputs have the shapes of `(b, theta, C)`, or of the
/// solution `x` for a cotangent, or are scalars.
fn run<T: Scalar>(frozen: &FrozenProgram, inputs: &[Values]) -> Vec<Values> {
    let mut engine = CpuEngine::serial();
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
    let tensors: Vec<_> = inputs
        .iter()
        .map(|values| {
            let shape = match values.len() {
                1 => vec![],
                N => vec![N, 1],
                _ => vec![N, N],
            };
            let values = values.iter().map(|&value| T::of(value)).collect();
            Tensor::from_vec_col_major(shape, values).unwrap()
        })
        .collect();
    let reads: Vec<_> = tensors.iter().map(TensorRead::from_tensor).collect();
    let compiled = GraphCompiler::new().compile_frozen_program(frozen).unwrap();
    let prepared = runtime
        .prepare(&compiled, &reads, &[engine.target()])
        .unwrap();
    runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap()
        .into_iter()
        .map(|output| {
            let tensor = output.into_tensor(&mut engine).unwrap();
            let values = tensor.as_slice::<T>().unwrap();
            values.iter().map(|value| value.wide()).collect()
        })
        .collect()
}

/// `<lhs, rhs>`, conjugating `lhs`.
fn inner(lhs: &[Values], rhs: &[Values]) -> Complex64 {
    let pairs = lhs.iter().flatten().zip(rhs.iter().flatten());
    pairs.map(|(l, r)| l.conj() * r).sum()
}

#[track_caller]
fn assert_close(actual: &[Values], expected: &[Values], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).norm() <= tolerance, "{a} is not {e}");
        }
    }
}

fn joined(parts: &[&[Values]]) -> Vec<Values> {
    parts.concat()
}

/// `(f(p + h d) - f(p - h d)) / 2h` for every output of `frozen`.
fn central_difference<T: Scalar>(
    frozen: &FrozenProgram,
    at: &[Values],
    direction: &[Values],
    rest: &[Values],
) -> Vec<Values> {
    const STEP: f64 = 1e-4;
    let side = |step| run::<T>(frozen, &joined(&[&moved(at, direction, step), rest]));
    let (plus, minus) = (side(STEP), side(-STEP));
    moved(&plus, &minus, -1.0)
        .into_iter()
        .map(|values| values.into_iter().map(|v| v / (2.0 * STEP)).collect())
        .collect()
}

/// With `A = 0` the solution is `b`, so both derivatives in `b` are the identity.
fn derivatives_in_b_are_the_identity_for_a_zero_operator<T: Scalar>() {
    let ad = ad_context();
    let source = program::<T>(false);
    let mut at = point::<T>(1);
    at[1].fill(Complex64::ZERO);
    let seed = vec![sample::<T>(N, 5)];
    let inputs = joined(&[&at, &seed]);

    let only_b = [true, false, false];
    let jvp = ad.jvp_program(&source, &only_b).unwrap();
    assert_close(&run::<T>(jvp.frozen(), &inputs), &seed, 0.0);
    let vjp = ad.vjp_program(&source, &only_b, &[true]).unwrap();
    assert_close(&run::<T>(vjp.frozen(), &inputs), &seed, 0.0);
}

/// `b`, the operator's parameter and its capture vary together, so a missing
/// `db` or `dA x` term fails.
fn jvp_matches_finite_differences<T: Scalar>() {
    let ad = ad_context();
    let source = program::<T>(false);
    let (at, all) = (point::<T>(1), point::<T>(4));
    for active in [[true; 3], [true, true, false], [false, true, false]] {
        let mut direction = all.clone();
        for (values, _) in direction.iter_mut().zip(active).filter(|(_, a)| !a) {
            values.fill(Complex64::ZERO);
        }
        let seeds: Vec<_> = all.iter().zip(active).filter(|(_, a)| *a).collect();
        let seeds: Vec<_> = seeds
            .into_iter()
            .map(|(values, _)| values.clone())
            .collect();
        let jvp = ad.jvp_program(&source, &active).unwrap();
        let actual = run::<T>(jvp.frozen(), &joined(&[&at, &seeds]));
        let expected = central_difference::<T>(&source, &at, &direction, &[]);
        assert_close(&actual, &expected, 1e-7);
    }
}

/// `<ct, J v> = <J^H ct, v>` for a non-Hermitian operator.
fn vjp_is_the_adjoint_of_jvp<T: Scalar>() {
    let ad = ad_context();
    let source = program::<T>(false);
    let (at, direction) = (point::<T>(1), point::<T>(4));
    let cotangent = vec![sample::<T>(N, 8)];
    let jvp = ad.jvp_program(&source, &[true; 3]).unwrap();
    let vjp = ad.vjp_program(&source, &[true; 3], &[true]).unwrap();
    let tangent = run::<T>(jvp.frozen(), &joined(&[&at, &direction]));
    let cotangents = run::<T>(vjp.frozen(), &joined(&[&at, &cotangent]));
    let (lhs, rhs) = (inner(&cotangent, &tangent), inner(&cotangents, &direction));
    assert!(lhs.norm() > 1e-2, "the test must not compare zeros: {lhs}");
    assert!((lhs - rhs).norm() < 1e-13, "{lhs} is not {rhs}");
}

/// The JVP of the gradient of `sum |x|^2` against differences of the gradient.
fn hvp_matches_finite_differences<T: Scalar>() {
    let ad = ad_context();
    let source = program::<T>(true);
    let (at, direction) = (point::<T>(1), point::<T>(4));
    let one = vec![vec![Complex64::ONE]];
    let gradient = ad.vjp_program(&source, &[true; 3], &[true]).unwrap();
    let hvp = ad
        .jvp_program(gradient.frozen(), &[true, true, true, false])
        .unwrap();
    let actual = run::<T>(hvp.frozen(), &joined(&[&at, &one, &direction]));
    let expected = central_difference::<T>(gradient.frozen(), &at, &direction, &one);
    assert_close(&actual, &expected, 1e-6);
}

macro_rules! real_and_complex {
    ($($name:ident),* $(,)?) => {
        mod real {
            $(#[test] fn $name() { super::$name::<f64>(); })*
        }
        mod complex {
            $(#[test] fn $name() { super::$name::<num_complex::Complex64>(); })*
        }
    };
}

real_and_complex!(
    derivatives_in_b_are_the_identity_for_a_zero_operator,
    jvp_matches_finite_differences,
    vjp_is_the_adjoint_of_jvp,
    hvp_matches_finite_differences,
);

/// The transforms of the operator go through the context's cache: the solve is
/// one entry, the adjoint and the parameter pullback of the operator two more.
#[test]
fn sub_program_transforms_are_cached_in_the_context() {
    let ad = ad_context();
    let source = program::<f64>(false);
    ad.vjp_program(&source, &[true; 3], &[true]).unwrap();
    assert_eq!(ad.ad_transform_cache_stats().unwrap().entries, 3);
}
