// A transpose rule that derives its pullback from its linearization through
// the active rule set (tenferro-rs#3231, F4 of #2691).
//
// The family `negmul` computes `y = -(a * x)`. Its linearization is
// `dy = neg(da * x + a * dx)`, where `neg` is a second extension family with
// its own hand-written rules. The `negmul` transpose rule builds that tangent
// map as a sub-program, transposes it with `semantic_vjp` and the rule set the
// request carries, and imports the result. A twin family `negmul-hand`
// computes the same value with a hand-written transpose, the reference.

use std::any::Any;
use std::hash::Hasher;
use std::sync::Arc;

use num_complex::Complex64;
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRuleSet,
    SemanticLinearTransposeRequest, SemanticLinearTransposeRule, SemanticLinearizeRequest,
    SemanticLinearizeResult, SemanticLinearizeRule,
};
use tenferro_ad::semantic_transform::{semantic_vjp, SemanticAdTransformError};
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    apply, define_extension_runtime, execute_fusible_body, ExtensionAliasDeclaration,
    ExtensionEffectDeclaration, ExtensionOp, ExtensionShapeContext,
};
use tenferro_runtime::program::{
    CoreSemanticOp, ProgramImport, ProgramInputSpec, ProgramValue, SemanticProgramBuilder,
};
use tenferro_runtime::{
    DType, ExecutionEngine, ExtensionExecutionContext, GraphCompiler, Runtime, SymDim, Tensor,
    TensorRead, TraceContext, TracedTensor,
};
use tenferro_tensor::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};
use tenferro_tensor::Engine;

const NEG: &str = "tenferro-ad.test.f4-neg.v1";
const NEGMUL: &str = "tenferro-ad.test.f4-negmul.v1";
const NEGMUL_HAND: &str = "tenferro-ad.test.f4-negmul-hand.v1";
const LEN: usize = 4;

macro_rules! elementwise_op {
    ($name:ident, $family:expr, $inputs:expr, $body:expr) => {
        #[derive(Clone, Debug)]
        struct $name;

        impl ExtensionOp for $name {
            fn family_id(&self) -> &'static str {
                $family
            }

            fn payload_hash(&self, state: &mut dyn Hasher) {
                state.write_u8(0);
            }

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
                $inputs
            }

            fn output_count(&self) -> usize {
                1
            }

            fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
                ExtensionEffectDeclaration::Declared(&[])
            }

            fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
                ExtensionAliasDeclaration::AllFresh
            }

            fn infer_output_meta(
                &self,
                ctx: &mut ExtensionShapeContext<'_>,
            ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
                Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
            }

            fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
                Some($body(dtype))
            }
        }
    };
}

fn neg_body(dtype: DType) -> ElementwiseFusionPlan {
    ElementwiseFusionPlan::new(
        dtype,
        1,
        vec![1],
        vec![ElementwiseFusionInst::new(
            ElementwiseFusionOp::Negate,
            vec![0],
        )],
    )
}

fn negmul_body(dtype: DType) -> ElementwiseFusionPlan {
    ElementwiseFusionPlan::new(
        dtype,
        2,
        vec![3],
        vec![
            ElementwiseFusionInst::new(ElementwiseFusionOp::Multiply, vec![0, 1]),
            ElementwiseFusionInst::new(ElementwiseFusionOp::Negate, vec![2]),
        ],
    )
}

elementwise_op!(NegOp, NEG, 1, neg_body);
elementwise_op!(NegMulOp, NEGMUL, 2, negmul_body);
elementwise_op!(NegMulHandOp, NEGMUL_HAND, 2, negmul_body);

fn execute_neg<B: Engine + ?Sized>(
    op: &NegOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    execute_fusible_body(op, inputs, context.backend_mut())
}

fn execute_negmul<B: Engine + ?Sized>(
    op: &NegMulOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    execute_fusible_body(op, inputs, context.backend_mut())
}

fn execute_negmul_hand<B: Engine + ?Sized>(
    op: &NegMulHandOp,
    inputs: &[TensorRead<'_>],
    context: &mut ExtensionExecutionContext<'_, B>,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    execute_fusible_body(op, inputs, context.backend_mut())
}

mod neg_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = NegRuntime,
        family_id = NEG,
        op_type = NegOp,
        execute_reads = execute_neg,
    }
}

mod negmul_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = NegMulRuntime,
        family_id = NEGMUL,
        op_type = NegMulOp,
        execute_reads = execute_negmul,
    }
}

mod negmul_hand_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = NegMulHandRuntime,
        family_id = NEGMUL_HAND,
        op_type = NegMulHandOp,
        execute_reads = execute_negmul_hand,
    }
}

/// `neg` is linear: both rules emit `neg` again.
#[derive(Debug)]
struct NegRule;

impl SemanticLinearizeRule for NegRule {
    fn family_id(&self) -> &'static str {
        NEG
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let tangent = match request.tangent_inputs()[0] {
            AdValue::Value(dx) => AdValue::Value(builder.add_extension(Arc::new(NegOp), &[dx])?[0]),
            AdValue::Absent => AdValue::Absent,
        };
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for NegRule {
    fn family_id(&self) -> &'static str {
        NEG
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::none()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let cotangent = match (request.cotangent_outputs()[0], request.active_inputs()[0]) {
            (AdValue::Value(ct), true) => {
                AdValue::Value(builder.add_extension(Arc::new(NegOp), &[ct])?[0])
            }
            _ => AdValue::Absent,
        };
        Ok(vec![cotangent].into_boxed_slice())
    }
}

/// The tangent map of `negmul`, shared by its linearization and by the
/// sub-program its transpose rule differentiates.
fn emit_negmul_tangent(
    builder: &mut SemanticProgramBuilder,
    a: ProgramValue,
    x: ProgramValue,
    da: AdValue,
    dx: AdValue,
) -> Result<AdValue, SemanticAdError> {
    let mut terms = Vec::new();
    if let AdValue::Value(da) = da {
        terms.push(builder.add_op(CoreSemanticOp::Mul, &[da, x])?[0]);
    }
    if let AdValue::Value(dx) = dx {
        terms.push(builder.add_op(CoreSemanticOp::Mul, &[a, dx])?[0]);
    }
    let Some(mut sum) = terms.first().copied() else {
        return Ok(AdValue::Absent);
    };
    for term in &terms[1..] {
        sum = builder.add_op(CoreSemanticOp::Add, &[sum, *term])?[0];
    }
    Ok(AdValue::Value(
        builder.add_extension(Arc::new(NegOp), &[sum])?[0],
    ))
}

fn negmul_linearize(
    request: SemanticLinearizeRequest<'_>,
    builder: &mut SemanticProgramBuilder,
) -> Result<SemanticLinearizeResult, SemanticAdError> {
    let [a, x] = request.primal_inputs() else {
        unreachable!("negmul has two inputs")
    };
    let tangents = request.tangent_inputs();
    let tangent = emit_negmul_tangent(builder, *a, *x, tangents[0], tangents[1])?;
    Ok(SemanticLinearizeResult::new([tangent], []))
}

fn rule_failure(source: impl std::error::Error + Send + Sync + 'static) -> SemanticAdError {
    SemanticAdError::Rule {
        family_id: NEGMUL,
        role: SemanticAdRuleRole::LinearTranspose,
        source: Box::new(source),
    }
}

/// `negmul` with its transpose derived from the tangent map.
#[derive(Debug)]
struct NegMulRule;

impl SemanticLinearizeRule for NegMulRule {
    fn family_id(&self) -> &'static str {
        NEGMUL
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        negmul_linearize(request, builder)
    }
}

impl SemanticLinearTransposeRule for NegMulRule {
    fn family_id(&self) -> &'static str {
        NEGMUL
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let active = request.active_inputs().to_vec();
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(vec![AdValue::Absent; 2].into_boxed_slice());
        };
        if !active.contains(&true) {
            return Ok(vec![AdValue::Absent; 2].into_boxed_slice());
        }

        // Sub-program: primal inputs `a`, `x`, then one tangent input per
        // active primal input, and the tangent map as its only output.
        let mut sub = SemanticProgramBuilder::new();
        let a = sub.input(ProgramInputSpec::from_metadata(
            request.primal_input_meta(0)?.clone(),
        ))?;
        let x = sub.input(ProgramInputSpec::from_metadata(
            request.primal_input_meta(1)?.clone(),
        ))?;
        let mut tangents = [AdValue::Absent; 2];
        for (index, tangent) in tangents.iter_mut().enumerate() {
            if active[index] {
                let metadata = request.primal_input_meta(index)?.clone();
                *tangent = AdValue::Value(sub.input(ProgramInputSpec::from_metadata(metadata))?);
            }
        }
        let AdValue::Value(dy) = emit_negmul_tangent(&mut sub, a, x, tangents[0], tangents[1])?
        else {
            unreachable!("an active input yields a tangent")
        };
        let sub = sub.finish(&[dy]).map_err(rule_failure)?;
        let sub_inputs = sub.program.inputs().to_vec();

        // Transpose the tangent map with the rule set that dispatched us.
        let mut sub_active = vec![false, false];
        sub_active.extend(std::iter::repeat_n(true, sub_inputs.len() - 2));
        let vjp =
            semantic_vjp(&sub, &sub_active, &[true], request.rule_set()).map_err(|error| {
                match error {
                    SemanticAdTransformError::Extension(error) => error,
                    other => rule_failure(other),
                }
            })?;

        // Import the cotangents, landing the primal and seed inputs on the
        // destination values.
        let derivative = vjp.frozen();
        let derivative_inputs = derivative.program.inputs();
        let seed_index = vjp.derivative_input_indices()[0].expect("the output seed is active");
        let input_map = [
            (derivative_inputs[0], request.primal_input_value(0)?),
            (derivative_inputs[1], request.primal_input_value(1)?),
            (derivative_inputs[seed_index], cotangent),
        ];
        let mut roots = Vec::new();
        let mut slots = [None; 2];
        let mut tangent_input = 2;
        for (index, slot) in slots.iter_mut().enumerate() {
            if active[index] {
                let output = vjp.derivative_output_indices()[tangent_input]
                    .expect("an active tangent input has a cotangent");
                *slot = Some(roots.len());
                roots.push(derivative.program.outputs()[output]);
                tangent_input += 1;
            }
        }
        let imported = builder.import(ProgramImport {
            program: &derivative.program,
            bindings: None,
            roots: &roots,
            input_map: &input_map,
        })?;
        Ok(slots
            .iter()
            .map(|slot| {
                slot.map_or(AdValue::Absent, |root| {
                    AdValue::Value(imported.roots()[root])
                })
            })
            .collect())
    }
}

/// The reference: the same map with a hand-written transpose,
/// `ct_a = conj(x) * -ct`, `ct_x = conj(a) * -ct`.
#[derive(Debug)]
struct NegMulHandRule;

impl SemanticLinearizeRule for NegMulHandRule {
    fn family_id(&self) -> &'static str {
        NEGMUL_HAND
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        negmul_linearize(request, builder)
    }
}

impl SemanticLinearTransposeRule for NegMulHandRule {
    fn family_id(&self) -> &'static str {
        NEGMUL_HAND
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::all_inputs()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let AdValue::Value(cotangent) = request.cotangent_outputs()[0] else {
            return Ok(vec![AdValue::Absent; 2].into_boxed_slice());
        };
        let negated = builder.add_op(CoreSemanticOp::Neg, &[cotangent])?[0];
        let mut result = Vec::with_capacity(2);
        for (index, other) in [1, 0].into_iter().enumerate() {
            if request.active_inputs()[index] {
                let coefficient =
                    builder.add_op(CoreSemanticOp::Conj, &[request.primal_input_value(other)?])?[0];
                result.push(AdValue::Value(
                    builder.add_op(CoreSemanticOp::Mul, &[negated, coefficient])?[0],
                ));
            } else {
                result.push(AdValue::Absent);
            }
        }
        Ok(result.into_boxed_slice())
    }
}

fn rules(with_neg_transpose: bool) -> SemanticExtensionRuleSet {
    let mut rules = SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(NegRule))
        .unwrap()
        .with_linearize(Arc::new(NegMulRule))
        .unwrap()
        .with_linear_transpose(Arc::new(NegMulRule))
        .unwrap()
        .with_linearize(Arc::new(NegMulHandRule))
        .unwrap()
        .with_linear_transpose(Arc::new(NegMulHandRule))
        .unwrap();
    if with_neg_transpose {
        rules.register_linear_transpose(Arc::new(NegRule)).unwrap();
    }
    rules
}

fn ad_context() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(rules(true))
        .unwrap()
        .build()
        .unwrap()
}

fn runtime(engine: &CpuEngine) -> Runtime {
    let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(engine).unwrap())
        .unwrap();
    builder
        .install_extension_module(
            neg_runtime::extension_module::<CpuEngine>(engine_id.clone()).unwrap(),
        )
        .unwrap();
    builder
        .install_extension_module(
            negmul_runtime::extension_module::<CpuEngine>(engine_id.clone()).unwrap(),
        )
        .unwrap();
    builder
        .install_extension_module(
            negmul_hand_runtime::extension_module::<CpuEngine>(engine_id).unwrap(),
        )
        .unwrap();
    builder.build().unwrap()
}

/// Compile and run `outputs` with `inputs` bound to the trace inputs.
fn evaluate(
    outputs: &[&TracedTensor],
    trace_inputs: &[&TracedTensor],
    inputs: &[Tensor],
) -> Vec<Tensor> {
    let mut engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let program = GraphCompiler::new().compile(outputs, trace_inputs).unwrap();
    let reads: Vec<_> = inputs.iter().map(TensorRead::from_tensor).collect();
    let target = engine.target();
    let prepared = runtime
        .prepare(&program, &reads, std::slice::from_ref(&target))
        .unwrap();
    runtime
        .run(&mut [&mut engine], &prepared, &reads)
        .unwrap()
        .into_iter()
        .map(|output| output.into_tensor(&mut engine).unwrap())
        .collect()
}

/// Scalars the test runs in: `f64` and `Complex64`.
trait Scalar: tenferro_runtime::TensorScalar + Copy + std::fmt::Debug {
    const DTYPE: DType;
    fn sample(seed: usize) -> Self;
    /// `conj(self) * other`.
    fn inner(self, other: Self) -> Complex64;
    fn distance(self, other: Self) -> f64;
}

impl Scalar for f64 {
    const DTYPE: DType = DType::F64;
    fn sample(seed: usize) -> Self {
        0.25 * seed as f64 - 0.6 + 0.01 * (seed % 3) as f64
    }
    fn inner(self, other: Self) -> Complex64 {
        Complex64::new(self * other, 0.0)
    }
    fn distance(self, other: Self) -> f64 {
        (self - other).abs()
    }
}

impl Scalar for Complex64 {
    const DTYPE: DType = DType::C64;
    fn sample(seed: usize) -> Self {
        Complex64::new(0.3 * seed as f64 - 0.5, 0.2 - 0.15 * (seed % 5) as f64)
    }
    fn inner(self, other: Self) -> Complex64 {
        self.conj() * other
    }
    fn distance(self, other: Self) -> f64 {
        (self - other).norm()
    }
}

fn vector<T: Scalar>(offset: usize) -> Vec<T> {
    (0..LEN)
        .map(|index| T::sample(offset + 3 * index))
        .collect()
}

fn values<T: Scalar>(tensor: &Tensor) -> Vec<T> {
    tensor.as_slice::<T>().unwrap().to_vec()
}

fn dot<T: Scalar>(lhs: &[T], rhs: &[T]) -> Complex64 {
    lhs.iter().zip(rhs).map(|(l, r)| l.inner(*r)).sum()
}

/// VJP against the hand-written transpose, and `<Δ, J·δ> = <Jᵀ·Δ, δ>`, for
/// each primal input.
fn derived_transpose_matches_hand_written<T: Scalar>() {
    let ctx = ad_context();
    let trace = TraceContext::new();
    let a = trace.input_concrete_shape(T::DTYPE, &[LEN]).unwrap();
    let x = trace.input_concrete_shape(T::DTYPE, &[LEN]).unwrap();
    let cotangent = vector::<T>(11);
    let tangent = vector::<T>(17);
    let ct = trace
        .from_vec_col_major(vec![LEN], cotangent.clone())
        .unwrap();
    let dt = trace
        .from_vec_col_major(vec![LEN], tangent.clone())
        .unwrap();

    let derived = apply(Arc::new(NegMulOp), &[&a, &x]).unwrap().remove(0);
    let hand = apply(Arc::new(NegMulHandOp), &[&a, &x]).unwrap().remove(0);
    let mut outputs = Vec::new();
    for wrt in [&a, &x] {
        outputs.push(ctx.vjp(&derived, wrt, &ct).unwrap());
        outputs.push(ctx.vjp(&hand, wrt, &ct).unwrap());
        outputs.push(ctx.jvp(&derived, wrt, &dt).unwrap());
    }
    let output_refs: Vec<_> = outputs.iter().collect();
    let results = evaluate(
        &output_refs,
        &[&a, &x],
        &[
            Tensor::from_vec_col_major(vec![LEN], vector::<T>(1)).unwrap(),
            Tensor::from_vec_col_major(vec![LEN], vector::<T>(5)).unwrap(),
        ],
    );
    for (wrt, chunk) in results.chunks(3).enumerate() {
        let derived_vjp = values::<T>(&chunk[0]);
        let hand_vjp = values::<T>(&chunk[1]);
        let jvp = values::<T>(&chunk[2]);
        for (derived, hand) in derived_vjp.iter().zip(&hand_vjp) {
            assert!(
                derived.distance(*hand) <= 1.0e-12,
                "input {wrt}: {derived:?} vs {hand:?}"
            );
        }
        let lhs = dot(&cotangent, &jvp);
        let rhs = dot(&derived_vjp, &tangent);
        assert!((lhs - rhs).norm() <= 1.0e-12, "input {wrt}: {lhs} vs {rhs}");
    }
}

#[test]
fn subprogram_transpose_matches_hand_written_transpose_f64() {
    derived_transpose_matches_hand_written::<f64>();
}

#[test]
fn subprogram_transpose_matches_hand_written_transpose_c64() {
    derived_transpose_matches_hand_written::<Complex64>();
}

/// `L = sum(negmul(a, x)^2) = sum(a^2 x^2)`, so `g = dL/dx = 2 a^2 x`,
/// `d(sum g)/da = 4 a x` and `jvp(g, a, da) = 4 a x da`. Both second-order
/// derivatives run through the VJP the sub-program route emitted.
#[test]
fn derived_transpose_is_differentiable_again() {
    let ctx = ad_context();
    let trace = TraceContext::new();
    let a = trace.input_concrete_shape(DType::F64, &[LEN]).unwrap();
    let x = trace.input_concrete_shape(DType::F64, &[LEN]).unwrap();
    let da_values = vector::<f64>(13);
    let da = trace
        .from_vec_col_major(vec![LEN], da_values.clone())
        .unwrap();

    let y = apply(Arc::new(NegMulOp), &[&a, &x]).unwrap().remove(0);
    let loss = y.mul(&y).unwrap().reduce_sum(None).unwrap();
    let g = ctx.grad(&loss, &x).unwrap();
    let grad_grad = ctx.grad(&g.reduce_sum(None).unwrap(), &a).unwrap();
    let jvp_grad = ctx.jvp(&g, &a, &da).unwrap();

    let a_values = vector::<f64>(1);
    let x_values = vector::<f64>(5);
    let results = evaluate(
        &[&g, &grad_grad, &jvp_grad],
        &[&a, &x],
        &[
            Tensor::from_vec_col_major(vec![LEN], a_values.clone()).unwrap(),
            Tensor::from_vec_col_major(vec![LEN], x_values.clone()).unwrap(),
        ],
    );
    for index in 0..LEN {
        let (a, x, da) = (a_values[index], x_values[index], da_values[index]);
        let expected = [2.0 * a * a * x, 4.0 * a * x, 4.0 * a * x * da];
        for (result, expected) in results.iter().zip(expected) {
            let actual = result.as_slice::<f64>().unwrap()[index];
            assert!(
                (actual - expected).abs() <= 1.0e-12,
                "{actual} vs {expected}"
            );
        }
    }
}

/// One `negmul` operation over two `[LEN]` inputs, as a frozen program.
fn negmul_program() -> tenferro_runtime::program::FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let a = builder
        .input(ProgramInputSpec::new(DType::F64, [LEN.into()]))
        .unwrap();
    let x = builder
        .input(ProgramInputSpec::new(DType::F64, [LEN.into()]))
        .unwrap();
    let y = builder.add_extension(Arc::new(NegMulOp), &[a, x]).unwrap()[0];
    builder.finish(&[y]).unwrap()
}

/// The sub-program holds a `neg` op; without `neg`'s transpose rule the
/// derived transpose fails with `MissingRule` naming `neg`.
#[test]
fn missing_rule_inside_the_subprogram_names_the_family() {
    let error = semantic_vjp(&negmul_program(), &[true, true], &[true], &rules(false))
        .expect_err("neg has no transpose rule");
    match error {
        SemanticAdTransformError::Extension(SemanticAdError::MissingRule { family_id, role }) => {
            assert_eq!(family_id, NEG);
            assert_eq!(role, SemanticAdRuleRole::LinearTranspose);
        }
        other => panic!("expected MissingRule for {NEG}, got {other:?}"),
    }
}

/// An inactive input gets no cotangent and no operation computes one: with
/// only `x` active the derivative is `neg(ct)` times `a` (real, so no
/// conjugate), with no product against `x`.
#[test]
fn inactive_inputs_get_no_cotangent_ops() {
    let rules = rules(true);
    let both = semantic_vjp(&negmul_program(), &[true, true], &[true], &rules).unwrap();
    let only_x = semantic_vjp(&negmul_program(), &[false, true], &[true], &rules).unwrap();
    assert!(only_x.derivative_output_indices()[0].is_none());
    assert!(only_x.derivative_output_indices()[1].is_some());
    let count = |program: &tenferro_ad::semantic_transform::SemanticAdProgram| {
        program.frozen().program.operations().count()
    };
    assert_eq!(count(&only_x), 2, "{:?}", only_x.frozen());
    assert_eq!(count(&both), 3, "{:?}", both.frozen());
}
