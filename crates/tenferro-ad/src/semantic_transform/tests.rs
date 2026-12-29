//! The reverse-mode program as the rules emit it, before dead-op pruning
//! (tenferro-rs#2783): an inactive input gets no operation at all.

use std::any::Any;
use std::hash::Hasher;
use std::sync::{Arc, Mutex};

use tenferro_ops::ext_op::{ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionOp};
use tenferro_ops::{ExtensionShapeContext, SymDim};

use super::*;
use crate::semantic_extension::{
    ResidualSpec, SemanticLinearTransposeRequest, SemanticLinearTransposeRule,
    SemanticLinearizeRequest, SemanticLinearizeResult, SemanticLinearizeRule,
};

/// The variant name of a core operation, without its payload.
fn op_name(op: SemanticOpRef<'_>) -> String {
    match op {
        SemanticOpRef::Core(op) => format!("{op:?}")
            .split(|c: char| !c.is_alphanumeric())
            .next()
            .unwrap_or_default()
            .to_owned(),
        SemanticOpRef::Extension(op) => op.family_id().to_owned(),
        _ => "unknown".to_owned(),
    }
}

/// Every operation of the emitted reverse-mode program for `source`, in
/// emission order, with no pruning; the first `source_ops` are the imported
/// primal operations and are dropped after checking their count.
fn emitted_vjp_ops(
    source: &FrozenProgram,
    active_inputs: &[bool],
    rules: &SemanticExtensionRuleSet,
) -> Vec<String> {
    let source_ops = source.program.operations().count();
    let emitted = emit_semantic_vjp(
        source,
        active_inputs,
        &[true],
        SubprogramAd::new(rules, None),
        &[],
    )
    .unwrap();
    let produced: Vec<bool> = emitted
        .outputs
        .iter()
        .map(|value| matches!(value, AdValue::Value(_)))
        .collect();
    assert_eq!(produced, active_inputs, "one cotangent per active input");
    let outputs: Vec<_> = emitted.outputs.iter().filter_map(|v| v.value()).collect();
    let program = emitted.builder.finish(&outputs).unwrap();
    let names: Vec<_> = program
        .program
        .operations()
        .map(|operation| op_name(operation.op()))
        .collect();
    let source_names: Vec<_> = source
        .program
        .operations()
        .map(|operation| op_name(operation.op()))
        .collect();
    assert_eq!(names[..source_ops], source_names[..], "imported primal ops");
    names[source_ops..].to_vec()
}

fn core_source(op: &CoreSemanticOp, dtype: DType, arity: usize) -> FrozenProgram {
    let mut builder = SemanticProgramBuilder::new();
    let inputs: Vec<_> = (0..arity)
        .map(|_| {
            builder
                .input(ProgramInputSpec::new(dtype, [DimExpr::Const(3)]))
                .unwrap()
        })
        .collect();
    let output = builder.add_op(op.clone(), &inputs).unwrap()[0];
    builder.finish(&[output]).unwrap()
}

fn core_vjp_ops(op: CoreSemanticOp, dtype: DType, active_inputs: &[bool]) -> Vec<String> {
    let source = core_source(&op, dtype, active_inputs.len());
    emitted_vjp_ops(&source, active_inputs, &SemanticExtensionRuleSet::new())
}

/// For each multi-input rule and each single active input, the emitted program
/// holds exactly the active side's operations. The all-active row shows the
/// other side's operations, which a one-active mask must not emit.
#[test]
fn single_active_input_emits_only_its_own_cotangent_ops() {
    const T: bool = true;
    const F: bool = false;
    // Tie split of `maximum`/`minimum` for one side: zero, select, one, 1 + 1,
    // divide by two, select.
    const TIE: [&str; 8] = [
        "Constant",
        "BroadcastInDim",
        "Select",
        "Constant",
        "BroadcastInDim",
        "Add",
        "Div",
        "Select",
    ];
    let pow_lhs = ["Constant", "BroadcastInDim", "Sub", "Pow", "Mul", "Mul"];
    let pow_rhs = ["Log", "Mul", "Mul"];
    let clamp_mask = [
        "Compare",
        "Compare",
        "Constant",
        "BroadcastInDim",
        "Select",
        "Select",
    ];
    let cases: Vec<(CoreSemanticOp, DType, Vec<bool>, Vec<&str>)> = vec![
        (CoreSemanticOp::Sub, DType::F64, vec![T, F], vec![]),
        (CoreSemanticOp::Sub, DType::F64, vec![F, T], vec!["Neg"]),
        (CoreSemanticOp::Sub, DType::F64, vec![T, T], vec!["Neg"]),
        (CoreSemanticOp::Mul, DType::F64, vec![T, F], vec!["Mul"]),
        (CoreSemanticOp::Mul, DType::F64, vec![F, T], vec!["Mul"]),
        (
            CoreSemanticOp::Mul,
            DType::F64,
            vec![T, T],
            vec!["Mul", "Mul"],
        ),
        (
            CoreSemanticOp::Mul,
            DType::C64,
            vec![T, F],
            vec!["Conj", "Mul"],
        ),
        (
            CoreSemanticOp::Mul,
            DType::C64,
            vec![F, T],
            vec!["Conj", "Mul"],
        ),
        (CoreSemanticOp::Div, DType::F64, vec![T, F], vec!["Div"]),
        (
            CoreSemanticOp::Div,
            DType::F64,
            vec![F, T],
            vec!["Mul", "Div", "Div", "Neg"],
        ),
        (
            CoreSemanticOp::Div,
            DType::F64,
            vec![T, T],
            vec!["Div", "Mul", "Div", "Div", "Neg"],
        ),
        (
            CoreSemanticOp::Div,
            DType::C64,
            vec![T, F],
            vec!["Conj", "Div"],
        ),
        (
            CoreSemanticOp::Div,
            DType::C64,
            vec![F, T],
            vec!["Conj", "Conj", "Mul", "Div", "Div", "Neg"],
        ),
        (
            CoreSemanticOp::Div,
            DType::C64,
            vec![T, T],
            vec!["Conj", "Div", "Conj", "Mul", "Div", "Div", "Neg"],
        ),
        (
            CoreSemanticOp::Div,
            DType::C32,
            vec![T, F],
            vec!["Conj", "Div"],
        ),
        (
            CoreSemanticOp::Div,
            DType::C32,
            vec![F, T],
            vec!["Conj", "Conj", "Mul", "Div", "Div", "Neg"],
        ),
        (
            CoreSemanticOp::Div,
            DType::C32,
            vec![T, T],
            vec!["Conj", "Div", "Conj", "Mul", "Div", "Div", "Neg"],
        ),
        (
            CoreSemanticOp::Pow,
            DType::F64,
            vec![T, F],
            pow_lhs.to_vec(),
        ),
        (
            CoreSemanticOp::Pow,
            DType::F64,
            vec![F, T],
            pow_rhs.to_vec(),
        ),
        (
            CoreSemanticOp::Pow,
            DType::F64,
            vec![T, T],
            [pow_lhs.as_slice(), pow_rhs.as_slice()].concat(),
        ),
        (
            CoreSemanticOp::Maximum,
            DType::F64,
            vec![T, F],
            [["Compare", "Compare"].as_slice(), &TIE].concat(),
        ),
        (
            CoreSemanticOp::Maximum,
            DType::F64,
            vec![F, T],
            [["Compare", "Compare"].as_slice(), &TIE].concat(),
        ),
        (
            CoreSemanticOp::Maximum,
            DType::F64,
            vec![T, T],
            [["Compare", "Compare"].as_slice(), &TIE, &TIE].concat(),
        ),
        (
            CoreSemanticOp::Minimum,
            DType::F64,
            vec![F, T],
            [["Compare", "Compare"].as_slice(), &TIE].concat(),
        ),
        (
            CoreSemanticOp::Clamp,
            DType::F64,
            vec![T, F, F],
            clamp_mask.to_vec(),
        ),
        (
            CoreSemanticOp::Clamp,
            DType::F64,
            vec![F, T, F],
            clamp_mask.to_vec(),
        ),
        (
            CoreSemanticOp::Clamp,
            DType::F64,
            vec![F, F, T],
            vec!["Maximum", "Compare", "Constant", "BroadcastInDim", "Select"],
        ),
    ];
    let complex_pow_cases = [
        (
            vec![T, F],
            vec![
                "Constant",
                "BroadcastInDim",
                "Sub",
                "Pow",
                "Mul",
                "Conj",
                "Mul",
            ],
        ),
        (vec![F, T], vec!["Log", "Mul", "Conj", "Mul"]),
    ];
    for (active, expected) in complex_pow_cases {
        assert_eq!(
            core_vjp_ops(CoreSemanticOp::Pow, DType::C64, &active),
            expected
        );
    }
    assert_eq!(
        core_vjp_ops(CoreSemanticOp::Minimum, DType::F64, &[T, F]),
        [["Compare", "Compare"].as_slice(), &TIE].concat(),
    );
    let mismatches: Vec<String> = cases
        .into_iter()
        .filter_map(|(op, dtype, active, expected)| {
            let actual = core_vjp_ops(op.clone(), dtype, &active);
            (actual != expected).then(|| {
                format!("{op:?} {dtype:?} {active:?}: emitted {actual:?}, want {expected:?}")
            })
        })
        .collect();
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

const FALLBACK_FAMILY: &str = "tenferro-ad.semantic-transform-fallback-test.v1";

#[test]
fn clamp_jvp_emits_only_present_tangent_masks() {
    let mask_ops = [
        "Compare",
        "Compare",
        "Constant",
        "BroadcastInDim",
        "Select",
        "Select",
    ];
    let upper_ops = ["Maximum", "Compare", "Constant", "BroadcastInDim", "Select"];
    for present in [
        [false, false, false],
        [true, false, false],
        [false, true, false],
        [false, false, true],
        [true, true, true],
    ] {
        let mut builder = SemanticProgramBuilder::new();
        let mut input = || {
            builder
                .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
                .unwrap()
        };
        let primals = [input(), input(), input()];
        let primal_outputs = [input()];
        let tangents = present.map(|active| {
            if active {
                AdValue::Value(input())
            } else {
                AdValue::Absent
            }
        });
        let result = linearize_core(
            &CoreSemanticOp::Clamp,
            &primals,
            &primal_outputs,
            &tangents,
            &mut builder,
        )
        .unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].value().is_some(), present.iter().any(|&v| v));
        let outputs: Vec<_> = result.iter().filter_map(|value| value.value()).collect();
        // Builder::finish does not prune: unused masks from absent tangents
        // would still appear in this sequence.
        let program = builder.finish(&outputs).unwrap();
        let emitted: Vec<_> = program
            .program
            .operations()
            .map(|operation| op_name(operation.op()))
            .collect();
        let mut expected = Vec::new();
        for (index, &active) in present.iter().enumerate() {
            if active {
                expected.extend_from_slice(if index == 2 { &upper_ops } else { &mask_ops });
            }
        }
        expected.extend(std::iter::repeat_n(
            "Add",
            present.iter().filter(|&&v| v).count().saturating_sub(1),
        ));
        assert_eq!(emitted, expected, "tangent presence {present:?}");
    }
}

#[test]
fn no_active_inputs_emit_no_cotangent_ops() {
    for op in [
        CoreSemanticOp::Sub,
        CoreSemanticOp::Mul,
        CoreSemanticOp::Div,
        CoreSemanticOp::Pow,
        CoreSemanticOp::Maximum,
        CoreSemanticOp::Minimum,
    ] {
        assert!(
            core_vjp_ops(op.clone(), DType::F64, &[false, false]).is_empty(),
            "{op:?}"
        );
    }
    assert!(core_vjp_ops(CoreSemanticOp::Clamp, DType::F64, &[false, false, false]).is_empty());
}

/// A two-input extension with a linearize and a transpose rule but no direct
/// VJP, so reverse mode takes the linearize-then-transpose fallback.
#[derive(Clone, Debug)]
struct PairExtension;

impl ExtensionOp for PairExtension {
    fn family_id(&self) -> &'static str {
        FALLBACK_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(1);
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
        2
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
        context: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        context.require_same_shape(0, 1)?;
        Ok(vec![(
            context.input_dtype(0)?,
            context.input_shape(0)?.to_vec(),
        )])
    }
}

/// `y = a - b` as a linear map. Records the tangent presence linearize sees
/// and the active mask the transpose sees.
#[derive(Debug, Default)]
struct PairRule {
    linearize_tangents: Mutex<Vec<Vec<bool>>>,
    transpose_active: Mutex<Vec<Vec<bool>>>,
}

impl SemanticLinearizeRule for PairRule {
    fn family_id(&self) -> &'static str {
        FALLBACK_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let present: Vec<bool> = request
            .tangent_inputs()
            .iter()
            .map(|tangent| matches!(tangent, AdValue::Value(_)))
            .collect();
        self.linearize_tangents.lock().unwrap().push(present);
        let tangent = sub_ad_values(
            builder,
            request.tangent_inputs()[0],
            request.tangent_inputs()[1],
        )?;
        Ok(SemanticLinearizeResult::new([tangent], []))
    }
}

impl SemanticLinearTransposeRule for PairRule {
    fn family_id(&self) -> &'static str {
        FALLBACK_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::none()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let active = request.active_inputs().to_vec();
        self.transpose_active.lock().unwrap().push(active.clone());
        let cotangent = request.cotangent_outputs()[0];
        let lhs = if active[0] {
            cotangent
        } else {
            AdValue::Absent
        };
        let rhs = if active[1] {
            unary_ad_value(builder, CoreSemanticOp::Neg, cotangent)?
        } else {
            AdValue::Absent
        };
        Ok(vec![lhs, rhs].into_boxed_slice())
    }
}

/// The extension fallback runs linearize with every tangent absent (only for
/// its residuals) and hands the transpose the active mask, so a one-active
/// request emits the active side's transpose ops and nothing else.
#[test]
fn extension_fallback_emits_only_active_transpose_ops() {
    let rule = Arc::new(PairRule::default());
    let rules = SemanticExtensionRuleSet::new()
        .with_linearize(rule.clone())
        .unwrap()
        .with_linear_transpose(rule.clone())
        .unwrap();
    let mut builder = SemanticProgramBuilder::new();
    let inputs: Vec<_> = (0..2)
        .map(|_| {
            builder
                .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(3)]))
                .unwrap()
        })
        .collect();
    let output = builder
        .add_extension(Arc::new(PairExtension), &inputs)
        .unwrap()[0];
    let source = builder.finish(&[output]).unwrap();

    assert_eq!(
        emitted_vjp_ops(&source, &[true, false], &rules),
        Vec::<String>::new()
    );
    assert_eq!(emitted_vjp_ops(&source, &[false, true], &rules), ["Neg"]);
    assert_eq!(
        *rule.linearize_tangents.lock().unwrap(),
        [[false, false], [false, false]],
        "linearize sees no tangent"
    );
    assert_eq!(
        *rule.transpose_active.lock().unwrap(),
        [[true, false], [false, true]],
        "transpose sees the active mask"
    );
}

/// [`PairExtension`]'s family, with a sub-program: the family's rules must not
/// see it, because they cannot account for the callee.
#[derive(Debug)]
struct CallingPair;

impl ExtensionOp for CallingPair {
    fn family_id(&self) -> &'static str {
        FALLBACK_FAMILY
    }

    fn payload_hash(&self, _: &mut dyn Hasher) {}

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other.as_any().is::<Self>()
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(CallingPair)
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

    fn subprogram_count(&self) -> usize {
        1
    }

    fn infer_subprogram_inputs(
        &self,
        _: usize,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        Ok(ctx.subprogram_outputs(0)?.to_vec())
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        ExtensionEffectDeclaration::Declared(&[])
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        ExtensionAliasDeclaration::AllFresh
    }
}

/// Records the activity and the callee each rule call receives.
#[derive(Debug, Default)]
struct CallingPairRule {
    seen: Mutex<Vec<(Vec<bool>, tenferro_runtime::program::Subprogram)>>,
}

impl SemanticLinearizeRule for CallingPairRule {
    fn family_id(&self) -> &'static str {
        FALLBACK_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        _: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let present = request
            .tangent_inputs()
            .iter()
            .map(|tangent| tangent.value().is_some())
            .collect();
        let callee = request.subprograms()[0].clone();
        self.seen.lock().unwrap().push((present, callee));
        Ok(SemanticLinearizeResult::new(
            [request.tangent_inputs()[0]],
            [],
        ))
    }
}

impl SemanticLinearTransposeRule for CallingPairRule {
    fn family_id(&self) -> &'static str {
        FALLBACK_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::none()
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        _: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let callee = request.subprograms()[0].clone();
        self.seen
            .lock()
            .unwrap()
            .push((request.active_inputs().to_vec(), callee));
        Ok(vec![AdValue::Absent; request.active_inputs().len()].into())
    }
}

#[test]
fn rules_of_an_operation_with_sub_programs_see_its_captures() {
    let rule = Arc::new(CallingPairRule::default());
    let rules = SemanticExtensionRuleSet::new()
        .with_linearize(rule.clone())
        .unwrap()
        .with_linear_transpose(rule.clone())
        .unwrap();
    let callee = tenferro_runtime::TraceContext::record(&[(DType::F64, 1)], |trace, inputs| {
        let weight = trace.from_vec_col_major(vec![1], vec![2.0_f64])?;
        Ok(vec![inputs[0].mul(&weight)?])
    })
    .unwrap();
    let mut builder = SemanticProgramBuilder::new();
    let inputs: Vec<_> = [3, 3, 1]
        .map(|extent| {
            builder
                .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(extent)]))
                .unwrap()
        })
        .into();
    let outputs = builder
        .add_extension_with_subprograms(
            Arc::new(CallingPair),
            &inputs,
            &[callee.subprogram().clone()],
        )
        .unwrap();
    let source = builder.finish(&outputs).unwrap();

    // Two operands of the payload and one capture.
    semantic_jvp(&source, &[true, false, true], &rules).unwrap();
    semantic_vjp(&source, &[false, true, true], &[true], &rules).unwrap();
    assert_eq!(
        *rule.seen.lock().unwrap(),
        [
            (vec![true, false, true], callee.subprogram().clone()),
            (vec![false, false, false], callee.subprogram().clone()),
            (vec![false, true, true], callee.subprogram().clone()),
        ]
    );
    assert!(matches!(
        semantic_jvp(&source, &[true, false], &rules),
        Err(SemanticAdTransformError::ActivityArity { .. })
    ));
}
