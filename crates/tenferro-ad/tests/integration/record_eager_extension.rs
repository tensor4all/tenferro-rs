//! `tenferro_ad::extension::record_eager_in_session` from outside the crate
//! (tenferro-rs#3232).
//!
//! The test extension selects entries of a vector at data-dependent indices.
//! The indices are an untracked `I64[k, 1]` input, so the payload holds only a
//! static setting and the output extent `k` comes from the index shape.

use std::any::Any;
use std::cell::Cell;
use std::hash::Hasher;
use std::sync::{Arc, Mutex};

use tenferro_ad::extension::{
    apply_eager, record_eager_in_session, ExtensionOp, RecordEagerExtensionError,
};
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRuleSet,
    SemanticLinearTransposeRequest, SemanticLinearTransposeRule, SemanticLinearizeRequest,
    SemanticLinearizeResult, SemanticLinearizeRule,
};
use tenferro_ad::{AdContext, EagerRuntime, EagerTensor, Error, Tensor};
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::{
    define_extension_runtime, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
    ExtensionShapeContext,
};
use tenferro_runtime::program::{CoreSemanticOp, SemanticProgramBuilder};
use tenferro_runtime::{DType, GatherConfig, ScatterConfig, ShapeExtent, SymDim};
use tenferro_tensor::TensorRead;

const SELECT_FAMILY: &str = "tenferro-ad.test.record-select.v1";
const PAIR_FAMILY: &str = "tenferro-ad.test.record-pair.v1";

thread_local! {
    // The kernel runs on the calling thread of a serial CPU engine.
    static SELECT_CALLS: Cell<usize> = const { Cell::new(0) };
}

fn select_calls() -> usize {
    SELECT_CALLS.with(Cell::get)
}

/// `y[j] = ±x[indices[j, 0]]` for a rank-1 `x`.
#[derive(Clone, Debug)]
struct SelectOp {
    /// Static setting: negate the selection.
    negate: bool,
}

impl ExtensionOp for SelectOp {
    fn family_id(&self) -> &'static str {
        SELECT_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(u8::from(self.negate));
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| other.negate == self.negate)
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
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        let indices = ctx.input_shape(1)?.to_vec();
        if ctx.input_dtype(1)? != DType::I64 || indices.len() != 2 {
            return Err(tenferro_tensor::Error::invalid_argument(
                "record-select",
                "indices",
                "indices must be I64 with shape [k, 1]",
            ));
        }
        ctx.require_equal(indices[1].clone(), SymDim::from(1_usize))?;
        Ok(vec![(ctx.input_dtype(0)?, vec![indices[0].clone()])])
    }
}

/// The kernel shared by the caller's own execution and the module's replay.
fn select_kernel(op: &SelectOp, values: &[f64], indices: &[i64]) -> Vec<f64> {
    SELECT_CALLS.with(|calls| calls.set(calls.get() + 1));
    let sign = if op.negate { -1.0 } else { 1.0 };
    indices
        .iter()
        .map(|&index| sign * values[usize::try_from(index).unwrap()])
        .collect()
}

fn execute_select(
    op: &SelectOp,
    _session: &mut dyn tenferro_tensor::Engine,
    _caches: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    let values = select_kernel(
        op,
        inputs[0].as_slice::<f64>()?,
        inputs[1].as_slice::<i64>()?,
    );
    Ok(vec![Tensor::from_vec_col_major(
        vec![values.len()],
        values,
    )?])
}

fn select_borrowed_engine_supported<B: tenferro_tensor::Engine + 'static>(_op: &SelectOp) -> bool {
    let _ = std::any::TypeId::of::<B>();
    true
}

mod select_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = SelectRuntime,
        family_id = SELECT_FAMILY,
        op_type = SelectOp,
        execute_on_borrowed_engine = execute_select,
        borrowed_engine_supported = select_borrowed_engine_supported,
    }
}

fn select_gather() -> CoreSemanticOp {
    CoreSemanticOp::Gather(GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    })
}

fn select_scatter() -> CoreSemanticOp {
    CoreSemanticOp::Scatter(ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    })
}

fn negate_flag(op: &dyn ExtensionOp) -> bool {
    op.as_any()
        .downcast_ref::<SelectOp>()
        .is_some_and(|op| op.negate)
}

/// Gather the tangent at the current indices; scatter-add the cotangent back.
/// The indices get no tangent and no cotangent.
#[derive(Debug)]
struct SelectRule;

impl SemanticLinearizeRule for SelectRule {
    fn family_id(&self) -> &'static str {
        SELECT_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let AdValue::Value(tangent) = request.tangent_inputs()[0] else {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent], []));
        };
        let indices = request.primal_inputs()[1];
        let mut selected = builder.add_op(select_gather(), &[tangent, indices])?[0];
        if negate_flag(request.op()) {
            selected = builder.add_op(CoreSemanticOp::Neg, &[selected])?[0];
        }
        Ok(SemanticLinearizeResult::new([AdValue::Value(selected)], []))
    }
}

impl SemanticLinearTransposeRule for SelectRule {
    fn family_id(&self) -> &'static str {
        SELECT_FAMILY
    }

    fn residual_mask(&self) -> ResidualSpec {
        ResidualSpec::input(1)
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let mut result = vec![AdValue::Absent; 2];
        let (true, AdValue::Value(mut cotangent)) =
            (request.active_inputs()[0], request.cotangent_outputs()[0])
        else {
            return Ok(result.into_boxed_slice());
        };
        if negate_flag(request.op()) {
            cotangent = builder.add_op(CoreSemanticOp::Neg, &[cotangent])?[0];
        }
        let indices = request.primal_input_value(1)?;
        let shape = request
            .primal_input_meta(0)?
            .shape()
            .iter()
            .map(|extent| match extent {
                ShapeExtent::Exact(dim) => Ok(dim.clone()),
                _ => Err(SemanticAdError::Unsupported {
                    family_id: SELECT_FAMILY,
                    role: SemanticAdRuleRole::LinearTranspose,
                    message: "the selected operand needs an exact shape".into(),
                }),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let zero = builder.add_op(
            CoreSemanticOp::Constant {
                dtype: DType::F64,
                bytes: 0.0_f64.to_le_bytes().to_vec(),
            },
            &[],
        )?[0];
        // Symbolic extents of the operand become extra operation inputs.
        let mut broadcast_inputs = vec![zero];
        let shape = builder.translate_input_shape_payload(&shape, &mut broadcast_inputs);
        let zeros = builder.add_op(
            CoreSemanticOp::BroadcastInDim {
                shape,
                dims: vec![],
            },
            &broadcast_inputs,
        )?[0];
        result[0] =
            AdValue::Value(builder.add_op(select_scatter(), &[zeros, indices, cotangent])?[0]);
        Ok(result.into_boxed_slice())
    }
}

/// A runtime with the selection rules and, when `with_module`, its module.
fn runtime(with_module: bool) -> Arc<EagerRuntime> {
    let rules = SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(SelectRule))
        .unwrap()
        .with_linear_transpose(Arc::new(SelectRule))
        .unwrap();
    let ad = AdContext::builder()
        .with_semantic_extension_rules(rules)
        .unwrap()
        .build()
        .unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();
    if with_module {
        let engine_id = tenferro_cpu::runtime_engine_id().unwrap();
        ctx.install_extension_module(
            select_runtime::extension_module::<CpuEngine>(engine_id).unwrap(),
        )
        .unwrap();
    }
    ctx
}

fn f64s(tensor: &EagerTensor) -> Vec<f64> {
    tensor.value().unwrap().as_slice::<f64>().unwrap().to_vec()
}

fn indices_of(ctx: &Arc<EagerRuntime>, indices: &[i64]) -> EagerTensor {
    ctx.constant_from(Tensor::from_vec_col_major(vec![indices.len(), 1], indices.to_vec()).unwrap())
        .unwrap()
}

/// Run the caller's kernel once on `source` and record it.
fn record_selection(
    session: &mut tenferro_ad::EagerSession<'_>,
    op: &SelectOp,
    source: &EagerTensor,
    indices: &EagerTensor,
) -> Result<Vec<EagerTensor>, Error> {
    let values = select_kernel(
        op,
        source.value()?.as_slice::<f64>()?,
        indices.value()?.as_slice::<i64>()?,
    );
    let output = Tensor::from_vec_col_major(vec![values.len()], values)?;
    record_eager_in_session(
        session,
        Arc::new(op.clone()),
        &[source, indices],
        vec![output],
    )
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= 1e-12, "{actual:?} vs {expected:?}");
    }
}

#[test]
fn recorded_selection_differentiates_with_frozen_indices_and_reuses_warm_programs() {
    let ctx = runtime(true);
    let x_values = [2.0_f64, 3.0, 4.0];
    let tangent_values = [0.5_f64, -1.0, 2.0];
    let cotangent_values = [1.5_f64, -0.5];
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3], x_values.to_vec()).unwrap())
        .unwrap();
    let tangent = ctx
        .constant_from(Tensor::from_vec_col_major(vec![3], tangent_values.to_vec()).unwrap())
        .unwrap();
    let op = SelectOp { negate: false };
    let mut warmed_lengths: Vec<usize> = Vec::new();
    for selection in [&[0_i64][..], &[1], &[2], &[0, 2], &[2, 0], &[1, 1], &[1]] {
        let indices = indices_of(&ctx, selection);
        let k = selection.len();
        let cotangent = ctx
            .constant_from(
                Tensor::from_vec_col_major(vec![k], cotangent_values[..k].to_vec()).unwrap(),
            )
            .unwrap();
        let before = ctx.cache_stats().unwrap();
        let calls_before = select_calls();
        let (y, grad, second, jvp, vjp) = ctx
            .with_eager_session(&mut CpuEngine::serial(), |s| {
                let squared = s.mul(&x, &x)?;
                let y = record_selection(s, &op, &squared, &indices)?.remove(0);
                // Recording runs no kernel: the one call is the caller's.
                assert_eq!(select_calls(), calls_before + 1);
                let loss = s.reduce_sum(&y, None)?;
                let grad = s.grad(&loss, &x)?;
                let summed = s.reduce_sum(&grad, None)?;
                let second = s.grad(&summed, &x)?;
                let jvp = s.jvp(&y, &x, &tangent)?;
                let vjp = s.vjp(&y, &x, &cotangent)?;
                Ok::<_, Error>((y, grad, second, jvp, vjp))
            })
            .unwrap();
        assert!(y.tracks_grad());
        assert_eq!(y.shape(), &[k]);

        let mut expected_grad = [0.0; 3];
        let mut expected_second = [0.0; 3];
        let mut expected_vjp = [0.0; 3];
        let mut expected_y = Vec::new();
        let mut expected_jvp = Vec::new();
        for (j, &index) in selection.iter().enumerate() {
            let i = usize::try_from(index).unwrap();
            expected_y.push(x_values[i] * x_values[i]);
            expected_grad[i] += 2.0 * x_values[i];
            expected_second[i] += 2.0;
            expected_vjp[i] += 2.0 * x_values[i] * cotangent_values[j];
            expected_jvp.push(2.0 * x_values[i] * tangent_values[i]);
        }
        assert_close(&f64s(&y), &expected_y);
        assert_close(&f64s(&grad), &expected_grad);
        assert_close(&f64s(&second), &expected_second);
        assert_close(&f64s(&jvp), &expected_jvp);
        assert_close(&f64s(&vjp), &expected_vjp);

        let after = ctx.cache_stats().unwrap();
        if warmed_lengths.contains(&k) {
            // A new choice with a warmed index shape reuses every variant fragment.
            assert_eq!(after.ad_transforms.misses, before.ad_transforms.misses);
            assert_eq!(
                after.prepared_derivatives.misses,
                before.prepared_derivatives.misses
            );
            assert_eq!(
                after.variant_fragments.misses,
                before.variant_fragments.misses
            );
            assert!(after.variant_fragments.hits > before.variant_fragments.hits);
        } else {
            // The first call with a new index shape may miss.
            warmed_lengths.push(k);
        }
    }
    assert_eq!(warmed_lengths, vec![1, 2]);
}

#[test]
fn derivative_reading_the_primal_and_direct_replay_match_the_recorded_values() {
    let ctx = runtime(true);
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3], vec![2.0_f64, 3.0, 4.0]).unwrap())
        .unwrap();
    let indices = indices_of(&ctx, &[2, 0, 2]);
    let op = SelectOp { negate: true };
    let (y, grad) = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = record_selection(s, &op, &x, &indices)?.remove(0);
            // `sum(y * y)` needs the primal `y` in its derivative.
            let squared = s.mul(&y, &y)?;
            let loss = s.reduce_sum(&squared, None)?;
            let grad = s.grad(&loss, &x)?;
            Ok::<_, Error>((y, grad))
        })
        .unwrap();
    assert_close(&f64s(&y), &[-4.0, -2.0, -4.0]);
    // d/dx sum((-x[idx])^2) = 2 x_i * count_i.
    assert_close(&f64s(&grad), &[4.0, 0.0, 16.0]);

    // The installed module replays the op from the same inputs to the same
    // values, through the kernel.
    let calls = select_calls();
    let replayed = apply_eager(&mut CpuEngine::serial(), Arc::new(op), &[&x, &indices])
        .unwrap()
        .remove(0);
    assert_eq!(select_calls(), calls + 1);
    assert_eq!(f64s(&replayed), f64s(&y));
}

#[test]
fn untracked_and_no_grad_calls_return_untracked_values_without_a_module() {
    let ctx = runtime(false);
    let constant = ctx
        .constant_from(Tensor::from_vec_col_major(vec![3], vec![2.0_f64, 3.0, 4.0]).unwrap())
        .unwrap();
    let variable = ctx
        .variable_from(Tensor::from_vec_col_major(vec![3], vec![2.0_f64, 3.0, 4.0]).unwrap())
        .unwrap();
    let indices = indices_of(&ctx, &[1, 2]);
    let op = SelectOp { negate: false };
    let untracked = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            record_selection(s, &op, &constant, &indices)
        })
        .unwrap();
    assert!(!untracked[0].tracks_grad());
    assert_eq!(f64s(&untracked[0]), vec![3.0, 4.0]);

    let suppressed = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let _guard = ctx.no_grad();
            record_selection(s, &op, &variable, &indices)
        })
        .unwrap();
    assert!(!suppressed[0].tracks_grad());

    // Recording needs the family's module on the session engine.
    let error = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            record_selection(s, &op, &variable, &indices)
        })
        .unwrap_err();
    let Error::Extension { family, source, .. } = &error else {
        panic!("expected a typed extension error, got {error}");
    };
    assert_eq!(*family, SELECT_FAMILY);
    assert!(matches!(
        source.downcast_ref::<RecordEagerExtensionError>(),
        Some(RecordEagerExtensionError::MissingRegistration { .. })
    ));

    // Trace capture records untracked operands, so it needs the module too.
    let error = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let _capture = ctx.capture_trace();
            record_selection(s, &op, &constant, &indices)
        })
        .unwrap_err();
    assert!(
        matches!(
            error,
            Error::Extension {
                family: SELECT_FAMILY,
                ..
            }
        ),
        "{error}"
    );
}

#[test]
fn missing_rule_stays_a_typed_error_at_differentiation() {
    // Module installed, no AD rule registered for the family.
    let ctx = EagerRuntime::new().unwrap();
    ctx.install_extension_module(
        select_runtime::extension_module::<CpuEngine>(tenferro_cpu::runtime_engine_id().unwrap())
            .unwrap(),
    )
    .unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let indices = indices_of(&ctx, &[1]);
    let error = ctx
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            let y = record_selection(s, &SelectOp { negate: false }, &x, &indices)?.remove(0);
            let loss = s.reduce_sum(&y, None)?;
            s.grad(&loss, &x)
        })
        .unwrap_err();
    // The typed missing-rule error survives in the source chain.
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(&error);
    let mut found = false;
    while let Some(current) = cause {
        if let Some(SemanticAdError::MissingRule { family_id, .. }) =
            current.downcast_ref::<SemanticAdError>()
        {
            assert_eq!(*family_id, SELECT_FAMILY);
            found = true;
        }
        cause = current.source();
    }
    assert!(found, "{error:?}");
}

/// Two outputs with the input's metadata; the second input must match the
/// first. `mode` selects an invalid semantic declaration.
#[derive(Clone, Debug)]
struct PairOp {
    mode: u8,
}

impl ExtensionOp for PairOp {
    fn family_id(&self) -> &'static str {
        PAIR_FAMILY
    }

    fn payload_hash(&self, hasher: &mut dyn Hasher) {
        hasher.write_u8(self.mode);
    }

    fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| other.mode == self.mode)
    }

    fn clone_arc(&self) -> Arc<dyn ExtensionOp> {
        Arc::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn subprogram_count(&self) -> usize {
        usize::from(self.mode == 3)
    }

    fn input_count(&self) -> usize {
        2
    }

    fn output_count(&self) -> usize {
        2
    }

    fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
        match self.mode {
            1 => ExtensionEffectDeclaration::Undeclared,
            _ => ExtensionEffectDeclaration::Declared(&[]),
        }
    }

    fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
        match self.mode {
            2 => ExtensionAliasDeclaration::Undeclared,
            _ => ExtensionAliasDeclaration::AllFresh,
        }
    }

    fn infer_output_meta(
        &self,
        ctx: &mut ExtensionShapeContext<'_>,
    ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
        ctx.require_same_shape(0, 1)?;
        let meta = (ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec());
        Ok(vec![meta.clone(), meta])
    }
}

fn record_error(
    ctx: &Arc<EagerRuntime>,
    op: PairOp,
    inputs: &[&EagerTensor],
    outputs: Vec<Tensor>,
) -> Error {
    ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
        record_eager_in_session(s, Arc::new(op), inputs, outputs)
    })
    .unwrap_err()
}

fn record_source(error: &Error) -> &RecordEagerExtensionError {
    let Error::Extension { family, source, .. } = error else {
        panic!("expected a typed extension error, got {error}");
    };
    assert_eq!(*family, PAIR_FAMILY);
    source
        .downcast_ref::<RecordEagerExtensionError>()
        .unwrap_or_else(|| panic!("unexpected source: {error}"))
}

fn f64_tensor(shape: &[usize]) -> Tensor {
    let len = shape.iter().product();
    Tensor::from_vec_col_major(shape.to_vec(), vec![1.0_f64; len]).unwrap()
}

#[test]
fn invalid_calls_return_typed_errors_and_record_nothing() {
    let ctx = runtime(false);
    let a = ctx.variable_from(f64_tensor(&[2])).unwrap();
    let b = ctx.constant_from(f64_tensor(&[2])).unwrap();
    let good = || vec![f64_tensor(&[2]), f64_tensor(&[2])];

    // Input list: empty, wrong arity, other runtime.
    let error = record_error(&ctx, PairOp { mode: 0 }, &[], good());
    assert!(error.to_string().contains("at least one input"), "{error}");
    let error = record_error(&ctx, PairOp { mode: 0 }, &[&a], good());
    assert!(error.to_string().contains("expects 2 inputs"), "{error}");
    let other = runtime(false);
    let foreign = other.constant_from(f64_tensor(&[2])).unwrap();
    let error = record_error(&ctx, PairOp { mode: 0 }, &[&a, &foreign], good());
    assert!(matches!(error, Error::ContextMismatch { .. }), "{error}");
    let error = other
        .with_eager_session(&mut CpuEngine::serial(), |s| {
            record_eager_in_session(s, Arc::new(PairOp { mode: 0 }), &[&a, &b], good())
        })
        .unwrap_err();
    assert!(matches!(error, Error::ContextMismatch { .. }), "{error}");

    // Semantic declarations.
    let error = record_error(&ctx, PairOp { mode: 1 }, &[&a, &b], good());
    assert_eq!(
        record_source(&error),
        &RecordEagerExtensionError::EffectsNotPure
    );
    let error = record_error(&ctx, PairOp { mode: 2 }, &[&a, &b], good());
    assert_eq!(
        record_source(&error),
        &RecordEagerExtensionError::AliasesNotAllFresh
    );

    // An eager record has nowhere to keep a sub-program.
    let error = record_error(&ctx, PairOp { mode: 3 }, &[&a, &b], good());
    assert_eq!(
        record_source(&error),
        &RecordEagerExtensionError::Subprograms
    );

    // Output count, then a mismatch on the later output.
    let error = record_error(&ctx, PairOp { mode: 0 }, &[&a, &b], vec![f64_tensor(&[2])]);
    assert_eq!(
        record_source(&error),
        &RecordEagerExtensionError::OutputCount {
            expected: 2,
            actual: 1
        }
    );
    let error = record_error(
        &ctx,
        PairOp { mode: 0 },
        &[&a, &b],
        vec![f64_tensor(&[2]), f64_tensor(&[3])],
    );
    assert_eq!(
        record_source(&error),
        &RecordEagerExtensionError::OutputShape {
            output: 1,
            expected: vec![2],
            actual: vec![3]
        }
    );
    let error = record_error(
        &ctx,
        PairOp { mode: 0 },
        &[&a, &b],
        vec![
            f64_tensor(&[2]),
            Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0]).unwrap(),
        ],
    );
    assert_eq!(
        record_source(&error),
        &RecordEagerExtensionError::OutputDType {
            output: 1,
            expected: DType::F64,
            actual: DType::F32
        }
    );

    // A shape constraint of the metadata callback.
    let c = ctx.constant_from(f64_tensor(&[3])).unwrap();
    let error = record_error(&ctx, PairOp { mode: 0 }, &[&a, &c], good());
    assert_eq!(
        record_source(&error),
        &RecordEagerExtensionError::ShapeConstraint {
            index: 0,
            lhs: Some(2),
            rhs: Some(3)
        }
    );

    // Nothing was recorded: no derivative work ran, and the tracked input is
    // still a plain leaf whose gradient is untouched.
    let stats = ctx.cache_stats().unwrap();
    assert_eq!(stats.ad_transforms.misses, 0);
    assert_eq!(stats.prepared_derivatives.misses, 0);
    assert!(a.grad().unwrap().is_none());
}

/// Fixture: host bytes behind a backend buffer in a fresh managed allocation
/// domain. A CPU engine without that allocation domain cannot consume it.
#[derive(Debug)]
struct ForeignManagedBuffer {
    values: std::sync::Mutex<Vec<f64>>,
    domain: tenferro_tensor::AllocationDomainId,
}

impl tenferro_tensor::BackendStorage<f64> for ForeignManagedBuffer {
    fn backend_family(&self) -> &'static str {
        "record-test-managed"
    }

    fn len(&self) -> usize {
        self.values.lock().map_or(0, |values| values.len())
    }

    fn allocation_domain(&self) -> Option<tenferro_tensor::AllocationDomainId> {
        Some(self.domain)
    }

    fn allocation_id(&self) -> Option<tenferro_tensor::AllocationId> {
        Some(tenferro_tensor::AllocationId::from_backend_id(1))
    }

    fn map_read(
        &self,
    ) -> Result<tenferro_tensor::HostReadGuard<'_, f64>, tenferro_tensor::HostAccessError> {
        let guard =
            self.values
                .lock()
                .map_err(|_| tenferro_tensor::HostAccessError::BackendFailure {
                    message: "poisoned".to_string(),
                })?;
        Ok(tenferro_tensor::HostReadGuard::new(guard))
    }

    fn map_write(
        &mut self,
    ) -> Result<tenferro_tensor::HostWriteGuard<'_, f64>, tenferro_tensor::HostAccessError> {
        Err(tenferro_tensor::HostAccessError::BackendFailure {
            message: "read-only fixture".to_string(),
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[test]
fn an_output_the_session_engine_cannot_consume_is_refused() {
    use tenferro_tensor::{AllocationDomainId, MemoryKind, Placement, StorageBuffer, TypedTensor};

    let ctx = runtime(false);
    let a = ctx.variable_from(f64_tensor(&[2])).unwrap();
    let b = ctx.constant_from(f64_tensor(&[2])).unwrap();
    let placement = Placement {
        memory_kind: MemoryKind::Managed,
        device: None,
        cpu_affinity: None,
    };
    let foreign = TypedTensor::<f64>::from_buffer_col_major(
        vec![2],
        StorageBuffer::Backend(Box::new(ForeignManagedBuffer {
            values: std::sync::Mutex::new(vec![1.0, 2.0]),
            domain: AllocationDomainId::fresh(),
        })),
        placement.clone(),
    )
    .unwrap();
    let error = record_error(
        &ctx,
        PairOp { mode: 0 },
        &[&a, &b],
        vec![f64_tensor(&[2]), Tensor::from_typed(foreign)],
    );
    let RecordEagerExtensionError::OutputPlacement {
        output,
        placement: actual,
        ..
    } = record_source(&error)
    else {
        panic!("expected a placement error, got {error}");
    };
    assert_eq!(*output, 1);
    assert_eq!(actual, &placement);
}

fn execute_pair(
    _op: &PairOp,
    _session: &mut dyn tenferro_tensor::Engine,
    _caches: &mut tenferro_runtime::ExtensionCacheStore,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Vec<Tensor>> {
    pair_kernel(inputs[0].shape(), inputs[0].as_slice::<f64>()?)
}

/// `(-x, x + x)`.
fn pair_kernel(shape: &[usize], x: &[f64]) -> tenferro_tensor::Result<Vec<Tensor>> {
    [-1.0, 2.0]
        .iter()
        .map(|scale| {
            Tensor::from_vec_col_major(shape.to_vec(), x.iter().map(|x| scale * x).collect())
        })
        .collect()
}

fn pair_borrowed_engine_supported<B: tenferro_tensor::Engine + 'static>(_op: &PairOp) -> bool {
    let _ = std::any::TypeId::of::<B>();
    true
}

mod pair_runtime {
    use super::*;

    define_extension_runtime! {
        runtime = PairRuntime,
        family_id = PAIR_FAMILY,
        op_type = PairOp,
        execute_on_borrowed_engine = execute_pair,
        borrowed_engine_supported = pair_borrowed_engine_supported,
    }
}

/// Emits the tangents of both outputs of [`pair_kernel`] whatever the mask
/// says, and logs the mask.
#[derive(Debug, Default)]
struct PairRule {
    active_outputs: Mutex<Vec<Vec<bool>>>,
}

impl SemanticLinearizeRule for PairRule {
    fn family_id(&self) -> &'static str {
        PAIR_FAMILY
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        self.active_outputs
            .lock()
            .unwrap()
            .push(request.active_outputs().to_vec());
        let AdValue::Value(dx) = request.tangent_inputs()[0] else {
            return Ok(SemanticLinearizeResult::new([AdValue::Absent; 2], []));
        };
        let negated = builder.add_op(CoreSemanticOp::Neg, &[dx])?[0];
        let doubled = builder.add_op(CoreSemanticOp::Add, &[dx, dx])?[0];
        Ok(SemanticLinearizeResult::new(
            [AdValue::Value(negated), AdValue::Value(doubled)],
            [],
        ))
    }
}

/// A forward derivative linearizes a multi-output op for the outputs that reach
/// the differentiated value only, with and without grad recording and when the
/// derivative is differentiated again.
#[test]
fn jvp_marks_only_the_outputs_that_reach_the_root_active() {
    let rule = Arc::new(PairRule::default());
    let ad = AdContext::builder()
        .with_semantic_extension_rules(
            SemanticExtensionRuleSet::new()
                .with_linearize(rule.clone())
                .unwrap(),
        )
        .unwrap()
        .build()
        .unwrap();
    let ctx = EagerRuntime::with_ad_context(&ad).unwrap();
    ctx.install_extension_module(
        pair_runtime::extension_module::<CpuEngine>(tenferro_cpu::runtime_engine_id().unwrap())
            .unwrap(),
    )
    .unwrap();
    let vector = |values: [f64; 2]| Tensor::from_vec_col_major(vec![2], values.to_vec()).unwrap();
    let x = ctx.variable_from(vector([2.0, 3.0])).unwrap();
    let other = ctx.constant_from(vector([0.0, 0.0])).unwrap();
    let t = ctx.constant_from(vector([0.5, -1.0])).unwrap();
    let (x_dot_t, t_dot_t) = (-2.0, 1.25);

    // The loss is the sum of squares of the outputs `read` selects.
    for read in [[true, false], [false, true], [true, true]] {
        let scale = f64::from(u8::from(read[0])) + 4.0 * f64::from(u8::from(read[1]));
        let take_masks = || {
            // Forget the derived fragments: the next pass asks the rule again.
            ctx.clear_caches().unwrap();
            std::mem::take(&mut *rule.active_outputs.lock().unwrap())
        };
        ctx.with_eager_session(&mut CpuEngine::serial(), |s| {
            let outputs = pair_kernel(&[2], x.value()?.as_slice::<f64>()?)?;
            let pair =
                record_eager_in_session(s, Arc::new(PairOp { mode: 0 }), &[&x, &other], outputs)?;
            let mut loss = s.constant_from(Tensor::from_vec_col_major(vec![], vec![0.0_f64])?)?;
            for (output, _) in pair.iter().zip(read).filter(|(_, read)| *read) {
                let square = s.mul(output, output)?;
                let term = s.reduce_sum(&square, None)?;
                loss = s.add(&loss, &term)?;
            }

            let first = s.jvp(&loss, &x, &t)?;
            assert_close(&f64s(&first), &[2.0 * scale * x_dot_t]);
            assert_eq!(take_masks(), [read], "recorded");

            let second = s.jvp(&first, &x, &t)?;
            assert_close(&f64s(&second), &[2.0 * scale * t_dot_t]);
            assert_eq!(take_masks(), [read], "second order");

            let _guard = ctx.no_grad();
            let value_only = s.jvp(&loss, &x, &t)?;
            assert_close(&f64s(&value_only), &[2.0 * scale * x_dot_t]);
            assert_eq!(take_masks(), [read], "no_grad");
            Ok::<_, Error>(())
        })
        .unwrap();
    }
}
