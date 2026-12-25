//! Fusible elementwise bodies of extensions, and the one evaluator they share.
//!
//! An [`ExtensionOp`] may expose its computation as a core elementwise program
//! through [`ExtensionOp::fusible_elementwise_body`] (`docs/spec/extension-op.md`
//! Section 4). Two paths then run that program:
//!
//! - the native planner splices it into an adjacent elementwise region
//!   (`segment.rs`), where the region's fused command evaluates it;
//! - the extension's standalone kernel, [`execute_fusible_body`], evaluates it
//!   when the extension runs as its own command.
//!
//! Both paths take the program from the same `fusible_elementwise_body` call and
//! hand it to the same backend entry ([`evaluate_elementwise_plan`]: the engine's
//! fused elementwise executor, or the per-instruction core kernels when the
//! engine declines fusion). That shared constructor is what makes the
//! standalone and the spliced results bit-identical.

use tenferro_ops::ext_op::ExtensionOp;
use tenferro_tensor::backend::{ElementwiseFusionOp, ElementwiseFusionPlan};
use tenferro_tensor::{ActivationOp, Engine, Tensor, TensorRead};

use crate::exec::{ExecInstruction, ExecOp};

const EXECUTE_FUSIBLE_BODY: &str = "execute_fusible_body";

/// The body an extension instruction splices into an elementwise region.
///
/// Returns `None` (the instruction stays an FFI boundary) unless the
/// instruction is an extension with a well-formed single-output body for its
/// dtype and reads its inputs as they are (no folded input view).
pub(crate) fn spliceable_extension_body(inst: &ExecInstruction) -> Option<ElementwiseFusionPlan> {
    let ExecOp::Extension(op) = &inst.op else {
        return None;
    };
    if !inst.input_views.is_empty()
        || inst.output_slots.len() != 1
        || op.output_count() != 1
        || inst.input_slots.len() != op.input_count()
        || op.subprogram_count() > 0
    {
        return None;
    }
    let body = op.fusible_elementwise_body(inst.dtype)?;
    body_is_well_formed(&body, op.as_ref(), inst.dtype).then_some(body)
}

/// Whether `body` satisfies the shape the hook promises for `op` and `dtype`.
///
/// A body that does not is ignored by the planner (the extension keeps its own
/// command) and rejected by [`execute_fusible_body`], so a malformed body never
/// reaches a backend kernel through either path.
fn body_is_well_formed(
    body: &ElementwiseFusionPlan,
    op: &dyn ExtensionOp,
    dtype: tenferro_tensor::DType,
) -> bool {
    let inputs = op.input_count();
    body.dtype() == dtype
        && body.input_count() == inputs
        && body.outputs().len() == op.output_count()
        && body.input_views().iter().all(|view| view.is_identity())
        && body
            .ops()
            .iter()
            .enumerate()
            .all(|(index, inst)| inst.inputs().iter().all(|&value| value < inputs + index))
        && body
            .outputs()
            .iter()
            .all(|&value| value < inputs + body.ops().len())
}

/// Run an extension's fusible elementwise body as its standalone kernel.
///
/// This is the standalone half of the bit-identity contract of
/// [`ExtensionOp::fusible_elementwise_body`]: an extension runtime whose
/// `execute_reads` forwards here evaluates exactly the program the native
/// planner splices into a neighbouring region, through the same backend entry.
/// The input dtype selects the body; every input must have that dtype.
///
/// # Errors
///
/// Returns a validation error when the input count does not match the op, the
/// inputs do not share one dtype, or the op exposes no well-formed body for that
/// dtype; otherwise any error of the backend's elementwise kernels.
///
/// # Examples
///
/// ```
/// use std::any::Any;
/// use std::sync::Arc;
/// use tenferro_cpu::CpuEngine;
/// use tenferro_runtime::extension::{execute_fusible_body, ExtensionOp, ExtensionShapeContext, SymDim};
/// use tenferro_tensor::backend::{ElementwiseFusionInst, ElementwiseFusionOp, ElementwiseFusionPlan};
/// use tenferro_tensor::{DType, Tensor, TensorRead};
///
/// #[derive(Clone, Debug)]
/// struct Square;
///
/// impl ExtensionOp for Square {
///     fn family_id(&self) -> &'static str { "example.square.v1" }
///     fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}
///     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool { other.as_any().is::<Self>() }
///     fn clone_arc(&self) -> Arc<dyn ExtensionOp> { Arc::new(self.clone()) }
///     fn as_any(&self) -> &dyn Any { self }
///     fn input_count(&self) -> usize { 1 }
///     fn output_count(&self) -> usize { 1 }
///     fn infer_output_meta(
///         &self,
///         ctx: &mut ExtensionShapeContext<'_>,
///     ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
///         Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
///     }
///     fn fusible_elementwise_body(&self, dtype: DType) -> Option<ElementwiseFusionPlan> {
///         Some(ElementwiseFusionPlan::new(
///             dtype,
///             1,
///             vec![1],
///             vec![ElementwiseFusionInst::new(ElementwiseFusionOp::Multiply, vec![0, 0])],
///         ))
///     }
/// }
///
/// let mut engine = CpuEngine::serial();
/// let x = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, -2.0, 3.0]).unwrap();
/// let y = execute_fusible_body(&Square, &[TensorRead::from_tensor(&x)], &mut engine).unwrap();
/// assert_eq!(y[0].as_slice::<f64>().unwrap(), &[1.0, 4.0, 9.0]);
/// ```
pub fn execute_fusible_body<B: Engine + ?Sized>(
    op: &dyn ExtensionOp,
    inputs: &[TensorRead<'_>],
    engine: &mut B,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    if inputs.len() != op.input_count() {
        return Err(tenferro_tensor::Error::invalid_argument(
            EXECUTE_FUSIBLE_BODY,
            "inputs",
            format!(
                "{} expects {} inputs, got {}",
                op.family_id(),
                op.input_count(),
                inputs.len()
            ),
        ));
    }
    let Some(dtype) = inputs.first().map(TensorRead::dtype) else {
        return Err(tenferro_tensor::Error::invalid_argument(
            EXECUTE_FUSIBLE_BODY,
            "inputs",
            "a fusible elementwise body needs at least one input",
        ));
    };
    if inputs.iter().any(|input| input.dtype() != dtype) {
        return Err(tenferro_tensor::Error::invalid_argument(
            EXECUTE_FUSIBLE_BODY,
            "inputs",
            "every input of a fusible elementwise body must share one dtype",
        ));
    }
    let body = op
        .fusible_elementwise_body(dtype)
        .filter(|body| body_is_well_formed(body, op, dtype))
        .ok_or_else(|| {
            tenferro_tensor::Error::unsupported_dtype(
                EXECUTE_FUSIBLE_BODY,
                dtype,
                format!(
                    "{} exposes no fusible elementwise body for this dtype",
                    op.family_id()
                ),
            )
        })?;
    evaluate_elementwise_plan(engine, inputs, &body)
}

/// Evaluate an elementwise program on `engine`: fused when the engine accepts
/// the plan, otherwise one core kernel per instruction.
///
/// The per-instruction path calls the same engine entries the core executor
/// dispatches for the matching [`ExecOp`], so a body that runs here and the
/// same ops written as core instructions use one kernel per op.
pub(crate) fn evaluate_elementwise_plan<B: Engine + ?Sized>(
    engine: &mut B,
    inputs: &[TensorRead<'_>],
    plan: &ElementwiseFusionPlan,
) -> tenferro_tensor::Result<Vec<Tensor>> {
    // The fused entry takes whole tensors; a view input is materialized once,
    // as a planned region with a view input is.
    let mut materialized: Vec<Option<Tensor>> = Vec::with_capacity(inputs.len());
    for input in inputs {
        materialized.push(match input.as_tensor() {
            Some(_) => None,
            None => Some(engine.to_contiguous_read(input.clone())?),
        });
    }
    let whole: Vec<&Tensor> = inputs
        .iter()
        .zip(&materialized)
        .filter_map(|(input, copy)| copy.as_ref().or_else(|| input.as_tensor()))
        .collect();
    // A one-instruction plan runs per op, as a one-instruction planned region
    // does (`region.rs` plans regions of two or more instructions only). The
    // fused executor may evaluate a lone transcendental through a different
    // kernel than the one it uses inside a longer plan (strided-fused 0.18
    // replays a single unary op with scalar `f64::exp`, a longer plan with
    // `elem-simd-math`; the two differ by 1 ulp on some inputs), while the per-op
    // core kernel agrees with the longer plan. So a one-op body run
    // standalone stays bit-identical to the same body spliced into a region.
    if plan.ops().len() >= 2
        && whole.len() == inputs.len()
        && whole.iter().all(|input| input.dtype() == plan.dtype())
        && plan.input_views().iter().all(|view| view.is_identity())
        && let Some(outputs) = engine.execute_elementwise_fusion(&whole, plan)?
    {
        return Ok(outputs);
    }

    let input_count = plan.input_count();
    let mut computed: Vec<Tensor> = Vec::with_capacity(plan.ops().len());
    for inst in plan.ops() {
        let result = {
            let mut reads = Vec::with_capacity(inst.inputs().len());
            for &value in inst.inputs() {
                reads.push(value_read(inputs, &computed, input_count, value)?);
            }
            apply_elementwise_op(engine, inst.op(), &reads)?
        };
        computed.push(result);
    }
    // An output value is moved out at its last mention and copied at any
    // earlier one, so a program that returns one value twice still yields
    // independent tensors.
    let mut computed: Vec<Option<Tensor>> = computed.into_iter().map(Some).collect();
    let outputs = plan.outputs();
    let mut results = Vec::with_capacity(outputs.len());
    for (position, &value) in outputs.iter().enumerate() {
        let mentioned_later = outputs[position + 1..].contains(&value);
        let tensor = match value.checked_sub(input_count) {
            Some(index) => {
                let slot = computed
                    .get_mut(index)
                    .ok_or_else(|| missing_value(value))?;
                if mentioned_later {
                    let read = slot.as_ref().map(TensorRead::from_tensor);
                    engine.to_contiguous_read(read.ok_or_else(|| missing_value(value))?)?
                } else {
                    slot.take().ok_or_else(|| missing_value(value))?
                }
            }
            None => {
                let read = inputs.get(value).ok_or_else(|| missing_value(value))?;
                engine.to_contiguous_read(read.clone())?
            }
        };
        results.push(tensor);
    }
    Ok(results)
}

fn value_read<'a>(
    inputs: &[TensorRead<'a>],
    computed: &'a [Tensor],
    input_count: usize,
    value: usize,
) -> tenferro_tensor::Result<TensorRead<'a>> {
    match value.checked_sub(input_count) {
        Some(index) => computed
            .get(index)
            .map(TensorRead::from_tensor)
            .ok_or_else(|| missing_value(value)),
        None => inputs
            .get(value)
            .cloned()
            .ok_or_else(|| missing_value(value)),
    }
}

fn missing_value(value: usize) -> tenferro_tensor::Error {
    tenferro_tensor::Error::invalid_argument(
        EXECUTE_FUSIBLE_BODY,
        "plan",
        format!("elementwise program reads value {value} before it is defined"),
    )
}

fn operand<'a>(
    reads: &[TensorRead<'a>],
    op: ElementwiseFusionOp,
    index: usize,
) -> tenferro_tensor::Result<TensorRead<'a>> {
    reads.get(index).cloned().ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(
            EXECUTE_FUSIBLE_BODY,
            "plan",
            format!("{op:?} is missing operand {index}"),
        )
    })
}

/// One elementwise op through the engine entry the core executor uses for it
/// (`exec/dispatch.rs`).
fn apply_elementwise_op<B: Engine + ?Sized>(
    engine: &mut B,
    op: ElementwiseFusionOp,
    reads: &[TensorRead<'_>],
) -> tenferro_tensor::Result<Tensor> {
    let a = |index| operand(reads, op, index);
    match op {
        ElementwiseFusionOp::Add => engine.add_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Subtract => engine.sub_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Multiply => engine.mul_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Negate => engine.neg_read(a(0)?),
        ElementwiseFusionOp::Conj => engine.conj_read(a(0)?),
        ElementwiseFusionOp::Divide => engine.div_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Remainder => engine.rem_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Abs => engine.abs_read(a(0)?),
        ElementwiseFusionOp::Maximum => engine.maximum_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Minimum => engine.minimum_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Clamp => engine.clamp_read(a(0)?, a(1)?, a(2)?),
        ElementwiseFusionOp::Exp => engine.exp_read(a(0)?),
        ElementwiseFusionOp::Log => engine.log_read(a(0)?),
        ElementwiseFusionOp::Sin => engine.sin_read(a(0)?),
        ElementwiseFusionOp::Cos => engine.cos_read(a(0)?),
        ElementwiseFusionOp::Tanh => engine.tanh_read(a(0)?),
        ElementwiseFusionOp::Sqrt => engine.sqrt_read(a(0)?),
        ElementwiseFusionOp::Rsqrt => engine.rsqrt_read(a(0)?),
        ElementwiseFusionOp::Pow => engine.pow_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Expm1 => engine.expm1_read(a(0)?),
        ElementwiseFusionOp::Log1p => engine.log1p_read(a(0)?),
        ElementwiseFusionOp::Erf => engine.erf_read(a(0)?),
        ElementwiseFusionOp::Erfc => engine.erfc_read(a(0)?),
        ElementwiseFusionOp::Xlogy => engine.xlogy_read(a(0)?, a(1)?),
        ElementwiseFusionOp::Sigmoid => engine.activation_read(ActivationOp::Sigmoid, a(0)?),
        ElementwiseFusionOp::Silu => engine.activation_read(ActivationOp::Silu, a(0)?),
        ElementwiseFusionOp::Softplus => engine.activation_read(ActivationOp::Softplus, a(0)?),
        ElementwiseFusionOp::Gelu => engine.activation_read(ActivationOp::Gelu, a(0)?),
        ElementwiseFusionOp::GeluTanh => engine.activation_read(ActivationOp::GeluTanh, a(0)?),
    }
}

#[cfg(test)]
pub(crate) mod tests;
