//! Real-float activations on CUDA: one launch, one pass per element.
//!
//! Backs [`tenferro_tensor::TensorAnalytic::activation_read`], the one CUDA implementation of
//! the five activation ops that the direct API, the eager session and traced programs reach.
//! [`activation_fragment`] is the single producer of each activation's instructions: the
//! standalone plan ([`activation_plan`]) wraps it, and the elementwise-region translator
//! (`elementwise_region.rs`) splices the same fragment into an adjacent region, so a folded
//! activation is bit-identical to the standalone kernel. The kernel is not handwritten here: the activation is a [`FusionPlan`] over the catalogue's
//! element-wise vocabulary, which the kernel crate's fusion emitter turns into one CUDA
//! entry (`t4a_fused_elementwise`) built from the same `abi.cuh` helpers the
//! per-operation entries use and compiled with `--fmad=false` (see [`crate::cuda::fusion`]),
//! so no instruction is contracted with its neighbour and each rounds where its
//! per-operation entry does. The fused output therefore equals
//! the composite formulation's bit for bit for non-NaN inputs, and a NaN input gives NaN
//! on both, possibly with a different sign or payload. See [`softplus_plan`] for why the
//! different operations agree.
//!
//! Every [`ActivationOp`] has a fused form here: softplus (#2530), then sigmoid, silu,
//! gelu and gelu_tanh (#2971), which need the constant operands and the compare/select of
//! the catalogue's fusion vocabulary (`FusionOperand::Const`, `FusionOp::Select`). The
//! compare result a fragment builds is read only by its own `Select` rows, so it never
//! becomes a region live-out. A non-`F32`/`F64` dtype is refused with `UnsupportedDType`.

use t4a_cuda_kernels::fusion::{FusionInstruction, FusionOp, FusionOperand, FusionPlan};
use tenferro_tensor::{ActivationOp, DType, Tensor, TensorRead};

use super::{alloc_tensor, count_i64, CudaEngine};
use crate::cuda::fusion::PreparedFusion;

/// Every activation that has a fused region, in slot order.
const FUSED_OPS: [ActivationOp; 5] = [
    ActivationOp::Sigmoid,
    ActivationOp::Silu,
    ActivationOp::Softplus,
    ActivationOp::Gelu,
    ActivationOp::GeluTanh,
];

/// The prepared fused-activation kernels an engine reuses across calls.
///
/// Owner: the [`CudaEngine`], for its whole lifetime, beside the prepared catalogue
/// dispatchers and with the same policy: an entry is a compiled and bound module, created
/// on the first call that needs it and dropped with the engine. Capacity is fixed by
/// construction at one slot per (fused activation, real dtype), ten today, so the set
/// needs no eviction. Keeping the prepared region here, instead of re-emitting it per
/// call, avoids rebuilding and re-keying the emitted source on every launch.
#[derive(Default)]
pub(crate) struct FusedActivationKernels {
    /// `[op slot][0 = F32, 1 = F64]`, the slot being the op's position in [`FUSED_OPS`].
    slots: [[Option<PreparedFusion>; 2]; FUSED_OPS.len()],
}

impl FusedActivationKernels {
    /// The prepared region of `op` for `dtype`, preparing it on first use.
    fn get(
        &mut self,
        runtime: &crate::cuda::runtime::CudaRuntime,
        op: ActivationOp,
        dtype: DType,
    ) -> crate::Result<&PreparedFusion> {
        let (column, kernel) = match dtype {
            DType::F32 => (0, t4a_cuda_kernels::DType::F32),
            DType::F64 => (1, t4a_cuda_kernels::DType::F64),
            other => {
                return Err(crate::Error::unsupported(
                    op.label(),
                    format!("no fused {} for {other:?}", op.label()),
                ))
            }
        };
        let row = FUSED_OPS
            .iter()
            .position(|&candidate| candidate == op)
            .ok_or_else(|| crate::Error::unsupported(op.label(), "no fused region".to_string()))?;
        let slot = &mut self.slots[row][column];
        match slot {
            Some(prepared) => Ok(prepared),
            None => Ok(slot.insert(PreparedFusion::prepare(
                runtime,
                &activation_plan(op, kernel),
            )?)),
        }
    }
}

/// The instructions of `op` over `operand`, numbered from `Value(base)`, and the operand
/// that holds the result.
///
/// This is the only description of each activation's arithmetic on CUDA. The standalone
/// plan is `activation_fragment(op, Input(0), 0)` wrapped in a one-input, one-output plan
/// ([`activation_plan`]); the region translator splices the same rows into a larger plan
/// with `operand` being the producer's value and `base` the region's next instruction index.
/// Every intermediate a fragment creates (the compare mask included) is read only inside the
/// fragment.
pub(super) fn activation_fragment(
    op: ActivationOp,
    operand: FusionOperand,
    base: u32,
) -> (Vec<FusionInstruction>, FusionOperand) {
    let x = operand;
    let v = |k: u32| FusionOperand::Value(base + k);
    let rows: Vec<Row> = match op {
        ActivationOp::Sigmoid => sigmoid_rows(x, v),
        ActivationOp::Silu => {
            let mut rows = sigmoid_rows(x, v);
            rows.push((FusionOp::Mul, vec![x, v(6)]));
            rows
        }
        ActivationOp::Softplus => softplus_rows(x, v),
        ActivationOp::Gelu => gelu_rows(x, v),
        ActivationOp::GeluTanh => gelu_tanh_rows(x, v),
    };
    let last = base + rows.len() as u32 - 1;
    let instructions = rows
        .into_iter()
        .map(|(op, operands)| FusionInstruction { op, operands })
        .collect();
    (instructions, FusionOperand::Value(last))
}

/// The standalone region of `op` over one input `v0`.
pub(super) fn activation_plan(op: ActivationOp, dtype: t4a_cuda_kernels::DType) -> FusionPlan {
    let (instructions, result) = activation_fragment(op, FusionOperand::Input(0), 0);
    FusionPlan {
        dtype,
        inputs: 1,
        instructions,
        outputs: vec![result],
    }
}

/// A scalar literal operand (rounded to `f32` in an `F32` plan by the emitter).
fn constant(value: f64) -> FusionOperand {
    FusionOperand::constant(value)
}

/// One instruction row: the operation and its operands.
type Row = (FusionOp, Vec<FusionOperand>);

/// The sigmoid instructions over `x`, `v0..v6` relative to the fragment base, the result
/// being `v6`.
///
/// This is `tenferro_runtime::composite::sigmoid` instruction for instruction, so a
/// non-NaN result equals the composite's bit for bit:
///
/// ```text
/// v0 = -x                  v4 = select(v1, 1, v3)   // numerator
/// v1 = x > v0              v5 = 1 + v3              // denominator
/// v2 = select(v1, v0, x)   // -|x|
/// v3 = exp(v2)             v6 = v4 / v5
/// ```
fn sigmoid_rows(x: FusionOperand, v: impl Fn(u32) -> FusionOperand) -> Vec<Row> {
    vec![
        (FusionOp::Neg, vec![x]),
        (FusionOp::Gt, vec![x, v(0)]),
        (FusionOp::Select, vec![v(1), v(0), x]),
        (FusionOp::Exp, vec![v(2)]),
        (FusionOp::Select, vec![v(1), constant(1.0), v(3)]),
        (FusionOp::Add, vec![constant(1.0), v(3)]),
        (FusionOp::Div, vec![v(4), v(5)]),
    ]
}

/// Exact GELU `x/2 * (1 + erf(x / sqrt(2)))` in the composite's order:
///
/// ```text
/// v0 = x * (1/sqrt 2)   v3 = x * v2
/// v1 = erf(v0)          v4 = v3 * 0.5
/// v2 = 1 + v1
/// ```
fn gelu_rows(x: FusionOperand, v: impl Fn(u32) -> FusionOperand) -> Vec<Row> {
    vec![
        (
            FusionOp::Mul,
            vec![x, constant(std::f64::consts::FRAC_1_SQRT_2)],
        ),
        (FusionOp::Erf, vec![v(0)]),
        (FusionOp::Add, vec![constant(1.0), v(1)]),
        (FusionOp::Mul, vec![x, v(2)]),
        (FusionOp::Mul, vec![v(3), constant(0.5)]),
    ]
}

/// `sqrt(2 / pi)`, the GELU tanh-approximation scale (`tenferro_runtime::composite`'s).
const SQRT_2_OVER_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
/// Cubic coefficient of the GELU tanh approximation (`tenferro_runtime::composite`'s).
const GELU_TANH_CUBIC: f64 = 0.044_715;

/// GELU tanh approximation `x/2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))` in the
/// composite's order:
///
/// ```text
/// v0 = x * x            v5 = tanh(v4)
/// v1 = v0 * x           v6 = 1 + v5
/// v2 = v1 * 0.044715    v7 = x * v6
/// v3 = x + v2           v8 = v7 * 0.5
/// v4 = v3 * sqrt(2/pi)
/// ```
fn gelu_tanh_rows(x: FusionOperand, v: impl Fn(u32) -> FusionOperand) -> Vec<Row> {
    vec![
        (FusionOp::Mul, vec![x, x]),
        (FusionOp::Mul, vec![v(0), x]),
        (FusionOp::Mul, vec![v(1), constant(GELU_TANH_CUBIC)]),
        (FusionOp::Add, vec![x, v(2)]),
        (FusionOp::Mul, vec![v(3), constant(SQRT_2_OVER_PI)]),
        (FusionOp::Tanh, vec![v(4)]),
        (FusionOp::Add, vec![constant(1.0), v(5)]),
        (FusionOp::Mul, vec![x, v(6)]),
        (FusionOp::Mul, vec![v(7), constant(0.5)]),
    ]
}

/// Softplus over `x`:
///
/// ```text
/// v0 = |x|              v3 = log1p(v2)        // tail = log1p(exp(-|x|))
/// v1 = -v0              v4 = x + v3           // x + tail
/// v2 = exp(v1)          v5 = max(v4, v3)      // x > 0 ? x + tail : tail
/// ```
///
/// The composite (`tenferro_runtime::composite::softplus`) uses compare and select; this
/// region uses `max` instead, which needs no mask. Its output equals the composite's for
/// non-NaN inputs, although one intermediate differs. That rests on the emitter rendering each
/// instruction through the composite's own helper (`t4a_cuda_fabs`, `t4a_cuda_neg`,
/// `t4a_cuda_exp`, `t4a_cuda_log1p`, `t4a_cuda_add`, `t4a_cuda_max`) and compiling the
/// fused region with the same NVRTC options as the per-operation entries, so both paths
/// evaluate each instruction on the same bits identically; and on the closing `max`
/// making the composite's choice:
///
/// - The composite's `neg_abs` is `x > -x ? -x : x`. That equals `-|x|` except at
///   `x = +0`, where the composite keeps `+0` and `v1` is `-0`. `exp(+-0) = 1`, so `exp`
///   and the tail are the same value either way.
/// - The composite then returns `x > 0 ? x + tail : tail`. The tail is never negative
///   and rounding is monotone, so `x > 0` gives `x + tail >= tail` and `x <= 0` gives
///   `x + tail <= tail`. Where the larger operand is not unique the two operands are the
///   same value, so `max(v4, v3)`, being `fmax` over two non-NaN values and hence one of
///   them, returns the composite's result. A tiny negative `x` can
///   round `x + tail` to `tail`, and that case falls under the same equality. A signed
///   zero cannot differ either: `x + tail` is a zero only when `x` is one, and then it
///   is `+0`, which is the tail.
/// - At `x = +-inf` the tail is `log1p(0) = 0`, so the result is `inf` and `0` as in the
///   composite.
/// - A NaN `x` makes both `max` operands NaN, so the result is NaN, but its sign and
///   payload need not match the composite's.
fn softplus_rows(x: FusionOperand, v: impl Fn(u32) -> FusionOperand) -> Vec<Row> {
    vec![
        (FusionOp::Abs, vec![x]),
        (FusionOp::Neg, vec![v(0)]),
        (FusionOp::Exp, vec![v(1)]),
        (FusionOp::Log1p, vec![v(2)]),
        (FusionOp::Add, vec![x, v(3)]),
        (FusionOp::Max, vec![v(4), v(3)]),
    ]
}

impl CudaEngine {
    /// The CUDA [`tenferro_tensor::TensorAnalytic::activation_read`]: one launch of the
    /// standalone [`activation_plan`].
    ///
    /// A flat operand is read in place; a strided view is staged once, since the
    /// emitted region addresses a flat domain. The output is a fresh compact
    /// tensor allocated like the per-operation element-wise outputs.
    ///
    /// # Errors
    ///
    /// `UnsupportedDType` for a dtype other than `F32`/`F64`, and the failures of staging,
    /// allocating, preparing or launching the region.
    pub(super) fn activation(
        &mut self,
        op: ActivationOp,
        input: TensorRead<'_>,
    ) -> crate::Result<Tensor> {
        if !matches!(input.dtype(), DType::F32 | DType::F64) {
            return Err(tenferro_tensor::Error::unsupported_dtype(
                op.label(),
                input.dtype(),
                format!("{} is defined for real F32/F64 tensors", op.label()),
            ));
        }
        let name = op.label();
        // A flat operand (an owned tensor, a compact eager value) is read where it lies; the
        // emitted region is flat-only, so any other view is staged once (#2701).
        let operand = self.elementwise_operand(&input, name)?;
        let staged = if operand.is_strided() {
            Some(self.device_read(input.clone(), name)?)
        } else {
            None
        };
        let dtype = operand.dtype();
        let shape = operand.shape().to_vec();
        let len = count_i64(&shape, name)?;
        let output = alloc_tensor(self.runtime(), dtype, &shape)?;
        if len == 0 {
            // Nothing to visit; the launch planner would refuse an empty grid.
            return Ok(output);
        }
        let runtime = self.runtime().clone();
        {
            let mut kernels = self.fused_activations.borrow_mut();
            let prepared = kernels.get(&runtime, op, dtype)?;
            with_scalar!(dtype, |T| {
                prepared.launch(
                    len,
                    &[
                        self.allocation_of::<T>(&output, name)?,
                        match &staged {
                            Some(source) => self.allocation_of::<T>(source, name)?,
                            None => self.elementwise_operand_buffer(&operand, name)?,
                        },
                    ],
                )
            })?;
        }
        self.release_completed_staging();
        Ok(output)
    }
}

#[cfg(test)]
#[path = "activation/tests.rs"]
mod tests;
