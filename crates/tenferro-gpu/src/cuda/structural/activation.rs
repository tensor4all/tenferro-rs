//! Fused real-float activations on CUDA: one launch, one pass per element.
//!
//! Backs the optional [`tenferro_tensor::Engine::fused_activation_read`] fast path. The
//! kernel is not handwritten here: the activation is a [`FusionPlan`] over the catalogue's
//! element-wise vocabulary, which the kernel crate's fusion emitter turns into one CUDA
//! entry (`t4a_fused_elementwise`) built from the same `abi.cuh` helpers the
//! per-operation entries use and compiled with `--fmad=false` (no contraction across
//! instructions, as in the composite where each operation rounds its own result), so an
//! instruction is the same device code on the same bits either way. The fused output therefore equals
//! the composite formulation's bit for bit for non-NaN inputs, and a NaN input gives NaN
//! on both, possibly with a different sign or payload. See [`softplus_plan`] for why the
//! different operations agree.
//!
//! Every [`ActivationOp`] has a fused form here: softplus (#2530), then sigmoid, silu,
//! gelu and gelu_tanh (#2971), which need the constant operands and the compare/select of
//! the catalogue's fusion vocabulary (`FusionOperand::Const`, `FusionOp::Select`, in ABI 16). A non-`F32`/`F64` dtype declines with `Ok(None)` so
//! the caller keeps the shared composite.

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

/// The fused region of `op` over one input `v0`.
fn activation_plan(op: ActivationOp, dtype: t4a_cuda_kernels::DType) -> FusionPlan {
    match op {
        ActivationOp::Sigmoid => sigmoid_plan(dtype),
        ActivationOp::Silu => silu_plan(dtype),
        ActivationOp::Softplus => softplus_plan(dtype),
        ActivationOp::Gelu => gelu_plan(dtype),
        ActivationOp::GeluTanh => gelu_tanh_plan(dtype),
    }
}

/// A scalar literal operand (rounded to `f32` in an `F32` plan by the emitter).
fn constant(value: f64) -> FusionOperand {
    FusionOperand::constant(value)
}

/// One instruction row: the operation and its operands.
type Row = (FusionOp, Vec<FusionOperand>);

/// A one-input, one-output plan over `rows`; the live-out is the last instruction.
fn build_plan(dtype: t4a_cuda_kernels::DType, rows: Vec<Row>) -> FusionPlan {
    let last = rows.len() as u32 - 1;
    FusionPlan {
        dtype,
        inputs: 1,
        instructions: rows
            .into_iter()
            .map(|(op, operands)| FusionInstruction { op, operands })
            .collect(),
        outputs: vec![FusionOperand::Value(last)],
    }
}

/// The sigmoid instructions over input `v0`, `v0..v6`, the result being `v6`.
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
fn sigmoid_rows() -> Vec<Row> {
    use FusionOperand::{Input, Value};
    vec![
        (FusionOp::Neg, vec![Input(0)]),
        (FusionOp::Gt, vec![Input(0), Value(0)]),
        (FusionOp::Select, vec![Value(1), Value(0), Input(0)]),
        (FusionOp::Exp, vec![Value(2)]),
        (FusionOp::Select, vec![Value(1), constant(1.0), Value(3)]),
        (FusionOp::Add, vec![constant(1.0), Value(3)]),
        (FusionOp::Div, vec![Value(4), Value(5)]),
    ]
}

/// Sigmoid as one fused region (see [`sigmoid_rows`]).
fn sigmoid_plan(dtype: t4a_cuda_kernels::DType) -> FusionPlan {
    build_plan(dtype, sigmoid_rows())
}

/// SiLU as one fused region: the sigmoid rows then `v7 = x * v6`.
fn silu_plan(dtype: t4a_cuda_kernels::DType) -> FusionPlan {
    use FusionOperand::{Input, Value};
    let mut rows = sigmoid_rows();
    rows.push((FusionOp::Mul, vec![Input(0), Value(6)]));
    build_plan(dtype, rows)
}

/// Exact GELU `x/2 * (1 + erf(x / sqrt(2)))` in the composite's order:
///
/// ```text
/// v0 = x * (1/sqrt 2)   v3 = x * v2
/// v1 = erf(v0)          v4 = v3 * 0.5
/// v2 = 1 + v1
/// ```
fn gelu_plan(dtype: t4a_cuda_kernels::DType) -> FusionPlan {
    use FusionOperand::{Input, Value};
    build_plan(
        dtype,
        vec![
            (
                FusionOp::Mul,
                vec![Input(0), constant(std::f64::consts::FRAC_1_SQRT_2)],
            ),
            (FusionOp::Erf, vec![Value(0)]),
            (FusionOp::Add, vec![constant(1.0), Value(1)]),
            (FusionOp::Mul, vec![Input(0), Value(2)]),
            (FusionOp::Mul, vec![Value(3), constant(0.5)]),
        ],
    )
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
fn gelu_tanh_plan(dtype: t4a_cuda_kernels::DType) -> FusionPlan {
    use FusionOperand::{Input, Value};
    build_plan(
        dtype,
        vec![
            (FusionOp::Mul, vec![Input(0), Input(0)]),
            (FusionOp::Mul, vec![Value(0), Input(0)]),
            (FusionOp::Mul, vec![Value(1), constant(GELU_TANH_CUBIC)]),
            (FusionOp::Add, vec![Input(0), Value(2)]),
            (FusionOp::Mul, vec![Value(3), constant(SQRT_2_OVER_PI)]),
            (FusionOp::Tanh, vec![Value(4)]),
            (FusionOp::Add, vec![constant(1.0), Value(5)]),
            (FusionOp::Mul, vec![Input(0), Value(6)]),
            (FusionOp::Mul, vec![Value(7), constant(0.5)]),
        ],
    )
}

/// Softplus as one fused region over input `v0`:
///
/// ```text
/// v1 = |v0|             v4 = log1p(v3)        // tail = log1p(exp(-|x|))
/// v2 = -v1              v5 = v0 + v4          // x + tail
/// v3 = exp(v2)          v6 = max(v5, v4)      // x > 0 ? x + tail : tail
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
///   `x = +0`, where the composite keeps `+0` and `v2` is `-0`. `exp(+-0) = 1`, so `exp`
///   and the tail are the same value either way.
/// - The composite then returns `x > 0 ? x + tail : tail`. The tail is never negative
///   and rounding is monotone, so `x > 0` gives `x + tail >= tail` and `x <= 0` gives
///   `x + tail <= tail`. Where the larger operand is not unique the two operands are the
///   same value, so `max(v5, v4)`, being `fmax` over two non-NaN values and hence one of
///   them, returns the composite's result. A tiny negative `x` can
///   round `x + tail` to `tail`, and that case falls under the same equality. A signed
///   zero cannot differ either: `x + tail` is a zero only when `x` is one, and then it
///   is `+0`, which is the tail.
/// - At `x = +-inf` the tail is `log1p(0) = 0`, so the result is `inf` and `0` as in the
///   composite.
/// - A NaN `x` makes both `max` operands NaN, so the result is NaN, but its sign and
///   payload need not match the composite's.
fn softplus_plan(dtype: t4a_cuda_kernels::DType) -> FusionPlan {
    use FusionOperand::{Input, Value};
    let instruction = |op, operands: &[FusionOperand]| FusionInstruction {
        op,
        operands: operands.to_vec(),
    };
    FusionPlan {
        dtype,
        inputs: 1,
        instructions: vec![
            instruction(FusionOp::Abs, &[Input(0)]),
            instruction(FusionOp::Neg, &[Value(0)]),
            instruction(FusionOp::Exp, &[Value(1)]),
            instruction(FusionOp::Log1p, &[Value(2)]),
            instruction(FusionOp::Add, &[Input(0), Value(3)]),
            instruction(FusionOp::Max, &[Value(4), Value(3)]),
        ],
        outputs: vec![Value(5)],
    }
}

impl CudaEngine {
    /// The CUDA [`tenferro_tensor::Engine::fused_activation_read`] fast path.
    ///
    /// Declines (`Ok(None)`) a dtype other than `F32`/`F64`. A flat operand is read in place; a strided view is staged once, since the
    /// emitted region addresses a flat domain. The output is a fresh compact
    /// tensor allocated like the per-operation element-wise outputs.
    pub(super) fn fused_activation(
        &mut self,
        op: ActivationOp,
        input: TensorRead<'_>,
    ) -> crate::Result<Option<Tensor>> {
        if !matches!(input.dtype(), DType::F32 | DType::F64) {
            return Ok(None);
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
            return Ok(Some(output));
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
        Ok(Some(output))
    }
}

#[cfg(test)]
#[path = "activation/tests.rs"]
mod tests;
