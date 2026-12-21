//! The runtime's prepared elementwise regions on CUDA: one launch per region (#2972).
//!
//! [`tenferro_tensor::TensorFusion::execute_elementwise_fusion`] hands a backend the whole
//! instruction sequence the planner already fused into one region. The CPU engine answers it
//! with its fused kernels; this engine answers it with the catalogue's fusion vocabulary: the
//! region is translated into a [`FusionPlan`], the kernel crate's emitter turns that into one
//! CUDA entry (`t4a_fused_elementwise`), and the region runs as **one** launch instead of one
//! launch per instruction.
//!
//! The emitted entry is built from the same `abi.cuh` helpers the per-operation entries use, and
//! it is compiled with `--fmad=false` (see [`crate::cuda::fusion`]): inside one fused kernel the
//! compiler could otherwise contract a `Mul` and the `Add` that reads it into one FMA, rounding
//! once where the per-operation launches — separate kernels, so nothing contracts across them —
//! round twice. Each instruction therefore rounds where its per-operation entry does, and a
//! covered region's outputs are meant to be bit-identical to the per-instruction fallback's, for
//! `F32` and `F64` alike; the device tests compare them bit for bit on inputs chosen so that every
//! instruction of each chain reaches the compared output. The two paths differ only in how many
//! launches it takes to produce them. [`activation`](super::activation) is the same
//! mechanism for one activation; this module is the general region.
//!
//! # The covered vocabulary
//!
//! Everything [`ElementwiseFusionOp`] names except the operations the emitter cannot write:
//!
//! - `Conj` is the complex-only conjugation; a real region is its identity and a complex one is
//!   outside this path (see below).
//! - `Remainder` has no fusion instruction, exactly as on the CPU (`strided_fused` has none).
//! - `Subtract` is emitted as the vocabulary's `Neg` followed by its `Add`: `a - b` and
//!   `a + (-b)` are the same IEEE operation on every non-NaN result, and `t4a_cuda_add` over
//!   `t4a_cuda_neg` is how the emitter would spell it.
//! - An activation (`Sigmoid`, `Silu`, `Softplus`, `Gelu`, `GeluTanh`) is spliced as the rows
//!   of [`activation_fragment`], the constructor the standalone activation kernel is built
//!   from, so the activation stays inside the region (no second launch, no region break) and
//!   its value is the standalone kernel's bit for bit. The fragment's compare mask is read only
//!   by its own `Select` rows and is never a live-out.
//!
//! # What declines, and why it must not error
//!
//! A region this path cannot serve returns `Ok(None)`, which the runtime reads as "run this
//! region instruction by instruction" — the per-operation entries are the fallback, so nothing
//! is lost. Declining is the answer for:
//!
//! - a dtype other than `F32`/`F64`, including every complex region (`Conj` is complex-only and
//!   the complex division the emitter writes is not the per-operation entry's),
//! - an input whose metadata view is a `BroadcastInDim`: the emitted entry addresses one flat
//!   domain with an identity read per input, and a broadcast input needs a layout it does not
//!   take. The same goes for an input that is not one flat compact span of its allocation, or
//!   that does not share the region's shape (with identity views, every input has it),
//! - a region with several outputs where one is a mask, an op without an instruction, an
//!   instruction operand that is not yet produced, and a region above the emitter's instruction
//!   or parameter budget.
//!
//! # Prepared regions
//!
//! Emitting and compiling are per *region shape*, not per call: the emitted source is a few tens
//! of kilobytes of C++ and one NVRTC compilation costs milliseconds. A [`FusionPlan`] carries
//! the instruction sequence and dtype but no tensor geometry, so one prepared region serves
//! every call with the same shape of work, whatever the element count and pointers. The
//! prepared set lives on the engine for its lifetime, beside the prepared catalogue dispatchers
//! and with the same policy, bounded by [`REGION_CAPACITY`] and evicting the least recently
//! used region (a hit moves its region to the back; the front is evicted).

use t4a_cuda_kernels::fusion::{
    FusionInstruction, FusionOp, FusionOperand, FusionPlan, MAX_FUSION_INSTRUCTIONS,
    MAX_FUSION_PARAMETER_BYTES,
};
use t4a_cuda_runtime::UninitBuffer;
use tenferro_tensor::backend::{
    ElementwiseFusionInputView, ElementwiseFusionOp, ElementwiseFusionPlan,
};
use tenferro_tensor::{ActivationOp, DType, Tensor};

use super::activation::activation_fragment;
use super::{
    alloc_uninit_tensor_bytes, count_i64, region_is_flat, tensor_from_buffer, CudaEngine, Region,
};
use crate::cuda::fusion::PreparedFusion;
use crate::cuda::runtime::CudaRuntime;

/// The prepared fused regions one engine keeps.
///
/// A prepared region is a compiled and bound module, so the set is the engine's working set of
/// region shapes and not a per-call cache: an ordinary program has a handful. Eight covers the
/// regions a prepared program can hold live in one session with room to spare, and the least
/// recently used entry is dropped beyond it, which costs one recompilation when the program
/// returns to it.
const REGION_CAPACITY: usize = 8;

/// The dtype the emitter writes its entry in, or `None` for a region this path does not serve.
fn fused_dtype(dtype: DType) -> Option<t4a_cuda_kernels::DType> {
    match dtype {
        DType::F32 => Some(t4a_cuda_kernels::DType::F32),
        DType::F64 => Some(t4a_cuda_kernels::DType::F64),
        _ => None,
    }
}

/// The fusion instruction one [`ElementwiseFusionOp`] is emitted as, if the vocabulary has one.
fn fusion_op(op: ElementwiseFusionOp) -> Option<FusionOp> {
    Some(match op {
        ElementwiseFusionOp::Add => FusionOp::Add,
        ElementwiseFusionOp::Multiply => FusionOp::Mul,
        ElementwiseFusionOp::Divide => FusionOp::Div,
        ElementwiseFusionOp::Negate => FusionOp::Neg,
        ElementwiseFusionOp::Abs => FusionOp::Abs,
        ElementwiseFusionOp::Maximum => FusionOp::Max,
        ElementwiseFusionOp::Minimum => FusionOp::Min,
        ElementwiseFusionOp::Clamp => FusionOp::Clamp,
        ElementwiseFusionOp::Exp => FusionOp::Exp,
        ElementwiseFusionOp::Log => FusionOp::Log,
        ElementwiseFusionOp::Sin => FusionOp::Sin,
        ElementwiseFusionOp::Cos => FusionOp::Cos,
        ElementwiseFusionOp::Tanh => FusionOp::Tanh,
        ElementwiseFusionOp::Sqrt => FusionOp::Sqrt,
        ElementwiseFusionOp::Rsqrt => FusionOp::Rsqrt,
        ElementwiseFusionOp::Pow => FusionOp::Pow,
        ElementwiseFusionOp::Expm1 => FusionOp::Expm1,
        ElementwiseFusionOp::Log1p => FusionOp::Log1p,
        ElementwiseFusionOp::Erf => FusionOp::Erf,
        // Emitted as the `Neg`/`Add` pair; see the module documentation.
        ElementwiseFusionOp::Subtract => return None,
        // No instruction in the vocabulary, and a real region's conjugation is its identity but
        // a complex one's is not — either way the per-operation entries are the answer.
        ElementwiseFusionOp::Remainder
        | ElementwiseFusionOp::Conj
        | ElementwiseFusionOp::Erfc
        | ElementwiseFusionOp::Xlogy => return None,
        // An activation is not one instruction: `fusion_plan` splices its fragment instead.
        ElementwiseFusionOp::Sigmoid
        | ElementwiseFusionOp::Silu
        | ElementwiseFusionOp::Softplus
        | ElementwiseFusionOp::Gelu
        | ElementwiseFusionOp::GeluTanh => return None,
    })
}

/// The activation an [`ElementwiseFusionOp`] is, if it is one.
fn activation_op(op: ElementwiseFusionOp) -> Option<ActivationOp> {
    Some(match op {
        ElementwiseFusionOp::Sigmoid => ActivationOp::Sigmoid,
        ElementwiseFusionOp::Silu => ActivationOp::Silu,
        ElementwiseFusionOp::Softplus => ActivationOp::Softplus,
        ElementwiseFusionOp::Gelu => ActivationOp::Gelu,
        ElementwiseFusionOp::GeluTanh => ActivationOp::GeluTanh,
        _ => return None,
    })
}

/// Translate one runtime region into the catalogue's fusion vocabulary.
///
/// `None` when the region is outside the covered vocabulary: a dtype other than `F32`/`F64`, a
/// `BroadcastInDim` input view, an operation without an instruction, a non-topological operand,
/// or a plan above the emitter's instruction or parameter budget.
fn fusion_plan(plan: &ElementwiseFusionPlan) -> Option<FusionPlan> {
    let dtype = fused_dtype(plan.dtype())?;
    if plan
        .input_views()
        .iter()
        .any(|view| !matches!(view, ElementwiseFusionInputView::Identity))
    {
        return None;
    }
    let input_count = plan.input_count();
    // The region's value ids are the inputs, then one per instruction in order, which is how the
    // planner builds them (`tenferro-runtime`'s `build_elementwise_fusion_plan`).
    let mut produced: Vec<u32> = Vec::with_capacity(plan.ops().len());
    let mut instructions: Vec<FusionInstruction> = Vec::with_capacity(plan.ops().len());
    let operand = |id: usize, produced: &[u32]| -> Option<FusionOperand> {
        Some(if id < input_count {
            FusionOperand::Input(u32::try_from(id).ok()?)
        } else {
            FusionOperand::Value(*produced.get(id - input_count)?)
        })
    };
    for inst in plan.ops() {
        let inputs = inst
            .inputs()
            .iter()
            .map(|&id| operand(id, &produced))
            .collect::<Option<Vec<_>>>()?;
        if let Some(activation) = activation_op(inst.op()) {
            // The standalone activation kernel's own rows, renumbered after the instructions
            // already emitted: one producer for both forms, so the folded value is the
            // standalone kernel's bit for bit. Its mask is read only inside the fragment.
            let [input] = <[FusionOperand; 1]>::try_from(inputs).ok()?;
            let base = u32::try_from(instructions.len()).ok()?;
            let (fragment, _result) = activation_fragment(activation, input, base);
            instructions.extend(fragment);
        } else if inst.op() == ElementwiseFusionOp::Subtract {
            let [lhs, rhs] = <[FusionOperand; 2]>::try_from(inputs).ok()?;
            let negated = u32::try_from(instructions.len()).ok()?;
            instructions.push(FusionInstruction {
                op: FusionOp::Neg,
                operands: vec![rhs],
            });
            instructions.push(FusionInstruction {
                op: FusionOp::Add,
                operands: vec![lhs, FusionOperand::Value(negated)],
            });
        } else {
            let op = fusion_op(inst.op())?;
            // A plan with the wrong operand count for its op is not one the emitter can
            // write; decline it before any destination exists, like every other refusal.
            if inputs.len() != op.arity() {
                return None;
            }
            instructions.push(FusionInstruction {
                op,
                operands: inputs,
            });
        }
        produced.push(u32::try_from(instructions.len() - 1).ok()?);
    }
    let outputs = plan
        .outputs()
        .iter()
        .map(|&id| operand(id, &produced))
        .collect::<Option<Vec<_>>>()?;
    if instructions.len() > MAX_FUSION_INSTRUCTIONS {
        return None;
    }
    // One pointer per input and per output, plus the element count: 8 bytes each, since the
    // entry takes 64-bit device pointers and a `long long` count whatever the dtype. This is the
    // emitter's own measure (`t4a_cuda_kernels::fusion`'s `validate` computes
    // `(inputs + outputs + 1) * 8` against the same constant), so the check only turns the
    // emitter's `FusionTooLarge` into a decline: a region beyond the budget keeps the
    // per-instruction path rather than fail.
    if (input_count + outputs.len() + 1) * 8 > MAX_FUSION_PARAMETER_BYTES {
        return None;
    }
    if input_count == 0 || outputs.is_empty() {
        return None;
    }
    Some(FusionPlan {
        dtype,
        inputs: u32::try_from(input_count).ok()?,
        instructions,
        outputs,
    })
}

/// The shape every identity-view input of a region shares, or `None` when they differ.
///
/// The planner folds broadcasting into the input views, so a region whose inputs are read as
/// they are has one shape across all of them; anything else is a region this path does not
/// address.
fn region_shape(inputs: &[&Tensor]) -> Option<Vec<usize>> {
    let shape = inputs.first()?.shape().to_vec();
    inputs
        .iter()
        .all(|input| input.shape() == shape.as_slice())
        .then_some(shape)
}

/// The prepared fused regions one engine reuses across calls.
///
/// Owner: the [`CudaEngine`], for its whole lifetime. An entry is a compiled and bound module,
/// created on the first call that needs its region and dropped with the engine or when
/// [`REGION_CAPACITY`] evicts it.
#[derive(Default)]
pub(crate) struct FusedRegionKernels {
    entries: Vec<(FusionPlan, PreparedFusion)>,
}

impl FusedRegionKernels {
    /// The prepared region for `plan`, preparing it on first use.
    ///
    /// # Errors
    ///
    /// As [`PreparedFusion::prepare`]: the emitter's refusal of the plan, NVRTC's refusal of
    /// the emitted source, or the runtime's failure to bind the entry.
    fn prepared(
        &mut self,
        runtime: &CudaRuntime,
        plan: &FusionPlan,
    ) -> crate::Result<&PreparedFusion> {
        match self.entries.iter().position(|(known, _)| known == plan) {
            Some(position) => {
                // Most recently used last, so eviction drops the region used longest ago.
                let entry = self.entries.remove(position);
                self.entries.push(entry);
            }
            None => {
                let prepared = PreparedFusion::prepare(runtime, plan)?;
                if self.entries.len() == REGION_CAPACITY {
                    self.entries.remove(0);
                }
                self.entries.push((plan.clone(), prepared));
            }
        }
        Ok(&self.entries.last().expect("an entry was pushed above").1)
    }
}

impl CudaEngine {
    /// The CUDA [`tenferro_tensor::TensorFusion::execute_elementwise_fusion`] fast path.
    ///
    /// One launch per region for a region in the covered vocabulary; `Ok(None)` — the
    /// per-instruction fallback — for everything else, which is a decline and not an error.
    ///
    /// # Errors
    ///
    /// A broken engine, an operand of another runtime or allocation domain, and the failures of
    /// preparing or admitting the fused launch. No refusal of the *region* is an error.
    pub(super) fn elementwise_region(
        &mut self,
        inputs: &[&Tensor],
        plan: &ElementwiseFusionPlan,
    ) -> crate::Result<Option<Vec<Tensor>>> {
        const NAME: &str = "execute_elementwise_fusion";
        // An engine the runtime marked broken accepts no further numerical submission.
        self.ensure_healthy()
            .map_err(|error| crate::Error::runtime_state(NAME, error.to_string()))?;
        if inputs.len() != plan.input_count() {
            return Ok(None);
        }
        let Some(fusion) = fusion_plan(plan) else {
            return Ok(None);
        };
        let Some(shape) = region_shape(inputs) else {
            return Ok(None);
        };
        // The emitted entry reads `in[index]` over one flat domain, so every input has to be the
        // flat region of its own allocation: an offset, a permuted stride or a staged view has
        // no place in it and keeps the per-instruction path, which resolves layouts itself.
        let mut sources = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input.dtype() != plan.dtype() {
                return Ok(None);
            }
            let region: Region<'_> = self.owned_region(input, NAME)?;
            if !region_is_flat(&region) || region.shape != shape {
                return Ok(None);
            }
            sources.push(region.storage.allocation());
        }
        let len = count_i64(&shape, NAME)?;
        // Nothing to visit: the launch planner would refuse an empty grid, and the
        // per-instruction path reads no element either.
        if len == 0 {
            return Ok(None);
        }
        let mut destinations: Vec<UninitBuffer> = Vec::with_capacity(fusion.outputs.len());
        for _ in 0..fusion.outputs.len() {
            destinations.push(alloc_uninit_tensor_bytes(
                self.runtime(),
                plan.dtype(),
                &shape,
            )?);
        }
        let runtime = self.runtime().clone();
        {
            let mut kernels = self.fused_regions.borrow_mut();
            let prepared = kernels.prepared(&runtime, &fusion)?;
            let destinations: Vec<&UninitBuffer> = destinations.iter().collect();
            prepared.launch_overwriting(len, &destinations, &sources)?;
        }
        self.release_completed_staging();
        let mut outputs = Vec::with_capacity(destinations.len());
        for destination in destinations {
            // SAFETY: the launch admitted above writes every element of every destination
            // (the emitted entry assigns each output for each index it visits) on this stream.
            let buffer = unsafe { destination.assume_init() };
            outputs.push(tensor_from_buffer(
                self.runtime(),
                plan.dtype(),
                &shape,
                buffer,
            )?);
        }
        Ok(Some(outputs))
    }
}

#[cfg(test)]
#[path = "elementwise_region/tests.rs"]
mod tests;
