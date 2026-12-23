//! Pre-validated light engine entry for direct-call programs (tenferro-rs#2874 stage 3).
//!
//! A [`LightProgram`] lives lazily inside [`crate::Prepared`] (`Arc<OnceLock<Option<LightProgram>>>`)
//! so its key is that `Prepared`'s `(VariantKey, InputSignature, EngineTarget, RuntimeEpoch)`
//! plus the engine's thread budget captured when each [`LightKernel`] is lowered.
//!
//! The runtime knows no CPU-specific type: it resolves static slot layouts from
//! `InputSignature` plus folded `input_views`, asks [`ExecutionEngine::prepare_light_kernel`]
//! for a pre-validated [`LightKernel`] per instruction, and invokes the returned
//! function pointer during `run_direct`.

use std::any::Any;
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use tenferro_core_ops::PrimitiveOpKind;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::shape_extent::ShapeExtent;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_tensor::{DType, MemoryKind, Placement, ShapeVec, StrideVec, Tensor, TensorRead};
use tinyvec::TinyVec;

use crate::exec::{ExecInstruction, ExecOp, InputView};
use crate::runtime::machinery::preparation::PreparedProgramRoot;
use crate::runtime::machinery::schedule::ScheduledNode;
use crate::runtime::{ExecutionEngine, InputSignature};
use crate::Result;

/// Statically resolved layout of one operand or output at light-kernel build time.
#[derive(Clone, Debug, PartialEq, Eq)]
#[doc(hidden)]
pub struct LightKernelLayout {
    pub dims: ShapeVec,
    pub strides: StrideVec,
    /// Constant element offset delta added by folded views on top of the slot's
    /// runtime base offset.
    pub offset_delta: isize,
}

impl LightKernelLayout {
    /// Compute the inclusive `(min, max)` element offset relative to a slot's
    /// runtime base offset, or `Some(None)` for an empty layout (zero extent).
    /// Returns `None` if offset arithmetic overflows `i128`.
    #[must_use]
    pub fn relative_span(&self) -> Option<Option<(i128, i128)>> {
        if self.dims.len() != self.strides.len() {
            return None;
        }
        if self.dims.contains(&0) {
            return Some(None);
        }
        let mut lo = i128::try_from(self.offset_delta).ok()?;
        let mut hi = lo;
        for (&dim, &stride) in self.dims.iter().zip(self.strides.iter()) {
            if dim > 1 {
                let reach = i128::try_from(dim - 1)
                    .ok()?
                    .checked_mul(i128::try_from(stride).ok()?)?;
                if reach < 0 {
                    lo = lo.checked_add(reach)?;
                } else {
                    hi = hi.checked_add(reach)?;
                }
            }
        }
        Some(Some((lo, hi)))
    }
}

/// Input layout and precomputed relative bounds stored in a [`LightKernel`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[doc(hidden)]
pub struct LightInputSpec {
    pub dims: ShapeVec,
    pub strides: StrideVec,
    pub offset_delta: isize,
    /// Inclusive `(min, max)` offset relative to the runtime slot's base offset,
    /// or `None` when the input layout is empty.
    pub span: Option<(i128, i128)>,
}

/// Request passed to [`ExecutionEngine::prepare_light_kernel`] to lower one instruction.
#[derive(Debug)]
#[doc(hidden)]
pub struct LightKernelRequest<'a> {
    pub op: PrimitiveOpKind,
    pub input_dtypes: &'a [DType],
    pub output_dtype: DType,
    pub inputs: &'a [LightKernelLayout],
    pub output: &'a LightKernelLayout,
    pub output_placement: &'a Placement,
    pub perm: Option<&'a [usize]>,
    pub broadcast_dims: Option<&'a [usize]>,
}

/// Monomorphized light-kernel invocation pointer chosen at lowering time.
///
/// Returning `Ok(Some(tensor))` completes the instruction; `Ok(None)` declines
/// (for example on a thread-budget mismatch) so the runtime falls back to the
/// standard instruction path; `Err(e)` propagates the typed execution error.
#[doc(hidden)]
pub type LightKernelFn =
    fn(&mut dyn Any, &LightKernel, &[TensorRead<'_>]) -> Result<Option<Tensor>>;

/// Pre-validated kernel entry for one instruction of a [`LightProgram`].
#[doc(hidden)]
pub struct LightKernel {
    pub call: LightKernelFn,
    pub output_dims: ShapeVec,
    pub output_strides: StrideVec,
    pub output_len: usize,
    pub output_byte_len: usize,
    pub output_placement: Placement,
    pub inputs: TinyVec<[LightInputSpec; 2]>,
    pub thread_budget: usize,
    /// Engine-owned immutable prevalidated plan/token (e.g., `ValidatedDestinationLayout`,
    /// `CopyPlan`, or fused traversal plan).
    pub plan: Option<Arc<dyn Any + Send + Sync>>,
    /// Logical heap bytes owned by `plan` beyond `size_of_val(plan.as_ref())`
    /// (for example, spilled shape/stride vectors inside an engine's plan struct).
    pub plan_heap_bytes: usize,
}

impl LightKernel {
    /// This kernel's metadata plus its plan.
    #[cfg(test)]
    pub(crate) fn logical_retained_bytes(&self) -> Option<usize> {
        self.metadata_retained_bytes()?
            .checked_add(self.plan_retained_bytes()?)
    }

    /// The plan shell and the heap bytes the engine reported for it.
    fn plan_retained_bytes(&self) -> Option<usize> {
        self.plan.as_ref().map_or(Some(0), |plan| {
            std::mem::size_of_val(plan.as_ref()).checked_add(self.plan_heap_bytes)
        })
    }

    /// Heap bytes this kernel owns itself, excluding its possibly shared plan.
    fn metadata_retained_bytes(&self) -> Option<usize> {
        let mut total = 0usize;
        if self.output_dims.is_heap() {
            total = total.checked_add(
                self.output_dims
                    .len()
                    .checked_mul(std::mem::size_of::<usize>())?,
            )?;
        }
        if self.output_strides.is_heap() {
            total = total.checked_add(
                self.output_strides
                    .len()
                    .checked_mul(std::mem::size_of::<isize>())?,
            )?;
        }
        if let MemoryKind::Other(label) = &self.output_placement.memory_kind {
            total = total.checked_add(label.len())?;
        }
        if self.inputs.is_heap() {
            total = total.checked_add(
                self.inputs
                    .len()
                    .checked_mul(std::mem::size_of::<LightInputSpec>())?,
            )?;
        }
        for input in &self.inputs {
            if input.dims.is_heap() {
                total = total
                    .checked_add(input.dims.len().checked_mul(std::mem::size_of::<usize>())?)?;
            }
            if input.strides.is_heap() {
                total = total.checked_add(
                    input
                        .strides
                        .len()
                        .checked_mul(std::mem::size_of::<isize>())?,
                )?;
            }
        }
        Some(total)
    }
}

impl fmt::Debug for LightKernel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LightKernel")
            .field("output_dims", &self.output_dims)
            .field("output_strides", &self.output_strides)
            .field("output_len", &self.output_len)
            .field("thread_budget", &self.thread_budget)
            .finish_non_exhaustive()
    }
}

/// Execution classification of one instruction slot in a [`LightProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LightEntryKind {
    /// Lowered to a pre-validated [`LightKernel`].
    Light,
    /// Standalone metadata-only view over a borrowed `ExecSlot::Read`
    /// (`execute_backend_view_op`); not a missing lane.
    MetadataView,
    /// Last-use owned compact `Reshape` handled by zero-copy `try_reshape_in_place`
    /// (`dispatch.rs`); not a missing lane.
    InPlaceReshape,
    /// Unsupported op, dtype, or layout that falls back to standard dispatch and
    /// increments `light_fallback_count`.
    Fallback,
}

/// Per-instruction light-kernel table cached on a [`crate::Prepared`] handle.
#[derive(Debug)]
pub(crate) struct LightProgram {
    pub(crate) entries: Box<[Option<LightKernel>]>,
    pub(crate) kinds: Box<[LightEntryKind]>,
}

#[derive(Clone, Debug)]
struct SlotLayout {
    dtype: DType,
    dims: ShapeVec,
    strides: StrideVec,
    offset_delta: isize,
    is_borrowed_read: bool,
    host_only: bool,
    placement: Placement,
}

impl SlotLayout {
    fn to_kernel_layout(&self) -> LightKernelLayout {
        LightKernelLayout {
            dims: self.dims.clone(),
            strides: self.strides.clone(),
            offset_delta: self.offset_delta,
        }
    }
}

impl LightProgram {
    pub(crate) fn logical_retained_bytes(&self) -> Option<usize> {
        let mut total = std::mem::size_of_val(self.entries.as_ref())
            .checked_add(std::mem::size_of_val(self.kinds.as_ref()))?;
        // An engine may hand several kernels the same plan allocation.
        let mut charged_plans = HashSet::new();
        for kernel in self.entries.iter().flatten() {
            total = total.checked_add(kernel.metadata_retained_bytes()?)?;
            if let Some(plan) = &kernel.plan
                && charged_plans.insert(Arc::as_ptr(plan).cast::<u8>())
            {
                total = total.checked_add(kernel.plan_retained_bytes()?)?;
            }
        }
        Some(total)
    }

    /// Attempt to build a [`LightProgram`] for `root` and `signature` on `engine`.
    ///
    /// Returns `None` when the program is ineligible (extension instructions,
    /// collectives, transfers, or non-flat schedules) or when no instruction
    /// receives a light kernel.
    pub(crate) fn build(
        root: &PreparedProgramRoot,
        signature: &InputSignature,
        engine: &mut dyn ExecutionEngine,
    ) -> Option<Self> {
        if !root.runs_flat_single_domain() || root.needs_extension_caches() {
            return None;
        }
        let schedule = root.schedule();
        if schedule.nodes().iter().any(|node| {
            matches!(
                node,
                ScheduledNode::Transfer(_) | ScheduledNode::Collective(_)
            )
        }) {
            return None;
        }
        let program = root.staging();
        if program.instructions.is_empty() || program.input_slots.len() != signature.entries().len()
        {
            return None;
        }

        let mut slot_info: Vec<Option<SlotLayout>> = vec![None; program.n_slots];
        for (&slot, entry) in program.input_slots.iter().zip(signature.entries().iter()) {
            if slot >= program.n_slots {
                return None;
            }
            let host_only =
                entry.backend_family().is_none() && !matches!(entry.dtype(), DType::External(_));
            slot_info[slot] = Some(SlotLayout {
                dtype: entry.dtype(),
                dims: entry.shape().iter().copied().collect(),
                strides: entry.strides().iter().copied().collect(),
                offset_delta: 0,
                is_borrowed_read: true,
                host_only,
                placement: entry.placement().clone(),
            });
        }

        let mut entries = Vec::with_capacity(program.instructions.len());
        let mut kinds = Vec::with_capacity(program.instructions.len());
        let mut lowered_count = 0usize;

        for inst in &program.instructions {
            let (entry, kind) = lower_instruction(inst, &mut slot_info, engine);
            if entry.is_some() {
                lowered_count += 1;
            }
            entries.push(entry);
            kinds.push(kind);
        }

        if lowered_count == 0 {
            return None;
        }
        Some(Self {
            entries: entries.into_boxed_slice(),
            kinds: kinds.into_boxed_slice(),
        })
    }
}

fn lower_instruction(
    inst: &ExecInstruction,
    slot_info: &mut [Option<SlotLayout>],
    engine: &mut dyn ExecutionEngine,
) -> (Option<LightKernel>, LightEntryKind) {
    // Resolve composed inputs (slot layout + folded `input_views`).
    let mut composed_inputs: Vec<Option<SlotLayout>> = Vec::with_capacity(inst.input_slots.len());
    for (input_idx, &slot) in inst.input_slots.iter().enumerate() {
        let Some(mut layout) = slot_info.get(slot).and_then(Clone::clone) else {
            composed_inputs.push(None);
            continue;
        };
        let mut ok = true;
        for (view_input, view) in &inst.input_views {
            if *view_input == input_idx {
                match apply_input_view_layout(&layout, view) {
                    Some(next) => layout = next,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        composed_inputs.push(ok.then_some(layout));
    }

    // 1. Standalone metadata-only view over a borrowed `ExecSlot::Read`
    //    (`execute_backend_view_op` in `dispatch.rs`).
    if inst.input_slots.len() == 1
        && inst.output_slots.len() == 1
        && let Some(view) = InputView::from_op(&inst.op)
        && let Some(input_layout) = composed_inputs[0].as_ref()
        && input_layout.is_borrowed_read
        && let Some(mut viewed) = apply_input_view_layout(input_layout, &view)
    {
        // `execute_backend_view_op` materializes this view's offset directly
        // into the `ExecSlot::Read` stored in `output_slots[0]`, so downstream
        // instructions reading this slot start with `offset_delta == 0`.
        viewed.offset_delta = 0;
        slot_info[inst.output_slots[0]] = Some(viewed);
        return (None, LightEntryKind::MetadataView);
    }

    // 2. Last-use owned compact `Reshape` (`try_reshape_in_place` in `dispatch.rs:459-485`).
    if let Some(layout) = predict_in_place_reshape(inst, &composed_inputs) {
        slot_info[inst.output_slots[0]] = Some(layout);
        return (None, LightEntryKind::InPlaceReshape);
    }

    // 3. Eligible CPU-lowerable ops: attribute-free unary/binary elementwise +
    //    materializing Transpose/Reshape/BroadcastInDim.
    let lowered = try_prepare_light_kernel(inst, &composed_inputs, engine);

    // 4. Propagate output slot layout (compact column-major owned result) even
    //    when this instruction itself was not lowered, so downstream instructions
    //    can still be lowered.
    if let Some((kernel, out_layout)) = lowered {
        slot_info[inst.output_slots[0]] = Some(out_layout);
        return (Some(kernel), LightEntryKind::Light);
    }

    propagate_fallback_output_layout(inst, &composed_inputs, slot_info);
    (None, LightEntryKind::Fallback)
}

/// Output layout of a `Reshape` that the standard path runs as a zero-copy
/// `try_reshape_in_place` (last use of an owned compact input), or `None`.
///
/// Only an instruction whose in-place result is fully predicted here (output
/// shape evaluated, element count preserved, compact strides representable)
/// is classified [`LightEntryKind::InPlaceReshape`] and so exempt from
/// `light_fallback_count`; anything else takes the regular lowering and
/// fallback classification.
fn predict_in_place_reshape(
    inst: &ExecInstruction,
    composed_inputs: &[Option<SlotLayout>],
) -> Option<SlotLayout> {
    let ExecOp::Reshape { shape } = &inst.op else {
        return None;
    };
    let &source = inst.input_slots.first()?;
    if inst.output_slots.len() != 1
        || inst.last_use.first() != Some(&true)
        || inst.input_views.iter().any(|(input, _)| *input == 0)
        || inst
            .input_slots
            .iter()
            .filter(|&&slot| slot == source)
            .count()
            != 1
    {
        return None;
    }
    let input_layout = composed_inputs.first()?.as_ref()?;
    if input_layout.is_borrowed_read {
        return None;
    }
    let out_dims = eval_inst_shape_exprs(shape, composed_inputs)?;
    let in_count = checked_element_count(&input_layout.dims)?;
    if checked_element_count(&out_dims)? != in_count {
        return None;
    }
    let out_strides = checked_compact_strides(&out_dims)?;
    Some(SlotLayout {
        dtype: inst.dtype,
        dims: out_dims,
        strides: out_strides,
        offset_delta: 0,
        is_borrowed_read: false,
        host_only: input_layout.host_only,
        placement: input_layout.placement.clone(),
    })
}

fn try_prepare_light_kernel(
    inst: &ExecInstruction,
    composed_inputs: &[Option<SlotLayout>],
    engine: &mut dyn ExecutionEngine,
) -> Option<(LightKernel, SlotLayout)> {
    if inst.output_slots.len() != 1 {
        return None;
    }
    let op_kind = inst.op.primitive_kind()?;
    let (
        expected_data_inputs,
        out_dims,
        perm,
        broadcast_dims,
        preserve_placement,
        use_inst_input_count,
    ) = match &inst.op {
        // Attribute-free unary elementwise & analytic ops
        ExecOp::Negate
        | ExecOp::Conj
        | ExecOp::Abs
        | ExecOp::Sign
        | ExecOp::Exp
        | ExecOp::Log
        | ExecOp::Sin
        | ExecOp::Cos
        | ExecOp::Tanh
        | ExecOp::Sqrt
        | ExecOp::Rsqrt
        | ExecOp::Expm1
        | ExecOp::Log1p
        | ExecOp::Erf
        | ExecOp::Erfc
        | ExecOp::Sigmoid
        | ExecOp::Silu
        | ExecOp::Softplus
        | ExecOp::Gelu
        | ExecOp::GeluTanh => {
            if composed_inputs.len() != 1 {
                return None;
            }
            let inp = composed_inputs[0].as_ref()?;
            (1usize, inp.dims.clone(), None, None, false, true)
        }
        // Attribute-free binary elementwise ops (same-shape or rank-0 scalar broadcast)
        ExecOp::Add
        | ExecOp::Subtract
        | ExecOp::Multiply
        | ExecOp::Divide
        | ExecOp::Remainder
        | ExecOp::Pow
        | ExecOp::Xlogy => {
            if composed_inputs.len() != 2 {
                return None;
            }
            let lhs = composed_inputs[0].as_ref()?;
            let rhs = composed_inputs[1].as_ref()?;
            let out_dims = if lhs.dims == rhs.dims || rhs.dims.is_empty() {
                lhs.dims.clone()
            } else if lhs.dims.is_empty() {
                rhs.dims.clone()
            } else {
                return None;
            };
            (2usize, out_dims, None, None, false, true)
        }
        ExecOp::Maximum | ExecOp::Minimum => {
            if composed_inputs.len() != 2 {
                return None;
            }
            let lhs = composed_inputs[0].as_ref()?;
            let rhs = composed_inputs[1].as_ref()?;
            if lhs.dims != rhs.dims {
                return None;
            }
            (2usize, lhs.dims.clone(), None, None, false, true)
        }
        // Materializing structural ops (owned intermediates or non-viewable borrowed reshapes)
        ExecOp::Transpose { perm } => {
            if composed_inputs.len() != 1 {
                return None;
            }
            let inp = composed_inputs[0].as_ref()?;
            if perm.len() != inp.dims.len() {
                return None;
            }
            let mut out_dims = ShapeVec::with_capacity(perm.len());
            let mut seen = vec![false; perm.len()];
            for &axis in perm {
                if axis >= inp.dims.len() || seen[axis] {
                    return None;
                }
                seen[axis] = true;
                out_dims.push(inp.dims[axis]);
            }
            (1usize, out_dims, Some(perm.as_slice()), None, true, true)
        }
        ExecOp::Reshape { shape } => {
            if composed_inputs.is_empty() {
                return None;
            }
            let out_dims = eval_inst_shape_exprs(shape, composed_inputs)?;
            (1usize, out_dims, None, None, true, false)
        }
        ExecOp::BroadcastInDim { shape, dims } => {
            if composed_inputs.is_empty() {
                return None;
            }
            let out_dims = eval_inst_shape_exprs(shape, composed_inputs)?;
            (1usize, out_dims, None, Some(dims.as_slice()), true, false)
        }
        _ => return None,
    };

    if use_inst_input_count && composed_inputs.len() != expected_data_inputs {
        return None;
    }

    let mut input_dtypes = Vec::with_capacity(expected_data_inputs);
    let mut input_layouts = Vec::with_capacity(expected_data_inputs);
    for slot_opt in &composed_inputs[..expected_data_inputs] {
        let slot = slot_opt.as_ref()?;
        if !slot.host_only {
            return None;
        }
        input_dtypes.push(slot.dtype);
        input_layouts.push(slot.to_kernel_layout());
    }

    let out_strides = checked_compact_strides(&out_dims)?;
    let output_layout = LightKernelLayout {
        dims: out_dims.clone(),
        strides: out_strides.clone(),
        offset_delta: 0,
    };
    let output_placement = if preserve_placement {
        composed_inputs[0].as_ref()?.placement.clone()
    } else {
        Placement::default()
    };
    let request = LightKernelRequest {
        op: op_kind,
        input_dtypes: &input_dtypes,
        output_dtype: inst.dtype,
        inputs: &input_layouts,
        output: &output_layout,
        output_placement: &output_placement,
        perm,
        broadcast_dims,
    };

    let kernel = engine.prepare_light_kernel(&request)?;
    let out_slot_layout = SlotLayout {
        dtype: inst.dtype,
        dims: out_dims,
        strides: out_strides,
        offset_delta: 0,
        is_borrowed_read: false,
        host_only: true,
        placement: output_placement,
    };
    Some((kernel, out_slot_layout))
}

fn propagate_fallback_output_layout(
    inst: &ExecInstruction,
    composed_inputs: &[Option<SlotLayout>],
    slot_info: &mut [Option<SlotLayout>],
) {
    if inst.output_extents.len() != inst.output_slots.len()
        || (inst.output_slots.len() != 1 && matches!(inst.op, ExecOp::Extension(_)))
    {
        return;
    }
    if !inst
        .output_extents
        .iter()
        .flatten()
        .all(|extent| matches!(extent, ShapeExtent::Exact(_)))
    {
        return;
    }
    let Some(outputs) = infer_fallback_output_dims(inst, composed_inputs) else {
        return;
    };
    let host_only = !matches!(inst.dtype, DType::External(_))
        && composed_inputs
            .iter()
            .all(|slot| slot.as_ref().is_some_and(|s| s.host_only));
    // Every core primitive with several outputs gives them one dtype.
    for (&slot, dims) in inst.output_slots.iter().zip(outputs) {
        let Some(strides) = checked_compact_strides(&dims) else {
            continue;
        };
        slot_info[slot] = Some(SlotLayout {
            dtype: inst.dtype,
            dims,
            strides,
            offset_delta: 0,
            is_borrowed_read: false,
            host_only,
            placement: Placement::default(),
        });
    }
}

/// The concrete dimensions of every output of `inst`.
fn infer_fallback_output_dims(
    inst: &ExecInstruction,
    composed_inputs: &[Option<SlotLayout>],
) -> Option<Vec<ShapeVec>> {
    let mut concrete_shapes: Vec<&[usize]> = Vec::with_capacity(composed_inputs.len());
    for input in composed_inputs {
        concrete_shapes.push(input.as_ref()?.dims.as_slice());
    }
    if matches!(
        &inst.op,
        ExecOp::Divide | ExecOp::Remainder | ExecOp::Pow | ExecOp::Xlogy
    ) && concrete_shapes.len() == 2
        && concrete_shapes[0].is_empty()
    {
        return Some(vec![concrete_shapes[1].iter().copied().collect()]);
    }
    let std_op = exec_op_to_std_for_shape(&inst.op, composed_inputs)?;
    let const_shapes: Vec<Vec<DimExpr>> = concrete_shapes
        .iter()
        .map(|shape| shape.iter().copied().map(DimExpr::Const).collect())
        .collect();
    let const_refs: Vec<&[DimExpr]> = const_shapes.iter().map(Vec::as_slice).collect();
    let inferred = crate::shape_infer::infer_output_shapes(&std_op, &const_refs).ok()?;
    if inferred.len() != inst.output_slots.len() {
        return None;
    }
    inferred
        .iter()
        .map(|dims| {
            let dims = DimExpr::eval_all(dims, &concrete_shapes).ok()?;
            Some(dims.into_iter().collect())
        })
        .collect()
}

fn exec_op_to_std_for_shape(
    op: &ExecOp,
    composed_inputs: &[Option<SlotLayout>],
) -> Option<StdTensorOp> {
    let std_op = match op {
        ExecOp::Add => StdTensorOp::Add,
        ExecOp::Subtract => StdTensorOp::Sub,
        ExecOp::Multiply => StdTensorOp::Mul,
        ExecOp::Negate => StdTensorOp::Neg,
        ExecOp::Conj => StdTensorOp::Conj,
        ExecOp::Divide => StdTensorOp::Div,
        ExecOp::Remainder => StdTensorOp::Rem,
        ExecOp::Abs => StdTensorOp::Abs,
        ExecOp::Sign => StdTensorOp::Sign,
        ExecOp::Maximum => StdTensorOp::Maximum,
        ExecOp::Minimum => StdTensorOp::Minimum,
        ExecOp::Compare(dir) => StdTensorOp::Compare(dir.clone()),
        ExecOp::Select => StdTensorOp::Select,
        ExecOp::Clamp => StdTensorOp::Clamp,
        ExecOp::Exp => StdTensorOp::Exp,
        ExecOp::Log => StdTensorOp::Log,
        ExecOp::Sin => StdTensorOp::Sin,
        ExecOp::Cos => StdTensorOp::Cos,
        ExecOp::Tanh => StdTensorOp::Tanh,
        ExecOp::Sqrt => StdTensorOp::Sqrt,
        ExecOp::Rsqrt => StdTensorOp::Rsqrt,
        ExecOp::Pow => StdTensorOp::Pow,
        ExecOp::Expm1 => StdTensorOp::Expm1,
        ExecOp::Log1p => StdTensorOp::Log1p,
        ExecOp::Erf => StdTensorOp::Erf,
        ExecOp::Erfc => StdTensorOp::Erfc,
        ExecOp::Xlogy => StdTensorOp::Xlogy,
        ExecOp::Sigmoid => StdTensorOp::Sigmoid,
        ExecOp::Silu => StdTensorOp::Silu,
        ExecOp::Softplus => StdTensorOp::Softplus,
        ExecOp::Gelu => StdTensorOp::Gelu,
        ExecOp::GeluTanh => StdTensorOp::GeluTanh,
        ExecOp::Transpose { perm } => StdTensorOp::Transpose { perm: perm.clone() },
        ExecOp::Reshape { shape } => StdTensorOp::Reshape {
            to_shape: shape.clone(),
        },
        ExecOp::BroadcastInDim { shape, dims } => StdTensorOp::BroadcastInDim {
            shape: shape.clone(),
            dims: dims.clone(),
        },
        ExecOp::Convert { to } => StdTensorOp::Convert {
            from: composed_inputs.first()?.as_ref()?.dtype,
            to: *to,
        },
        ExecOp::Constant { dtype, bytes } => StdTensorOp::Constant {
            dtype: *dtype,
            bytes: bytes.clone(),
        },
        ExecOp::RngSplit { algorithm, shape } => StdTensorOp::RngSplit {
            algorithm: *algorithm,
            shape: shape.clone(),
        },
        ExecOp::RngFoldIn { algorithm } => StdTensorOp::RngFoldIn {
            algorithm: *algorithm,
        },
        ExecOp::RngUniform {
            algorithm,
            dtype,
            shape,
        } => StdTensorOp::RngUniform {
            algorithm: *algorithm,
            dtype: *dtype,
            shape: shape.clone(),
        },
        ExecOp::RngNormal {
            algorithm,
            dtype,
            shape,
        } => StdTensorOp::RngNormal {
            algorithm: *algorithm,
            dtype: *dtype,
            shape: shape.clone(),
        },
        ExecOp::RngInteger {
            algorithm,
            dtype,
            shape,
        } => StdTensorOp::RngInteger {
            algorithm: *algorithm,
            dtype: *dtype,
            shape: shape.clone(),
        },
        ExecOp::DotGeneral(config) | ExecOp::DotGeneralWithConj { config, .. } => {
            StdTensorOp::DotGeneral {
                config: config.clone(),
            }
        }
        ExecOp::ReduceSum { axes } => StdTensorOp::ReduceSum { axes: axes.clone() },
        ExecOp::ReduceSumSquares { axes } => StdTensorOp::ReduceSumSquares { axes: axes.clone() },
        ExecOp::ReduceProd { axes } => StdTensorOp::ReduceProd { axes: axes.clone() },
        ExecOp::ReduceMax { axes } => StdTensorOp::ReduceMax { axes: axes.clone() },
        ExecOp::ReduceMin { axes } => StdTensorOp::ReduceMin { axes: axes.clone() },
        ExecOp::Softmax { axis, log, masked } => StdTensorOp::Softmax {
            axis: *axis,
            log: *log,
            masked: *masked,
        },
        ExecOp::SoftmaxVjp { axis, log, masked } => StdTensorOp::SoftmaxVjp {
            axis: *axis,
            log: *log,
            masked: *masked,
        },
        ExecOp::NormRow {
            axis,
            eps,
            center,
            weight,
            bias,
        } => StdTensorOp::NormRow {
            axis: *axis,
            eps: *eps,
            center: *center,
            weight: *weight,
            bias: *bias,
        },
        ExecOp::NormRowVjpInput {
            axis,
            center,
            weight,
        } => StdTensorOp::NormRowVjpInput {
            axis: *axis,
            center: *center,
            weight: *weight,
        },
        ExecOp::NormRowVjpParams {
            axis,
            center,
            weight,
            bias,
        } => StdTensorOp::NormRowVjpParams {
            axis: *axis,
            center: *center,
            weight: *weight,
            bias: *bias,
        },
        ExecOp::ExtractDiag { axis_a, axis_b } => StdTensorOp::ExtractDiag {
            axis_a: *axis_a,
            axis_b: *axis_b,
        },
        ExecOp::EmbedDiag { axis_a, axis_b } => StdTensorOp::EmbedDiag {
            axis_a: *axis_a,
            axis_b: *axis_b,
        },
        ExecOp::Tril { k } => StdTensorOp::Tril { k: *k },
        ExecOp::Triu { k } => StdTensorOp::Triu { k: *k },
        ExecOp::Gather(config) => StdTensorOp::Gather(config.clone()),
        ExecOp::GatherDynamicSliceSizes {
            offset_dims,
            collapsed_slice_dims,
            start_index_map,
            index_vector_dim,
            slice_sizes,
        } => StdTensorOp::GatherDynamicSliceSizes {
            offset_dims: offset_dims.clone(),
            collapsed_slice_dims: collapsed_slice_dims.clone(),
            start_index_map: start_index_map.clone(),
            index_vector_dim: *index_vector_dim,
            slice_sizes: slice_sizes.clone(),
        },
        ExecOp::Scatter(config) => StdTensorOp::Scatter(config.clone()),
        ExecOp::Slice(config) => StdTensorOp::Slice(config.clone()),
        ExecOp::DynamicSlice { slice_sizes } => StdTensorOp::DynamicSlice {
            slice_sizes: slice_sizes.clone(),
        },
        ExecOp::DynamicUpdateSlice => StdTensorOp::DynamicUpdateSlice,
        ExecOp::Pad(config) => StdTensorOp::Pad(config.clone()),
        ExecOp::Concatenate { axis } => StdTensorOp::Concatenate {
            axis: *axis,
            input_count: composed_inputs.len(),
        },
        ExecOp::Reverse { axes } => StdTensorOp::Reverse { axes: axes.clone() },
        ExecOp::ShapeOf { axis } => StdTensorOp::ShapeOf { axis: *axis },
        ExecOp::PadToMatch { axis } => StdTensorOp::PadToMatch { axis: *axis },
        ExecOp::DynamicTruncate { .. } | ExecOp::Extension(_) => return None,
    };
    Some(std_op)
}

fn eval_inst_shape_exprs(
    exprs: &[DimExpr],
    composed_inputs: &[Option<SlotLayout>],
) -> Option<ShapeVec> {
    let mut shapes = Vec::with_capacity(composed_inputs.len());
    for input in composed_inputs {
        shapes.push(input.as_ref()?.dims.as_slice());
    }
    let dims = DimExpr::eval_all(exprs, &shapes).ok()?;
    Some(dims.into_iter().collect())
}

fn checked_compact_strides(shape: &[usize]) -> Option<StrideVec> {
    let empty = shape.contains(&0);
    let mut strides = StrideVec::with_capacity(shape.len());
    let mut stride = 1isize;
    for &dim in shape {
        strides.push(stride);
        let dim = isize::try_from(dim).ok();
        stride = match dim.and_then(|d| stride.checked_mul(d)) {
            Some(next) => next,
            None if empty => isize::MAX,
            None => return None,
        };
    }
    Some(strides)
}

fn checked_element_count(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
}

fn is_col_major_reshapeable(dims: &[usize], strides: &[isize]) -> bool {
    if dims.len() != strides.len() {
        return false;
    }
    if dims.contains(&0) {
        return true;
    }
    let mut expected = 1isize;
    for (&dim, &stride) in dims.iter().zip(strides.iter()) {
        if dim > 1 {
            if stride != expected {
                return false;
            }
            let Some(dim_i) = isize::try_from(dim).ok() else {
                return false;
            };
            let Some(next) = expected.checked_mul(dim_i) else {
                return false;
            };
            expected = next;
        }
    }
    true
}

fn apply_input_view_layout(layout: &SlotLayout, view: &InputView) -> Option<SlotLayout> {
    if matches!(layout.dtype, DType::External(_)) {
        return None;
    }
    match view {
        InputView::Transpose { perm } => {
            let rank = layout.dims.len();
            if perm.len() != rank {
                return None;
            }
            let mut seen = vec![false; rank];
            let mut dims = ShapeVec::with_capacity(rank);
            let mut strides = StrideVec::with_capacity(rank);
            for &axis in perm {
                if axis >= rank || seen[axis] {
                    return None;
                }
                seen[axis] = true;
                dims.push(layout.dims[axis]);
                strides.push(layout.strides[axis]);
            }
            Some(SlotLayout {
                dims,
                strides,
                ..layout.clone()
            })
        }
        InputView::Reshape { shape } => {
            let dims_vec = DimExpr::eval_all(shape, &[layout.dims.as_slice()]).ok()?;
            let new_dims: ShapeVec = dims_vec.into_iter().collect();
            if checked_element_count(&layout.dims)? != checked_element_count(&new_dims)? {
                return None;
            }
            if !is_col_major_reshapeable(&layout.dims, &layout.strides) {
                return None;
            }
            let new_strides = checked_compact_strides(&new_dims)?;
            Some(SlotLayout {
                dims: new_dims,
                strides: new_strides,
                ..layout.clone()
            })
        }
        InputView::BroadcastInDim { shape, dims } => {
            let dims_vec = DimExpr::eval_all(shape, &[layout.dims.as_slice()]).ok()?;
            let new_dims: ShapeVec = dims_vec.into_iter().collect();
            let src_rank = layout.dims.len();
            let dst_rank = new_dims.len();
            if dims.len() != src_rank {
                return None;
            }
            let mut seen = vec![false; dst_rank];
            let mut new_strides = StrideVec::new();
            new_strides.resize(dst_rank, 0isize);
            for (src_ax, &dst_ax) in dims.iter().enumerate() {
                if dst_ax >= dst_rank || seen[dst_ax] {
                    return None;
                }
                seen[dst_ax] = true;
                let src_dim = layout.dims[src_ax];
                let dst_dim = new_dims[dst_ax];
                if src_dim == dst_dim {
                    new_strides[dst_ax] = layout.strides[src_ax];
                } else if src_dim == 1 {
                    new_strides[dst_ax] = 0;
                } else {
                    return None;
                }
            }
            Some(SlotLayout {
                dims: new_dims,
                strides: new_strides,
                ..layout.clone()
            })
        }
        InputView::Slice(config) => {
            let rank = layout.dims.len();
            if config.starts.len() != rank
                || config.limits.len() != rank
                || config.strides.len() != rank
            {
                return None;
            }
            let mut new_dims = ShapeVec::with_capacity(rank);
            let mut new_strides = StrideVec::with_capacity(rank);
            let mut offset_delta = layout.offset_delta;
            for axis in 0..rank {
                let start = config.starts[axis];
                let limit = config.limits[axis];
                let step = config.strides[axis];
                let dim = layout.dims[axis];
                if step == 0 || start > limit || limit > dim {
                    return None;
                }
                let start_i = isize::try_from(start).ok()?;
                let step_i = isize::try_from(step).ok()?;
                let new_dim = if start == limit {
                    0
                } else {
                    (limit - start).div_ceil(step)
                };
                let new_stride = layout.strides[axis].checked_mul(step_i)?;
                let delta = layout.strides[axis].checked_mul(start_i)?;
                offset_delta = offset_delta.checked_add(delta)?;
                new_dims.push(new_dim);
                new_strides.push(new_stride);
            }
            Some(SlotLayout {
                dims: new_dims,
                strides: new_strides,
                offset_delta,
                ..layout.clone()
            })
        }
    }
}

#[cfg(test)]
mod tests;
