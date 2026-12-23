use crate::error::{Error, Result};
use tenferro_core_ops::PrimitiveOpKind;
use tenferro_tensor::{
    ActivationOp, Engine, GatherConfig, PadConfig, SliceConfig, Tensor, TensorBackendOps,
    TensorDeviceTransfer, TensorRead,
};

use super::{
    collect_tensor_reads, constant_tensor, get_read, resolve_tensor_shape_exprs, ExecInstruction,
    ExecOp, ExecSlot, InputView,
};
use crate::scalar_semantics::dynamic_truncate_size;

/// Executor of a primitive with one output.
type BackendDispatchFn =
    for<'a> fn(&mut dyn Engine, &mut [Option<ExecSlot<'_>>], &ExecInstruction) -> Result<Tensor>;

pub(super) trait HostExecution: TensorBackendOps + TensorDeviceTransfer {}

impl<T> HostExecution for T where T: TensorBackendOps + TensorDeviceTransfer + ?Sized {}

type HostDispatchFn<B> = fn(&mut B, &mut [Option<ExecSlot<'_>>], &ExecInstruction) -> Result<()>;

macro_rules! count_keys {
    ($key:ident) => {
        ()
    };
}

macro_rules! define_backend_dispatch {
    ($( $key:path => $execute:ident, )*) => {
        pub(super) static BACKEND_DISPATCH_TABLE: &[BackendDispatchEntry] = &[
            $(
                BackendDispatchEntry {
                    key: $key,
                    execute: $execute,
                },
            )*
        ];
    };
}

macro_rules! define_ffi_dispatch {
    ($( $key:ident => $pattern:pat, )*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(super) enum FfiDispatchKey {
            $( $key, )*
        }

        impl FfiDispatchKey {
            #[cfg(test)]
            pub(super) const COUNT: usize = <[()]>::len(&[$(count_keys!($key)),*]);

            pub(super) fn for_op(op: &ExecOp) -> Option<Self> {
                match op {
                    $( $pattern => Some(Self::$key), )*
                    _ => None,
                }
            }
        }
    };
}

macro_rules! define_host_dispatch {
    ($( $key:ident => $pattern:pat => $execute:ident, )*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(super) enum HostDispatchKey {
            $( $key, )*
        }

        impl HostDispatchKey {
            #[cfg(test)]
            pub(super) const COUNT: usize = <[()]>::len(&[$(count_keys!($key)),*]);
            const COUNT_FOR_TABLE: usize = <[()]>::len(&[$(count_keys!($key)),*]);

            pub(super) fn for_op(op: &ExecOp) -> Option<Self> {
                match op {
                    $( $pattern => Some(Self::$key), )*
                    _ => None,
                }
            }
        }

        fn host_dispatch_table<B: HostExecution + ?Sized>() -> [HostDispatchEntry<B>; HostDispatchKey::COUNT_FOR_TABLE] {
            [
                $(
                    HostDispatchEntry {
                        key: HostDispatchKey::$key,
                        execute: $execute::<B>,
                    },
                )*
            ]
        }
    };
}

pub(super) struct BackendDispatchEntry {
    pub(super) key: PrimitiveOpKind,
    execute: BackendDispatchFn,
}

pub(super) struct HostDispatchEntry<B: HostExecution + ?Sized> {
    pub(super) key: HostDispatchKey,
    execute: HostDispatchFn<B>,
}

impl<B: HostExecution + ?Sized> Copy for HostDispatchEntry<B> {}

impl<B: HostExecution + ?Sized> Clone for HostDispatchEntry<B> {
    fn clone(&self) -> Self {
        *self
    }
}

define_backend_dispatch! {
    PrimitiveOpKind::Transpose => execute_transpose,
    PrimitiveOpKind::Reshape => execute_reshape,
    PrimitiveOpKind::BroadcastInDim => execute_broadcast_in_dim,
    PrimitiveOpKind::Convert => execute_convert,
    PrimitiveOpKind::ReduceSum => execute_reduce_sum,
    PrimitiveOpKind::ReduceSumSquares => execute_reduce_sum_squares,
    PrimitiveOpKind::ExtractDiag => execute_extract_diag,
    PrimitiveOpKind::EmbedDiag => execute_embed_diag,
    PrimitiveOpKind::Tril => execute_tril,
    PrimitiveOpKind::Triu => execute_triu,
    PrimitiveOpKind::Add => execute_add,
    PrimitiveOpKind::Sub => execute_subtract,
    PrimitiveOpKind::Mul => execute_multiply,
    PrimitiveOpKind::Neg => execute_negate,
    PrimitiveOpKind::Conj => execute_conj,
    PrimitiveOpKind::Div => execute_divide,
    PrimitiveOpKind::Rem => execute_remainder,
    PrimitiveOpKind::Abs => execute_abs,
    PrimitiveOpKind::Sign => execute_sign,
    PrimitiveOpKind::Maximum => execute_maximum,
    PrimitiveOpKind::Minimum => execute_minimum,
    PrimitiveOpKind::Compare => execute_compare,
    PrimitiveOpKind::Select => execute_select,
    PrimitiveOpKind::Clamp => execute_clamp,
    PrimitiveOpKind::Exp => execute_exp,
    PrimitiveOpKind::Log => execute_log,
    PrimitiveOpKind::Sin => execute_sin,
    PrimitiveOpKind::Cos => execute_cos,
    PrimitiveOpKind::Tanh => execute_tanh,
    PrimitiveOpKind::Sqrt => execute_sqrt,
    PrimitiveOpKind::Rsqrt => execute_rsqrt,
    PrimitiveOpKind::Pow => execute_pow,
    PrimitiveOpKind::Expm1 => execute_expm1,
    PrimitiveOpKind::Log1p => execute_log1p,
    PrimitiveOpKind::Erf => execute_erf,
    PrimitiveOpKind::Erfc => execute_erfc,
    PrimitiveOpKind::Xlogy => execute_xlogy,
    PrimitiveOpKind::Sigmoid => execute_sigmoid,
    PrimitiveOpKind::Silu => execute_silu,
    PrimitiveOpKind::Softplus => execute_softplus,
    PrimitiveOpKind::Gelu => execute_gelu,
    PrimitiveOpKind::GeluTanh => execute_gelu_tanh,
    PrimitiveOpKind::Gather => execute_gather,
    PrimitiveOpKind::GatherDynamicSliceSizes => execute_gather_dynamic_slice_sizes,
    PrimitiveOpKind::Scatter => execute_scatter,
    PrimitiveOpKind::Slice => execute_slice,
    PrimitiveOpKind::DynamicSlice => execute_dynamic_slice,
    PrimitiveOpKind::DynamicUpdateSlice => execute_dynamic_update_slice,
    PrimitiveOpKind::Pad => execute_pad,
    PrimitiveOpKind::Concatenate => execute_concatenate,
    PrimitiveOpKind::Reverse => execute_reverse,
    PrimitiveOpKind::ReduceProd => execute_reduce_prod,
    PrimitiveOpKind::ReduceMax => execute_reduce_max,
    PrimitiveOpKind::ReduceMin => execute_reduce_min,
    PrimitiveOpKind::Softmax => execute_softmax,
    PrimitiveOpKind::SoftmaxVjp => execute_softmax_vjp,
    PrimitiveOpKind::NormRowVjpInput => execute_norm_row_vjp_input,
    PrimitiveOpKind::RngSplit => execute_rng_split,
    PrimitiveOpKind::RngFoldIn => execute_rng_fold_in,
    PrimitiveOpKind::RngUniform => execute_rng_uniform,
    PrimitiveOpKind::RngNormal => execute_rng_normal,
    PrimitiveOpKind::RngInteger => execute_rng_integer,
}

define_ffi_dispatch! {
    DotGeneral => ExecOp::DotGeneral(_),
    DotGeneralWithConj => ExecOp::DotGeneralWithConj { .. },
    Extension => ExecOp::Extension(_),
}

define_host_dispatch! {
    ShapeOf => ExecOp::ShapeOf { .. } => execute_shape_of_host,
    DynamicTruncate => ExecOp::DynamicTruncate { .. } => execute_dynamic_truncate_host,
    PadToMatch => ExecOp::PadToMatch { .. } => execute_pad_to_match_host,
    Constant => ExecOp::Constant { .. } => execute_constant_host,
}

pub(super) fn backend_dispatch_entry(op: &ExecOp) -> Option<&'static BackendDispatchEntry> {
    let key = op.primitive_kind()?;
    // INVARIANT: this macro-generated table is fixed at compile time and has
    // one entry per core primitive family, so the scan is constant-bounded.
    BACKEND_DISPATCH_TABLE.iter().find(|entry| entry.key == key)
}

/// Run a primitive with several outputs, in the order of its output slots, or
/// return `None` for every other operation.
pub(super) fn execute_multi_output_dispatch(
    exec: &mut dyn Engine,
    slots: &[Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Option<Vec<Tensor>>> {
    match &inst.op {
        ExecOp::NormRow {
            axis,
            eps,
            center,
            weight,
            bias,
        } => {
            let reads = collect_tensor_reads(slots, inst)?;
            let node = crate::composite::NormRowNode::new(*axis, *center, *weight, *bias);
            Ok(Some(node.forward(exec, &reads, *eps)?))
        }
        ExecOp::NormRowVjpParams {
            axis,
            center,
            weight,
            bias,
        } => {
            let reads = collect_tensor_reads(slots, inst)?;
            let node = crate::composite::NormRowNode::new(*axis, *center, *weight, *bias);
            Ok(Some(node.vjp_params(exec, &reads)?))
        }
        _ => Ok(None),
    }
}

/// Whether [`execute_multi_output_dispatch`] runs `op`.
pub(super) fn is_multi_output_backend_op(op: &ExecOp) -> bool {
    matches!(op, ExecOp::NormRow { .. } | ExecOp::NormRowVjpParams { .. })
}

pub(super) fn is_host_op(op: &ExecOp) -> bool {
    HostDispatchKey::for_op(op).is_some()
}

/// Whether the executor of `op` reads input `input_index` as a `TensorRead`,
/// so a metadata-only producer can be folded onto that input (#2226).
///
/// Every backend entry reads its inputs through `get_read`, including `Convert`
/// since its read hook (#2223); the FFI entries (`dot_general_read_cached`,
/// extension executors), `ShapeOf`, `DynamicTruncate` and `PadToMatch` take
/// reads; `Constant` has no inputs.
pub(super) fn reads_input_view(op: &ExecOp, input_index: usize) -> bool {
    let _ = input_index;
    if backend_dispatch_entry(op).is_some() || is_multi_output_backend_op(op) {
        return true;
    }
    match FfiDispatchKey::for_op(op) {
        Some(FfiDispatchKey::DotGeneral | FfiDispatchKey::DotGeneralWithConj) => {
            return input_index < 2;
        }
        Some(FfiDispatchKey::Extension) => return true,
        None => {}
    }
    matches!(
        HostDispatchKey::for_op(op),
        Some(
            HostDispatchKey::ShapeOf
                | HostDispatchKey::DynamicTruncate
                | HostDispatchKey::PadToMatch
        )
    )
}

pub(super) fn is_ffi_op(op: &ExecOp) -> bool {
    FfiDispatchKey::for_op(op).is_some()
}

pub(super) fn is_exec_session_ffi_op(op: &ExecOp) -> bool {
    matches!(
        FfiDispatchKey::for_op(op),
        Some(FfiDispatchKey::DotGeneral | FfiDispatchKey::DotGeneralWithConj)
    )
}

pub(super) fn host_dispatch_entry<B: HostExecution + ?Sized>(
    op: &ExecOp,
) -> Option<HostDispatchEntry<B>> {
    let key = HostDispatchKey::for_op(op)?;
    // INVARIANT: the host dispatch table is macro-generated and fixed at
    // compile time, so this lookup is constant-bounded.
    host_dispatch_table::<B>()
        .into_iter()
        .find(|entry| entry.key == key)
}

/// Return a metadata-only view of a borrowed input for a structural operation,
/// or `None` when the operation must materialize through the engine.
///
/// A view is derivable only from an `ExecSlot::Read`: an owned intermediate
/// lives in the slot table, so a borrow of it could not carry the run's input
/// lifetime. Computed intermediates therefore keep the materializing path,
/// unless the fold pass removed the instruction altogether (`input_views`).
pub(super) fn view_backend_op<'input>(
    slots: &[Option<ExecSlot<'input>>],
    inst: &ExecInstruction,
) -> Option<ExecSlot<'input>> {
    if inst.input_slots.len() != 1 || inst.output_slots.len() != 1 {
        return None;
    }
    let view = InputView::from_op(&inst.op)?;
    let read = match slots.get(inst.input_slots[0])?.as_ref()? {
        ExecSlot::Read(read) => read.clone(),
        ExecSlot::Owned(_) => return None,
    };
    // The instruction's own folded views come first, then its transform; a
    // layout the view form cannot express (a reshape of a strided view) falls
    // back to the materializing entry.
    let mut read = read;
    for (_, folded) in &inst.input_views {
        read = folded.apply(read).ok()?;
    }
    view.apply(read).ok().map(ExecSlot::Read)
}

pub(super) fn execute_backend_dispatch(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let Some(entry) = backend_dispatch_entry(&inst.op) else {
        return Err(Error::Internal(format!(
            "host or FFI op reached backend executor: {:?}",
            inst.op
        )));
    };
    (entry.execute)(exec, slots, inst)
}

pub(super) fn execute_host_dispatch<B: HostExecution + ?Sized>(
    backend: &mut B,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<()> {
    let Some(entry) = host_dispatch_entry::<B>(&inst.op) else {
        return Err(Error::Internal(format!(
            "non-host op reached host executor: {:?}",
            inst.op
        )));
    };
    (entry.execute)(backend, slots, inst)
}

fn dispatch_mismatch(expected: PrimitiveOpKind, op: &ExecOp) -> Error {
    Error::Internal(format!(
        "backend dispatch table key {expected:?} called with mismatched op: {op:?}"
    ))
}

fn host_dispatch_mismatch(expected: HostDispatchKey, op: &ExecOp) -> Error {
    Error::Internal(format!(
        "host dispatch table key {expected:?} called with mismatched op: {op:?}"
    ))
}

fn execute_shape_of_host<B: HostExecution + ?Sized>(
    backend: &mut B,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<()> {
    let ExecOp::ShapeOf { axis } = &inst.op else {
        return Err(host_dispatch_mismatch(HostDispatchKey::ShapeOf, &inst.op));
    };
    let input = get_read(slots, inst, 0)?;
    if *axis >= input.shape().len() {
        return Err(Error::invalid_argument(
            "shape_of",
            crate::ErrorPhase::Execution,
            "axis",
            format!(
                "axis {axis} is out of bounds for rank {}",
                input.shape().len()
            ),
        ));
    }
    let host = Tensor::from_typed::<f64>(tenferro_tensor::TypedTensor::from_vec_col_major(
        vec![],
        vec![input.shape()[*axis] as f64],
    )?);
    slots[inst.output_slots[0]] = Some(ExecSlot::Owned(
        backend.upload_host_tensor(TensorRead::from_tensor(&host))?,
    ));
    Ok(())
}

fn execute_dynamic_truncate_host<B: HostExecution + ?Sized>(
    backend: &mut B,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<()> {
    let ExecOp::DynamicTruncate { axis } = &inst.op else {
        return Err(host_dispatch_mismatch(
            HostDispatchKey::DynamicTruncate,
            &inst.op,
        ));
    };
    let input = get_read(slots, inst, 0)?;
    if *axis >= input.shape().len() {
        return Err(Error::invalid_argument(
            "dynamic_truncate",
            crate::ErrorPhase::Execution,
            "axis",
            format!(
                "axis {axis} is out of bounds for rank {}",
                input.shape().len()
            ),
        ));
    }
    // The size is a value the dispatch reads, not an operand: only this
    // download materializes it.
    let size_tensor = backend.download_to_host(get_read(slots, inst, 1)?)?;
    let axis_extent = input.shape()[*axis];
    let size = dynamic_truncate_size(&size_tensor, axis_extent)?;
    let rank = input.shape().len();
    let mut limits = input.shape().to_vec();
    limits[*axis] = size;
    let config = SliceConfig {
        starts: vec![0; rank],
        limits,
        strides: vec![1; rank],
    };
    slots[inst.output_slots[0]] = Some(ExecSlot::Owned(backend.slice_read(input, &config)?));
    Ok(())
}

fn execute_pad_to_match_host<B: HostExecution + ?Sized>(
    backend: &mut B,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<()> {
    let ExecOp::PadToMatch { axis } = &inst.op else {
        return Err(host_dispatch_mismatch(
            HostDispatchKey::PadToMatch,
            &inst.op,
        ));
    };
    // The reference is needed only for its shape, so it stays a read.
    let input = get_read(slots, inst, 0)?;
    let reference = get_read(slots, inst, 1)?;
    if *axis >= input.shape().len() {
        return Err(Error::invalid_argument(
            "pad_to_match",
            crate::ErrorPhase::Execution,
            "axis",
            format!(
                "axis {axis} is out of bounds for rank {}",
                input.shape().len()
            ),
        ));
    }
    let target_size = reference.shape()[*axis];
    let current_size = input.shape()[*axis];
    let output = if current_size >= target_size {
        // The result must be a fresh owned tensor, which is the only
        // materialization this branch needs.
        backend.to_contiguous_read(input)?
    } else {
        let rank = input.shape().len();
        let mut high = vec![0i64; rank];
        high[*axis] = (target_size - current_size) as i64;
        let config = PadConfig {
            edge_padding_low: vec![0i64; rank],
            edge_padding_high: high,
            interior_padding: vec![0i64; rank],
        };
        backend.pad_read(input, &config)?
    };
    slots[inst.output_slots[0]] = Some(ExecSlot::Owned(output));
    Ok(())
}

fn execute_constant_host<B: HostExecution + ?Sized>(
    backend: &mut B,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<()> {
    let ExecOp::Constant { dtype, bytes } = &inst.op else {
        return Err(host_dispatch_mismatch(HostDispatchKey::Constant, &inst.op));
    };
    let host = constant_tensor(*dtype, bytes)?;
    slots[inst.output_slots[0]] = Some(ExecSlot::Owned(
        backend.upload_host_tensor(TensorRead::from_tensor(&host))?,
    ));
    Ok(())
}

fn execute_transpose(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Transpose { perm } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Transpose, &inst.op));
    };
    Ok(exec.transpose_read(get_read(slots, inst, 0)?, perm)?)
}

fn execute_reshape(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Reshape { shape } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Reshape, &inst.op));
    };
    let shape = resolve_tensor_shape_exprs(slots, inst, shape)?;
    // #2790: an owned tensor is compact, so when this instruction is the slot's
    // last use (and nothing views or re-reads it) the reshape is a relabel of the
    // buffer that moves out of the slot instead of a copy.
    if let Some(&source) = inst.input_slots.first()
        && inst.last_use.first() == Some(&true)
        && inst.input_views.iter().all(|(input, _)| *input != 0)
        && inst
            .input_slots
            .iter()
            .filter(|&&slot| slot == source)
            .count()
            == 1
        && let Some(cell) = slots.get_mut(source)
        && matches!(cell, Some(ExecSlot::Owned(_)))
        && let Some(ExecSlot::Owned(tensor)) = cell
    {
        // A descriptor that is not the whole compact root (a strided or offset
        // sub-view) or a count mismatch leaves the tensor in place and falls
        // through to the copy, which reports the error it always reported. The
        // owned form covers host and group-backed (device) storage alike, so a
        // device reshape is a relabel too.
        if tensor.try_reshape_in_place(&shape)
            && let Some(ExecSlot::Owned(reshaped)) = cell.take()
        {
            return Ok(reshaped);
        }
    }
    Ok(exec.reshape_read(get_read(slots, inst, 0)?, &shape)?)
}

fn execute_broadcast_in_dim(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::BroadcastInDim { shape, dims } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::BroadcastInDim, &inst.op));
    };
    let shape = resolve_tensor_shape_exprs(slots, inst, shape)?;
    Ok(exec.broadcast_in_dim_read(get_read(slots, inst, 0)?, &shape, dims)?)
}

fn execute_convert(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Convert { to } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Convert, &inst.op));
    };
    // The read hook consumes the operand where it lies, so a view folds into Convert
    // without a staging copy (#2223).
    Ok(exec.cast_read(get_read(slots, inst, 0)?, *to)?)
}

fn execute_reduce_sum(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::ReduceSum { axes } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::ReduceSum, &inst.op));
    };
    Ok(exec.reduce_sum_read(get_read(slots, inst, 0)?, axes)?)
}

fn execute_reduce_sum_squares(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::ReduceSumSquares { axes } = &inst.op else {
        return Err(dispatch_mismatch(
            PrimitiveOpKind::ReduceSumSquares,
            &inst.op,
        ));
    };
    Ok(exec.reduce_sum_squares_read(get_read(slots, inst, 0)?, axes)?)
}

fn execute_extract_diag(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::ExtractDiag { axis_a, axis_b } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::ExtractDiag, &inst.op));
    };
    Ok(exec.extract_diagonal_read(get_read(slots, inst, 0)?, *axis_a, *axis_b)?)
}

fn execute_embed_diag(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::EmbedDiag { axis_a, axis_b } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::EmbedDiag, &inst.op));
    };
    Ok(exec.embed_diagonal_read(get_read(slots, inst, 0)?, *axis_a, *axis_b)?)
}

fn execute_tril(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Tril { k } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Tril, &inst.op));
    };
    Ok(exec.tril_read(get_read(slots, inst, 0)?, *k)?)
}

fn execute_triu(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Triu { k } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Triu, &inst.op));
    };
    Ok(exec.triu_read(get_read(slots, inst, 0)?, *k)?)
}

fn execute_add(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.add_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_subtract(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.sub_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_multiply(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.mul_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_negate(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.neg_read(get_read(slots, inst, 0)?)?)
}

fn execute_conj(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.conj_read(get_read(slots, inst, 0)?)?)
}

fn execute_divide(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.div_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_remainder(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.rem_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_abs(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.abs_read(get_read(slots, inst, 0)?)?)
}

fn execute_sign(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.sign_read(get_read(slots, inst, 0)?)?)
}

fn execute_maximum(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.maximum_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_minimum(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.minimum_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_compare(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Compare(dir) = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Compare, &inst.op));
    };
    Ok(exec.compare_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?, dir)?)
}

fn execute_select(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.select_read(
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        get_read(slots, inst, 2)?,
    )?)
}

fn execute_clamp(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.clamp_read(
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        get_read(slots, inst, 2)?,
    )?)
}

fn execute_exp(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.exp_read(get_read(slots, inst, 0)?)?)
}

fn execute_log(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.log_read(get_read(slots, inst, 0)?)?)
}

fn execute_sin(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.sin_read(get_read(slots, inst, 0)?)?)
}

fn execute_cos(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.cos_read(get_read(slots, inst, 0)?)?)
}

fn execute_tanh(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.tanh_read(get_read(slots, inst, 0)?)?)
}

fn execute_sqrt(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.sqrt_read(get_read(slots, inst, 0)?)?)
}

fn execute_rsqrt(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.rsqrt_read(get_read(slots, inst, 0)?)?)
}

fn execute_pow(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.pow_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_expm1(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.expm1_read(get_read(slots, inst, 0)?)?)
}

fn execute_log1p(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.log1p_read(get_read(slots, inst, 0)?)?)
}

fn execute_erf(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.erf_read(get_read(slots, inst, 0)?)?)
}

fn execute_erfc(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.erfc_read(get_read(slots, inst, 0)?)?)
}

fn execute_sigmoid(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.activation_read(ActivationOp::Sigmoid, get_read(slots, inst, 0)?)?)
}

fn execute_silu(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.activation_read(ActivationOp::Silu, get_read(slots, inst, 0)?)?)
}

fn execute_softplus(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.activation_read(ActivationOp::Softplus, get_read(slots, inst, 0)?)?)
}

fn execute_gelu(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.activation_read(ActivationOp::Gelu, get_read(slots, inst, 0)?)?)
}

fn execute_gelu_tanh(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.activation_read(ActivationOp::GeluTanh, get_read(slots, inst, 0)?)?)
}

fn execute_xlogy(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.xlogy_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?)?)
}

fn execute_gather(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Gather(config) = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Gather, &inst.op));
    };
    Ok(exec.gather_read(get_read(slots, inst, 0)?, get_read(slots, inst, 1)?, config)?)
}

fn execute_gather_dynamic_slice_sizes(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::GatherDynamicSliceSizes {
        offset_dims,
        collapsed_slice_dims,
        start_index_map,
        index_vector_dim,
        slice_sizes,
    } = &inst.op
    else {
        return Err(dispatch_mismatch(
            PrimitiveOpKind::GatherDynamicSliceSizes,
            &inst.op,
        ));
    };
    let slice_sizes = resolve_tensor_shape_exprs(slots, inst, slice_sizes)?;
    let config = GatherConfig {
        offset_dims: offset_dims.clone(),
        collapsed_slice_dims: collapsed_slice_dims.clone(),
        start_index_map: start_index_map.clone(),
        index_vector_dim: *index_vector_dim,
        slice_sizes,
    };
    Ok(exec.gather_read(
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        &config,
    )?)
}

fn execute_scatter(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Scatter(config) = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Scatter, &inst.op));
    };
    Ok(exec.scatter_read(
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        get_read(slots, inst, 2)?,
        config,
    )?)
}

fn execute_slice(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Slice(config) = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Slice, &inst.op));
    };
    Ok(exec.slice_read(get_read(slots, inst, 0)?, config)?)
}

fn execute_dynamic_slice(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::DynamicSlice { slice_sizes } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::DynamicSlice, &inst.op));
    };
    Ok(exec.dynamic_slice_read(
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        slice_sizes,
    )?)
}

fn execute_dynamic_update_slice(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    Ok(exec.dynamic_update_slice_read(
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        get_read(slots, inst, 2)?,
    )?)
}

fn execute_pad(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Pad(config) = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Pad, &inst.op));
    };
    Ok(exec.pad_read(get_read(slots, inst, 0)?, config)?)
}

fn execute_concatenate(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Concatenate { axis } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Concatenate, &inst.op));
    };
    let inputs = collect_tensor_reads(slots, inst)?;
    Ok(exec.concatenate_read(&inputs, *axis)?)
}

fn execute_reverse(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Reverse { axes } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Reverse, &inst.op));
    };
    Ok(exec.reverse_read(get_read(slots, inst, 0)?, axes)?)
}

fn execute_reduce_prod(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::ReduceProd { axes } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::ReduceProd, &inst.op));
    };
    Ok(exec.reduce_prod_read(get_read(slots, inst, 0)?, axes)?)
}

fn execute_reduce_max(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::ReduceMax { axes } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::ReduceMax, &inst.op));
    };
    Ok(exec.reduce_max_read(get_read(slots, inst, 0)?, axes)?)
}

fn execute_softmax(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::Softmax { axis, log, masked } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::Softmax, &inst.op));
    };
    let mask = masked.then(|| get_read(slots, inst, 1)).transpose()?;
    Ok(crate::composite::softmax_row_read(
        exec,
        get_read(slots, inst, 0)?,
        mask,
        *axis,
        *log,
    )?)
}

fn execute_softmax_vjp(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::SoftmaxVjp { axis, log, masked } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::SoftmaxVjp, &inst.op));
    };
    let mask = masked.then(|| get_read(slots, inst, 2)).transpose()?;
    Ok(crate::composite::softmax_row_vjp_read(
        exec,
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        mask,
        *axis,
        *log,
    )?)
}

fn execute_norm_row_vjp_input(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::NormRowVjpInput {
        axis,
        center,
        weight,
    } = &inst.op
    else {
        return Err(dispatch_mismatch(
            PrimitiveOpKind::NormRowVjpInput,
            &inst.op,
        ));
    };
    let reads = collect_tensor_reads(slots, inst)?;
    let node = crate::composite::NormRowNode::new(*axis, *center, *weight, false);
    Ok(node.vjp_input(exec, &reads)?)
}

fn execute_reduce_min(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::ReduceMin { axes } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::ReduceMin, &inst.op));
    };
    Ok(exec.reduce_min_read(get_read(slots, inst, 0)?, axes)?)
}

fn execute_rng_split(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::RngSplit { algorithm, shape } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::RngSplit, &inst.op));
    };
    let shape = resolve_tensor_shape_exprs(slots, inst, shape)?;
    Ok(exec.rng_split_read(get_read(slots, inst, 0)?, *algorithm, &shape)?)
}

fn execute_rng_fold_in(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::RngFoldIn { algorithm } = &inst.op else {
        return Err(dispatch_mismatch(PrimitiveOpKind::RngFoldIn, &inst.op));
    };
    Ok(exec.rng_fold_in_read(
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        *algorithm,
    )?)
}

fn execute_rng_uniform(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::RngUniform {
        algorithm,
        dtype,
        shape,
    } = &inst.op
    else {
        return Err(dispatch_mismatch(PrimitiveOpKind::RngUniform, &inst.op));
    };
    let shape = resolve_tensor_shape_exprs(slots, inst, shape)?;
    Ok(exec.rng_uniform_read(get_read(slots, inst, 0)?, *algorithm, *dtype, &shape)?)
}

fn execute_rng_normal(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::RngNormal {
        algorithm,
        dtype,
        shape,
    } = &inst.op
    else {
        return Err(dispatch_mismatch(PrimitiveOpKind::RngNormal, &inst.op));
    };
    let shape = resolve_tensor_shape_exprs(slots, inst, shape)?;
    Ok(exec.rng_normal_read(get_read(slots, inst, 0)?, *algorithm, *dtype, &shape)?)
}

fn execute_rng_integer(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'_>>],
    inst: &ExecInstruction,
) -> Result<Tensor> {
    let ExecOp::RngInteger {
        algorithm,
        dtype,
        shape,
    } = &inst.op
    else {
        return Err(dispatch_mismatch(PrimitiveOpKind::RngInteger, &inst.op));
    };
    let shape = resolve_tensor_shape_exprs(slots, inst, shape)?;
    Ok(exec.rng_integer_read(
        get_read(slots, inst, 0)?,
        get_read(slots, inst, 1)?,
        get_read(slots, inst, 2)?,
        *algorithm,
        *dtype,
        &shape,
    )?)
}
