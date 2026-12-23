//! Retained-byte accounting for the execution IR.

use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::ShapeExtent;
use tenferro_tensor::{DotGeneralConfig, GatherConfig, PadConfig, ScatterConfig, SliceConfig};

use super::{ExecInstruction, ExecOp, ExecProgram};

pub(crate) fn exec_program_retained_bytes(program: &ExecProgram) -> Option<usize> {
    checked_sum([
        size_of::<ExecProgram>(),
        program
            .instructions
            .len()
            .checked_mul(size_of::<ExecInstruction>())?,
        checked_sum_options(
            program
                .instructions
                .iter()
                .map(exec_instruction_retained_bytes),
        )?,
        program.input_slots.len().checked_mul(size_of::<usize>())?,
        program.output_slots.len().checked_mul(size_of::<usize>())?,
        program
            .shape_guards
            .len()
            .checked_mul(size_of::<crate::ShapeGuard>())?,
        checked_sum_options(
            program
                .shape_guards
                .iter()
                .map(crate::ShapeGuard::logical_retained_bytes),
        )?,
    ])
}

pub(crate) fn exec_instruction_retained_bytes(instruction: &ExecInstruction) -> Option<usize> {
    let input_views = instruction
        .input_views
        .iter()
        .try_fold(0usize, |total, (_, view)| {
            total.checked_add(input_view_retained_bytes(view)?)
        })?
        .checked_add(
            instruction
                .input_views
                .capacity()
                .checked_mul(size_of::<(usize, crate::exec::InputView)>())?,
        )?;
    checked_sum([
        exec_op_retained_bytes(&instruction.op)?,
        instruction
            .input_slots
            .len()
            .checked_mul(size_of::<usize>())?,
        instruction
            .output_slots
            .len()
            .checked_mul(size_of::<usize>())?,
        tinyvec_outer_bytes::<Vec<DimExpr>>(
            instruction.output_shapes.is_heap(),
            instruction.output_shapes.len(),
        )?,
        checked_sum_options(
            instruction
                .output_shapes
                .iter()
                .map(|shape| dim_expr_vec_bytes(shape)),
        )?,
        tinyvec_outer_bytes::<Vec<ShapeExtent<DimExpr>>>(
            instruction.output_extents.is_heap(),
            instruction.output_extents.len(),
        )?,
        checked_sum_options(
            instruction
                .output_extents
                .iter()
                .map(|shape| shape_extent_vec_bytes(shape)),
        )?,
        instruction.last_use.len().checked_mul(size_of::<bool>())?,
        input_views,
    ])
}

fn input_view_retained_bytes(view: &crate::exec::InputView) -> Option<usize> {
    use crate::exec::InputView;
    match view {
        InputView::Transpose { perm } => perm.len().checked_mul(size_of::<usize>()),
        InputView::Reshape { shape } => dim_expr_vec_bytes(shape),
        InputView::BroadcastInDim { shape, dims } => {
            dim_expr_vec_bytes(shape)?.checked_add(dims.len().checked_mul(size_of::<usize>())?)
        }
        InputView::Slice(config) => slice_config_retained_bytes(config),
    }
}

fn exec_op_retained_bytes(op: &ExecOp) -> Option<usize> {
    match op {
        ExecOp::Transpose { perm } => vec_bytes::<usize>(perm.len()),
        ExecOp::Reshape { shape } => dim_expr_vec_bytes(shape),
        ExecOp::BroadcastInDim { shape, dims } => {
            checked_sum([dim_expr_vec_bytes(shape)?, vec_bytes::<usize>(dims.len())?])
        }
        ExecOp::Constant { bytes, .. } => vec_bytes::<u8>(bytes.len()),
        ExecOp::RngSplit { shape, .. }
        | ExecOp::RngUniform { shape, .. }
        | ExecOp::RngNormal { shape, .. }
        | ExecOp::RngInteger { shape, .. } => dim_expr_vec_bytes(shape),
        ExecOp::RngFoldIn { .. } => Some(0),
        ExecOp::DotGeneral(config) | ExecOp::DotGeneralWithConj { config, .. } => {
            dot_general_config_retained_bytes(config)
        }
        ExecOp::ReduceSum { axes }
        | ExecOp::ReduceSumSquares { axes }
        | ExecOp::Reverse { axes }
        | ExecOp::ReduceProd { axes }
        | ExecOp::ReduceMax { axes }
        | ExecOp::ReduceMin { axes } => vec_bytes::<usize>(axes.len()),
        ExecOp::Gather(config) => gather_config_retained_bytes(config),
        ExecOp::GatherDynamicSliceSizes {
            offset_dims,
            collapsed_slice_dims,
            start_index_map,
            slice_sizes,
            ..
        } => checked_sum([
            vec_bytes::<usize>(offset_dims.len())?,
            vec_bytes::<usize>(collapsed_slice_dims.len())?,
            vec_bytes::<usize>(start_index_map.len())?,
            dim_expr_vec_bytes(slice_sizes)?,
        ]),
        ExecOp::Scatter(config) => scatter_config_retained_bytes(config),
        ExecOp::Slice(config) => slice_config_retained_bytes(config),
        ExecOp::DynamicSlice { slice_sizes } => vec_bytes::<usize>(slice_sizes.len()),
        ExecOp::Pad(config) => pad_config_retained_bytes(config),
        ExecOp::Convert { .. }
        | ExecOp::ExtractDiag { .. }
        | ExecOp::EmbedDiag { .. }
        | ExecOp::Tril { .. }
        | ExecOp::Triu { .. }
        | ExecOp::Add
        | ExecOp::Subtract
        | ExecOp::Multiply
        | ExecOp::Negate
        | ExecOp::Conj
        | ExecOp::Divide
        | ExecOp::Remainder
        | ExecOp::Abs
        | ExecOp::Sign
        | ExecOp::Maximum
        | ExecOp::Minimum
        | ExecOp::Compare(_)
        | ExecOp::Select
        | ExecOp::Clamp
        | ExecOp::Exp
        | ExecOp::Log
        | ExecOp::Sin
        | ExecOp::Cos
        | ExecOp::Tanh
        | ExecOp::Sqrt
        | ExecOp::Rsqrt
        | ExecOp::Pow
        | ExecOp::Expm1
        | ExecOp::Log1p
        | ExecOp::Erf
        | ExecOp::Erfc
        | ExecOp::Xlogy
        | ExecOp::Sigmoid
        | ExecOp::Silu
        | ExecOp::Softplus
        | ExecOp::Gelu
        | ExecOp::GeluTanh
        | ExecOp::Softmax { .. }
        | ExecOp::SoftmaxVjp { .. }
        | ExecOp::NormRow { .. }
        | ExecOp::NormRowVjpInput { .. }
        | ExecOp::NormRowVjpParams { .. }
        | ExecOp::DynamicUpdateSlice
        | ExecOp::Concatenate { .. }
        | ExecOp::ShapeOf { .. }
        | ExecOp::DynamicTruncate { .. }
        | ExecOp::PadToMatch { .. }
        | ExecOp::Extension(_) => Some(0),
    }
}

#[cfg(test)]
mod tests;

fn dot_general_config_retained_bytes(config: &DotGeneralConfig) -> Option<usize> {
    // Inline axes are part of the enclosing operation's size.
    [
        &config.lhs_contracting_dims,
        &config.rhs_contracting_dims,
        &config.lhs_batch_dims,
        &config.rhs_batch_dims,
    ]
    .into_iter()
    .filter(|axes| axes.is_heap())
    .try_fold(0usize, |sum, axes| {
        sum.checked_add(vec_bytes::<usize>(axes.len())?)
    })
}

fn gather_config_retained_bytes(config: &GatherConfig) -> Option<usize> {
    checked_sum([
        vec_bytes::<usize>(config.offset_dims.len())?,
        vec_bytes::<usize>(config.collapsed_slice_dims.len())?,
        vec_bytes::<usize>(config.start_index_map.len())?,
        vec_bytes::<usize>(config.slice_sizes.len())?,
    ])
}

fn scatter_config_retained_bytes(config: &ScatterConfig) -> Option<usize> {
    checked_sum([
        vec_bytes::<usize>(config.update_window_dims.len())?,
        vec_bytes::<usize>(config.inserted_window_dims.len())?,
        vec_bytes::<usize>(config.scatter_dims_to_operand_dims.len())?,
    ])
}

fn slice_config_retained_bytes(config: &SliceConfig) -> Option<usize> {
    checked_sum([
        vec_bytes::<usize>(config.starts.len())?,
        vec_bytes::<usize>(config.limits.len())?,
        vec_bytes::<usize>(config.strides.len())?,
    ])
}

fn pad_config_retained_bytes(config: &PadConfig) -> Option<usize> {
    checked_sum([
        vec_bytes::<i64>(config.edge_padding_low.len())?,
        vec_bytes::<i64>(config.edge_padding_high.len())?,
        vec_bytes::<i64>(config.interior_padding.len())?,
    ])
}

fn dim_expr_vec_bytes(values: &[DimExpr]) -> Option<usize> {
    checked_sum([
        vec_bytes::<DimExpr>(values.len())?,
        checked_sum_options(values.iter().map(dim_expr_retained_bytes))?,
    ])
}

fn shape_extent_vec_bytes(values: &[ShapeExtent<DimExpr>]) -> Option<usize> {
    checked_sum([
        vec_bytes::<ShapeExtent<DimExpr>>(values.len())?,
        checked_sum_options(values.iter().map(shape_extent_retained_bytes))?,
    ])
}

fn shape_extent_retained_bytes(extent: &ShapeExtent<DimExpr>) -> Option<usize> {
    match extent {
        ShapeExtent::Exact(expression) | ShapeExtent::UpperBound(expression) => {
            dim_expr_retained_bytes(expression)
        }
        ShapeExtent::Unknown => Some(0),
    }
}

fn dim_expr_retained_bytes(expression: &DimExpr) -> Option<usize> {
    match expression {
        DimExpr::Const(_) | DimExpr::InputDim { .. } => Some(0),
        DimExpr::Add(left, right)
        | DimExpr::Sub(left, right)
        | DimExpr::Mul(left, right)
        | DimExpr::FloorDiv(left, right)
        | DimExpr::Min(left, right)
        | DimExpr::Max(left, right) => checked_sum([
            2usize.checked_mul(size_of::<DimExpr>())?,
            dim_expr_retained_bytes(left)?,
            dim_expr_retained_bytes(right)?,
        ]),
    }
}

fn tinyvec_outer_bytes<T>(heap_backed: bool, len: usize) -> Option<usize> {
    if heap_backed {
        len.checked_mul(size_of::<T>())
    } else {
        Some(0)
    }
}

pub(crate) fn vec_bytes<T>(len: usize) -> Option<usize> {
    len.checked_mul(size_of::<T>())
}

pub(crate) fn checked_sum(values: impl IntoIterator<Item = usize>) -> Option<usize> {
    values
        .into_iter()
        .try_fold(0usize, |sum, value| sum.checked_add(value))
}

pub(crate) fn checked_sum_options(
    values: impl IntoIterator<Item = Option<usize>>,
) -> Option<usize> {
    values
        .into_iter()
        .try_fold(0usize, |sum, value| sum.checked_add(value?))
}
