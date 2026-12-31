use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::ShapeExtent;
use tenferro_runtime::{PadConfig, SliceConfig};

use super::*;

pub(super) fn linearize_concatenate<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    tangent_inputs: &[AdValue<E::Value>],
    axis: usize,
    input_count: usize,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    if tangent_inputs
        .iter()
        .all(|tangent| *tangent == AdValue::Absent)
    {
        return Ok(AdValue::Absent);
    }
    let mut inputs = Vec::with_capacity(input_count);
    for input_index in 0..input_count {
        match tangent_inputs[input_index] {
            AdValue::Value(tangent) => inputs.push(tangent),
            AdValue::Absent => {
                inputs.push(zero_like(
                    builder,
                    primal_inputs[input_index],
                    SemanticTransformRole::Jvp,
                )?);
            }
        }
    }
    Ok(AdValue::Value(
        builder.add_op(CoreSemanticOp::Concatenate { axis, input_count }, &inputs)?[0],
    ))
}

pub(super) fn slice_vjp<E: AdEmitter>(
    builder: &mut E,
    input: E::Value,
    cotangent: AdValue<E::Value>,
    active: bool,
    config: &SliceConfig,
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    if !active {
        return Ok(vec![AdValue::Absent]);
    }
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(vec![AdValue::Absent]);
    };
    let input_extents = builder.resolved_extents(input)?;
    let rank = input_extents.len();
    if config.starts.len() != rank || config.limits.len() != rank || config.strides.len() != rank {
        return Err(metadata_error(
            SemanticTransformRole::Vjp,
            "slice config rank does not match its input rank",
        ));
    }
    let mut edge_padding_low = Vec::with_capacity(rank);
    let mut edge_padding_high = Vec::with_capacity(rank);
    let mut interior_padding = Vec::with_capacity(rank);
    for (axis, input_extent) in input_extents.iter().enumerate() {
        let start = config.starts[axis];
        let limit = config.limits[axis];
        let stride = config.strides[axis];
        let (known, bound) = match input_extent {
            ShapeExtent::Exact(DimExpr::Const(extent)) => (Some(*extent), Some(*extent)),
            ShapeExtent::UpperBound(DimExpr::Const(bound)) => (None, Some(*bound)),
            _ => (None, None),
        };
        if stride == 0 || start > limit || bound.is_some_and(|bound| limit > bound) {
            return Err(metadata_error(
                SemanticTransformRole::Vjp,
                "slice config is invalid for its input shape",
            ));
        }
        let selected_len = if limit == start {
            0
        } else {
            (limit - start).div_ceil(stride)
        };
        let covered = if selected_len == 0 {
            0
        } else {
            (selected_len - 1)
                .checked_mul(stride)
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| {
                    metadata_error(
                        SemanticTransformRole::Vjp,
                        "slice inverse padding overflowed",
                    )
                })?
        };
        edge_padding_low.push(usize_to_i64(start, "slice start")?);
        // An axis of unknown length is padded to its input at run time below.
        edge_padding_high.push(usize_to_i64(
            known.map_or(0, |extent| extent - start - covered),
            "slice high padding",
        )?);
        interior_padding.push(usize_to_i64(stride - 1, "slice interior padding")?);
    }
    let mut value = builder.add_op(
        CoreSemanticOp::Pad(PadConfig {
            edge_padding_low,
            edge_padding_high,
            interior_padding,
        }),
        &[cotangent],
    )?[0];
    for (axis, input_extent) in input_extents.iter().enumerate() {
        if !matches!(input_extent, ShapeExtent::Exact(DimExpr::Const(_))) {
            value = builder.add_op(CoreSemanticOp::PadToMatch { axis }, &[value, input])?[0];
        }
    }
    Ok(vec![AdValue::Value(convert_to_dtype_of(
        builder, value, input,
    )?)])
}

pub(super) fn pad_vjp<E: AdEmitter>(
    builder: &mut E,
    input: E::Value,
    cotangent: AdValue<E::Value>,
    active: bool,
    config: &PadConfig,
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    if !active {
        return Ok(vec![AdValue::Absent]);
    }
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(vec![AdValue::Absent]);
    };
    let rank = builder.value_metadata(input)?.shape().len();
    if config.edge_padding_low.len() != rank
        || config.edge_padding_high.len() != rank
        || config.interior_padding.len() != rank
    {
        return Err(metadata_error(
            SemanticTransformRole::Vjp,
            "pad config rank does not match its input rank",
        ));
    }
    let input_shape = match concrete_lengths(&builder.resolved_extents(input)?) {
        Some(input_shape) => input_shape,
        None => return pad_vjp_by_opposite_edges(builder, input, cotangent, config),
    };

    let mut starts = Vec::with_capacity(rank);
    let mut limits = Vec::with_capacity(rank);
    let mut strides = Vec::with_capacity(rank);
    let mut edge_padding_low = Vec::with_capacity(rank);
    let mut edge_padding_high = Vec::with_capacity(rank);
    for (axis, input_extent) in input_shape.iter().copied().enumerate() {
        let input_extent_i = input_extent as i128;
        let low = i128::from(config.edge_padding_low[axis]);
        let high = i128::from(config.edge_padding_high[axis]);
        let interior = i128::from(config.interior_padding[axis]);
        if interior < 0 {
            return Err(metadata_error(
                SemanticTransformRole::Vjp,
                "negative interior padding has no semantic transpose",
            ));
        }
        let stride = interior + 1;
        let base = if input_extent == 0 {
            0
        } else {
            (input_extent_i - 1) * stride + 1
        };
        let output_extent = low + high + base;
        if output_extent < 0 {
            return Err(metadata_error(
                SemanticTransformRole::Vjp,
                "pad output extent is negative",
            ));
        }
        let first_kept = if low < 0 { ceil_div(-low, stride)? } else { 0 };
        let first_dropped_after = ceil_div(output_extent - low, stride)?;
        let start_index = first_kept.clamp(0, input_extent_i);
        let end_index = first_dropped_after
            .clamp(0, input_extent_i)
            .max(start_index);
        let (slice_start, slice_limit) = if end_index > start_index {
            (
                low + start_index * stride,
                low + (end_index - 1) * stride + 1,
            )
        } else {
            let empty = (low + start_index * stride).clamp(0, output_extent);
            (empty, empty)
        };
        if !(0 <= slice_start && slice_start <= slice_limit && slice_limit <= output_extent) {
            return Err(metadata_error(
                SemanticTransformRole::Vjp,
                "pad transpose produced an invalid slice",
            ));
        }
        starts.push(i128_to_usize(slice_start, "pad transpose slice start")?);
        limits.push(i128_to_usize(slice_limit, "pad transpose slice limit")?);
        strides.push(i128_to_usize(stride, "pad transpose slice stride")?);
        edge_padding_low.push(i128_to_i64(start_index, "pad transpose low padding")?);
        edge_padding_high.push(i128_to_i64(
            input_extent_i - end_index,
            "pad transpose high padding",
        )?);
    }
    let sliced = builder.add_op(
        CoreSemanticOp::Slice(SliceConfig {
            starts,
            limits,
            strides,
        }),
        &[cotangent],
    )?[0];
    let value = if edge_padding_low.iter().all(|padding| *padding == 0)
        && edge_padding_high.iter().all(|padding| *padding == 0)
    {
        sliced
    } else {
        builder.add_op(
            CoreSemanticOp::Pad(PadConfig {
                edge_padding_low,
                edge_padding_high,
                interior_padding: vec![0; rank],
            }),
            &[sliced],
        )?[0]
    };
    Ok(vec![normalize_ad_value(
        builder,
        AdValue::Value(value),
        true,
        input,
    )?])
}

/// Transpose a pad whose input lengths are not known.
///
/// Without interior padding the transpose is the opposite edge padding for every
/// length: it crops what the primal added and restores what it cropped as zeros.
/// Interior padding needs a strided slice, whose limits must be literal.
fn pad_vjp_by_opposite_edges<E: AdEmitter>(
    builder: &mut E,
    input: E::Value,
    cotangent: E::Value,
    config: &PadConfig,
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    if config.interior_padding.iter().any(|padding| *padding != 0) {
        return Err(metadata_error(
            SemanticTransformRole::Vjp,
            "pad input requires concrete extents when the pad has interior padding",
        ));
    }
    let opposite = |edges: &[i64]| {
        edges
            .iter()
            .map(|edge| {
                edge.checked_neg().ok_or_else(|| {
                    metadata_error(
                        SemanticTransformRole::Vjp,
                        "pad transpose edge padding overflowed",
                    )
                })
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let value = builder.add_op(
        CoreSemanticOp::Pad(PadConfig {
            edge_padding_low: opposite(&config.edge_padding_low)?,
            edge_padding_high: opposite(&config.edge_padding_high)?,
            interior_padding: config.interior_padding.clone(),
        }),
        &[cotangent],
    )?[0];
    Ok(vec![AdValue::Value(convert_to_dtype_of(
        builder, value, input,
    )?)])
}

pub(super) fn concatenate_vjp<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    cotangent: AdValue<E::Value>,
    active_inputs: &[bool],
    axis: usize,
    input_count: usize,
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(vec![AdValue::Absent; input_count]);
    };
    let mut result = vec![AdValue::Absent; input_count];
    // `None` once an input of unknown length precedes the current one.
    let mut axis_offset = Some(0usize);
    for input_index in 0..input_count {
        let input = primal_inputs[input_index];
        let extents = builder.resolved_extents(input)?;
        let Some(axis_extent) = extents.get(axis) else {
            return Err(metadata_error(
                SemanticTransformRole::Vjp,
                "concatenate axis is outside its input rank",
            ));
        };
        let next_axis_offset = match (axis_offset, axis_extent) {
            (Some(offset), ShapeExtent::Exact(DimExpr::Const(extent))) => {
                Some(offset.checked_add(*extent).ok_or_else(|| {
                    metadata_error(
                        SemanticTransformRole::Vjp,
                        "concatenate cotangent offset overflowed",
                    )
                })?)
            }
            _ => None,
        };
        if active_inputs[input_index] {
            result[input_index] = match (axis_offset, next_axis_offset, concrete_lengths(&extents))
            {
                (Some(start), Some(limit), Some(mut limits)) => {
                    let rank = limits.len();
                    let mut starts = vec![0; rank];
                    starts[axis] = start;
                    limits[axis] = limit;
                    let value = builder.add_op(
                        CoreSemanticOp::Slice(SliceConfig {
                            starts,
                            limits,
                            strides: vec![1; rank],
                        }),
                        &[cotangent],
                    )?[0];
                    normalize_ad_value(builder, AdValue::Value(value), true, input)?
                }
                _ => {
                    let start = concatenate_start(
                        builder,
                        &primal_inputs[..input_index],
                        axis_offset,
                        axis,
                    )?;
                    AdValue::Value(take_window_like(
                        builder,
                        cotangent,
                        start,
                        vec![axis],
                        input,
                    )?)
                }
            };
        }
        axis_offset = next_axis_offset;
    }
    Ok(result)
}

/// Start of a concatenated input along `axis`, as an `[1]`-shaped `I64` index.
///
/// `known` is the offset when every preceding length is known; otherwise the
/// lengths of `preceding` are read and summed at run time.
fn concatenate_start<E: AdEmitter>(
    builder: &mut E,
    preceding: &[E::Value],
    known: Option<usize>,
    axis: usize,
) -> Result<E::Value, SemanticAdTransformError> {
    let start = if let Some(known) = known {
        let known = usize_to_i64(known, "concatenate cotangent offset")?;
        builder.add_op(
            CoreSemanticOp::Constant {
                dtype: DType::I64,
                bytes: known.to_le_bytes().to_vec(),
            },
            &[],
        )?[0]
    } else {
        let mut sum = None;
        for &input in preceding {
            let extent = builder.add_op(CoreSemanticOp::ShapeOf { axis }, &[input])?[0];
            sum = Some(match sum {
                Some(sum) => builder.add_op(CoreSemanticOp::Add, &[sum, extent])?[0],
                None => extent,
            });
        }
        let sum = sum.ok_or_else(|| {
            metadata_error(
                SemanticTransformRole::Vjp,
                "concatenate cotangent offset has no preceding input",
            )
        })?;
        let from = builder.value_metadata(sum)?.dtype();
        builder.add_op(
            CoreSemanticOp::Convert {
                from,
                to: DType::I64,
            },
            &[sum],
        )?[0]
    };
    Ok(builder.add_op(
        CoreSemanticOp::Reshape {
            to_shape: vec![DimExpr::Const(1)],
        },
        &[start],
    )?[0])
}

/// Take from `value` the window that has the run-time shape of `like`, in the
/// dtype of `like`.
///
/// `starts` holds one index for each axis in `start_axes`; the window starts at
/// zero on every other axis. This is `DynamicSlice` for lengths that are not
/// known when the program is transformed.
pub(super) fn take_window_like<E: AdEmitter>(
    builder: &mut E,
    value: E::Value,
    starts: E::Value,
    start_axes: Vec<usize>,
    like: E::Value,
) -> Result<E::Value, ProgramBuildError> {
    let rank = builder.value_metadata(like)?.shape().len();
    let window = builder.add_op(
        CoreSemanticOp::GatherDynamicSliceSizes {
            offset_dims: (0..rank).collect(),
            collapsed_slice_dims: Vec::new(),
            start_index_map: start_axes,
            index_vector_dim: 0,
            slice_sizes: DimExpr::input_shape(2, rank),
        },
        &[value, starts, like],
    )?[0];
    convert_to_dtype_of(builder, window, like)
}

fn zero_like<E: AdEmitter>(
    builder: &mut E,
    anchor: E::Value,
    role: SemanticTransformRole,
) -> Result<E::Value, SemanticAdTransformError> {
    zero_constant_like(builder, anchor, role)
}

fn ceil_div(numerator: i128, denominator: i128) -> Result<i128, SemanticAdTransformError> {
    if denominator <= 0 {
        return Err(metadata_error(
            SemanticTransformRole::Vjp,
            "pad transpose requires a positive stride",
        ));
    }
    Ok(numerator.div_euclid(denominator) + i128::from(numerator.rem_euclid(denominator) != 0))
}

fn usize_to_i64(value: usize, field: &'static str) -> Result<i64, SemanticAdTransformError> {
    i64::try_from(value).map_err(|_| {
        metadata_error(
            SemanticTransformRole::Vjp,
            format!("{field} does not fit in i64"),
        )
    })
}

fn i128_to_usize(value: i128, field: &'static str) -> Result<usize, SemanticAdTransformError> {
    usize::try_from(value).map_err(|_| {
        metadata_error(
            SemanticTransformRole::Vjp,
            format!("{field} does not fit in usize"),
        )
    })
}

fn i128_to_i64(value: i128, field: &'static str) -> Result<i64, SemanticAdTransformError> {
    i64::try_from(value).map_err(|_| {
        metadata_error(
            SemanticTransformRole::Vjp,
            format!("{field} does not fit in i64"),
        )
    })
}

fn metadata_error(
    role: SemanticTransformRole,
    message: impl Into<String>,
) -> SemanticAdTransformError {
    SemanticAdTransformError::UnsupportedMetadata {
        role,
        message: message.into(),
    }
}
