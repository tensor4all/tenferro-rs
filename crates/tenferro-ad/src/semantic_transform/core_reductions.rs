use super::*;

pub(super) fn linearize_sum_squares<E: AdEmitter>(
    builder: &mut E,
    input: E::Value,
    tangent: AdValue<E::Value>,
    axes: &[usize],
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let AdValue::Value(tangent) = tangent else {
        return Ok(AdValue::Absent);
    };
    let product = builder.add_op(CoreSemanticOp::Mul, &[input, tangent])?[0];
    let doubled = builder.add_op(CoreSemanticOp::Add, &[product, product])?[0];
    Ok(AdValue::Value(
        builder.add_op(
            CoreSemanticOp::ReduceSum {
                axes: axes.to_vec(),
            },
            &[doubled],
        )?[0],
    ))
}

pub(super) fn sum_squares_vjp<E: AdEmitter>(
    builder: &mut E,
    input: E::Value,
    cotangent: AdValue<E::Value>,
    active: bool,
    axes: &[usize],
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    if !active {
        return Ok(vec![AdValue::Absent]);
    }
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(vec![AdValue::Absent]);
    };
    let cotangent = broadcast_reduction_output(builder, cotangent, input, axes)?;
    let product = builder.add_op(CoreSemanticOp::Mul, &[input, cotangent])?[0];
    let doubled = builder.add_op(CoreSemanticOp::Add, &[product, product])?[0];
    Ok(vec![normalize_ad_value(
        builder,
        AdValue::Value(doubled),
        true,
        input,
    )?])
}

pub(super) fn linearize_nonlinear_reduction<E: AdEmitter>(
    builder: &mut E,
    op: &CoreSemanticOp,
    primal_inputs: &[E::Value],
    tangent: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let AdValue::Value(tangent) = tangent else {
        return Ok(AdValue::Absent);
    };
    let input = primal_inputs[0];
    let axes = reduction_axes(op)?;
    let answer = builder.add_op(op.clone(), &[input])?[0];
    let (coefficient, divisor) = match op {
        CoreSemanticOp::ReduceProd { .. } => (
            reduce_prod_derivative_coefficient(builder, input, answer, axes)?,
            None,
        ),
        CoreSemanticOp::ReduceMax { .. } | CoreSemanticOp::ReduceMin { .. } => {
            let (indicators, counts) = reduction_chooser_indicators(builder, input, answer, axes)?;
            (indicators, Some(counts))
        }
        _ => return Err(unsupported_core(SemanticTransformRole::Jvp, op)),
    };
    let weighted = builder.add_op(CoreSemanticOp::Mul, &[coefficient, tangent])?[0];
    let tangent_sum = builder.add_op(
        CoreSemanticOp::ReduceSum {
            axes: axes.to_vec(),
        },
        &[weighted],
    )?[0];
    if let Some(counts) = divisor {
        Ok(AdValue::Value(
            builder.add_op(CoreSemanticOp::Div, &[tangent_sum, counts])?[0],
        ))
    } else {
        Ok(AdValue::Value(tangent_sum))
    }
}

pub(super) fn nonlinear_reduction_vjp<E: AdEmitter>(
    builder: &mut E,
    op: &CoreSemanticOp,
    primal_inputs: &[E::Value],
    answer: E::Value,
    cotangent: AdValue<E::Value>,
    active: bool,
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    if !active {
        return Ok(vec![AdValue::Absent]);
    }
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(vec![AdValue::Absent]);
    };
    let input = primal_inputs[0];
    let axes = reduction_axes(op)?;
    let cotangent = broadcast_reduction_output(builder, cotangent, input, axes)?;
    let coefficient = match op {
        CoreSemanticOp::ReduceProd { .. } => {
            reduce_prod_derivative_coefficient(builder, input, answer, axes)?
        }
        CoreSemanticOp::ReduceMax { .. } | CoreSemanticOp::ReduceMin { .. } => {
            let (indicators, counts) = reduction_chooser_indicators(builder, input, answer, axes)?;
            let counts = broadcast_reduction_output(builder, counts, input, axes)?;
            builder.add_op(CoreSemanticOp::Div, &[indicators, counts])?[0]
        }
        _ => return Err(unsupported_core(SemanticTransformRole::Vjp, op)),
    };
    let coefficient = conjugate_if_complex(builder, coefficient)?;
    let result = builder.add_op(CoreSemanticOp::Mul, &[coefficient, cotangent])?[0];
    Ok(vec![normalize_ad_value(
        builder,
        AdValue::Value(result),
        true,
        input,
    )?])
}

fn reduction_axes(op: &CoreSemanticOp) -> Result<&[usize], SemanticAdTransformError> {
    match op {
        CoreSemanticOp::ReduceProd { axes }
        | CoreSemanticOp::ReduceMax { axes }
        | CoreSemanticOp::ReduceMin { axes } => Ok(axes),
        _ => Err(unsupported_core(SemanticTransformRole::Jvp, op)),
    }
}

fn broadcast_reduction_output<E: AdEmitter>(
    builder: &mut E,
    output: E::Value,
    input: E::Value,
    axes: &[usize],
) -> Result<E::Value, SemanticAdTransformError> {
    let input_shape = exact_value_shape(
        builder,
        input,
        SemanticTransformRole::Vjp,
        "nonlinear reduction input",
    )?;
    let kept_dims = (0..input_shape.len())
        .filter(|axis| !axes.contains(axis))
        .collect();
    let mut inputs = vec![output];
    let shape = builder.translate_input_shape_payload(&input_shape, &mut inputs);
    Ok(builder.add_op(
        CoreSemanticOp::BroadcastInDim {
            shape,
            dims: kept_dims,
        },
        &inputs,
    )?[0])
}

fn reduce_prod_derivative_coefficient<E: AdEmitter>(
    builder: &mut E,
    input: E::Value,
    answer: E::Value,
    axes: &[usize],
) -> Result<E::Value, SemanticAdTransformError> {
    let dtype = builder.value_metadata(input)?.dtype();
    let one = one_like(builder, input, SemanticTransformRole::Jvp)?;
    let zero = builder.add_op(CoreSemanticOp::Sub, &[one, one])?[0];
    let zero_mask = builder.add_op(CoreSemanticOp::Compare(CompareDir::Eq), &[input, zero])?[0];
    let numeric_zero_mask = builder.add_op(
        CoreSemanticOp::Convert {
            from: DType::Bool,
            to: dtype,
        },
        &[zero_mask],
    )?[0];
    let zero_count = builder.add_op(
        CoreSemanticOp::ReduceSum {
            axes: axes.to_vec(),
        },
        &[numeric_zero_mask],
    )?[0];
    let zero_count = broadcast_reduction_output(builder, zero_count, input, axes)?;
    let safe_input = builder.add_op(CoreSemanticOp::Select, &[zero_mask, one, input])?[0];
    let nonzero_prod = builder.add_op(
        CoreSemanticOp::ReduceProd {
            axes: axes.to_vec(),
        },
        &[safe_input],
    )?[0];
    let nonzero_prod = broadcast_reduction_output(builder, nonzero_prod, input, axes)?;
    let answer = broadcast_reduction_output(builder, answer, input, axes)?;
    let quotient = builder.add_op(CoreSemanticOp::Div, &[answer, safe_input])?[0];
    let single_zero_coefficient =
        builder.add_op(CoreSemanticOp::Select, &[zero_mask, nonzero_prod, zero])?[0];
    let zero_count_is_zero =
        builder.add_op(CoreSemanticOp::Compare(CompareDir::Eq), &[zero_count, zero])?[0];
    let zero_count_is_one =
        builder.add_op(CoreSemanticOp::Compare(CompareDir::Eq), &[zero_count, one])?[0];
    let zero_case = builder.add_op(
        CoreSemanticOp::Select,
        &[zero_count_is_one, single_zero_coefficient, zero],
    )?[0];
    Ok(builder.add_op(
        CoreSemanticOp::Select,
        &[zero_count_is_zero, quotient, zero_case],
    )?[0])
}

fn reduction_chooser_indicators<E: AdEmitter>(
    builder: &mut E,
    input: E::Value,
    answer: E::Value,
    axes: &[usize],
) -> Result<(E::Value, E::Value), SemanticAdTransformError> {
    let dtype = builder.value_metadata(input)?.dtype();
    let answer = broadcast_reduction_output(builder, answer, input, axes)?;
    let locations = builder.add_op(CoreSemanticOp::Compare(CompareDir::Eq), &[input, answer])?[0];
    let numeric_locations = builder.add_op(
        CoreSemanticOp::Convert {
            from: DType::Bool,
            to: dtype,
        },
        &[locations],
    )?[0];
    let counts = builder.add_op(
        CoreSemanticOp::ReduceSum {
            axes: axes.to_vec(),
        },
        &[numeric_locations],
    )?[0];
    Ok((numeric_locations, counts))
}

/// JVP and VJP of `Softmax { axis, log }`, written in core primitives from the
/// op's own output `y`, so higher derivatives differentiate primitives and the
/// op's rule.
///
/// The softmax Jacobian is symmetric: `v * ...` below is `y * (v - sum(y * v))`
/// in both directions. For log-softmax the two differ: the JVP is
/// `v - sum(exp(y) * v)` and the VJP is `v - exp(y) * sum(v)`.
pub(super) fn softmax_derivative<E: AdEmitter>(
    builder: &mut E,
    output: E::Value,
    seed: E::Value,
    axis: usize,
    log: bool,
    role: SemanticTransformRole,
) -> Result<E::Value, SemanticAdTransformError> {
    let axes = [axis];
    let reduce = CoreSemanticOp::ReduceSum { axes: vec![axis] };
    if !log {
        let product = builder.add_op(CoreSemanticOp::Mul, &[output, seed])?[0];
        let dot = builder.add_op(reduce, &[product])?[0];
        let dot = broadcast_reduction_output(builder, dot, output, &axes)?;
        let centered = builder.add_op(CoreSemanticOp::Sub, &[seed, dot])?[0];
        return Ok(builder.add_op(CoreSemanticOp::Mul, &[output, centered])?[0]);
    }
    let probability = builder.add_op(CoreSemanticOp::Exp, &[output])?[0];
    if matches!(role, SemanticTransformRole::Jvp) {
        let product = builder.add_op(CoreSemanticOp::Mul, &[probability, seed])?[0];
        let dot = builder.add_op(reduce, &[product])?[0];
        let dot = broadcast_reduction_output(builder, dot, output, &axes)?;
        Ok(builder.add_op(CoreSemanticOp::Sub, &[seed, dot])?[0])
    } else {
        let total = builder.add_op(reduce, &[seed])?[0];
        let total = broadcast_reduction_output(builder, total, output, &axes)?;
        let scaled = builder.add_op(CoreSemanticOp::Mul, &[probability, total])?[0];
        Ok(builder.add_op(CoreSemanticOp::Sub, &[seed, scaled])?[0])
    }
}
