//! AD rules of the `Softmax` and `SoftmaxVjp` semantic ops.
//!
//! The first-order VJP of `Softmax` is one `SoftmaxVjp` node, which runs the
//! backend's row kernel. The derivatives of `SoftmaxVjp` are written in core
//! primitives and in `SoftmaxVjp` itself, so every higher order is covered.
//!
//! Masked entries: the forward output is `0` / `-inf` there whatever the input,
//! so every rule reads tangents and cotangents as `0` at masked entries and
//! writes `0` there with a `Select` (never `0 * value`, which is `NaN` for a
//! non-finite value).

use super::core_reductions::broadcast_reduction_output;
use super::*;

/// One `Softmax` / `SoftmaxVjp` node: its attributes and its mask operand.
#[derive(Clone, Copy)]
pub(super) struct SoftmaxRow<V> {
    axis: usize,
    log: bool,
    mask: Option<V>,
}

impl<V: Copy> SoftmaxRow<V> {
    pub(super) fn new(axis: usize, log: bool, mask: Option<V>) -> Self {
        Self { axis, log, mask }
    }

    /// The row VJP node: `dx` from the forward output `y` and its cotangent.
    fn vjp_node<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        y: V,
        cotangent: V,
    ) -> Result<V, SemanticAdTransformError> {
        let mut inputs = vec![y, cotangent];
        inputs.extend(self.mask);
        let op = CoreSemanticOp::SoftmaxVjp {
            axis: self.axis,
            log: self.log,
            masked: self.mask.is_some(),
        };
        Ok(builder.add_op(op, &inputs)?[0])
    }

    /// `value` with `0` at the masked entries.
    fn kept<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        value: V,
        role: SemanticTransformRole,
    ) -> Result<V, SemanticAdTransformError> {
        let Some(mask) = self.mask else {
            return Ok(value);
        };
        let mask = broadcast_mask(builder, mask, value, role)?;
        let zero = zero_constant_like(builder, value, role)?;
        Ok(builder.add_op(CoreSemanticOp::Select, &[mask, value, zero])?[0])
    }

    /// `sum(value)` over the row, broadcast back to the shape of `reference`.
    fn row_sum<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        value: V,
        reference: V,
    ) -> Result<V, SemanticAdTransformError> {
        let axes = vec![self.axis];
        let sum = builder.add_op(CoreSemanticOp::ReduceSum { axes }, &[value])?[0];
        broadcast_reduction_output(builder, sum, reference, &[self.axis])
    }

    /// Log-softmax JVP, `v - sum(exp(y) * v)` over kept entries. It is also the
    /// adjoint of the log-softmax VJP in its cotangent.
    fn log_jvp<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        y: V,
        v: V,
        role: SemanticTransformRole,
    ) -> Result<V, SemanticAdTransformError> {
        let v = self.kept(builder, v, role)?;
        let probability = builder.add_op(CoreSemanticOp::Exp, &[y])?[0];
        let product = builder.add_op(CoreSemanticOp::Mul, &[probability, v])?[0];
        let mean = self.row_sum(builder, product, y)?;
        let centered = builder.add_op(CoreSemanticOp::Sub, &[v, mean])?[0];
        self.kept(builder, centered, role)
    }

    /// Applies the derivative of the row VJP in `y` to `v`: the tangent
    /// direction for [`SemanticTransformRole::Jvp`], the incoming cotangent for
    /// [`SemanticTransformRole::Vjp`]. `dy` is the row VJP's own cotangent.
    ///
    /// - log: `-exp(y) * v * sum(dy)` in both directions (it is diagonal);
    /// - otherwise `v * (dy - sum(y * dy))` minus `y * sum(v * dy)` (JVP) or
    ///   `dy * sum(y * v)` (VJP).
    fn output_derivative<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        y: V,
        dy: V,
        v: V,
        role: SemanticTransformRole,
    ) -> Result<V, SemanticAdTransformError> {
        let dy = self.kept(builder, dy, role)?;
        let v = self.kept(builder, v, role)?;
        let result = if self.log {
            let probability = builder.add_op(CoreSemanticOp::Exp, &[y])?[0];
            let weighted = builder.add_op(CoreSemanticOp::Mul, &[probability, v])?[0];
            let total = self.row_sum(builder, dy, y)?;
            let scaled = builder.add_op(CoreSemanticOp::Mul, &[weighted, total])?[0];
            builder.add_op(CoreSemanticOp::Neg, &[scaled])?[0]
        } else {
            let product = builder.add_op(CoreSemanticOp::Mul, &[y, dy])?[0];
            let dot = self.row_sum(builder, product, y)?;
            let centered = builder.add_op(CoreSemanticOp::Sub, &[dy, dot])?[0];
            let direct = builder.add_op(CoreSemanticOp::Mul, &[v, centered])?[0];
            let (outer, inner) = if matches!(role, SemanticTransformRole::Jvp) {
                (y, dy)
            } else {
                (dy, y)
            };
            let product = builder.add_op(CoreSemanticOp::Mul, &[v, inner])?[0];
            let dot = self.row_sum(builder, product, y)?;
            let through_dot = builder.add_op(CoreSemanticOp::Mul, &[outer, dot])?[0];
            builder.add_op(CoreSemanticOp::Sub, &[direct, through_dot])?[0]
        };
        self.kept(builder, result, role)
    }
}

/// `mask` right-aligned and broadcast to the shape of `reference`.
fn broadcast_mask<E: AdEmitter>(
    builder: &mut E,
    mask: E::Value,
    reference: E::Value,
    role: SemanticTransformRole,
) -> Result<E::Value, SemanticAdTransformError> {
    let target = value_shape_plan(builder, reference, role, "softmax mask target")?;
    let source = builder.value_metadata(mask)?.shape();
    let same_shape = source.len() == target.shape.len()
        && source
            .iter()
            .zip(&target.shape)
            .all(|(extent, target)| match extent {
                ShapeExtent::Exact(source) | ShapeExtent::UpperBound(source) => source == target,
                ShapeExtent::Unknown => false,
            });
    if same_shape {
        return Ok(mask);
    }
    if source.len() > target.shape.len() {
        return Err(SemanticAdTransformError::UnsupportedMetadata {
            role,
            message: "softmax mask rank exceeds the reference rank".into(),
        });
    }
    let leading = target.shape.len() - source.len();
    let dims = (leading..target.shape.len()).collect();
    let broadcast = broadcast_value_in_dim_to_shape(builder, mask, &target, dims)?;
    Ok(truncate_value_to_dynamic_axes(
        builder,
        broadcast,
        reference,
        &target.dynamic_axes,
    )?)
}

pub(super) fn linearize_softmax<E: AdEmitter>(
    builder: &mut E,
    row: SoftmaxRow<E::Value>,
    output: E::Value,
    tangent: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let AdValue::Value(tangent) = tangent else {
        return Ok(AdValue::Absent);
    };
    // The softmax Jacobian is symmetric, so its JVP is the row VJP.
    Ok(AdValue::Value(if row.log {
        row.log_jvp(builder, output, tangent, SemanticTransformRole::Jvp)?
    } else {
        row.vjp_node(builder, output, tangent)?
    }))
}

pub(super) fn softmax_vjp<E: AdEmitter>(
    builder: &mut E,
    row: SoftmaxRow<E::Value>,
    primal_inputs: &[E::Value],
    output: E::Value,
    cotangent: AdValue<E::Value>,
    active_inputs: &[bool],
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    let mut gradients = vec![AdValue::Absent; primal_inputs.len()];
    if let (AdValue::Value(cotangent), true) = (cotangent, active_inputs[0]) {
        let gradient = AdValue::Value(row.vjp_node(builder, output, cotangent)?);
        gradients[0] = normalize_ad_value(builder, gradient, true, primal_inputs[0])?;
    }
    Ok(gradients)
}

pub(super) fn linearize_softmax_vjp<E: AdEmitter>(
    builder: &mut E,
    row: SoftmaxRow<E::Value>,
    primal_inputs: &[E::Value],
    tangent_inputs: &[AdValue<E::Value>],
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let (y, dy) = (primal_inputs[0], primal_inputs[1]);
    let through_output = match tangent_inputs[0] {
        AdValue::Value(tangent) => AdValue::Value(row.output_derivative(
            builder,
            y,
            dy,
            tangent,
            SemanticTransformRole::Jvp,
        )?),
        AdValue::Absent => AdValue::Absent,
    };
    // The row VJP is linear in its cotangent.
    let through_cotangent = match tangent_inputs[1] {
        AdValue::Value(tangent) => AdValue::Value(row.vjp_node(builder, y, tangent)?),
        AdValue::Absent => AdValue::Absent,
    };
    Ok(add_ad_values(builder, through_output, through_cotangent)?)
}

pub(super) fn softmax_vjp_vjp<E: AdEmitter>(
    builder: &mut E,
    row: SoftmaxRow<E::Value>,
    primal_inputs: &[E::Value],
    cotangent: AdValue<E::Value>,
    active_inputs: &[bool],
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    let mut gradients = vec![AdValue::Absent; primal_inputs.len()];
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(gradients);
    };
    let role = SemanticTransformRole::Vjp;
    let (y, dy) = (primal_inputs[0], primal_inputs[1]);
    if active_inputs[0] {
        let gradient = AdValue::Value(row.output_derivative(builder, y, dy, cotangent, role)?);
        gradients[0] = normalize_ad_value(builder, gradient, true, y)?;
    }
    if active_inputs[1] {
        let gradient = AdValue::Value(if row.log {
            row.log_jvp(builder, y, cotangent, role)?
        } else {
            row.vjp_node(builder, y, cotangent)?
        });
        gradients[1] = normalize_ad_value(builder, gradient, true, dy)?;
    }
    Ok(gradients)
}
