//! AD rules of the `NormRow`, `NormRowVjpInput` and `NormRowVjpParams` ops.
//!
//! The first-order VJP of `NormRow` is one `NormRowVjpInput` node plus one
//! `NormRowVjpParams` node, which run the backend's row kernels from the row
//! statistics the forward saved. Every other derivative is written in core
//! primitives and in these nodes, so every higher order is covered.
//!
//! Notation: `c = x - mean` (`layer_norm`) or `c = x` (`rms_norm`),
//! `xhat = c * inv`, `M` is the mean over a row, and
//! `P(u) = inv * (w - M(w))` with `w = u - xhat * M(u * xhat)` (the outer `M`
//! only for `layer_norm`) is the unweighted input VJP. Its transpose is
//! `inv * (u_c - xhat * M(u_c * xhat))` with `u_c = u - M(u)` (`u_c = u` for
//! `rms_norm`), which is the JVP of the normalized value. `P` is symmetric
//! only when `mean(xhat) = 0`, which always holds for `rms_norm` and for
//! `layer_norm` rows whose centered values sum to zero.

use super::core_reductions::broadcast_reduction_output;
use super::*;

type Result<T> = std::result::Result<T, SemanticAdTransformError>;

/// The operands every rule of the family reads: `x` and its row statistics.
#[derive(Clone, Copy)]
struct Row<V> {
    axis: usize,
    x: V,
    /// Present for `layer_norm`, absent for `rms_norm`.
    mean: Option<V>,
    inv: V,
}

impl<V: Copy + Eq + std::hash::Hash> Row<V> {
    /// `P(u)`, or `P(u * weight)` with a weight, as one row-kernel node.
    fn vjp_input_node<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        cotangent: V,
        weight: Option<V>,
    ) -> Result<V> {
        let mut inputs = vec![self.x, cotangent];
        inputs.extend(self.mean);
        inputs.push(self.inv);
        inputs.extend(weight);
        let op = CoreSemanticOp::NormRowVjpInput {
            axis: self.axis,
            center: self.mean.is_some(),
            weight: weight.is_some(),
        };
        Ok(builder.add_op(op, &inputs)?[0])
    }

    /// `(sum(u * xhat), sum(u))` over the rows, each only when requested. A sum
    /// that does not read `xhat` alone is a plain reduction.
    fn vjp_params_node<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        cotangent: V,
        weight: bool,
        bias: bool,
    ) -> Result<(AdValue<V>, AdValue<V>)> {
        if !weight {
            let sum = if bias {
                AdValue::Value(self.sum_rows(builder, cotangent)?)
            } else {
                AdValue::Absent
            };
            return Ok((AdValue::Absent, sum));
        }
        let mut inputs = vec![self.x, cotangent];
        inputs.extend(self.mean);
        inputs.push(self.inv);
        let op = CoreSemanticOp::NormRowVjpParams {
            axis: self.axis,
            center: self.mean.is_some(),
            weight,
            bias,
        };
        let outputs = builder.add_op(op, &inputs)?;
        let dbias = outputs.get(1).copied();
        Ok((
            AdValue::Value(outputs[0]),
            dbias.map_or(AdValue::Absent, AdValue::Value),
        ))
    }

    /// A row statistic broadcast to the shape of `x`.
    fn wide<E: AdEmitter<Value = V>>(&self, builder: &mut E, stat: V) -> Result<V> {
        broadcast_reduction_output(builder, stat, self.x, &[self.axis])
    }

    /// An affine parameter (one value per axis position) broadcast to `x`.
    fn along_axis<E: AdEmitter<Value = V>>(&self, builder: &mut E, param: V) -> Result<V> {
        broadcast_reduction_output(builder, param, self.x, &self.other_axes(builder)?)
    }

    fn other_axes<E: AdEmitter<Value = V>>(&self, builder: &E) -> Result<Vec<usize>> {
        let rank = builder.value_metadata(self.x)?.shape().len();
        Ok((0..rank).filter(|&axis| axis != self.axis).collect())
    }

    /// Sum over each row, in the shape of the statistics.
    fn sum_row<E: AdEmitter<Value = V>>(&self, builder: &mut E, value: V) -> Result<V> {
        let axes = vec![self.axis];
        Ok(builder.add_op(CoreSemanticOp::ReduceSum { axes }, &[value])?[0])
    }

    /// Sum over all rows, one value per axis position.
    fn sum_rows<E: AdEmitter<Value = V>>(&self, builder: &mut E, value: V) -> Result<V> {
        let axes = self.other_axes(builder)?;
        if axes.is_empty() {
            return Ok(value);
        }
        Ok(builder.add_op(CoreSemanticOp::ReduceSum { axes }, &[value])?[0])
    }

    /// `stat / n` for a value in the shape of the statistics.
    fn over_count<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        stat: V,
        role: SemanticTransformRole,
    ) -> Result<V> {
        let shape = exact_value_shape(builder, self.x, role, "normalized input")?;
        // Empty rows have constant zero statistics. Keep their reduced sums
        // zero rather than dividing by zero.
        let count = if let DimExpr::Const(n) = shape[self.axis] {
            real_float_constant_like(builder, stat, n.max(1) as f64, role)?
        } else {
            // The length is known only at run time: count the axis positions.
            let dtype = builder.value_metadata(stat)?.dtype();
            let one = real_float_scalar(builder, dtype, 1.0, role)?;
            let mut inputs = vec![one];
            let extent = std::slice::from_ref(&shape[self.axis]);
            let extent = builder.translate_input_shape_payload(extent, &mut inputs);
            let op = CoreSemanticOp::BroadcastInDim {
                shape: extent,
                dims: Vec::new(),
            };
            let ones = builder.add_op(op, &inputs)?[0];
            let axes = vec![0];
            let count = builder.add_op(CoreSemanticOp::ReduceSum { axes }, &[ones])?[0];
            let count = builder.add_op(CoreSemanticOp::Maximum, &[count, one])?[0];
            let metadata = builder.value_metadata(stat)?.clone();
            broadcast_scalar_like(builder, count, stat, &metadata, role, "row statistic")?
        };
        Ok(builder.add_op(CoreSemanticOp::Div, &[stat, count])?[0])
    }

    /// Row mean of `value`, broadcast to the shape of `x`.
    fn wide_mean<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        value: V,
        role: SemanticTransformRole,
    ) -> Result<V> {
        let sum = self.sum_row(builder, value)?;
        let mean = self.over_count(builder, sum, role)?;
        self.wide(builder, mean)
    }

    /// `c`: `x - mean`, or `x` itself for `rms_norm`.
    fn centered<E: AdEmitter<Value = V>>(&self, builder: &mut E) -> Result<V> {
        match self.mean {
            Some(mean) => {
                let mean = self.wide(builder, mean)?;
                sub(builder, self.x, mean)
            }
            None => Ok(self.x),
        }
    }

    /// `value - M(value)` for `layer_norm`, `value` itself for `rms_norm`,
    /// broadcast to the shape of `x`.
    fn centered_like<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        value: V,
        role: SemanticTransformRole,
    ) -> Result<V> {
        if self.mean.is_some() {
            let mean = self.wide_mean(builder, value, role)?;
            sub(builder, value, mean)
        } else {
            Ok(value)
        }
    }

    /// The transpose of `P`: `inv * (u_c - xhat * M(u_c * xhat))`, where
    /// `u_c = u - M(u)` for `layer_norm` and `u_c = u` for `rms_norm`.
    fn projected_transpose<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        u: V,
        role: SemanticTransformRole,
    ) -> Result<V> {
        let u_c = self.centered_like(builder, u, role)?;
        let inv = self.wide(builder, self.inv)?;
        let centered = self.centered(builder)?;
        let xhat = mul(builder, centered, inv)?;
        let product = mul(builder, u_c, xhat)?;
        let dot = self.wide_mean(builder, product, role)?;
        let along = mul(builder, xhat, dot)?;
        let corrected = sub(builder, u_c, along)?;
        mul(builder, inv, corrected)
    }

    /// `inv^3 * value / n` for a value in the shape of the statistics.
    fn inv_cubed_over_count<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        value: V,
        role: SemanticTransformRole,
    ) -> Result<V> {
        let squared = mul(builder, self.inv, self.inv)?;
        let cubed = mul(builder, squared, self.inv)?;
        let scaled = mul(builder, cubed, value)?;
        self.over_count(builder, scaled, role)
    }

    /// The tangent of `xhat` from the tangents of `x`, `mean` and `inv`.
    fn xhat_tangent<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        tangents: &RowAd<V>,
    ) -> Result<AdValue<V>> {
        let mean = match tangents.mean {
            AdValue::Value(mean) => AdValue::Value(self.wide(builder, mean)?),
            AdValue::Absent => AdValue::Absent,
        };
        let centered = sub_ad_values(builder, tangents.x, mean)?;
        let through_centered = if let AdValue::Value(_) = centered {
            let inv = self.wide(builder, self.inv)?;
            multiply_ad_value(builder, centered, inv)?
        } else {
            AdValue::Absent
        };
        let through_inv = if let AdValue::Value(inv) = tangents.inv {
            let inv = self.wide(builder, inv)?;
            let centered = self.centered(builder)?;
            AdValue::Value(mul(builder, centered, inv)?)
        } else {
            AdValue::Absent
        };
        Ok(add_ad_values(builder, through_centered, through_inv)?)
    }

    /// The cotangents of `x`, `mean` and `inv` from the cotangent of `xhat`:
    /// `(bar * inv, -sum(bar * inv), sum(bar * c))`.
    fn xhat_cotangent<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        bar: V,
        active: ActiveRow,
    ) -> Result<RowAd<V>> {
        let mut out = RowAd::absent();
        if active.x || active.mean {
            let inv = self.wide(builder, self.inv)?;
            let scaled = mul(builder, bar, inv)?;
            if active.x {
                out.x = AdValue::Value(scaled);
            }
            if active.mean {
                let sum = self.sum_row(builder, scaled)?;
                out.mean = AdValue::Value(neg(builder, sum)?);
            }
        }
        if active.inv {
            let centered = self.centered(builder)?;
            let product = mul(builder, bar, centered)?;
            out.inv = AdValue::Value(self.sum_row(builder, product)?);
        }
        Ok(out)
    }
}

/// Tangents or cotangents of the operands of a [`Row`].
#[derive(Clone, Copy)]
struct RowAd<V> {
    x: AdValue<V>,
    mean: AdValue<V>,
    inv: AdValue<V>,
}

impl<V> RowAd<V> {
    fn absent() -> Self {
        Self {
            x: AdValue::Absent,
            mean: AdValue::Absent,
            inv: AdValue::Absent,
        }
    }
}

/// Which operands of a [`Row`] need a cotangent.
#[derive(Clone, Copy)]
struct ActiveRow {
    x: bool,
    mean: bool,
    inv: bool,
}

impl ActiveRow {
    fn any(self) -> bool {
        self.x || self.mean || self.inv
    }
}

fn mul<E: AdEmitter>(builder: &mut E, lhs: E::Value, rhs: E::Value) -> Result<E::Value> {
    Ok(builder.add_op(CoreSemanticOp::Mul, &[lhs, rhs])?[0])
}

fn sub<E: AdEmitter>(builder: &mut E, lhs: E::Value, rhs: E::Value) -> Result<E::Value> {
    Ok(builder.add_op(CoreSemanticOp::Sub, &[lhs, rhs])?[0])
}

fn add<E: AdEmitter>(builder: &mut E, lhs: E::Value, rhs: E::Value) -> Result<E::Value> {
    Ok(builder.add_op(CoreSemanticOp::Add, &[lhs, rhs])?[0])
}

fn neg<E: AdEmitter>(builder: &mut E, value: E::Value) -> Result<E::Value> {
    Ok(builder.add_op(CoreSemanticOp::Neg, &[value])?[0])
}

/// One `NormRow` node, its outputs, and which affine parameters it has.
pub(super) struct NormForward<V> {
    row: Row<V>,
    weight: bool,
    bias: bool,
}

impl<V: Copy + Eq + std::hash::Hash> NormForward<V> {
    pub(super) fn new(
        axis: usize,
        center: bool,
        (weight, bias): (bool, bool),
        primal_inputs: &[V],
        primal_outputs: &[V],
    ) -> Self {
        Self {
            row: Row {
                axis,
                x: primal_inputs[0],
                mean: center.then(|| primal_outputs[1]),
                inv: primal_outputs[1 + usize::from(center)],
            },
            weight,
            bias,
        }
    }

    /// Positions of `weight` and `bias` among the node's inputs.
    fn params(&self) -> (Option<usize>, Option<usize>) {
        (
            self.weight.then_some(1),
            self.bias.then_some(1 + usize::from(self.weight)),
        )
    }

    /// Tangents of `y[, mean], inv`.
    pub(super) fn linearize<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        primal_inputs: &[V],
        tangents: &[AdValue<V>],
    ) -> Result<Vec<AdValue<V>>> {
        let role = SemanticTransformRole::Jvp;
        let row = &self.row;
        let (weight, bias) = self.params();
        let mut output = AdValue::Absent;
        let mut mean = AdValue::Absent;
        let mut inv = AdValue::Absent;
        if let AdValue::Value(tangent) = tangents[0] {
            let mut direct = row.projected_transpose(builder, tangent, role)?;
            if let Some(index) = weight {
                let weight = row.along_axis(builder, primal_inputs[index])?;
                direct = mul(builder, direct, weight)?;
            }
            output = AdValue::Value(direct);
            if row.mean.is_some() {
                let sum = row.sum_row(builder, tangent)?;
                mean = AdValue::Value(row.over_count(builder, sum, role)?);
            }
            let centered_tangent = row.centered_like(builder, tangent, role)?;
            let centered = row.centered(builder)?;
            let product = mul(builder, centered, centered_tangent)?;
            let sum = row.sum_row(builder, product)?;
            let scaled = row.inv_cubed_over_count(builder, sum, role)?;
            inv = AdValue::Value(neg(builder, scaled)?);
        }
        if let Some(AdValue::Value(tangent)) = weight.map(|index| tangents[index]) {
            let tangent = row.along_axis(builder, tangent)?;
            let centered = row.centered(builder)?;
            let wide = row.wide(builder, row.inv)?;
            let xhat = mul(builder, centered, wide)?;
            let term = AdValue::Value(mul(builder, xhat, tangent)?);
            output = add_ad_values(builder, output, term)?;
        }
        if let Some(AdValue::Value(tangent)) = bias.map(|index| tangents[index]) {
            let term = AdValue::Value(row.along_axis(builder, tangent)?);
            output = add_ad_values(builder, output, term)?;
        }
        let mut outputs = vec![output];
        if row.mean.is_some() {
            outputs.push(mean);
        }
        outputs.push(inv);
        Ok(outputs)
    }

    /// Cotangents of `x[, weight][, bias]`.
    pub(super) fn vjp<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        primal_inputs: &[V],
        cotangents: &[AdValue<V>],
        active: &[bool],
    ) -> Result<Vec<AdValue<V>>> {
        let role = SemanticTransformRole::Vjp;
        let row = &self.row;
        let (weight, bias) = self.params();
        let mut gradients = vec![AdValue::Absent; primal_inputs.len()];
        if let AdValue::Value(cotangent) = cotangents[0] {
            if active[0] {
                let weight = weight.map(|index| primal_inputs[index]);
                gradients[0] = AdValue::Value(row.vjp_input_node(builder, cotangent, weight)?);
            }
            let wants = |index: Option<usize>| index.is_some_and(|index| active[index]);
            let (dweight, dbias) =
                row.vjp_params_node(builder, cotangent, wants(weight), wants(bias))?;
            if let Some(index) = weight {
                gradients[index] = dweight;
            }
            if let Some(index) = bias {
                gradients[index] = dbias;
            }
        }
        if active[0] {
            if let (Some(_), AdValue::Value(bar)) = (row.mean, cotangents[1]) {
                let scaled = row.over_count(builder, bar, role)?;
                let term = AdValue::Value(row.wide(builder, scaled)?);
                gradients[0] = add_ad_values(builder, gradients[0], term)?;
            }
            if let AdValue::Value(bar) = cotangents[1 + usize::from(row.mean.is_some())] {
                let scaled = row.inv_cubed_over_count(builder, bar, role)?;
                let scaled = row.wide(builder, scaled)?;
                let centered = row.centered(builder)?;
                let centered = row.centered_like(builder, centered, role)?;
                let product = mul(builder, scaled, centered)?;
                let term = AdValue::Value(neg(builder, product)?);
                gradients[0] = add_ad_values(builder, gradients[0], term)?;
            }
        }
        normalize_all(builder, gradients, primal_inputs, active)
    }
}

/// `gradients[i]` in the shape of `primal_inputs[i]`.
fn normalize_all<E: AdEmitter>(
    builder: &mut E,
    gradients: Vec<AdValue<E::Value>>,
    primal_inputs: &[E::Value],
    active: &[bool],
) -> Result<Vec<AdValue<E::Value>>> {
    gradients
        .into_iter()
        .zip(primal_inputs)
        .zip(active)
        .map(|((gradient, &input), &active)| normalize_ad_value(builder, gradient, active, input))
        .collect()
}

/// One `NormRowVjpInput` or `NormRowVjpParams` node, whose leading inputs are
/// `x, dy[, mean], inv`.
pub(super) struct NormBackward<V> {
    row: Row<V>,
    dy: V,
    /// Input position of `inv`; `mean`, when present, is at 2.
    inv_index: usize,
}

impl<V: Copy + Eq + std::hash::Hash> NormBackward<V> {
    pub(super) fn new(axis: usize, center: bool, primal_inputs: &[V]) -> Self {
        let inv_index = 2 + usize::from(center);
        Self {
            row: Row {
                axis,
                x: primal_inputs[0],
                mean: center.then(|| primal_inputs[2]),
                inv: primal_inputs[inv_index],
            },
            dy: primal_inputs[1],
            inv_index,
        }
    }

    fn row_tangents(&self, tangents: &[AdValue<V>]) -> RowAd<V> {
        RowAd {
            x: tangents[0],
            mean: self.row.mean.map_or(AdValue::Absent, |_| tangents[2]),
            inv: tangents[self.inv_index],
        }
    }

    fn active_row(&self, active: &[bool]) -> ActiveRow {
        ActiveRow {
            x: active[0],
            mean: self.row.mean.is_some() && active[2],
            inv: active[self.inv_index],
        }
    }

    fn store_row(&self, gradients: &mut [AdValue<V>], row: RowAd<V>) {
        gradients[0] = row.x;
        if self.row.mean.is_some() {
            gradients[2] = row.mean;
        }
        gradients[self.inv_index] = row.inv;
    }

    fn xhat<E: AdEmitter<Value = V>>(&self, builder: &mut E) -> Result<V> {
        let centered = self.row.centered(builder)?;
        let inv = self.row.wide(builder, self.row.inv)?;
        mul(builder, centered, inv)
    }

    /// `g = dy * weight`, in the shape of `x`.
    fn weighted<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        value: V,
        weight: Option<V>,
    ) -> Result<V> {
        match weight {
            Some(weight) => {
                let weight = self.row.along_axis(builder, weight)?;
                mul(builder, value, weight)
            }
            None => Ok(value),
        }
    }

    /// `g_c - M(g_c)` with `g_c = g - xhat * s2` (without `M(g_c)` for
    /// `rms_norm`).
    fn projected<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        g: V,
        xhat: V,
        s2: V,
        role: SemanticTransformRole,
    ) -> Result<V> {
        let along = mul(builder, xhat, s2)?;
        let corrected = sub(builder, g, along)?;
        self.row.centered_like(builder, corrected, role)
    }

    /// Tangent of the input VJP `P(dy * weight)`.
    pub(super) fn linearize_input<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        weight: Option<V>,
        tangents: &[AdValue<V>],
    ) -> Result<AdValue<V>> {
        let role = SemanticTransformRole::Jvp;
        let row = &self.row;
        // Linear in `g`: one more row VJP.
        let mut output = match tangents[1] {
            AdValue::Value(tangent) => {
                AdValue::Value(row.vjp_input_node(builder, tangent, weight)?)
            }
            AdValue::Absent => AdValue::Absent,
        };
        if weight.is_some()
            && let AdValue::Value(tangent) = tangents[self.inv_index + 1]
        {
            let term = AdValue::Value(row.vjp_input_node(builder, self.dy, Some(tangent))?);
            output = add_ad_values(builder, output, term)?;
        }
        let row_tangents = self.row_tangents(tangents);
        let xhat_tangent = row.xhat_tangent(builder, &row_tangents)?;
        let AdValue::Value(xhat_tangent) = xhat_tangent else {
            return Ok(output);
        };
        let g = self.weighted(builder, self.dy, weight)?;
        let xhat = self.xhat(builder)?;
        let product = mul(builder, g, xhat)?;
        let s2 = row.wide_mean(builder, product, role)?;
        // `-inv * C(xhat_t * s2 + xhat * M(g * xhat_t))`
        let first = mul(builder, xhat_tangent, s2)?;
        let product = mul(builder, g, xhat_tangent)?;
        let mean = row.wide_mean(builder, product, role)?;
        let second = mul(builder, xhat, mean)?;
        let sum = add(builder, first, second)?;
        let sum = row.centered_like(builder, sum, role)?;
        let inv = row.wide(builder, row.inv)?;
        let scaled = mul(builder, inv, sum)?;
        let term = AdValue::Value(neg(builder, scaled)?);
        output = add_ad_values(builder, output, term)?;
        if let AdValue::Value(tangent) = row_tangents.inv {
            let residual = self.projected(builder, g, xhat, s2, role)?;
            let tangent = row.wide(builder, tangent)?;
            let term = AdValue::Value(mul(builder, tangent, residual)?);
            output = add_ad_values(builder, output, term)?;
        }
        Ok(output)
    }

    /// Cotangents of the inputs of the input VJP `P(dy * weight)`.
    pub(super) fn vjp_input<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        weight: Option<V>,
        primal_inputs: &[V],
        cotangent: AdValue<V>,
        active: &[bool],
    ) -> Result<Vec<AdValue<V>>> {
        let role = SemanticTransformRole::Vjp;
        let row = &self.row;
        let mut gradients = vec![AdValue::Absent; primal_inputs.len()];
        let AdValue::Value(u) = cotangent else {
            return Ok(gradients);
        };
        let weight_active = weight.is_some() && active[self.inv_index + 1];
        if active[1] || weight_active {
            // `P` is symmetric only when `mean(xhat) = 0`, so the cotangent
            // of `g` is the transpose `J(u)`, not `P(u)`.
            let bar = row.projected_transpose(builder, u, role)?;
            if active[1] {
                gradients[1] = AdValue::Value(self.weighted(builder, bar, weight)?);
            }
            if weight_active {
                let product = mul(builder, bar, self.dy)?;
                gradients[self.inv_index + 1] = AdValue::Value(row.sum_rows(builder, product)?);
            }
        }
        let active_row = self.active_row(active);
        if active_row.any() {
            let g = self.weighted(builder, self.dy, weight)?;
            let xhat = self.xhat(builder)?;
            let product = mul(builder, g, xhat)?;
            let s2 = row.wide_mean(builder, product, role)?;
            let inv = row.wide(builder, row.inv)?;
            let u_c = row.centered_like(builder, u, role)?;
            let v = mul(builder, u_c, inv)?;
            // `xhat_bar = -(v * s2 + g * M(v * xhat))`
            let first = mul(builder, v, s2)?;
            let product = mul(builder, v, xhat)?;
            let mean = row.wide_mean(builder, product, role)?;
            let second = mul(builder, g, mean)?;
            let sum = add(builder, first, second)?;
            let bar = neg(builder, sum)?;
            let mut row_bars = row.xhat_cotangent(builder, bar, active_row)?;
            if active_row.inv {
                let residual = self.projected(builder, g, xhat, s2, role)?;
                let product = mul(builder, u, residual)?;
                let direct = AdValue::Value(row.sum_row(builder, product)?);
                row_bars.inv = add_ad_values(builder, row_bars.inv, direct)?;
            }
            self.store_row(&mut gradients, row_bars);
        }
        normalize_all(builder, gradients, primal_inputs, active)
    }

    /// Tangents of `[dweight][, dbias]`.
    pub(super) fn linearize_params<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        (weight, bias): (bool, bool),
        tangents: &[AdValue<V>],
    ) -> Result<Vec<AdValue<V>>> {
        let row = &self.row;
        let (mut dweight, dbias) = match tangents[1] {
            AdValue::Value(tangent) => row.vjp_params_node(builder, tangent, weight, bias)?,
            AdValue::Absent => (AdValue::Absent, AdValue::Absent),
        };
        if weight
            && let AdValue::Value(tangent) =
                row.xhat_tangent(builder, &self.row_tangents(tangents))?
        {
            let product = mul(builder, self.dy, tangent)?;
            let term = AdValue::Value(row.sum_rows(builder, product)?);
            dweight = add_ad_values(builder, dweight, term)?;
        }
        Ok(weight
            .then_some(dweight)
            .into_iter()
            .chain(bias.then_some(dbias))
            .collect())
    }

    /// Cotangents of the inputs of the parameter VJP.
    pub(super) fn vjp_params<E: AdEmitter<Value = V>>(
        &self,
        builder: &mut E,
        (weight, bias): (bool, bool),
        primal_inputs: &[V],
        cotangents: &[AdValue<V>],
        active: &[bool],
    ) -> Result<Vec<AdValue<V>>> {
        let row = &self.row;
        let mut gradients = vec![AdValue::Absent; primal_inputs.len()];
        if weight && let AdValue::Value(bar) = cotangents[0] {
            let bar = row.along_axis(builder, bar)?;
            if active[1] {
                let xhat = self.xhat(builder)?;
                gradients[1] = AdValue::Value(mul(builder, bar, xhat)?);
            }
            let active_row = self.active_row(active);
            if active_row.any() {
                let xhat_bar = mul(builder, bar, self.dy)?;
                let row_bars = row.xhat_cotangent(builder, xhat_bar, active_row)?;
                self.store_row(&mut gradients, row_bars);
            }
        }
        if bias
            && active[1]
            && let AdValue::Value(bar) = cotangents[usize::from(weight)]
        {
            let term = AdValue::Value(row.along_axis(builder, bar)?);
            gradients[1] = add_ad_values(builder, gradients[1], term)?;
        }
        normalize_all(builder, gradients, primal_inputs, active)
    }
}
