//! Array API predicates, truth reductions, scalar-bound clamp and shape helpers
//! shared by the concrete-session, traced and eager surfaces (#3295).
//!
//! Everything here composes existing primitives, so no backend gains a kernel
//! and differentiation follows from the recorded operations.
//!
//! Like [`super`], this module is public only for `tenferro-ad`.

use tenferro_tensor::{normalize_axis, CompareDir, DType, Error};

use super::{CompositeBinary, CompositeOps, CompositeReduce};

/// The extra primitives the Array API composites emit.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::composite::CompositeArrayOps;
///
/// fn uses_composites<O: CompositeArrayOps>(_ops: &mut O) {}
/// ```
pub trait CompositeArrayOps: CompositeOps {
    /// Elementwise magnitude (real for complex input).
    #[doc(hidden)]
    fn abs(&mut self, value: &Self::Value) -> Result<Self::Value, Self::Error>;

    /// Compare with broadcasting, producing `Bool`.
    #[doc(hidden)]
    fn compare_values(
        &mut self,
        lhs: &Self::Value,
        rhs: &Self::Value,
        dir: CompareDir,
    ) -> Result<Self::Value, Self::Error>;

    /// Select `on_true` where `condition` holds, else `on_false`, with broadcasting.
    #[doc(hidden)]
    fn select_values(
        &mut self,
        condition: &Self::Value,
        on_true: &Self::Value,
        on_false: &Self::Value,
    ) -> Result<Self::Value, Self::Error>;

    /// Convert to `to`.
    #[doc(hidden)]
    fn cast(&mut self, value: &Self::Value, to: DType) -> Result<Self::Value, Self::Error>;

    /// Clamp with broadcasting bounds.
    #[doc(hidden)]
    fn clamp_values(
        &mut self,
        value: &Self::Value,
        lower: &Self::Value,
        upper: &Self::Value,
    ) -> Result<Self::Value, Self::Error>;
}

/// Predicates are defined for numeric dtypes only.
fn require_numeric(op: &'static str, dtype: DType) -> Result<(), Error> {
    if matches!(dtype, DType::Bool | DType::External(_)) {
        Err(Error::unsupported_dtype(
            op,
            dtype,
            format!("{op} is defined for numeric tensors"),
        ))
    } else {
        Ok(())
    }
}

fn require_bool(op: &'static str, dtype: DType) -> Result<(), Error> {
    if dtype == DType::Bool {
        Ok(())
    } else {
        Err(Error::unsupported_dtype(
            op,
            dtype,
            format!("{op} reduces Bool tensors; compare the input first"),
        ))
    }
}

/// `x != x`, per element; a complex value is NaN when either component is.
#[doc(hidden)]
pub fn isnan<O: CompositeArrayOps>(ops: &mut O, x: &O::Value) -> Result<O::Value, O::Error> {
    require_numeric("isnan", ops.dtype(x))?;
    let equal = ops.compare_values(x, x, CompareDir::Eq)?;
    let no = ops.scalar(DType::Bool, 0.0)?;
    let yes = ops.scalar(DType::Bool, 1.0)?;
    ops.select_values(&equal, &no, &yes)
}

/// `x - x == 0`: true exactly when every component is finite.
#[doc(hidden)]
pub fn isfinite<O: CompositeArrayOps>(ops: &mut O, x: &O::Value) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    require_numeric("isfinite", dtype)?;
    let difference = ops.binary(CompositeBinary::Sub, x, x)?;
    let zero = ops.scalar(dtype, 0.0)?;
    ops.compare_values(&difference, &zero, CompareDir::Eq)
}

/// True when any component is infinite.
///
/// The magnitude of `(inf, nan)` is `inf`. Two large finite components can also
/// overflow the magnitude to `inf`, so finite elements are excluded.
#[doc(hidden)]
pub fn isinf<O: CompositeArrayOps>(ops: &mut O, x: &O::Value) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    require_numeric("isinf", dtype)?;
    let real = match dtype {
        DType::F32 | DType::C32 => DType::F32,
        DType::F64 | DType::C64 => DType::F64,
        // An integer is never infinite, and `isnan` is all false for it.
        _ => return isnan(ops, x),
    };
    let magnitude = ops.abs(x)?;
    let infinity = ops.scalar(real, f64::INFINITY)?;
    let infinite = ops.compare_values(&magnitude, &infinity, CompareDir::Eq)?;
    let finite = isfinite(ops, x)?;
    let no = ops.scalar(DType::Bool, 0.0)?;
    ops.select_values(&finite, &no, &infinite)
}

/// Whether any element over `axes` (normalized) is true; false when empty.
#[doc(hidden)]
pub fn any<O: CompositeArrayOps>(
    ops: &mut O,
    x: &O::Value,
    axes: &[usize],
) -> Result<O::Value, O::Error> {
    require_bool("any", ops.dtype(x))?;
    let mut count = ops.cast(x, DType::I64)?;
    if !axes.is_empty() {
        count = ops.reduce(CompositeReduce::Sum, &count, axes)?;
    }
    let zero = ops.scalar(DType::I64, 0.0)?;
    ops.compare_values(&count, &zero, CompareDir::Gt)
}

/// Whether every element over `axes` (normalized) is true; true when empty.
#[doc(hidden)]
pub fn all<O: CompositeArrayOps>(
    ops: &mut O,
    x: &O::Value,
    axes: &[usize],
) -> Result<O::Value, O::Error> {
    require_bool("all", ops.dtype(x))?;
    let zero = ops.scalar(DType::I64, 0.0)?;
    let one = ops.scalar(DType::I64, 1.0)?;
    let mut false_count = ops.select_values(x, &zero, &one)?;
    if !axes.is_empty() {
        false_count = ops.reduce(CompositeReduce::Sum, &false_count, axes)?;
    }
    ops.compare_values(&false_count, &zero, CompareDir::Eq)
}

/// `clamp` with host scalar bounds converted to the input dtype.
#[doc(hidden)]
pub fn clamp_scalar<O: CompositeArrayOps>(
    ops: &mut O,
    x: &O::Value,
    lower: f64,
    upper: f64,
) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    super::require_real_float("clamp_scalar", dtype)?;
    let lower = ops.scalar(dtype, lower)?;
    let upper = ops.scalar(dtype, upper)?;
    ops.clamp_values(x, &lower, &upper)
}

/// Normalize signed `axes` against `rank`, rejecting repeats.
fn normalize(op: &'static str, axes: &[isize], rank: usize) -> Result<Vec<usize>, Error> {
    let mut out = Vec::with_capacity(axes.len());
    for &axis in axes {
        let axis = normalize_axis(axis, rank).map_err(|e| Error::validation(op, e))?;
        if out.contains(&axis) {
            return Err(Error::duplicate_axis(op, axis, "axes"));
        }
        out.push(axis);
    }
    Ok(out)
}

/// The shape of a reduction over `axes` that keeps the reduced axes as `1`.
#[doc(hidden)]
pub fn keepdims_shape(
    op: &'static str,
    shape: &[usize],
    axes: Option<&[isize]>,
) -> Result<Vec<usize>, Error> {
    let Some(axes) = axes else {
        return Ok(vec![1; shape.len()]);
    };
    let mut out = shape.to_vec();
    for axis in normalize(op, axes, shape.len())? {
        out[axis] = 1;
    }
    Ok(out)
}

/// The shape with a new axis of length `1` at each of `axes` of the result.
#[doc(hidden)]
pub fn expand_dims_shape(shape: &[usize], axes: &[isize]) -> Result<Vec<usize>, Error> {
    let rank = shape.len() + axes.len();
    let new = normalize("expand_dims", axes, rank)?;
    let mut old = shape.iter().copied();
    Ok((0..rank)
        .map(|axis| {
            if new.contains(&axis) {
                1
            } else {
                // INVARIANT: `rank - new.len()` positions take one old extent each.
                old.next().unwrap_or(1)
            }
        })
        .collect())
}

/// The shape without the listed axes, each of which must have length `1`.
#[doc(hidden)]
pub fn squeeze_shape(shape: &[usize], axes: &[isize]) -> Result<Vec<usize>, Error> {
    let removed = normalize("squeeze", axes, shape.len())?;
    if let Some(&axis) = removed.iter().find(|&&axis| shape[axis] != 1) {
        let mut expected = shape.to_vec();
        expected[axis] = 1;
        return Err(Error::shape_mismatch("squeeze", expected, shape.to_vec()));
    }
    Ok(shape
        .iter()
        .enumerate()
        .filter(|(axis, _)| !removed.contains(axis))
        .map(|(_, &extent)| extent)
        .collect())
}

/// The permutation that moves axes `source[i]` to positions `destination[i]`,
/// keeping the other axes in order.
#[doc(hidden)]
pub fn moveaxis_perm(
    rank: usize,
    source: &[isize],
    destination: &[isize],
) -> Result<Vec<isize>, Error> {
    let source = normalize("moveaxis", source, rank)?;
    let destination = normalize("moveaxis", destination, rank)?;
    if source.len() != destination.len() {
        return Err(Error::shape_mismatch(
            "moveaxis",
            vec![source.len()],
            vec![destination.len()],
        ));
    }
    let mut order: Vec<usize> = (0..rank).filter(|axis| !source.contains(axis)).collect();
    let mut moves: Vec<(usize, usize)> = destination.into_iter().zip(source).collect();
    moves.sort_unstable();
    for (to, from) in moves {
        order.insert(to, from);
    }
    // INVARIANT: every entry is below `rank`, a tensor rank.
    Ok(order.into_iter().map(|axis| axis as isize).collect())
}

#[cfg(test)]
mod tests;
