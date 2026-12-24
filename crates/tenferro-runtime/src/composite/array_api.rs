//! Array API `keepdims` and shape-helper rules shared by the concrete-session,
//! traced and eager surfaces (#3295).
//!
//! Each helper only computes a target shape or permutation for an existing
//! `reshape` or `transpose`, so no backend gains a kernel.
//!
//! Like [`super`], this module is public only for `tenferro-ad`.

use tenferro_tensor::{normalize_axis, Error};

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
///
/// Generic over the extent so that traced symbolic extents are carried through.
#[doc(hidden)]
pub fn expand_dims_shape<T: Clone + From<usize>>(
    shape: &[T],
    axes: &[isize],
) -> Result<Vec<T>, Error> {
    let rank = shape.len() + axes.len();
    let new = normalize("expand_dims", axes, rank)?;
    let mut old = shape.iter().cloned();
    Ok((0..rank)
        .map(|axis| {
            if new.contains(&axis) {
                T::from(1)
            } else {
                // INVARIANT: `rank - new.len()` positions take one old extent each.
                old.next().unwrap_or_else(|| T::from(1))
            }
        })
        .collect())
}

/// The axes that remain after removing the listed ones, each of which must be
/// known to have length `1`. `None` in `shape` is an extent unknown at this point.
#[doc(hidden)]
pub fn squeeze_kept_axes(shape: &[Option<usize>], axes: &[isize]) -> Result<Vec<usize>, Error> {
    for &axis in &normalize("squeeze", axes, shape.len())? {
        match shape[axis] {
            Some(1) => {}
            Some(extent) => {
                // Report the full shapes when every extent is known.
                let (expected, actual) = match shape.iter().copied().collect::<Option<Vec<_>>>() {
                    Some(actual) => {
                        let mut expected = actual.clone();
                        expected[axis] = 1;
                        (expected, actual)
                    }
                    None => (vec![1], vec![extent]),
                };
                return Err(Error::shape_mismatch("squeeze", expected, actual));
            }
            None => {
                return Err(Error::invalid_argument(
                    "squeeze",
                    "axes",
                    format!("axis {axis} has a symbolic extent, which is not known to be 1"),
                ));
            }
        }
    }
    let removed = normalize("squeeze", axes, shape.len())?;
    Ok((0..shape.len())
        .filter(|axis| !removed.contains(axis))
        .collect())
}

/// The shape without the listed axes, each of which must have length `1`.
#[doc(hidden)]
pub fn squeeze_shape(shape: &[usize], axes: &[isize]) -> Result<Vec<usize>, Error> {
    let known: Vec<Option<usize>> = shape.iter().copied().map(Some).collect();
    Ok(squeeze_kept_axes(&known, axes)?
        .into_iter()
        .map(|axis| shape[axis])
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
