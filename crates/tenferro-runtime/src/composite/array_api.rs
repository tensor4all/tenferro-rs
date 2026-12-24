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
