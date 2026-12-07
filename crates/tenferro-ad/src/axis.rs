use crate::error::{Error, Result};

/// Normalize one signed axis of an eager operation (#2552 §3.2) through the
/// shared `tenferro_tensor::normalize_axis`.
pub(crate) fn normalize_existing_axis(op: &'static str, axis: isize, rank: usize) -> Result<usize> {
    tenferro_tensor::normalize_axis(axis, rank)
        .map_err(|e| Error::TensorRuntime(tenferro_tensor::Error::validation(op, e)))
}

/// Normalize a signed axis list of an eager operation, keeping its order.
/// Duplicates are left to the operation's own validation.
pub(crate) fn normalize_existing_axes(
    op: &'static str,
    axes: &[isize],
    rank: usize,
) -> Result<Vec<usize>> {
    axes.iter()
        .map(|&axis| normalize_existing_axis(op, axis, rank))
        .collect()
}

/// A normalized axis as the signed form of the public eager methods.
pub(crate) fn signed_axis(axis: usize) -> Result<isize> {
    isize::try_from(axis)
        .map_err(|_| Error::Internal(format!("normalized axis {axis} does not fit isize")))
}

pub(crate) fn normalize_insert_axis(op: &'static str, axis: isize, rank: usize) -> Result<usize> {
    let insert_rank = rank
        .checked_add(1)
        .ok_or_else(|| tenferro_tensor::Error::axis_out_of_bounds(op, axis.unsigned_abs(), rank))?;
    let normalized = if axis >= 0 {
        axis as usize
    } else {
        insert_rank
            .checked_sub(axis.unsigned_abs())
            .ok_or_else(|| {
                tenferro_tensor::Error::axis_out_of_bounds(op, axis.unsigned_abs(), insert_rank)
            })?
    };
    if normalized > rank {
        return Err(tenferro_tensor::Error::axis_out_of_bounds(
            op,
            axis.unsigned_abs(),
            insert_rank,
        )
        .into());
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::{normalize_existing_axis, normalize_insert_axis};

    #[test]
    fn axis_normalization_handles_ranks_larger_than_isize_max() {
        assert_eq!(normalize_existing_axis("test", 0, usize::MAX).unwrap(), 0);
        assert_eq!(
            normalize_existing_axis("test", -1, usize::MAX).unwrap(),
            usize::MAX - 1
        );
        assert_eq!(
            normalize_insert_axis("test", -1, usize::MAX - 1).unwrap(),
            usize::MAX - 1
        );
        assert!(normalize_insert_axis("test", -1, usize::MAX).is_err());
    }
}
