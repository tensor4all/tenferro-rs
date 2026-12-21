/// Row indices for packing vectors by matrix and restoring pair order.
/// The input pairs are already unique and sorted by matrix.
pub(super) fn maps(
    left: &[usize],
    right: &[usize],
    groups: usize,
    max_slots: usize,
    zero_column: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let pairs = left.len();
    if groups == 0 || groups > pairs / 2 || right.len() != pairs || !right.is_sorted() {
        return None;
    }
    let mut counts = vec![0usize; groups];
    for &group in right {
        *counts.get_mut(group)? += 1;
    }
    if counts.contains(&0) {
        return None;
    }
    let width = *counts.iter().max()?;
    let slots = width.checked_mul(groups)?;
    if slots > max_slots || slots > pairs.checked_mul(2)? {
        return None;
    }

    let mut order = Vec::new();
    order.try_reserve_exact(slots).ok()?;
    let mut restore = Vec::with_capacity(pairs);
    let mut start = 0;
    // INVARIANT: counts are positive and sum to pairs, and each packed group
    // fits in its width, so these ranges stay within left and checked slots.
    for count in counts {
        let end = start + count;
        let packed_start = order.len();
        restore.extend(packed_start..packed_start + count);
        order.extend_from_slice(&left[start..end]);
        order.resize(packed_start + width, zero_column);
        start = end;
    }
    Some((order, restore))
}

#[cfg(test)]
mod tests;
