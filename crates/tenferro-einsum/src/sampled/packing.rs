use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub(super) enum Packing {
    Uniform {
        order: Vec<usize>,
        restore: Vec<usize>,
    },
    Bucketed(BucketedRows),
}

#[derive(Clone, Debug)]
pub(super) struct Bucket {
    pub(super) matrices: Vec<usize>,
    pub(super) order: Vec<usize>,
    pub(super) width: usize,
}

#[derive(Clone, Debug)]
pub(super) struct BucketedRows {
    pub(super) buckets: Vec<Bucket>,
    pub(super) restore: Vec<usize>,
    /// Vector extent after appending one zero column, when a bucket needs it.
    pub(super) padded_vector_count: Option<usize>,
}

impl BucketedRows {
    /// Logical temporaries within the step, excluding input slots and the tape.
    pub(super) fn held(&self, l: usize, lr: usize, r: usize) -> Option<usize> {
        let padded = l.checked_mul(self.padded_vector_count.unwrap_or(0))?;
        let mut pieces = 0usize;
        let mut peak = padded;
        for bucket in &self.buckets {
            let a = lr.checked_mul(bucket.matrices.len())?;
            let x = l.checked_mul(bucket.order.len())?;
            let y = r.checked_mul(bucket.order.len())?;
            // Each reshape holds both handles, even when they share storage.
            let scratch = a
                .checked_add(x.checked_mul(2)?)?
                .max(a.checked_add(x)?.checked_add(y)?)
                .max(y.checked_mul(2)?);
            peak = peak.max(padded.checked_add(pieces)?.checked_add(scratch)?);
            pieces = pieces.checked_add(y)?;
        }
        let restored = r.checked_mul(self.restore.len())?;
        Some(
            peak.max(pieces.checked_mul(2)?)
                .max(pieces.checked_add(restored)?),
        )
    }
}

/// The input pairs are unique and sorted by the right row. Each left row is
/// below `vectors`, the prepared extent of the vector operand's row axis.
pub(super) fn choose(
    left: &[usize],
    right: &[usize],
    vectors: usize,
    groups: usize,
    max_slots: usize,
) -> Option<Packing> {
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
    if slots > max_slots {
        return None;
    }
    let padding_limit = pairs.checked_mul(2)?;
    if slots > padding_limit {
        return bucketed(left, &counts, vectors, max_slots.min(padding_limit))
            .map(Packing::Bucketed);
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
        order.resize(packed_start + width, vectors);
        start = end;
    }
    Some(Packing::Uniform { order, restore })
}

fn bucketed(left: &[usize], counts: &[usize], vectors: usize, cap: usize) -> Option<BucketedRows> {
    let mut classes = BTreeMap::<u32, Vec<usize>>::new();
    let mut row_ranges = Vec::with_capacity(counts.len());
    let mut start = 0usize;
    for (matrix, &count) in counts.iter().enumerate() {
        let end = start.checked_add(count)?;
        // INVARIANT: choose rejects zero counts. Group by ceil(log2(count)).
        let class = usize::BITS - (count - 1).leading_zeros();
        classes.entry(class).or_default().push(matrix);
        row_ranges.push(start..end);
        start = end;
    }
    // Each bucket's matrix gather can scatter its cotangent into the full
    // restricted stack. Require those writes to be fewer than the generic
    // step's per-pair matrix gathers, before materializing bucket indices.
    if classes.len() < 2 || classes.len().checked_mul(counts.len())? >= left.len() {
        return None;
    }

    let mut buckets = Vec::with_capacity(classes.len());
    let mut offset = 0usize;
    for matrices in classes.into_values() {
        let width = matrices
            .iter()
            .map(|&matrix| row_ranges[matrix].len())
            .max()?;
        let slots = width.checked_mul(matrices.len())?;
        let next = offset.checked_add(slots)?;
        if next > cap {
            return None;
        }
        let mut order = Vec::new();
        order.try_reserve_exact(slots).ok()?;
        // INVARIANT: Each matrix is visited once with a nonempty range in left.
        // Its row fits within width and its packed columns are bounded by next.
        for &matrix in &matrices {
            let range = &mut row_ranges[matrix];
            let indices = &left[range.clone()];
            let packed_start = order.len();
            let column = offset + packed_start;
            order.extend_from_slice(indices);
            order.resize(packed_start + width, vectors);
            *range = column..column + indices.len();
        }
        buckets.push(Bucket {
            matrices,
            order,
            width,
        });
        offset = next;
    }

    let padded_vector_count = if offset > left.len() {
        let extent = vectors.checked_add(1)?;
        if extent > cap {
            return None;
        }
        Some(extent)
    } else {
        None
    };

    // The ranges now address real packed columns in the original matrix order.
    let mut restore = Vec::new();
    restore.try_reserve_exact(left.len()).ok()?;
    for range in row_ranges {
        restore.extend(range);
    }
    Some(BucketedRows {
        buckets,
        restore,
        padded_vector_count,
    })
}

#[cfg(test)]
fn maps(
    left: &[usize],
    right: &[usize],
    groups: usize,
    max_slots: usize,
    vectors: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    match choose(left, right, vectors, groups, max_slots)? {
        Packing::Uniform { order, restore } => Some((order, restore)),
        Packing::Bucketed(_) => None,
    }
}

#[cfg(test)]
mod tests;
