use crate::broadcast::{classify_sizes, ExtentPair};
use crate::syntax::subscripts::Subscripts;
use crate::{Error, Result};

/// Hasher for the `u32` einsum labels that key planning's maps and sets.
///
/// Planning hashes only small integer labels, which come from the caller's
/// subscripts and need no protection against adversarial collisions, so it
/// uses one multiply per key instead of `std`'s SipHash (#3111). No result
/// depends on iteration order: planning iterates labels from subscript slices
/// and uses the maps and sets only for lookup and membership.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LabelHasher(u64);

/// The multiplier of rustc's `FxHasher`: odd, with well-mixed high bits.
const LABEL_HASH_SEED: u64 = 0x517c_c1b7_2722_0a95;

impl std::hash::Hasher for LabelHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.add(u64::from(byte));
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.add(u64::from(value));
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.add(value as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

impl LabelHasher {
    fn add(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(LABEL_HASH_SEED);
    }
}

/// `BuildHasher` for [`LabelMap`] and [`LabelSet`].
pub(crate) type LabelHash = std::hash::BuildHasherDefault<LabelHasher>;
/// A map keyed by einsum label.
pub(crate) type LabelMap<V> = std::collections::HashMap<u32, V, LabelHash>;
/// A set of einsum labels.
pub(crate) type LabelSet = std::collections::HashSet<u32, LabelHash>;

/// Build a label -> size mapping from subscripts and input shapes.
pub(crate) fn build_size_dict(
    subscripts: &Subscripts,
    shapes: &[&[usize]],
    extra: Option<&LabelMap<usize>>,
) -> Result<LabelMap<usize>> {
    if subscripts.inputs.len() != shapes.len() {
        return Err(Error::planning(format!(
            "expected {} input shapes, got {}",
            subscripts.inputs.len(),
            shapes.len()
        )));
    }
    let mut size_dict: LabelMap<usize> = LabelMap::default();
    for (i, input_subs) in subscripts.inputs.iter().enumerate() {
        if input_subs.len() != shapes[i].len() {
            return Err(Error::planning(format!(
                "input {} has {} subscript labels but shape has {} dimensions",
                i,
                input_subs.len(),
                shapes[i].len()
            )));
        }
        let mut local_sizes = LabelMap::default();
        for (j, &label) in input_subs.iter().enumerate() {
            let size = shapes[i][j];
            if let Some(previous) = local_sizes.insert(label, size) {
                if previous != size {
                    return Err(Error::shape_mismatch("einsum", [previous], [size]));
                }
            }
            if let Some(existing) = size_dict.get_mut(&label) {
                match classify_sizes(*existing, size) {
                    ExtentPair::LhsSingleton => *existing = size,
                    ExtentPair::Equal | ExtentPair::RhsSingleton => {}
                    _ => return Err(Error::shape_mismatch("einsum", [*existing], [size])),
                }
            } else {
                size_dict.insert(label, size);
            }
        }
    }
    if let Some(sd) = extra {
        for (&label, &size) in sd {
            size_dict.entry(label).or_insert(size);
        }
    }
    Ok(size_dict)
}

/// Compute output shape from output subscripts and size dictionary.
pub(crate) fn compute_output_shape(
    output_subs: &[u32],
    size_dict: &LabelMap<usize>,
) -> Result<Vec<usize>> {
    output_subs
        .iter()
        .map(|&label| {
            size_dict
                .get(&label)
                .copied()
                .ok_or_else(|| Error::planning(format!("unknown size for label {label}")))
        })
        .collect()
}

/// Compute intermediate subscripts when contracting two operands.
/// Keeps labels from left/right that appear in the `needed` set.
pub(crate) fn intermediate_subs(
    subs_left: &[u32],
    subs_right: &[u32],
    needed: &LabelSet,
) -> Vec<u32> {
    let mut seen = LabelSet::default();
    let mut output = Vec::new();
    for &l in subs_left.iter().chain(subs_right.iter()) {
        if needed.contains(&l) && seen.insert(l) {
            output.push(l);
        }
    }
    output
}

/// Map each source label occurrence to a distinct matching target axis.
///
/// Repeated labels are occurrence-sensitive: mapping `["i", "j", "i"]` into
/// `["i", "i", "j"]` must use axes `[0, 2, 1]`, not `[0, 2, 0]`.
pub(crate) fn map_label_occurrences(
    source_labels: &[u32],
    target_labels: &[u32],
) -> Option<Vec<usize>> {
    let mut used = vec![false; target_labels.len()];
    source_labels
        .iter()
        .map(|label| {
            let axis = target_labels
                .iter()
                .enumerate()
                .find_map(|(axis, target)| (!used[axis] && target == label).then_some(axis))?;
            used[axis] = true;
            Some(axis)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::map_label_occurrences;

    #[test]
    fn label_occurrence_mapping_uses_each_target_axis_once() {
        assert_eq!(
            map_label_occurrences(
                &[b'i' as u32, b'j' as u32, b'i' as u32],
                &[b'i' as u32, b'i' as u32, b'j' as u32,]
            ),
            Some(vec![0, 2, 1])
        );
        assert_eq!(
            map_label_occurrences(
                &[b'i' as u32, b'i' as u32, b'i' as u32],
                &[b'i' as u32, b'i' as u32,]
            ),
            None
        );
    }
}
