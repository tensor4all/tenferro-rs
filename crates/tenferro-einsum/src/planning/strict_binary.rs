use crate::util::{LabelHash, LabelMap};

use crate::util::compute_output_shape;
use crate::{Error, Result as EinsumResult};

/// Narrow lowering plan for the bridge-equivalent binary GEMM path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StrictBinaryLoweringPlan {
    pub(crate) size_dict: LabelMap<usize>,
    pub(crate) output_shape: Vec<usize>,
    pub(crate) lhs_free_labels: Vec<u32>,
    pub(crate) rhs_free_labels: Vec<u32>,
    pub(crate) contract_labels: Vec<u32>,
    pub(crate) lhs_perm: Vec<usize>,
    pub(crate) rhs_perm: Vec<usize>,
    pub(crate) lhs_matrix_dims: Vec<usize>,
    pub(crate) rhs_matrix_dims: Vec<usize>,
    pub(crate) canonical_output_dims: Vec<usize>,
    pub(crate) output_perm: Vec<usize>,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

fn product(dims: &[usize], label: &'static str) -> crate::Result<usize> {
    if dims.is_empty() {
        return Ok(1);
    }
    dims.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            Error::planning(format!(
                "dimension product overflow while fusing {label} dimensions {dims:?}"
            ))
        })
    })
}

fn positions_if_unique(labels: &[u32]) -> Option<LabelMap<usize>> {
    let mut positions = LabelMap::with_capacity_and_hasher(labels.len(), LabelHash::default());
    for (axis, &label) in labels.iter().enumerate() {
        if positions.insert(label, axis).is_some() {
            return None;
        }
    }
    Some(positions)
}

fn compile_strict_binary_lowering_plan_from_parts(
    lhs_labels: &[u32],
    rhs_labels: &[u32],
    out_labels: &[u32],
    lhs_dims: &[usize],
    rhs_dims: &[usize],
    size_dict: &LabelMap<usize>,
) -> EinsumResult<Option<StrictBinaryLoweringPlan>> {
    let output_shape = compute_output_shape(out_labels, size_dict)?;

    let Some(lhs_positions) = positions_if_unique(lhs_labels) else {
        return Ok(None);
    };
    let Some(rhs_positions) = positions_if_unique(rhs_labels) else {
        return Ok(None);
    };
    if positions_if_unique(out_labels).is_none() {
        return Ok(None);
    }

    let lhs_free_labels: Vec<u32> = lhs_labels
        .iter()
        .copied()
        .filter(|label| !rhs_positions.contains_key(label))
        .collect();
    let rhs_free_labels: Vec<u32> = rhs_labels
        .iter()
        .copied()
        .filter(|label| !lhs_positions.contains_key(label))
        .collect();
    let contract_labels: Vec<u32> = lhs_labels
        .iter()
        .copied()
        .filter(|label| rhs_positions.contains_key(label))
        .collect();

    if contract_labels
        .iter()
        .any(|label| out_labels.contains(label))
    {
        return Ok(None);
    }

    let canonical_output_labels: Vec<u32> = lhs_free_labels
        .iter()
        .chain(rhs_free_labels.iter())
        .copied()
        .collect();
    if out_labels.len() != canonical_output_labels.len() {
        return Ok(None);
    }
    if !out_labels
        .iter()
        .all(|label| canonical_output_labels.contains(label))
    {
        return Ok(None);
    }

    let lhs_free_axes: Vec<usize> = lhs_free_labels
        .iter()
        .map(|label| lhs_positions[label])
        .collect();
    let rhs_free_axes: Vec<usize> = rhs_free_labels
        .iter()
        .map(|label| rhs_positions[label])
        .collect();
    let contract_axes_lhs: Vec<usize> = contract_labels
        .iter()
        .map(|label| lhs_positions[label])
        .collect();
    let contract_axes_rhs: Vec<usize> = contract_labels
        .iter()
        .map(|label| rhs_positions[label])
        .collect();

    let lhs_perm: Vec<usize> = lhs_free_axes
        .iter()
        .chain(contract_axes_lhs.iter())
        .copied()
        .collect();
    let rhs_perm: Vec<usize> = contract_axes_rhs
        .iter()
        .chain(rhs_free_axes.iter())
        .copied()
        .collect();

    let lhs_free_dims: Vec<usize> = lhs_free_axes.iter().map(|&axis| lhs_dims[axis]).collect();
    let rhs_free_dims: Vec<usize> = rhs_free_axes.iter().map(|&axis| rhs_dims[axis]).collect();
    let contract_dims: Vec<usize> = contract_axes_lhs
        .iter()
        .map(|&axis| lhs_dims[axis])
        .collect();
    if lhs_free_dims.contains(&0) || rhs_free_dims.contains(&0) || contract_dims.contains(&0) {
        return Ok(None);
    }

    let m = product(&lhs_free_dims, "left-free")?;
    let k = product(&contract_dims, "contracted")?;
    let n = product(&rhs_free_dims, "right-free")?;

    let lhs_matrix_dims = vec![m, k];
    let rhs_matrix_dims = vec![k, n];
    let canonical_output_dims: Vec<usize> = lhs_free_dims
        .iter()
        .chain(rhs_free_dims.iter())
        .copied()
        .collect();
    let output_perm: Vec<usize> = out_labels
        .iter()
        .map(|label| {
            canonical_output_labels
                .iter()
                .position(|candidate| candidate == label)
                .ok_or_else(|| {
                    Error::planning(format!("strict lowering: missing output label {label}"))
                })
        })
        .collect::<EinsumResult<_>>()?;

    Ok(Some(StrictBinaryLoweringPlan {
        size_dict: size_dict.clone(),
        output_shape,
        lhs_free_labels,
        rhs_free_labels,
        contract_labels,
        lhs_perm,
        rhs_perm,
        lhs_matrix_dims,
        rhs_matrix_dims,
        canonical_output_dims,
        output_perm,
        m,
        n,
        k,
    }))
}

pub(crate) fn compile_strict_binary_lowering_step_plan(
    subs_a: &[u32],
    subs_b: &[u32],
    subs_c: &[u32],
    size_dict: &LabelMap<usize>,
) -> EinsumResult<Option<StrictBinaryLoweringPlan>> {
    let shape_from_subs = |subs: &[u32]| -> EinsumResult<Vec<usize>> {
        subs.iter()
            .map(|label| {
                size_dict.get(label).copied().ok_or_else(|| {
                    Error::planning(format!(
                        "strict lowering: missing dimension for label {label}"
                    ))
                })
            })
            .collect()
    };

    let lhs_dims = shape_from_subs(subs_a)?;
    let rhs_dims = shape_from_subs(subs_b)?;
    compile_strict_binary_lowering_plan_from_parts(
        subs_a, subs_b, subs_c, &lhs_dims, &rhs_dims, size_dict,
    )
}
