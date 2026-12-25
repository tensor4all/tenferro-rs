//! Overwrite destinations for the concrete indexing family (#3361):
//! `gather_into`, `scatter_into`, `dynamic_slice_into`,
//! `dynamic_update_slice_into` and `take_along_axis_into`.
//!
//! Every result is compared with its allocating spelling across repeated
//! indices, batched gathers, offset slices, empty selections and each
//! operation's out-of-range behavior. Inputs and guarded destination regions
//! stay untouched, and invalid destinations or operands write nothing.

use std::collections::HashSet;
use std::marker::PhantomData;

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    AllocationDomainId, AllocationId, BackendStorage, Dest, ErrorKind, GatherConfig, MemoryKind,
    Placement, ScatterConfig, StorageBuffer, Tensor, TensorViewMut, TensorWrite, TypedTensor,
    TypedTensorViewMut,
};

use crate::CoreOps;

type TR<T> = Result<T, Box<dyn std::error::Error>>;

const GUARD: f64 = 99.5;

fn data(len: usize) -> Vec<f64> {
    (0..len).map(|i| i as f64 * 0.25 - 1.5).collect()
}

fn bits(t: &Tensor) -> TR<Vec<u64>> {
    let mut out: Vec<u64> = t.shape().iter().map(|&d| d as u64).collect();
    out.push(u64::MAX);
    match t.dtype() {
        tenferro_tensor::DType::F64 => {
            out.extend(t.as_slice::<f64>()?.iter().map(|x| x.to_bits()));
        }
        tenferro_tensor::DType::I64 => {
            out.extend(t.as_slice::<i64>()?.iter().map(|&x| x as u64));
        }
        other => return Err(format!("unexpected dtype {other:?}").into()),
    }
    Ok(out)
}

fn tensor(shape: &[usize], values: &[f64]) -> TR<Tensor> {
    Ok(Tensor::from_vec_col_major(shape.to_vec(), values.to_vec())?)
}

fn typed_tensor(shape: &[usize], values: &[f64]) -> TR<TypedTensor<f64>> {
    Ok(TypedTensor::from_vec_col_major(
        shape.to_vec(),
        values.to_vec(),
    )?)
}

fn indices(shape: &[usize], values: &[i64]) -> TR<Tensor> {
    Ok(Tensor::from_vec_col_major(shape.to_vec(), values.to_vec())?)
}

fn poisoned(shape: &[usize]) -> TR<Tensor> {
    let len = shape.iter().product();
    tensor(shape, &vec![f64::NAN; len])
}

fn poisoned_typed(shape: &[usize]) -> TR<TypedTensor<f64>> {
    let len = shape.iter().product();
    typed_tensor(shape, &vec![f64::NAN; len])
}

fn simple_gather_config() -> GatherConfig {
    GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![1],
    }
}

fn batched_row_gather_config() -> GatherConfig {
    GatherConfig {
        offset_dims: vec![1],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 2,
        slice_sizes: vec![1, 4],
    }
}

fn simple_scatter_config() -> ScatterConfig {
    ScatterConfig {
        update_window_dims: vec![],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    }
}

fn row_scatter_config() -> ScatterConfig {
    ScatterConfig {
        update_window_dims: vec![1],
        inserted_window_dims: vec![0],
        scatter_dims_to_operand_dims: vec![0],
        index_vector_dim: 1,
    }
}

fn visit_col_major(shape: &[usize], f: &mut impl FnMut(&[usize])) {
    fn rec(shape: &[usize], index: &mut [usize], axis: usize, f: &mut impl FnMut(&[usize])) {
        if axis == usize::MAX {
            f(index);
            return;
        }
        for value in 0..shape[axis] {
            index[axis] = value;
            rec(shape, index, axis.wrapping_sub(1), f);
        }
    }
    if shape.contains(&0) {
        return;
    }
    let mut index = vec![0usize; shape.len()];
    if shape.is_empty() {
        f(&index);
    } else {
        rec(shape, &mut index, shape.len() - 1, f);
    }
}

/// A non-contiguous guarded layout around a logical destination shape.
fn guarded_layout(shape: &[usize]) -> (Vec<isize>, isize, usize) {
    let offset = 1isize;
    let mut strides = Vec::with_capacity(shape.len());
    let mut next = 2isize;
    let mut max_offset = offset;
    for &dim in shape {
        strides.push(next);
        if dim > 0 {
            max_offset = max_offset.saturating_add((dim - 1) as isize * next);
        }
        next = max_offset.saturating_add(2);
    }
    (strides, offset, max_offset as usize + 2)
}

fn with_guarded_dest(
    shape: &[usize],
    expected: &Tensor,
    run: impl FnOnce(TypedTensorViewMut<'_, f64>) -> tenferro_tensor::Result<()>,
) -> TR<()> {
    let want = expected.as_slice::<f64>()?;
    let (strides, offset, len) = guarded_layout(shape);
    let mut storage = vec![GUARD; len];
    let mut logical = Vec::new();
    visit_col_major(shape, &mut |index| {
        let mut physical = offset;
        for (&i, &stride) in index.iter().zip(&strides) {
            physical += i as isize * stride;
        }
        storage[physical as usize] = f64::NAN;
        logical.push(physical as usize);
    });
    {
        let view = TypedTensorViewMut::<f64>::from_slice(shape, &strides, offset, &mut storage)?;
        run(view)?;
    }
    assert_eq!(logical.len(), want.len());
    for (k, &physical) in logical.iter().enumerate() {
        assert_eq!(
            storage[physical].to_bits(),
            want[k].to_bits(),
            "destination element {k} differs"
        );
    }
    let logical_set: HashSet<usize> = logical.into_iter().collect();
    for (physical, &value) in storage.iter().enumerate() {
        if !logical_set.contains(&physical) {
            assert_eq!(value, GUARD, "guard element {physical} was modified");
        }
    }
    Ok(())
}

#[test]
fn gather_into_matches_allocating_for_repeats_batches_ranges_and_empty() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = tensor(&[4], &[10.0, 20.0, 30.0, 40.0])?;
    let a_before = bits(&a)?;
    let cfg = simple_gather_config();

    // Repeated and out-of-range indices clamp exactly like the allocating path.
    let idx = indices(&[6, 1], &[3, 1, 3, 0, -7, 9])?;
    let idx_before = bits(&idx)?;
    let want = a.gather(&idx, cfg.clone(), &mut e)?;
    let mut out = poisoned(want.shape())?;
    a.gather_into(&idx, cfg.clone(), &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "gather_into erased repeated");
    let typed_a = typed_tensor(&[4], &[10.0, 20.0, 30.0, 40.0])?;
    let mut out_t = poisoned_typed(want.shape())?;
    typed_a.gather_into(&idx, cfg.clone(), &mut e, Dest::overwrite(&mut out_t))?;
    assert_eq!(
        bits(&Tensor::from_typed(out_t))?,
        bits(&want)?,
        "gather_into typed repeated"
    );
    assert_eq!(bits(&a)?, a_before, "gather_into mutated operand");
    assert_eq!(bits(&idx)?, idx_before, "gather_into mutated indices");

    // Batched gather of rows from a matrix, including repeated batch indices.
    let matrix = tensor(&[3, 4], &data(12))?;
    let matrix_before = bits(&matrix)?;
    let row_cfg = batched_row_gather_config();
    let batch_idx = indices(&[2, 3, 1], &[2, 0, 2, 1, 0, 1])?;
    let batch_before = bits(&batch_idx)?;
    let want = matrix.gather(&batch_idx, row_cfg.clone(), &mut e)?;
    assert_eq!(want.shape(), &[2, 4, 3]);
    let mut out = poisoned(want.shape())?;
    matrix.gather_into(
        &batch_idx,
        row_cfg.clone(),
        &mut e,
        Dest::overwrite(&mut out),
    )?;
    assert_eq!(bits(&out)?, bits(&want)?, "gather_into erased batched");
    let typed_matrix = typed_tensor(&[3, 4], &data(12))?;
    let mut out_t = poisoned_typed(want.shape())?;
    typed_matrix.gather_into(
        &batch_idx,
        row_cfg.clone(),
        &mut e,
        Dest::overwrite(&mut out_t),
    )?;
    assert_eq!(
        bits(&Tensor::from_typed(out_t))?,
        bits(&want)?,
        "gather_into typed batched"
    );
    assert_eq!(
        bits(&matrix)?,
        matrix_before,
        "batched gather mutated operand"
    );
    assert_eq!(
        bits(&batch_idx)?,
        batch_before,
        "batched gather mutated indices"
    );

    // Empty selection.
    let empty_idx = indices(&[0, 1], &[])?;
    let want = a.gather(&empty_idx, cfg.clone(), &mut e)?;
    assert_eq!(want.shape(), &[0]);
    let mut out = poisoned(want.shape())?;
    a.gather_into(&empty_idx, cfg.clone(), &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "gather_into empty selection");
    Ok(())
}

#[test]
fn scatter_into_matches_allocating_for_duplicates_clamping_and_empty_updates() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = tensor(&[4], &[1.0, 2.0, 3.0, 4.0])?;
    let a_before = bits(&a)?;
    let cfg = simple_scatter_config();

    let idx = indices(&[4, 1], &[1, 3, 1, 9])?;
    let updates = tensor(&[4], &[10.0, 20.0, 30.0, 40.0])?;
    let idx_before = bits(&idx)?;
    let upd_before = bits(&updates)?;
    let want = a.scatter(&idx, &updates, cfg.clone(), &mut e)?;
    let mut out = poisoned(want.shape())?;
    a.scatter_into(
        &idx,
        &updates,
        cfg.clone(),
        &mut e,
        Dest::overwrite(&mut out),
    )?;
    assert_eq!(bits(&out)?, bits(&want)?, "scatter_into erased duplicate");
    let typed_a = typed_tensor(&[4], &[1.0, 2.0, 3.0, 4.0])?;
    let mut out_t = poisoned_typed(want.shape())?;
    typed_a.scatter_into(
        &idx,
        &updates,
        cfg.clone(),
        &mut e,
        Dest::overwrite(&mut out_t),
    )?;
    assert_eq!(
        bits(&Tensor::from_typed(out_t))?,
        bits(&want)?,
        "scatter_into typed duplicate"
    );
    assert_eq!(bits(&a)?, a_before, "scatter_into mutated operand");
    assert_eq!(bits(&idx)?, idx_before, "scatter_into mutated indices");
    assert_eq!(bits(&updates)?, upd_before, "scatter_into mutated updates");

    // Negative and oversized start indices clamp like dynamic_slice.
    let zeros = tensor(&[3], &[0.0, 0.0, 0.0])?;
    for start in [-1_i64, 100] {
        let one_idx = indices(&[1, 1], &[start])?;
        let one_upd = tensor(&[1], &[5.0])?;
        let want = zeros.scatter(&one_idx, &one_upd, cfg.clone(), &mut e)?;
        let mut out = poisoned(want.shape())?;
        zeros.scatter_into(
            &one_idx,
            &one_upd,
            cfg.clone(),
            &mut e,
            Dest::overwrite(&mut out),
        )?;
        assert_eq!(
            bits(&out)?,
            bits(&want)?,
            "scatter_into clamped start {start}"
        );
    }

    // Row-window scatter with inserted dimension.
    let matrix = tensor(&[3, 2], &data(6))?;
    let matrix_idx = indices(&[2, 1], &[2, 0])?;
    let row_updates = tensor(&[2, 2], &[-1.0, -2.0, -3.0, -4.0])?;
    let want = matrix.scatter(&matrix_idx, &row_updates, row_scatter_config(), &mut e)?;
    let mut out = poisoned(want.shape())?;
    matrix.scatter_into(
        &matrix_idx,
        &row_updates,
        row_scatter_config(),
        &mut e,
        Dest::overwrite(&mut out),
    )?;
    assert_eq!(bits(&out)?, bits(&want)?, "scatter_into row window");

    // Empty updates leave every element equal to the allocating operand.
    let empty_idx = indices(&[0, 1], &[])?;
    let empty_updates = tensor(&[0], &[])?;
    let want = a.scatter(&empty_idx, &empty_updates, cfg.clone(), &mut e)?;
    let mut out = poisoned(want.shape())?;
    a.scatter_into(
        &empty_idx,
        &empty_updates,
        cfg,
        &mut e,
        Dest::overwrite(&mut out),
    )?;
    assert_eq!(bits(&out)?, bits(&want)?, "scatter_into empty updates");
    Ok(())
}

#[test]
fn dynamic_slice_into_matches_allocating_for_offsets_clamping_and_empty() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = tensor(&[5], &[1.0, 2.0, 3.0, 4.0, 5.0])?;
    let a_before = bits(&a)?;

    let starts = indices(&[1], &[2])?;
    let starts_before = bits(&starts)?;
    let want = a.dynamic_slice(&starts, &[3], &mut e)?;
    let mut out = poisoned(want.shape())?;
    a.dynamic_slice_into(&starts, &[3], &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(
        bits(&out)?,
        bits(&want)?,
        "dynamic_slice_into erased offset"
    );
    let typed_a = typed_tensor(&[5], &[1.0, 2.0, 3.0, 4.0, 5.0])?;
    let mut out_t = poisoned_typed(want.shape())?;
    typed_a.dynamic_slice_into(&starts, &[3], &mut e, Dest::overwrite(&mut out_t))?;
    assert_eq!(
        bits(&Tensor::from_typed(out_t))?,
        bits(&want)?,
        "dynamic_slice_into typed offset"
    );
    assert_eq!(bits(&a)?, a_before, "dynamic_slice_into mutated operand");
    assert_eq!(
        bits(&starts)?,
        starts_before,
        "dynamic_slice_into mutated starts"
    );

    // Offset 2D slice.
    let matrix = tensor(&[4, 5], &data(20))?;
    let matrix_before = bits(&matrix)?;
    let matrix_starts = indices(&[2], &[1, 2])?;
    let want = matrix.dynamic_slice(&matrix_starts, &[2, 3], &mut e)?;
    let mut out = poisoned(want.shape())?;
    matrix.dynamic_slice_into(&matrix_starts, &[2, 3], &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "dynamic_slice_into offset 2d");
    assert_eq!(
        bits(&matrix)?,
        matrix_before,
        "2d dynamic_slice mutated operand"
    );

    // Out-of-range starts clamp exactly like dynamic_slice.
    for start in [-5_i64, 10] {
        let clamped_starts = indices(&[1], &[start])?;
        let want = a.dynamic_slice(&clamped_starts, &[2], &mut e)?;
        let mut out = poisoned(want.shape())?;
        a.dynamic_slice_into(&clamped_starts, &[2], &mut e, Dest::overwrite(&mut out))?;
        assert_eq!(
            bits(&out)?,
            bits(&want)?,
            "dynamic_slice_into clamped start {start}"
        );
    }

    // Empty selection.
    let empty_starts = indices(&[1], &[2])?;
    let want = a.dynamic_slice(&empty_starts, &[0], &mut e)?;
    assert_eq!(want.shape(), &[0]);
    let mut out = poisoned(want.shape())?;
    a.dynamic_slice_into(&empty_starts, &[0], &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(
        bits(&out)?,
        bits(&want)?,
        "dynamic_slice_into empty selection"
    );
    Ok(())
}

#[test]
fn dynamic_update_slice_into_matches_allocating_for_offsets_clamping_and_empty() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = tensor(&[5], &[1.0, 2.0, 3.0, 4.0, 5.0])?;
    let a_before = bits(&a)?;
    let update = tensor(&[2], &[9.0, 8.0])?;
    let update_before = bits(&update)?;
    let starts = indices(&[1], &[2])?;
    let starts_before = bits(&starts)?;

    let want = a.dynamic_update_slice(&update, &starts, &mut e)?;
    let mut out = poisoned(want.shape())?;
    a.dynamic_update_slice_into(&update, &starts, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(
        bits(&out)?,
        bits(&want)?,
        "dynamic_update_slice_into erased"
    );
    let typed_a = typed_tensor(&[5], &[1.0, 2.0, 3.0, 4.0, 5.0])?;
    let typed_update = typed_tensor(&[2], &[9.0, 8.0])?;
    let mut out_t = poisoned_typed(want.shape())?;
    typed_a.dynamic_update_slice_into(
        &typed_update,
        &starts,
        &mut e,
        Dest::overwrite(&mut out_t),
    )?;
    assert_eq!(
        bits(&Tensor::from_typed(out_t))?,
        bits(&want)?,
        "dynamic_update_slice_into typed"
    );
    assert_eq!(bits(&a)?, a_before, "dynamic_update_slice mutated operand");
    assert_eq!(
        bits(&update)?,
        update_before,
        "dynamic_update_slice mutated update"
    );
    assert_eq!(
        bits(&starts)?,
        starts_before,
        "dynamic_update_slice mutated starts"
    );

    // Offset 2D update leaves the untouched elements equal to the allocating result.
    let matrix = tensor(&[3, 4], &data(12))?;
    let matrix_before = bits(&matrix)?;
    let patch = tensor(&[2, 2], &[-1.0, -2.0, -3.0, -4.0])?;
    let matrix_starts = indices(&[2], &[1, 2])?;
    let want = matrix.dynamic_update_slice(&patch, &matrix_starts, &mut e)?;
    let mut out = poisoned(want.shape())?;
    matrix.dynamic_update_slice_into(&patch, &matrix_starts, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(
        bits(&out)?,
        bits(&want)?,
        "dynamic_update_slice_into offset 2d"
    );
    assert_eq!(
        bits(&matrix)?,
        matrix_before,
        "2d dynamic_update_slice mutated operand"
    );

    // Out-of-range starts clamp exactly like dynamic_update_slice.
    for start in [-5_i64, 10] {
        let clamped_starts = indices(&[1], &[start])?;
        let want = a.dynamic_update_slice(&update, &clamped_starts, &mut e)?;
        let mut out = poisoned(want.shape())?;
        a.dynamic_update_slice_into(&update, &clamped_starts, &mut e, Dest::overwrite(&mut out))?;
        assert_eq!(
            bits(&out)?,
            bits(&want)?,
            "dynamic_update_slice_into clamped start {start}"
        );
    }

    // Empty update copies the untouched operand result into a garbage destination.
    let empty_update = tensor(&[0], &[])?;
    let empty_starts = indices(&[1], &[2])?;
    let want = a.dynamic_update_slice(&empty_update, &empty_starts, &mut e)?;
    let mut out = poisoned(want.shape())?;
    a.dynamic_update_slice_into(
        &empty_update,
        &empty_starts,
        &mut e,
        Dest::overwrite(&mut out),
    )?;
    assert_eq!(
        bits(&out)?,
        bits(&want)?,
        "dynamic_update_slice_into empty update"
    );
    Ok(())
}

#[test]
fn take_along_axis_into_matches_allocating_for_batches_repeats_and_ranges() -> TR<()> {
    let mut e = CpuEngine::serial();
    let a = tensor(&[3, 4], &data(12))?;
    let a_before = bits(&a)?;

    // Repeated and out-of-range indices along the last signed axis.
    let idx = indices(&[3, 2], &[3, 1, 1, 0, 4, -1])?;
    let idx_before = bits(&idx)?;
    let want = a.take_along_axis(&idx, -1, &mut e)?;
    let mut out = poisoned(want.shape())?;
    a.take_along_axis_into(&idx, -1, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "take_along_axis_into erased");
    let typed_a = typed_tensor(&[3, 4], &data(12))?;
    let mut out_t = poisoned_typed(want.shape())?;
    typed_a.take_along_axis_into(&idx, -1, &mut e, Dest::overwrite(&mut out_t))?;
    assert_eq!(
        bits(&Tensor::from_typed(out_t))?,
        bits(&want)?,
        "take_along_axis_into typed"
    );
    assert_eq!(bits(&a)?, a_before, "take_along_axis mutated operand");
    assert_eq!(bits(&idx)?, idx_before, "take_along_axis mutated indices");

    // Broadcast indices on a non-axis dimension: output has the operand shape
    // with indices.shape[axis] along the selected axis.
    let broadcast_idx = indices(&[1, 2], &[2, 0])?;
    let want = a.take_along_axis(&broadcast_idx, 1, &mut e)?;
    assert_eq!(want.shape(), &[3, 2]);
    let mut out = poisoned(want.shape())?;
    a.take_along_axis_into(&broadcast_idx, 1, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(bits(&out)?, bits(&want)?, "take_along_axis_into broadcast");

    // Empty selection on a non-empty axis.
    let empty_idx = indices(&[0], &[])?;
    let vector = tensor(&[4], &[1.0, 2.0, 3.0, 4.0])?;
    let want = vector.take_along_axis(&empty_idx, 0, &mut e)?;
    assert_eq!(want.shape(), &[0]);
    let mut out = poisoned(want.shape())?;
    vector.take_along_axis_into(&empty_idx, 0, &mut e, Dest::overwrite(&mut out))?;
    assert_eq!(
        bits(&out)?,
        bits(&want)?,
        "take_along_axis_into empty selection"
    );

    Ok(())
}

#[test]
fn strided_destinations_preserve_guard_elements() -> TR<()> {
    let mut e = CpuEngine::serial();

    // gather_into: batched row gather result [2, 3, 4].
    let matrix = tensor(&[3, 4], &data(12))?;
    let batch_idx = indices(&[2, 3, 1], &[2, 0, 2, 1, 0, 1])?;
    let want = matrix.gather(&batch_idx, batched_row_gather_config(), &mut e)?;
    with_guarded_dest(want.shape(), &want, |view| {
        matrix.gather_into(
            &batch_idx,
            batched_row_gather_config(),
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )
    })?;
    let typed_matrix = typed_tensor(&[3, 4], &data(12))?;
    with_guarded_dest(want.shape(), &want, |view| {
        typed_matrix.gather_into(
            &batch_idx,
            batched_row_gather_config(),
            &mut e,
            Dest::overwrite(view),
        )
    })?;

    // scatter_into: row-window scatter result [3, 2].
    let scatter_operand = tensor(&[3, 2], &data(6))?;
    let scatter_idx = indices(&[2, 1], &[2, 0])?;
    let scatter_updates = tensor(&[2, 2], &[-1.0, -2.0, -3.0, -4.0])?;
    let want =
        scatter_operand.scatter(&scatter_idx, &scatter_updates, row_scatter_config(), &mut e)?;
    with_guarded_dest(want.shape(), &want, |view| {
        scatter_operand.scatter_into(
            &scatter_idx,
            &scatter_updates,
            row_scatter_config(),
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )
    })?;
    let typed_operand = typed_tensor(&[3, 2], &data(6))?;
    with_guarded_dest(want.shape(), &want, |view| {
        typed_operand.scatter_into(
            &scatter_idx,
            &scatter_updates,
            row_scatter_config(),
            &mut e,
            Dest::overwrite(view),
        )
    })?;

    // dynamic_slice_into: offset slice result [2, 3].
    let slice_operand = tensor(&[4, 5], &data(20))?;
    let slice_starts = indices(&[2], &[1, 2])?;
    let want = slice_operand.dynamic_slice(&slice_starts, &[2, 3], &mut e)?;
    with_guarded_dest(want.shape(), &want, |view| {
        slice_operand.dynamic_slice_into(
            &slice_starts,
            &[2, 3],
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )
    })?;
    let typed_slice_operand = typed_tensor(&[4, 5], &data(20))?;
    with_guarded_dest(want.shape(), &want, |view| {
        typed_slice_operand.dynamic_slice_into(
            &slice_starts,
            &[2, 3],
            &mut e,
            Dest::overwrite(view),
        )
    })?;

    // dynamic_update_slice_into: partial update result [3, 2].
    let update_operand = tensor(&[3, 2], &data(6))?;
    let patch = tensor(&[1, 2], &[-1.0, -2.0])?;
    let update_starts = indices(&[2], &[1, 0])?;
    let want = update_operand.dynamic_update_slice(&patch, &update_starts, &mut e)?;
    with_guarded_dest(want.shape(), &want, |view| {
        update_operand.dynamic_update_slice_into(
            &patch,
            &update_starts,
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )
    })?;
    let typed_update_operand = typed_tensor(&[3, 2], &data(6))?;
    let typed_patch = typed_tensor(&[1, 2], &[-1.0, -2.0])?;
    with_guarded_dest(want.shape(), &want, |view| {
        typed_update_operand.dynamic_update_slice_into(
            &typed_patch,
            &update_starts,
            &mut e,
            Dest::overwrite(view),
        )
    })?;

    // take_along_axis_into: result [2, 1].
    let take_operand = tensor(&[2, 3], &data(6))?;
    let take_idx = indices(&[2, 1], &[2, 0])?;
    let want = take_operand.take_along_axis(&take_idx, 1, &mut e)?;
    with_guarded_dest(want.shape(), &want, |view| {
        take_operand.take_along_axis_into(
            &take_idx,
            1,
            &mut e,
            Dest::overwrite(TensorWrite::from_view(TensorViewMut::F64(view))),
        )
    })?;
    let typed_take_operand = typed_tensor(&[2, 3], &data(6))?;
    with_guarded_dest(want.shape(), &want, |view| {
        typed_take_operand.take_along_axis_into(&take_idx, 1, &mut e, Dest::overwrite(view))
    })?;
    Ok(())
}

fn assert_unsupported_modes_nonwriting<F>(name: &str, shape: &[usize], mut run: F) -> TR<()>
where
    F: FnMut(&mut CpuEngine, Dest<TensorWrite<'_>>) -> tenferro_tensor::Result<()>,
{
    let mut e = CpuEngine::serial();
    let len: usize = shape.iter().product();
    for (label, mode) in [("accumulate", 0usize), ("scaled", 1)] {
        let mut out = tensor(shape, &vec![7.5_f64; len])?;
        let before = out.as_slice::<f64>()?.to_vec();
        let result = match mode {
            0 => run(&mut e, Dest::accumulate(&mut out)),
            _ => run(&mut e, Dest::scaled(&mut out, 2.0_f64, 0.0_f64)),
        };
        let err = result.expect_err(label);
        assert_eq!(err.kind(), ErrorKind::Unsupported, "{name} {label}: {err}");
        assert_eq!(
            out.as_slice::<f64>()?,
            before.as_slice(),
            "{name} {label} wrote"
        );
    }
    Ok(())
}

fn assert_validation_nonwriting<T>(
    context: &str,
    out: &mut Tensor,
    before: &[f64],
    result: tenferro_tensor::Result<T>,
) -> TR<()> {
    let err = result.map(|_| ()).expect_err(context);
    assert!(
        matches!(err.kind(), ErrorKind::Validation(_)),
        "{context}: {err}"
    );
    assert_eq!(out.as_slice::<f64>()?, before, "{context} wrote");
    Ok(())
}

#[test]
fn invalid_destinations_and_operands_are_refused_before_any_write() -> TR<()> {
    let a = tensor(&[4], &[10.0, 20.0, 30.0, 40.0])?;
    let gather_cfg = simple_gather_config();
    let gather_idx = indices(&[3, 1], &[3, 1, 0])?;
    let scatter_cfg = simple_scatter_config();
    let scatter_idx = indices(&[2, 1], &[1, 3])?;
    let scatter_updates = tensor(&[2], &[5.0, 6.0])?;
    let starts = indices(&[1], &[2])?;
    let update = tensor(&[2], &[9.0, 8.0])?;
    let take_idx = indices(&[2], &[3, 0])?;

    // Undeclared accumulate / scaled modes are Unsupported and non-writing.
    assert_unsupported_modes_nonwriting("gather_into", &[3], |e, dest| {
        a.gather_into(&gather_idx, gather_cfg.clone(), e, dest)
    })?;
    assert_unsupported_modes_nonwriting("scatter_into", &[4], |e, dest| {
        a.scatter_into(&scatter_idx, &scatter_updates, scatter_cfg.clone(), e, dest)
    })?;
    assert_unsupported_modes_nonwriting("dynamic_slice_into", &[2], |e, dest| {
        a.dynamic_slice_into(&starts, &[2], e, dest)
    })?;
    assert_unsupported_modes_nonwriting("dynamic_update_slice_into", &[4], |e, dest| {
        a.dynamic_update_slice_into(&update, &starts, e, dest)
    })?;
    assert_unsupported_modes_nonwriting("take_along_axis_into", &[2], |e, dest| {
        a.take_along_axis_into(&take_idx, 0, e, dest)
    })?;

    // Wrong destination shape is rejected before writing.
    let sentinel = vec![9.25_f64; 8];
    for (name, wrong_shape, call) in [
        ("gather_into", vec![2], 0usize),
        ("scatter_into", vec![2], 1),
        ("dynamic_slice_into", vec![3], 2),
        ("dynamic_update_slice_into", vec![2], 3),
        ("take_along_axis_into", vec![2, 1], 4),
    ] {
        let len: usize = wrong_shape.iter().product();
        let mut out = tensor(&wrong_shape, &sentinel[..len])?;
        let before = out.as_slice::<f64>()?.to_vec();
        let mut e = CpuEngine::serial();
        let result = match call {
            0 => a.gather_into(
                &gather_idx,
                gather_cfg.clone(),
                &mut e,
                Dest::overwrite(&mut out),
            ),
            1 => a.scatter_into(
                &scatter_idx,
                &scatter_updates,
                scatter_cfg.clone(),
                &mut e,
                Dest::overwrite(&mut out),
            ),
            2 => a.dynamic_slice_into(&starts, &[2], &mut e, Dest::overwrite(&mut out)),
            3 => a.dynamic_update_slice_into(&update, &starts, &mut e, Dest::overwrite(&mut out)),
            _ => a.take_along_axis_into(&take_idx, 0, &mut e, Dest::overwrite(&mut out)),
        };
        assert_validation_nonwriting(name, &mut out, &before, result)?;
    }

    // Wrong destination dtype is rejected before writing.
    let mut e = CpuEngine::serial();
    for (name, shape, call) in [
        ("gather_into", vec![3], 0usize),
        ("scatter_into", vec![4], 1),
        ("dynamic_slice_into", vec![2], 2),
        ("dynamic_update_slice_into", vec![4], 3),
        ("take_along_axis_into", vec![2], 4),
    ] {
        let len: usize = shape.iter().product();
        let mut out = Tensor::from_vec_col_major(shape.clone(), vec![3.5_f32; len])?;
        let result = match call {
            0 => a.gather_into(
                &gather_idx,
                gather_cfg.clone(),
                &mut e,
                Dest::overwrite(&mut out),
            ),
            1 => a.scatter_into(
                &scatter_idx,
                &scatter_updates,
                scatter_cfg.clone(),
                &mut e,
                Dest::overwrite(&mut out),
            ),
            2 => a.dynamic_slice_into(&starts, &[2], &mut e, Dest::overwrite(&mut out)),
            3 => a.dynamic_update_slice_into(&update, &starts, &mut e, Dest::overwrite(&mut out)),
            _ => a.take_along_axis_into(&take_idx, 0, &mut e, Dest::overwrite(&mut out)),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{name} wrong dtype: {err}"
        );
        assert_eq!(
            out.as_slice::<f32>()?,
            &[3.5_f32; 8][..len],
            "{name} wrong dtype wrote"
        );
    }

    // Invalid operand metadata is rejected before writing.
    let bad_gather_cfg = GatherConfig {
        offset_dims: vec![],
        collapsed_slice_dims: vec![0],
        start_index_map: vec![0],
        index_vector_dim: 1,
        slice_sizes: vec![2],
    };
    let mut out = tensor(&[3], &[7.5; 3])?;
    let before = out.as_slice::<f64>()?.to_vec();
    let result = a.gather_into(
        &gather_idx,
        bad_gather_cfg,
        &mut e,
        Dest::overwrite(&mut out),
    );
    assert_validation_nonwriting("gather_into bad config", &mut out, &before, result)?;

    let bad_scatter_updates = Tensor::from_vec_col_major(vec![2], vec![5.0_f32, 6.0_f32])?;
    let mut out = tensor(&[4], &[7.5; 4])?;
    let before = out.as_slice::<f64>()?.to_vec();
    let result = a.scatter_into(
        &scatter_idx,
        &bad_scatter_updates,
        scatter_cfg,
        &mut e,
        Dest::overwrite(&mut out),
    );
    assert_validation_nonwriting("scatter_into bad updates", &mut out, &before, result)?;

    let bad_starts = indices(&[2], &[0, 0])?;
    let mut out = tensor(&[2], &[7.5; 2])?;
    let before = out.as_slice::<f64>()?.to_vec();
    let result = a.dynamic_slice_into(&bad_starts, &[2], &mut e, Dest::overwrite(&mut out));
    assert_validation_nonwriting("dynamic_slice_into bad starts", &mut out, &before, result)?;

    let mut out = tensor(&[4], &[7.5; 4])?;
    let before = out.as_slice::<f64>()?.to_vec();
    let result =
        a.dynamic_update_slice_into(&update, &bad_starts, &mut e, Dest::overwrite(&mut out));
    assert_validation_nonwriting(
        "dynamic_update_slice_into bad starts",
        &mut out,
        &before,
        result,
    )?;

    let bad_take_idx = Tensor::from_vec_col_major(vec![2, 1], vec![3_i64, 0])?;
    let mut out = tensor(&[2], &[7.5; 2])?;
    let before = out.as_slice::<f64>()?.to_vec();
    let result = a.take_along_axis_into(&bad_take_idx, 0, &mut e, Dest::overwrite(&mut out));
    assert_validation_nonwriting(
        "take_along_axis_into bad indices",
        &mut out,
        &before,
        result,
    )?;
    Ok(())
}

struct SharedStorage<T> {
    domain: AllocationDomainId,
    allocation: AllocationId,
    len: usize,
    read_only: bool,
    marker: PhantomData<T>,
}

impl<T> std::fmt::Debug for SharedStorage<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedStorage")
            .field("domain", &self.domain)
            .field("allocation", &self.allocation)
            .field("len", &self.len)
            .field("read_only", &self.read_only)
            .finish()
    }
}

impl<T: Send + Sync + 'static> BackendStorage<T> for SharedStorage<T> {
    fn backend_family(&self) -> &'static str {
        "test-device"
    }
    fn len(&self) -> usize {
        self.len
    }
    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain)
    }
    fn allocation_id(&self) -> Option<AllocationId> {
        Some(self.allocation)
    }
    fn is_read_only(&self) -> bool {
        self.read_only
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn device_tensor<T: tenferro_tensor::TensorScalar + Send + Sync + 'static>(
    shape: &[usize],
    domain: AllocationDomainId,
    allocation: AllocationId,
    read_only: bool,
) -> TR<Tensor> {
    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    };
    let len = shape.iter().product::<usize>();
    Ok(Tensor::from_typed(TypedTensor::<T>::from_buffer_col_major(
        shape.to_vec(),
        StorageBuffer::Backend(Box::new(SharedStorage {
            domain,
            allocation,
            len,
            read_only,
            marker: PhantomData,
        })),
        placement,
    )?))
}

#[test]
fn indexing_into_rejects_destructive_aliasing_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let domain = AllocationDomainId::fresh();
    let shared = AllocationId::from_backend_id(701);
    let other = AllocationId::from_backend_id(702);
    let gather_cfg = simple_gather_config();
    let scatter_cfg = simple_scatter_config();

    for (name, dest_shape, call) in [
        ("gather_into", vec![2], 0usize),
        ("scatter_into", vec![4], 1),
        ("dynamic_slice_into", vec![2], 2),
        ("dynamic_update_slice_into", vec![4], 3),
        ("take_along_axis_into", vec![2], 4),
    ] {
        let operand = device_tensor::<f64>(&[4], domain, shared, false)?;
        let indices = device_tensor::<i64>(&[2, 1], domain, other, false)?;
        let updates = device_tensor::<f64>(&[2], domain, other, false)?;
        let starts = device_tensor::<i64>(&[1], domain, other, false)?;
        let take_idx = device_tensor::<i64>(&[2], domain, other, false)?;
        let mut out = device_tensor::<f64>(&dest_shape, domain, shared, false)?;
        let result = match call {
            0 => operand.gather_into(
                &indices,
                gather_cfg.clone(),
                &mut e,
                Dest::overwrite(&mut out),
            ),
            1 => operand.scatter_into(
                &indices,
                &updates,
                scatter_cfg.clone(),
                &mut e,
                Dest::overwrite(&mut out),
            ),
            2 => operand.dynamic_slice_into(&starts, &[2], &mut e, Dest::overwrite(&mut out)),
            3 => operand.dynamic_update_slice_into(
                &updates,
                &starts,
                &mut e,
                Dest::overwrite(&mut out),
            ),
            _ => operand.take_along_axis_into(&take_idx, 0, &mut e, Dest::overwrite(&mut out)),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err.kind(), ErrorKind::Validation(_)),
            "{name}: {err}"
        );
        assert!(
            err.to_string().contains("overlaps"),
            "{name} should report overlapping storage: {err}"
        );
    }
    Ok(())
}

#[test]
fn indexing_into_refuses_read_only_destination_before_writing() -> TR<()> {
    let mut e = CpuEngine::serial();
    let domain = AllocationDomainId::fresh();
    let other = AllocationId::from_backend_id(801);
    let a = tensor(&[4], &[10.0, 20.0, 30.0, 40.0])?;
    let gather_idx = indices(&[2, 1], &[3, 1])?;
    let scatter_idx = indices(&[2, 1], &[1, 3])?;
    let updates = tensor(&[2], &[5.0, 6.0])?;
    let starts = indices(&[1], &[2])?;
    let take_idx = indices(&[2], &[3, 0])?;

    for (name, shape, call) in [
        ("gather_into", vec![2], 0usize),
        ("scatter_into", vec![4], 1),
        ("dynamic_slice_into", vec![2], 2),
        ("dynamic_update_slice_into", vec![4], 3),
        ("take_along_axis_into", vec![2], 4),
    ] {
        let mut out = device_tensor::<f64>(&shape, domain, other, true)?;
        let result = match call {
            0 => a.gather_into(
                &gather_idx,
                simple_gather_config(),
                &mut e,
                Dest::overwrite(&mut out),
            ),
            1 => a.scatter_into(
                &scatter_idx,
                &updates,
                simple_scatter_config(),
                &mut e,
                Dest::overwrite(&mut out),
            ),
            2 => a.dynamic_slice_into(&starts, &[2], &mut e, Dest::overwrite(&mut out)),
            3 => a.dynamic_update_slice_into(&updates, &starts, &mut e, Dest::overwrite(&mut out)),
            _ => a.take_along_axis_into(&take_idx, 0, &mut e, Dest::overwrite(&mut out)),
        };
        let err = result.expect_err(name);
        assert!(
            matches!(err, tenferro_tensor::Error::ReadOnlyStorage { .. }),
            "{name}: {err}"
        );
    }
    Ok(())
}
