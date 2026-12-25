//! Direct-destination routes: the provider's `*_into` call writes straight into a caller-owned
//! compact destination (the `_into` entries of the registry, #2770).
//!
//! Every function here reports `Ok(false)` without touching anything when the destination cannot
//! take the provider's output as is (a different shape, a strided or negative-stride layout, an
//! empty operand). The caller then takes the allocating route and copies. The provider scratch is
//! the pooled workspace the allocating entries already use, so a warm session pool serves it
//! again on the next call.
//!
//! The contents of a destination are unspecified when the provider fails midway.

use core::mem::MaybeUninit;

use tcontract_exec::Exec;
use tenferro_cpu::BufferPool;
use tenferro_tensor::{TypedTensorView, TypedTensorViewMut};
use tlinalg::Op;

use super::{
    checked_product, finish_lease, has_zero_dim, matrix_core_and_batch, matrix_with_batch_shape,
    pooled_output, pooled_workspace, provider, raw_view, reject_negative_strides, solve_shapes,
    square_core_and_batch, vector_with_batch_shape, FaerLinalg,
};

/// Whether `strides` describe the compact column-major layout of `shape`.
fn is_compact_col_major(shape: &[usize], strides: &[isize]) -> bool {
    let mut expected = 1_isize;
    for (&dim, &stride) in shape.iter().zip(strides) {
        // A dimension of extent one never moves the offset, whatever its stride says.
        if dim != 1 && stride != expected {
            return false;
        }
        match isize::try_from(dim)
            .ok()
            .and_then(|d| expected.checked_mul(d))
        {
            Some(next) => expected = next,
            None => return false,
        }
    }
    true
}

/// The destination as the provider's uninitialized output slice, when it is a compact
/// column-major tensor of exactly `shape`.
fn direct_slice<'a, T: Copy + 'static>(
    out: &'a mut TypedTensorViewMut<'_, T>,
    shape: &[usize],
) -> tenferro_tensor::Result<Option<&'a mut [MaybeUninit<T>]>> {
    if out.shape() != shape || !is_compact_col_major(out.shape(), out.strides()) {
        return Ok(None);
    }
    let len = checked_product("linalg_into", "destination", shape)?;
    let Ok(offset) = usize::try_from(out.offset()) else {
        return Ok(None);
    };
    let storage = out.host_storage_mut()?;
    let Some(window) = storage.get_mut(offset..offset.saturating_add(len)) else {
        return Ok(None);
    };
    // SAFETY: `MaybeUninit<T>` has the layout of `T`, and the window is borrowed exclusively for
    // `'a`. Every `T` here is a plain `Copy` scalar, so viewing initialized elements as possibly
    // uninitialized is sound, and the provider only ever writes whole elements.
    Ok(Some(unsafe {
        &mut *(window as *mut [T] as *mut [MaybeUninit<T>])
    }))
}

pub(crate) fn cholesky_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    out: &mut TypedTensorViewMut<'_, T>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "cholesky_read_into";
    let (n, batch_shape) = square_core_and_batch(input.shape(), OP)?;
    reject_negative_strides(OP, input)?;
    if has_zero_dim(input.shape()) {
        return Ok(false);
    }
    let Some(l) = direct_slice(out, input.shape())? else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::cholesky::cholesky_workspace::<T>(n, batch, exec).map_err(provider(Op::Cholesky)),
    )?;
    tlinalg::cholesky::cholesky_into(
        Op::Cholesky,
        raw_view(OP, input)?,
        l,
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::Cholesky))?;
    Ok(true)
}

pub(crate) fn eigh_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    values: &mut TypedTensorViewMut<'_, T::RealScalar>,
    vectors: &mut TypedTensorViewMut<'_, T>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "eigh_read_into";
    let (n, batch_shape) = square_core_and_batch(input.shape(), OP)?;
    reject_negative_strides(OP, input)?;
    if has_zero_dim(input.shape()) {
        return Ok(false);
    }
    let values_shape = vector_with_batch_shape(n, batch_shape);
    let (Some(values), Some(vectors)) = (
        direct_slice(values, &values_shape)?,
        direct_slice(vectors, input.shape())?,
    ) else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::eigh::eigh_workspace::<T>(n, true, batch, exec).map_err(provider(Op::Eigh)),
    )?;
    tlinalg::eigh::eigh_into(
        Op::Eigh,
        raw_view(OP, input)?,
        values,
        vectors,
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::Eigh))?;
    Ok(true)
}

pub(crate) fn eigh_values_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    values: &mut TypedTensorViewMut<'_, T::RealScalar>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "eigh_values_read_into";
    let (n, batch_shape) = square_core_and_batch(input.shape(), OP)?;
    reject_negative_strides(OP, input)?;
    if has_zero_dim(input.shape()) {
        return Ok(false);
    }
    let values_shape = vector_with_batch_shape(n, batch_shape);
    let Some(values) = direct_slice(values, &values_shape)? else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::eigh::eigh_values_workspace::<T>(n, batch, exec).map_err(provider(Op::EighValues)),
    )?;
    T::eigh_values_into(raw_view(OP, input)?, values, workspace.bytes_mut(), exec)
        .map_err(provider(Op::EighValues))?;
    Ok(true)
}

pub(crate) fn svd_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    u: &mut TypedTensorViewMut<'_, T>,
    s: &mut TypedTensorViewMut<'_, T::RealScalar>,
    vt: &mut TypedTensorViewMut<'_, T>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "svd_read_into";
    let (m, n, batch_shape) = matrix_core_and_batch(input.shape(), OP)?;
    reject_negative_strides(OP, input)?;
    if has_zero_dim(input.shape()) {
        return Ok(false);
    }
    let k = m.min(n);
    let u_shape = matrix_with_batch_shape(m, k, batch_shape);
    let s_shape = vector_with_batch_shape(k, batch_shape);
    let vt_shape = matrix_with_batch_shape(k, n, batch_shape);
    let (Some(u), Some(s), Some(vt)) = (
        direct_slice(u, &u_shape)?,
        direct_slice(s, &s_shape)?,
        direct_slice(vt, &vt_shape)?,
    ) else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::svd::svd_workspace::<T>(m, n, false, batch, exec).map_err(provider(Op::Svd)),
    )?;
    tlinalg::svd::svd_into(
        Op::Svd,
        raw_view(OP, input)?,
        false,
        u,
        s,
        vt,
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::Svd))?;
    Ok(true)
}

pub(crate) fn svd_values_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    values: &mut TypedTensorViewMut<'_, T::RealScalar>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "svd_values_read_into";
    let (m, n, batch_shape) = matrix_core_and_batch(input.shape(), OP)?;
    reject_negative_strides(OP, input)?;
    if has_zero_dim(input.shape()) {
        return Ok(false);
    }
    let shape = vector_with_batch_shape(m.min(n), batch_shape);
    let Some(values) = direct_slice(values, &shape)? else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::svd::svd_values_workspace::<T>(m, n, batch, exec).map_err(provider(Op::SvdValues)),
    )?;
    T::svd_values_into(raw_view(OP, input)?, values, workspace.bytes_mut(), exec)
        .map_err(provider(Op::SvdValues))?;
    Ok(true)
}

pub(crate) fn qr_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    q: &mut TypedTensorViewMut<'_, T>,
    r: &mut TypedTensorViewMut<'_, T>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "qr_read_into";
    let (m, n, batch_shape) = matrix_core_and_batch(input.shape(), OP)?;
    reject_negative_strides(OP, input)?;
    if has_zero_dim(input.shape()) {
        return Ok(false);
    }
    let k = m.min(n);
    let q_shape = matrix_with_batch_shape(m, k, batch_shape);
    let r_shape = matrix_with_batch_shape(k, n, batch_shape);
    let (Some(q), Some(r)) = (direct_slice(q, &q_shape)?, direct_slice(r, &r_shape)?) else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::qr::qr_workspace::<T>(m, n, batch, exec).map_err(provider(Op::Qr)),
    )?;
    tlinalg::qr::qr_into(
        Op::Qr,
        raw_view(OP, input)?,
        q,
        r,
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::Qr))?;
    Ok(true)
}

/// The four flags of a triangular solve, in the order the backend hook takes them.
// INVARIANT: mirrors `tlinalg::triangular_solve::TriangularSolveFlags` field for field.
#[derive(Clone, Copy)]
pub(crate) struct TriangularFlags {
    pub(crate) left_side: bool,
    pub(crate) lower: bool,
    pub(crate) transpose_a: bool,
    pub(crate) unit_diagonal: bool,
}

pub(crate) fn triangular_solve_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    a: &TypedTensorView<'_, T>,
    b: &TypedTensorView<'_, T>,
    flags: TriangularFlags,
    out: &mut TypedTensorViewMut<'_, T>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "triangular_solve_read_into";
    let (_, _, batch_shape) = solve_shapes(OP, a.shape(), b.shape(), flags.left_side)?;
    reject_negative_strides(OP, a)?;
    reject_negative_strides(OP, b)?;
    if has_zero_dim(a.shape()) || has_zero_dim(b.shape()) {
        return Ok(false);
    }
    let Some(x) = direct_slice(out, b.shape())? else {
        return Ok(false);
    };
    let flags = tlinalg::triangular_solve::TriangularSolveFlags {
        left_side: flags.left_side,
        lower: flags.lower,
        transpose_a: flags.transpose_a,
        unit_diagonal: flags.unit_diagonal,
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::triangular_solve::triangular_solve_workspace::<T>(
            a.shape()[0],
            b.shape()[0],
            b.shape()[1],
            flags,
            batch,
            exec,
        )
        .map_err(provider(Op::TriangularSolve)),
    )?;
    tlinalg::triangular_solve::triangular_solve_into(
        Op::TriangularSolve,
        raw_view(OP, a)?,
        raw_view(OP, b)?,
        flags,
        x,
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::TriangularSolve))?;
    Ok(true)
}

pub(crate) fn lu_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    p: &mut TypedTensorViewMut<'_, T>,
    l: &mut TypedTensorViewMut<'_, T>,
    u: &mut TypedTensorViewMut<'_, T>,
    parity: &mut TypedTensorViewMut<'_, T>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "lu_read_into";
    let (m, n, batch_shape) = matrix_core_and_batch(input.shape(), OP)?;
    if input.strides().iter().any(|&s| s < 0) || has_zero_dim(input.shape()) {
        return Ok(false);
    }
    let k = m.min(n);
    let p_shape = matrix_with_batch_shape(m, m, batch_shape);
    let l_shape = matrix_with_batch_shape(m, k, batch_shape);
    let u_shape = matrix_with_batch_shape(k, n, batch_shape);
    let (Some(p), Some(l), Some(u), Some(parity)) = (
        direct_slice(p, &p_shape)?,
        direct_slice(l, &l_shape)?,
        direct_slice(u, &u_shape)?,
        direct_slice(parity, batch_shape)?,
    ) else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::lu::lu_workspace::<T>(m, n, batch, exec).map_err(provider(Op::Lu)),
    )?;
    tlinalg::lu::lu_into(
        Op::Lu,
        raw_view(OP, input)?,
        p,
        l,
        u,
        parity,
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::Lu))?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn full_piv_lu_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    p: &mut TypedTensorViewMut<'_, T>,
    l: &mut TypedTensorViewMut<'_, T>,
    u: &mut TypedTensorViewMut<'_, T>,
    q: &mut TypedTensorViewMut<'_, T>,
    parity: &mut TypedTensorViewMut<'_, T::RealScalar>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "full_piv_lu_read_into";
    let (m, n, batch_shape) = matrix_core_and_batch(input.shape(), OP)?;
    if input.strides().iter().any(|&s| s < 0) || has_zero_dim(input.shape()) {
        return Ok(false);
    }
    let k = m.min(n);
    let p_shape = matrix_with_batch_shape(m, m, batch_shape);
    let l_shape = matrix_with_batch_shape(m, k, batch_shape);
    let u_shape = matrix_with_batch_shape(k, n, batch_shape);
    let q_shape = matrix_with_batch_shape(n, n, batch_shape);
    let (Some(p), Some(l), Some(u), Some(q), Some(parity_out)) = (
        direct_slice(p, &p_shape)?,
        direct_slice(l, &l_shape)?,
        direct_slice(u, &u_shape)?,
        direct_slice(q, &q_shape)?,
        direct_slice(parity, batch_shape)?,
    ) else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::full_piv_lu::full_piv_lu_workspace::<T>(m, n, batch, exec)
            .map_err(provider(Op::FullPivLu)),
    )?;
    let mut parity_tmp = pooled_output::<T>(buffers, OP, "parity", batch_shape)?;
    tlinalg::full_piv_lu::full_piv_lu_into(
        Op::FullPivLu,
        raw_view(OP, input)?,
        p,
        l,
        u,
        q,
        parity_tmp.as_uninit_slice_mut(),
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::FullPivLu))?;
    let parity_filled = finish_lease(parity_tmp)?;
    for (slot, &val) in parity_out.iter_mut().zip(parity_filled.host_data()?) {
        slot.write(val.real_part());
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn full_piv_lu_truncated_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    truncation: crate::FullPivLuTruncation,
    p: &mut TypedTensorViewMut<'_, T>,
    l: &mut TypedTensorViewMut<'_, T>,
    u: &mut TypedTensorViewMut<'_, T>,
    q: &mut TypedTensorViewMut<'_, T>,
    parity: &mut TypedTensorViewMut<'_, T::RealScalar>,
    rank: &mut TypedTensorViewMut<'_, i64>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "full_piv_lu_truncated_read_into";
    crate::full_piv_lu::validate_full_piv_lu_truncation(OP, truncation)?;
    let (m, n, batch_shape) = matrix_core_and_batch(input.shape(), OP)?;
    let provider_truncation = truncation.to_provider();
    let cap = provider_truncation.capacity(m, n);
    if input.strides().iter().any(|&s| s < 0) || has_zero_dim(input.shape()) || cap == 0 {
        return Ok(false);
    }
    let p_shape = matrix_with_batch_shape(m, m, batch_shape);
    let l_shape = matrix_with_batch_shape(m, cap, batch_shape);
    let u_shape = matrix_with_batch_shape(cap, n, batch_shape);
    let q_shape = matrix_with_batch_shape(n, n, batch_shape);
    let (Some(p), Some(l), Some(u), Some(q), Some(parity_out), Some(rank_out)) = (
        direct_slice(p, &p_shape)?,
        direct_slice(l, &l_shape)?,
        direct_slice(u, &u_shape)?,
        direct_slice(q, &q_shape)?,
        direct_slice(parity, batch_shape)?,
        direct_slice(rank, batch_shape)?,
    ) else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::full_piv_lu::full_piv_lu_workspace::<T>(m, n, batch, exec)
            .map_err(provider(Op::FullPivLu)),
    )?;
    let mut parity_tmp = pooled_output::<T>(buffers, OP, "parity", batch_shape)?;
    let mut rank_stack = [MaybeUninit::new(0_usize); 1];
    let mut rank_vec = if batch > 1 {
        vec![MaybeUninit::new(0_usize); batch]
    } else {
        Vec::new()
    };
    let rank_buf: &mut [MaybeUninit<usize>] = if batch > 1 {
        &mut rank_vec
    } else {
        &mut rank_stack[..batch]
    };
    tlinalg::full_piv_lu::full_piv_lu_truncated_into(
        Op::FullPivLu,
        raw_view(OP, input)?,
        provider_truncation,
        p,
        l,
        u,
        q,
        parity_tmp.as_uninit_slice_mut(),
        rank_buf,
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::FullPivLu))?;
    let parity_filled = finish_lease(parity_tmp)?;
    for (slot, &val) in parity_out.iter_mut().zip(parity_filled.host_data()?) {
        slot.write(val.real_part());
    }
    for (slot, raw_rank) in rank_out.iter_mut().zip(rank_buf.iter()) {
        // SAFETY: every element was initialized by `MaybeUninit::new` above.
        let r = unsafe { raw_rank.assume_init() };
        let r_i64 = i64::try_from(r).map_err(|_| {
            tenferro_tensor::Error::invalid_argument(OP, "rank", "rank exceeds i64 range")
        })?;
        slot.write(r_i64);
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn rank_revealing_qr_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T>,
    options: crate::RankRevealingQrOptions,
    q: &mut TypedTensorViewMut<'_, T>,
    r: &mut TypedTensorViewMut<'_, T>,
    column_permutation: &mut TypedTensorViewMut<'_, i64>,
    rank: &mut TypedTensorViewMut<'_, i64>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "rank_revealing_qr_read_into";
    crate::rank_revealing_qr::validate_rank_revealing_qr_options(OP, options)?;
    let (m, n, batch_shape) = matrix_core_and_batch(input.shape(), OP)?;
    if options.gauge != crate::QrGauge::Raw
        || input.strides().iter().any(|&s| s < 0)
        || has_zero_dim(input.shape())
    {
        return Ok(false);
    }
    let k = m.min(n);
    let q_shape = matrix_with_batch_shape(m, k, batch_shape);
    let r_shape = matrix_with_batch_shape(k, n, batch_shape);
    let p_shape = vector_with_batch_shape(n, batch_shape);
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let r_len = checked_product(OP, "R", &r_shape)?;
    let Ok(r_offset) = usize::try_from(r.offset()) else {
        return Ok(false);
    };
    {
        let (Some(q_slice), Some(r_slice), Some(perm_slice), Some(_rank_check)) = (
            direct_slice(q, &q_shape)?,
            direct_slice(r, &r_shape)?,
            direct_slice(column_permutation, &p_shape)?,
            direct_slice(rank, batch_shape)?,
        ) else {
            return Ok(false);
        };
        crate::cpu::linalg::rank_revealing_qr::screen_non_finite(
            "rank_revealing_qr",
            input,
            batch,
            |value: T| value.is_finite(),
        )?;
        let mut workspace = pooled_workspace::<T>(
            buffers,
            tlinalg::qr::rank_revealing_qr_workspace::<T>(m, n, batch, exec)
                .map_err(provider(Op::RankRevealingQr)),
        )?;
        tlinalg::qr::rank_revealing_qr_into(
            Op::RankRevealingQr,
            raw_view(OP, input)?,
            q_slice,
            r_slice,
            perm_slice,
            workspace.bytes_mut(),
            exec,
        )
        .map_err(provider(Op::RankRevealingQr))?;
    }
    let r_storage = r.host_storage_mut()?;
    let r_data = r_storage
        .get(r_offset..r_offset.saturating_add(r_len))
        .ok_or_else(|| {
            tenferro_tensor::Error::invalid_argument(OP, "r", "destination storage out of range")
        })?;
    let ranks = crate::cpu::linalg::rank_revealing_qr::batch_ranks(
        r_data,
        k,
        n,
        batch,
        options,
        |value: T| tlinalg::qr::magnitude(value),
    )?;
    let Some(rank_slice) = direct_slice(rank, batch_shape)? else {
        return Err(tenferro_tensor::Error::Internal(
            "rank destination layout changed between preflight and write".into(),
        ));
    };
    for (slot, value) in rank_slice.iter_mut().zip(ranks) {
        slot.write(value);
    }
    Ok(true)
}
