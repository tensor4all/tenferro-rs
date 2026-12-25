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

use strided_view::RawStridedRef;
use tcontract_exec::Exec;
use tenferro_cpu::{BufferPool, UninitOutput};
use tenferro_tensor::{ShapeVec, StrideVec, TypedTensorView, TypedTensorViewMut};
use tlinalg::Op;

use super::{
    checked_product, has_zero_dim, matrix_core_and_batch, matrix_with_batch_shape,
    pooled_workspace, provider, raw_view, reject_negative_strides, solve_shapes,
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

/// A vector RHS is passed to the provider as a one-column matrix.
pub(crate) fn full_piv_lu_solve_into<T: FaerLinalg>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    a: &TypedTensorView<'_, T>,
    b: &TypedTensorView<'_, T>,
    vector_rhs: bool,
    out: &mut TypedTensorViewMut<'_, T>,
) -> tenferro_tensor::Result<bool> {
    const OP: &str = "full_piv_lu_solve_read_into";
    let mut column_shape = ShapeVec::new();
    let mut column_strides = StrideVec::new();
    let rhs_shape = if vector_rhs {
        if b.shape().len() >= tenferro_tensor::INLINE_RANK {
            return Ok(false);
        }
        column_shape.extend_from_slice(b.shape());
        column_shape.insert(1, 1);
        column_shape.as_slice()
    } else {
        b.shape()
    };
    let (n, nrhs, batch_shape) = solve_shapes(OP, a.shape(), rhs_shape, true)?;
    let reversed = |strides: &[isize]| strides.iter().any(|&stride| stride < 0);
    if has_zero_dim(a.shape())
        || has_zero_dim(b.shape())
        || reversed(a.strides())
        || reversed(b.strides())
    {
        return Ok(false);
    }
    let Some(x) = direct_slice(out, b.shape())? else {
        return Ok(false);
    };
    let batch = checked_product(OP, "batch shape", batch_shape)?;
    let rhs = if vector_rhs {
        // The inserted column axis has extent one, so its stride is never stepped.
        column_strides.extend_from_slice(b.strides());
        column_strides.insert(1, 1);
        RawStridedRef::new(b.host_storage()?, rhs_shape, &column_strides, b.offset())
            .map_err(|error| tenferro_tensor::Error::invalid_argument(OP, "b", error.to_string()))?
    } else {
        raw_view(OP, b)?
    };
    let mut workspace = pooled_workspace::<T>(
        buffers,
        tlinalg::full_piv_lu::full_piv_lu_solve_workspace::<T>(n, nrhs, batch, exec)
            .map_err(provider(Op::FullPivLuSolve)),
    )?;
    // A later singular item must not publish the solutions of earlier items.
    let mut staged = if batch > 1 {
        Some(UninitOutput::<T>::new(buffers, [x.len()])?)
    } else {
        None
    };
    let target = staged
        .as_mut()
        .map_or(&mut *x, |out| out.as_uninit_slice_mut());
    tlinalg::full_piv_lu::full_piv_lu_solve_into(
        Op::FullPivLuSolve,
        raw_view(OP, a)?,
        rhs,
        false,
        target,
        workspace.bytes_mut(),
        exec,
    )
    .map_err(provider(Op::FullPivLuSolve))?;
    if let Some(mut staged) = staged {
        x.copy_from_slice(staged.as_uninit_slice_mut());
    }
    Ok(true)
}
