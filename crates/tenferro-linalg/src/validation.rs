use tenferro_runtime::{DType, Error, Result};
use tenferro_tensor::DotGeneralConfig;

/// Validate rank-1 operands for `outer` and return its dot-general config
/// (no contracting dimensions and no batch dimensions).
pub(crate) fn outer_dot_general_config(
    lhs_rank: usize,
    rhs_rank: usize,
) -> tenferro_tensor::Result<DotGeneralConfig> {
    if lhs_rank != 1 {
        return Err(tenferro_tensor::Error::rank_mismatch("outer", 1, lhs_rank));
    }
    if rhs_rank != 1 {
        return Err(tenferro_tensor::Error::rank_mismatch("outer", 1, rhs_rank));
    }
    Ok(DotGeneralConfig {
        lhs_contracting_dims: [].as_slice().into(),
        rhs_contracting_dims: [].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    })
}

/// `[rows, cols, batch...]` as an inline shape (no heap allocation up to `INLINE_RANK`).
pub(crate) fn matrix_with_batch_shape(
    rows: usize,
    cols: usize,
    batch_shape: &[usize],
) -> tenferro_tensor::ShapeVec {
    let mut shape = tenferro_tensor::ShapeVec::new();
    shape.push(rows);
    shape.push(cols);
    shape.extend_from_slice(batch_shape);
    shape
}

/// `[len, batch...]` as an inline shape (no heap allocation up to `INLINE_RANK`).
pub(crate) fn vector_with_batch_shape(
    len: usize,
    batch_shape: &[usize],
) -> tenferro_tensor::ShapeVec {
    let mut shape = tenferro_tensor::ShapeVec::new();
    shape.push(len);
    shape.extend_from_slice(batch_shape);
    shape
}

/// `(rows, cols, batch shape)` of a rank-`2 + B` operand.
pub(crate) fn matrix_core_and_batch<'s>(
    shape: &'s [usize],
    op: &'static str,
) -> tenferro_tensor::Result<(usize, usize, &'s [usize])> {
    if shape.len() < 2 {
        return Err(tenferro_tensor::Error::rank_mismatch(op, 2, shape.len()));
    }
    Ok((shape[0], shape[1], &shape[2..]))
}

/// Validate that `shape` is a batched matrix with equal row and column extents.
///
/// Square-only linalg operations call this at their public boundary before any
/// empty-input shortcut or factorization. A rank below two is a rank mismatch;
/// unequal matrix extents are a shape mismatch.
pub(crate) fn validate_square_matrix(
    op: &'static str,
    shape: &[usize],
) -> tenferro_tensor::Result<()> {
    if shape.len() < 2 {
        return Err(tenferro_tensor::Error::rank_mismatch(op, 2, shape.len()));
    }
    if shape[0] != shape[1] {
        return Err(tenferro_tensor::Error::shape_mismatch(
            op,
            vec![shape[0]],
            vec![shape[1]],
        ));
    }
    Ok(())
}

pub(crate) fn validate_lstsq(
    op: &'static str,
    dtype: DType,
    a_rank: usize,
    b_rank: usize,
    shape: impl FnOnce() -> Result<(usize, usize)>,
    wide_error: impl FnOnce(String) -> Error,
) -> Result<()> {
    ensure_float_or_complex(op, dtype)?;
    ensure_min_rank(op, a_rank, 2)?;
    ensure_min_rank(op, b_rank, 2)?;
    let (m, n) = shape()?;
    if m < n {
        return Err(wide_error(format!(
            "lstsq requires a tall or square matrix (rows {m} >= cols {n}); \
             underdetermined (wide) systems are not supported"
        )));
    }
    Ok(())
}

// Validate the complete solve before a composite performs its first LU kernel.
#[cfg(feature = "autodiff")]
pub(crate) fn validate_solve_inputs(
    a_dtype: DType,
    a: &[usize],
    b_dtype: DType,
    b: &[usize],
) -> Result<()> {
    const OP: &str = "solve";
    ensure_float_or_complex(OP, a_dtype)?;
    if a_dtype != b_dtype {
        return Err(tenferro_tensor::Error::dtype_mismatch(OP, a_dtype, b_dtype).into());
    }
    ensure_min_rank(OP, a.len(), 2)?;
    ensure_min_rank(OP, b.len(), 2)?;
    // INVARIANT: ranks were checked above; compute dimensions precede batches.
    let rhs_batch = if b.len() == a.len() - 1 {
        &b[1..]
    } else {
        &b[2..]
    };
    if a[0] != a[1] || b[0] != a[0] || rhs_batch != &a[2..] {
        return Err(tenferro_tensor::Error::shape_mismatch(OP, a.to_vec(), b.to_vec()).into());
    }
    Ok(())
}

pub(crate) fn ensure_float_or_complex(op: &'static str, dtype: DType) -> Result<()> {
    match dtype {
        DType::F32 | DType::F64 | DType::C32 | DType::C64 => Ok(()),
        DType::I32 | DType::I64 | DType::Bool | DType::External(_) => Err(Error::TensorRuntime(
            crate::error::unsupported_dtype(op, dtype),
        )),
    }
}

fn ensure_min_rank(op: &'static str, actual: usize, expected: usize) -> Result<()> {
    if actual < expected {
        return Err(Error::TensorRuntime(tenferro_tensor::Error::rank_mismatch(
            op, expected, actual,
        )));
    }
    Ok(())
}
