//! The public gauge of `eig` eigenvector columns.
//!
//! `eig` promises unit 2-norm columns, which the numeric library does not deliver, so the
//! backend seam normalizes them. A caller that drives `tlinalg` eig itself - a kernel that
//! batches square blocks on a lane token, say - has to produce the same values and the same
//! typed failure as `eig`; publishing the routine is what makes that possible without a copy
//! of the arithmetic (#2387).

use num_complex::Complex;
use num_traits::cast::AsPrimitive;
use num_traits::{Float, NumAssign};

use crate::error::into_tensor_error;
use crate::Error;

/// Normalize the eigenvector columns of a batch of `n x n` column-major blocks in place.
///
/// `vectors` holds `n * n` complex elements per batch item, blocks back to back, and only
/// the first `batch_count` blocks are read and written. Each block is normalized column by
/// column to unit 2-norm, the gauge `eig` documents.
///
/// The arithmetic is the one `eig` uses: each column is scaled by its largest component
/// before the squares are summed, and the unit components are written directly in that scaled
/// domain. No intermediate is the column's true norm, which can exceed the element type even
/// when every component and every normalized component is representable. A finite column of
/// large magnitude therefore does not square to infinity and one of tiny magnitude does not
/// square to zero.
///
/// A column that cannot be normalized - every component zero, or a non-finite component - is
/// reported as `Error::NonFinite` with `op: "eig"` and `role: "eigenvector column"`, the
/// failure `eig` raises.
///
/// The whole slice is validated before anything is written, so an `Err` leaves `vectors`
/// untouched.
///
/// # Errors
///
/// A [`tenferro_tensor::Error`] with a validation source when `n` is zero, when
/// `n * n * batch_count` overflows `usize`, or when `vectors` is shorter than that product;
/// and a numerical failure carrying [`Error::NonFinite`] for a column with no unit gauge.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tenferro_linalg::normalize_eig_vectors;
///
/// // One 2x2 column-major block: columns (2, 0) and (0, 3i).
/// let mut vectors = [
///     Complex64::new(2.0, 0.0),
///     Complex64::new(0.0, 0.0),
///     Complex64::new(0.0, 0.0),
///     Complex64::new(0.0, 3.0),
/// ];
/// normalize_eig_vectors(&mut vectors, 2, 1)?;
/// assert_eq!(vectors[0], Complex64::new(1.0, 0.0));
/// assert_eq!(vectors[3], Complex64::new(0.0, 1.0));
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub fn normalize_eig_vectors<R>(
    vectors: &mut [Complex<R>],
    n: usize,
    batch_count: usize,
) -> tenferro_tensor::Result<()>
where
    R: Float + NumAssign + AsPrimitive<f64> + 'static,
    f64: AsPrimitive<R>,
{
    let block = n.checked_mul(n).filter(|_| n > 0).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(
            "eig",
            "vectors",
            "n must be non-zero to name a column",
        )
    })?;
    let needed = block.checked_mul(batch_count).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(
            "eig",
            "vectors",
            "the eigenvector element count overflows usize",
        )
    })?;
    if vectors.len() < needed {
        return Err(tenferro_tensor::Error::invalid_argument(
            "eig",
            "vectors",
            format!(
                "{} elements hold {batch_count} blocks of {n}x{n}, {needed} needed",
                vectors.len()
            ),
        ));
    }

    // Validate every column before writing any of them: an `Err` leaves the caller's
    // buffer untouched, as the contract says.
    for block in vectors[..needed].chunks_exact(block) {
        for column in block.chunks_exact(n) {
            if scaled_column_norm(column).is_none() {
                return Err(non_finite_column());
            }
        }
    }

    for block in vectors[..needed].chunks_exact_mut(block) {
        for column in block.chunks_exact_mut(n) {
            let (magnitude, norm) = scaled_column_norm(column).ok_or_else(non_finite_column)?;
            // Divide by the largest component and then by the scaled norm, both in f64, and
            // cast only the unit component back. Materializing `magnitude * norm` in `R` is
            // what overflowed when the true norm exceeded `R::MAX`.
            for value in column.iter_mut() {
                let re: f64 = value.re.as_() / magnitude / norm;
                let im: f64 = value.im.as_() / magnitude / norm;
                value.re = re.as_();
                value.im = im.as_();
            }
        }
    }
    Ok(())
}

/// The largest component magnitude of one column and its norm after scaling by that magnitude.
///
/// Both values stay in `f64`. The scaled norm lies in `[1, sqrt(len)]`, so it cannot overflow
/// even when the column's true norm is larger than the element type's maximum. `None` means the
/// column has no unit gauge.
fn scaled_column_norm<R>(column: &[Complex<R>]) -> Option<(f64, f64)>
where
    R: Float + AsPrimitive<f64> + 'static,
{
    let magnitude = column
        .iter()
        .map(|value| {
            let re: f64 = value.re.abs().as_();
            let im: f64 = value.im.abs().as_();
            re.max(im)
        })
        .fold(0.0_f64, f64::max);
    if magnitude == 0.0 || !magnitude.is_finite() {
        return None;
    }
    let sum = column
        .iter()
        .map(|value| {
            let re: f64 = value.re.as_() / magnitude;
            let im: f64 = value.im.as_() / magnitude;
            re * re + im * im
        })
        .sum::<f64>();
    let norm = sum.sqrt();
    if !sum.is_finite() || !norm.is_finite() || norm == 0.0 {
        return None;
    }
    Some((magnitude, norm))
}

/// The failure `eig` raises for an eigenvector column with no unit gauge.
fn non_finite_column() -> tenferro_tensor::Error {
    into_tensor_error(
        "eig",
        Error::NonFinite {
            op: "eig",
            role: "eigenvector column",
        },
    )
}

#[cfg(test)]
mod tests;
