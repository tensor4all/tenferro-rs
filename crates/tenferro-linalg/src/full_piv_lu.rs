//! Rank truncation of the complete-pivoting LU (`full_piv_lu_truncated`).
//!
//! The kernel is `tlinalg::full_piv_lu::full_piv_lu_truncated_into` (faer's truncating
//! `full_pivoting::factor::lu_in_place`); this module owns only the public options and result
//! types and the option validation.

use tenferro_tensor::Error;

/// Rank-truncation options of [`LinalgOps::full_piv_lu_truncated_with`](crate::LinalgOps).
///
/// With `k = min(m, n)`:
///
/// - `max_rank`: at most this many pivots are accepted; it also fixes the output **capacity**
///   `c = min(k, max_rank)`, so `l` is `m x c` and `u` is `c x n`.
/// - `abs_tol`, `rel_tol`: the pivot of step `j` is accepted while
///   `|pivot_j| > max(abs_tol, rel_tol * |pivot_0|)`; an absent tolerance counts as `0`.
///   `rel_tol` is relative to the **first** pivot (the largest entry of the matrix under full
///   pivoting). The first rejected pivot ends the factorization.
///
/// The default sets none of them: the factors are then bitwise those of `full_piv_lu` and the
/// rank is `min(m, n)` for every item. A tolerance must be non-negative and finite.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::FullPivLuTruncation;
///
/// let options = FullPivLuTruncation::default().max_rank(4).rel_tol(1.0e-10);
/// assert_eq!(options.max_rank, Some(4));
/// assert_eq!(options.rel_tol, Some(1.0e-10));
/// assert_eq!(options.abs_tol, None);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct FullPivLuTruncation {
    /// Accept at most this many pivots; also the output capacity. `None` keeps `min(m, n)`.
    pub max_rank: Option<usize>,
    /// Absolute pivot tolerance. `None` counts as `0`.
    pub abs_tol: Option<f64>,
    /// Pivot tolerance relative to the modulus of the first pivot. `None` counts as `0`.
    pub rel_tol: Option<f64>,
}

impl FullPivLuTruncation {
    /// Return options that accept at most `max_rank` pivots.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::FullPivLuTruncation;
    ///
    /// assert_eq!(FullPivLuTruncation::default().max_rank(3).max_rank, Some(3));
    /// ```
    pub fn max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = Some(max_rank);
        self
    }

    /// Return options with an absolute pivot tolerance.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::FullPivLuTruncation;
    ///
    /// assert_eq!(FullPivLuTruncation::default().abs_tol(1.0e-12).abs_tol, Some(1.0e-12));
    /// ```
    pub fn abs_tol(mut self, abs_tol: f64) -> Self {
        self.abs_tol = Some(abs_tol);
        self
    }

    /// Return options with a pivot tolerance relative to the first pivot.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::FullPivLuTruncation;
    ///
    /// assert_eq!(FullPivLuTruncation::default().rel_tol(1.0e-8).rel_tol, Some(1.0e-8));
    /// ```
    pub fn rel_tol(mut self, rel_tol: f64) -> Self {
        self.rel_tol = Some(rel_tol);
        self
    }

    pub(crate) fn to_provider(self) -> tlinalg::full_piv_lu::FullPivLuTruncation {
        tlinalg::full_piv_lu::FullPivLuTruncation {
            max_rank: self.max_rank,
            abs_tol: self.abs_tol,
            rel_tol: self.rel_tol,
        }
    }
}

/// Reject a negative, NaN or infinite tolerance before any backend work.
///
/// Whether a finite tolerance is also finite in the scalar's real type (`f32`) is checked by the
/// provider, which reports it as an invalid argument.
pub(crate) fn validate_full_piv_lu_truncation(
    op: &'static str,
    options: FullPivLuTruncation,
) -> tenferro_tensor::Result<()> {
    for (name, value) in [("abs_tol", options.abs_tol), ("rel_tol", options.rel_tol)] {
        if let Some(value) = value
            && (!value.is_finite() || value < 0.0)
        {
            return Err(Error::invalid_argument(
                op,
                name,
                format!("must be finite and non-negative, got {value}"),
            ));
        }
    }
    Ok(())
}

/// Rank-truncated complete-pivoting LU `P A Qᵀ ≈ L U` of an `m x n` matrix.
///
/// With the capacity `c = min(m, n, max_rank)` and a per-item `rank r <= c`, each batch item has:
///
/// - `p`: the full `m x m` row permutation matrix
/// - `l`: `m x c`, unit lower-triangular in its first `r` columns and zero in the rest
/// - `u`: `c x n`, upper-triangular in its first `r` rows and zero in the rest
/// - `q`: the full `n x n` column permutation matrix
/// - `parity`: permutation parity (real), one scalar per batch item
/// - `rank`: the number of accepted pivots `r`, one `i64` per batch item
///
/// `Pᵀ L U Q` is the rank-`r` approximation of the item. Items of one batch may stop at
/// different ranks, which is why the shapes are fixed by `c` and the rank is an output.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::FullPivLuTruncated;
///
/// let r = FullPivLuTruncated { p: 1, l: 2, u: 3, q: 4, parity: 5.0, rank: 6 };
/// let FullPivLuTruncated { p, l, u, q, parity, rank } = r;
/// assert_eq!((p, l, u, q, parity, rank), (1, 2, 3, 4, 5.0, 6));
/// ```
#[derive(Clone, Debug)]
pub struct FullPivLuTruncated<V, R = V, I = V> {
    /// See the type-level documentation.
    pub p: V,
    /// See the type-level documentation.
    pub l: V,
    /// See the type-level documentation.
    pub u: V,
    /// See the type-level documentation.
    pub q: V,
    /// See the type-level documentation.
    pub parity: R,
    /// See the type-level documentation.
    pub rank: I,
}
