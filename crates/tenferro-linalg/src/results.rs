//! Structured results of linear-algebra decompositions (the #2552 grammar).

/// Thin or full singular value decomposition `A = U diag(S) Vh`.
///
/// Field order equals the former tuple order `(U, S, Vh)`.
///
/// - `u`: left singular vectors
/// - `s`: singular values
/// - `vh`: conjugate transpose of the right singular vectors
///
/// # Examples
///
/// ```
/// use tenferro_linalg::Svd;
///
/// let r = Svd { u: 1, s: 2.0, vh: 3 };
/// let Svd { u, s, vh } = r;
/// assert_eq!((u, s, vh), (1, 2.0, 3));
/// ```
#[derive(Clone, Debug)]
pub struct Svd<V, R = V> {
    /// See the type-level documentation.
    pub u: V,
    /// See the type-level documentation.
    pub s: R,
    /// See the type-level documentation.
    pub vh: V,
}

/// QR decomposition `A = Q R`.
///
/// Field order equals the former tuple order `(Q, R)`.
///
/// - `q`: orthonormal factor
/// - `r`: upper-triangular factor
///
/// # Examples
///
/// ```
/// use tenferro_linalg::Qr;
///
/// let r = Qr { q: 1, r: 2 };
/// let Qr { q, r } = r;
/// assert_eq!((q, r), (1, 2));
/// ```
#[derive(Clone, Debug)]
pub struct Qr<V> {
    /// See the type-level documentation.
    pub q: V,
    /// See the type-level documentation.
    pub r: V,
}

/// Partial-pivot LU decomposition `P A = L U`.
///
/// Field order equals the former tuple order `(P, L, U, parity)`.
///
/// - `p`: the permutation MATRIX tensor (not a pivot index vector)
/// - `l`: unit lower-triangular factor
/// - `u`: upper-triangular factor
/// - `parity`: permutation parity
///
/// # Examples
///
/// ```
/// use tenferro_linalg::Lu;
///
/// let r = Lu { p: 1, l: 2, u: 3, parity: 4.0 };
/// let Lu { p, l, u, parity } = r;
/// assert_eq!((p, l, u, parity), (1, 2, 3, 4.0));
/// ```
#[derive(Clone, Debug)]
pub struct Lu<V, R = V> {
    /// See the type-level documentation.
    pub p: V,
    /// See the type-level documentation.
    pub l: V,
    /// See the type-level documentation.
    pub u: V,
    /// See the type-level documentation.
    pub parity: R,
}

/// Full-pivot LU decomposition `P A Qᵀ = L U`, equivalently `A = Pᵀ L U Q`.
///
/// Field order equals the former tuple order `(P, L, U, Q, parity)`. For an `m x n` input
/// (square or rectangular) with `k = min(m, n)`, each batch item has:
///
/// - `p`: `m x m` row permutation MATRIX tensor (not a pivot index vector)
/// - `l`: `m x k` unit lower-triangular factor
/// - `u`: `k x n` upper-triangular factor
/// - `q`: `n x n` column permutation matrix tensor
/// - `parity`: permutation parity, one scalar per batch item
///
/// # Examples
///
/// ```
/// use tenferro_linalg::FullPivLu;
///
/// let r = FullPivLu { p: 1, l: 2, u: 3, q: 4, parity: 5.0 };
/// let FullPivLu { p, l, u, q, parity } = r;
/// assert_eq!((p, l, u, q, parity), (1, 2, 3, 4, 5.0));
/// ```
#[derive(Clone, Debug)]
pub struct FullPivLu<V, R = V> {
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
}

/// General eigendecomposition.
///
/// Field order equals the former tuple order `(values, vectors)`.
///
/// - `values`: eigenvalues
/// - `vectors`: eigenvectors
///
/// # Examples
///
/// ```
/// use tenferro_linalg::Eig;
///
/// let r = Eig { values: 1, vectors: 2 };
/// let Eig { values, vectors } = r;
/// assert_eq!((values, vectors), (1, 2));
/// ```
#[derive(Clone, Debug)]
pub struct Eig<C> {
    /// See the type-level documentation.
    pub values: C,
    /// See the type-level documentation.
    pub vectors: C,
}

/// Hermitian/symmetric eigendecomposition.
///
/// Field order equals the former tuple order `(values, vectors)`.
///
/// - `values`: real eigenvalues
/// - `vectors`: eigenvectors
///
/// # Examples
///
/// ```
/// use tenferro_linalg::Eigh;
///
/// let r = Eigh { values: 1.0, vectors: 2 };
/// let Eigh { values, vectors } = r;
/// assert_eq!((values, vectors), (1.0, 2));
/// ```
#[derive(Clone, Debug)]
pub struct Eigh<V, R = V> {
    /// See the type-level documentation.
    pub values: R,
    /// See the type-level documentation.
    pub vectors: V,
}

/// Sign and log-absolute-value of the determinant.
///
/// Field order equals the former tuple order `(sign, log|det|)`.
///
/// - `sign`: sign (or phase) of the determinant
/// - `log_abs_det`: `log|det|`
///
/// # Examples
///
/// ```
/// use tenferro_linalg::Slogdet;
///
/// let r = Slogdet { sign: 1, log_abs_det: 2.0 };
/// let Slogdet { sign, log_abs_det } = r;
/// assert_eq!((sign, log_abs_det), (1, 2.0));
/// ```
#[derive(Clone, Debug)]
pub struct Slogdet<V, R = V> {
    /// See the type-level documentation.
    pub sign: V,
    /// See the type-level documentation.
    pub log_abs_det: R,
}

/// Packed partial-pivot LU factors, as `LinalgBackend::lu_factor` returns them.
///
/// - `packed_lu`: `L` (unit diagonal implied) and `U` packed in one matrix
/// - `pivots`: the row-interchange sequence
/// - `parity`: permutation parity
///
/// # Examples
///
/// ```
/// use tenferro_linalg::LuFactor;
///
/// let r = LuFactor { packed_lu: 1, pivots: 2, parity: 3 };
/// let LuFactor { packed_lu, pivots, parity } = r;
/// assert_eq!((packed_lu, pivots, parity), (1, 2, 3));
/// ```
#[derive(Clone, Debug)]
pub struct LuFactor<V> {
    /// See the type-level documentation.
    pub packed_lu: V,
    /// See the type-level documentation.
    pub pivots: V,
    /// See the type-level documentation.
    pub parity: V,
}

/// The solution of `a x = b` together with the packed factors of `a`, as
/// `LinalgBackend::lu_factor_solve` returns them.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::LuFactorSolve;
///
/// let r = LuFactorSolve { x: 1, packed_lu: 2, pivots: 3 };
/// let LuFactorSolve { x, packed_lu, pivots } = r;
/// assert_eq!((x, packed_lu, pivots), (1, 2, 3));
/// ```
#[derive(Clone, Debug)]
pub struct LuFactorSolve<V> {
    /// See the type-level documentation.
    pub x: V,
    /// See the type-level documentation.
    pub packed_lu: V,
    /// See the type-level documentation.
    pub pivots: V,
}

/// Conversions between the fixed result structs and the positional output list
/// of the extension runtime (the dtype-erased graph boundary) and of the CUDA
/// provider, which still assembles its outputs positionally.
pub(crate) mod positional {
    use super::{Eig, Eigh, FullPivLu, Lu, LuFactor, LuFactorSolve, Qr, Svd};
    use crate::{FullPivLuTruncated, RankRevealingQrResult};
    use tenferro_tensor::{Error, Result, Tensor};

    fn arity(op: &'static str, expected: usize, actual: usize) -> Error {
        Error::Internal(format!(
            "{op} backend contract expected {expected} outputs, got {actual}"
        ))
    }

    fn take<const N: usize>(op: &'static str, outputs: Vec<Tensor>) -> Result<[Tensor; N]> {
        let count = outputs.len();
        <[Tensor; N]>::try_from(outputs).map_err(|_| arity(op, N, count))
    }

    /// Build a result struct from, and flatten it to, the positional output list.
    pub(crate) trait Positional: Sized {
        /// Positional output list, in field order.
        fn into_outputs(self) -> Vec<Tensor>;
        /// The inverse of [`Positional::into_outputs`].
        #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self>;
    }

    impl Positional for Svd<Tensor, Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.u, self.s, self.vh]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [u, s, vh] = take(op, outputs)?;
            Ok(Self { u, s, vh })
        }
    }
    impl Positional for Qr<Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.q, self.r]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [q, r] = take(op, outputs)?;
            Ok(Self { q, r })
        }
    }
    impl Positional for Eigh<Tensor, Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.values, self.vectors]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [values, vectors] = take(op, outputs)?;
            Ok(Self { values, vectors })
        }
    }
    impl Positional for Eig<Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.values, self.vectors]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [values, vectors] = take(op, outputs)?;
            Ok(Self { values, vectors })
        }
    }
    impl Positional for Lu<Tensor, Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.p, self.l, self.u, self.parity]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [p, l, u, parity] = take(op, outputs)?;
            Ok(Self { p, l, u, parity })
        }
    }
    impl Positional for FullPivLu<Tensor, Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.p, self.l, self.u, self.q, self.parity]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [p, l, u, q, parity] = take(op, outputs)?;
            Ok(Self { p, l, u, q, parity })
        }
    }
    impl Positional for FullPivLuTruncated<Tensor, Tensor, Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.p, self.l, self.u, self.q, self.parity, self.rank]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [p, l, u, q, parity, rank] = take(op, outputs)?;
            Ok(Self {
                p,
                l,
                u,
                q,
                parity,
                rank,
            })
        }
    }
    impl Positional for RankRevealingQrResult<Tensor, Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.q, self.r, self.column_permutation, self.rank]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [q, r, column_permutation, rank] = take(op, outputs)?;
            Ok(Self {
                q,
                r,
                column_permutation,
                rank,
            })
        }
    }
    /// Run an in-place gauge routine that takes the outputs as a slice, on a result struct,
    /// without a heap vector: the fields move into a fixed array and back.
    pub(crate) trait GaugeInPlace: Sized {
        fn gauge(self, apply: impl FnOnce(&mut [Tensor]) -> Result<()>) -> Result<Self>;
    }
    impl GaugeInPlace for Svd<Tensor, Tensor> {
        fn gauge(self, apply: impl FnOnce(&mut [Tensor]) -> Result<()>) -> Result<Self> {
            let mut a = [self.u, self.s, self.vh];
            apply(&mut a)?;
            let [u, s, vh] = a;
            Ok(Self { u, s, vh })
        }
    }
    impl GaugeInPlace for Qr<Tensor> {
        fn gauge(self, apply: impl FnOnce(&mut [Tensor]) -> Result<()>) -> Result<Self> {
            let mut a = [self.q, self.r];
            apply(&mut a)?;
            let [q, r] = a;
            Ok(Self { q, r })
        }
    }
    impl GaugeInPlace for Eigh<Tensor, Tensor> {
        fn gauge(self, apply: impl FnOnce(&mut [Tensor]) -> Result<()>) -> Result<Self> {
            let mut a = [self.values, self.vectors];
            apply(&mut a)?;
            let [values, vectors] = a;
            Ok(Self { values, vectors })
        }
    }

    impl Positional for LuFactor<Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.packed_lu, self.pivots, self.parity]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [packed_lu, pivots, parity] = take(op, outputs)?;
            Ok(Self {
                packed_lu,
                pivots,
                parity,
            })
        }
    }
    impl Positional for LuFactorSolve<Tensor> {
        fn into_outputs(self) -> Vec<Tensor> {
            vec![self.x, self.packed_lu, self.pivots]
        }
        fn from_outputs(op: &'static str, outputs: Vec<Tensor>) -> Result<Self> {
            let [x, packed_lu, pivots] = take(op, outputs)?;
            Ok(Self {
                x,
                packed_lu,
                pivots,
            })
        }
    }

    impl From<Svd<Tensor, Tensor>> for (Tensor, Tensor, Tensor) {
        fn from(r: Svd<Tensor, Tensor>) -> Self {
            (r.u, r.s, r.vh)
        }
    }
    impl From<Qr<Tensor>> for (Tensor, Tensor) {
        fn from(r: Qr<Tensor>) -> Self {
            (r.q, r.r)
        }
    }
    impl From<Eigh<Tensor, Tensor>> for (Tensor, Tensor) {
        fn from(r: Eigh<Tensor, Tensor>) -> Self {
            (r.values, r.vectors)
        }
    }
    impl From<Eig<Tensor>> for (Tensor, Tensor) {
        fn from(r: Eig<Tensor>) -> Self {
            (r.values, r.vectors)
        }
    }
    impl From<Lu<Tensor, Tensor>> for (Tensor, Tensor, Tensor, Tensor) {
        fn from(r: Lu<Tensor, Tensor>) -> Self {
            (r.p, r.l, r.u, r.parity)
        }
    }
    impl From<FullPivLu<Tensor, Tensor>> for (Tensor, Tensor, Tensor, Tensor, Tensor) {
        fn from(r: FullPivLu<Tensor, Tensor>) -> Self {
            (r.p, r.l, r.u, r.q, r.parity)
        }
    }
    impl From<RankRevealingQrResult<Tensor, Tensor>> for (Tensor, Tensor, Tensor, Tensor) {
        fn from(r: RankRevealingQrResult<Tensor, Tensor>) -> Self {
            (r.q, r.r, r.column_permutation, r.rank)
        }
    }
}
