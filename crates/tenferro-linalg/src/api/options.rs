//! Options structs of the linear-algebra operations (the #2552 grammar).
//!
//! An operation has an `XxxOptions` only when it has semantic options (#2552
//! Q14); `solve`, `lstsq`, `lu`, `eig`, `det` and the other operations without
//! settings have none and no `_with` form. All are `#[non_exhaustive]`: build
//! them with `Default::default()` and the setters, whose names equal the field
//! names. `SvdOptions`, `QrOptions`, `EighOptions` and
//! `RankRevealingQrOptions` keep their definitions in the modules that own
//! their gauge enums and are re-exported from the crate root next to these.

use tenferro_tensor::AxisVec;

use crate::extension::{EighDriver, SvdDriver};
use crate::flags::{Diag, KeepDims, MatOp, Side, Uplo};

/// Options for singular values only.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::{SvdDriver, SvdvalsOptions};
///
/// let options = SvdvalsOptions::default().driver(SvdDriver::QrBased);
/// assert_eq!(options.driver, SvdDriver::QrBased);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct SvdvalsOptions {
    /// Algorithm family: a hint for providers that can choose a driver; the
    /// current CPU provider ignores it.
    pub driver: SvdDriver,
}

impl SvdvalsOptions {
    /// Return options with an explicit SVD driver.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{SvdDriver, SvdvalsOptions};
    ///
    /// let options = SvdvalsOptions::default().driver(SvdDriver::Jacobi);
    /// assert_eq!(options.driver, SvdDriver::Jacobi);
    /// ```
    pub fn driver(mut self, driver: SvdDriver) -> Self {
        self.driver = driver;
        self
    }
}

/// Options for Hermitian eigenvalues only.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::{EighDriver, EigvalshOptions};
///
/// let options = EigvalshOptions::default().driver(EighDriver::Jacobi);
/// assert_eq!(options.driver, EighDriver::Jacobi);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct EigvalshOptions {
    /// Algorithm family: a hint for providers that can choose a driver; the
    /// current CPU provider ignores it.
    pub driver: EighDriver,
}

impl EigvalshOptions {
    /// Return options with an explicit eigensolver driver.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{EighDriver, EigvalshOptions};
    ///
    /// let options = EigvalshOptions::default().driver(EighDriver::DivideAndConquer);
    /// assert_eq!(options.driver, EighDriver::DivideAndConquer);
    /// ```
    pub fn driver(mut self, driver: EighDriver) -> Self {
        self.driver = driver;
        self
    }
}

/// Options for a triangular solve.
///
/// The defaults (`Left`, `Lower`, `None`, `NonUnit`) solve `a x = b` with the
/// lower triangle of `a`.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::{Diag, MatOp, Side, TriangularSolveOptions, Uplo};
///
/// let options = TriangularSolveOptions::default()
///     .side(Side::Right)
///     .uplo(Uplo::Upper)
///     .op(MatOp::Transpose)
///     .diag(Diag::Unit);
/// assert_eq!(options.side, Side::Right);
/// assert_eq!(options.uplo, Uplo::Upper);
/// assert_eq!(options.op, MatOp::Transpose);
/// assert_eq!(options.diag, Diag::Unit);
/// ```
///
/// `MatOp::Adjoint` works for complex matrices too: it conjugates the triangle
/// it reads before transposing it, so `a^H x = b` is solved, not `a^T x = b`.
///
/// ```
/// use num_complex::Complex64;
/// use tenferro_cpu::CpuEngine;
/// use tenferro_linalg::{LinalgOps, MatOp, TriangularSolveOptions};
/// use tenferro_tensor::Tensor;
///
/// let mut engine = CpuEngine::serial();
/// // The lower triangle of [[1 + i, 0], [2, 3 - i]] as a column-major matrix.
/// let a = Tensor::from_vec_col_major(
///     vec![2, 2],
///     vec![
///         Complex64::new(1.0, 1.0),
///         Complex64::new(2.0, 0.0),
///         Complex64::new(0.0, 0.0),
///         Complex64::new(3.0, -1.0),
///     ],
/// )?;
/// // a^H = [[1 - i, 2], [0, 3 + i]]; solving a^H x = [1, 1] gives
/// // x = [0.1 + 0.3i, 0.3 - 0.1i].
/// let b = Tensor::from_vec_col_major(vec![2, 1], vec![Complex64::new(1.0, 0.0); 2])?;
/// let x = a.triangular_solve_with(
///     &b,
///     &TriangularSolveOptions::default().op(MatOp::Adjoint),
///     &mut engine,
/// )?;
/// let x = x.as_slice::<Complex64>()?;
/// assert!((x[0] - Complex64::new(0.1, 0.3)).norm() < 1e-12, "{x:?}");
/// assert!((x[1] - Complex64::new(0.3, -0.1)).norm() < 1e-12, "{x:?}");
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct TriangularSolveOptions {
    /// Which side the matrix acts from.
    pub side: Side,
    /// Which triangle of the matrix is referenced.
    pub uplo: Uplo,
    /// Transformation applied to the matrix. `MatOp::Adjoint` of a complex
    /// matrix conjugates the triangle it reads before the transpose.
    pub op: MatOp,
    /// Whether the diagonal is implicitly one.
    pub diag: Diag,
}

impl TriangularSolveOptions {
    /// Return options with the requested side.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{Side, TriangularSolveOptions};
    ///
    /// assert_eq!(TriangularSolveOptions::default().side(Side::Right).side, Side::Right);
    /// ```
    pub fn side(mut self, side: Side) -> Self {
        self.side = side;
        self
    }

    /// Return options with the requested triangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{TriangularSolveOptions, Uplo};
    ///
    /// assert_eq!(TriangularSolveOptions::default().uplo(Uplo::Upper).uplo, Uplo::Upper);
    /// ```
    pub fn uplo(mut self, uplo: Uplo) -> Self {
        self.uplo = uplo;
        self
    }

    /// Return options with the requested matrix transformation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{MatOp, TriangularSolveOptions};
    ///
    /// assert_eq!(TriangularSolveOptions::default().op(MatOp::Transpose).op, MatOp::Transpose);
    /// ```
    pub fn op(mut self, op: MatOp) -> Self {
        self.op = op;
        self
    }

    /// Return options with the requested diagonal convention.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{Diag, TriangularSolveOptions};
    ///
    /// assert_eq!(TriangularSolveOptions::default().diag(Diag::Unit).diag, Diag::Unit);
    /// ```
    pub fn diag(mut self, diag: Diag) -> Self {
        self.diag = diag;
        self
    }
}

/// Options for a Cholesky factorization.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::{CholeskyOptions, Uplo};
///
/// let options = CholeskyOptions::default();
/// assert_eq!(options.uplo, Uplo::Lower);
/// assert_eq!(options.uplo(Uplo::Upper).uplo, Uplo::Upper);
/// ```
///
/// The upper factor is the conjugate transpose of the lower one, so both
/// options read the same lower triangle of `a`:
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tenferro_linalg::{CholeskyOptions, LinalgOps, Uplo};
/// use tenferro_tensor::Tensor;
///
/// let mut engine = CpuEngine::serial();
/// let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
/// let l = a.cholesky(&mut engine)?;
/// let u = a.cholesky_with(&CholeskyOptions::default().uplo(Uplo::Upper), &mut engine)?;
/// // l = [[2, 0], [1, sqrt(2)]], u = l^H = [[2, 1], [0, sqrt(2)]].
/// let expected = [2.0, 0.0, 1.0, 2.0_f64.sqrt()];
/// let u = u.as_slice::<f64>()?;
/// assert!(
///     u.iter().zip(expected).all(|(x, y)| (x - y).abs() < 1e-12),
///     "{u:?} != {expected:?}"
/// );
/// # let _ = l;
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct CholeskyOptions {
    /// Which triangular factor is returned: `Lower` gives `a = l l^H`, `Upper`
    /// gives `a = u^H u` with `u = l^H`.
    ///
    /// Either way only the lower triangle of `a` is read, so the two factors
    /// come from one factorization; `Upper` derives `u` as the conjugate
    /// transpose of the lower factor rather than factorizing again.
    pub uplo: Uplo,
}

impl CholeskyOptions {
    /// Return options with the requested triangle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{CholeskyOptions, Uplo};
    ///
    /// assert_eq!(CholeskyOptions::default().uplo(Uplo::Upper).uplo, Uplo::Upper);
    /// ```
    pub fn uplo(mut self, uplo: Uplo) -> Self {
        self.uplo = uplo;
        self
    }
}

/// Options for the Moore-Penrose pseudoinverse.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::PinvOptions;
///
/// assert_eq!(PinvOptions::default().rtol, None);
/// assert_eq!(PinvOptions::default().rtol(Some(1.0e-10)).rtol, Some(1.0e-10));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct PinvOptions {
    /// Relative singular-value cutoff. `None` uses `eps * max(m, n)` of the
    /// input dtype; `Some(rtol)` uses `rtol` (negative values act as zero).
    pub rtol: Option<f64>,
}

impl PinvOptions {
    /// Return options with an explicit relative cutoff.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::PinvOptions;
    ///
    /// assert_eq!(PinvOptions::default().rtol(Some(1.0e-8)).rtol, Some(1.0e-8));
    /// ```
    pub fn rtol(mut self, rtol: Option<f64>) -> Self {
        self.rtol = rtol;
        self
    }
}

/// The order of a norm.
///
/// Each variant maps one to one onto the former `Option<f64>` argument:
/// `Frobenius` is `None`, `Zero` is `Some(0.0)`, `Inf` and `NegInf` are
/// `Some(+inf)` and `Some(-inf)`, and `P(p)` is `Some(p)` for a finite nonzero
/// `p`. The meaning of `P(p)` depends on how many axes are reduced:
///
/// - one axis (a vector norm): the entrywise `p`-norm;
/// - two axes (a matrix norm): `P(1.0)` / `P(-1.0)` are the largest / smallest
///   absolute column sum, `P(2.0)` / `P(-2.0)` the largest / smallest singular
///   value, and any other `p` the entrywise `p`-norm of the matrix;
/// - more axes: the entrywise `p`-norm over all reduced axes.
///
/// `Zero` counts the entries that are not equal to zero, not the entries with
/// `|x| > 0`: a NaN counts as nonzero, `+0.0` and `-0.0` count as zero, and
/// `±inf` count as nonzero; for complex dtypes an entry is zero exactly when
/// both components are zero. `Inf` / `NegInf` are the largest / smallest
/// absolute entry (vector) or absolute row sum (matrix).
/// `Frobenius` is the Euclidean norm of the reduced entries. `P(p)` with
/// `p == 0`, an infinite `p` or a NaN `p` is rejected as an invalid argument;
/// use `Zero`, `Inf` or `NegInf` instead.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::NormOrd;
///
/// assert_eq!(NormOrd::default(), NormOrd::Frobenius);
/// let spectral = NormOrd::P(2.0);
/// assert_eq!(spectral, NormOrd::P(2.0));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum NormOrd {
    /// The Euclidean (Frobenius) norm of the reduced entries.
    #[default]
    Frobenius,
    /// The number of entries not equal to zero.
    ///
    /// The predicate is `x != 0`, not `|x| > 0`: a NaN entry counts as nonzero,
    /// `+0.0` and `-0.0` count as zero, and `±inf` count as nonzero. For complex
    /// dtypes an entry is zero exactly when both components are zero.
    Zero,
    /// The largest absolute entry, or the largest absolute row sum.
    Inf,
    /// The smallest absolute entry, or the smallest absolute row sum.
    NegInf,
    /// The `p`-norm for a finite nonzero `p`.
    P(f64),
}

impl NormOrd {
    /// The former `Option<f64>` order, validating `P(p)`.
    pub(crate) fn to_ord(self) -> tenferro_tensor::Result<Option<f64>> {
        match self {
            Self::Frobenius => Ok(None),
            Self::Zero => Ok(Some(0.0)),
            Self::Inf => Ok(Some(f64::INFINITY)),
            Self::NegInf => Ok(Some(f64::NEG_INFINITY)),
            Self::P(p) if p.is_finite() && p != 0.0 => Ok(Some(p)),
            Self::P(p) => Err(tenferro_tensor::Error::invalid_argument(
                "norm",
                "ord",
                format!(
                    "P(p) needs a finite nonzero p, got {p}; use Zero, Inf or NegInf for those orders"
                ),
            )),
        }
    }
}

/// Options for a norm.
///
/// `axes` are signed (`-1` is the last axis) and normalized against the input
/// rank; `None` reduces every axis.
///
/// # Examples
///
/// ```
/// use tenferro_linalg::{KeepDims, NormOptions, NormOrd};
/// use tenferro_tensor::AxisVec;
///
/// let axes: AxisVec = [0, -1].into_iter().collect();
/// let options = NormOptions::default()
///     .ord(NormOrd::Inf)
///     .axes(Some(axes.clone()))
///     .keep_dims(KeepDims::Yes);
/// assert_eq!(options.ord, NormOrd::Inf);
/// assert_eq!(options.axes, Some(axes));
/// assert_eq!(options.keep_dims, KeepDims::Yes);
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct NormOptions {
    /// The order of the norm.
    pub ord: NormOrd,
    /// Axes to reduce (signed); `None` reduces all axes.
    pub axes: Option<AxisVec>,
    /// Whether reduced axes stay as size-one axes.
    pub keep_dims: KeepDims,
}

impl NormOptions {
    /// Return options with the requested order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{NormOptions, NormOrd};
    ///
    /// assert_eq!(NormOptions::default().ord(NormOrd::Zero).ord, NormOrd::Zero);
    /// ```
    pub fn ord(mut self, ord: NormOrd) -> Self {
        self.ord = ord;
        self
    }

    /// Return options reducing the given signed axes (`None` reduces all).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::NormOptions;
    /// use tenferro_tensor::AxisVec;
    ///
    /// let axes: AxisVec = [1].into_iter().collect();
    /// assert_eq!(NormOptions::default().axes(Some(axes.clone())).axes, Some(axes));
    /// ```
    pub fn axes(mut self, axes: Option<AxisVec>) -> Self {
        self.axes = axes;
        self
    }

    /// Return options with the requested size-one-axes convention.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_linalg::{KeepDims, NormOptions};
    ///
    /// assert_eq!(NormOptions::default().keep_dims(KeepDims::Yes).keep_dims, KeepDims::Yes);
    /// ```
    pub fn keep_dims(mut self, keep_dims: KeepDims) -> Self {
        self.keep_dims = keep_dims;
        self
    }

    /// The reduced axes as the former unsigned `dim` list for an input of
    /// `rank` axes; `None` when every axis is reduced.
    pub(crate) fn unsigned_axes(&self, rank: usize) -> tenferro_tensor::Result<Option<Vec<usize>>> {
        match &self.axes {
            None => Ok(None),
            Some(axes) => tenferro_tensor::normalize_axes(axes, rank)
                .map(|n| Some(n.to_vec()))
                .map_err(|e| tenferro_tensor::Error::validation("norm", e)),
        }
    }
}
