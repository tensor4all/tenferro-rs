//! The choices that several ops share.

/// Which side the matrix acts from.
///
/// # Examples
///
/// ```
/// assert_eq!(tenferro_one_route_linalg::Side::default(), tenferro_one_route_linalg::Side::Left);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Side {
    /// `a x = b`.
    #[default]
    Left,
    /// `x a = b`.
    Right,
}

/// A triangle of a matrix.
///
/// # Examples
///
/// ```
/// assert_eq!(tenferro_one_route_linalg::Uplo::default(), tenferro_one_route_linalg::Uplo::Lower);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Uplo {
    /// The lower triangle.
    #[default]
    Lower,
    /// The upper triangle.
    Upper,
}

/// What is applied to a matrix before it is used.
///
/// # Examples
///
/// ```
/// assert_eq!(tenferro_one_route_linalg::MatOp::default(), tenferro_one_route_linalg::MatOp::None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MatOp {
    /// The matrix as it is.
    #[default]
    None,
    /// The transpose.
    Transpose,
    /// The conjugate transpose.
    Adjoint,
}

/// Whether a triangular matrix has ones on its diagonal.
///
/// # Examples
///
/// ```
/// assert_eq!(tenferro_one_route_linalg::Diag::default(), tenferro_one_route_linalg::Diag::NonUnit);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Diag {
    /// The stored diagonal is used.
    #[default]
    NonUnit,
    /// The diagonal is one and is not read.
    Unit,
}

/// Size of the singular factors.
///
/// # Examples
///
/// ```
/// assert_eq!(tenferro_one_route_linalg::SvdShape::default(), tenferro_one_route_linalg::SvdShape::Thin);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SvdShape {
    /// `min(m, n)` singular vectors on each side.
    #[default]
    Thin,
    /// Square unitary factors.
    Full,
}

/// Sign or phase of singular vectors and eigenvectors.
///
/// # Examples
///
/// ```
/// use tenferro_one_route_linalg::VectorGauge;
/// assert_eq!(VectorGauge::default(), VectorGauge::Raw);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum VectorGauge {
    /// As the provider returns them.
    #[default]
    Raw,
    /// The first entry of largest magnitude is real and positive, up to
    /// rounding: that of each column of `u` for the SVD, whose `vh` is adjusted
    /// to keep the product, and that of each eigenvector for `eigh`.
    CanonicalPivot,
}

/// Sign or phase of the factors of a QR.
///
/// # Examples
///
/// ```
/// use tenferro_one_route_linalg::QrGauge;
/// assert_eq!(QrGauge::default(), QrGauge::Raw);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum QrGauge {
    /// As the provider returns them.
    #[default]
    Raw,
    /// The diagonal of `r` is real and not negative; `q` is adjusted to keep
    /// the product. A zero on the diagonal keeps the phase one.
    PositiveDiagonal,
}
