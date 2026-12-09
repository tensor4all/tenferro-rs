use tenferro_tensor::DType;

/// FFT normalization convention.
///
/// `Backward` matches NumPy, JAX, and PyTorch defaults: the forward transform
/// is unscaled and the inverse transform is scaled by `1 / n`.
///
/// # Examples
///
/// ```
/// use tenferro_fft::FftNorm;
///
/// assert_eq!(FftNorm::default(), FftNorm::Backward);
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FftNorm {
    /// Scale inverse transforms by `1 / n`.
    #[default]
    Backward,
    /// Scale forward transforms by `1 / n`.
    Forward,
    /// Scale both forward and inverse transforms by `1 / sqrt(n)`.
    Ortho,
}

impl FftNorm {
    #[cfg(feature = "autodiff")]
    pub(crate) fn c2c_adjoint(self) -> Self {
        match self {
            Self::Backward => Self::Forward,
            Self::Forward => Self::Backward,
            Self::Ortho => Self::Ortho,
        }
    }
}

/// Real-to-real discrete cosine and sine transform kinds (FFTW `REDFT`/`RODFT`).
///
/// The eight variants match FFTW's unnormalized definitions:
/// `DctI`–`DctIV` (`REDFT00`, `REDFT10`, `REDFT01`, `REDFT11`) and
/// `DstI`–`DstIV` (`RODFT00`, `RODFT10`, `RODFT01`, `RODFT11`).
///
/// # Examples
///
/// ```
/// use tenferro_fft::R2rKind;
///
/// assert_eq!(R2rKind::DctII.inverse_kind(), R2rKind::DctIII);
/// assert_eq!(R2rKind::DctI.checked_logical_dft_len(4), Some(6));
/// assert_eq!(R2rKind::DctI.checked_logical_dft_len(1), None);
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum R2rKind {
    /// Type-I discrete cosine transform (FFTW `REDFT00`, logical DFT length `2(n - 1)`, `n >= 2`).
    DctI = 0,
    /// Type-II discrete cosine transform (FFTW `REDFT10`, logical DFT length `2n`, `n >= 1`).
    DctII = 1,
    /// Type-III discrete cosine transform (FFTW `REDFT01`, logical DFT length `2n`, `n >= 1`).
    DctIII = 2,
    /// Type-IV discrete cosine transform (FFTW `REDFT11`, logical DFT length `2n`, `n >= 1`).
    DctIV = 3,
    /// Type-I discrete sine transform (FFTW `RODFT00`, logical DFT length `2(n + 1)`, `n >= 1`).
    DstI = 4,
    /// Type-II discrete sine transform (FFTW `RODFT10`, logical DFT length `2n`, `n >= 1`).
    DstII = 5,
    /// Type-III discrete sine transform (FFTW `RODFT01`, logical DFT length `2n`, `n >= 1`).
    DstIII = 6,
    /// Type-IV discrete sine transform (FFTW `RODFT11`, logical DFT length `2n`, `n >= 1`).
    DstIV = 7,
}

impl R2rKind {
    /// Return the paired inverse kind for this transform.
    ///
    /// Types II and III are paired inverses; types I and IV are self-paired.
    /// Reconstructing an unnormalized transform of kind `k` applies
    /// `k.inverse_kind()` with [`R2rNorm::Inverse`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::R2rKind;
    ///
    /// assert_eq!(R2rKind::DctI.inverse_kind(), R2rKind::DctI);
    /// assert_eq!(R2rKind::DctII.inverse_kind(), R2rKind::DctIII);
    /// assert_eq!(R2rKind::DstIII.inverse_kind(), R2rKind::DstII);
    /// assert_eq!(R2rKind::DstIV.inverse_kind(), R2rKind::DstIV);
    /// ```
    pub const fn inverse_kind(self) -> Self {
        match self {
            Self::DctI => Self::DctI,
            Self::DctII => Self::DctIII,
            Self::DctIII => Self::DctII,
            Self::DctIV => Self::DctIV,
            Self::DstI => Self::DstI,
            Self::DstII => Self::DstIII,
            Self::DstIII => Self::DstII,
            Self::DstIV => Self::DstIV,
        }
    }

    /// Endpoints `(first, last)` of the axis that the adjoint of this kind
    /// scales: the unnormalized matrix `A_k` equals the transpose of
    /// `A_{k.inverse_kind()}` up to a factor 2 on exactly these rows.
    ///
    /// The semantic transpose rule doubles these endpoints of the cotangent,
    /// applies `k.inverse_kind()`, then halves the endpoints of the inverse
    /// kind.
    #[cfg(feature = "autodiff")]
    pub(crate) const fn adjoint_endpoints(self) -> (bool, bool) {
        match self {
            Self::DctI => (true, true),
            Self::DctII => (true, false),
            Self::DstII => (false, true),
            Self::DctIII | Self::DctIV | Self::DstI | Self::DstIII | Self::DstIV => (false, false),
        }
    }

    /// Return the FFTW logical DFT length `L` for an axis of length `n`, or
    /// `None` if `n` is below the kind's minimum length or `L` overflows `usize`.
    ///
    /// - `DctI`: `2(n - 1)` for `n >= 2`
    /// - `DstI`: `2(n + 1)` for `n >= 1`
    /// - `DctII`, `DctIII`, `DctIV`, `DstII`, `DstIII`, `DstIV`: `2n` for `n >= 1`
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::R2rKind;
    ///
    /// assert_eq!(R2rKind::DctI.checked_logical_dft_len(1), None);
    /// assert_eq!(R2rKind::DctI.checked_logical_dft_len(5), Some(8));
    /// assert_eq!(R2rKind::DstI.checked_logical_dft_len(3), Some(8));
    /// assert_eq!(R2rKind::DctII.checked_logical_dft_len(4), Some(8));
    /// ```
    pub const fn checked_logical_dft_len(self, n: usize) -> Option<usize> {
        match self {
            Self::DctI => {
                if n < 2 {
                    None
                } else {
                    (n - 1).checked_mul(2)
                }
            }
            Self::DstI => {
                if n < 1 {
                    None
                } else {
                    match n.checked_add(1) {
                        Some(m) => m.checked_mul(2),
                        None => None,
                    }
                }
            }
            Self::DctII | Self::DctIII | Self::DctIV | Self::DstII | Self::DstIII | Self::DstIV => {
                if n < 1 {
                    None
                } else {
                    n.checked_mul(2)
                }
            }
        }
    }

    pub(crate) const fn min_len(self) -> usize {
        match self {
            Self::DctI => 2,
            Self::DctII
            | Self::DctIII
            | Self::DctIV
            | Self::DstI
            | Self::DstII
            | Self::DstIII
            | Self::DstIV => 1,
        }
    }
}

/// Normalization convention for real-to-real (DCT/DST I–IV) and Hartley (DHT) transforms.
///
/// The transform kind always selects the exact FFTW transform matrix `A_K`;
/// `R2rNorm` controls scaling only.
///
/// # Examples
///
/// ```
/// use tenferro_fft::R2rNorm;
///
/// assert_eq!(R2rNorm::default(), R2rNorm::None);
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum R2rNorm {
    /// Unnormalized FFTW definition `A_K`.
    #[default]
    None,
    /// Scale each transformed axis `i` by `1 / L_i`, where `L_i` is its FFTW
    /// logical DFT length (`2(n - 1)` for `DctI`, `2(n + 1)` for `DstI`, `2n`
    /// for DCT/DST II–IV, and `n` for `Dht`).
    Inverse,
}

/// One-dimensional FFT operation requested from an [`FftBackend`](crate::provider::FftBackend).
///
/// # Examples
///
/// ```
/// use tenferro_fft::{FftOperation, R2rKind};
///
/// assert_ne!(FftOperation::C2cForward, FftOperation::C2cInverse);
/// assert_ne!(FftOperation::R2cFull, FftOperation::R2cOnesided);
/// assert_ne!(FftOperation::R2r(R2rKind::DctII), FftOperation::Dht);
/// ```
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum FftOperation {
    /// Forward complex-to-complex FFT.
    C2cForward,
    /// Inverse complex-to-complex FFT.
    C2cInverse,
    /// Real-to-complex FFT returning the full complex spectrum.
    R2cFull,
    /// Real-to-complex FFT returning the non-negative-frequency spectrum.
    R2cOnesided,
    /// Complex-to-real FFT consuming a one-sided Hermitian spectrum.
    C2r,
    /// Real-to-real DCT/DST transform of the specified [`R2rKind`].
    R2r(R2rKind),
    /// Discrete Hartley transform (FFTW `DHT`).
    Dht,
}

impl FftOperation {
    pub(crate) const fn is_forward(self) -> bool {
        matches!(self, Self::C2cForward | Self::R2cFull | Self::R2cOnesided)
    }

    pub(crate) const fn is_onesided(self) -> bool {
        matches!(self, Self::R2cOnesided)
    }

    pub(crate) const fn is_r2r_or_dht(self) -> bool {
        matches!(self, Self::R2r(_) | Self::Dht)
    }

    pub(crate) const fn min_len(self) -> usize {
        match self {
            Self::R2r(kind) => kind.min_len(),
            Self::C2cForward
            | Self::C2cInverse
            | Self::R2cFull
            | Self::R2cOnesided
            | Self::C2r
            | Self::Dht => 1,
        }
    }

    /// Return the operation of the `index`-th declared axis of a `count`-axis request.
    ///
    /// `count == 1` returns `self`, so a one-axis request is exactly the
    /// historical one-dimensional transform. For the mixed real transforms the
    /// last declared axis carries the real transform while every other axis is
    /// complex, which is the NumPy `rfftn`/`irfftn` convention.
    pub(crate) const fn step_operation(self, index: usize, count: usize) -> Self {
        if index + 1 < count {
            match self {
                Self::R2cFull | Self::R2cOnesided => Self::C2cForward,
                Self::C2r => Self::C2cInverse,
                Self::C2cForward | Self::C2cInverse | Self::R2r(_) | Self::Dht => self,
            }
        } else {
            self
        }
    }
}

/// Validated, backend-neutral description of one FFT request over one or more axes.
///
/// Backends receive this value only after the public FFT surface has validated
/// dtype, rank, axes, requested lengths, and inverse-spectrum shape. The layout
/// requirement is explicit so a backend can reject unsupported storage without
/// silently materializing or transferring the input.
///
/// A spec carries one or more axes. The n-dimensional executor splits a
/// multi-axis request into one single-axis spec per axis, so every spec a
/// backend actually executes names exactly one axis; [`Self::axes`] stays
/// useful for tests and diagnostics. Axis order is significant only for the
/// mixed real transforms, whose real transform is the last declared axis.
///
/// # Examples
///
/// ```
/// use tenferro_fft::{FftOperation, FftPlanSpec};
///
/// fn inspect(spec: &FftPlanSpec) {
///     let operation: FftOperation = spec.operation();
///     assert_eq!(operation, spec.operation());
///     assert!(spec.requires_compact_column_major());
///     assert!(!spec.axes().is_empty());
/// }
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FftPlanSpec {
    operation: FftOperation,
    axes: Vec<usize>,
    lengths: Option<Vec<usize>>,
    norm: FftNorm,
    r2r_norm: Option<R2rNorm>,
    input_dtype: DType,
    input_shape: Vec<usize>,
    requires_compact_column_major: bool,
}

impl FftPlanSpec {
    /// Build a spec from already-validated axes and per-axis lengths.
    ///
    /// `axes` must be non-empty and `lengths`, when present, must match its
    /// length. For `R2r(_)` and `Dht`, `r2r_norm` must be `Some(_)` and `norm`
    /// is [`FftNorm::default()`]; for complex/real FFT operations, `r2r_norm`
    /// must be `None`. Every public constructor validates that before reaching
    /// here.
    pub(crate) fn new(
        operation: FftOperation,
        axes: Vec<usize>,
        lengths: Option<Vec<usize>>,
        norm: FftNorm,
        r2r_norm: Option<R2rNorm>,
        input_dtype: DType,
        input_shape: Vec<usize>,
    ) -> Self {
        debug_assert!(!axes.is_empty(), "an FFT spec names at least one axis");
        debug_assert!(
            lengths
                .as_ref()
                .is_none_or(|lengths| lengths.len() == axes.len()),
            "one requested length per axis"
        );
        debug_assert!(
            operation.is_r2r_or_dht() == r2r_norm.is_some(),
            "r2r_norm must be set iff operation is R2r or Dht"
        );
        debug_assert!(
            !operation.is_r2r_or_dht() || norm == FftNorm::default(),
            "norm must stay default on R2r/Dht specs"
        );
        Self {
            operation,
            axes,
            lengths,
            norm,
            r2r_norm,
            input_dtype,
            input_shape,
            requires_compact_column_major: true,
        }
    }

    /// Return the transform operation of the last declared axis.
    pub const fn operation(&self) -> FftOperation {
        self.operation
    }

    /// Return every validated axis of this request.
    pub fn axes(&self) -> &[usize] {
        &self.axes
    }

    /// Return the caller-requested transform length of every axis, if supplied.
    pub fn lengths(&self) -> Option<&[usize]> {
        self.lengths.as_deref()
    }

    /// Return the non-negative, validated axis executed by a backend.
    ///
    /// Multi-axis requests are expanded into one single-axis spec per axis
    /// before a backend sees them, so this is the axis of the step to run now.
    pub fn normalized_axis(&self) -> usize {
        // INVARIANT: `new` requires a non-empty axis list.
        self.axes[0]
    }

    /// Return the caller-requested transform length of the executed step.
    pub fn requested_len(&self) -> Option<usize> {
        self.lengths.as_ref().map(|lengths| lengths[0])
    }

    /// Return the requested normalization convention for complex and real FFTs.
    ///
    /// On [`FftOperation::R2r`] and [`FftOperation::Dht`] plans this field is
    /// not consulted; use [`Self::r2r_norm`] instead.
    pub const fn norm(&self) -> FftNorm {
        self.norm
    }

    /// Return the requested normalization convention for R2R and DHT plans, or
    /// `None` for complex and real FFT plans.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{FftPlanSpec, R2rNorm};
    ///
    /// fn inspect(spec: &FftPlanSpec) {
    ///     let _: Option<R2rNorm> = spec.r2r_norm();
    /// }
    /// ```
    pub const fn r2r_norm(&self) -> Option<R2rNorm> {
        self.r2r_norm
    }

    /// Return the validated input dtype.
    pub const fn input_dtype(&self) -> DType {
        self.input_dtype
    }

    /// Return the validated input shape.
    pub fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }

    /// Return whether execution requires compact column-major storage.
    pub const fn requires_compact_column_major(&self) -> bool {
        self.requires_compact_column_major
    }
}
