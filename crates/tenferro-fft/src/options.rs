//! Options of the FFT operations (the #2552 grammar).
//!
//! Both types are `#[non_exhaustive]`: build them with `Default::default()`
//! and the setters, whose names equal the field names.

use crate::{FftNorm, R2rKind, R2rNorm};

/// Options of the one-axis transforms `fft`, `ifft`, `rfft` and `irfft`.
///
/// - `n`: transform length along `axis`; the input is cropped or zero-padded
///   to it (for `irfft`, the length of the real output). `None` keeps the
///   input length (for `irfft`, `2 * (m - 1)`).
/// - `axis`: the transformed axis; negative values count from the end. The
///   default is `-1`, the last axis.
/// - `norm`: the normalization; the default is [`FftNorm::Backward`].
///
/// The in-place transforms (`fft_in_place`, `ifft_in_place`) cannot change
/// the length, so they reject `n: Some(_)` with a validation error.
///
/// # Examples
///
/// ```
/// use tenferro_fft::{FftNorm, FftOptions};
///
/// let opts = FftOptions::default();
/// assert_eq!((opts.n, opts.axis, opts.norm), (None, -1, FftNorm::Backward));
///
/// let opts = FftOptions::default().n(Some(8)).axis(0).norm(FftNorm::Ortho);
/// assert_eq!((opts.n, opts.axis, opts.norm), (Some(8), 0, FftNorm::Ortho));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FftOptions {
    /// Transform length along `axis`; `None` keeps the input length.
    pub n: Option<usize>,
    /// The transformed axis; negative values count from the end.
    pub axis: isize,
    /// The normalization.
    pub norm: FftNorm,
}

impl Default for FftOptions {
    fn default() -> Self {
        Self {
            n: None,
            axis: -1,
            norm: FftNorm::Backward,
        }
    }
}

impl FftOptions {
    /// Return options with the requested transform length.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::FftOptions;
    ///
    /// assert_eq!(FftOptions::default().n(Some(4)).n, Some(4));
    /// ```
    pub fn n(mut self, n: Option<usize>) -> Self {
        self.n = n;
        self
    }

    /// Return options with the requested axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::FftOptions;
    ///
    /// assert_eq!(FftOptions::default().axis(0).axis, 0);
    /// ```
    pub fn axis(mut self, axis: isize) -> Self {
        self.axis = axis;
        self
    }

    /// Return options with the requested normalization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{FftNorm, FftOptions};
    ///
    /// assert_eq!(FftOptions::default().norm(FftNorm::Forward).norm, FftNorm::Forward);
    /// ```
    pub fn norm(mut self, norm: FftNorm) -> Self {
        self.norm = norm;
        self
    }
}

/// Options of the N-dimensional transforms `fftn`, `ifftn`, `rfftn` and
/// `irfftn`.
///
/// - `shape`: one transform length per transformed axis (for `irfftn`, the
///   real output lengths); `None` keeps the input lengths.
/// - `axes`: the transformed axes; negative values count from the end. Empty
///   (the default) follows NumPy: every axis when `shape` is `None`, otherwise
///   the last `shape.len()` axes. For the real transforms the last listed
///   axis is the real axis.
/// - `norm`: the normalization, applied once to the whole transform.
///
/// # Examples
///
/// ```
/// use tenferro_fft::{FftNorm, FftnOptions};
///
/// let opts = FftnOptions::default();
/// assert!(opts.shape.is_none() && opts.axes.is_empty());
/// assert_eq!(opts.norm, FftNorm::Backward);
///
/// let opts = FftnOptions::default().axes(vec![0, -1]).shape(Some(vec![4, 4]));
/// assert_eq!(opts.axes, vec![0, -1]);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FftnOptions {
    /// One transform length per transformed axis; `None` keeps the input lengths.
    pub shape: Option<Vec<usize>>,
    /// The transformed axes; empty selects them as NumPy does.
    pub axes: Vec<isize>,
    /// The normalization.
    pub norm: FftNorm,
}

impl FftnOptions {
    /// Return options with the requested transform lengths.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::FftnOptions;
    ///
    /// assert_eq!(FftnOptions::default().shape(Some(vec![2, 2])).shape, Some(vec![2, 2]));
    /// ```
    pub fn shape(mut self, shape: Option<Vec<usize>>) -> Self {
        self.shape = shape;
        self
    }

    /// Return options with the requested axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::FftnOptions;
    ///
    /// assert_eq!(FftnOptions::default().axes(vec![-1]).axes, vec![-1]);
    /// ```
    pub fn axes(mut self, axes: Vec<isize>) -> Self {
        self.axes = axes;
        self
    }

    /// Return options with the requested normalization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{FftNorm, FftnOptions};
    ///
    /// assert_eq!(FftnOptions::default().norm(FftNorm::Ortho).norm, FftNorm::Ortho);
    /// ```
    pub fn norm(mut self, norm: FftNorm) -> Self {
        self.norm = norm;
        self
    }
}

/// `resolved_axes` of the N-dimensional option types, which share the
/// `axes`/`shape` fields and their defaulting rule.
macro_rules! nd_resolved_axes {
    ($($options:ty),*) => {$(
        impl $options {
            /// The axes to transform for an input of `rank`: `axes` when given,
            /// otherwise every axis (no `shape`) or the last `shape.len()` axes.
            /// A rank-0 input yields no axis, which the shared validator rejects.
            pub(crate) fn resolved_axes(&self, rank: usize) -> Vec<isize> {
                resolve_nd_axes(&self.axes, self.shape.as_deref(), rank)
            }
        }
    )*};
}

nd_resolved_axes!(FftnOptions, R2rnOptions, DhtnOptions);

pub(crate) fn resolve_nd_axes(axes: &[isize], shape: Option<&[usize]>, rank: usize) -> Vec<isize> {
    if !axes.is_empty() {
        return axes.to_vec();
    }
    let count = shape.map_or(rank, |s| s.len().min(rank));
    (rank - count..rank)
        .map(|axis| isize::try_from(axis).unwrap_or(isize::MAX))
        .collect()
}

/// Options of the one-axis real-to-real transform `r2r`.
///
/// - `kind`: DCT/DST kind (default [`R2rKind::DctII`]).
/// - `n`: transform length along `axis`; the input is cropped or zero-padded
///   to it. `None` keeps the input length.
/// - `axis`: the transformed axis; negative values count from the end. The
///   default is `-1`, the last axis.
/// - `norm`: the scaling convention; the default is [`R2rNorm::None`].
///
/// [`FftExecutor::r2r_in_place`](crate::FftExecutor::r2r_in_place) cannot
/// change the length, so it accepts `n: None` or `n: Some(extent)` equal to
/// the axis extent and rejects any other length with a validation error.
///
/// # Examples
///
/// ```
/// use tenferro_fft::{R2rKind, R2rNorm, R2rOptions};
///
/// let opts = R2rOptions::default();
/// assert_eq!((opts.kind, opts.n, opts.axis, opts.norm), (R2rKind::DctII, None, -1, R2rNorm::None));
///
/// let opts = R2rOptions::default()
///     .kind(R2rKind::DstI)
///     .n(Some(8))
///     .axis(0)
///     .norm(R2rNorm::Inverse);
/// assert_eq!((opts.kind, opts.n, opts.axis, opts.norm), (R2rKind::DstI, Some(8), 0, R2rNorm::Inverse));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct R2rOptions {
    /// DCT/DST transform kind.
    pub kind: R2rKind,
    /// Transform length along `axis`; `None` keeps the input length.
    pub n: Option<usize>,
    /// The transformed axis; negative values count from the end.
    pub axis: isize,
    /// The scaling convention.
    pub norm: R2rNorm,
}

impl Default for R2rOptions {
    fn default() -> Self {
        Self {
            kind: R2rKind::DctII,
            n: None,
            axis: -1,
            norm: R2rNorm::None,
        }
    }
}

impl R2rOptions {
    /// Return options with the requested transform kind.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{R2rKind, R2rOptions};
    ///
    /// assert_eq!(R2rOptions::default().kind(R2rKind::DctIII).kind, R2rKind::DctIII);
    /// ```
    pub fn kind(mut self, kind: R2rKind) -> Self {
        self.kind = kind;
        self
    }

    /// Return options with the requested transform length.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::R2rOptions;
    ///
    /// assert_eq!(R2rOptions::default().n(Some(4)).n, Some(4));
    /// ```
    pub fn n(mut self, n: Option<usize>) -> Self {
        self.n = n;
        self
    }

    /// Return options with the requested axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::R2rOptions;
    ///
    /// assert_eq!(R2rOptions::default().axis(0).axis, 0);
    /// ```
    pub fn axis(mut self, axis: isize) -> Self {
        self.axis = axis;
        self
    }

    /// Return options with the requested normalization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{R2rNorm, R2rOptions};
    ///
    /// assert_eq!(R2rOptions::default().norm(R2rNorm::Inverse).norm, R2rNorm::Inverse);
    /// ```
    pub fn norm(mut self, norm: R2rNorm) -> Self {
        self.norm = norm;
        self
    }
}

/// Options of the N-dimensional real-to-real transform `r2rn`.
///
/// - `kinds`: one [`R2rKind`] per transformed axis in declared order, or a
///   single element broadcast to all transformed axes (default `[R2rKind::DctII]`).
/// - `shape`: one transform length per transformed axis; `None` keeps the
///   input lengths.
/// - `axes`: the transformed axes; negative values count from the end. Empty
///   (the default) selects every axis when `shape` is `None`, or the last
///   `shape.len()` axes when `shape` is `Some`.
/// - `norm`: the scaling convention applied per transformed axis.
///
/// # Examples
///
/// ```
/// use tenferro_fft::{R2rKind, R2rNorm, R2rnOptions};
///
/// let opts = R2rnOptions::default();
/// assert_eq!(opts.kinds, vec![R2rKind::DctII]);
/// assert!(opts.shape.is_none() && opts.axes.is_empty());
/// assert_eq!(opts.norm, R2rNorm::None);
///
/// let opts = R2rnOptions::default()
///     .kinds(vec![R2rKind::DctII, R2rKind::DstIV])
///     .axes(vec![0, -1])
///     .shape(Some(vec![4, 4]))
///     .norm(R2rNorm::Inverse);
/// assert_eq!(opts.axes, vec![0, -1]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct R2rnOptions {
    /// Per-axis transform kinds, or a single kind broadcast to all resolved axes.
    pub kinds: Vec<R2rKind>,
    /// One transform length per transformed axis; `None` keeps the input lengths.
    pub shape: Option<Vec<usize>>,
    /// The transformed axes; empty selects all axes or trailing `shape.len()` axes.
    pub axes: Vec<isize>,
    /// The scaling convention.
    pub norm: R2rNorm,
}

impl Default for R2rnOptions {
    fn default() -> Self {
        Self {
            kinds: vec![R2rKind::DctII],
            shape: None,
            axes: Vec::new(),
            norm: R2rNorm::None,
        }
    }
}

impl R2rnOptions {
    /// Return options with the requested per-axis transform kinds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{R2rKind, R2rnOptions};
    ///
    /// assert_eq!(
    ///     R2rnOptions::default().kinds(vec![R2rKind::DctI, R2rKind::DstI]).kinds,
    ///     vec![R2rKind::DctI, R2rKind::DstI]
    /// );
    /// ```
    pub fn kinds(mut self, kinds: Vec<R2rKind>) -> Self {
        self.kinds = kinds;
        self
    }

    /// Return options with the requested transform lengths.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::R2rnOptions;
    ///
    /// assert_eq!(R2rnOptions::default().shape(Some(vec![2, 2])).shape, Some(vec![2, 2]));
    /// ```
    pub fn shape(mut self, shape: Option<Vec<usize>>) -> Self {
        self.shape = shape;
        self
    }

    /// Return options with the requested axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::R2rnOptions;
    ///
    /// assert_eq!(R2rnOptions::default().axes(vec![-1]).axes, vec![-1]);
    /// ```
    pub fn axes(mut self, axes: Vec<isize>) -> Self {
        self.axes = axes;
        self
    }

    /// Return options with the requested normalization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{R2rNorm, R2rnOptions};
    ///
    /// assert_eq!(R2rnOptions::default().norm(R2rNorm::Inverse).norm, R2rNorm::Inverse);
    /// ```
    pub fn norm(mut self, norm: R2rNorm) -> Self {
        self.norm = norm;
        self
    }
}

/// Options of the one-axis discrete Hartley transform `dht`.
///
/// - `n`: transform length along `axis`; the input is cropped or zero-padded
///   to it. `None` keeps the input length.
/// - `axis`: the transformed axis; negative values count from the end. The
///   default is `-1`, the last axis.
/// - `norm`: the scaling convention; the default is [`R2rNorm::None`].
///
/// [`FftExecutor::dht_in_place`](crate::FftExecutor::dht_in_place) cannot
/// change the length, so it accepts `n: None` or `n: Some(extent)` equal to
/// the axis extent and rejects any other length with a validation error.
///
/// # Examples
///
/// ```
/// use tenferro_fft::{DhtOptions, R2rNorm};
///
/// let opts = DhtOptions::default();
/// assert_eq!((opts.n, opts.axis, opts.norm), (None, -1, R2rNorm::None));
///
/// let opts = DhtOptions::default().n(Some(8)).axis(0).norm(R2rNorm::Inverse);
/// assert_eq!((opts.n, opts.axis, opts.norm), (Some(8), 0, R2rNorm::Inverse));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DhtOptions {
    /// Transform length along `axis`; `None` keeps the input length.
    pub n: Option<usize>,
    /// The transformed axis; negative values count from the end.
    pub axis: isize,
    /// The scaling convention.
    pub norm: R2rNorm,
}

impl Default for DhtOptions {
    fn default() -> Self {
        Self {
            n: None,
            axis: -1,
            norm: R2rNorm::None,
        }
    }
}

impl DhtOptions {
    /// Return options with the requested transform length.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::DhtOptions;
    ///
    /// assert_eq!(DhtOptions::default().n(Some(4)).n, Some(4));
    /// ```
    pub fn n(mut self, n: Option<usize>) -> Self {
        self.n = n;
        self
    }

    /// Return options with the requested axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::DhtOptions;
    ///
    /// assert_eq!(DhtOptions::default().axis(0).axis, 0);
    /// ```
    pub fn axis(mut self, axis: isize) -> Self {
        self.axis = axis;
        self
    }

    /// Return options with the requested normalization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{DhtOptions, R2rNorm};
    ///
    /// assert_eq!(DhtOptions::default().norm(R2rNorm::Inverse).norm, R2rNorm::Inverse);
    /// ```
    pub fn norm(mut self, norm: R2rNorm) -> Self {
        self.norm = norm;
        self
    }
}

/// Options of the separable N-dimensional discrete Hartley transform `dhtn`.
///
/// - `shape`: one transform length per transformed axis; `None` keeps the
///   input lengths.
/// - `axes`: the transformed axes; negative values count from the end. Empty
///   (the default) selects every axis when `shape` is `None`, or the last
///   `shape.len()` axes when `shape` is `Some`.
/// - `norm`: the scaling convention applied per transformed axis.
///
/// # Examples
///
/// ```
/// use tenferro_fft::{DhtnOptions, R2rNorm};
///
/// let opts = DhtnOptions::default();
/// assert!(opts.shape.is_none() && opts.axes.is_empty());
/// assert_eq!(opts.norm, R2rNorm::None);
///
/// let opts = DhtnOptions::default().axes(vec![0, -1]).shape(Some(vec![4, 4]));
/// assert_eq!(opts.axes, vec![0, -1]);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DhtnOptions {
    /// One transform length per transformed axis; `None` keeps the input lengths.
    pub shape: Option<Vec<usize>>,
    /// The transformed axes; empty selects all axes or trailing `shape.len()` axes.
    pub axes: Vec<isize>,
    /// The scaling convention.
    pub norm: R2rNorm,
}

impl DhtnOptions {
    /// Return options with the requested transform lengths.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::DhtnOptions;
    ///
    /// assert_eq!(DhtnOptions::default().shape(Some(vec![2, 2])).shape, Some(vec![2, 2]));
    /// ```
    pub fn shape(mut self, shape: Option<Vec<usize>>) -> Self {
        self.shape = shape;
        self
    }

    /// Return options with the requested axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::DhtnOptions;
    ///
    /// assert_eq!(DhtnOptions::default().axes(vec![-1]).axes, vec![-1]);
    /// ```
    pub fn axes(mut self, axes: Vec<isize>) -> Self {
        self.axes = axes;
        self
    }

    /// Return options with the requested normalization.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_fft::{DhtnOptions, R2rNorm};
    ///
    /// assert_eq!(DhtnOptions::default().norm(R2rNorm::Inverse).norm, R2rNorm::Inverse);
    /// ```
    pub fn norm(mut self, norm: R2rNorm) -> Self {
        self.norm = norm;
        self
    }
}
