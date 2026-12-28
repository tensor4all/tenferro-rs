//! Option, driver and gauge types of the linear-algebra operations.
//!
//! A leaf module: it depends only on `crate::flags` and `tenferro_tensor`, so
//! the backend interface, the result types and the extension runtime can all
//! name these types without depending on each other. An operation has an
//! `XxxOptions` only when it has semantic options; all are `#[non_exhaustive]`:
//! build them with `Default::default()` and the setters, whose names equal the
//! field names. The crate root re-exports every public name from here.

mod gauge;

pub(crate) use gauge::{apply_eigh_gauge, apply_qr_gauge, apply_svd_gauge};

use crate::flags::{Diag, KeepDims, MatOp, Side, SvdShape, Uplo};
use tenferro_tensor::{AxisVec, Engine, Error, Tensor, TensorRead, ValidationError};

/// Default derivative regularization used by decomposition AD rules.
///
/// This epsilon is used only when differentiating decomposition formulas with
/// repeated or nearly repeated spectral values. It is not a solver tolerance.
///
/// It does not make second derivatives accurate in single precision. In
/// `F32`/`C32`, second and higher derivatives of `eigh` and `svd` lose accuracy
/// when two eigenvalues or singular values are nearly equal. Treat a relative
/// gap below about `1e-4` as a warning sign, not as a guaranteed cutoff. Use
/// `F64`/`C64` for nearly repeated values.
///
/// When two values are exactly equal, these derivatives are meaningless, though
/// usually finite. Exact repeats remain unsupported in `F64`/`C64` too
/// ([#2563](https://github.com/tensor4all/tenferro-rs/issues/2563)).
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{SvdOptions, DEFAULT_DECOMPOSITION_DERIVATIVE_EPS};
///
/// let options = SvdOptions::default();
/// assert_eq!(options.derivative_eps, DEFAULT_DECOMPOSITION_DERIVATIVE_EPS);
/// ```
pub const DEFAULT_DECOMPOSITION_DERIVATIVE_EPS: f64 = 1e-12;

/// Singular-vector gauge convention used by [`SvdOptions`].
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{SvdGauge, SvdOptions};
///
/// let options = SvdOptions::default().gauge(SvdGauge::CanonicalPivot);
/// assert_eq!(options.gauge, SvdGauge::CanonicalPivot);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvdGauge {
    /// Leave the backend's raw singular vector signs or phases unchanged.
    Raw,
    /// Make each left singular vector's max-absolute pivot entry positive-real
    /// and adjust the matching `VT` row so reconstruction is preserved.
    CanonicalPivot,
}

/// Eigenvector gauge convention used by [`EighOptions`].
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{EighGauge, EighOptions};
///
/// let options = EighOptions::default().gauge(EighGauge::CanonicalPivot);
/// assert_eq!(options.gauge, EighGauge::CanonicalPivot);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EighGauge {
    /// Leave the backend's raw eigenvector signs or phases unchanged.
    Raw,
    /// Make each eigenvector's max-absolute pivot entry positive-real.
    CanonicalPivot,
}

/// QR factor gauge convention used by [`QrOptions`].
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{QrGauge, QrOptions};
///
/// let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
/// assert_eq!(options.gauge, QrGauge::PositiveDiagonal);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QrGauge {
    /// Leave the backend's raw QR signs or phases unchanged.
    Raw,
    /// Make each `R` diagonal entry positive-real, compensating `Q`.
    PositiveDiagonal,
}

/// Algorithm family used by [`SvdOptions`].
///
/// A provider may ignore the selection and run its single SVD kernel; where a
/// selection is honoured it changes speed and numerical behavior, not the
/// decomposition contract, so gauge handling and AD rule selection are
/// unaffected. [`Self::Polar`] may perturb near-singular inputs. Equivalent to
/// `jax.lax.linalg.svd(..., algorithm=...)` and
/// `torch.linalg.svd(..., driver=...)`.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{SvdDriver, SvdOptions};
///
/// let options = SvdOptions::default().driver(SvdDriver::QrBased);
/// assert_eq!(options.driver, SvdDriver::QrBased);
/// assert_eq!(SvdOptions::default().driver, SvdDriver::Auto);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SvdDriver {
    /// The provider's accuracy-preserving default policy for this input.
    ///
    /// Never selects [`Self::Polar`]: its small singular values are only
    /// accurate to about `1e-6` of the largest, which an `eps`-scale
    /// truncation cannot tolerate, so the accurate families stay the default
    /// unless the caller opts in. A provider with one SVD kernel returns the
    /// same factors for every selection.
    ///
    /// For CUDA batches with more than one matrix and `1 <= m == n <= 32`,
    /// `Auto` uses one `gesvdjBatched` call for `f64`, `f32` and `c64`.
    /// `c32` retains per-matrix QR. Values-only calls use the same routing
    /// with one scratch element per unused vector output on the batched path.
    ///
    /// For other shapes, CUDA applies an empirical per-matrix threshold
    /// heuristic between [`Self::Jacobi`] (`gesvdj`) and [`Self::QrBased`]
    /// (`gesvd`), **not** a runtime-enforced accuracy contract (only explicit
    /// [`Self::Polar`] performs a runtime check via cuSOLVER's `h_err_sigma`).
    ///
    /// It is informed by the A100-SXM4-40GB sweep in #3056 (square sizes
    /// `n = 16, 64, 256, 512, 1024, 1152, 2048` for `f64`, `c64`, and `f32`)
    /// and the `primerose` A100 80GB PCIe sweeps (Slurm job `11054` for PR
    /// #3057, and Slurm job `11061` for #3058 across
    /// `n = 16, 64, 256, 512, 1024, 2048` for `f32` and `c32`):
    /// - Double precision (`f64`/`c64`): for single matrices, large `f64` and all
    ///   `c64` use `gesvd`, measuring `rel_recon` `1.4e-14` (`f64`) and
    ///   `1.3e-14` (`c64`) at `n = 2048`, versus `1.2e-12` and `4.1e-12` under
    ///   explicit `gesvdj`.
    /// - Single precision (`f32`/`c32`): on the dense uniform `[-1, 1)` sweep,
    ///   `f32` `gesvdj` stays `rel_recon <= 1e-5` up to `n = 64` (`2.032e-6`
    ///   at `n = 16`, `9.013e-6` at `n = 64`, `2.9x` faster than `gesvd`),
    ///   then rises to `6.390e-5` at `n = 256`, `1.639e-4` at `n = 512`,
    ///   `3.113e-4` at `n = 1024`, and `6.417e-4` at `n = 2048`. `c32`
    ///   `gesvdj` already reaches `2.127e-5` at `n = 64` and is slower than
    ///   `gesvd` only at `n = 1024` and `n = 2048`. Routing `f32` to `gesvd`
    ///   above `64` and `c32` to `gesvd` at all sizes keeps `Auto` `rel_recon
    ///   <= 1e-5` across every measured size `n = 16..=2048` (up to `9.013e-6`
    ///   for `f32` and `9.653e-6` for `c32`; at `n = 256` on `f32`, the
    ///   accurate route costs ~2.1x: `20.8 ms` vs `9.7 ms`). Callers wanting
    ///   `~1e-6` reconstruction margin on small `f32` matrices can force
    ///   explicit [`Self::QrBased`].
    ///
    /// Per-matrix CUDA `Auto` heuristic (`max(m, n)`):
    /// - `f64`: [`Self::Jacobi`] for `max(m, n) <= 512`, else [`Self::QrBased`].
    /// - `f32`: [`Self::Jacobi`] for `max(m, n) <= 64`, else [`Self::QrBased`].
    /// - `c64`: [`Self::QrBased`] at all sizes (`gesvd` is both more accurate
    ///   and `1.13x`–`2.03x` faster than `gesvdj` at `n = 16` and `n >= 256`;
    ///   `gesvdj` was faster only at `n = 64` at `0.86x`).
    /// - `c32`: [`Self::QrBased`] at all sizes (`gesvdj` exceeds `1e-5`
    ///   already at `n = 64` at `2.127e-5`, and in job `11061` `gesvd` is
    ///   faster at `n = 1024, 2048`: `153.7 ms` vs `170.7 ms` at `n = 1024`
    ///   and `557.0 ms` vs `775.1 ms` at `n = 2048`).
    ///
    /// Callers who prefer `gesvdj`'s speed at larger real sizes despite its
    /// higher reconstruction residual can opt into [`Self::Fast`].
    #[default]
    Auto,
    /// Speed-first automatic selection between [`Self::Jacobi`] and
    /// [`Self::QrBased`], trading `gesvdj`'s larger reconstruction residual at
    /// larger `n` (on the `primerose` A100 sweeps, explicit `gesvdj` measured
    /// `rel_recon` `6.390e-5`..`6.417e-4` for `f32` at `n = 256..2048`, and
    /// `5.521e-13` / `1.177e-12` for `f64` at `n = 1152` / `2048`) for lower
    /// latency.
    ///
    /// Like [`Self::Auto`], this is an empirical heuristic with no runtime
    /// residual check, and it never selects [`Self::Polar`], so small singular
    /// values do not suffer `Polar`'s `~1e-6` perturbation.
    ///
    /// CUDA uses `gesvdjBatched` for all four dtypes, including `c32`, when
    /// `1 <= m == n <= 32` and the batch contains multiple matrices.
    /// Otherwise the per-matrix CUDA `Fast` heuristic applies:
    /// - `f64`: [`Self::Jacobi`] for `max(m, n) <= 1536`, else [`Self::QrBased`].
    /// - `f32`: [`Self::Jacobi`] for `max(m, n) <= 2048`, else [`Self::QrBased`].
    /// - `c64`, `c32`: [`Self::QrBased`] at all sizes (`gesvd` is faster than
    ///   `gesvdj` on `c64` at `n = 16` and `n >= 256`, with `gesvdj` faster
    ///   only at `n = 64` at `0.86x`, and faster on `c32` at `n = 1024, 2048`).
    Fast,
    /// One-sided Jacobi rotations: the accurate family for small and medium
    /// orders, and more work than [`Self::QrBased`] on large or wide spectra.
    /// CUDA uses `gesvdjBatched` for all four dtypes on batches of multiple
    /// square matrices of order 1 through 32. Rectangular matrices, larger
    /// orders and single matrices use `cusolverDn<t>gesvdj` individually.
    Jacobi,
    /// Bidiagonalization followed by an implicit-QR iteration: the general
    /// purpose family, and the faster of the two accurate families on large
    /// and wide spectra.
    /// On the CUDA provider this selects `cusolverDn<t>gesvd`.
    QrBased,
    /// Polar decomposition: the fastest family for `min(m, n) >= 256` on an
    /// A100 (see the `cuda_svd_driver` benchmark), and the least accurate on
    /// small singular values.
    ///
    /// Explicit only: [`Self::Auto`] never selects it. Its small singular
    /// values are only accurate to about `1e-6` of the largest, so do not use
    /// it for an `eps`-scale truncation (a pseudoinverse or a tensor-network
    /// truncation at `1e-12`..`1e-14`): the perturbation can change the
    /// retained rank. Accuracy is input-dependent rather than uniformly worse
    /// than [`Self::QrBased`]: on ten-decade spectra built as `U diag(s) Vᴴ` it
    /// was the most accurate of the three families on an A100, but on a
    /// circulant-like matrix with the same spectrum it lost about two digits
    /// against [`Self::QrBased`]. Measure on your own inputs before relying on
    /// it for small singular values.
    ///
    /// A provider that can bound its own perturbation returns a typed backend
    /// failure ([`tenferro_tensor::ErrorKind::BackendFailure`]) instead of
    /// silently wrong factors when the bound is not small relative to the
    /// largest singular value (`h_err_sigma > 1e-6 * s_max` on CUDA). This
    /// guard fires on rank-deficient single-precision inputs (#2182) and can
    /// also fire on large dense single-precision inputs (on A100 / CUDA 12.6,
    /// dense `f32` at `n = 2048` reports `h_err_sigma = 1.409e3` against
    /// `s_max = 1.450e3`). In addition, `cusolverDnXgesvdp` requires a large
    /// device workspace that scales with matrix size and dtype (dense `c64` at
    /// `n = 2048` requests `348,522,624` bytes). That workspace comes from the
    /// device pool and frees in stream order, so device free memory bounds its
    /// size rather than any host-side byte budget, while the scope keepalive
    /// remains subject to the runtime's pending-record cap
    /// (`max_pending_records`, 1024 by default); a request that exceeds either
    /// bound returns a typed [`tenferro_tensor::ErrorKind::RuntimeState`]
    /// failure.
    /// On the CUDA provider this selects `cusolverDnXgesvdp`.
    Polar,
}

/// Options for singular value decomposition.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{SvdDriver, SvdGauge, SvdOptions};
///
/// let options = SvdOptions::default()
///     .gauge(SvdGauge::CanonicalPivot)
///     .derivative_eps(1.0e-10)
///     .driver(SvdDriver::QrBased);
/// assert_eq!(options.gauge, SvdGauge::CanonicalPivot);
/// assert_eq!(options.derivative_eps, 1.0e-10);
/// assert_eq!(options.driver, SvdDriver::QrBased);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SvdOptions {
    /// Thin or full-matrices factors. The default is [`SvdShape::Thin`].
    pub shape: SvdShape,
    /// Singular-vector gauge convention.
    pub gauge: SvdGauge,
    /// AD derivative regularization for repeated or nearly repeated singular values.
    pub derivative_eps: f64,
    /// Algorithm family for the SVD: a hint for providers that can choose a
    /// driver; the current CPU provider ignores it.
    pub driver: SvdDriver,
}

impl Default for SvdOptions {
    fn default() -> Self {
        Self {
            shape: SvdShape::Thin,
            gauge: SvdGauge::Raw,
            derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
            driver: SvdDriver::Auto,
        }
    }
}

impl SvdOptions {
    /// Return options with the requested factor shape.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::{SvdOptions, SvdShape};
    ///
    /// let options = SvdOptions::default().shape(SvdShape::Full);
    /// assert_eq!(options.shape, SvdShape::Full);
    /// ```
    pub fn shape(mut self, shape: SvdShape) -> Self {
        self.shape = shape;
        self
    }

    /// Return options with the requested singular-vector gauge.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::{SvdGauge, SvdOptions};
    ///
    /// let options = SvdOptions::default().gauge(SvdGauge::CanonicalPivot);
    /// assert_eq!(options.gauge, SvdGauge::CanonicalPivot);
    /// ```
    pub fn gauge(mut self, gauge: SvdGauge) -> Self {
        self.gauge = gauge;
        self
    }

    /// Return options with an explicit derivative epsilon.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::SvdOptions;
    ///
    /// let options = SvdOptions::default().derivative_eps(1.0e-9);
    /// assert_eq!(options.derivative_eps, 1.0e-9);
    /// ```
    pub fn derivative_eps(mut self, derivative_eps: f64) -> Self {
        self.derivative_eps = derivative_eps;
        self
    }

    /// Return options with an explicit SVD driver.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::{SvdDriver, SvdOptions};
    ///
    /// let options = SvdOptions::default().driver(SvdDriver::Jacobi);
    /// assert_eq!(options.driver, SvdDriver::Jacobi);
    /// ```
    pub fn driver(mut self, driver: SvdDriver) -> Self {
        self.driver = driver;
        self
    }
}

/// Algorithm family used by [`EighOptions`].
///
/// The family changes speed and rounding, not the decomposition contract, so
/// gauges and AD rules are unaffected by the choice. A provider may ignore the
/// selection and run its single eigh kernel. Analogous to [`SvdDriver`] and to
/// `scipy.linalg.eigh(..., driver=...)`.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{EighDriver, EighOptions};
///
/// let options = EighOptions::default().driver(EighDriver::Jacobi);
/// assert_eq!(options.driver, EighDriver::Jacobi);
/// assert_eq!(EighOptions::default().driver, EighDriver::Auto);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EighDriver {
    /// The provider's default policy: the fastest divide-and-conquer kernel it
    /// can reach, including a single-launch batched entry point where one
    /// exists.
    ///
    /// Measured on an A100, the batched entry point is about 100x to 280x
    /// faster than the per-matrix loop this default used before. It is a
    /// different vendor routine, so a batched result can differ from the
    /// per-matrix loop in the last ULPs.
    #[default]
    Auto,
    /// Divide-and-conquer, which is what [`Self::Auto`] already selects. Kept
    /// as an explicit spelling of the same choice.
    /// On the CUDA provider this selects `cusolverDn<t>syevd`.
    DivideAndConquer,
    /// Jacobi rotations: worth asking for only on batches of small matrices.
    ///
    /// Measured on an A100 it is slightly ahead of the default up to about
    /// order 32 and loses from there, by about 4x at order 128 and far more on
    /// wide spectra, where it is also the less accurate of the two.
    /// On the CUDA provider this selects `cusolverDn<t>syevj`, `heevj` for
    /// complex input, and their batched forms.
    Jacobi,
}

/// Options for Hermitian eigenvalue decomposition.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{EighDriver, EighOptions, Uplo};
///
/// let options = EighOptions::default()
///     .derivative_eps(1.0e-10)
///     .driver(EighDriver::Jacobi)
///     .uplo(Uplo::Upper);
/// assert_eq!(options.derivative_eps, 1.0e-10);
/// assert_eq!(options.driver, EighDriver::Jacobi);
/// assert_eq!(options.uplo, Uplo::Upper);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct EighOptions {
    /// Eigenvector gauge convention.
    pub gauge: EighGauge,
    /// AD derivative regularization for repeated or nearly repeated eigenvalues.
    pub derivative_eps: f64,
    /// Algorithm family for the eigensolver; a provider may ignore it.
    pub driver: EighDriver,
    /// Whether a real batch may fall back to one launch per matrix.
    pub batch_policy: EighBatchPolicy,
    /// Which triangle of the Hermitian input is read.
    pub uplo: Uplo,
}

impl Default for EighOptions {
    fn default() -> Self {
        Self {
            gauge: EighGauge::Raw,
            derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
            driver: EighDriver::Auto,
            batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
            uplo: Uplo::Lower,
        }
    }
}

/// Whether a batched [`EighOptions`] call may fall back to one launch per
/// matrix.
///
/// [`Self::RequireBatched`] is the strict contract for a caller that promised
/// one launch per batch: when the selected driver's single-launch entry point
/// is unavailable, or the provider has no batched routine at all, `eigh`
/// returns a typed `Unsupported` error naming the missing capability instead of
/// launching one call per matrix.
///
/// A single matrix, and a batch whose size is at most one, already is one call
/// and is never refused.
///
/// # Carve-outs: where the policy is not consulted
///
/// The policy belongs to the two-output `eigh`, and it is part of that
/// operation's identity. A traced graph that keeps only the eigenvalues is
/// pruned to the values-only operation, which carries the driver but has no
/// batch policy at all, and whose recompute is free to take the per-matrix
/// loop:
///
/// - The traced extension op `LinalgOp::Eigh` is rewritten to `LinalgOp::EighVals`
///   when the vectors are dead, so a traced `eigh_with(RequireBatched)` whose
///   values feed the graph can be recomputed one launch per matrix on a cuSOLVER
///   below 11.7.1 without reporting anything.
/// - The values-only entries themselves (`eigvalsh` and friends) are not
///   strict: they carry no [`EighOptions`] and always accept the loop.
///
/// Ask for the two outputs, or check the result rather than the request, when
/// the launch count has to hold after tracing as well. Both refusals — the CUDA
/// one and the provider-neutral one — are attached to the two-output operation
/// for the same reason: the values-only paths reach the very same batched entry
/// point, so there is no separate capability for them to require.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{EighBatchPolicy, EighOptions};
///
/// let options = EighOptions::default().batch_policy(EighBatchPolicy::RequireBatched);
/// assert_eq!(options.batch_policy, EighBatchPolicy::RequireBatched);
/// assert_eq!(
///     EighOptions::default().batch_policy,
///     EighBatchPolicy::AllowPerMatrixFallback,
/// );
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EighBatchPolicy {
    /// Today's behaviour: a batch takes the single-launch routine when the
    /// provider has one and the per-matrix loop when it does not.
    #[default]
    AllowPerMatrixFallback,
    /// Refuse the per-matrix loop. On the CUDA provider this requires
    /// `cusolverDnXsyevBatched`, exported since cuSOLVER 11.7.1.
    ///
    /// This binds the two-output `eigh` only; see the type-level carve-outs for
    /// the values-only operation a traced graph is pruned to.
    RequireBatched,
}

impl EighOptions {
    /// Return options with the requested eigenvector gauge.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::{EighGauge, EighOptions};
    ///
    /// let options = EighOptions::default().gauge(EighGauge::CanonicalPivot);
    /// assert_eq!(options.gauge, EighGauge::CanonicalPivot);
    /// ```
    pub fn gauge(mut self, gauge: EighGauge) -> Self {
        self.gauge = gauge;
        self
    }

    /// Return options with an explicit derivative epsilon.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::EighOptions;
    ///
    /// let options = EighOptions::default().derivative_eps(1.0e-9);
    /// assert_eq!(options.derivative_eps, 1.0e-9);
    /// ```
    pub fn derivative_eps(mut self, derivative_eps: f64) -> Self {
        self.derivative_eps = derivative_eps;
        self
    }

    /// Return options with an explicit eigensolver driver.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::{EighDriver, EighOptions};
    ///
    /// let options = EighOptions::default().driver(EighDriver::DivideAndConquer);
    /// assert_eq!(options.driver, EighDriver::DivideAndConquer);
    /// ```
    pub fn driver(mut self, driver: EighDriver) -> Self {
        self.driver = driver;
        self
    }

    /// Return options that refuse the per-matrix fallback for a real batch.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::{EighBatchPolicy, EighOptions};
    ///
    /// let options = EighOptions::default().batch_policy(EighBatchPolicy::RequireBatched);
    /// assert_eq!(options.batch_policy, EighBatchPolicy::RequireBatched);
    /// ```
    pub fn batch_policy(mut self, batch_policy: EighBatchPolicy) -> Self {
        self.batch_policy = batch_policy;
        self
    }

    /// Return options that read the given triangle of the Hermitian input.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::{EighOptions, Uplo};
    ///
    /// let options = EighOptions::default().uplo(Uplo::Upper);
    /// assert_eq!(options.uplo, Uplo::Upper);
    /// assert_eq!(EighOptions::default().uplo, Uplo::Lower);
    /// ```
    pub fn uplo(mut self, uplo: Uplo) -> Self {
        self.uplo = uplo;
        self
    }
}

/// Options for QR decomposition.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{QrGauge, QrOptions};
///
/// let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
/// assert_eq!(options.gauge, QrGauge::PositiveDiagonal);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct QrOptions {
    /// QR sign or phase convention.
    pub gauge: QrGauge,
}

impl Default for QrOptions {
    fn default() -> Self {
        Self {
            gauge: QrGauge::Raw,
        }
    }
}

impl QrOptions {
    /// Return options with the requested QR gauge.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::{QrGauge, QrOptions};
    ///
    /// let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
    /// assert_eq!(options.gauge, QrGauge::PositiveDiagonal);
    /// ```
    pub fn gauge(mut self, gauge: QrGauge) -> Self {
        self.gauge = gauge;
        self
    }
}

/// Present a Hermitian operand so the lower-triangle-reading kernels see the
/// triangle the caller asked for.
///
/// Every provider reads the lower triangle, so `Uplo::Upper` is folded onto it:
/// the upper triangle of `a` is the lower triangle of `a^H`, so the operand is
/// conjugated and transposed first. Returns `None` for `Uplo::Lower`, which
/// needs no operand copy, and for a rank below two, where the transpose has no
/// matrix axes to swap and the provider's own rank check reports the error.
pub(crate) fn eigh_uplo_operand<S: Engine + ?Sized>(
    engine: &mut S,
    input: TensorRead<'_>,
    uplo: Uplo,
) -> tenferro_tensor::Result<Option<Tensor>> {
    if uplo == Uplo::Lower || input.shape().len() < 2 {
        return Ok(None);
    }
    let conjugated = engine.conj_read(input)?;
    let mut perm: Vec<usize> = (0..conjugated.shape().len()).collect();
    perm.swap(0, 1);
    engine
        .transpose_read(TensorRead::from_tensor(&conjugated), &perm)
        .map(Some)
}

pub(crate) fn validate_derivative_eps(
    op: &'static str,
    derivative_eps: f64,
) -> tenferro_tensor::Result<()> {
    if derivative_eps.is_finite() && derivative_eps > 0.0 {
        Ok(())
    } else {
        Err(Error::invalid_argument(
            op,
            "derivative_eps",
            format!("must be positive and finite, got {derivative_eps}"),
        ))
    }
}

/// Refuse [`EighBatchPolicy::RequireBatched`] on a provider with no batched
/// eigensolver.
///
/// A batch of at most one matrix is already one call, so the policy has nothing
/// to refuse there and the call proceeds. `shape` is the operand's shape; the
/// batch is every trailing axis.
pub(crate) fn reject_required_batched(
    op: &'static str,
    options: &EighOptions,
    shape: &[usize],
) -> tenferro_tensor::Result<()> {
    // A rank below two is not a matrix at all; leave that to the provider's own
    // rank validation rather than indexing into it here.
    //
    // The trailing extents are user-controlled metadata: each may fit `usize`
    // while their product does not. Checked multiplication keeps the public
    // path from panicking (debug) or wrapping to zero (release) before the
    // provider validates the rank. A zero extent does not license skipping the
    // check: the batch count is what the caller asked to be launched at once
    // (#3196).
    let batch = shape
        .get(2..)
        .map_or(Some(1), |batch| {
            batch
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        })
        .ok_or_else(|| Error::validation(op, ValidationError::IntegerOverflow))?;
    if options.batch_policy == EighBatchPolicy::RequireBatched && batch > 1 {
        return Err(tenferro_tensor::Error::unsupported(
            op,
            "EighBatchPolicy::RequireBatched needs a batched eigensolver; this provider solves a \
             batch with one launch per matrix, so the whole-batch single launch it was asked for \
             is unavailable. Use EighBatchPolicy::AllowPerMatrixFallback to accept that loop",
        ));
    }
    Ok(())
}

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
    /// input dtype. An explicit cutoff must be finite. Negative values act as zero.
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

pub(crate) fn validate_pinv_rtol(rtol: f64) -> tenferro_tensor::Result<f64> {
    if !rtol.is_finite() {
        return Err(Error::invalid_argument(
            "pinv",
            "rtol",
            format!("must be finite, got {rtol}"),
        ));
    }
    // PinvOptions::rtol defines a negative cutoff as zero.
    Ok(rtol.max(0.0))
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
