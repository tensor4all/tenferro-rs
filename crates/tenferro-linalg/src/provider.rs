//! Provider hooks of the linalg family: the [`LinalgBackend`] trait a backend
//! implements so the linalg operations run on it (exception E10, #3017).
//!
//! A hook is a provider contract, not a user spelling: users call the grammar
//! (`a.svd(exec)`, `a.svd_with(&opts, exec)`) of [`crate::LinalgOps`]. The trait is
//! reachable here and not from the crate root or the prelude, and a new hook name
//! must be `op` + `_read` [`_into` \[`_accum`\]] (`scripts/check-api-added-names.py`).

use std::ops::Range;

use tenferro_cpu::with_cpu_engine;
#[cfg(feature = "cuda")]
use tenferro_gpu::cuda::raw::with_cuda_engine;
use tenferro_tensor::{Engine, Tensor, TensorRead, TensorWrite};

/// Compact provider-neutral Householder QR payload used by backend hooks.
#[doc(hidden)]
#[derive(Debug)]
pub struct CompactQrResult {
    pub(crate) packed: Tensor,
    pub(crate) coeff: Tensor,
}

pub(crate) use crate::error::unsupported_dtype;
use crate::options::{
    apply_eigh_gauge, apply_qr_gauge, apply_svd_gauge, eigh_uplo_operand, reject_required_batched,
    validate_derivative_eps, EighDriver, EighOptions, QrOptions, SvdDriver, SvdOptions,
};
use crate::results::positional::GaugeInPlace;
use crate::validation::{matrix_core_and_batch, matrix_with_batch_shape, vector_with_batch_shape};
use crate::{
    Eig, Eigh, FullPivLu, FullPivLuTruncated, Lu, LuFactor, LuFactorSolve, Qr,
    RankRevealingQrOptions, RankRevealingQrResult, Svd,
};

/// Backend surface required by the linalg extension runtime.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu::{with_cpu_engine, CpuEngine};
/// use tenferro_linalg::provider::LinalgBackend;
///
/// fn assert_linalg_backend<B: LinalgBackend>() {}
///
/// assert_linalg_backend::<CpuEngine>();
/// let mut host = tenferro_cpu::CpuEngine::serial();
/// {
///     with_cpu_engine(&mut host, |_backend| ())
///         .expect("CpuEngine must expose a CpuEngine");
/// };
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait LinalgBackend: Engine {
    /// Compute a Cholesky factorization.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for non-matrix, non-square, or unsupported
    /// input dtypes; `Error::Extension` with `ErrorKind::NumericalFailure`
    /// when the matrix is not positive definite; or a typed backend source
    /// when the provider cannot execute the factorization.
    fn cholesky(&mut self, input: &Tensor) -> tenferro_tensor::Result<Tensor>;

    /// Solve a triangular linear system with explicit side, triangle,
    /// transpose, and unit-diagonal flags.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for incompatible matrix/rhs shapes, rank,
    /// or dtype; `Error::Extension` with `ErrorKind::NumericalFailure` for a
    /// singular or zero-diagonal system; or a typed backend source for a
    /// provider failure.
    fn triangular_solve(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
    ) -> tenferro_tensor::Result<Tensor>;

    // INVARIANT: the six flags are the public triangular-solve contract and mirror the owned hook.
    #[allow(clippy::too_many_arguments)]
    /// Solve a triangular linear system from tensor read targets.
    ///
    /// Backends may canonicalize the inputs inside the same placement family,
    /// but must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 1.0, 3.0])?;
    /// let b = Tensor::from_vec_col_major(vec![2, 1], vec![4.0_f64, 9.0])?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let x = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.triangular_solve_read(
    ///             TensorRead::from_tensor(&a),
    ///             TensorRead::from_tensor(&b),
    ///             true,
    ///             false,
    ///             false,
    ///             false,
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// let x = x.into_typed::<f64>().expect("F64 inputs return F64 output");
    /// assert_eq!(x.host_data()?, &[0.5, 3.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets. Implementations may return
    /// `Error::Validation` for incompatible shapes or dtypes,
    /// `Error::RuntimeState` for invalid placement, `Error::Extension` for a
    /// singular system, or a typed backend-source error.
    fn triangular_solve_read(
        &mut self,
        _a: TensorRead<'_>,
        _b: TensorRead<'_>,
        _left_side: bool,
        _lower: bool,
        _transpose_a: bool,
        _unit_diagonal: bool,
    ) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "triangular_solve",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    /// Compute public LU outputs `(P, L, U, parity)`.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` when the input is not a supported matrix or
    /// dtype, and `Error::Extension` or a typed backend source when LU
    /// execution or pivot storage fails.
    fn lu(&mut self, input: &Tensor) -> tenferro_tensor::Result<Lu<Tensor, Tensor>>;

    #[doc(hidden)]
    fn lu_factor(&mut self, _input: &Tensor) -> tenferro_tensor::Result<LuFactor<Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "lu_factor",
            format!(
                "backend {} does not implement internal packed LU factorization",
                std::any::type_name::<Self>()
            ),
        ))
    }

    /// Compute complete-pivot LU outputs `(P, L, U, Q, parity)`.
    ///
    /// The input is a batch of `m x n` matrices, square or rectangular. With
    /// `k = min(m, n)`, each item yields the `m x m` row permutation `P`, the
    /// unit-lower-triangular `m x k` factor `L`, the upper-triangular `k x n`
    /// factor `U` and the `n x n` column permutation `Q`; batch axes follow.
    ///
    /// The reconstruction convention is `A = P^T * L * U * Q`, equivalently
    /// `P * A * Q^T = L * U`. `parity` is a scalar real tensor containing
    /// `+1` or `-1`: `F32` for `F32`/`C32` inputs and `F64` for `F64`/`C64`
    /// inputs.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for an invalid rank or dtype, and `Error::Extension` or a typed backend source
    /// when complete-pivot factorization cannot be executed.
    fn full_piv_lu(&mut self, input: &Tensor)
        -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>>;

    /// Solve a linear system through the complete-pivot LU path.
    ///
    /// With `transpose_a = false`, this solves `A * x = b`. With
    /// `transpose_a = true`, this solves `A^T * x = b`.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for incompatible coefficient/rhs shapes or
    /// dtypes, `Error::Extension` with `ErrorKind::NumericalFailure` for a
    /// singular system, or a typed backend source for provider failure.
    fn full_piv_lu_solve(
        &mut self,
        a: &Tensor,
        b: &Tensor,
        transpose_a: bool,
    ) -> tenferro_tensor::Result<Tensor>;

    /// Compute public SVD outputs `(U, S, Vt)`.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for an unsupported rank or dtype and a
    /// typed `Error::Extension` or backend source when the solver fails.
    fn svd(&mut self, input: &Tensor) -> tenferro_tensor::Result<Svd<Tensor, Tensor>>;

    /// Compute public SVD outputs `(U, S, Vt)` with explicit options.
    ///
    /// `derivative_eps` is validated for API consistency, but concrete backend
    /// execution does not perform AD. `gauge` controls optional singular-vector
    /// post-processing. `driver` selects the cuSOLVER routine on the CUDA
    /// backend; the default implementation ignores it because the CPU provider
    /// have a single SVD kernel.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::{SvdGauge, SvdOptions};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::Tensor;
    ///
    /// let input = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 2.0])?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.svd_with_options(
    ///             &input,
    ///             SvdOptions::default().gauge(SvdGauge::CanonicalPivot),
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.s.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] containing
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] when
    /// `derivative_eps` is non-finite or non-positive, or when canonical gauge
    /// output metadata is malformed. It can return
    /// [`tenferro_tensor::Error::Validation`] with
    /// [`tenferro_tensor::ValidationError::RankMismatch`],
    /// [`tenferro_tensor::ValidationError::ShapeMismatch`], or
    /// [`tenferro_tensor::ValidationError::DTypeMismatch`] for the input
    /// or generated outputs, [`tenferro_tensor::Error::Extension`] with the
    /// typed `tenferro_linalg::Error::UnsupportedDType` or
    /// `NonConvergence` source, [`tenferro_tensor::Error::BackendSource`] for
    /// provider calls, and [`tenferro_tensor::Error::RuntimeState`] for
    /// placement failures.
    fn svd_with_options(
        &mut self,
        input: &Tensor,
        options: SvdOptions,
    ) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        validate_derivative_eps("svd_with_options", options.derivative_eps)?;
        self.svd(input)?
            .gauge(|outputs| apply_svd_gauge(options.gauge, outputs))
    }

    /// Compute public full-matrices SVD outputs `(U, S, Vt)` with `U` shaped
    /// `m x m` and `Vt` shaped `n x n`, so the trailing `Vt` rows span the
    /// input's right nullspace.
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported`: a backend that
    /// does not implement the full variant reports it explicitly rather than
    /// silently falling back to the thin decomposition. Implementing backends
    /// may additionally return `Error::Validation` for an unsupported rank or
    /// dtype and a typed backend source when the solver fails.
    fn svd_full(&mut self, _input: &Tensor) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "svd_full",
            format!(
                "backend {} does not implement full-matrices SVD",
                std::any::type_name::<Self>()
            ),
        ))
    }

    /// Compute full-matrices SVD outputs `(U, S, Vt)` from a tensor read target.
    ///
    /// This is the borrowed-input counterpart of [`LinalgBackend::svd_full`] and
    /// keeps the same output contract: `U` is `m x m`, `S` has `min(m, n)`
    /// entries, and `Vt` is `n x n`. Backends may canonicalize the input inside
    /// the same placement family, but must not silently transfer between CPU
    /// and GPU memory, and must not substitute the thin decomposition.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(vec![1, 2], vec![1.0, 1.0])?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.svd_full_read(TensorRead::from_view(TensorView::F64(input.as_view())))
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.u.shape(), &[1, 1]);
    /// assert_eq!(outputs.s.shape(), &[1]);
    /// assert_eq!(outputs.vh.shape(), &[2, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets for the full variant; an
    /// implementation may instead return `Error::Validation` for an unsupported
    /// rank or dtype, `Error::Unsupported` when the selected provider has no
    /// full-matrices kernel, and a typed backend source when the solver fails.
    fn svd_full_read(
        &mut self,
        _input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "svd_full",
            "backend does not accept tensor reads for full-matrices SVD at this execution boundary",
        ))
    }

    #[doc(hidden)]
    fn svd_values(&mut self, _input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "svd_values",
            format!(
                "backend {} does not implement internal singular-values-only decomposition",
                std::any::type_name::<Self>()
            ),
        ))
    }

    /// Singular values only with an explicit CUDA driver. The default
    /// implementation ignores the driver, matching [`LinalgBackend::svd_with_options`].
    #[doc(hidden)]
    fn svd_values_with_driver(
        &mut self,
        input: &Tensor,
        _driver: SvdDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        self.svd_values(input)
    }

    /// Compute a singular value decomposition from a tensor read target.
    ///
    /// Backends may canonicalize the input inside the same placement family, but
    /// must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![1.0, 0.0, 0.0, 2.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.svd_read(TensorRead::from_view(TensorView::F64(input.as_view())))
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.s.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets; an implementation may instead
    /// return validation or typed backend-source errors after canonicalizing
    /// the view.
    fn svd_read(&mut self, _input: TensorRead<'_>) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "svd",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    /// Compute public SVD outputs `(U, S, Vt)` from a tensor read target with
    /// explicit options.
    ///
    /// This is the borrowed-input counterpart of
    /// [`LinalgBackend::svd_with_options`]. The default implementation runs
    /// [`LinalgBackend::svd_read`] and applies the gauge on the host; it
    /// ignores `driver` because the CPU provider has a single SVD kernel. The
    /// CUDA backend overrides it so the driver reaches cuSOLVER.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::{SvdDriver, SvdOptions};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![1.0, 0.0, 0.0, 2.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.svd_with_options_read(
    ///             TensorRead::from_view(TensorView::F64(input.as_view())),
    ///             SvdOptions::default().driver(SvdDriver::QrBased),
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.s.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] containing
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] when
    /// `derivative_eps` is non-finite or non-positive, plus the validation,
    /// unsupported-dtype, numerical, placement, or typed backend/provider
    /// errors from [`LinalgBackend::svd_read`] and the gauge metadata and
    /// host-access errors from the default host gauge path.
    fn svd_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: SvdOptions,
    ) -> tenferro_tensor::Result<Svd<Tensor, Tensor>> {
        validate_derivative_eps("svd_with_options_read", options.derivative_eps)?;
        self.svd_read(input)?
            .gauge(|outputs| apply_svd_gauge(options.gauge, outputs))
    }

    #[doc(hidden)]
    fn svd_values_read(&mut self, _input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "svd_values",
            "backend does not implement borrowed singular-values-only decomposition",
        ))
    }

    /// Borrowed-input counterpart of [`LinalgBackend::svd_values_with_driver`].
    #[doc(hidden)]
    fn svd_values_with_driver_read(
        &mut self,
        input: TensorRead<'_>,
        _driver: SvdDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        self.svd_values_read(input)
    }

    /// Compute public QR outputs `(Q, R)`.
    ///
    /// QR is thin: for an `m x n` input, `Q` has shape `m x min(m, n)` and
    /// `R` has shape `min(m, n) x n`.
    ///
    /// This is [`LinalgBackend::qr_with_options`] with default options. The
    /// CUDA provider does not inspect the cuSOLVER device status flags for
    /// ordinary QR; synchronous provider errors still propagate. It does not
    /// report rank deficiency: shapes and dtypes are validated up front, and a
    /// rank-deficient input still yields its valid `(Q, R)` factors.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for an unsupported rank, shape, or dtype,
    /// and a typed `Error::Extension` or backend source when QR execution
    /// fails.
    fn qr(&mut self, input: &Tensor) -> tenferro_tensor::Result<Qr<Tensor>>;

    /// Compute public QR outputs `(Q, R)` with explicit options.
    ///
    /// `gauge` controls optional sign or phase post-processing. The CUDA
    /// provider does not inspect the cuSOLVER device status flags for ordinary
    /// QR; synchronous provider errors still propagate. It does not report
    /// rank deficiency: shapes and dtypes are validated up front, and a
    /// rank-deficient input still yields its valid factors. The caller's own
    /// verification decides whether those factors are acceptable.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::{QrGauge, QrOptions};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::Tensor;
    ///
    /// let input = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 2.0])?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.qr_with_options(
    ///             &input,
    ///             QrOptions::default().gauge(QrGauge::PositiveDiagonal),
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.q.shape(), &[2, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] containing
    /// [`tenferro_tensor::ValidationError::RankMismatch`] or
    /// [`tenferro_tensor::ValidationError::ShapeMismatch`] for an invalid
    /// matrix input, or [`tenferro_tensor::ValidationError::InvalidArgument`]
    /// for malformed gauge output metadata, checked size arithmetic, or an
    /// unavailable compiled provider. A mismatched generated `Q`/`R` dtype is reported as
    /// [`tenferro_tensor::ValidationError::DTypeMismatch`]. Provider
    /// unsupported dtype or numerical rejection is
    /// [`tenferro_tensor::Error::Extension`] with a typed linalg source, while
    /// provider failures use [`tenferro_tensor::Error::BackendSource`] and a
    /// backend-resident input uses [`tenferro_tensor::Error::RuntimeState`].
    fn qr_with_options(
        &mut self,
        input: &Tensor,
        options: QrOptions,
    ) -> tenferro_tensor::Result<Qr<Tensor>> {
        self.qr(input)?
            .gauge(|outputs| apply_qr_gauge(options.gauge, outputs))
    }

    /// Compute public QR outputs `(Q, R)` from a tensor read target.
    ///
    /// Backends may canonicalize the input inside the same placement family, but
    /// must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![1.0, 0.0, 0.0, 2.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.qr_read(TensorRead::from_view(TensorView::F64(input.as_view())))
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.q.shape(), &[2, 2]);
    /// assert_eq!(outputs.r.shape(), &[2, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets; implementations may return
    /// validation or typed backend-source errors.
    fn qr_read(&mut self, _input: TensorRead<'_>) -> tenferro_tensor::Result<Qr<Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "qr",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    /// Compute public QR outputs `(Q, R)` from a tensor read target with options.
    ///
    /// Backends override this hook to fold gauge handling into the factorization
    /// (for example CPU via `tlinalg::qr::qr_positive_into`) or keep it in the
    /// input placement (device backends). The default applies the host gauge
    /// after [`LinalgBackend::qr_read`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::{QrGauge, QrOptions};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let input = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 2.0])?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.qr_with_options_read(
    ///             TensorRead::from_tensor(&input),
    ///             QrOptions::default().gauge(QrGauge::PositiveDiagonal),
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.q.shape(), &[2, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the validation, unsupported-dtype, numerical, placement, or
    /// typed backend/provider errors from [`LinalgBackend::qr_read`], plus
    /// gauge metadata and host-access errors from the default host gauge path.
    fn qr_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: QrOptions,
    ) -> tenferro_tensor::Result<Qr<Tensor>> {
        self.qr_read(input)?
            .gauge(|outputs| apply_qr_gauge(options.gauge, outputs))
    }

    #[doc(hidden)]
    fn rank_revealing_qr(
        &mut self,
        _input: &Tensor,
        _options: RankRevealingQrOptions,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "rank_revealing_qr",
            "backend does not implement rank-revealing QR",
        ))
    }

    #[doc(hidden)]
    fn rank_revealing_qr_read(
        &mut self,
        _input: TensorRead<'_>,
        _options: RankRevealingQrOptions,
    ) -> tenferro_tensor::Result<RankRevealingQrResult<Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "rank_revealing_qr",
            "backend does not implement borrowed rank-revealing QR",
        ))
    }

    #[doc(hidden)]
    fn householder_qr(&mut self, _input: &Tensor) -> tenferro_tensor::Result<CompactQrResult> {
        Err(tenferro_tensor::Error::unsupported(
            "householder_qr",
            "backend does not implement compact Householder QR",
        ))
    }

    /// Compact Householder QR of a borrowed operand.
    ///
    /// The default stages the operand through `to_contiguous_read`; a host backend overrides it so
    /// a compact operand reaches the packed factorization state without that staging copy.
    #[doc(hidden)]
    fn householder_qr_read(
        &mut self,
        input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<CompactQrResult> {
        let compact = self.to_contiguous_read(input)?;
        self.householder_qr(&compact)
    }

    #[doc(hidden)]
    fn householder_qr_from_factors(
        &mut self,
        _q: &Tensor,
        _r: &Tensor,
    ) -> tenferro_tensor::Result<CompactQrResult> {
        Err(tenferro_tensor::Error::unsupported(
            "householder_qr_from_factors",
            "backend does not implement compact Householder QR factor import",
        ))
    }

    #[doc(hidden)]
    fn householder_qr_append(
        &mut self,
        _packed: &Tensor,
        _coeff: &Tensor,
        _block: &Tensor,
    ) -> tenferro_tensor::Result<CompactQrResult> {
        Err(tenferro_tensor::Error::unsupported(
            "householder_qr_append",
            "backend does not implement compact Householder QR append",
        ))
    }

    #[doc(hidden)]
    fn householder_qr_r(
        &mut self,
        _packed: &Tensor,
        _coeff: &Tensor,
        _options: QrOptions,
    ) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "householder_qr_r",
            "backend does not implement compact Householder QR extraction",
        ))
    }

    /// Materialize Q columns `columns` from compact Householder state.
    ///
    /// The reachable width is full Q: for an `m x n` input, `columns` may run
    /// to `m`, and the columns past `k = min(m, n)` span the orthogonal
    /// complement of the input's column space. `QrOptions::gauge` comes from
    /// R's diagonal and therefore applies to the first `k` columns only.
    #[doc(hidden)]
    fn householder_qr_q_columns(
        &mut self,
        _packed: &Tensor,
        _coeff: &Tensor,
        _columns: Range<usize>,
        _options: QrOptions,
    ) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "householder_qr_q_columns",
            "backend does not implement compact Householder Q-column materialization",
        ))
    }

    /// Multiply the thin orthogonal factor by a block: `Q * B`.
    ///
    /// `block` has `min(m, n)` rows and any number of columns; the result has `m` rows. The gauge
    /// acts as it does in `householder_qr_q_columns`, so `Q` is the same factor that the thin
    /// columns of `householder_qr_q_columns` return.
    #[doc(hidden)]
    fn householder_qr_apply_q_left(
        &mut self,
        _packed: &Tensor,
        _coeff: &Tensor,
        _block: &Tensor,
        _options: QrOptions,
    ) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "householder_qr_apply_q_left",
            "backend does not implement compact Householder Q application",
        ))
    }

    /// Compute public Hermitian eigendecomposition outputs `(values, vectors)`.
    ///
    /// The returned vector order is `[values, vectors]`, where `values` has
    /// shape `[n]` and `vectors` has shape `[n, n]`.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for a non-square or unsupported-dtype input
    /// and a typed `Error::Extension` or backend source when eigendecomposition
    /// fails.
    fn eigh(&mut self, input: &Tensor) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>>;

    /// Compute public Hermitian eigendecomposition outputs with explicit options.
    ///
    /// `derivative_eps` is validated for API consistency, but concrete backend
    /// execution does not perform AD. `gauge` controls optional eigenvector
    /// post-processing.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::{EighGauge, EighOptions};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::Tensor;
    ///
    /// let input = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 2.0])?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.eigh_with_options(
    ///             &input,
    ///             EighOptions::default()
    ///                 .gauge(EighGauge::CanonicalPivot)
    ///                 .derivative_eps(1.0e-10),
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.values.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] containing
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] when
    /// `derivative_eps` is non-finite or non-positive, when canonical gauge
    /// output metadata is malformed, or when checked output-size arithmetic
    /// overflows. It can return [`tenferro_tensor::Error::Validation`] with
    /// [`tenferro_tensor::ValidationError::RankMismatch`] or
    /// [`tenferro_tensor::ValidationError::ShapeMismatch`] for the
    /// matrix input, or [`tenferro_tensor::ValidationError::DTypeMismatch`]
    /// for generated outputs. It can also return
    /// [`tenferro_tensor::Error::Extension`] with typed
    /// `tenferro_linalg::Error::UnsupportedDType` or `NonConvergence`, and
    /// [`tenferro_tensor::Error::BackendSource`] or
    /// [`tenferro_tensor::Error::RuntimeState`] for provider and placement
    /// failures.
    ///
    /// `EighOptions::batch_policy` of
    /// [`crate::EighBatchPolicy::RequireBatched`] adds
    /// [`tenferro_tensor::Error::Unsupported`] for a real batch on a provider
    /// without a batched eigensolver — this default implementation among them,
    /// because it runs [`LinalgBackend::eigh`], one launch per matrix.
    fn eigh_with_options(
        &mut self,
        input: &Tensor,
        options: EighOptions,
    ) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        validate_derivative_eps("eigh_with_options", options.derivative_eps)?;
        reject_required_batched("eigh_with_options", &options, input.shape())?;
        let transposed = eigh_uplo_operand(self, TensorRead::from_tensor(input), options.uplo)?;
        let outputs = match &transposed {
            Some(transposed) => self.eigh(transposed)?,
            None => self.eigh(input)?,
        };
        outputs.gauge(|outputs| apply_eigh_gauge(options.gauge, outputs))
    }

    /// Compute public eigh outputs `(values, vectors)` from a tensor read
    /// target with explicit options.
    ///
    /// This is the borrowed-input counterpart of
    /// [`LinalgBackend::eigh_with_options`]. The default implementation runs
    /// [`LinalgBackend::eigh_read`] and applies the gauge on the host; it
    /// ignores `driver` because the CPU provider has a single eigh kernel. The
    /// CUDA backend overrides it so the driver reaches cuSOLVER.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::{EighDriver, EighOptions};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![2.0, 0.0, 0.0, 3.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.eigh_with_options_read(
    ///             TensorRead::from_view(TensorView::F64(input.as_view())),
    ///             EighOptions::default().driver(EighDriver::Jacobi),
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.values.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] containing
    /// [`tenferro_tensor::ValidationError::InvalidArgument`] when
    /// `derivative_eps` is non-finite or non-positive, plus the validation,
    /// unsupported-dtype, numerical, placement, or typed backend/provider
    /// errors from [`LinalgBackend::eigh_read`] and the gauge metadata and
    /// host-access errors from the default host gauge path.
    /// [`crate::EighBatchPolicy::RequireBatched`] adds the same
    /// [`tenferro_tensor::Error::Unsupported`] refusal as
    /// [`LinalgBackend::eigh_with_options`] for a real batch.
    fn eigh_with_options_read(
        &mut self,
        input: TensorRead<'_>,
        options: EighOptions,
    ) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        validate_derivative_eps("eigh_with_options_read", options.derivative_eps)?;
        reject_required_batched("eigh_with_options_read", &options, input.shape())?;
        let outputs = match eigh_uplo_operand(self, input.clone(), options.uplo)? {
            Some(transposed) => self.eigh_read(TensorRead::from_tensor(&transposed))?,
            None => self.eigh_read(input)?,
        };
        outputs.gauge(|outputs| apply_eigh_gauge(options.gauge, outputs))
    }

    /// Compute public Hermitian eigendecomposition outputs from a tensor read target.
    ///
    /// Backends may canonicalize the input inside the same placement family, but
    /// must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![1.0, 0.0, 0.0, 2.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.eigh_read(TensorRead::from_view(TensorView::F64(input.as_view())))
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(outputs.values.shape(), &[2]);
    /// assert_eq!(outputs.vectors.shape(), &[2, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets; implementations may return
    /// validation or typed backend-source errors.
    fn eigh_read(
        &mut self,
        _input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Eigh<Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "eigh",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    /// Compute Cholesky factorization from a tensor read target.
    ///
    /// Backends may canonicalize the input inside the same placement family, but
    /// must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![4.0, 2.0, 2.0, 3.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let output = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.cholesky_read(TensorRead::from_view(TensorView::F64(input.as_view())))
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(output.shape(), &[2, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets; implementations may return
    /// validation or typed backend-source errors.
    fn cholesky_read(&mut self, _input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "cholesky",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    /// Compute public LU outputs from a tensor read target.
    ///
    /// Backends may canonicalize the input inside the same placement family, but
    /// must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![1.0, 3.0, 2.0, 4.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.lu_read(TensorRead::from_view(TensorView::F64(input.as_view())))
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets; implementations may return
    /// validation or typed backend-source errors.
    fn lu_read(&mut self, _input: TensorRead<'_>) -> tenferro_tensor::Result<Lu<Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "lu",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    /// Compute public full-pivoting LU outputs from a tensor read target.
    ///
    /// Backends may canonicalize the input inside the same placement family, but
    /// must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![1.0, 3.0, 2.0, 4.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.full_piv_lu_read(TensorRead::from_view(TensorView::F64(input.as_view())))
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets; implementations may return
    /// validation or typed backend-source errors.
    fn full_piv_lu_read(
        &mut self,
        _input: TensorRead<'_>,
    ) -> tenferro_tensor::Result<FullPivLu<Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "full_piv_lu",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    /// Rank-truncated complete-pivoting LU from a tensor read target.
    ///
    /// Returns `[P, L, U, Q, parity, rank]`: the shapes of `L` and `U` follow the capacity
    /// `min(m, n, max_rank)` (see [`crate::FullPivLuTruncated`]), `parity` is real and `rank` is an
    /// `i64` tensor of the batch shape. With default options the first five outputs are bitwise those
    /// of [`LinalgBackend::full_piv_lu_read`].
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::FullPivLuTruncation;
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// // A rank-one 2 x 2 matrix stops after one pivot.
    /// let input = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 2.0, 4.0])?;
    /// let mut host = CpuEngine::serial();
    /// let outputs = with_cpu_engine(&mut host, |backend| {
    ///     backend.full_piv_lu_truncated_read(
    ///         TensorRead::from_tensor(&input),
    ///         FullPivLuTruncation::default().rel_tol(1.0e-10),
    ///     )
    /// })
    /// .expect("CpuEngine must expose a CpuEngine")?;
    /// assert_eq!(outputs.rank.as_slice::<i64>()?, &[1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` (the CUDA backend has no
    /// complete-pivoting LU). The CPU backend returns an invalid-argument error for a negative or
    /// non-finite tolerance and `Unsupported` for a non-floating dtype.
    #[doc(hidden)]
    fn full_piv_lu_truncated_read(
        &mut self,
        _input: TensorRead<'_>,
        _truncation: crate::FullPivLuTruncation,
    ) -> tenferro_tensor::Result<FullPivLuTruncated<Tensor, Tensor, Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "full_piv_lu_truncated",
            "backend does not implement rank-truncated complete-pivoting LU",
        ))
    }

    /// Compute general eigendecomposition outputs from a tensor read target.
    ///
    /// Backends may canonicalize the input inside the same placement family, but
    /// must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensor};
    ///
    /// let input = TypedTensor::<f64>::from_vec_col_major(
    ///     vec![2, 2],
    ///     vec![2.0, 0.0, 0.0, 3.0],
    /// )?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let outputs = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.eig_read(TensorRead::from_view(TensorView::F64(input.as_view())))
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets; implementations may return
    /// validation or typed backend-source errors.
    fn eig_read(&mut self, _input: TensorRead<'_>) -> tenferro_tensor::Result<Eig<Tensor>> {
        Err(tenferro_tensor::Error::unsupported(
            "eig",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    #[doc(hidden)]
    fn eigh_values(&mut self, _input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "eigh_values",
            format!(
                "backend {} does not implement internal Hermitian eigenvalues-only decomposition",
                std::any::type_name::<Self>()
            ),
        ))
    }

    /// Eigenvalues only with an explicit CUDA driver. The default
    /// implementation ignores the driver, matching
    /// [`LinalgBackend::eigh_with_options`].
    #[doc(hidden)]
    fn eigh_values_with_driver(
        &mut self,
        input: &Tensor,
        _driver: EighDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        self.eigh_values(input)
    }

    #[doc(hidden)]
    fn eigh_values_read(&mut self, _input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "eigh_values",
            "backend does not implement borrowed Hermitian eigenvalues-only decomposition",
        ))
    }

    /// Borrowed-input counterpart of
    /// [`LinalgBackend::eigh_values_with_driver`].
    #[doc(hidden)]
    fn eigh_values_with_driver_read(
        &mut self,
        input: TensorRead<'_>,
        _driver: EighDriver,
    ) -> tenferro_tensor::Result<Tensor> {
        self.eigh_values_read(input)
    }

    /// Compute public general eigendecomposition outputs `(values, vectors)`.
    /// Eigenvectors come back with unit 2-norm columns, whichever provider computed them;
    /// a column the provider left non-finite is reported as a numerical failure instead
    /// of being returned as `NaN` (#2148).
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for a non-square, rank, or dtype mismatch,
    /// and a typed `Error::Extension` or backend source when the eigensolver
    /// fails.
    fn eig(&mut self, input: &Tensor) -> tenferro_tensor::Result<Eig<Tensor>>;

    #[doc(hidden)]
    fn eig_values(&mut self, _input: &Tensor) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "eig_values",
            format!(
                "backend {} does not implement internal general eigenvalues-only decomposition",
                std::any::type_name::<Self>()
            ),
        ))
    }

    #[doc(hidden)]
    fn eig_values_read(&mut self, _input: TensorRead<'_>) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "eig_values",
            "backend does not implement borrowed general eigenvalues-only decomposition",
        ))
    }

    /// Solve a dense linear system.
    ///
    /// The CUDA provider does not inspect the cuSOLVER `getrf` status flag on
    /// the forward solve path, so it performs no per-call non-singularity check
    /// and issues no host round trip. An exactly singular input is left to the
    /// caller's verification, as in `torch.linalg.solve`. A CPU backend may
    /// still report its own exactly singular factor as `Error::Singular`.
    ///
    /// # Errors
    ///
    /// Returns `Error::Validation` for incompatible matrix/rhs shapes, rank,
    /// or dtype; `Error::Extension` with `ErrorKind::NumericalFailure` for a
    /// singular system; or a typed backend source for provider failure.
    fn solve(&mut self, a: &Tensor, b: &Tensor) -> tenferro_tensor::Result<Tensor>;

    /// Solve a linear system from tensor read targets.
    ///
    /// Backends may canonicalize the inputs inside the same placement family,
    /// but must not silently transfer between CPU and GPU memory.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 3.0])?;
    /// let b = Tensor::from_vec_col_major(vec![2, 1], vec![4.0_f64, 9.0])?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// let x = {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.solve_read(
    ///             TensorRead::from_tensor(&a),
    ///             TensorRead::from_tensor(&b),
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// let x = x.into_typed::<f64>().expect("F64 inputs return F64 output");
    /// assert_eq!(x.host_data()?, &[2.0, 3.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// The CUDA provider does not inspect the cuSOLVER `getrf` status flag on
    /// the forward solve path, so it performs no per-call non-singularity check
    /// and issues no host round trip. An exactly singular input is left to the
    /// caller's verification, as in `torch.linalg.solve`. A CPU backend may
    /// still report its own exactly singular factor as `Error::Singular`.
    ///
    /// # Errors
    ///
    /// The default implementation returns `Error::Unsupported` because the
    /// backend does not accept tensor read targets. Implementations may return
    /// `Error::Validation` for incompatible shapes or dtypes,
    /// `Error::RuntimeState` for invalid placement, `Error::Extension` for a
    /// singular system, or a typed backend-source error.
    fn solve_read(
        &mut self,
        _a: TensorRead<'_>,
        _b: TensorRead<'_>,
    ) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "solve",
            "backend does not accept tensor reads at this execution boundary",
        ))
    }

    /// Solve into a caller-owned destination.
    ///
    /// The default preserves the ordinary read path and copies its result into
    /// `out`. Backends with a native destination path may override this method,
    /// but must validate the destination before the first write and preserve
    /// the same shape, dtype, placement, aliasing, and error contracts.
    ///
    /// The CUDA provider does not inspect the cuSOLVER `getrf` status flag on
    /// the forward solve path, so it performs no per-call non-singularity check
    /// and issues no host round trip. An exactly singular input is left to the
    /// caller's verification, as in `torch.linalg.solve`. A CPU backend may
    /// still report its own exactly singular factor as `Error::Singular`.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_tensor_core::ShapeMismatch` or
    /// `tenferro_tensor_core::ValidationError::DTypeMismatch` for incompatible
    /// destination metadata, `tenferro_tensor_core::ValidationError::InvalidArgument`
    /// for aliasing or placement violations, `Error::Unsupported` when the
    /// provider is unavailable, and `Error::Singular` for a singular system.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_tensor::{Tensor, TensorRead, TensorWrite};
    ///
    /// let a = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 4.0])?;
    /// let b = Tensor::from_vec_col_major(vec![2, 1], vec![4.0_f64, 8.0])?;
    /// let mut out = Tensor::from_vec_col_major(vec![2, 1], vec![0.0_f64; 2])?;
    /// let mut host = tenferro_cpu::CpuEngine::serial();
    /// {
    ///     with_cpu_engine(&mut host, |backend| {
    ///         backend.solve_read_into(
    ///             TensorRead::from_tensor(&a),
    ///             TensorRead::from_tensor(&b),
    ///             TensorWrite::from_tensor(&mut out),
    ///         )
    ///     })
    ///     .expect("CpuEngine must expose a CpuEngine")
    /// }?;
    /// assert_eq!(out.as_slice::<f64>()?, &[2.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn solve_read_into(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        solve_read_into_default(self, a, b, out)
    }

    /// Overwrite `out` with the complete-pivot solution of `a x = b` (`_into` form of
    /// [`LinalgBackend::full_piv_lu_solve`] with `transpose_a = false`).
    ///
    /// The default makes borrowed operands compact, solves into a fresh tensor and copies it into
    /// `out`. A backend may override it to write the solution straight into a compatible `out`.
    /// A rejected call or a singular system anywhere in the batch leaves `out` untouched.
    ///
    /// # Errors
    ///
    /// Returns the errors of `full_piv_lu_solve`, plus a validation error when `out` overlaps an
    /// operand or differs from `b` in shape, dtype or placement.
    #[doc(hidden)]
    fn full_piv_lu_solve_read_into(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        full_piv_lu_solve_read_into_default(self, a, b, out)
    }

    /// Overwrite `out` with the lower Cholesky factor of `input` (`_into` form of
    /// [`LinalgBackend::cholesky_read`]).
    ///
    /// The default computes the factor and copies it into `out`. A backend overrides it to write
    /// the factor straight into a compatible `out` without a fresh output tensor. The contents of
    /// `out` are unspecified when the call fails.
    ///
    /// # Errors
    ///
    /// Returns the errors of `cholesky_read`, plus a validation error when `out` overlaps `input`
    /// or differs from the factor in shape, dtype or placement.
    #[doc(hidden)]
    fn cholesky_read_into(
        &mut self,
        input: TensorRead<'_>,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        cholesky_read_into_default(self, input, out)
    }

    /// Overwrite `out` with the eigendecomposition of `input` (`_into` form of
    /// [`LinalgBackend::eigh_with_options_read`]).
    ///
    /// The default computes the decomposition and copies each output into its destination.
    ///
    /// # Errors
    ///
    /// Returns the errors of `eigh_with_options_read`, plus a validation error when a destination
    /// overlaps `input` or differs from its output in shape, dtype or placement.
    #[doc(hidden)]
    fn eigh_read_into(
        &mut self,
        input: TensorRead<'_>,
        options: EighOptions,
        out: Eigh<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        eigh_read_into_default(self, input, options, out)
    }

    /// Overwrite `out` with the Hermitian eigenvalues of `input` (`_into` form of
    /// [`LinalgBackend::eigh_values_with_driver_read`]).
    ///
    /// # Errors
    ///
    /// As [`LinalgBackend::eigh_read_into`].
    #[doc(hidden)]
    fn eigh_values_read_into(
        &mut self,
        input: TensorRead<'_>,
        driver: EighDriver,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        eigh_values_read_into_default(self, input, driver, out)
    }

    /// Overwrite `out` with the singular value decomposition of `input` (`_into` form of
    /// [`LinalgBackend::svd_with_options_read`]).
    ///
    /// # Errors
    ///
    /// As [`LinalgBackend::eigh_read_into`].
    #[doc(hidden)]
    fn svd_read_into(
        &mut self,
        input: TensorRead<'_>,
        options: SvdOptions,
        out: Svd<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        svd_read_into_default(self, input, options, out)
    }

    /// Overwrite `out` with the singular values of `input` (`_into` form of
    /// [`LinalgBackend::svd_values_with_driver_read`]).
    ///
    /// # Errors
    ///
    /// As [`LinalgBackend::eigh_read_into`].
    #[doc(hidden)]
    fn svd_values_read_into(
        &mut self,
        input: TensorRead<'_>,
        driver: SvdDriver,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        svd_values_read_into_default(self, input, driver, out)
    }

    /// Overwrite `out` with the QR decomposition of `input` (`_into` form of
    /// [`LinalgBackend::qr_with_options_read`]).
    ///
    /// # Errors
    ///
    /// As [`LinalgBackend::eigh_read_into`].
    #[doc(hidden)]
    fn qr_read_into(
        &mut self,
        input: TensorRead<'_>,
        options: QrOptions,
        out: Qr<TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        qr_read_into_default(self, input, options, out)
    }

    /// Overwrite `out` with the solution of a triangular system (`_into` form of
    /// [`LinalgBackend::triangular_solve_read`]).
    ///
    /// # Errors
    ///
    /// As [`LinalgBackend::eigh_read_into`].
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn triangular_solve_read_into(
        &mut self,
        a: TensorRead<'_>,
        b: TensorRead<'_>,
        left_side: bool,
        lower: bool,
        transpose_a: bool,
        unit_diagonal: bool,
        out: TensorWrite<'_>,
    ) -> tenferro_tensor::Result<()> {
        triangular_solve_read_into_default(
            self,
            a,
            b,
            left_side,
            lower,
            transpose_a,
            unit_diagonal,
            out,
        )
    }

    /// Overwrite `out` with the partial-pivot LU factorization `(P, L, U, parity)`
    /// of `input` (`_into` form of [`LinalgBackend::lu_read`]).
    ///
    /// Every destination descriptor is validated before any computation or first
    /// write. The default runs [`LinalgBackend::lu_read`] and copies the results
    /// into `out` on the same device; a backend overrides it to write directly
    /// into compact destinations.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_linalg::Lu;
    /// use tenferro_tensor::{Tensor, TensorRead, TensorWrite};
    ///
    /// let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
    /// let mut p = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut l = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut u = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut parity = Tensor::from_vec_col_major(vec![], vec![0.0_f64])?;
    /// let mut host = CpuEngine::serial();
    /// with_cpu_engine(&mut host, |backend| {
    ///     backend.lu_read_into(
    ///         TensorRead::from_tensor(&a),
    ///         Lu {
    ///             p: TensorWrite::from_tensor(&mut p),
    ///             l: TensorWrite::from_tensor(&mut l),
    ///             u: TensorWrite::from_tensor(&mut u),
    ///             parity: TensorWrite::from_tensor(&mut parity),
    ///         },
    ///     )
    /// })
    /// .expect("CpuEngine must expose a CpuEngine")?;
    /// assert_eq!(l.as_slice::<f64>()?[0], 1.0);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] (`RankMismatch`,
    /// `ShapeMismatch`, `DTypeMismatch`, or `InvalidArgument`) when `input` is
    /// not a matrix or any destination disagrees in shape, dtype, placement, or
    /// storage overlap; [`tenferro_tensor::Error::Extension`] for an unsupported
    /// input dtype; or a backend/provider error when factorization fails.
    fn lu_read_into(
        &mut self,
        input: TensorRead<'_>,
        out: Lu<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        lu_read_into_default(self, input, out)
    }

    /// Overwrite `out` with the complete-pivot LU factorization
    /// `(P, L, U, Q, parity)` of `input` (`_into` form of
    /// [`LinalgBackend::full_piv_lu_read`]).
    ///
    /// `parity` has the real scalar dtype corresponding to `input` (`F32` for
    /// `F32`/`C32`, `F64` for `F64`/`C64`). Every destination descriptor is
    /// validated before any computation or first write. The default computes via
    /// [`LinalgBackend::full_piv_lu_read`] and copies on the same device.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_linalg::FullPivLu;
    /// use tenferro_tensor::{Tensor, TensorRead, TensorWrite};
    ///
    /// let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 5.0])?;
    /// let mut p = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut l = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut u = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut q = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut parity = Tensor::from_vec_col_major(vec![], vec![0.0_f64])?;
    /// let mut host = CpuEngine::serial();
    /// with_cpu_engine(&mut host, |backend| {
    ///     backend.full_piv_lu_read_into(
    ///         TensorRead::from_tensor(&a),
    ///         FullPivLu {
    ///             p: TensorWrite::from_tensor(&mut p),
    ///             l: TensorWrite::from_tensor(&mut l),
    ///             u: TensorWrite::from_tensor(&mut u),
    ///             q: TensorWrite::from_tensor(&mut q),
    ///             parity: TensorWrite::from_tensor(&mut parity),
    ///         },
    ///     )
    /// })
    /// .expect("CpuEngine must expose a CpuEngine")?;
    /// assert_eq!(u.as_slice::<f64>()?[0], 5.0);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] (`RankMismatch`,
    /// `ShapeMismatch`, `DTypeMismatch`, or `InvalidArgument`) for invalid input
    /// or destination metadata or overlapping storage;
    /// [`tenferro_tensor::Error::Unsupported`] on backends without complete-pivot
    /// LU; [`tenferro_tensor::Error::Extension`] for an unsupported dtype; or a
    /// backend/provider error when factorization fails.
    fn full_piv_lu_read_into(
        &mut self,
        input: TensorRead<'_>,
        out: FullPivLu<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        full_piv_lu_read_into_default(self, input, out)
    }

    /// Overwrite `out` with the rank-truncated complete-pivot LU factorization
    /// `(P, L, U, Q, parity, rank)` of `input` (`_into` form of
    /// [`LinalgBackend::full_piv_lu_truncated_read`]).
    ///
    /// `L` has shape `[m, c, batch...]` and `U` has shape `[c, n, batch...]`
    /// where `c = min(m, n, max_rank)`. Unused columns of `L` and rows of `U`
    /// past each item's accepted `rank` are zero-filled. `parity` is real and
    /// `rank` is `I64`. Every destination descriptor is validated before any
    /// computation or first write.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_linalg::{FullPivLuTruncated, FullPivLuTruncation};
    /// use tenferro_tensor::{Tensor, TensorRead, TensorWrite};
    ///
    /// let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 2.0, 4.0])?;
    /// let mut p = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut l = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut u = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut q = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut parity = Tensor::from_vec_col_major(vec![], vec![0.0_f64])?;
    /// let mut rank = Tensor::from_vec_col_major(vec![], vec![0_i64])?;
    /// let mut host = CpuEngine::serial();
    /// with_cpu_engine(&mut host, |backend| {
    ///     backend.full_piv_lu_truncated_read_into(
    ///         TensorRead::from_tensor(&a),
    ///         FullPivLuTruncation::default().rel_tol(1.0e-10),
    ///         FullPivLuTruncated {
    ///             p: TensorWrite::from_tensor(&mut p),
    ///             l: TensorWrite::from_tensor(&mut l),
    ///             u: TensorWrite::from_tensor(&mut u),
    ///             q: TensorWrite::from_tensor(&mut q),
    ///             parity: TensorWrite::from_tensor(&mut parity),
    ///             rank: TensorWrite::from_tensor(&mut rank),
    ///         },
    ///     )
    /// })
    /// .expect("CpuEngine must expose a CpuEngine")?;
    /// assert_eq!(rank.as_slice::<i64>()?, &[1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] (`InvalidArgument`,
    /// `RankMismatch`, `ShapeMismatch`, or `DTypeMismatch`) for negative or
    /// non-finite tolerances, invalid input or destination metadata, or
    /// overlapping storage; [`tenferro_tensor::Error::Unsupported`] on backends
    /// without truncated complete-pivot LU; [`tenferro_tensor::Error::Extension`]
    /// for an unsupported dtype; or a backend/provider error when factorization
    /// fails.
    fn full_piv_lu_truncated_read_into(
        &mut self,
        input: TensorRead<'_>,
        truncation: crate::FullPivLuTruncation,
        out: FullPivLuTruncated<TensorWrite<'_>, TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        full_piv_lu_truncated_read_into_default(self, input, truncation, out)
    }

    /// Overwrite `out` with the column-pivoted rank-revealing QR factorization
    /// `(Q, R, column_permutation, rank)` of `input` (`_into` form of
    /// [`LinalgBackend::rank_revealing_qr_read`]).
    ///
    /// `column_permutation` and `rank` are `I64`. Every destination descriptor
    /// and option threshold is validated before any computation or first write.
    /// The default runs [`LinalgBackend::rank_revealing_qr_read`] and copies on
    /// the same device.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::{with_cpu_engine, CpuEngine};
    /// use tenferro_linalg::provider::LinalgBackend;
    /// use tenferro_linalg::{RankRevealingQrOptions, RankRevealingQrResult};
    /// use tenferro_tensor::{Tensor, TensorRead, TensorWrite};
    ///
    /// let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0])?;
    /// let mut q = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut r = Tensor::from_vec_col_major(vec![2, 2], vec![0.0_f64; 4])?;
    /// let mut perm = Tensor::from_vec_col_major(vec![2], vec![0_i64; 2])?;
    /// let mut rank = Tensor::from_vec_col_major(vec![], vec![0_i64])?;
    /// let mut host = CpuEngine::serial();
    /// with_cpu_engine(&mut host, |backend| {
    ///     backend.rank_revealing_qr_read_into(
    ///         TensorRead::from_tensor(&a),
    ///         RankRevealingQrOptions::default().rtol(1.0e-10),
    ///         RankRevealingQrResult {
    ///             q: TensorWrite::from_tensor(&mut q),
    ///             r: TensorWrite::from_tensor(&mut r),
    ///             column_permutation: TensorWrite::from_tensor(&mut perm),
    ///             rank: TensorWrite::from_tensor(&mut rank),
    ///         },
    ///     )
    /// })
    /// .expect("CpuEngine must expose a CpuEngine")?;
    /// assert_eq!(rank.as_slice::<i64>()?, &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::Validation`] (`InvalidArgument`,
    /// `RankMismatch`, `ShapeMismatch`, or `DTypeMismatch`) for negative or
    /// non-finite tolerances, invalid input or destination metadata, or
    /// overlapping storage; [`tenferro_tensor::Error::Extension`] for non-finite
    /// input values or an unsupported dtype; [`tenferro_tensor::Error::Unsupported`]
    /// on unsupported backends; or a backend/provider error when factorization
    /// fails.
    fn rank_revealing_qr_read_into(
        &mut self,
        input: TensorRead<'_>,
        options: RankRevealingQrOptions,
        out: RankRevealingQrResult<TensorWrite<'_>, TensorWrite<'_>>,
    ) -> tenferro_tensor::Result<()> {
        rank_revealing_qr_read_into_default(self, input, options, out)
    }

    #[doc(hidden)]
    fn lu_solve_prepared(
        &mut self,
        _a: &Tensor,
        _packed_lu: &Tensor,
        _pivots: &Tensor,
        _b: &Tensor,
        _transpose_a: bool,
        _conjugate_a: bool,
    ) -> tenferro_tensor::Result<Tensor> {
        Err(tenferro_tensor::Error::unsupported(
            "lu_solve_prepared",
            format!(
                "backend {} does not implement internal prepared LU solve",
                std::any::type_name::<Self>()
            ),
        ))
    }

    /// Factor `a` and solve `a x = b`, returning `(x, packed_lu, pivots)`.
    ///
    /// This is the fused primal of `lu_factor` followed by
    /// `lu_solve_prepared`. The default composes those two hooks; a backend
    /// overrides it to run both steps in one batched kernel without the
    /// intermediate parity output.
    ///
    /// # Errors
    ///
    /// Returns the errors of `lu_factor` and `lu_solve_prepared`, including
    /// `Error::Extension` for an exactly singular `a` with a nonempty `b`.
    #[doc(hidden)]
    fn lu_factor_solve(
        &mut self,
        a: &Tensor,
        b: &Tensor,
    ) -> tenferro_tensor::Result<LuFactorSolve<Tensor>> {
        let LuFactor {
            packed_lu, pivots, ..
        } = self.lu_factor(a)?;
        let x = self.lu_solve_prepared(a, &packed_lu, &pivots, b, false, false)?;
        Ok(LuFactorSolve {
            x,
            packed_lu,
            pivots,
        })
    }
}

/// Copy freshly computed results into caller destinations, the default of every `*_read_into`.
///
/// Every destination is checked against its result (shape, dtype, placement), for writability and
/// against the inputs (storage overlap) before the first copy, so a rejected call leaves all of
/// them untouched.
pub(crate) fn copy_results_into<B: LinalgBackend + ?Sized, const N: usize>(
    backend: &mut B,
    op: &'static str,
    inputs: &[TensorRead<'_>],
    results: [(&Tensor, TensorWrite<'_>); N],
) -> tenferro_tensor::Result<()> {
    for (result, out) in &results {
        validate_result_destination(op, result, out, inputs)?;
    }
    for (result, out) in results {
        backend.copy_read_into(TensorRead::from_tensor(result), out)?;
    }
    Ok(())
}

/// Checks one result-shaped destination (shape, dtype, placement, writability and storage overlap
/// with the read inputs) before any result is copied into any destination.
pub(crate) fn validate_result_destination(
    op: &'static str,
    result: &Tensor,
    out: &TensorWrite<'_>,
    inputs: &[TensorRead<'_>],
) -> tenferro_tensor::Result<()> {
    if result.shape() != out.shape() {
        return Err(tenferro_tensor::Error::shape_mismatch(
            op,
            result.shape().to_vec(),
            out.shape().to_vec(),
        ));
    }
    if result.dtype() != out.dtype() {
        return Err(tenferro_tensor::Error::dtype_mismatch(
            op,
            result.dtype(),
            out.dtype(),
        ));
    }
    if result.placement() != out.as_read().placement() {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "out",
            format!(
                "destination placement {:?} does not match result placement {:?}",
                out.as_read().placement(),
                result.placement()
            ),
        ));
    }
    out.ensure_writable(op)?;
    tenferro_tensor::backend::validate_read_into_destination(op, inputs, out)
}

pub(crate) fn cholesky_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    let factor = backend.cholesky_read(input.clone())?;
    copy_results_into(backend, "cholesky_read_into", &[input], [(&factor, out)])
}

pub(crate) fn eigh_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    options: EighOptions,
    out: Eigh<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    let r = backend.eigh_with_options_read(input.clone(), options)?;
    copy_results_into(
        backend,
        "eigh_read_into",
        &[input],
        [(&r.values, out.values), (&r.vectors, out.vectors)],
    )
}

pub(crate) fn eigh_values_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    driver: EighDriver,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    let values = backend.eigh_values_with_driver_read(input.clone(), driver)?;
    copy_results_into(backend, "eigh_values_read_into", &[input], [(&values, out)])
}

pub(crate) fn svd_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    options: SvdOptions,
    out: Svd<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    let r = match options.shape {
        crate::SvdShape::Thin if options == SvdOptions::default() => {
            backend.svd_read(input.clone())?
        }
        crate::SvdShape::Thin => backend.svd_with_options_read(input.clone(), options)?,
        crate::SvdShape::Full => backend.svd_full_read(input.clone())?,
    };
    copy_results_into(
        backend,
        "svd_read_into",
        &[input],
        [(&r.u, out.u), (&r.s, out.s), (&r.vh, out.vh)],
    )
}

pub(crate) fn svd_values_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    driver: SvdDriver,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    let values = backend.svd_values_with_driver_read(input.clone(), driver)?;
    copy_results_into(backend, "svd_values_read_into", &[input], [(&values, out)])
}

pub(crate) fn qr_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    options: QrOptions,
    out: Qr<TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    let r = backend.qr_with_options_read(input.clone(), options)?;
    copy_results_into(
        backend,
        "qr_read_into",
        &[input],
        [(&r.q, out.q), (&r.r, out.r)],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn triangular_solve_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    let x = backend.triangular_solve_read(
        a.clone(),
        b.clone(),
        left_side,
        lower,
        transpose_a,
        unit_diagonal,
    )?;
    copy_results_into(backend, "triangular_solve_read_into", &[a, b], [(&x, out)])
}

/// Real counterpart dtype of a supported floating or complex linalg dtype.
fn linalg_real_dtype(
    op: &'static str,
    dtype: tenferro_tensor::DType,
) -> tenferro_tensor::Result<tenferro_tensor::DType> {
    use tenferro_tensor::DType;
    match dtype {
        DType::F32 | DType::C32 => Ok(DType::F32),
        DType::F64 | DType::C64 => Ok(DType::F64),
        other => Err(unsupported_dtype(op, other)),
    }
}

/// Preflight every destination's shape, dtype, placement, input overlap and
/// pairwise destination overlap before any computation or first write.
fn preflight_destinations(
    op: &'static str,
    input: &TensorRead<'_>,
    specs: &[(&[usize], tenferro_tensor::DType, &TensorWrite<'_>)],
) -> tenferro_tensor::Result<()> {
    let input_placement = input.placement();
    for &(expected_shape, expected_dtype, out) in specs {
        if out.shape() != expected_shape {
            return Err(tenferro_tensor::Error::shape_mismatch(
                op,
                expected_shape.to_vec(),
                out.shape().to_vec(),
            ));
        }
        if out.dtype() != expected_dtype {
            return Err(tenferro_tensor::Error::dtype_mismatch(
                op,
                expected_dtype,
                out.dtype(),
            ));
        }
        if out.as_read().placement() != input_placement {
            return Err(tenferro_tensor::Error::invalid_argument(
                op,
                "out",
                format!(
                    "destination placement {:?} does not match input placement {:?}",
                    out.as_read().placement(),
                    input_placement
                ),
            ));
        }
        tenferro_tensor::backend::validate_read_into_destination(
            op,
            std::slice::from_ref(input),
            out,
        )?;
    }
    for i in 0..specs.len() {
        let lhs = specs[i].2.as_read();
        for spec in &specs[(i + 1)..] {
            tenferro_tensor::backend::validate_read_into_destination(
                op,
                std::slice::from_ref(&lhs),
                spec.2,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn preflight_lu_read_into(
    input: &TensorRead<'_>,
    out: &Lu<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "lu_read_into";
    let dtype = input.dtype();
    let _ = linalg_real_dtype(OP, dtype)?;
    let (m, n, batch) = matrix_core_and_batch(input.shape(), OP)?;
    let k = m.min(n);
    let p_shape = matrix_with_batch_shape(m, m, batch);
    let l_shape = matrix_with_batch_shape(m, k, batch);
    let u_shape = matrix_with_batch_shape(k, n, batch);
    preflight_destinations(
        OP,
        input,
        &[
            (&p_shape, dtype, &out.p),
            (&l_shape, dtype, &out.l),
            (&u_shape, dtype, &out.u),
            (batch, dtype, &out.parity),
        ],
    )
}

pub(crate) fn preflight_full_piv_lu_read_into(
    input: &TensorRead<'_>,
    out: &FullPivLu<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "full_piv_lu_read_into";
    let dtype = input.dtype();
    let real_dtype = linalg_real_dtype(OP, dtype)?;
    let (m, n, batch) = matrix_core_and_batch(input.shape(), OP)?;
    let k = m.min(n);
    let p_shape = matrix_with_batch_shape(m, m, batch);
    let l_shape = matrix_with_batch_shape(m, k, batch);
    let u_shape = matrix_with_batch_shape(k, n, batch);
    let q_shape = matrix_with_batch_shape(n, n, batch);
    preflight_destinations(
        OP,
        input,
        &[
            (&p_shape, dtype, &out.p),
            (&l_shape, dtype, &out.l),
            (&u_shape, dtype, &out.u),
            (&q_shape, dtype, &out.q),
            (batch, real_dtype, &out.parity),
        ],
    )
}

pub(crate) fn preflight_full_piv_lu_truncated_read_into(
    input: &TensorRead<'_>,
    truncation: crate::FullPivLuTruncation,
    out: &FullPivLuTruncated<TensorWrite<'_>, TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "full_piv_lu_truncated_read_into";
    crate::full_piv_lu::validate_full_piv_lu_truncation(OP, truncation)?;
    let dtype = input.dtype();
    let real_dtype = linalg_real_dtype(OP, dtype)?;
    let (m, n, batch) = matrix_core_and_batch(input.shape(), OP)?;
    let cap = truncation.to_provider().capacity(m, n);
    let p_shape = matrix_with_batch_shape(m, m, batch);
    let l_shape = matrix_with_batch_shape(m, cap, batch);
    let u_shape = matrix_with_batch_shape(cap, n, batch);
    let q_shape = matrix_with_batch_shape(n, n, batch);
    preflight_destinations(
        OP,
        input,
        &[
            (&p_shape, dtype, &out.p),
            (&l_shape, dtype, &out.l),
            (&u_shape, dtype, &out.u),
            (&q_shape, dtype, &out.q),
            (batch, real_dtype, &out.parity),
            (batch, tenferro_tensor::DType::I64, &out.rank),
        ],
    )
}

pub(crate) fn preflight_rank_revealing_qr_read_into(
    input: &TensorRead<'_>,
    options: RankRevealingQrOptions,
    out: &RankRevealingQrResult<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    const OP: &str = "rank_revealing_qr_read_into";
    crate::rank_revealing_qr::validate_rank_revealing_qr_options(OP, options)?;
    let dtype = input.dtype();
    let _ = linalg_real_dtype(OP, dtype)?;
    let (m, n, batch) = matrix_core_and_batch(input.shape(), OP)?;
    let k = m.min(n);
    let q_shape = matrix_with_batch_shape(m, k, batch);
    let r_shape = matrix_with_batch_shape(k, n, batch);
    let perm_shape = vector_with_batch_shape(n, batch);
    preflight_destinations(
        OP,
        input,
        &[
            (&q_shape, dtype, &out.q),
            (&r_shape, dtype, &out.r),
            (
                &perm_shape,
                tenferro_tensor::DType::I64,
                &out.column_permutation,
            ),
            (batch, tenferro_tensor::DType::I64, &out.rank),
        ],
    )
}

pub(crate) fn lu_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    out: Lu<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    preflight_lu_read_into(&input, &out)?;
    let r = backend.lu_read(input.clone())?;
    copy_results_into(
        backend,
        "lu_read_into",
        &[input],
        [
            (&r.p, out.p),
            (&r.l, out.l),
            (&r.u, out.u),
            (&r.parity, out.parity),
        ],
    )
}

pub(crate) fn full_piv_lu_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    out: FullPivLu<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    preflight_full_piv_lu_read_into(&input, &out)?;
    let r = backend.full_piv_lu_read(input.clone())?;
    copy_results_into(
        backend,
        "full_piv_lu_read_into",
        &[input],
        [
            (&r.p, out.p),
            (&r.l, out.l),
            (&r.u, out.u),
            (&r.q, out.q),
            (&r.parity, out.parity),
        ],
    )
}

pub(crate) fn full_piv_lu_truncated_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    truncation: crate::FullPivLuTruncation,
    out: FullPivLuTruncated<TensorWrite<'_>, TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    preflight_full_piv_lu_truncated_read_into(&input, truncation, &out)?;
    let r = backend.full_piv_lu_truncated_read(input.clone(), truncation)?;
    copy_results_into(
        backend,
        "full_piv_lu_truncated_read_into",
        &[input],
        [
            (&r.p, out.p),
            (&r.l, out.l),
            (&r.u, out.u),
            (&r.q, out.q),
            (&r.parity, out.parity),
            (&r.rank, out.rank),
        ],
    )
}

pub(crate) fn rank_revealing_qr_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    input: TensorRead<'_>,
    options: RankRevealingQrOptions,
    out: RankRevealingQrResult<TensorWrite<'_>, TensorWrite<'_>>,
) -> tenferro_tensor::Result<()> {
    preflight_rank_revealing_qr_read_into(&input, options, &out)?;
    let r = backend.rank_revealing_qr_read(input.clone(), options)?;
    copy_results_into(
        backend,
        "rank_revealing_qr_read_into",
        &[input],
        [
            (&r.q, out.q),
            (&r.r, out.r),
            (&r.column_permutation, out.column_permutation),
            (&r.rank, out.rank),
        ],
    )
}

pub(crate) fn solve_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    validate_solve_read_into("solve_read_into", &a, &b, &out)?;
    let result = backend.solve_read(a, b)?;
    backend.copy_read_into(TensorRead::from_tensor(&result), out)
}

/// Complete-pivot solve of borrowed operands: a borrowed view is made compact first, an owned
/// tensor is read in place.
pub(crate) fn full_piv_lu_solve_gathered<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    a: TensorRead<'_>,
    b: TensorRead<'_>,
) -> tenferro_tensor::Result<Tensor> {
    // Every surface goes through the backend solve, which rejects a rank-deficient
    // system (a pivot at or below `eps * max|pivot|`).
    let a_owned;
    let a = match a.as_tensor() {
        Some(a) => a,
        None => {
            let shape = a.shape().to_vec();
            a_owned = backend.reshape_read(a, &shape)?;
            &a_owned
        }
    };
    let b_owned;
    let b = match b.as_tensor() {
        Some(b) => b,
        None => {
            let shape = b.shape().to_vec();
            b_owned = backend.reshape_read(b, &shape)?;
            &b_owned
        }
    };
    backend.full_piv_lu_solve(a, b, false)
}

pub(crate) fn full_piv_lu_solve_read_into_default<B: LinalgBackend + ?Sized>(
    backend: &mut B,
    a: TensorRead<'_>,
    b: TensorRead<'_>,
    out: TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    validate_solve_read_into("full_piv_lu_solve_read_into", &a, &b, &out)?;
    let result = full_piv_lu_solve_gathered(backend, a, b)?;
    backend.copy_read_into(TensorRead::from_tensor(&result), out)
}

/// Checks a solve destination against the right-hand side (shape, dtype, placement), for
/// writability and against both operands (storage overlap), before anything is computed or
/// written.
pub(crate) fn validate_solve_read_into(
    op: &'static str,
    a: &TensorRead<'_>,
    b: &TensorRead<'_>,
    out: &TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    if b.shape() != out.shape() {
        return Err(tenferro_tensor::Error::shape_mismatch(
            op,
            b.shape().to_vec(),
            out.shape().to_vec(),
        ));
    }
    if b.dtype() != out.dtype() {
        return Err(tenferro_tensor::Error::dtype_mismatch(
            op,
            b.dtype(),
            out.dtype(),
        ));
    }
    if b.placement() != out.as_read().placement() {
        return Err(tenferro_tensor::Error::invalid_argument(
            op,
            "out",
            format!(
                "destination placement {:?} does not match rhs placement {:?}",
                out.as_read().placement(),
                b.placement()
            ),
        ));
    }
    out.ensure_writable(op)?;
    let inputs = [a.clone(), b.clone()];
    tenferro_tensor::backend::validate_read_into_destination(op, &inputs, out)
}

/// Run a concrete linalg body against the built-in linalg execution sessions
/// (CPU/CUDA) carried by `session`, returning a typed capability error when
/// the session does not expose a linalg execution capability.
///
/// This is the built-in dispatch shared by the concrete linalg surface;
/// callers never downcast themselves (issue #1680 Phase 3). Third-party
/// [`LinalgBackend`] implementations remain supported through the SPI trait,
/// but the concrete op path is built-in-session only. The composite bodies
/// run on the borrowed `&mut dyn LinalgBackend` exactly as before.
pub(crate) fn with_linalg_backend<X>(
    session: &mut dyn Engine,
    op: &'static str,
    f: impl FnOnce(&mut dyn LinalgBackend) -> tenferro_tensor::Result<X>,
) -> tenferro_tensor::Result<X> {
    // The capability branches are mutually exclusive, so `f` runs exactly
    // once. Probe the marker first, then re-extract the same exec session and
    // run the composite body on it (FnOnce cannot be captured by several
    // branch closures).
    if with_cpu_engine(session, |_| ()).is_some() {
        return with_cpu_engine(session, |exec| f(exec as &mut dyn LinalgBackend))
            .expect("marker probe matched a CPU execution session");
    }
    #[cfg(feature = "cuda")]
    if with_cuda_engine(session, |_| ()).is_some() {
        return with_cuda_engine(session, |exec| f(exec as &mut dyn LinalgBackend))
            .expect("marker probe matched a CUDA execution session");
    }
    Err(tenferro_tensor::Error::unsupported(
        op,
        "selected backend session does not expose a linalg execution capability",
    ))
}
