use std::fmt;
use std::ops::Range;

use tenferro_tensor::{Engine, Tensor};

use crate::provider::{with_linalg_backend, CompactQrResult};
use crate::QrOptions;

/// Opaque compact Householder QR state.
///
/// The packed reflector tensors remain private so callers cannot accidentally
/// treat provider state as ordinary tensor values.
///
/// # Examples
///
/// ```rust
/// use tenferro_cpu::CpuEngine;
/// use tenferro_linalg::{LinalgOps, QrOptions};
/// use tenferro_tensor::Tensor;
///
/// let a = Tensor::from_vec_col_major(
///     vec![3, 2],
///     vec![1.0_f64, 0.0, 1.0, 0.0, 1.0, 1.0],
/// )?;
/// let mut host = tenferro_cpu::CpuEngine::serial();
/// let qr = a.householder_qr(&mut host)?;
/// let r = qr.r(QrOptions::default(), &mut host)?;
/// assert_eq!(r.shape(), &[2, 2]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Clone)]
pub struct HouseholderQr<T> {
    pub(crate) packed: T,
    pub(crate) coeff: T,
}

impl<T> fmt::Debug for HouseholderQr<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HouseholderQr")
            .finish_non_exhaustive()
    }
}

impl HouseholderQr<Tensor> {
    pub(crate) fn from_backend(state: CompactQrResult) -> Self {
        Self {
            packed: state.packed,
            coeff: state.coeff,
        }
    }

    /// Construct compact state for the product of compatible factors `Q * R`.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_tensor::Error::Validation` for incompatible rank,
    /// shape, dtype, placement, or a non-trapezoidal R factor;
    /// `tenferro_tensor::Error::Unsupported` when the provider lacks compact
    /// QR; or `tenferro_tensor::Error::BackendSource` for provider failures.
    pub fn from_factors(
        q: &Tensor,
        r: &Tensor,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Self> {
        with_linalg_backend(session, "householder_qr_from_factors", |backend| {
            backend
                .householder_qr_from_factors(q, r)
                .map(Self::from_backend)
        })
    }

    /// Append a column block without refactorizing existing columns.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_tensor::Error::Validation` for incompatible shape,
    /// dtype, placement, or malformed state; `tenferro_tensor::Error::Unsupported`
    /// when append is unavailable; or `tenferro_tensor::Error::BackendSource`
    /// for reflector or factorization failures.
    pub fn append_columns(
        &self,
        block: &Tensor,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Self> {
        with_linalg_backend(session, "householder_qr_append", |backend| {
            backend
                .householder_qr_append(&self.packed, &self.coeff, block)
                .map(Self::from_backend)
        })
    }

    /// Extract the thin upper-trapezoidal factor.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_tensor::Error::Validation` for malformed state,
    /// `tenferro_tensor::Error::Unsupported` for an unavailable provider path,
    /// or `tenferro_tensor::Error::BackendSource` for extraction failures.
    pub fn r(
        &self,
        options: QrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "householder_qr_r", |backend| {
            backend.householder_qr_r(&self.packed, &self.coeff, options)
        })
    }

    /// Materialize a contiguous range of Q columns, up to the full-Q width.
    ///
    /// For an `m x n` input with `k = min(m, n)`, columns `0..k` are the thin-Q
    /// factor and columns `k..m` span the orthogonal complement of the input's
    /// column space — the cheaper route to a nullspace basis than a full SVD.
    /// `QrOptions::gauge` is defined by R's diagonal, so `PositiveDiagonal`
    /// fixes the first `k` columns only; a complement column has no diagonal to
    /// fix and is returned as the reflector product produced it.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_tensor::Error::Validation` when the range is outside
    /// the full-Q width `0..m` or state metadata is malformed,
    /// `tenferro_tensor::Error::Unsupported` for an unavailable provider path,
    /// or `tenferro_tensor::Error::BackendSource` for execution failures.
    pub fn q_columns(
        &self,
        columns: Range<usize>,
        options: QrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "householder_qr_q_columns", |backend| {
            backend.householder_qr_q_columns(&self.packed, &self.coeff, columns, options)
        })
    }

    /// Multiply the thin orthogonal factor by a block: `Q * B`.
    ///
    /// `Q` is the first `min(m, n)` columns of the factor, taken under `options.gauge`, so
    /// `apply_q_left(&r(options), options)` rebuilds the factored matrix. The stored reflectors act
    /// on `block` directly, and `Q` is never materialized.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_linalg::{LinalgOps, QrOptions};
    /// use tenferro_tensor::Tensor;
    ///
    /// let a = Tensor::from_vec_col_major(
    ///     vec![3, 2],
    ///     vec![1.0_f64, 0.0, 1.0, 0.0, 1.0, 1.0],
    /// )?;
    /// let mut host = CpuEngine::serial();
    /// let state = a.householder_qr(&mut host)?;
    /// let r = state.r(QrOptions::default(), &mut host)?;
    /// let rebuilt = state.apply_q_left(&r, QrOptions::default(), &mut host)?;
    /// assert_eq!(rebuilt.shape(), &[3, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `tenferro_tensor::Error::Validation` when `block` does not have `min(m, n)` rows,
    /// is not rank two, or does not share the state's dtype, and for a malformed state;
    /// `tenferro_tensor::Error::Unsupported` when the provider lacks the operation (every provider
    /// except the CPU one today); or `tenferro_tensor::Error::BackendSource` for provider failures.
    pub fn apply_q_left(
        &self,
        block: &Tensor,
        options: QrOptions,
        session: &mut dyn Engine,
    ) -> tenferro_tensor::Result<Tensor> {
        with_linalg_backend(session, "householder_qr_apply_q_left", |backend| {
            backend.householder_qr_apply_q_left(&self.packed, &self.coeff, block, options)
        })
    }
}

#[cfg(feature = "autodiff")]
impl HouseholderQr<tenferro_ad::EagerTensor> {
    pub(crate) fn from_eager_outputs(
        packed: tenferro_ad::EagerTensor,
        coeff: tenferro_ad::EagerTensor,
    ) -> Self {
        Self { packed, coeff }
    }

    /// Construct compact state from compatible eager factors.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, EagerTensor, Tensor};
    /// use tenferro_linalg::HouseholderQr;
    /// let ctx = EagerRuntime::new()?;
    /// let state = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let q = s.constant_from(Tensor::from_vec_col_major([1, 1], vec![1.0_f64])?)?;
    ///     let r = s.constant_from(Tensor::from_vec_col_major([1, 1], vec![2.0_f64])?)?;
    ///     HouseholderQr::<EagerTensor>::from_factors(&q, &r, s)
    /// })?;
    /// assert!(format!("{state:?}").starts_with("HouseholderQr"));
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns `tenferro_ad::Error::Validation` for known invalid metadata,
    /// `tenferro_ad::Error::Extension` for unsupported or provider failures,
    /// or `tenferro_ad::Error::RuntimeState` when eager execution is unavailable.
    pub fn from_factors(
        q: &tenferro_ad::EagerTensor,
        r: &tenferro_ad::EagerTensor,
        session: &mut tenferro_ad::EagerSession<'_>,
    ) -> tenferro_ad::Result<Self> {
        eager_state(crate::extension::eager::apply_linalg_eager_in_session(
            session,
            crate::extension::LinalgOp::HouseholderQrFromFactors,
            &[q, r],
        )?)
    }

    /// Append an eager column block functionally.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_linalg::EagerLinalgOps;
    /// let ctx = EagerRuntime::new()?;
    /// let state = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let a = s.constant_from(Tensor::from_vec_col_major([2, 1], vec![1.0_f64, 0.0])?)?;
    ///     let b = s.constant_from(Tensor::from_vec_col_major([2, 1], vec![0.0_f64, 1.0])?)?;
    ///     s.householder_qr(&a)?.append_columns(&b, s)
    /// })?;
    /// assert!(format!("{state:?}").starts_with("HouseholderQr"));
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns `tenferro_ad::Error::Validation` for known invalid metadata,
    /// `tenferro_ad::Error::Extension` for unsupported or provider failures,
    /// or `tenferro_ad::Error::RuntimeState` when eager execution is unavailable.
    pub fn append_columns(
        &self,
        block: &tenferro_ad::EagerTensor,
        session: &mut tenferro_ad::EagerSession<'_>,
    ) -> tenferro_ad::Result<Self> {
        eager_state(crate::extension::eager::apply_linalg_eager_in_session(
            session,
            crate::extension::LinalgOp::HouseholderQrAppend,
            &[&self.packed, &self.coeff, block],
        )?)
    }

    /// Extract eager R.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_linalg::{EagerLinalgOps, QrOptions};
    /// let ctx = EagerRuntime::new()?;
    /// let r = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let a = s.constant_from(Tensor::from_vec_col_major([2, 1], vec![1.0_f64, 2.0])?)?;
    ///     s.householder_qr(&a)?.r(QrOptions::default(), s)
    /// })?;
    /// assert_eq!(r.shape(), &[1, 1]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns `tenferro_ad::Error::Validation` for known invalid metadata,
    /// `tenferro_ad::Error::Extension` for unsupported or provider failures,
    /// or `tenferro_ad::Error::RuntimeState` when eager execution is unavailable.
    pub fn r(
        &self,
        options: QrOptions,
        session: &mut tenferro_ad::EagerSession<'_>,
    ) -> tenferro_ad::Result<tenferro_ad::EagerTensor> {
        eager_one(
            crate::extension::eager::apply_linalg_eager_in_session(
                session,
                crate::extension::LinalgOp::HouseholderQrR {
                    gauge: options.gauge,
                },
                &[&self.packed, &self.coeff],
            )?,
            "householder_qr_r",
        )
    }

    /// Materialize eager Q columns, up to the full-Q width.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// use tenferro_linalg::{EagerLinalgOps, QrOptions};
    /// let ctx = EagerRuntime::new()?;
    /// let q = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let a = s.constant_from(Tensor::from_vec_col_major([2, 1], vec![1.0_f64, 2.0])?)?;
    ///     s.householder_qr(&a)?.q_columns(0..1, QrOptions::default(), s)
    /// })?;
    /// assert_eq!(q.shape(), &[2, 1]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    /// Columns `0..k` are the thin-Q factor; columns `k..m` span the orthogonal
    /// complement of the input's column space. `PositiveDiagonal` fixes only
    /// the first `k` columns, because the gauge comes from R's diagonal.
    /// Differentiating through a range that reaches past `k` is unsupported and
    /// surfaces a typed AD error rather than a silently wrong derivative.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_ad::Error::Validation` for known invalid metadata,
    /// `tenferro_ad::Error::Extension` for unsupported or provider failures,
    /// or `tenferro_ad::Error::RuntimeState` when eager execution is unavailable.
    pub fn q_columns(
        &self,
        columns: Range<usize>,
        options: QrOptions,
        session: &mut tenferro_ad::EagerSession<'_>,
    ) -> tenferro_ad::Result<tenferro_ad::EagerTensor> {
        eager_one(
            crate::extension::eager::apply_linalg_eager_in_session(
                session,
                crate::extension::LinalgOp::HouseholderQrQColumns {
                    start: columns.start,
                    end: columns.end,
                    gauge: options.gauge,
                },
                &[&self.packed, &self.coeff],
            )?,
            "householder_qr_q_columns",
        )
    }
}

#[cfg(feature = "autodiff")]
pub(crate) fn eager_state(
    outputs: Vec<tenferro_ad::EagerTensor>,
) -> tenferro_ad::Result<HouseholderQr<tenferro_ad::EagerTensor>> {
    let mut outputs = outputs.into_iter();
    match (outputs.next(), outputs.next(), outputs.next()) {
        (Some(packed), Some(coeff), None) => Ok(HouseholderQr::from_eager_outputs(packed, coeff)),
        _ => Err(tenferro_ad::Error::Internal(
            "compact Householder QR returned an unexpected output count".into(),
        )),
    }
}

#[cfg(feature = "autodiff")]
fn eager_one(
    outputs: Vec<tenferro_ad::EagerTensor>,
    op: &'static str,
) -> tenferro_ad::Result<tenferro_ad::EagerTensor> {
    let mut outputs = outputs.into_iter();
    match (outputs.next(), outputs.next()) {
        (Some(output), None) => Ok(output),
        _ => Err(tenferro_ad::Error::Internal(format!(
            "{op} returned an unexpected output count"
        ))),
    }
}

impl HouseholderQr<tenferro_runtime::TracedTensor> {
    pub(crate) fn from_traced_outputs(
        packed: tenferro_runtime::TracedTensor,
        coeff: tenferro_runtime::TracedTensor,
    ) -> Self {
        Self { packed, coeff }
    }

    /// Construct compact state from compatible traced factors.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_runtime::Error::Validation` for known invalid metadata
    /// or `tenferro_runtime::Error::Extension` for unsupported operation state.
    ///
    /// # Deferred errors
    ///
    /// Symbolic shape constraints and backend provider failures may be reported
    /// during compile or execution.
    pub fn from_factors(
        q: &tenferro_runtime::TracedTensor,
        r: &tenferro_runtime::TracedTensor,
    ) -> tenferro_runtime::Result<Self> {
        crate::validation::ensure_float_or_complex("householder_qr_from_factors", q.dtype())?;
        crate::validation::ensure_float_or_complex("householder_qr_from_factors", r.dtype())?;
        traced_state(
            crate::extension::LinalgOp::HouseholderQrFromFactors,
            &[q, r],
        )
    }

    /// Append a traced column block functionally.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_runtime::Error::Validation` for known invalid metadata
    /// or `tenferro_runtime::Error::Extension` for unsupported operation state.
    ///
    /// # Deferred errors
    ///
    /// Symbolic shape constraints and backend provider failures may be reported
    /// during compile or execution.
    pub fn append_columns(
        &self,
        block: &tenferro_runtime::TracedTensor,
    ) -> tenferro_runtime::Result<Self> {
        crate::validation::ensure_float_or_complex("householder_qr_append", block.dtype())?;
        traced_state(
            crate::extension::LinalgOp::HouseholderQrAppend,
            &[&self.packed, &self.coeff, block],
        )
    }

    /// Extract traced R.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_runtime::Error::Validation` for known invalid metadata
    /// or `tenferro_runtime::Error::Extension` for unsupported operation state.
    ///
    /// # Deferred errors
    ///
    /// Symbolic shape constraints and backend provider failures may be reported
    /// during compile or execution.
    pub fn r(
        &self,
        options: QrOptions,
    ) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> {
        traced_one(
            crate::extension::LinalgOp::HouseholderQrR {
                gauge: options.gauge,
            },
            &[&self.packed, &self.coeff],
            "householder_qr_r",
        )
    }

    /// Materialize traced Q columns, up to the full-Q width.
    ///
    /// Columns `0..k` are the thin-Q factor; columns `k..m` span the orthogonal
    /// complement of the input's column space. `PositiveDiagonal` fixes only
    /// the first `k` columns, because the gauge comes from R's diagonal.
    /// Differentiating through a range that reaches past `k` is unsupported and
    /// surfaces a typed AD error rather than a silently wrong derivative.
    ///
    /// # Errors
    ///
    /// Returns `tenferro_runtime::Error::Validation` for known invalid metadata
    /// or `tenferro_runtime::Error::Extension` for unsupported operation state.
    ///
    /// # Deferred errors
    ///
    /// Symbolic shape constraints and backend provider failures may be reported
    /// during compile or execution.
    pub fn q_columns(
        &self,
        columns: Range<usize>,
        options: QrOptions,
    ) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> {
        traced_one(
            crate::extension::LinalgOp::HouseholderQrQColumns {
                start: columns.start,
                end: columns.end,
                gauge: options.gauge,
            },
            &[&self.packed, &self.coeff],
            "householder_qr_q_columns",
        )
    }
}

fn traced_outputs(
    op: crate::extension::LinalgOp,
    inputs: &[&tenferro_runtime::TracedTensor],
) -> tenferro_runtime::Result<Vec<tenferro_runtime::TracedTensor>> {
    tenferro_runtime::extension::apply(
        std::sync::Arc::new(crate::extension::LinalgExtensionOp::new(op)),
        inputs,
    )
}

fn traced_state(
    op: crate::extension::LinalgOp,
    inputs: &[&tenferro_runtime::TracedTensor],
) -> tenferro_runtime::Result<HouseholderQr<tenferro_runtime::TracedTensor>> {
    let mut outputs = traced_outputs(op, inputs)?.into_iter();
    match (outputs.next(), outputs.next(), outputs.next()) {
        (Some(packed), Some(coeff), None) => Ok(HouseholderQr::from_traced_outputs(packed, coeff)),
        _ => Err(tenferro_runtime::Error::Internal(
            "compact Householder QR returned an unexpected output count".into(),
        )),
    }
}

fn traced_one(
    op: crate::extension::LinalgOp,
    inputs: &[&tenferro_runtime::TracedTensor],
    name: &'static str,
) -> tenferro_runtime::Result<tenferro_runtime::TracedTensor> {
    let mut outputs = traced_outputs(op, inputs)?.into_iter();
    match (outputs.next(), outputs.next()) {
        (Some(output), None) => Ok(output),
        _ => Err(tenferro_runtime::Error::Internal(format!(
            "{name} returned an unexpected output count"
        ))),
    }
}
