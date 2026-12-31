//! QR, and QR with column pivoting that finds the rank.

use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::DType,
};
use tlinalg::Op as Provider;

use crate::{
    error::{failed, tolerance, LinalgError},
    kernel::{
        batch_of, contiguous_view, in_place_view, matrix, min_extent, overwrite_only, provide,
        push_matrix, push_scalar, push_vector, run, run_with_parts, run_workspace, Kernel, Scalar,
        Slots, Source,
    },
    options::QrGauge,
};

/// Thin QR `a = q r` of a batch of matrices `[m, n, batch...]`.
///
/// With `k = min(m, n)` the outputs are `q` (`[m, k, batch...]`, orthonormal
/// columns) and `r` (`[k, n, batch...]`, upper trapezoidal).
///
/// [`QrGauge::PositiveDiagonal`] makes the diagonal of `r` exactly real and
/// never negative, `+0.0` for a zero. If the magnitude of a diagonal entry
/// overflows although the entry is finite, the entry becomes `+inf` and the
/// phase stays right, so no finite column of `q` is lost. The edge cases are
/// listed in `tlinalg::gauge`.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::{Qr, QrGauge};
/// let a = Tensor::new([2, 1], &[-3.0, -4.0])?;
/// let op = Qr { gauge: QrGauge::PositiveDiagonal };
/// let y = apply_outputs(&op, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert!((y[1].map()?.host::<f64>()?.data()[0] - 5.0).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Qr {
    /// Sign or phase of the factors.
    pub gauge: QrGauge,
}

impl Qr {
    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        q: &mut Target<'_>,
        r: &mut Target<'_>,
    ) -> Result<(), Error> {
        let mut a = Source::new(a)?;
        let mut q = Slots::<T>::new(q)?;
        let mut r = Slots::<T>::new(r)?;
        if a.is_empty() {
            q.write_none();
            r.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                match self.gauge {
                    QrGauge::Raw => {
                        tlinalg::qr::qr_into(Provider::Qr, a, q.slots(), r.slots(), workspace, exec)
                    }
                    QrGauge::PositiveDiagonal => tlinalg::qr::qr_positive_into(
                        Provider::Qr,
                        a,
                        q.slots(),
                        r.slots(),
                        workspace,
                        exec,
                    ),
                }?;
                Ok(())
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe {
            q.finish();
            r.finish();
        }
        Ok(())
    }
}

impl Kernel for Qr {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [q, r]) = (x, y) else {
            return Err(Error::Shape);
        };
        let Some(view) = in_place_view(a) else {
            return self.host_copied::<T>(e, a, q, r);
        };
        let [m, n, batch @ ..] = view.layout().dims() else {
            return Err(Error::Shape);
        };
        let mut q = Slots::<T>::new(q)?;
        let mut r = Slots::<T>::new(r)?;
        if *m == 0 || *n == 0 || batch_of(batch) == 0 {
            q.write_none();
            r.write_none();
            return Ok(());
        }
        let guard = view.map()?;
        let raw = guard.host::<T>()?;
        provide(e, |exec, mut work| {
            run_workspace(&mut work, exec, |exec, workspace| match self.gauge {
                QrGauge::Raw => {
                    tlinalg::qr::qr_into(Provider::Qr, raw, q.slots(), r.slots(), workspace, exec)
                }
                QrGauge::PositiveDiagonal => tlinalg::qr::qr_positive_into(
                    Provider::Qr,
                    raw,
                    q.slots(),
                    r.slots(),
                    workspace,
                    exec,
                ),
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe {
            q.finish();
            r.finish();
        }
        Ok(())
    }
}

impl Op for Qr {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        let k = min_extent(cx, m, n)?;
        push_matrix(y, a, m, k);
        push_matrix(y, a, k, n);
        Ok(())
    }

    #[inline]
    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    #[inline]
    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

const PIVOTED: &str = Provider::RankRevealingQr.as_str();

/// QR with column pivoting `a[:, permutation] = q r` of a batch of matrices
/// `[m, n, batch...]`, and the rank.
///
/// With `k = min(m, n)` the outputs are `q` (`[m, k, batch...]`), `r`
/// (`[k, n, batch...]`), and as `I64` the `permutation` (`[n, batch...]`) and
/// the `rank` (`[batch...]`). The rank is the number of leading diagonal entries
/// of `r` whose magnitude exceeds `max(atol, rtol * |r_00|)`. A matrix of zeros
/// has rank zero.
///
/// An infinite or NaN element of `a`, or one on the diagonal of `r`, is
/// [`LinalgError::NonFinite`]. A tolerance that is negative or not finite is
/// [`LinalgError::InvalidArgument`]. The gauge is that of [`Qr`]; it does not
/// change the permutation or the rank.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::RankRevealingQr;
/// let a = Tensor::new([2, 2], &[1.0, 2.0, 2.0, 4.0])?;
/// let op = RankRevealingQr { rtol: 1e-12, ..Default::default() };
/// let y = apply_outputs(&op, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert_eq!(y[2].map()?.host::<i64>()?.data(), [1, 0]);
/// assert_eq!(y[3].map()?.host::<i64>()?.data(), [1]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RankRevealingQr {
    /// Sign or phase of the factors.
    pub gauge: QrGauge,
    /// Threshold relative to the first diagonal entry of `r`.
    pub rtol: f64,
    /// Absolute threshold.
    pub atol: f64,
}

impl RankRevealingQr {
    /// The rank that the diagonal of one `r` shows.
    fn rank<T: Scalar>(&self, r: &[T], k: usize) -> Result<i64, Error> {
        let magnitude = |i: usize| tlinalg::qr::magnitude(r[i * (k + 1)]);
        if (0..k).any(|i| !magnitude(i).is_finite()) {
            return Err(LinalgError::NonFinite {
                op: PIVOTED,
                role: "R diagonal",
            }
            .into());
        }
        // If the product overflows, no entry reaches the threshold.
        let threshold = self.atol.max(self.rtol * magnitude(0));
        Ok((0..k).take_while(|&i| magnitude(i) > threshold).count() as i64)
    }

    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        q: &mut Target<'_>,
        r: &mut Target<'_>,
        permutation: &mut Target<'_>,
        rank: &mut Target<'_>,
    ) -> Result<(), Error> {
        let mut a = Source::new(a)?;
        let (m, n, batch) = a.matrices()?;
        let k = m.min(n);
        let mut q = Slots::<T>::new(q)?;
        let mut r = Slots::<T>::new(r)?;
        let mut permutation = Slots::<i64>::new(permutation)?;
        let mut rank = Slots::<i64>::new(rank)?;
        if a.is_empty() {
            q.write_none();
            r.write_none();
            permutation.write(|index| (index % n) as i64);
            rank.write(|_| 0);
            return Ok(());
        }
        provide(e, |exec, mut work| {
            // A strided operand is copied, because all of it is screened first.
            let copied = a.plan_slice::<T>()?;
            work.count_packed(a.copies());
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                if !a.data().iter().all(|value| value.is_finite()) {
                    return Err(Error::from(LinalgError::NonFinite {
                        op: PIVOTED,
                        role: "input",
                    })
                    .into());
                }
                tlinalg::qr::rank_revealing_qr_into(
                    Provider::RankRevealingQr,
                    a,
                    q.slots(),
                    r.slots(),
                    permutation.slots(),
                    workspace,
                    exec,
                )?;
                Ok(())
            })?;
            // SAFETY: the provider wrote every element of its outputs.
            let (q, r) = unsafe { (q.written(), r.written()) };
            for (slot, r) in rank.slots().iter_mut().zip(r.chunks_exact(k * n)) {
                slot.write(self.rank(r, k)?);
            }
            if self.gauge == QrGauge::PositiveDiagonal {
                let op = Provider::RankRevealingQr;
                tlinalg::gauge::qr_positive_diagonal(op, q, r, m, k, n, batch, exec)
                    .map_err(failed)?;
            }
            Ok(())
        })?;
        // SAFETY (K2): the provider succeeded, and there is one rank for each
        // matrix, so every element is written.
        unsafe {
            q.finish();
            r.finish();
            permutation.finish();
            rank.finish();
        }
        Ok(())
    }
}

impl Kernel for RankRevealingQr {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [q, r, permutation, rank]) = (x, y) else {
            return Err(Error::Shape);
        };
        let Some(view) = contiguous_view(a) else {
            return self.host_copied::<T>(e, a, q, r, permutation, rank);
        };
        let [m, n, batch @ ..] = view.layout().dims() else {
            return Err(Error::Shape);
        };
        let (m, n, batch) = (*m, *n, batch_of(batch));
        let k = m.min(n);
        let mut q = Slots::<T>::new(q)?;
        let mut r = Slots::<T>::new(r)?;
        let mut permutation = Slots::<i64>::new(permutation)?;
        let mut rank = Slots::<i64>::new(rank)?;
        if m == 0 || n == 0 || batch == 0 {
            q.write_none();
            r.write_none();
            permutation.write(|index| (index % n) as i64);
            rank.write(|_| 0);
            return Ok(());
        }
        let guard = view.map()?;
        let raw = guard.host::<T>()?;
        if !raw.data().iter().all(|value| value.is_finite()) {
            return Err(LinalgError::NonFinite {
                op: PIVOTED,
                role: "input",
            }
            .into());
        }
        provide(e, |exec, mut work| {
            run_workspace(&mut work, exec, |exec, workspace| {
                tlinalg::qr::rank_revealing_qr_into(
                    Provider::RankRevealingQr,
                    raw,
                    q.slots(),
                    r.slots(),
                    permutation.slots(),
                    workspace,
                    exec,
                )
            })?;
            // SAFETY: the provider wrote every element of its outputs.
            let (q, r) = unsafe { (q.written(), r.written()) };
            for (slot, r) in rank.slots().iter_mut().zip(r.chunks_exact(k * n)) {
                slot.write(self.rank(r, k)?);
            }
            if self.gauge == QrGauge::PositiveDiagonal {
                let op = Provider::RankRevealingQr;
                tlinalg::gauge::qr_positive_diagonal(op, q, r, m, k, n, batch, exec)
                    .map_err(failed)?;
            }
            Ok(())
        })?;
        // SAFETY (K2): the provider succeeded, and there is one rank for each
        // matrix, so every element is written.
        unsafe {
            q.finish();
            r.finish();
            permutation.finish();
            rank.finish();
        }
        Ok(())
    }
}

impl Op for RankRevealingQr {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        tolerance(PIVOTED, "rtol", self.rtol)?;
        tolerance(PIVOTED, "atol", self.atol)?;
        let k = min_extent(cx, m, n)?;
        push_matrix(y, a, m, k);
        push_matrix(y, a, k, n);
        push_vector(y, a, n, DType::I64);
        push_scalar(y, a, DType::I64);
        Ok(())
    }

    #[inline]
    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    #[inline]
    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}
