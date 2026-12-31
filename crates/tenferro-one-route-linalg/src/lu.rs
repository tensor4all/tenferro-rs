//! LU with partial and with full pivoting, and the solve through the latter.

use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Call, Dim, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::DType,
};
use tlinalg::{full_piv_lu::FullPivLuTruncation, Op as Provider};

use crate::{
    error::tolerance,
    kernel::{
        assume_init, batch_of, elements, in_place_view, matrix, min_extent, overwrite_only, part,
        provide, push_matrix, push_scalar, real, run, run_with_parts, run_workspace, Kernel,
        Scalar, Slots, Source,
    },
    solve::{linear_system, right_hand_side},
};

/// LU with partial pivoting `p a = l u` of a batch of matrices
/// `[m, n, batch...]`.
///
/// With `k = min(m, n)` the outputs are the permutation matrix `p`
/// (`[m, m, batch...]`), `l` (`[m, k, batch...]`, ones on the diagonal), `u`
/// (`[k, n, batch...]`) and the parity of the permutation, `1` or `-1` in the
/// real dtype (`[batch...]`). A singular matrix is not an error.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::Lu;
/// let a = Tensor::new([2, 2], &[0.0, 1.0, 1.0, 0.0])?;
/// let y = apply_outputs(&Lu, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert_eq!(y[0].map()?.host::<f64>()?.data(), [0.0, 1.0, 1.0, 0.0]);
/// assert_eq!(y[3].map()?.host::<f64>()?.data(), [-1.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Lu;

impl Lu {
    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        p: &mut Target<'_>,
        l: &mut Target<'_>,
        u: &mut Target<'_>,
        parity: &mut Target<'_>,
    ) -> Result<(), Error> {
        let mut a = Source::new(a)?;
        let (m, _, batch) = a.matrices()?;
        let mut p = Slots::<T>::new(p)?;
        let mut l = Slots::<T>::new(l)?;
        let mut u = Slots::<T>::new(u)?;
        let mut parity = Slots::<T::RealElement>::new(parity)?;
        if a.is_empty() {
            p.write_identity(m);
            l.write_none();
            u.write_none();
            parity.write(|_| T::ONE.real());
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            let parts = [copied, part::<T>(batch)?];
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [copied, signs], workspace| {
                    let a = a.read::<T>(copied, exec)?;
                    let signs = elements::<T>(signs, batch)?;
                    tlinalg::lu::lu_into(
                        Provider::Lu,
                        a,
                        p.slots(),
                        l.slots(),
                        u.slots(),
                        signs,
                        workspace,
                        exec,
                    )?;
                    // SAFETY: the provider wrote one parity for each matrix.
                    write_signs(&mut parity, unsafe { assume_init(signs) });
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): the provider succeeded, and there is one parity for each
        // matrix, so every element is written.
        unsafe {
            p.finish();
            l.finish();
            u.finish();
            parity.finish();
        }
        Ok(())
    }
}

impl Kernel for Lu {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [p, l, u, parity]) = (x, y) else {
            return Err(Error::Shape);
        };
        let Some(view) = in_place_view(a) else {
            return self.host_copied::<T>(e, a, p, l, u, parity);
        };
        let [m, n, batch @ ..] = view.layout().dims() else {
            return Err(Error::Shape);
        };
        let (m, n, batch) = (*m, *n, batch_of(batch));
        let mut p = Slots::<T>::new(p)?;
        let mut l = Slots::<T>::new(l)?;
        let mut u = Slots::<T>::new(u)?;
        let mut parity = Slots::<T::RealElement>::new(parity)?;
        if m == 0 || n == 0 || batch == 0 {
            p.write_identity(m);
            l.write_none();
            u.write_none();
            parity.write(|_| T::ONE.real());
            return Ok(());
        }
        let guard = view.map()?;
        let raw = guard.host::<T>()?;
        provide(e, |exec, mut work| {
            let parts = [part::<T>(batch)?];
            run_with_parts(&mut work, exec, parts, |exec, [signs], workspace| {
                let signs = elements::<T>(signs, batch)?;
                tlinalg::lu::lu_into(
                    Provider::Lu,
                    raw,
                    p.slots(),
                    l.slots(),
                    u.slots(),
                    signs,
                    workspace,
                    exec,
                )?;
                // SAFETY: the provider wrote one parity for each matrix.
                write_signs(&mut parity, unsafe { assume_init(signs) });
                Ok(())
            })
        })?;
        // SAFETY (K2): the provider succeeded, and there is one parity for each
        // matrix, so every element is written.
        unsafe {
            p.finish();
            l.finish();
            u.finish();
            parity.finish();
        }
        Ok(())
    }
}

/// The provider writes parities in the dtype of the matrix; the output is real.
fn write_signs<T: Scalar>(parity: &mut Slots<'_, T::RealElement>, signs: &[T]) {
    for (slot, sign) in parity.slots().iter_mut().zip(signs) {
        slot.write(sign.real());
    }
}

impl Op for Lu {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        let k = min_extent(cx, m, n)?;
        push_matrix(y, a, m, m);
        push_matrix(y, a, m, k);
        push_matrix(y, a, k, n);
        push_scalar(y, a, real(a.dtype)?);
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

/// LU with full pivoting `p a q^T = l u` of a batch of matrices
/// `[m, n, batch...]`.
///
/// With `k = min(m, n)` the outputs are the permutation matrix `p`
/// (`[m, m, batch...]`), `l` (`[m, k, batch...]`, ones on the diagonal), `u`
/// (`[k, n, batch...]`), the permutation matrix `q` (`[n, n, batch...]`) and the
/// parity of both permutations together, `1` or `-1` in the real dtype
/// (`[batch...]`). A singular matrix is not an error.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::FullPivLu;
/// // The largest entry, 100, is in the second column.
/// let a = Tensor::new([2, 2], &[1.0, 2.0, 100.0, 3.0])?;
/// let y = apply_outputs(&FullPivLu, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert_eq!(y[2].map()?.host::<f64>()?.data()[0], 100.0);
/// assert_eq!(y[3].map()?.host::<f64>()?.data(), [0.0, 1.0, 1.0, 0.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FullPivLu;

impl Kernel for FullPivLu {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        full_piv::<T>(None, e, x, y)
    }
}

impl Op for FullPivLu {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        let k = min_extent(cx, m, n)?;
        full_piv_outputs(a, [m, n, k], y)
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

/// The outputs that both variants have, for the capacity `k` of the factors.
fn full_piv_outputs(a: &Meta, [m, n, k]: [Dim; 3], y: &mut Metas) -> Result<(), Error> {
    push_matrix(y, a, m, m);
    push_matrix(y, a, m, k);
    push_matrix(y, a, k, n);
    push_matrix(y, a, n, n);
    push_scalar(y, a, real(a.dtype)?);
    Ok(())
}

/// LU with full pivoting that stops early, `p a q^T ≈ l u`, of a batch of
/// matrices `[m, n, batch...]`.
///
/// The outputs are those of [`FullPivLu`] with `k = min(m, n, max_rank)`, and
/// the rank `r <= k` of each matrix as `I64` (`[batch...]`). The columns of `l`
/// and the rows of `u` from `r` on are zero.
///
/// A pivot is accepted while its magnitude exceeds
/// `max(abs_tol, rel_tol * |first pivot|)`. If any option is given, a remainder
/// of zeros also ends the factorisation; without options the rank is always
/// `min(m, n)`. A matrix with an infinite or NaN element ignores the tolerances.
/// A tolerance that is negative, or not finite in the real dtype, is
/// [`LinalgError::InvalidArgument`](crate::LinalgError::InvalidArgument).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::FullPivLuTruncated;
/// let a = Tensor::new([2, 2], &[4.0, 0.0, 0.0, 1e-9])?;
/// let op = FullPivLuTruncated { rel_tol: Some(1e-6), ..Default::default() };
/// let y = apply_outputs(&op, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert_eq!(y[5].map()?.host::<i64>()?.data(), [1]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FullPivLuTruncated {
    /// Accept at most this many pivots.
    pub max_rank: Option<usize>,
    /// Absolute threshold of a pivot; `None` is zero.
    pub abs_tol: Option<f64>,
    /// Threshold relative to the first pivot; `None` is zero.
    pub rel_tol: Option<f64>,
}

impl Kernel for FullPivLuTruncated {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let truncation = FullPivLuTruncation {
            max_rank: self.max_rank,
            abs_tol: self.abs_tol,
            rel_tol: self.rel_tol,
        };
        full_piv::<T>(Some(truncation), e, x, y)
    }
}

impl Op for FullPivLuTruncated {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        const OP: &str = "full_piv_lu_truncated";
        tolerance(OP, "abs_tol", self.abs_tol.unwrap_or(0.0))?;
        tolerance(OP, "rel_tol", self.rel_tol.unwrap_or(0.0))?;
        let mut k = min_extent(cx, m, n)?;
        if let Some(limit) = self.max_rank {
            k = cx.min(k, Dim::new(limit.min(isize::MAX as usize)))?;
        }
        full_piv_outputs(a, [m, n, k], y)?;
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

#[cold]
#[inline(never)]
fn full_piv_copied<T: Scalar>(
    truncation: Option<FullPivLuTruncation>,
    e: &mut Execution<'_>,
    a: &Operand<'_>,
    y: &mut [Target<'_>],
) -> Result<(), Error> {
    let [p, l, u, q, parity, rank @ ..] = y else {
        return Err(Error::Shape);
    };
    let mut a = Source::new(a)?;
    let (m, n, batch) = a.matrices()?;
    let mut p = Slots::<T>::new(p)?;
    let mut l = Slots::<T>::new(l)?;
    let mut u = Slots::<T>::new(u)?;
    let mut q = Slots::<T>::new(q)?;
    let mut parity = Slots::<T::RealElement>::new(parity)?;
    let mut rank = match rank {
        [] => None,
        [rank, ..] => Some(Slots::<i64>::new(rank)?),
    };
    if a.is_empty() {
        p.write_identity(m);
        l.write_none();
        u.write_none();
        q.write_identity(n);
        parity.write(|_| T::ONE.real());
        if let Some(rank) = rank {
            rank.write(|_| 0);
        }
        return Ok(());
    }
    provide(e, |exec, mut work| {
        let op = Provider::FullPivLu;
        let copied = a.plan::<T>()?;
        work.count_packed(a.copies());
        let parts = [copied, part::<T>(batch)?, part::<usize>(batch)?];
        run_with_parts(
            &mut work,
            exec,
            parts,
            |exec, [copied, signs, ranks], workspace| {
                let a = a.read::<T>(copied, exec)?;
                let signs = elements::<T>(signs, batch)?;
                let ranks = elements::<usize>(ranks, batch)?;
                let (p, l, u, q) = (p.slots(), l.slots(), u.slots(), q.slots());
                match truncation {
                    None => tlinalg::full_piv_lu::full_piv_lu_into(
                        op, a, p, l, u, q, signs, workspace, exec,
                    ),
                    Some(truncation) => tlinalg::full_piv_lu::full_piv_lu_truncated_into(
                        op, a, truncation, p, l, u, q, signs, ranks, workspace, exec,
                    ),
                }?;
                // SAFETY: the provider wrote one parity for each matrix.
                write_signs(&mut parity, unsafe { assume_init(signs) });
                if let (Some(rank), Some(_)) = (&mut rank, truncation) {
                    // SAFETY: the truncated factorisation wrote one rank for each matrix.
                    let ranks = unsafe { assume_init(ranks) };
                    for (slot, &value) in rank.slots().iter_mut().zip(ranks) {
                        slot.write(value as i64);
                    }
                }
                Ok(())
            },
        )
    })?;
    // SAFETY (K2): the provider succeeded, and there is one parity for each
    // matrix, so every element is written.
    unsafe {
        p.finish();
        l.finish();
        u.finish();
        q.finish();
        parity.finish();
    }
    if let (Some(rank), Some(_)) = (rank, truncation) {
        // SAFETY (K2): there is one rank for each matrix.
        unsafe { rank.finish() };
    }
    Ok(())
}

/// Both variants of the factorisation; the truncated one has a sixth output.
fn full_piv<T: Scalar>(
    truncation: Option<FullPivLuTruncation>,
    e: &mut Execution<'_>,
    x: &[Operand<'_>],
    y: &mut [Target<'_>],
) -> Result<(), Error> {
    let [a] = x else {
        return Err(Error::Shape);
    };
    let Some(view) = in_place_view(a) else {
        return full_piv_copied::<T>(truncation, e, a, y);
    };
    let [p, l, u, q, parity, rank @ ..] = y else {
        return Err(Error::Shape);
    };
    let [m, n, batch @ ..] = view.layout().dims() else {
        return Err(Error::Shape);
    };
    let (m, n, batch) = (*m, *n, batch_of(batch));
    let mut p = Slots::<T>::new(p)?;
    let mut l = Slots::<T>::new(l)?;
    let mut u = Slots::<T>::new(u)?;
    let mut q = Slots::<T>::new(q)?;
    let mut parity = Slots::<T::RealElement>::new(parity)?;
    let mut rank = match rank {
        [] => None,
        [rank, ..] => Some(Slots::<i64>::new(rank)?),
    };
    if m == 0 || n == 0 || batch == 0 {
        p.write_identity(m);
        l.write_none();
        u.write_none();
        q.write_identity(n);
        parity.write(|_| T::ONE.real());
        if let Some(rank) = rank {
            rank.write(|_| 0);
        }
        return Ok(());
    }
    let guard = view.map()?;
    let raw = guard.host::<T>()?;
    provide(e, |exec, mut work| {
        let op = Provider::FullPivLu;
        let parts = [part::<T>(batch)?, part::<usize>(batch)?];
        run_with_parts(&mut work, exec, parts, |exec, [signs, ranks], workspace| {
            let signs = elements::<T>(signs, batch)?;
            let ranks = elements::<usize>(ranks, batch)?;
            let (p, l, u, q) = (p.slots(), l.slots(), u.slots(), q.slots());
            match truncation {
                None => tlinalg::full_piv_lu::full_piv_lu_into(
                    op, raw, p, l, u, q, signs, workspace, exec,
                ),
                Some(truncation) => tlinalg::full_piv_lu::full_piv_lu_truncated_into(
                    op, raw, truncation, p, l, u, q, signs, ranks, workspace, exec,
                ),
            }?;
            // SAFETY: the provider wrote one parity for each matrix.
            write_signs(&mut parity, unsafe { assume_init(signs) });
            if let (Some(rank), Some(_)) = (&mut rank, truncation) {
                // SAFETY: the truncated factorisation wrote one rank for each matrix.
                let ranks = unsafe { assume_init(ranks) };
                for (slot, &value) in rank.slots().iter_mut().zip(ranks) {
                    slot.write(value as i64);
                }
            }
            Ok(())
        })
    })?;
    // SAFETY (K2): the provider succeeded, and there is one parity for each
    // matrix, so every element is written.
    unsafe {
        p.finish();
        l.finish();
        u.finish();
        q.finish();
        parity.finish();
    }
    if let (Some(rank), Some(_)) = (rank, truncation) {
        // SAFETY (K2): there is one rank for each matrix.
        unsafe { rank.finish() };
    }
    Ok(())
}

/// Solves `a x = b` through an LU with full pivoting, for a batch of matrices
/// `a` (`[n, n, batch...]`).
///
/// `b` and `x` are matrices `[n, nrhs, batch...]`, or vectors `[n, batch...]`
/// if `b` has one axis less than `a`. A matrix that is singular to working
/// precision is [`LinalgError::Singular`](crate::LinalgError::Singular).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::FullPivLuSolve;
/// let a = Tensor::new([2, 2], &[0.0, 2.0, 4.0, 0.0])?;
/// let b = Tensor::new([2, 1], &[4.0, 6.0])?;
/// let x = apply(&FullPivLuSolve::default(), &mut tenferro_cpu::one_route::serial(), [&a, &b])?;
/// assert_eq!(x.map()?.host::<f64>()?.data(), [3.0, 1.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FullPivLuSolve {
    /// Solve `a^T x = b`, without conjugation.
    pub transpose: bool,
}

impl FullPivLuSolve {
    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        b: &Operand<'_>,
        x: &mut Target<'_>,
    ) -> Result<(), Error> {
        let mut a = Source::new(a)?;
        let mut b = right_hand_side(b, a.dims().len())?;
        let mut x = Slots::<T>::new(x)?;
        if b.is_empty() {
            x.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let parts = [a.plan::<T>()?, b.plan::<T>()?];
            work.count_packed(a.copies() + b.copies());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [a_copy, b_copy], workspace| {
                    tlinalg::full_piv_lu::full_piv_lu_solve_into(
                        Provider::FullPivLuSolve,
                        a.read::<T>(a_copy, exec)?,
                        b.read::<T>(b_copy, exec)?,
                        self.transpose,
                        x.slots(),
                        workspace,
                        exec,
                    )?;
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { x.finish() };
        Ok(())
    }
}

impl Kernel for FullPivLuSolve {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a, b], [x]) = (x, y) else {
            return Err(Error::Shape);
        };
        let (Some(a_view), Some(b_view)) = (in_place_view(a), in_place_view(b)) else {
            return self.host_copied::<T>(e, a, b, x);
        };
        if b_view.layout().dims().len() != a_view.layout().dims().len() {
            return self.host_copied::<T>(e, a, b, x);
        }
        let [rows, columns, batch @ ..] = b_view.layout().dims() else {
            return Err(Error::Shape);
        };
        let mut x = Slots::<T>::new(x)?;
        if *rows == 0 || *columns == 0 || batch_of(batch) == 0 {
            x.write_none();
            return Ok(());
        }
        let a_guard = a_view.map()?;
        let b_guard = b_view.map()?;
        let a_raw = a_guard.host::<T>()?;
        let b_raw = b_guard.host::<T>()?;
        provide(e, |exec, mut work| {
            run_workspace(&mut work, exec, |exec, workspace| {
                tlinalg::full_piv_lu::full_piv_lu_solve_into(
                    Provider::FullPivLuSolve,
                    a_raw,
                    b_raw,
                    self.transpose,
                    x.slots(),
                    workspace,
                    exec,
                )
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { x.finish() };
        Ok(())
    }
}

impl Op for FullPivLuSolve {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        linear_system(cx, x, y)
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
