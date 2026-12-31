//! Cholesky, and the solution of linear and triangular systems.

use std::mem::MaybeUninit;

use strided_view::{RawStridedMut, RawStridedRef};
use tcontract_exec::Exec;
use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Alias, Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::{DType, TensorError},
};
use tlinalg::{triangular_solve::TriangularSolveFlags, Op as Provider};

use crate::{
    kernel::{
        assume_init, batch_of, count, elements, in_place, in_place_view, overwrite_only, part,
        provide, run, run_with_parts, run_workspace, same_batch, square, Axes, Kernel, Scalar,
        Slots, Source,
    },
    options::{Diag, MatOp, Side, Uplo},
};

/// Writes the conjugate transpose of every `n x n` matrix in `lower` into `slots`.
#[inline]
fn adjoint_into<T: Scalar>(
    lower: &[T],
    slots: &mut [MaybeUninit<T>],
    n: usize,
    batch: usize,
    exec: &mut Exec<'_>,
) -> Result<(), Error> {
    let dims = [n, n, batch];
    let (rows, matrices) = (n as isize, (n * n) as isize);
    let (by_row, by_column) = ([rows, 1, matrices], [1, rows, matrices]);
    // INVARIANT: `lower.len() == slots.len() == n * n * batch`, so both
    // `[n, n, batch]` layouts cover `0..(n * n * batch)` without aliasing.
    // SAFETY: every reachable index lies in `lower` / `slots`.
    let adjoint = unsafe { RawStridedRef::new_unchecked(lower, &dims, &by_row, 0) };
    let mut upper = unsafe { RawStridedMut::new_unchecked(slots, &dims, &by_column, 0) };
    strided_basic::replay_map_raw_uninit(
        &mut upper,
        &adjoint,
        |value: T| value.conjugate(),
        exec.token(),
    )
    .map_err(|error| Error::from(TensorError::from(error)))
}

/// Cholesky factor of a batch of Hermitian positive definite matrices
/// `[n, n, batch...]`.
///
/// [`Uplo::Lower`] gives `l` with `a = l l^H`, [`Uplo::Upper`] gives `u = l^H`
/// with `a = u^H u`. Both read the lower triangle of `a`. A matrix that is not
/// positive definite is
/// [`LinalgError::NonConvergence`](crate::LinalgError::NonConvergence).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Cholesky;
/// let a = Tensor::new([2, 2], &[4.0, 2.0, 2.0, 2.0])?;
/// let l = apply(&Cholesky::default(), &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert_eq!(l.map()?.host::<f64>()?.data(), [2.0, 1.0, 0.0, 1.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Cholesky {
    /// The factor that is returned.
    pub uplo: Uplo,
}

impl Cholesky {
    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        factor: &mut Target<'_>,
    ) -> Result<(), Error> {
        let mut a = Source::new(a)?;
        let (n, _, batch) = a.matrices()?;
        let mut factor = Slots::<T>::new(factor)?;
        if a.is_empty() {
            factor.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            let slots = factor.slots();
            let len = slots.len();
            let lower = match self.uplo {
                Uplo::Lower => 0,
                Uplo::Upper => part::<T>(len)?,
            };
            run_with_parts(
                &mut work,
                exec,
                [copied, lower],
                |exec, [copied, lower], workspace| {
                    let a = a.read::<T>(copied, exec)?;
                    let op = Provider::Cholesky;
                    if self.uplo == Uplo::Lower {
                        tlinalg::cholesky::cholesky_into(op, a, slots, workspace, exec)?;
                        return Ok(());
                    }
                    let lower = elements::<T>(lower, len)?;
                    tlinalg::cholesky::cholesky_into(op, a, lower, workspace, exec)?;
                    // SAFETY: the provider wrote every element.
                    let lower = unsafe { assume_init(lower) };
                    adjoint_into(lower, slots, n, batch, exec)?;
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): the provider, or the copy of its result, wrote every
        // element.
        unsafe { factor.finish() };
        Ok(())
    }
}

impl Kernel for Cholesky {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [factor]) = (x, y) else {
            return Err(Error::Shape);
        };
        let Some(view) = in_place_view(a) else {
            return self.host_copied::<T>(e, a, factor);
        };
        let [n, _, batch @ ..] = view.layout().dims() else {
            return Err(Error::Shape);
        };
        let (n, batch) = (*n, batch_of(batch));
        let mut factor = Slots::<T>::new(factor)?;
        if n == 0 || batch == 0 {
            factor.write_none();
            return Ok(());
        }
        let guard = view.map()?;
        let raw = guard.host::<T>()?;
        let slots = factor.slots();
        provide(e, |exec, mut work| {
            let op = Provider::Cholesky;
            if self.uplo == Uplo::Lower {
                return run_workspace(&mut work, exec, |exec, workspace| {
                    tlinalg::cholesky::cholesky_into(op, raw, slots, workspace, exec)
                });
            }
            let len = slots.len();
            let lower = part::<T>(len)?;
            run_with_parts(&mut work, exec, [lower], |exec, [lower], workspace| {
                let lower = elements::<T>(lower, len)?;
                tlinalg::cholesky::cholesky_into(op, raw, lower, workspace, exec)?;
                // SAFETY: the provider wrote every element.
                let lower = unsafe { assume_init(lower) };
                adjoint_into(lower, slots, n, batch, exec)?;
                Ok(())
            })
        })?;
        // SAFETY (K2): the provider, or the copy of its result, wrote every
        // element.
        unsafe { factor.finish() };
        Ok(())
    }
}

impl Op for Cholesky {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        square(cx, a)?;
        y.push_like(a);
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

/// The shape rule of `a x = b`, where `b` is a batch of matrices or, with one
/// axis less than `a`, of vectors.
pub(crate) fn linear_system(cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
    let [a, b] = x else {
        return Err(Error::Shape);
    };
    let n = square(cx, a)?;
    if a.dtype != b.dtype {
        return Err(Error::Unsupported);
    }
    // One axis is the rows; a matrix has another one for the columns.
    let first = if b.dims.len() + 1 == a.dims.len() {
        1
    } else {
        2
    };
    if b.dims.len() < first {
        return Err(Error::Shape);
    }
    cx.same(b.dims[0], n)?;
    same_batch(cx, &a.dims[2..], &b.dims[first..])?;
    y.push_like(b);
    Ok(())
}

/// The right-hand side of a system whose matrices have `rank` axes, as
/// matrices.
pub(crate) fn right_hand_side<'a>(b: &Operand<'a>, rank: usize) -> Result<Source<'a>, Error> {
    let b = Source::new(b)?;
    if b.dims().len() < rank {
        b.column()
    } else {
        Ok(b)
    }
}

/// Solves `a x = b` through an LU with partial pivoting, for a batch of matrices
/// `a` (`[n, n, batch...]`).
///
/// `b` and `x` are matrices `[n, nrhs, batch...]`, or vectors `[n, batch...]`
/// if `b` has one axis less than `a`. If `b` is consumed, its storage becomes
/// that of `x`. An exactly singular matrix is
/// [`LinalgError::Singular`](crate::LinalgError::Singular).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Solve;
/// let a = Tensor::new([2, 2], &[2.0, 0.0, 0.0, 4.0])?;
/// let b = Tensor::new([2, 1], &[2.0, 8.0])?;
/// let x = apply(&Solve::default(), &mut tenferro_cpu::one_route::serial(), [&a, &b])?;
/// assert_eq!(x.map()?.host::<f64>()?.data(), [1.0, 2.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Solve {
    /// Solve `a^T x = b`, without conjugation.
    pub transpose: bool,
}

impl Solve {
    #[cold]
    #[inline(never)]
    fn solve_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        values: &mut [T],
        dims: &[usize],
        strides: &[isize],
    ) -> Result<(), Error> {
        let mut a = Source::new(a)?;
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                // INVARIANT: `dims` and `strides` describe the compact column-major
                // buffer `values`.
                // SAFETY: every reachable index lies in `values`.
                let rhs = unsafe { RawStridedMut::new_unchecked(values, dims, strides, 0) };
                tlinalg::lu::solve_into(
                    Provider::Solve,
                    a,
                    None,
                    rhs,
                    self.transpose,
                    workspace,
                    exec,
                )?;
                Ok(())
            })
        })
    }
}

impl Kernel for Solve {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a, b], [x]) = (x, y) else {
            return Err(Error::Shape);
        };
        let a_dims = match a {
            Operand::Read { view, .. } => view.layout().dims(),
            Operand::InTarget { .. } => return Err(Error::Unsupported),
        };
        // The rest of the shape is that of the matrices.
        let mut dims: Axes<usize> = a_dims.iter().copied().collect();
        dims[1] = if x.layout().dims().len() < dims.len() {
            1
        } else {
            x.layout().dims()[1]
        };
        if let Operand::Read { view, .. } = b {
            if !view.layout().is_contiguous() {
                e.count_packed(count(view.layout()));
            }
        }
        x.load(*b, |values: &mut [T]| {
            if values.is_empty() {
                return Ok(());
            }
            let mut stride = 1;
            let strides: Axes<isize> = dims
                .iter()
                .map(|&dim| {
                    let next = stride * dim as isize;
                    std::mem::replace(&mut stride, next)
                })
                .collect();
            let Some(view) = in_place_view(a) else {
                return self.solve_copied::<T>(e, a, values, &dims, &strides);
            };
            let guard = view.map()?;
            let raw = guard.host::<T>()?;
            provide(e, |exec, mut work| {
                run_workspace(&mut work, exec, |exec, workspace| {
                    // INVARIANT: `dims` and `strides` describe the compact
                    // column-major buffer `values`.
                    // SAFETY: every reachable index lies in `values`.
                    let rhs = unsafe { RawStridedMut::new_unchecked(values, &dims, &strides, 0) };
                    tlinalg::lu::solve_into(
                        Provider::Solve,
                        raw,
                        None,
                        rhs,
                        self.transpose,
                        workspace,
                        exec,
                    )
                })
            })
        })
    }
}

impl Op for Solve {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        linear_system(cx, x, y)
    }

    #[inline]
    fn aliases(&self) -> &[Alias] {
        const { &in_place(1) }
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

/// Solves `op(a) x = b` or `x op(a) = b` for a batch of triangular matrices `a`
/// (`[n, n, batch...]`).
///
/// `b` and `x` are matrices `[n, nrhs, batch...]`, or `[nrhs, n, batch...]` for
/// [`Side::Right`]. The other triangle of `a` is not read. A zero on the
/// diagonal is not an error; the result then has infinities or NaN.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::{TriangularSolve, Uplo};
/// let a = Tensor::new([2, 2], &[2.0, 0.0, 2.0, 4.0])?;
/// let b = Tensor::new([2, 1], &[6.0, 8.0])?;
/// let op = TriangularSolve { uplo: Uplo::Upper, ..Default::default() };
/// let x = apply(&op, &mut tenferro_cpu::one_route::serial(), [&a, &b])?;
/// assert_eq!(x.map()?.host::<f64>()?.data(), [1.0, 2.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TriangularSolve {
    /// The side from which the matrix acts.
    pub side: Side,
    /// The triangle of `a` that is read, before `op` is applied.
    pub uplo: Uplo,
    /// What is applied to the triangle.
    pub op: MatOp,
    /// Whether the diagonal is one.
    pub diag: Diag,
}

impl TriangularSolve {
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
        if self.op == MatOp::Adjoint {
            a = a.conjugated();
        }
        let mut b = Source::new(b)?;
        let mut x = Slots::<T>::new(x)?;
        if b.is_empty() {
            x.write_none();
            return Ok(());
        }
        let flags = TriangularSolveFlags {
            left_side: self.side == Side::Left,
            lower: self.uplo == Uplo::Lower,
            transpose_a: self.op != MatOp::None,
            unit_diagonal: self.diag == Diag::Unit,
        };
        provide(e, |exec, mut work| {
            let parts = [a.plan::<T>()?, b.plan::<T>()?];
            work.count_packed(a.copies() + b.copies());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [a_copy, b_copy], workspace| {
                    tlinalg::triangular_solve::triangular_solve_into(
                        Provider::TriangularSolve,
                        a.read::<T>(a_copy, exec)?,
                        b.read::<T>(b_copy, exec)?,
                        flags,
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

impl Kernel for TriangularSolve {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a, b], [x]) = (x, y) else {
            return Err(Error::Shape);
        };
        let is_complex = matches!(T::TYPE, DType::C32 | DType::C64);
        let a_view = match *a {
            Operand::Read { view, conj }
                if !((conj && is_complex) ^ (self.op == MatOp::Adjoint && is_complex))
                    && !view.layout().strides().iter().any(|&stride| stride < 0) =>
            {
                Some(view)
            }
            _ => None,
        };
        let (Some(a_view), Some(b_view)) = (a_view, in_place_view(b)) else {
            return self.host_copied::<T>(e, a, b, x);
        };
        let [rows, columns, batch @ ..] = b_view.layout().dims() else {
            return Err(Error::Shape);
        };
        let mut x = Slots::<T>::new(x)?;
        if *rows == 0 || *columns == 0 || batch_of(batch) == 0 {
            x.write_none();
            return Ok(());
        }
        let flags = TriangularSolveFlags {
            left_side: self.side == Side::Left,
            lower: self.uplo == Uplo::Lower,
            transpose_a: self.op != MatOp::None,
            unit_diagonal: self.diag == Diag::Unit,
        };
        let a_guard = a_view.map()?;
        let b_guard = b_view.map()?;
        let a_raw = a_guard.host::<T>()?;
        let b_raw = b_guard.host::<T>()?;
        provide(e, |exec, mut work| {
            run_workspace(&mut work, exec, |exec, workspace| {
                tlinalg::triangular_solve::triangular_solve_into(
                    Provider::TriangularSolve,
                    a_raw,
                    b_raw,
                    flags,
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

impl Op for TriangularSolve {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a, b] = x else {
            return Err(Error::Shape);
        };
        let n = square(cx, a)?;
        if a.dtype != b.dtype {
            return Err(Error::Unsupported);
        }
        if a.dims.len() != b.dims.len() {
            return Err(Error::Shape);
        }
        cx.same(b.dims[(self.side == Side::Right) as usize], n)?;
        same_batch(cx, &a.dims[2..], &b.dims[2..])?;
        y.push_like(b);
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
