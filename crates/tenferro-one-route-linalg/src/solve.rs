//! Cholesky, and the solution of linear and triangular systems.

use strided_view::{RawStridedMut, RawStridedRef};
use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Alias, Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::TensorError,
};
use tlinalg::{triangular_solve::TriangularSolveFlags, Op as Provider};

use crate::{
    error::failed,
    kernel::{
        assume_init, count, elements, in_place, overwrite_only, part, provide, run, same_batch,
        scratch, square, Axes, Kernel, Scalar, Slots, Source,
    },
    options::{Diag, MatOp, Side, Uplo},
};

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
            let bytes = tlinalg::cholesky::cholesky_workspace::<T>(n, batch, exec);
            let slots = factor.slots();
            let len = slots.len();
            let lower = match self.uplo {
                Uplo::Lower => 0,
                Uplo::Upper => part::<T>(len)?,
            };
            let parts = [copied, lower];
            let ([copied, lower], workspace) = scratch(&mut work, parts, bytes.map_err(failed)?)?;
            let a = a.read::<T>(copied, exec)?;
            let op = Provider::Cholesky;
            if self.uplo == Uplo::Lower {
                return tlinalg::cholesky::cholesky_into(op, a, slots, workspace, exec)
                    .map_err(failed);
            }
            let lower = elements::<T>(lower, len)?;
            tlinalg::cholesky::cholesky_into(op, a, lower, workspace, exec).map_err(failed)?;
            // SAFETY: the provider wrote every element.
            let lower = unsafe { assume_init(lower) };
            let dims = [n, n, batch];
            let (rows, matrices) = (n as isize, (n * n) as isize);
            let (by_row, by_column) = ([rows, 1, matrices], [1, rows, matrices]);
            let adjoint = RawStridedRef::new(lower, &dims, &by_row, 0);
            let upper = RawStridedMut::new(slots, &dims, &by_column, 0);
            strided_basic::replay_map_raw_uninit(
                &mut upper.map_err(TensorError::from)?,
                &adjoint.map_err(TensorError::from)?,
                |value: T| value.conjugate(),
                exec.token(),
            )
            .map_err(TensorError::from)?;
            Ok(())
        })?;
        // SAFETY (K2): the provider, or the copy of its result, wrote every
        // element.
        unsafe { factor.finish() };
        Ok(())
    }
}

impl Op for Cholesky {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        square(cx, a)?;
        y.push_like(a);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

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
        let mut a = Source::new(a)?;
        // The rest of the shape is that of the matrices.
        let mut dims: Axes<usize> = a.dims().iter().copied().collect();
        dims[1] = if x.layout().dims().len() < dims.len() {
            1
        } else {
            x.layout().dims()[1]
        };
        let (n, nrhs) = (dims[0], dims[1]);
        if let Operand::Read { view, .. } = b {
            if !view.layout().is_contiguous() {
                e.count_packed(count(view.layout()));
            }
        }
        x.load(*b, |values: &mut [T]| {
            if values.is_empty() {
                return Ok(());
            }
            let batch = dims[2..].iter().product();
            let mut stride = 1;
            let strides: Axes<isize> = dims
                .iter()
                .map(|&dim| {
                    let next = stride * dim as isize;
                    std::mem::replace(&mut stride, next)
                })
                .collect();
            let values =
                RawStridedMut::new(values, &dims, &strides, 0).map_err(TensorError::from)?;
            provide(e, |exec, mut work| {
                let copied = a.plan::<T>()?;
                work.count_packed(a.copies());
                let bytes =
                    tlinalg::lu::lu_solve_workspace::<T>(n, nrhs, self.transpose, batch, exec);
                let ([copied], workspace) = scratch(&mut work, [copied], bytes.map_err(failed)?)?;
                let a = a.read::<T>(copied, exec)?;
                let op = Provider::Solve;
                tlinalg::lu::solve_into(op, a, None, values, self.transpose, workspace, exec)
                    .map_err(failed)
            })
        })
    }
}

impl Op for Solve {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        linear_system(cx, x, y)
    }

    fn aliases(&self) -> &[Alias] {
        const { &in_place(1) }
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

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
        let (n, _, batch) = a.matrices()?;
        let (rows, columns, _) = b.matrices()?;
        let flags = TriangularSolveFlags {
            left_side: self.side == Side::Left,
            lower: self.uplo == Uplo::Lower,
            transpose_a: self.op != MatOp::None,
            unit_diagonal: self.diag == Diag::Unit,
        };
        provide(e, |exec, mut work| {
            let parts = [a.plan::<T>()?, b.plan::<T>()?];
            work.count_packed(a.copies() + b.copies());
            let bytes = tlinalg::triangular_solve::triangular_solve_workspace::<T>(
                n, rows, columns, flags, batch, exec,
            );
            let ([a_copy, b_copy], workspace) = scratch(&mut work, parts, bytes.map_err(failed)?)?;
            tlinalg::triangular_solve::triangular_solve_into(
                Provider::TriangularSolve,
                a.read::<T>(a_copy, exec)?,
                b.read::<T>(b_copy, exec)?,
                flags,
                x.slots(),
                workspace,
                exec,
            )
            .map_err(failed)
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { x.finish() };
        Ok(())
    }
}

impl Op for TriangularSolve {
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

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}
