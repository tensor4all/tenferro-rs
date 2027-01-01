//! Eigenvalues and eigenvectors of general matrices.

use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
};
use tlinalg::Op as Provider;

use crate::{
    error::failed,
    kernel::{
        complex, overwrite_only, provide, push_vector, run, run_with_parts, square, Kernel, Scalar,
        Slots, Source,
    },
};

/// Eigendecomposition `a v = v diag(w)` of a batch of general matrices
/// `[n, n, batch...]`.
///
/// The outputs are the eigenvalues `w` (`[n, batch...]`) and the right
/// eigenvectors `v` (`[n, n, batch...]`), one in each column. Both are complex,
/// also for a real matrix: `f32` gives `Complex32` and `f64` gives `Complex64`.
///
/// Every eigenvector has the 2-norm one. Its phase and the order of the
/// eigenvalues are those of the provider and not part of the contract. The two
/// eigenvalues of a conjugate pair of a real matrix are next to each other, the
/// one with the positive imaginary part first. The eigenvectors of a matrix that
/// cannot be diagonalised are linearly dependent, up to rounding.
///
/// A column without a direction, or with an element that is not finite, is
/// [`LinalgError::NonFinite`](crate::LinalgError::NonFinite). For a Hermitian
/// matrix use [`Eigh`](crate::Eigh).
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::Eig;
/// // A rotation by 90 degrees has the eigenvalues i and -i.
/// let a = Tensor::new([2, 2], &[0.0, 1.0, -1.0, 0.0])?;
/// let y = apply_outputs(&Eig, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// let w = y[0].map()?;
/// let w = w.host::<Complex64>()?.data().to_vec();
/// assert!((w[0] - Complex64::new(0.0, 1.0)).norm() < 1e-12);
/// assert!((w[1] - Complex64::new(0.0, -1.0)).norm() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Eig;

impl Kernel for Eig {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [w, v]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = Source::new(a)?;
        let (n, _, batch) = a.matrices()?;
        let mut w = Slots::<T::ComplexElement>::new(w)?;
        let mut v = Slots::<T::ComplexElement>::new(v)?;
        if a.is_empty() {
            w.write_none();
            v.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                tlinalg::eig::eig_into(Provider::Eig, a, w.slots(), v.slots(), workspace, exec)?;
                Ok(())
            })?;
            // SAFETY: the provider wrote every element of its outputs.
            let v = unsafe { v.written() };
            tlinalg::gauge::normalize_eig_vectors(Provider::Eig, v, n, batch, exec).map_err(failed)
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe {
            w.finish();
            v.finish();
        }
        Ok(())
    }
}

impl Op for Eig {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let n = square(cx, a)?;
        let dtype = complex(a.dtype)?;
        push_vector(y, a, n, dtype);
        y.push_like(a);
        if let Some(v) = y.last_mut() {
            v.dtype = dtype;
        }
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

/// Eigenvalues `[n, batch...]` of a batch of general matrices `[n, n, batch...]`.
///
/// They are complex, also for a real matrix, and in the order of the provider,
/// as those of [`Eig`]. No eigenvectors are computed. For Hermitian matrices use
/// [`Eigvalsh`](crate::Eigvalsh).
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Eigvals;
/// // The eigenvalues of a triangular matrix are on its diagonal.
/// let a = Tensor::new([2, 2], &[2.0, 0.0, 5.0, 3.0])?;
/// let w = apply(&Eigvals, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// let w = w.map()?;
/// let sum: Complex64 = w.host::<Complex64>()?.data().iter().sum();
/// assert!((sum - 5.0).norm() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Eigvals;

impl Kernel for Eigvals {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [w]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = Source::new(a)?;
        let mut w = Slots::<T::ComplexElement>::new(w)?;
        if a.is_empty() {
            w.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                let op = Provider::EigValues;
                tlinalg::eig::eig_values_into(op, a, w.slots(), workspace, exec)?;
                Ok(())
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { w.finish() };
        Ok(())
    }
}

impl Op for Eigvals {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let n = square(cx, a)?;
        push_vector(y, a, n, complex(a.dtype)?);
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
