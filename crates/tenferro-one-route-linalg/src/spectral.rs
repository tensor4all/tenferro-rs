//! Singular values and vectors, eigenvalues and eigenvectors of Hermitian
//! matrices.

use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
};
use tlinalg::Op as Provider;

use crate::{
    error::failed,
    kernel::{
        matrix, overwrite_only, provide, push_matrix, push_vector, real, run, scratch, square,
        Kernel, Scalar, Slots, Source,
    },
    options::{SvdShape, Uplo, VectorGauge},
};

/// Singular value decomposition `a = u diag(s) vh` of a batch of matrices
/// `[m, n, batch...]`.
///
/// With `k = min(m, n)` the outputs are `u` (`[m, k, batch...]`), the real `s`
/// (`[k, batch...]`, not increasing) and `vh` (`[k, n, batch...]`).
/// [`SvdShape::Full`] makes `u` and `vh` square; it has no gauge yet, so
/// [`VectorGauge::CanonicalPivot`] is then unsupported. A square factor of a
/// matrix without elements is the identity.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::Svd;
/// let a = Tensor::new([2, 2], &[0.0, 3.0, 4.0, 0.0])?;
/// let y = apply_outputs(&Svd::default(), &mut tenferro_cpu::one_route::serial(), [&a])?;
/// let s = y[1].map()?;
/// let s = s.host::<f64>()?.data().to_vec();
/// assert!((s[0] - 4.0).abs() < 1e-12 && (s[1] - 3.0).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Svd {
    /// Size of the singular factors.
    pub shape: SvdShape,
    /// Sign or phase of the singular vectors.
    pub gauge: VectorGauge,
}

impl Kernel for Svd {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [u, s, vh]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = Source::new(a)?;
        let (m, n, batch) = a.matrices()?;
        let mut u = Slots::<T>::new(u)?;
        let mut s = Slots::<T::RealElement>::new(s)?;
        let mut vh = Slots::<T>::new(vh)?;
        if a.is_empty() {
            // Thin factors have no elements then.
            u.write_identity(m);
            s.write_none();
            vh.write_identity(n);
            return Ok(());
        }
        let full = self.shape == SvdShape::Full;
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            let bytes = tlinalg::svd::svd_workspace::<T>(m, n, full, batch, exec);
            let ([copied], workspace) = scratch(&mut work, [copied], bytes.map_err(failed)?)?;
            let a = a.read::<T>(copied, exec)?;
            let (u_slots, s_slots, vh_slots) = (u.slots(), s.slots(), vh.slots());
            tlinalg::svd::svd_into(
                Provider::Svd,
                a,
                full,
                u_slots,
                s_slots,
                vh_slots,
                workspace,
                exec,
            )
            .map_err(failed)?;
            if self.gauge == VectorGauge::CanonicalPivot {
                // SAFETY: the provider wrote every element of its outputs.
                let (u, vh) = unsafe { (u.written(), vh.written()) };
                let k = m.min(n);
                tlinalg::gauge::svd_canonical_pivot(Provider::Svd, u, vh, m, k, n, batch, exec)
                    .map_err(failed)?;
            }
            Ok(())
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe {
            u.finish();
            s.finish();
            vh.finish();
        }
        Ok(())
    }
}

impl Op for Svd {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        if self.shape == SvdShape::Full && self.gauge != VectorGauge::Raw {
            return Err(Error::Unsupported);
        }
        let k = cx.min(m, n)?;
        let (left, right) = match self.shape {
            SvdShape::Thin => (k, k),
            SvdShape::Full => (m, n),
        };
        push_matrix(y, a, m, left);
        push_vector(y, a, k, real(a.dtype)?);
        push_matrix(y, a, right, n);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

/// Singular values `[min(m, n), batch...]` of a batch of matrices
/// `[m, n, batch...]`, real and not increasing.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Svdvals;
/// let a = Tensor::new([1, 2], &[3.0, 4.0])?;
/// let s = apply(&Svdvals, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert!((s.map()?.host::<f64>()?.data()[0] - 5.0).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Svdvals;

impl Kernel for Svdvals {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [s]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = Source::new(a)?;
        let (m, n, batch) = a.matrices()?;
        let mut s = Slots::<T::RealElement>::new(s)?;
        if a.is_empty() {
            s.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            let bytes = tlinalg::svd::svd_values_workspace::<T>(m, n, batch, exec);
            let ([copied], workspace) = scratch(&mut work, [copied], bytes.map_err(failed)?)?;
            let a = a.read::<T>(copied, exec)?;
            tlinalg::svd::svd_values_into(Provider::SvdValues, a, s.slots(), workspace, exec)
                .map_err(failed)
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { s.finish() };
        Ok(())
    }
}

impl Op for Svdvals {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        let k = cx.min(m, n)?;
        push_vector(y, a, k, real(a.dtype)?);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}

/// The operand as the provider reads a Hermitian matrix: from its lower
/// triangle. The upper triangle of a matrix is the lower one of its adjoint.
fn hermitian<'a>(a: &Operand<'a>, uplo: Uplo) -> Result<Source<'a>, Error> {
    let a = Source::new(a)?;
    match uplo {
        Uplo::Lower => Ok(a),
        Uplo::Upper => Ok(a.transposed()?.conjugated()),
    }
}

/// Eigendecomposition `a = v diag(w) v^H` of a batch of Hermitian matrices
/// `[n, n, batch...]`.
///
/// The outputs are the real eigenvalues `w` (`[n, batch...]`, not decreasing)
/// and the eigenvectors `v` (`[n, n, batch...]`), one in each column. Only the
/// triangle `uplo` is read.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::Eigh;
/// // The 9 is in the upper triangle and is not read.
/// let a = Tensor::new([2, 2], &[2.0, 1.0, 9.0, 2.0])?;
/// let y = apply_outputs(&Eigh::default(), &mut tenferro_cpu::one_route::serial(), [&a])?;
/// let w = y[0].map()?;
/// let w = w.host::<f64>()?.data().to_vec();
/// assert!((w[0] - 1.0).abs() < 1e-12 && (w[1] - 3.0).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Eigh {
    /// The triangle that is read.
    pub uplo: Uplo,
    /// Sign or phase of the eigenvectors.
    pub gauge: VectorGauge,
}

impl Kernel for Eigh {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [w, v]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = hermitian(a, self.uplo)?;
        let (n, _, batch) = a.matrices()?;
        let mut w = Slots::<T::RealElement>::new(w)?;
        let mut v = Slots::<T>::new(v)?;
        if a.is_empty() {
            w.write_none();
            v.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            let bytes = tlinalg::eigh::eigh_workspace::<T>(n, true, batch, exec);
            let ([copied], workspace) = scratch(&mut work, [copied], bytes.map_err(failed)?)?;
            let a = a.read::<T>(copied, exec)?;
            let (w, v_slots) = (w.slots(), v.slots());
            tlinalg::eigh::eigh_into(Provider::Eigh, a, w, v_slots, workspace, exec)
                .map_err(failed)?;
            if self.gauge == VectorGauge::CanonicalPivot {
                // SAFETY: the provider wrote every element of its outputs.
                let v = unsafe { v.written() };
                tlinalg::gauge::eigh_canonical_pivot(Provider::Eigh, v, n, batch, exec)
                    .map_err(failed)?;
            }
            Ok(())
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe {
            w.finish();
            v.finish();
        }
        Ok(())
    }
}

impl Op for Eigh {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let n = square(cx, a)?;
        push_vector(y, a, n, real(a.dtype)?);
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

/// Eigenvalues `[n, batch...]` of a batch of Hermitian matrices
/// `[n, n, batch...]`, real and not decreasing.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Eigvalsh;
/// let a = Tensor::new([2, 2], &[2.0, 1.0, 1.0, 2.0])?;
/// let w = apply(&Eigvalsh::default(), &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert!((w.map()?.host::<f64>()?.data()[1] - 3.0).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Eigvalsh {
    /// The triangle that is read.
    pub uplo: Uplo,
}

impl Kernel for Eigvalsh {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [w]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = hermitian(a, self.uplo)?;
        let (n, _, batch) = a.matrices()?;
        let mut w = Slots::<T::RealElement>::new(w)?;
        if a.is_empty() {
            w.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            let bytes = tlinalg::eigh::eigh_values_workspace::<T>(n, batch, exec);
            let ([copied], workspace) = scratch(&mut work, [copied], bytes.map_err(failed)?)?;
            let a = a.read::<T>(copied, exec)?;
            tlinalg::eigh::eigh_values_into(Provider::EighValues, a, w.slots(), workspace, exec)
                .map_err(failed)
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { w.finish() };
        Ok(())
    }
}

impl Op for Eigvalsh {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let n = square(cx, a)?;
        push_vector(y, a, n, real(a.dtype)?);
        Ok(())
    }

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        overwrite_only(target, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}
