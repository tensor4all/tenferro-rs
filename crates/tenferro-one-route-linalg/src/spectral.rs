//! Singular values and vectors, eigenvalues and eigenvectors of Hermitian
//! matrices.

use std::mem::MaybeUninit;

use strided_view::RawStridedRef;
use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::{DType, View},
};
use tlinalg::Op as Provider;

use crate::{
    error::failed,
    kernel::{
        batch_of, in_place_view, matrix, min_extent, overwrite_only, provide, push_matrix,
        push_vector, real, run, run_with_parts, run_workspace, square, written, Kernel, Scalar,
        Slots, Source,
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

type SvdSlots<'s, T> = (
    &'s mut [MaybeUninit<T>],
    &'s mut [MaybeUninit<<T as Scalar>::RealElement>],
    &'s mut [MaybeUninit<T>],
);

impl Svd {
    /// Factors matrices that are read in place and have elements. It writes every
    /// element of the outputs.
    #[inline(always)]
    fn factor<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: View<'_>,
        (m, n, batch): (usize, usize, usize),
        (u, s, vh): SvdSlots<'_, T>,
    ) -> Result<(), Error> {
        let guard = a.map()?;
        let raw = guard.host::<T>()?;
        let full = self.shape == SvdShape::Full;
        provide(e, |exec, mut work| {
            run_workspace(&mut work, exec, |exec, workspace| {
                tlinalg::svd::svd_into(Provider::Svd, raw, full, u, s, vh, workspace, exec)
            })?;
            if self.gauge == VectorGauge::CanonicalPivot {
                // SAFETY: the provider wrote every element of its outputs.
                let (u, vh) = unsafe { (written(u), written(vh)) };
                let k = m.min(n);
                tlinalg::gauge::svd_canonical_pivot(Provider::Svd, u, vh, m, k, n, batch, exec)
                    .map_err(failed)?;
            }
            Ok(())
        })
    }

    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        u: &mut Target<'_>,
        s: &mut Target<'_>,
        vh: &mut Target<'_>,
    ) -> Result<(), Error> {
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
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                tlinalg::svd::svd_into(
                    Provider::Svd,
                    a,
                    full,
                    u.slots(),
                    s.slots(),
                    vh.slots(),
                    workspace,
                    exec,
                )?;
                Ok(())
            })?;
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
        let Some(view) = in_place_view(a) else {
            return self.host_copied::<T>(e, a, u, s, vh);
        };
        let [m, n, batch @ ..] = view.layout().dims() else {
            return Err(Error::Shape);
        };
        let (m, n, batch) = (*m, *n, batch_of(batch));
        let nonempty = m > 0 && n > 0 && batch > 0;
        if nonempty && u.is_fresh() && s.is_fresh() && vh.is_fresh() {
            // The usual call, without `Slots`: three of them cost about 10 ns.
            let mut u = u.acquire_fresh::<T>()?;
            let mut s = s.acquire_fresh::<T::RealElement>()?;
            let mut vh = vh.acquire_fresh::<T>()?;
            let outputs = (u.as_mut_slice(), s.as_mut_slice(), vh.as_mut_slice());
            self.factor(e, view, (m, n, batch), outputs)?;
            // SAFETY (K2): the provider succeeded, so every element is written.
            unsafe {
                u.finish();
                s.finish();
                vh.finish();
            }
            return Ok(());
        }
        let mut u = Slots::<T>::new(u)?;
        let mut s = Slots::<T::RealElement>::new(s)?;
        let mut vh = Slots::<T>::new(vh)?;
        if !nonempty {
            u.write_identity(m);
            s.write_none();
            vh.write_identity(n);
            return Ok(());
        }
        let outputs = (u.slots(), s.slots(), vh.slots());
        self.factor(e, view, (m, n, batch), outputs)?;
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
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        if self.shape == SvdShape::Full && self.gauge != VectorGauge::Raw {
            return Err(Error::Unsupported);
        }
        let k = min_extent(cx, m, n)?;
        let (left, right) = match self.shape {
            SvdShape::Thin => (k, k),
            SvdShape::Full => (m, n),
        };
        push_matrix(y, a, m, left);
        push_vector(y, a, k, real(a.dtype)?);
        push_matrix(y, a, right, n);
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

impl Svdvals {
    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        s: &mut Target<'_>,
    ) -> Result<(), Error> {
        let mut a = Source::new(a)?;
        let mut s = Slots::<T::RealElement>::new(s)?;
        if a.is_empty() {
            s.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                tlinalg::svd::svd_values_into(Provider::SvdValues, a, s.slots(), workspace, exec)?;
                Ok(())
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { s.finish() };
        Ok(())
    }
}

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
        let Some(view) = in_place_view(a) else {
            return self.host_copied::<T>(e, a, s);
        };
        let [m, n, batch @ ..] = view.layout().dims() else {
            return Err(Error::Shape);
        };
        let mut s = Slots::<T::RealElement>::new(s)?;
        if *m == 0 || *n == 0 || batch_of(batch) == 0 {
            s.write_none();
            return Ok(());
        }
        let guard = view.map()?;
        let raw = guard.host::<T>()?;
        provide(e, |exec, mut work| {
            run_workspace(&mut work, exec, |exec, workspace| {
                tlinalg::svd::svd_values_into(Provider::SvdValues, raw, s.slots(), workspace, exec)
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { s.finish() };
        Ok(())
    }
}

impl Op for Svdvals {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        let k = min_extent(cx, m, n)?;
        push_vector(y, a, k, real(a.dtype)?);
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

/// The operand as the provider reads a Hermitian matrix: from its lower
/// triangle. The upper triangle of a matrix is the lower one of its adjoint.
fn hermitian<'a>(a: &Operand<'a>, uplo: Uplo) -> Result<Source<'a>, Error> {
    let a = Source::new(a)?;
    match uplo {
        Uplo::Lower => Ok(a),
        Uplo::Upper => Ok(a.transposed()?.conjugated()),
    }
}

/// Checks whether a Hermitian operand can be read in place (with axes 0 and 1
/// transposed on the stack when `uplo == Uplo::Upper`).
#[inline]
fn hermitian_in_place_view<'a, T: Scalar>(
    a: &Operand<'a>,
    uplo: Uplo,
) -> Option<tenferro_core::tensor::View<'a>> {
    let Operand::Read { view, conj } = *a else {
        return None;
    };
    let is_complex = matches!(T::TYPE, DType::C32 | DType::C64);
    let effective_conj = (conj && is_complex) ^ (uplo == Uplo::Upper && is_complex);
    if effective_conj {
        return None;
    }
    let layout = view.layout();
    if uplo == Uplo::Upper && layout.dims().len() > 8 {
        return None;
    }
    if layout.strides().iter().any(|&stride| stride < 0) {
        return None;
    }
    Some(view)
}

/// Runs `f` with `raw` transposed along axes 0 and 1 when `uplo == Uplo::Upper`,
/// using stack-only metadata for rank <= 8 without constructing a `Layout`.
#[inline]
fn with_hermitian_raw<T: Scalar, R>(
    raw: RawStridedRef<'_, T>,
    uplo: Uplo,
    f: impl FnOnce(RawStridedRef<'_, T>) -> Result<R, Error>,
) -> Result<R, Error> {
    if uplo == Uplo::Lower {
        return f(raw);
    }
    let rank = raw.dims().len();
    if rank <= 8 {
        let mut dims = [0_usize; 8];
        let mut strides = [0_isize; 8];
        dims[..rank].copy_from_slice(raw.dims());
        strides[..rank].copy_from_slice(raw.strides());
        dims.swap(0, 1);
        strides.swap(0, 1);
        // INVARIANT: swapping axes 0 and 1 preserves the set of reachable indices
        // of the validated `raw` descriptor, and `rank <= 8`.
        // SAFETY: every reachable index lies inside `raw.data()`.
        let transposed = unsafe {
            RawStridedRef::new_unchecked(raw.data(), &dims[..rank], &strides[..rank], raw.offset())
        };
        return f(transposed);
    }
    let mut dims = raw.dims().to_vec();
    let mut strides = raw.strides().to_vec();
    dims.swap(0, 1);
    strides.swap(0, 1);
    // INVARIANT: swapping axes 0 and 1 preserves the set of reachable indices
    // of the validated `raw` descriptor.
    // SAFETY: every reachable index lies inside `raw.data()`.
    let transposed =
        unsafe { RawStridedRef::new_unchecked(raw.data(), &dims, &strides, raw.offset()) };
    f(transposed)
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

impl Eigh {
    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        w: &mut Target<'_>,
        v: &mut Target<'_>,
    ) -> Result<(), Error> {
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
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                tlinalg::eigh::eigh_into(Provider::Eigh, a, w.slots(), v.slots(), workspace, exec)?;
                Ok(())
            })?;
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
        let Some(view) = hermitian_in_place_view::<T>(a, self.uplo) else {
            return self.host_copied::<T>(e, a, w, v);
        };
        let [n, _, batch @ ..] = view.layout().dims() else {
            return Err(Error::Shape);
        };
        let (n, batch) = (*n, batch_of(batch));
        let mut w = Slots::<T::RealElement>::new(w)?;
        let mut v = Slots::<T>::new(v)?;
        if n == 0 || batch == 0 {
            w.write_none();
            v.write_none();
            return Ok(());
        }
        let guard = view.map()?;
        let raw = guard.host::<T>()?;
        with_hermitian_raw(raw, self.uplo, |raw| {
            provide(e, |exec, mut work| {
                run_workspace(&mut work, exec, |exec, workspace| {
                    tlinalg::eigh::eigh_into(
                        Provider::Eigh,
                        raw,
                        w.slots(),
                        v.slots(),
                        workspace,
                        exec,
                    )
                })?;
                if self.gauge == VectorGauge::CanonicalPivot {
                    // SAFETY: the provider wrote every element of its outputs.
                    let v = unsafe { v.written() };
                    tlinalg::gauge::eigh_canonical_pivot(Provider::Eigh, v, n, batch, exec)
                        .map_err(failed)?;
                }
                Ok(())
            })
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
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let n = square(cx, a)?;
        push_vector(y, a, n, real(a.dtype)?);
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

impl Eigvalsh {
    #[cold]
    #[inline(never)]
    fn host_copied<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        a: &Operand<'_>,
        w: &mut Target<'_>,
    ) -> Result<(), Error> {
        let mut a = hermitian(a, self.uplo)?;
        let mut w = Slots::<T::RealElement>::new(w)?;
        if a.is_empty() {
            w.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                let a = a.read::<T>(copied, exec)?;
                tlinalg::eigh::eigh_values_into(
                    Provider::EighValues,
                    a,
                    w.slots(),
                    workspace,
                    exec,
                )?;
                Ok(())
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { w.finish() };
        Ok(())
    }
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
        let Some(view) = hermitian_in_place_view::<T>(a, self.uplo) else {
            return self.host_copied::<T>(e, a, w);
        };
        let [n, _, batch @ ..] = view.layout().dims() else {
            return Err(Error::Shape);
        };
        let mut w = Slots::<T::RealElement>::new(w)?;
        if *n == 0 || batch_of(batch) == 0 {
            w.write_none();
            return Ok(());
        }
        let guard = view.map()?;
        let raw = guard.host::<T>()?;
        with_hermitian_raw(raw, self.uplo, |raw| {
            provide(e, |exec, mut work| {
                run_workspace(&mut work, exec, |exec, workspace| {
                    tlinalg::eigh::eigh_values_into(
                        Provider::EighValues,
                        raw,
                        w.slots(),
                        workspace,
                        exec,
                    )
                })
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { w.finish() };
        Ok(())
    }
}

impl Op for Eigvalsh {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let n = square(cx, a)?;
        push_vector(y, a, n, real(a.dtype)?);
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
