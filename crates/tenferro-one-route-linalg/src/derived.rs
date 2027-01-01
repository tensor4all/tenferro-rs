//! Ops that the provider does not have, built from its factorisations: the
//! determinant, the inverses, and least squares.

use std::sync::Arc;

use cpueinsum::{
    tcontract::{
        api::{DType as PlanDType, DotGeneral, LayoutSpec, OperandSpec, Problem},
        FaerLimit, PlanConfig,
    },
    BinaryPlan, SliceAccumulationSource,
};
use num_complex::Complex64;
use num_traits::{Float, ToPrimitive, Zero};
use strided_view::{RawStridedMut, RawStridedRef};
use tcontract_exec::Exec;
use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::DType,
};
use tenferro_cpu::one_route::CpuExt;
use tlinalg::{
    householder::ReflectorShape, triangular_solve::TriangularSolveFlags, Op as Provider,
};

use crate::{
    error::LinalgError,
    kernel::{
        assume_init, compact_strides, elements, filled, identity, matrix, overwrite_only, part,
        provide, push_matrix, push_scalar, real, run, run_with_parts, same_batch, square,
        square_like, AttemptError, Bytes, Kernel, Scalar, Slots, Source,
    },
    product::Product,
};

/// Determinants `[batch...]` of a batch of matrices `[n, n, batch...]`.
///
/// The value is the product of the pivots of an LU with partial pivoting. The
/// product is exact, and its components are rounded to the dtype once, at the
/// end; so the errors of the value are those of the pivots. A singular matrix gives zero, one
/// of order zero gives one, and one of order one gives its element.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Det;
/// let a = Tensor::new([2, 2], &[1.0, 3.0, 2.0, 4.0])?;
/// let det = apply(&Det, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert!((det.map()?.host::<f64>()?.data()[0] + 2.0).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Det;

/// Factors a compact batch of matrices `[n, n, batch]` in place with partial
/// pivoting and returns the parities of the permutations. The two parts are for
/// `n * batch` pivot rows and for `batch` parities.
#[inline]
fn factor<'w, T: Scalar>(
    lu: &mut [T],
    n: usize,
    batch: usize,
    [pivots, parity]: [Bytes<'w>; 2],
    workspace: Bytes<'_>,
    exec: &mut Exec<'_>,
) -> Result<&'w [T], AttemptError> {
    let pivots = filled(pivots, n * batch, 0_i32)?;
    let parity = filled(parity, batch, T::ONE)?;
    let op = Provider::LuFactor;
    tlinalg::packed_lu::factor_into(op, n, n, lu, pivots, parity, workspace, exec)?;
    Ok(parity)
}

impl Kernel for Det {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [det]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = Source::new(a)?;
        let (n, _, batch) = a.matrices()?;
        let mut det = Slots::<T>::new(det)?;
        if a.is_empty() {
            // The empty product.
            det.write(|_| T::ONE);
            return Ok(());
        }
        // One product at a time.
        let limbs = Product::limbs::<T>(n);
        provide(e, |exec, mut work| {
            let parts = [
                a.plan_load::<T>()?,
                part::<i32>(n * batch)?,
                part::<T>(batch)?,
                part::<u64>(limbs)?,
            ];
            work.count_packed(a.rearranged());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [lu, pivots, parity, product], workspace| {
                    let lu = a.load::<T>(lu, exec)?;
                    if n == 1 {
                        for (slot, &x) in det.slots().iter_mut().zip(&*lu) {
                            slot.write(x);
                        }
                        return Ok(());
                    }
                    let parity = factor(lu, n, batch, [pivots, parity], workspace, exec)?;
                    let limbs = filled(product, limbs, 0_u64)?;
                    let factors = lu.chunks_exact(n * n).zip(parity);
                    for (slot, (lu, &parity)) in det.slots().iter_mut().zip(factors) {
                        let mut product = Product::new(parity, limbs);
                        lu.iter().step_by(n + 1).for_each(|&u| product.times(u));
                        slot.write(product.finish());
                    }
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): there is one matrix for each element, and the loop wrote
        // the determinant of every matrix.
        unsafe { det.finish() };
        Ok(())
    }
}

impl Op for Det {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        square(cx, a)?;
        push_scalar(y, a, a.dtype);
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

/// Sign and logarithm of the determinants of a batch of matrices
/// `[n, n, batch...]`.
///
/// The outputs are `sign` (`[batch...]`, of the dtype of the matrix) and the real
/// `logabsdet` (`[batch...]`), so that the determinant is
/// `sign * exp(logabsdet)`. The logarithm is finite also where the determinant
/// itself leaves the range of the dtype. The sign is 1 or -1 for a real matrix
/// and a number of modulus one for a complex one. A singular matrix has the sign
/// zero and the logarithm negative infinity; one of order zero has one and zero.
///
/// Both come from the pivots of an LU with partial pivoting: the product of their
/// phases and the sum of the logarithms of their magnitudes, in `f64` for every
/// dtype.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply_outputs, tensor::Tensor};
/// use tenferro_one_route_linalg::Slogdet;
/// // The determinant is -1e400, which `f64` does not hold.
/// let a = Tensor::new([2, 2], &[0.0, 1e200, 1e200, 0.0])?;
/// let y = apply_outputs(&Slogdet, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert_eq!(y[0].map()?.host::<f64>()?.data(), [-1.0]);
/// let log = y[1].map()?.host::<f64>()?.data()[0];
/// assert!((log - 400.0 * 10.0_f64.ln()).abs() < 1e-9);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Slogdet;

/// `x / |x|` and `ln |x|`; zero has the phase zero.
fn polar<T: Scalar>(x: T) -> (Complex64, f64) {
    // A float always has a value in `f64`.
    let wide = |x: T::RealElement| x.to_f64().unwrap_or(f64::NAN);
    let re = wide(x.real());
    let Some(im) = x.imaginary().map(wide) else {
        let sign = if re == 0.0 { 0.0 } else { re.signum() };
        return (Complex64::new(sign, 0.0), re.abs().ln());
    };
    // The modulus of a finite number can overflow, and that of a subnormal one
    // has few digits. Relative to the larger part neither happens.
    let largest = re.abs().max(im.abs());
    let scale = if largest > 0.0 && largest.is_finite() {
        largest
    } else {
        1.0
    };
    let x = Complex64::new(re / scale, im / scale);
    let modulus = x.norm();
    let phase = if modulus == 0.0 { x } else { x / modulus };
    (phase, scale.ln() + modulus.ln())
}

impl Kernel for Slogdet {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [sign, log]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = Source::new(a)?;
        let (n, _, batch) = a.matrices()?;
        let mut sign = Slots::<T>::new(sign)?;
        let mut log = Slots::<T::RealElement>::new(log)?;
        if a.is_empty() {
            // The empty product.
            sign.write(|_| T::ONE);
            log.write(|_| T::RealElement::zero());
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let parts = [
                a.plan_load::<T>()?,
                part::<i32>(n * batch)?,
                part::<T>(batch)?,
            ];
            work.count_packed(a.rearranged());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [lu, pivots, parity], workspace| {
                    let lu = a.load::<T>(lu, exec)?;
                    let parity = factor(lu, n, batch, [pivots, parity], workspace, exec)?;
                    let outputs = sign.slots().iter_mut().zip(log.slots());
                    // Sequential: one logarithm for each row, next to the
                    // factorisation, which is cubic.
                    for ((sign, log), (lu, &parity)) in
                        outputs.zip(lu.chunks_exact(n * n).zip(parity))
                    {
                        let mut total = (polar(parity).0, 0.0);
                        for &u in lu.iter().step_by(n + 1) {
                            let (phase, log) = polar(u);
                            total = (total.0 * phase, total.1 + log);
                        }
                        let (phase, sum) = total;
                        sign.write(T::of_parts(T::nearest(phase.re), T::nearest(phase.im)));
                        log.write(T::nearest(sum));
                    }
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): there is one matrix for each element, and the loop wrote
        // both results of every matrix.
        unsafe {
            sign.finish();
            log.finish();
        }
        Ok(())
    }
}

impl Op for Slogdet {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        square(cx, a)?;
        push_scalar(y, a, a.dtype);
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

/// Inverses of a batch of matrices `[n, n, batch...]`.
///
/// This solves `a x = 1` as [`Solve`](crate::Solve) does. To solve a system,
/// use that op: it is faster and more accurate than a product with the inverse.
/// An exactly singular matrix is
/// [`LinalgError::Singular`](crate::LinalgError::Singular).
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Inv;
/// let a = Tensor::new([2, 2], &[2.0, 0.0, 0.0, 4.0])?;
/// let inverse = apply(&Inv, &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert_eq!(inverse.map()?.host::<f64>()?.data(), [0.5, 0.0, 0.0, 0.25]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Inv;

impl Kernel for Inv {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [inverse]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = Source::new(a)?;
        let (n, _, _) = a.matrices()?;
        let mut inverse = Slots::<T>::new(inverse)?;
        if a.is_empty() {
            inverse.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let copied = a.plan::<T>()?;
            work.count_packed(a.copies());
            run_with_parts(&mut work, exec, [copied], |exec, [copied], workspace| {
                for (index, slot) in inverse.slots().iter_mut().enumerate() {
                    slot.write(identity(n, index));
                }
                // SAFETY: the loop wrote every element.
                let values = unsafe { inverse.written() };
                let a = a.read::<T>(copied, exec)?;
                let strides = compact_strides(a.dims());
                // INVARIANT: `inverse` is compact and has the extents of `a`.
                // SAFETY: every reachable index lies in `values`.
                let out = unsafe { RawStridedMut::new_unchecked(values, a.dims(), &strides, 0) };
                let op = Provider::Solve;
                match tlinalg::lu::solve_into(op, a, None, out, false, workspace, exec) {
                    Err(tlinalg::Error::Singular { .. }) => Err(AttemptError::Other(
                        LinalgError::Singular { op: "inv" }.into(),
                    )),
                    other => Ok(other?),
                }
            })
        })?;
        // SAFETY (K2): the provider succeeded, so every element is written.
        unsafe { inverse.finish() };
        Ok(())
    }
}

impl Op for Inv {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        square_like(cx, x, y)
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

/// Moore-Penrose inverses `[n, m, batch...]` of a batch of matrices
/// `[m, n, batch...]`, through the thin SVD.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Pinv;
/// let a = Tensor::new([1, 2], &[3.0, 4.0])?;
/// let y = apply(&Pinv::default(), &mut tenferro_cpu::one_route::serial(), [&a])?;
/// assert_eq!(y.layout().dims(), [2, 1]);
/// assert!((y.map()?.host::<f64>()?.data()[0] - 0.12).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Pinv {
    /// A singular value counts as zero unless it is greater than `rtol` times
    /// the largest one of its matrix. The default is the machine epsilon times
    /// `max(m, n)`. The value must be finite; a negative one acts as zero.
    pub rtol: Option<f64>,
}

/// The product `conj(vh)^T conj(u)^T` of compact batches `vh` (`[k, n, batch]`)
/// and `u` (`[m, k, batch]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ProductKey {
    dtype: PlanDType,
    m: usize,
    n: usize,
    batch: usize,
    threads: usize,
}

impl ProductKey {
    fn plan<T: Scalar>(self) -> Result<Arc<BinaryPlan<T>>, Error> {
        let Self { m, n, batch, .. } = self;
        let k = m.min(n);
        let compact = |rows: usize, columns: usize| {
            let strides = [1, rows as isize, (rows * columns) as isize];
            LayoutSpec::new(&[rows, columns, batch], &strides, 0).map(OperandSpec::new)
        };
        let mut config = PlanConfig::default();
        if self.threads == 1 {
            // A budget-one token uses the faer route where it applies; see
            // PERFORMANCE_TIPS.md, "Faer Integration".
            config.faer_limit = FaerLimit::NONE;
        }
        let plan = || {
            let problem = Problem::from_dot_general(
                self.dtype,
                compact(k, n).ok()?.conj(),
                compact(m, k).ok()?.conj(),
                compact(n, m).ok()?,
                &DotGeneral::new(&[0], &[1], &[2], &[2]),
            );
            BinaryPlan::new(&problem.ok()?, &config).ok()
        };
        plan().map(Arc::new).ok_or(Error::Unsupported)
    }
}

impl Kernel for Pinv {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a], [inverse]) = (x, y) else {
            return Err(Error::Shape);
        };
        let mut a = Source::new(a)?;
        let (m, n, batch) = a.matrices()?;
        let mut inverse = Slots::<T>::new(inverse)?;
        if a.is_empty() {
            inverse.write_none();
            return Ok(());
        }
        let k = m.min(n);
        let rtol = self.rtol.map_or_else(
            || T::RealElement::epsilon() * T::nearest(m.max(n) as f64),
            |rtol| T::nearest(rtol.max(0.0)),
        );
        let key = ProductKey {
            dtype: match T::TYPE {
                DType::F32 => PlanDType::F32,
                DType::F64 => PlanDType::F64,
                DType::C32 => PlanDType::C32,
                DType::C64 => PlanDType::C64,
                _ => return Err(Error::Unsupported),
            },
            m,
            n,
            batch,
            threads: e.cpu().map_or(1, |cpu| cpu.threads()),
        };
        let plan = e.plan(key, || key.plan::<T>())?;
        provide(e, |exec, mut work| {
            let parts = [
                a.plan::<T>()?,
                part::<T>(m * k * batch)?,
                part::<T::RealElement>(k * batch)?,
                part::<T>(k * n * batch)?,
            ];
            work.count_packed(a.copies());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [copied, u, s, vh], workspace| {
                    let a = a.read::<T>(copied, exec)?;
                    let u = elements::<T>(u, m * k * batch)?;
                    let s = elements::<T::RealElement>(s, k * batch)?;
                    let vh = elements::<T>(vh, k * n * batch)?;
                    tlinalg::svd::svd_into(Provider::Svd, a, false, u, s, vh, workspace, exec)?;
                    // SAFETY: the provider wrote every element of its outputs.
                    let (u, s, vh) = unsafe {
                        let u = &mut *(std::ptr::from_mut(u) as *mut [T]);
                        (u, assume_init(s), assume_init(vh))
                    };
                    // Sequential: one multiplication for each element of `u`, next to
                    // the decomposition and the product, which are cubic.
                    for (u, s) in u.chunks_exact_mut(m * k).zip(s.chunks_exact(k)) {
                        let largest = s.iter().copied().fold(
                            T::RealElement::zero(),
                            strided_basic::nan_propagating_maximum,
                        );
                        for (column, &s) in u.chunks_exact_mut(m).zip(s) {
                            let factor = if s > rtol * largest {
                                s.recip()
                            } else {
                                T::RealElement::zero()
                            };
                            column.iter_mut().for_each(|u| *u = u.scaled(factor));
                        }
                    }
                    let (absent, y) = (SliceAccumulationSource::Absent, inverse.slots());
                    plan.execute_uninit_slices(
                        exec,
                        T::ONE,
                        (vh, 0),
                        (u, 0),
                        T::default(),
                        absent,
                        (y, 0),
                    )
                    .map_err(|error| Error::Device(error.to_string()))?;
                    Ok(())
                },
            )
        })?;
        // SAFETY (K2): the product succeeded, so every element is written.
        unsafe { inverse.finish() };
        Ok(())
    }
}

impl Op for Pinv {
    #[inline]
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a] = x else {
            return Err(Error::Shape);
        };
        let (m, n) = matrix(a)?;
        if let Some(rtol) = self.rtol.filter(|rtol| !rtol.is_finite()) {
            return Err(LinalgError::InvalidArgument {
                op: "pinv",
                argument: "rtol",
                message: format!("must be finite, got {rtol}"),
            }
            .into());
        }
        push_matrix(y, a, n, m);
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

/// Least squares: the `x` (`[n, nrhs, batch...]`) that minimises `|a x - b|` for
/// matrices `a` (`[m, n, batch...]`, `m >= n`) and `b` (`[m, nrhs, batch...]`).
///
/// This solves `r x = q^H b` with the Householder QR of `a`, which must have
/// full column rank. A matrix with `|r_ii| <= eps max(m, n) max |r_jj|` is
/// [`LinalgError::Singular`](crate::LinalgError::Singular). The QR does not
/// pivot, so this does not find every matrix that lacks rank; [`Pinv`] solves
/// those.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Lstsq;
/// // The mean of three numbers.
/// let a = Tensor::new([3, 1], &[1.0, 1.0, 1.0])?;
/// let b = Tensor::new([3, 1], &[1.0, 2.0, 6.0])?;
/// let x = apply(&Lstsq, &mut tenferro_cpu::one_route::serial(), [&a, &b])?;
/// assert!((x.map()?.host::<f64>()?.data()[0] - 3.0).abs() < 1e-12);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Lstsq;

/// Whether `r` in a compact `m x n` state has a diagonal element that is
/// negligible next to the largest one. A diagonal with an element that is not
/// finite does not count: the solution then shows it.
fn lacks_rank<T: Scalar>(state: &[T], m: usize, n: usize) -> bool {
    let diagonal = || state.iter().step_by(m + 1).take(n).map(|r| r.modulus());
    let largest = diagonal().fold(T::RealElement::zero(), Float::max);
    let cutoff = T::RealElement::epsilon() * T::nearest(m as f64) * largest;
    diagonal().all(Float::is_finite) && diagonal().any(|r| r <= cutoff)
}

impl Kernel for Lstsq {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a, b], [x]) = (x, y) else {
            return Err(Error::Shape);
        };
        let (mut a, mut b) = (Source::new(a)?, Source::new(b)?);
        let ((m, n, batch), (_, nrhs, _)) = (a.matrices()?, b.matrices()?);
        let mut x = Slots::<T>::new(x)?;
        if a.is_empty() || nrhs == 0 {
            x.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            let parts = [
                a.plan_load::<T>()?,
                part::<T>(n * batch)?,
                b.plan_load::<T>()?,
            ];
            work.count_packed(a.rearranged() + b.rearranged());
            run_with_parts(
                &mut work,
                exec,
                parts,
                |exec, [state, coefficients, qh_b], workspace| {
                    let state = a.load::<T>(state, exec)?;
                    let coefficients = elements::<T>(coefficients, n * batch)?;
                    let op = Provider::HouseholderQr;
                    tlinalg::householder::compact_factor_into(
                        op,
                        m,
                        n,
                        batch,
                        state,
                        coefficients,
                        workspace,
                        exec,
                    )?;
                    // SAFETY: the provider wrote every coefficient.
                    let coefficients = unsafe { assume_init(coefficients) };
                    if state.chunks_exact(m * n).any(|r| lacks_rank(r, m, n)) {
                        return Err(Error::from(LinalgError::Singular { op: "lstsq" }).into());
                    }
                    let qh_b = b.load::<T>(qh_b, exec)?;
                    let shape = ReflectorShape {
                        rows: m,
                        a_cols: n,
                        cols: nrhs,
                        k: n,
                    };
                    tlinalg::householder::apply_reflectors_into(
                        op,
                        shape,
                        batch,
                        state,
                        coefficients,
                        qh_b,
                        true,
                        workspace,
                        exec,
                    )?;
                    // The first `n` rows of `r` and of `q^H b`.
                    let (r_dims, b_dims) = ([n, n, batch], [n, nrhs, batch]);
                    let strides = |columns: usize| [1, m as isize, (m * columns) as isize];
                    let (r_strides, b_strides) = (strides(n), strides(nrhs));
                    // INVARIANT: `n <= m`, `state` has `m * n * batch` elements
                    // and `qh_b` has `m * nrhs * batch`.
                    // SAFETY: every reachable index lies in `state` / `qh_b`.
                    let (r, qh_b) = unsafe {
                        (
                            RawStridedRef::new_unchecked(&*state, &r_dims, &r_strides, 0),
                            RawStridedRef::new_unchecked(&*qh_b, &b_dims, &b_strides, 0),
                        )
                    };
                    let flags = TriangularSolveFlags {
                        left_side: true,
                        lower: false,
                        transpose_a: false,
                        unit_diagonal: false,
                    };
                    let op = Provider::TriangularSolve;
                    tlinalg::triangular_solve::triangular_solve_into(
                        op,
                        r,
                        qh_b,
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

impl Op for Lstsq {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a, b] = x else {
            return Err(Error::Shape);
        };
        let ((m, n), (rows, nrhs)) = (matrix(a)?, matrix(b)?);
        if a.dtype != b.dtype {
            return Err(Error::Unsupported);
        }
        cx.same(rows, m)?;
        cx.at_least(m, n)?;
        same_batch(cx, &a.dims[2..], &b.dims[2..])?;
        push_matrix(y, a, n, nrhs);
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
