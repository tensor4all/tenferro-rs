//! The outer product of two vectors.

use strided_view::{StridedView, StridedViewMut};
use tenferro_core::{
    engine::{EngineTarget, Execution},
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::TensorError,
};

use crate::kernel::{provide, real, run, run_with_parts, Kernel, Scalar, Slots, Source};

/// Outer product `y[i, j] = a[i] b[j]` of the vectors `a` (`[m]`) and `b`
/// (`[n]`), as a matrix `[m, n]`.
///
/// Neither vector is conjugated, unless the caller sets the flag of the
/// operand. The destination may be overwritten or combined.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_one_route_linalg::Outer;
/// let a = Tensor::new([2], &[1.0, 2.0])?;
/// let b = Tensor::new([2], &[3.0, 4.0])?;
/// let y = apply(&Outer, &mut tenferro_cpu::one_route::serial(), [&a, &b])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), [3.0, 6.0, 4.0, 8.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Outer;

impl Kernel for Outer {
    fn host<T: Scalar>(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let ([a, b], [y]) = (x, y) else {
            return Err(Error::Shape);
        };
        let (mut a, mut b) = (Source::new(a)?, Source::new(b)?);
        let (&[m], &[n]) = (a.dims(), b.dims()) else {
            return Err(Error::Shape);
        };
        let mut y = Slots::<T>::new(y)?;
        if m == 0 || n == 0 {
            y.write_none();
            return Ok(());
        }
        provide(e, |exec, mut work| {
            // A conjugate or reversed vector is copied, which costs little
            // next to the product.
            let parts = [a.plan::<T>()?, b.plan::<T>()?];
            work.count_packed(a.copies() + b.copies());
            run_with_parts(&mut work, exec, parts, |exec, [a_copy, b_copy], _| {
                let (a, b) = (a.read::<T>(a_copy, exec)?, b.read::<T>(b_copy, exec)?);
                let mut product = || {
                    let a = StridedView::<T>::new(a.data(), a.dims(), a.strides(), a.offset())?;
                    let b = StridedView::<T>::new(b.data(), b.dims(), b.strides(), b.offset())?;
                    let mut y = StridedViewMut::new(y.slots(), &[m, n], &[1, m as isize], 0)?;
                    let exec = exec.token();
                    strided_basic::batched_outer_product_into_uninit(&mut y, &a, &b, 1, 1, exec)
                };
                product().map_err(|error| Error::from(TensorError::from(error)))?;
                Ok(())
            })
        })?;
        // SAFETY (K2): the product wrote every element.
        unsafe { y.finish() };
        Ok(())
    }
}

impl Op for Outer {
    #[inline]
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [a, b] = x else {
            return Err(Error::Shape);
        };
        real(a.dtype)?;
        if a.dtype != b.dtype {
            return Err(Error::Unsupported);
        }
        let (&[m], &[n]) = (&a.dims[..], &b.dims[..]) else {
            return Err(Error::Shape);
        };
        y.push(Meta::new(a.dtype, [m, n][..].into()));
        Ok(())
    }

    #[inline]
    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        // Unlike the other ops here this one has the combine modes in its
        // contract; the entry combines a staged product.
        if !target.is_host() {
            Support::Unsupported
        } else if y.iter().all(TargetMeta::is_compact_overwrite) {
            Support::Native
        } else {
            Support::WithTemporary
        }
    }

    #[inline]
    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run(self, call)
    }
}
