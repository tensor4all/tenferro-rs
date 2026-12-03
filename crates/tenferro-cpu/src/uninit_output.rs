//! Public pooled uninitialized outputs for extension crates.

use std::mem::MaybeUninit;

use tenferro_cpu_basic::PooledUninitOutput;
use tenferro_tensor::{IntoShapeVec, Result, TypedTensor};

use crate::buffer_pool::{BufferPool, PoolScalar};

/// A compact, uninitialized output taken from a CPU engine's buffer pool.
///
/// Extension kernels that overwrite every element of their result use this
/// to avoid a zero-fill and a staging copy: the storage comes from the
/// engine's pool (a [`BufferPool`]) and returns to it when the finished tensor is dropped.
/// Until [`UninitOutput::assume_init`] is called, only `MaybeUninit` access
/// is exposed.
///
/// # Scalar types
///
/// `T` is bounded by [`PoolScalar`], the sealed trait of the scalar dtypes tenferro
/// pools for CPU execution. The types that satisfy it are `f32`, `f64`, `i32`, `i64`,
/// `bool`, [`num_complex::Complex32`] and [`num_complex::Complex64`]; the bound is
/// sealed, so no other type can be substituted.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::{BufferPool, UninitOutput};
/// let pool = BufferPool::new();
/// let mut out = UninitOutput::<f64>::new(&pool, vec![2, 2])?;
/// for slot in out.as_uninit_slice_mut() {
///     slot.write(1.5);
/// }
/// // SAFETY: the loop wrote every element.
/// let tensor = unsafe { out.assume_init() }?;
/// assert_eq!(tensor.as_slice()?, &[1.5; 4]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Debug)]
pub struct UninitOutput<T: PoolScalar>(PooledUninitOutput<T>);

impl<T: PoolScalar> UninitOutput<T> {
    /// Takes a compact column-major output of `shape` from `pool`.
    ///
    /// # Errors
    /// Returns [`tenferro_tensor::Error::Validation`] with
    /// `ValidationError::InvalidArgument` when the shape product or the compact
    /// stride arithmetic overflows, or [`tenferro_tensor::Error::BackendSource`]
    /// when the pool cannot reserve the requested bytes.
    pub fn new(pool: &BufferPool, shape: impl IntoShapeVec) -> Result<Self> {
        PooledUninitOutput::new(pool, shape).map(Self)
    }

    /// Borrows the storage, one slot per element in column-major order.
    pub fn as_uninit_slice_mut(&mut self) -> &mut [MaybeUninit<T>] {
        self.0.as_uninit_slice_mut()
    }

    /// Finishes the output as a tensor whose storage returns to the pool.
    ///
    /// # Safety
    /// Every element of the output must have been initialized.
    ///
    /// # Errors
    /// Returns [`tenferro_tensor::Error::Validation`] with
    /// `ValidationError::IntegerOverflow` when the compact column-major strides of
    /// the shape overflow `isize`, or `ValidationError::ShapeDataLengthMismatch`
    /// when the initialized element count disagrees with the shape product.
    pub unsafe fn assume_init(self) -> Result<TypedTensor<T>> {
        // SAFETY: forwarded caller contract.
        unsafe { self.0.assume_init_recycled() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_overwrite_reuses_pool_storage_without_staging() {
        let pool = BufferPool::new();
        let mut out = UninitOutput::<f32>::new(&pool, vec![3, 4]).unwrap();
        let ptr = out.as_uninit_slice_mut().as_ptr() as usize;
        for (i, slot) in out.as_uninit_slice_mut().iter_mut().enumerate() {
            slot.write(i as f32);
        }
        // SAFETY: all 12 elements written above.
        let tensor = unsafe { out.assume_init() }.unwrap();
        // The tensor owns the very allocation that was checked out.
        assert_eq!(tensor.as_slice().unwrap().as_ptr() as usize, ptr);
        assert_eq!(tensor.as_slice().unwrap()[11], 11.0);
        drop(tensor);
        // Dropping recycles into the pool: the next checkout reuses it.
        let mut again = UninitOutput::<f32>::new(&pool, vec![3, 4]).unwrap();
        assert_eq!(again.as_uninit_slice_mut().as_ptr() as usize, ptr);
    }
}
