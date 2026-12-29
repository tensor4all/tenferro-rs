use std::mem::MaybeUninit;

mod arc;
mod intrusive;

use crate::tensor::{DType, Element, TensorError};

/// Caller-owned cache for native host tensor allocations.
///
/// Retains at most one idle allocation up to the requested byte limit,
/// including its block metadata. Live tensors remain usable after the pool is
/// dropped.
///
/// `HostPool::new` uses the `Arc<Block>` pool: the last handle discovers with
/// `Arc::get_mut` that it is alone and returns the whole `Arc` with its aligned
/// block to the pool. `HostPool::new_intrusive` keeps the earlier intrusive
/// reference-count pool for the comparison measurement.
///
/// # Examples
/// ```
/// use tenferro_core::{storage::HostPool, tensor::Tensor};
/// let pool = HostPool::new(4096);
/// let tensor = Tensor::new_in([2], &[1_i32, 2], &pool).unwrap();
/// drop(pool);
/// assert!(tensor.map().is_ok());
/// ```
#[derive(Clone)]
pub struct HostPool(PoolImpl);

#[derive(Clone)]
enum PoolImpl {
    Arc(arc::HostPool),
    Intrusive(intrusive::HostPool),
}

impl HostPool {
    /// Creates an empty cache with the given retention limit in bytes.
    ///
    /// # Examples
    /// ```
    /// let pool = tenferro_core::storage::HostPool::new(4096);
    /// ```
    pub fn new(max_bytes: usize) -> Self {
        Self(PoolImpl::Arc(arc::HostPool::new(max_bytes)))
    }

    /// Creates the earlier intrusive-count cache for the comparison harness.
    ///
    /// # Examples
    /// ```
    /// let pool = tenferro_core::storage::HostPool::new_intrusive(4096);
    /// ```
    pub fn new_intrusive(max_bytes: usize) -> Self {
        Self(PoolImpl::Intrusive(intrusive::HostPool::new(max_bytes)))
    }
}

pub(crate) struct Native(NativeImpl);

enum NativeImpl {
    Arc(arc::Native),
    Intrusive(intrusive::Native),
}

impl Native {
    pub(crate) fn copy<T: Element>(
        values: &[T],
        pool: Option<&HostPool>,
    ) -> Result<Self, TensorError> {
        Ok(Self(match pool.map(|pool| &pool.0) {
            Some(PoolImpl::Intrusive(pool)) => {
                NativeImpl::Intrusive(intrusive::Native::copy(values, Some(pool))?)
            }
            Some(PoolImpl::Arc(pool)) => NativeImpl::Arc(arc::Native::copy(values, Some(pool))?),
            None => NativeImpl::Arc(arc::Native::copy(values, None)?),
        }))
    }

    pub(crate) fn uninit_dyn(
        dtype: DType,
        len: usize,
        pool: Option<&HostPool>,
    ) -> Result<Self, TensorError> {
        Ok(Self(match pool.map(|pool| &pool.0) {
            Some(PoolImpl::Intrusive(pool)) => {
                NativeImpl::Intrusive(intrusive::Native::uninit_dyn(dtype, len, Some(pool))?)
            }
            Some(PoolImpl::Arc(pool)) => {
                NativeImpl::Arc(arc::Native::uninit_dyn(dtype, len, Some(pool))?)
            }
            None => NativeImpl::Arc(arc::Native::uninit_dyn(dtype, len, None)?),
        }))
    }

    pub(crate) fn is_unique(&self) -> bool {
        match &self.0 {
            NativeImpl::Arc(owner) => owner.is_unique(),
            NativeImpl::Intrusive(owner) => owner.is_unique(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        match &self.0 {
            NativeImpl::Arc(owner) => owner.len(),
            NativeImpl::Intrusive(owner) => owner.len(),
        }
    }

    pub(crate) fn payload_address(&self) -> usize {
        match &self.0 {
            NativeImpl::Arc(owner) => owner.payload_address(),
            NativeImpl::Intrusive(owner) => owner.payload_address(),
        }
    }

    pub(crate) fn as_unique_slice_mut<T: Element>(&mut self) -> Option<&mut [T]> {
        match &mut self.0 {
            NativeImpl::Arc(owner) => owner.as_unique_slice_mut::<T>(),
            NativeImpl::Intrusive(owner) => owner.as_unique_slice_mut::<T>(),
        }
    }

    pub(crate) fn as_maybe_uninit_mut<T: Element>(&mut self) -> Option<&mut [MaybeUninit<T>]> {
        match &mut self.0 {
            NativeImpl::Arc(owner) => owner.as_maybe_uninit_mut::<T>(),
            NativeImpl::Intrusive(owner) => owner.as_maybe_uninit_mut::<T>(),
        }
    }

    pub(crate) fn as_slice<T: Element>(&self) -> Option<&[T]> {
        match &self.0 {
            NativeImpl::Arc(owner) => owner.as_slice::<T>(),
            NativeImpl::Intrusive(owner) => owner.as_slice::<T>(),
        }
    }
}

impl Clone for Native {
    fn clone(&self) -> Self {
        Self(match &self.0 {
            NativeImpl::Arc(owner) => NativeImpl::Arc(owner.clone()),
            NativeImpl::Intrusive(owner) => NativeImpl::Intrusive(owner.clone()),
        })
    }
}
