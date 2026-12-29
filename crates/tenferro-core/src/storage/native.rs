use std::{
    alloc::{self, Layout},
    mem::ManuallyDrop,
    ptr::NonNull,
    sync::{Arc, Mutex, Weak},
};

use super::HostBlock;
use crate::tensor::{DType, Element, TensorError};

/// Caller-owned cache for native host tensor allocations.
#[derive(Clone)]
pub struct HostPool(Arc<Pool>);

struct Pool {
    idle: Mutex<Option<Arc<Block>>>,
    max_bytes: usize,
}

impl HostPool {
    pub fn new(max_bytes: usize) -> Self {
        Self(Arc::new(Pool {
            idle: Mutex::new(None),
            max_bytes,
        }))
    }
}

/// One 64-byte aligned payload allocation. The pool retains the whole
/// `Arc<Block>`, so a warm call reuses the `Arc` and its allocation.
struct Block {
    base: NonNull<u8>,
    layout: Layout,
    pool: Option<Weak<Pool>>,
}

// SAFETY: a Block owns an immutable allocation of `Send + Sync` element
// storage. Only shared reads or, through `Arc::get_mut`, exclusive access is
// exposed. The pool weak reference is thread-safe.
unsafe impl Send for Block {}
// SAFETY: as above.
unsafe impl Sync for Block {}

impl Drop for Block {
    fn drop(&mut self) {
        // SAFETY: the allocation was made with this exact layout and is no
        // longer reachable through any Native handle.
        unsafe { alloc::dealloc(self.base.as_ptr(), self.layout) };
    }
}

impl Block {
    fn retained_bytes(&self) -> usize {
        self.layout
            .size()
            .saturating_add(std::mem::size_of::<Block>() + 2 * std::mem::size_of::<usize>())
    }
}

/// Owned handle to a pooled native block.
///
/// The strong count of the `Arc` is the reference count of S2; see
/// [`super::is_unique`]. The last handle returns the whole `Arc` to its pool.
/// If two last handles drop at the same time, neither may see itself alone;
/// both then release their count and the block is freed instead of reused.
pub(crate) struct Native {
    block: ManuallyDrop<Arc<Block>>,
}

impl Native {
    pub(crate) fn copy<T: Element>(
        values: &[T],
        pool: Option<&HostPool>,
    ) -> Result<HostBlock, TensorError> {
        let mut block = Self::uninit(T::TYPE, values.len(), pool)?;
        // SAFETY (S1, S6): the fresh block has element type T, and every
        // element is written before the block is returned.
        let slots = unsafe { block.span_mut::<T>(0..values.len()) }?;
        for (slot, &value) in slots.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(block)
    }

    /// Allocates `len` uninitialised elements of `dtype`.
    pub(crate) fn uninit(
        dtype: DType,
        len: usize,
        pool: Option<&HostPool>,
    ) -> Result<HostBlock, TensorError> {
        // Empty payloads still need a non-zero allocation layout, and every
        // payload starts at a 64-byte boundary.
        let bytes = len
            .checked_mul(dtype.size())
            .ok_or(TensorError::HostAllocation)?;
        let layout =
            Layout::from_size_align(bytes.max(1), 64).map_err(|_| TensorError::HostAllocation)?;
        let pool = pool.map(|pool| &pool.0);
        let cached = pool.and_then(|pool| {
            let mut idle = pool.idle.lock().unwrap_or_else(|err| err.into_inner());
            idle.take_if(|block| block.layout == layout)
        });
        let block = if let Some(block) = cached {
            block
        } else {
            // SAFETY: the layout has non-zero size.
            let base =
                NonNull::new(unsafe { alloc::alloc(layout) }).ok_or(TensorError::HostAllocation)?;
            Arc::new(Block {
                base,
                layout,
                pool: pool.map(Arc::downgrade),
            })
        };
        let block = ManuallyDrop::new(block);
        Ok(HostBlock::native(Self { block }, len))
    }

    pub(crate) fn is_unique(&self) -> bool {
        super::is_unique(&self.block)
    }

    pub(super) fn base(&self) -> NonNull<u8> {
        self.block.base
    }
}

impl Clone for Native {
    fn clone(&self) -> Self {
        Self {
            block: ManuallyDrop::new(Arc::clone(&self.block)),
        }
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: `self.block` is initialized and taken exactly once here;
        // Native has no other Drop path.
        let block = unsafe { ManuallyDrop::take(&mut self.block) };
        if !super::is_unique(&block) {
            return;
        }
        let pool = block.pool.as_ref().and_then(Weak::upgrade);
        let Some(pool) = pool.filter(|pool| block.retained_bytes() <= pool.max_bytes) else {
            return;
        };
        let old = pool
            .idle
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .replace(block);
        drop(old);
    }
}
