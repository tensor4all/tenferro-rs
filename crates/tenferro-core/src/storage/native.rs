use std::{
    alloc::{self, Layout},
    fmt,
    mem::ManuallyDrop,
    ptr::NonNull,
    sync::{Arc, Mutex, MutexGuard, Weak},
};

use super::HostBlock;
use crate::tensor::{DType, Element, TensorError};

/// Every payload starts at a cache line, and so at any element's alignment.
const ALIGN: usize = 64;
/// Bounds the scan for a block; the byte limit bounds the memory.
const MAX_IDLE: usize = 32;

/// A caller-owned cache of native host allocations.
///
/// A dropped tensor returns its allocation here, from any thread and also
/// after the engine is gone. The pool keeps the most recent blocks up to a
/// byte limit and reuses one for a request of at least half its size.
///
/// ```
/// use tenferro_core::{storage::HostPool, tensor::Tensor};
/// let pool = HostPool::new(4096);
/// drop(Tensor::new_in([2], &[1.0, 2.0], &pool)?);
/// assert_eq!(pool.stats().idle_blocks, 1);
/// # Ok::<(), tenferro_core::tensor::TensorError>(())
/// ```
#[derive(Clone)]
pub struct HostPool(Arc<Mutex<Idle>>);

struct Idle {
    /// Oldest first.
    blocks: Vec<Arc<Block>>,
    max_bytes: usize,
    stats: PoolStats,
}

/// Counters of a [`HostPool`].
///
/// ```
/// use tenferro_core::storage::{HostPool, PoolStats};
/// assert_eq!(HostPool::new(0).stats(), PoolStats::default());
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Allocations kept for reuse now.
    pub idle_blocks: usize,
    /// Payload bytes of those allocations.
    pub idle_bytes: usize,
    /// Requests served from the pool.
    pub hits: u64,
    /// Requests that allocated.
    pub misses: u64,
}

impl HostPool {
    /// Creates a pool that keeps at most `max_bytes` of idle payload.
    ///
    /// ```
    /// assert_eq!(tenferro_core::storage::HostPool::new(64).max_bytes(), 64);
    /// ```
    pub fn new(max_bytes: usize) -> Self {
        Self(Arc::new(Mutex::new(Idle {
            blocks: Vec::with_capacity(MAX_IDLE + 1),
            max_bytes,
            stats: PoolStats::default(),
        })))
    }

    #[inline]
    fn lock(pool: &Mutex<Idle>) -> MutexGuard<'_, Idle> {
        // No user code runs under the lock, and every update is complete.
        pool.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The byte limit.
    ///
    /// ```
    /// assert_eq!(tenferro_core::storage::HostPool::new(8).max_bytes(), 8);
    /// ```
    pub fn max_bytes(&self) -> usize {
        Self::lock(&self.0).max_bytes
    }

    /// Current counters.
    ///
    /// ```
    /// assert_eq!(tenferro_core::storage::HostPool::new(8).stats().hits, 0);
    /// ```
    pub fn stats(&self) -> PoolStats {
        Self::lock(&self.0).stats
    }

    /// Frees every idle block.
    ///
    /// ```
    /// tenferro_core::storage::HostPool::new(8).clear();
    /// ```
    pub fn clear(&self) {
        let blocks = {
            let mut idle = Self::lock(&self.0);
            idle.stats.idle_blocks = 0;
            idle.stats.idle_bytes = 0;
            std::mem::replace(&mut idle.blocks, Vec::with_capacity(MAX_IDLE + 1))
        };
        drop(blocks);
    }

    fn take(&self, bytes: usize) -> Option<Arc<Block>> {
        let mut idle = Self::lock(&self.0);
        let fits = |block: &Arc<Block>| {
            let size = block.layout.size();
            size >= bytes && size / 2 <= bytes
        };
        let Some(index) = idle.blocks.iter().rposition(fits) else {
            idle.stats.misses += 1;
            return None;
        };
        let block = idle.blocks.remove(index);
        idle.stats.hits += 1;
        idle.stats.idle_blocks -= 1;
        idle.stats.idle_bytes -= block.layout.size();
        Some(block)
    }

    fn give(pool: &Mutex<Idle>, block: Arc<Block>) {
        let bytes = block.layout.size();
        let mut idle = Self::lock(pool);
        if bytes > idle.max_bytes {
            drop(idle);
            return drop(block);
        }
        idle.blocks.push(block);
        idle.stats.idle_blocks += 1;
        idle.stats.idle_bytes += bytes;
        while idle.stats.idle_bytes > idle.max_bytes || idle.blocks.len() > MAX_IDLE {
            let oldest = idle.blocks.remove(0);
            idle.stats.idle_blocks -= 1;
            idle.stats.idle_bytes -= oldest.layout.size();
        }
    }
}

impl fmt::Debug for HostPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let idle = Self::lock(&self.0);
        f.debug_struct("HostPool")
            .field("max_bytes", &idle.max_bytes)
            .field("stats", &idle.stats)
            .finish()
    }
}

/// One aligned payload allocation. The pool retains the whole `Arc<Block>`,
/// so a warm call reuses the count together with the payload.
struct Block {
    base: NonNull<u8>,
    layout: Layout,
    pool: Option<Weak<Mutex<Idle>>>,
}

// SAFETY: a Block owns its allocation. Elements are sealed Send + Sync types
// and are written only through an exclusive handle.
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
    #[inline]
    pub(crate) fn uninit(
        dtype: DType,
        len: usize,
        pool: Option<&HostPool>,
    ) -> Result<HostBlock, TensorError> {
        // An empty payload still needs a non-zero allocation.
        let bytes = dtype
            .size()
            .and_then(|size| size.checked_mul(len))
            .ok_or(TensorError::HostAllocation)?
            .max(1);
        let block = match pool.and_then(|pool| pool.take(bytes)) {
            Some(block) => block,
            None => Self::allocate(bytes, pool)?,
        };
        let block = ManuallyDrop::new(block);
        Ok(HostBlock::native(Self { block }, len))
    }

    #[cold]
    fn allocate(bytes: usize, pool: Option<&HostPool>) -> Result<Arc<Block>, TensorError> {
        let layout =
            Layout::from_size_align(bytes, ALIGN).map_err(|_| TensorError::HostAllocation)?;
        // SAFETY: the layout has non-zero size.
        let base =
            NonNull::new(unsafe { alloc::alloc(layout) }).ok_or(TensorError::HostAllocation)?;
        Ok(Arc::new(Block {
            base,
            layout,
            pool: pool.map(|pool| Arc::downgrade(&pool.0)),
        }))
    }

    #[inline]
    pub(super) fn is_unique(&self) -> bool {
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
        if let Some(pool) = block.pool.as_ref().and_then(Weak::upgrade) {
            HostPool::give(&pool, block);
        }
    }
}
