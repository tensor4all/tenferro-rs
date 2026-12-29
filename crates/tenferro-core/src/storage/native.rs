use std::{
    alloc::{self, Layout},
    fmt,
    mem::ManuallyDrop,
    ptr::{self, NonNull},
    sync::{
        atomic::{AtomicPtr, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

use super::{Counted, HostBlock};
use crate::tensor::{DType, Element, TensorError};

/// Every payload starts at a cache line, and so at any element's alignment.
const ALIGN: usize = 64;
/// Bounds the scan for a block; the byte limit bounds the memory.
const MAX_IDLE: usize = 32;
/// Largest block of the lock-free slot, taken out of the byte limit.
const SLOT_BYTES: usize = 64 << 10;

/// A caller-owned cache of native host allocations.
///
/// A dropped tensor returns its allocation here, from any thread. The pool
/// keeps the most recent blocks up to a byte limit and reuses one for a
/// request of at least half its size. When the last handle is dropped, idle
/// blocks are freed, and the others as soon as their tensors are gone.
///
/// # Examples
///
/// ```
/// use tenferro_core::{storage::HostPool, tensor::Tensor};
/// let pool = HostPool::new(4096);
/// drop(Tensor::new_in([2], &[1.0, 2.0], &pool)?);
/// assert_eq!(pool.stats().idle_blocks, 1);
/// # Ok::<(), tenferro_core::tensor::TensorError>(())
/// ```
#[derive(Clone)]
pub struct HostPool(Counted<Handle>);

/// Closes the pool with the last [`HostPool`].
struct Handle(Arc<Shared>);

/// What a block needs to find its way back.
struct Shared {
    /// The last small block, null if there is none, or [`CLOSED`]. A block is
    /// put here without the lock. It is taken out or looked at only under the
    /// lock, or by an exclusive borrow of the only [`HostPool`].
    slot: AtomicPtr<Block>,
    idle: Mutex<Idle>,
    max_bytes: usize,
}

#[derive(Default)]
struct Idle {
    /// Oldest first. Every block in it holds a strong `Shared`; `close`
    /// breaks that cycle.
    blocks: Vec<Counted<Block>>,
    bytes: usize,
    allocations: u64,
    closed: bool,
}

/// Marks the slot of a closed pool. It is never dereferenced.
const CLOSED: *mut Block = ptr::without_provenance_mut(1);

/// Counters of a [`HostPool`].
///
/// # Examples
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
    /// Requests that no idle block could serve.
    pub allocations: u64,
}

impl HostPool {
    /// Creates a pool that keeps at most `max_bytes` of idle payload.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::storage::HostPool::new(64).max_bytes(), 64);
    /// ```
    pub fn new(max_bytes: usize) -> Self {
        Self(Counted::new(Handle(Arc::new(Shared {
            slot: AtomicPtr::new(ptr::null_mut()),
            idle: Mutex::default(),
            max_bytes,
        }))))
    }

    fn shared(&self) -> &Arc<Shared> {
        &self.0 .0
    }

    /// The byte limit.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::storage::HostPool::new(8).max_bytes(), 8);
    /// ```
    pub fn max_bytes(&self) -> usize {
        self.shared().max_bytes
    }

    /// Current counters.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::storage::HostPool::new(8).stats().allocations, 0);
    /// ```
    pub fn stats(&self) -> PoolStats {
        let shared = self.shared();
        let idle = shared.lock();
        // SAFETY: the lock is held, and this handle is borrowed, so no
        // `take_mut` of an only handle runs.
        let slot = unsafe { shared.slot_bytes() };
        PoolStats {
            idle_blocks: idle.blocks.len() + usize::from(slot.is_some()),
            idle_bytes: idle.bytes + slot.unwrap_or(0),
            allocations: idle.allocations,
        }
    }

    /// Frees every idle block.
    ///
    /// # Examples
    ///
    /// ```
    /// tenferro_core::storage::HostPool::new(8).clear();
    /// ```
    pub fn clear(&self) {
        self.shared().empty(false);
    }

    #[inline]
    fn take(&self, bytes: usize) -> Option<Counted<Block>> {
        let shared = self.shared();
        let block = {
            let _idle = shared.lock();
            // SAFETY: the lock is held, and this handle is borrowed, so no
            // `take_mut` of an only handle runs.
            unsafe { shared.take_slot() }
        };
        shared.serve(bytes, block)
    }

    /// As [`take`](Self::take), without the lock if this is the only handle of
    /// the pool.
    #[inline]
    fn take_mut(&mut self, bytes: usize) -> Option<Counted<Block>> {
        if !self.0.is_exclusive() {
            return self.take(bytes);
        }
        let shared = self.shared();
        // SAFETY: the slot is emptied and inspected only through a `HostPool`.
        // This is the only one and it is borrowed exclusively, so no other
        // thread does either meanwhile.
        shared.serve(bytes, unsafe { shared.take_slot() })
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.0.empty(true);
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Idle> {
        // No user code runs under the lock, and every update is complete.
        self.idle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Takes the block of the slot with two plain accesses.
    ///
    /// # Safety
    /// The caller is the only one who may empty the slot during the call: it
    /// holds the lock while its `HostPool` is borrowed, or it borrows the only
    /// `HostPool` exclusively. Other threads may still return blocks: that only
    /// replaces a null, so between the two accesses a block stays where it is.
    #[inline]
    unsafe fn take_slot(&self) -> Option<Counted<Block>> {
        // Acquire pairs with the release in `give`: all uses of the block
        // happen before its next use.
        let block = self.slot.load(Ordering::Acquire);
        if block.is_null() {
            return None;
        }
        self.slot.store(ptr::null_mut(), Ordering::Relaxed);
        // SAFETY: a non-null pointer came from `Counted::into_raw` in `give`. The
        // caller excludes a second taker, so its count is adopted exactly once.
        Some(unsafe { Counted::from_raw(block) })
    }

    /// Payload bytes of the block in the slot, which stays there.
    ///
    /// # Safety
    /// As for [`take_slot`](Self::take_slot): nobody empties the slot meanwhile,
    /// so the block that is found cannot be freed while it is read.
    unsafe fn slot_bytes(&self) -> Option<usize> {
        // Acquire pairs with the release in `give`.
        let block = self.slot.load(Ordering::Acquire);
        // SAFETY: a non-null pointer came from `Counted::into_raw`, the slot owns
        // its count, and the caller keeps the block in the slot.
        (!block.is_null()).then(|| unsafe { (*block).layout.size() })
    }

    /// Serves a request from the block of the slot or else from the list.
    #[inline]
    fn serve(&self, bytes: usize, block: Option<Counted<Block>>) -> Option<Counted<Block>> {
        match block {
            Some(block) if block.serves(bytes) => Some(block),
            other => self.take_idle(bytes, other),
        }
    }

    #[cold]
    fn take_idle(&self, bytes: usize, unfit: Option<Counted<Block>>) -> Option<Counted<Block>> {
        if let Some(block) = unfit {
            Self::store(block);
        }
        let mut idle = self.lock();
        let Some(index) = idle.blocks.iter().rposition(|block| block.serves(bytes)) else {
            idle.allocations += 1;
            return None;
        };
        let block = idle.blocks.remove(index);
        idle.bytes -= block.layout.size();
        Some(block)
    }

    /// Returns a block that no tensor uses any more to its pool.
    #[inline]
    fn give(block: Counted<Block>) {
        let Some(shared) = &block.pool else { return };
        // A small pool gives its whole limit to the list.
        if block.layout.size() > SLOT_BYTES || shared.max_bytes < 2 * SLOT_BYTES {
            return Self::store(block);
        }
        // The block keeps `shared` alive up to the exchange. After it succeeds
        // another thread may free both, so nothing is touched any more.
        let slot = ptr::from_ref(&shared.slot);
        let block = Counted::into_raw(block).cast_mut();
        // SAFETY: `block` still owns a strong reference to `shared`.
        let stored = unsafe { &*slot }.compare_exchange(
            ptr::null_mut(),
            block,
            Ordering::Release,
            Ordering::Relaxed,
        );
        if stored.is_err() {
            // SAFETY: the exchange failed, so this is still the only owner.
            Self::store(unsafe { Counted::from_raw(block) });
        }
    }

    /// Puts a block into the list, or frees it if the pool is closed.
    #[cold]
    fn store(block: Counted<Block>) {
        let Some(shared) = block.pool.clone() else {
            return;
        };
        let bytes = block.layout.size();
        let limit = match shared.max_bytes {
            max if max < 2 * SLOT_BYTES => max,
            max => max - SLOT_BYTES,
        };
        let mut idle = shared.lock();
        if idle.closed || bytes > limit {
            // Freed without the lock.
            drop(idle);
            return drop(block);
        }
        idle.blocks.push(block);
        idle.bytes += bytes;
        let mut evicted = Vec::new();
        while idle.bytes > limit || idle.blocks.len() > MAX_IDLE {
            let oldest = idle.blocks.remove(0);
            idle.bytes -= oldest.layout.size();
            evicted.push(oldest);
        }
        drop(idle);
        drop(evicted);
    }

    /// Frees the idle blocks; a closed pool accepts none afterwards.
    fn empty(&self, close: bool) {
        let next = if close { CLOSED } else { ptr::null_mut() };
        let (slot, blocks) = {
            let mut idle = self.lock();
            // An exchange, because a block may be returned at the same time.
            let slot = self.slot.swap(next, Ordering::Acquire);
            idle.closed = close;
            idle.bytes = 0;
            (slot, std::mem::take(&mut idle.blocks))
        };
        // SAFETY: as in `take_slot`. A `HostPool` is borrowed or its last
        // handle is dropped, so the slot was not closed before.
        let slot = (!slot.is_null()).then(|| unsafe { Counted::from_raw(slot) });
        // Freed without the lock.
        drop((slot, blocks));
    }
}

impl fmt::Debug for HostPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostPool")
            .field("max_bytes", &self.max_bytes())
            .field("stats", &self.stats())
            .finish()
    }
}

/// One aligned payload allocation. The record itself, with its count, is a
/// second one, so a cold block takes two; `docs/design/one-route.md` states the
/// condition under which S1 accepts that. The pool retains the whole
/// `Counted<Block>`, and a warm call allocates neither.
struct Block {
    base: NonNull<u8>,
    layout: Layout,
    pool: Option<Arc<Shared>>,
}

impl Block {
    /// Large enough for a request without wasting more than half.
    #[inline]
    fn serves(&self, bytes: usize) -> bool {
        let size = self.layout.size();
        size >= bytes && size / 2 <= bytes
    }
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
/// The count of [`Counted`] is the reference count of S2, and its type explains
/// why it proves exclusive ownership. The last handle returns the block with
/// its count to the pool.
/// If two last handles drop at the same time, neither may see itself alone;
/// both then release their count and the block is freed instead of reused.
pub(crate) struct Native {
    block: ManuallyDrop<Counted<Block>>,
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
        let bytes = Self::bytes(dtype, len)?;
        let block = match pool.and_then(|pool| pool.take(bytes)) {
            Some(block) => block,
            None => Self::allocate(bytes, pool)?,
        };
        Ok(Self::own(block, len))
    }

    /// [`uninit`](Self::uninit) from a pool that the caller holds exclusively.
    #[inline]
    pub(crate) fn uninit_mut(
        dtype: DType,
        len: usize,
        pool: &mut HostPool,
    ) -> Result<HostBlock, TensorError> {
        let bytes = Self::bytes(dtype, len)?;
        let block = match pool.take_mut(bytes) {
            Some(block) => block,
            None => Self::allocate(bytes, Some(pool))?,
        };
        Ok(Self::own(block, len))
    }

    #[inline]
    fn bytes(dtype: DType, len: usize) -> Result<usize, TensorError> {
        match dtype.size().and_then(|size| size.checked_mul(len)) {
            // An empty payload still needs a non-zero allocation.
            Some(bytes) => Ok(bytes.max(1)),
            None => Err(TensorError::HostAllocation),
        }
    }

    #[inline]
    fn own(block: Counted<Block>, len: usize) -> HostBlock {
        let block = ManuallyDrop::new(block);
        HostBlock::native(Self { block }, len)
    }

    #[cold]
    fn allocate(bytes: usize, pool: Option<&HostPool>) -> Result<Counted<Block>, TensorError> {
        let layout =
            Layout::from_size_align(bytes, ALIGN).map_err(|_| TensorError::HostAllocation)?;
        // SAFETY: the layout has non-zero size.
        let base =
            NonNull::new(unsafe { alloc::alloc(layout) }).ok_or(TensorError::HostAllocation)?;
        Ok(Counted::new(Block {
            base,
            layout,
            pool: pool.map(|pool| pool.shared().clone()),
        }))
    }

    #[inline]
    pub(super) fn appears_exclusive(&self) -> bool {
        self.block.appears_exclusive()
    }

    #[inline]
    pub(super) fn is_exclusive(&mut self) -> bool {
        self.block.is_exclusive()
    }

    pub(super) fn base(&self) -> NonNull<u8> {
        self.block.base
    }
}

impl Clone for Native {
    fn clone(&self) -> Self {
        Self {
            block: ManuallyDrop::new(Counted::clone(&self.block)),
        }
    }
}

impl Drop for Native {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self.block` is initialized and taken exactly once here;
        // Native has no other Drop path.
        let mut block = unsafe { ManuallyDrop::take(&mut self.block) };
        if block.is_exclusive() {
            Shared::give(block);
        }
    }
}
