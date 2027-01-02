use std::{
    alloc::{self, Layout},
    fmt,
    mem::{ManuallyDrop, MaybeUninit},
    ptr::{self, NonNull},
    slice,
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
/// Lock-free slots: one for each output that the entry keeps inline, so that a
/// warm call with up to four outputs does not lock.
const SLOTS: usize = 4;
/// Largest block of a slot.
const SLOT_BYTES: usize = 64 << 10;
/// What the slots can hold together, taken out of the byte limit.
const ALL_SLOTS_BYTES: usize = SLOTS * SLOT_BYTES;

/// A caller-owned cache of native host allocations.
///
/// A dropped tensor returns its allocation here, from any thread. The pool
/// keeps the most recent blocks up to a byte limit. When the last handle is
/// dropped, idle blocks are freed, and the others as soon as their tensors are
/// gone.
///
/// A block of `S` bytes serves a request of `R` bytes only if `R <= S <= 2R`.
/// The factor is part of the contract and not an option: a small result never
/// takes a much larger block, which stays in the pool for the next large one.
/// An empty payload counts as a request of one byte.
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
    /// Small blocks. A slot is null if it is empty, or [`CLOSED`]. A block is
    /// put here without the lock. It is taken out or looked at only under the
    /// lock, or by an exclusive borrow of the only [`HostPool`].
    slots: [AtomicPtr<Block>; SLOTS],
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

/// Marks the slots of a closed pool. It is never dereferenced.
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
            slots: [const { AtomicPtr::new(ptr::null_mut()) }; SLOTS],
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
        let (blocks, bytes) = unsafe { shared.slot_usage() };
        PoolStats {
            idle_blocks: idle.blocks.len() + blocks,
            idle_bytes: idle.bytes + bytes,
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
        let idle = shared.lock();
        // SAFETY: the lock is held, and this handle is borrowed, so no
        // `take_mut` of an only handle runs.
        unsafe {
            match shared.take_slot(|block| block.serves(bytes)) {
                Some(block) => Some(block),
                None => shared.take_idle(bytes, idle),
            }
        }
    }

    /// As [`take`](Self::take), without the lock if this is the only handle of
    /// the pool.
    #[inline]
    fn take_mut(&mut self, bytes: usize) -> Option<Counted<Block>> {
        if !self.0.is_exclusive() {
            return self.take(bytes);
        }
        let shared = self.shared();
        // SAFETY: the slots are emptied and inspected only through a `HostPool`.
        // This is the only one and it is borrowed exclusively, so no other
        // thread does either meanwhile.
        unsafe {
            match shared.take_slot(|block| block.serves(bytes)) {
                Some(block) => Some(block),
                None => shared.lock_and_take_idle(bytes),
            }
        }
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

    /// Takes the first block that `fits` out of its slot, with plain accesses.
    ///
    /// # Safety
    /// The caller is the only one who may empty a slot during the call: it
    /// holds the lock while its `HostPool` is borrowed, or it borrows the only
    /// `HostPool` exclusively. Other threads may still return blocks: that only
    /// replaces a null, so a block that is found stays where it is.
    #[inline]
    unsafe fn take_slot(&self, fits: impl Fn(&Block) -> bool) -> Option<Counted<Block>> {
        for slot in &self.slots {
            // Acquire pairs with the release in `give`: all uses of the block
            // happen before its next use.
            let block = slot.load(Ordering::Acquire);
            // SAFETY: a non-null pointer came from `Counted::into_raw` in
            // `give`. The slot owns its count, and the caller excludes that
            // the block is taken out and freed while it is read.
            if !block.is_null() && fits(unsafe { &*block }) {
                slot.store(ptr::null_mut(), Ordering::Relaxed);
                // SAFETY: as above, and the slot has given up its count, which
                // is therefore adopted exactly once.
                return Some(unsafe { Counted::from_raw(block) });
            }
        }
        None
    }

    /// Number and payload bytes of the blocks in the slots, which stay there.
    ///
    /// # Safety
    /// As for [`take_slot`](Self::take_slot).
    unsafe fn slot_usage(&self) -> (usize, usize) {
        let (mut blocks, mut bytes) = (0, 0);
        for slot in &self.slots {
            // Acquire pairs with the release in `give`.
            let block = slot.load(Ordering::Acquire);
            if !block.is_null() {
                blocks += 1;
                // SAFETY: as in `take_slot`.
                bytes += unsafe { (*block).layout.size() };
            }
        }
        (blocks, bytes)
    }

    /// [`take_idle`](Self::take_idle) for a caller without the lock. It is
    /// apart, because the code of the lock slows down the calls around it that
    /// do not need it.
    ///
    /// # Safety
    /// As for [`take_slot`](Self::take_slot).
    #[cold]
    #[inline(never)]
    unsafe fn lock_and_take_idle(&self, bytes: usize) -> Option<Counted<Block>> {
        // SAFETY: the conditions are those of this function.
        unsafe { self.take_idle(bytes, self.lock()) }
    }

    /// Serves a request that no slot could serve from the list.
    ///
    /// A block that could be in a slot is in the list because others filled the
    /// slots. One that does not serve the request therefore changes places with
    /// it, so repeated calls soon find all their blocks in the slots.
    ///
    /// # Safety
    /// As for [`take_slot`](Self::take_slot).
    #[cold]
    unsafe fn take_idle(
        &self,
        bytes: usize,
        mut idle: MutexGuard<'_, Idle>,
    ) -> Option<Counted<Block>> {
        let Some(index) = idle.blocks.iter().rposition(|block| block.serves(bytes)) else {
            idle.allocations += 1;
            return None;
        };
        let block = idle.blocks.remove(index);
        idle.bytes -= block.layout.size();
        if block.layout.size() <= SLOT_BYTES {
            // SAFETY: the conditions are those of this function.
            if let Some(unfit) = unsafe { self.take_slot(|_| true) } {
                self.insert(idle, unfit);
            }
        }
        Some(block)
    }

    /// Returns a block that no tensor uses any more to its pool.
    #[inline]
    fn give(block: Counted<Block>) {
        let Some(shared) = &block.pool else { return };
        // A small pool gives its whole limit to the list.
        if block.layout.size() > SLOT_BYTES || shared.max_bytes < 2 * ALL_SLOTS_BYTES {
            return Self::store(block);
        }
        // The block keeps `shared` alive up to the exchange. After it succeeds
        // another thread may free both, so nothing is touched any more.
        let slots = ptr::from_ref(&shared.slots);
        let block = Counted::into_raw(block).cast_mut();
        for index in 0..SLOTS {
            // SAFETY: no slot has the block yet, so it still owns a strong
            // reference to `shared`.
            let slot = unsafe { &(*slots)[index] };
            // The load only spares a locked exchange that would fail.
            if slot.load(Ordering::Relaxed).is_null()
                && slot
                    .compare_exchange(ptr::null_mut(), block, Ordering::Release, Ordering::Relaxed)
                    .is_ok()
            {
                return;
            }
        }
        // SAFETY: no exchange succeeded, so this is still the only owner.
        Self::store(unsafe { Counted::from_raw(block) });
    }

    /// Puts a block into the list, or frees it if the pool is closed.
    #[cold]
    fn store(block: Counted<Block>) {
        let Some(shared) = block.pool.clone() else {
            return;
        };
        shared.insert(shared.lock(), block);
    }

    fn insert(&self, mut idle: MutexGuard<'_, Idle>, block: Counted<Block>) {
        let bytes = block.layout.size();
        let limit = match self.max_bytes {
            max if max < 2 * ALL_SLOTS_BYTES => max,
            max => max - ALL_SLOTS_BYTES,
        };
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
        let (slots, blocks) = {
            let mut idle = self.lock();
            // Exchanges, because blocks may be returned at the same time.
            let slots = self
                .slots
                .each_ref()
                .map(|slot| slot.swap(next, Ordering::Acquire));
            idle.closed = close;
            idle.bytes = 0;
            (slots, std::mem::take(&mut idle.blocks))
        };
        // SAFETY: as in `take_slot`. A `HostPool` is borrowed or its last
        // handle is dropped, so the slots were not closed before.
        let slots = slots.map(|slot| (!slot.is_null()).then(|| unsafe { Counted::from_raw(slot) }));
        // Freed without the lock.
        drop((slots, blocks));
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
    /// The reuse contract with K = 2: `bytes <= size <= 2 * bytes`.
    #[inline]
    fn serves(&self, bytes: usize) -> bool {
        let size = self.layout.size();
        // The difference cannot overflow, unlike `2 * bytes`.
        size >= bytes && size - bytes <= bytes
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
    /// This handle owns a newly allocated block, not one reused from the pool.
    fresh: bool,
    /// Logical payload bytes of the elements, without the one-byte minimum.
    payload: usize,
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
        let (bytes, payload) = Self::bytes(dtype, len)?;
        let (block, fresh) = match pool.and_then(|pool| pool.take(bytes)) {
            Some(block) => (block, false),
            None => (Self::allocate(bytes, pool)?, true),
        };
        Ok(Self::own(block, len, fresh, payload))
    }

    /// [`uninit`](Self::uninit) from a pool that the caller holds exclusively.
    #[inline]
    pub(crate) fn uninit_mut(
        dtype: DType,
        len: usize,
        pool: &mut HostPool,
    ) -> Result<HostBlock, TensorError> {
        let (bytes, payload) = Self::bytes(dtype, len)?;
        let (block, fresh) = match pool.take_mut(bytes) {
            Some(block) => (block, false),
            None => (Self::allocate(bytes, Some(pool))?, true),
        };
        Ok(Self::own(block, len, fresh, payload))
    }

    /// Returns the allocation bytes and the logical payload bytes.
    #[inline]
    fn bytes(dtype: DType, len: usize) -> Result<(usize, usize), TensorError> {
        match dtype.size().and_then(|size| size.checked_mul(len)) {
            // An empty payload still needs a non-zero allocation.
            Some(payload) => Ok((payload.max(1), payload)),
            None => Err(TensorError::HostAllocation),
        }
    }

    #[inline]
    fn own(block: Counted<Block>, len: usize, fresh: bool, payload: usize) -> HostBlock {
        let block = ManuallyDrop::new(block);
        HostBlock::native(
            Self {
                block,
                fresh,
                payload,
            },
            len,
        )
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

    /// The payload bytes of a freshly allocated block, once.
    ///
    /// Returns `None` for a block reused from a pool, a shared block, or a
    /// block whose fresh bytes were already handed out.
    pub(super) fn fresh_bytes_mut(&mut self) -> Option<&mut [MaybeUninit<u8>]> {
        if !self.fresh || !self.is_exclusive() {
            return None;
        }
        self.fresh = false;
        let bytes = self.payload;
        // SAFETY: the block is exclusive, its allocation holds at least
        // `bytes` bytes at `base`, and `MaybeUninit<u8>` has no validity
        // requirement.
        Some(unsafe { slice::from_raw_parts_mut(self.block.base.as_ptr().cast(), bytes) })
    }
}

impl Clone for Native {
    fn clone(&self) -> Self {
        Self {
            block: ManuallyDrop::new(Counted::clone(&self.block)),
            fresh: self.fresh,
            payload: self.payload,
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

#[cfg(test)]
mod tests;
