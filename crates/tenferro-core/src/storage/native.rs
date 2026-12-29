use std::{
    alloc::{self, Layout},
    any::TypeId,
    mem::{ManuallyDrop, MaybeUninit},
    ptr::NonNull,
    slice,
    sync::{
        atomic::{fence, Ordering},
        Arc, Mutex, Weak,
    },
};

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
/// S2 soundness: the only strong reference count is `Arc`'s own count, and
/// every handle owns an `Arc<Block>`. A caller holding `&mut Native` through
/// `&mut Tensor` has exclusive Rust access to that handle, so it cannot race
/// with cloning it. Another thread can hold a separate handle only while the
/// strong count is at least two, and no handle can be cloned into existence
/// after the count has reached one. `Arc::get_mut` checks that count with
/// Acquire ordering, so observing one establishes that every earlier handle's
/// Release decrement happens-before any mutable borrow of the payload.
/// `is_unique` performs the same check on a shared handle: it loads the
/// strong count and, only when it reads one, executes an Acquire fence, which
/// synchronizes with the release sequence of all prior decrements. On the last
/// drop, `Arc::get_mut` either observes that the handle is alone and returns
/// the `Arc` to the pool, or another drop is still in flight and both handles
/// simply drop the `Arc`, freeing the block when the count reaches zero.
pub(crate) struct Native {
    block: ManuallyDrop<Arc<Block>>,
    len: usize,
    element: TypeId,
}

// SAFETY: Native owns a strong reference to an immutable initialized payload
// of sealed Send + Sync elements; only Arc's atomic count is shared.
unsafe impl Send for Native {}
// SAFETY: sharing a Native only allows shared payload reads and Arc cloning.
unsafe impl Sync for Native {}

impl Native {
    pub(crate) fn copy<T: Element>(
        values: &[T],
        pool: Option<&HostPool>,
    ) -> Result<Self, TensorError> {
        Self::generate(values.len(), pool, |i| values[i])
    }

    pub(crate) fn generate<T: Element>(
        len: usize,
        pool: Option<&HostPool>,
        mut value: impl FnMut(usize) -> T,
    ) -> Result<Self, TensorError> {
        let (block, data) = Self::allocate::<T>(len, pool)?;
        // SAFETY (S1, S6): the fresh allocation is exclusive and large enough
        // for every element; each element is written exactly once before return.
        unsafe {
            for i in 0..len {
                data.add(i).write(value(i));
            }
        }
        Ok(block)
    }

    pub(crate) fn uninit<T: Element>(
        len: usize,
        pool: Option<&HostPool>,
    ) -> Result<Self, TensorError> {
        Self::allocate::<T>(len, pool).map(|(block, _)| block)
    }

    pub(crate) fn uninit_dyn(
        dtype: DType,
        len: usize,
        pool: Option<&HostPool>,
    ) -> Result<Self, TensorError> {
        match dtype {
            DType::F32 => Self::uninit::<f32>(len, pool),
            DType::F64 => Self::uninit::<f64>(len, pool),
            DType::I32 => Self::uninit::<i32>(len, pool),
            DType::I64 => Self::uninit::<i64>(len, pool),
            DType::Bool => Self::uninit::<bool>(len, pool),
            DType::C32 => Self::uninit::<num_complex::Complex32>(len, pool),
            DType::C64 => Self::uninit::<num_complex::Complex64>(len, pool),
        }
    }

    fn allocate<T: Element>(
        len: usize,
        pool: Option<&HostPool>,
    ) -> Result<(Self, *mut T), TensorError> {
        const { assert!(align_of::<T>() <= 64) };
        let elements = Layout::array::<T>(len).map_err(|_| TensorError::HostAllocation)?;
        // Empty payloads still need a non-zero allocation layout, and every
        // payload starts at a 64-byte boundary.
        let layout = Layout::from_size_align(elements.size().max(1), 64)
            .map_err(|_| TensorError::HostAllocation)?;
        let pool = pool.map(|pool| &pool.0);
        let cached = pool.and_then(|pool| {
            let mut idle = pool.idle.lock().unwrap_or_else(|err| err.into_inner());
            if idle
                .as_ref()
                .is_some_and(|block| block.layout == layout && block.pool.is_some())
            {
                idle.take()
            } else {
                None
            }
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
        let data = block.base.as_ptr().cast::<T>();
        Ok((
            Self {
                block: ManuallyDrop::new(block),
                len,
                element: TypeId::of::<T>(),
            },
            data,
        ))
    }

    pub(crate) fn is_unique(&self) -> bool {
        if Arc::strong_count(&self.block) != 1 {
            return false;
        }
        fence(Ordering::Acquire);
        true
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn payload_address(&self) -> usize {
        self.block.base.as_ptr() as usize
    }

    fn unique_payload<T: Element>(&mut self) -> Option<(NonNull<T>, usize)> {
        if self.element != TypeId::of::<T>() {
            return None;
        }
        let block = Arc::get_mut(&mut self.block)?;
        Some((block.base.cast::<T>(), self.len))
    }

    pub(crate) fn as_unique_slice_mut<T: Element>(&mut self) -> Option<&mut [T]> {
        let (pointer, len) = self.unique_payload::<T>()?;
        // SAFETY (K3b): this exclusive handle owns the sole strong reference;
        // the type and initialized length were established at allocation.
        Some(unsafe { slice::from_raw_parts_mut(pointer.as_ptr(), len) })
    }

    pub(crate) fn as_maybe_uninit_mut<T: Element>(&mut self) -> Option<&mut [MaybeUninit<T>]> {
        let (pointer, len) = self.unique_payload::<T>()?;
        let pointer = pointer.cast::<MaybeUninit<T>>();
        // SAFETY (K2): the exclusive handle owns the sole reference; the
        // payload is reserved for T and exposed as MaybeUninit until finish.
        Some(unsafe { slice::from_raw_parts_mut(pointer.as_ptr(), len) })
    }

    pub(crate) fn as_slice<T: Element>(&self) -> Option<&[T]> {
        if self.element != TypeId::of::<T>() {
            return None;
        }
        // SAFETY: the checked type, initialized length and aligned offset were
        // established together at allocation time; the handle keeps them live.
        Some(unsafe { slice::from_raw_parts(self.block.base.as_ptr().cast::<T>(), self.len) })
    }
}

impl Clone for Native {
    fn clone(&self) -> Self {
        Self {
            block: ManuallyDrop::new(Arc::clone(&self.block)),
            len: self.len,
            element: self.element,
        }
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: `self.block` is initialized and taken exactly once here;
        // Native has no other Drop path.
        let mut block = unsafe { ManuallyDrop::take(&mut self.block) };
        let Some(block_ref) = Arc::get_mut(&mut block) else {
            // Another handle still exists or is dropping concurrently; that
            // last drop will free the allocation.
            return;
        };
        let pool = block_ref.pool.as_ref().and_then(Weak::upgrade);
        let Some(pool) = pool.filter(|pool| block_ref.retained_bytes() <= pool.max_bytes) else {
            // No live pool or the block is too large: `block` drops below.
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
