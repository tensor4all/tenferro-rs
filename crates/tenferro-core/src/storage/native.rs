use std::{
    alloc::{self, Layout},
    any::TypeId,
    ptr::NonNull,
    slice,
    sync::{
        atomic::{fence, AtomicUsize, Ordering},
        Arc, Mutex, Weak,
    },
};

use crate::tensor::{Element, TensorError};

/// Caller-owned cache for native host tensor allocations.
///
/// Retains at most one idle allocation up to the requested byte limit, including
/// the header. Live tensors remain usable after the pool is dropped.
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
pub struct HostPool(Arc<Pool>);

struct Pool {
    idle: Mutex<Option<Allocation>>,
    max_bytes: usize,
}

impl HostPool {
    /// Creates an empty cache with the given retention limit in bytes.
    ///
    /// # Examples
    /// ```
    /// let pool = tenferro_core::storage::HostPool::new(4096);
    /// ```
    pub fn new(max_bytes: usize) -> Self {
        Self(Arc::new(Pool {
            idle: Mutex::new(None),
            max_bytes,
        }))
    }
}

struct Allocation {
    base: NonNull<u8>,
    layout: Layout,
}

// SAFETY: an idle allocation is uniquely owned and has no live header or
// element references. Moving that ownership to another thread is safe.
unsafe impl Send for Allocation {}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: the uniquely owned allocation was allocated with this layout.
        unsafe { alloc::dealloc(self.base.as_ptr(), self.layout) };
    }
}

// The header's size is a multiple of its alignment, so both the base and
// payload start at a 64-byte boundary (also for empty payloads).
#[repr(align(64))]
struct Header {
    refs: AtomicUsize,
    len: usize,
    element: TypeId,
    layout: Layout,
    pool: Option<Weak<Pool>>,
}

pub(crate) struct Native(NonNull<Header>);

// SAFETY: Native owns a strong reference to an immutable initialized payload
// of sealed Send + Sync elements. Only the atomic refcount is mutated in place.
unsafe impl Send for Native {}
// SAFETY: sharing a Native only allows shared payload reads and atomic cloning.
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
        const { assert!(align_of::<T>() <= align_of::<Header>()) };
        let elements = Layout::array::<T>(len).map_err(|_| TensorError::HostAllocation)?;
        let (layout, offset) = Layout::new::<Header>()
            .extend(elements)
            .map_err(|_| TensorError::HostAllocation)?;
        let pool = pool.map(|pool| &pool.0);
        let cached = pool.and_then(|pool| {
            let mut idle = pool.idle.lock().unwrap_or_else(|err| err.into_inner());
            if idle.as_ref().is_some_and(|block| block.layout == layout) {
                idle.take()
            } else {
                None
            }
        });
        let base = if let Some(block) = cached {
            let base = block.base;
            std::mem::forget(block);
            base
        } else {
            // SAFETY: checked nonzero layout including the header.
            NonNull::new(unsafe { alloc::alloc(layout) }).ok_or(TensorError::HostAllocation)?
        };
        let allocation = Allocation { base, layout };
        let header = base.cast::<Header>();
        // SAFETY (S1, S6): the allocation is exclusive, properly aligned and
        // large enough for both regions. Initialize the entire payload before
        // publishing the header; no typed references exist to stale values.
        unsafe {
            let data = base.as_ptr().add(offset).cast::<T>();
            for i in 0..len {
                data.add(i).write(value(i));
            }
            header.as_ptr().write(Header {
                refs: AtomicUsize::new(1),
                len,
                element: TypeId::of::<T>(),
                layout,
                pool: pool.map(Arc::downgrade),
            });
        }
        std::mem::forget(allocation);
        Ok(Self(header))
    }

    pub(crate) fn as_unique_slice_mut<T: Element>(&mut self) -> Option<&mut [T]> {
        let header = self.header();
        if header.refs.load(Ordering::Acquire) != 1 || header.element != TypeId::of::<T>() {
            return None;
        }
        let len = header.len;
        // SAFETY (K3b): this exclusive handle owns the sole strong reference;
        // the type and initialized length were established at allocation.
        Some(unsafe { slice::from_raw_parts_mut(self.0.as_ptr().add(1).cast::<T>(), len) })
    }

    fn header(&self) -> &Header {
        // SAFETY: this handle owns a strong reference to the initialized header.
        unsafe { self.0.as_ref() }
    }

    pub(crate) fn as_slice<T: Element>(&self) -> Option<&[T]> {
        let header = self.header();
        if header.element != TypeId::of::<T>() {
            return None;
        }
        // SAFETY: the checked type, initialized length and aligned offset were
        // established together at allocation time; the handle keeps them live.
        Some(unsafe { slice::from_raw_parts(self.0.as_ptr().add(1).cast::<T>(), header.len) })
    }
}

impl Clone for Native {
    fn clone(&self) -> Self {
        if self.header().refs.fetch_add(1, Ordering::Relaxed) >= isize::MAX as usize {
            std::process::abort();
        }
        Self(self.0)
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        if self.header().refs.fetch_sub(1, Ordering::Release) != 1 {
            return;
        }
        fence(Ordering::Acquire);
        // SAFETY: this was the final reference; all earlier releases are
        // ordered before teardown. Elements are Copy and need no drop glue.
        let Header { layout, pool, .. } = unsafe { self.0.as_ptr().read() };
        let block = Allocation {
            base: self.0.cast(),
            layout,
        };
        if let Some(pool) = pool
            .and_then(|pool| pool.upgrade())
            .filter(|pool| layout.size() <= pool.max_bytes)
        {
            let old = pool
                .idle
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .replace(block);
            drop(old);
        }
    }
}
