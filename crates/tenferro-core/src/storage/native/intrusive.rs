use std::{
    alloc::{self, Layout},
    any::TypeId,
    mem::MaybeUninit,
    ptr::NonNull,
    slice,
    sync::{
        atomic::{fence, AtomicUsize, Ordering},
        Arc, Mutex, Weak,
    },
};

use crate::tensor::{DType, Element, TensorError};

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

// S2 intrusive exclusivity soundness:
//
// Who can create a reference: the only operation that increments `refs` is
// `Native::clone`, which requires an existing `Native` handle (there is no
// `Weak<Header>` and no constructor from a raw pointer). `HostPool` receives an
// allocation only after the final drop destroys the header. A caller holding
// `&mut Native` through `&mut Tensor` has exclusive Rust access to that handle,
// so it cannot race with cloning that handle. Another thread can hold a separate
// handle only when `refs >= 2`; it cannot clone a reference into existence after
// the count has reached 1.
//
// Memory ordering: `clone` increments with Relaxed (it publishes no payload
// data). Every non-final drop decrements with Release; the final drop decrements
// with Release and then fences Acquire before reading the header or recycling
// the allocation. `is_unique` and `unique_payload` load with Acquire. If that
// load observes 1, every other strong reference's Release decrement precedes the
// load in the modification order, and the Acquire load synchronizes with that
// release sequence. All accesses through the dropped handles therefore
// happen-before subsequent writes through the exclusive borrow. If another drop
// races after the load, the count was still >= 2 and the load cannot observe 1.
// Thus observing 1 proves exclusive ownership for the duration of the borrow.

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
        let header = base.cast::<Header>();
        // SAFETY (S1): the allocation is exclusive, properly aligned and large
        // enough for both regions. The payload remains uninitialised until the
        // caller has established validity for its represented span (S6).
        unsafe {
            header.as_ptr().write(Header {
                refs: AtomicUsize::new(1),
                len,
                element: TypeId::of::<T>(),
                layout,
                pool: pool.map(Arc::downgrade),
            });
        }
        let data = unsafe { base.as_ptr().add(offset).cast::<T>() };
        Ok((Self(header), data))
    }

    pub(crate) fn is_unique(&self) -> bool {
        self.header().refs.load(Ordering::Acquire) == 1
    }

    pub(crate) fn len(&self) -> usize {
        self.header().len
    }

    pub(crate) fn payload_address(&self) -> usize {
        // SAFETY: the payload starts immediately after the aligned header.
        unsafe { self.0.as_ptr().add(1) as usize }
    }

    fn unique_payload<T: Element>(&self) -> Option<(NonNull<T>, usize)> {
        let header = self.header();
        if header.refs.load(Ordering::Acquire) != 1 || header.element != TypeId::of::<T>() {
            return None;
        }
        // SAFETY: the payload starts after the aligned header and has `len`
        // elements of the checked type; the allocation keeps it live.
        let pointer = unsafe { NonNull::new_unchecked(self.0.as_ptr().add(1).cast::<T>()) };
        Some((pointer, header.len))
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
