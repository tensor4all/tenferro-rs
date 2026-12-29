//! Native and imported host storage (S1).

mod native;
pub use native::HostPool;
pub(crate) use native::Native;

use crate::tensor::{Element, TensorError};
use std::{
    any::Any,
    mem::MaybeUninit,
    ops::Range,
    ptr::NonNull,
    slice,
    sync::{
        atomic::{fence, Ordering},
        Arc,
    },
};

/// One host allocation shared by tensors (S1).
///
/// `base` is taken once, before the owner is shared. Every later reference is
/// derived from it and covers only the requested span, so two descriptors of
/// one foreign allocation never form references to each other's elements.
/// The element type is the dtype of the owning tensor.
#[derive(Clone)]
pub(crate) struct HostBlock {
    base: NonNull<u8>,
    len: usize,
    owner: Owner,
}

/// Keeps the allocation alive and decides whether it may be written.
#[derive(Clone)]
#[allow(dead_code)] // The read-only owner is held for its release handle.
enum Owner {
    Native(Native),
    Adopted(Arc<dyn Any + Send + Sync>),
    ReadOnly(Arc<dyn Any + Send + Sync>),
}

// SAFETY (S1): the owner is Send + Sync, elements are sealed Send + Sync
// types, and writes need an exclusive block (`span_mut`).
unsafe impl Send for HostBlock {}
// SAFETY (S1): as above; a shared block only gives shared slices.
unsafe impl Sync for HostBlock {}

impl HostBlock {
    pub(crate) fn native(owner: Native, len: usize) -> Self {
        Self {
            base: owner.base(),
            len,
            owner: Owner::Native(owner),
        }
    }

    pub(crate) fn adopted<T: Element>(mut buffer: hostbuf::Buffer<T>) -> Self {
        let slice = buffer.as_mut_slice();
        Self {
            len: slice.len(),
            base: NonNull::from(slice).cast(),
            owner: Owner::Adopted(Arc::new(buffer)),
        }
    }

    pub(crate) fn read_only<T: Element>(host: ReadOnlyHost<T>) -> Self {
        Self {
            base: host.ptr.cast(),
            len: host.len,
            owner: Owner::ReadOnly(Arc::new(host)),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn is_native(&self) -> bool {
        matches!(self.owner, Owner::Native(_))
    }

    pub(crate) fn base_address(&self) -> usize {
        self.base.as_ptr().addr()
    }

    /// K3b: storage that may be written through this handle alone.
    pub(crate) fn check_writable(&self) -> Result<(), TensorError> {
        let exclusive = match &self.owner {
            Owner::Native(owner) => owner.is_unique(),
            Owner::Adopted(owner) => is_unique(owner),
            Owner::ReadOnly(_) => return Err(TensorError::ReadOnly),
        };
        if exclusive {
            Ok(())
        } else {
            Err(TensorError::SharedStorage)
        }
    }

    /// Borrows the elements of `span`.
    ///
    /// # Safety
    /// `T` is the element type of the block and every element of `span` is
    /// initialised.
    pub(crate) unsafe fn span<T: Element>(&self, span: Range<usize>) -> Option<&[T]> {
        if span.start > span.end || span.end > self.len {
            return None;
        }
        // SAFETY (S1, S6): the span is inside the allocation kept alive by the
        // owner, and the caller established type and initialisation.
        Some(unsafe {
            slice::from_raw_parts(self.base.cast::<T>().as_ptr().add(span.start), span.len())
        })
    }

    /// Borrows the elements of `span` for writing (K3b).
    ///
    /// # Safety
    /// `T` is the element type of the block. A caller that treats the elements
    /// as initialised, or leaves them uninitialised, answers for S6 and K2.
    pub(crate) unsafe fn span_mut<T: Element>(
        &mut self,
        span: Range<usize>,
    ) -> Result<&mut [MaybeUninit<T>], TensorError> {
        self.check_writable()?;
        if span.start > span.end || span.end > self.len {
            return Err(TensorError::Length);
        }
        // SAFETY (K3b): this exclusive borrow holds the only handle, the span
        // is inside the allocation, and the caller established the type.
        Ok(unsafe {
            slice::from_raw_parts_mut(
                self.base.cast::<MaybeUninit<T>>().as_ptr().add(span.start),
                span.len(),
            )
        })
    }
}

/// Whether `owner` is the only handle of its allocation (S2).
///
/// This is the check of `Arc::get_mut`. No `Weak` to these owners is ever
/// made, and a new strong handle can only be cloned from an existing one, so
/// a holder of `&mut` to a handle that reads a count of one stays alone. The
/// fence pairs with the release decrement of every dropped handle, so their
/// reads happen before a later write.
fn is_unique<T: ?Sized>(owner: &Arc<T>) -> bool {
    if Arc::strong_count(owner) != 1 {
        return false;
    }
    fence(Ordering::Acquire);
    true
}

/// Shared, type-erased ownership of an external payload. It has no byte view.
///
/// # Examples
/// ```
/// use tenferro_core::storage::ExternalPayload;
/// let payload = ExternalPayload::new(String::from("opaque"));
/// assert_eq!(payload.get::<String>().map(String::as_str), Some("opaque"));
/// assert!(payload.get::<u64>().is_none());
/// ```
#[derive(Clone)]
pub struct ExternalPayload(Arc<dyn Any + Send + Sync>);

impl ExternalPayload {
    /// Own a payload without exposing its representation.
    ///
    /// # Examples
    /// ```
    /// let payload = tenferro_core::storage::ExternalPayload::new(42_u32);
    /// assert_eq!(payload.get::<u32>(), Some(&42));
    /// ```
    pub fn new<T: Send + Sync + 'static>(value: T) -> Self {
        Self(Arc::new(value))
    }

    /// Borrow the payload only when its concrete type matches.
    ///
    /// # Examples
    /// ```
    /// let payload = tenferro_core::storage::ExternalPayload::new(42_u32);
    /// assert_eq!(payload.get::<i32>(), None);
    /// ```
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.0.downcast_ref()
    }
}

/// Immutable foreign host allocation with a release handle.
///
/// The logical layout is separate. Mapping a borrowed span requires evidence
/// that every item in that span, including any padding, is initialised.
///
/// # Examples
/// ```
/// use tenferro_core::storage::ReadOnlyHost;
/// let mut values = vec![1_i32, 2];
/// let ptr = std::ptr::NonNull::new(values.as_mut_ptr()).unwrap();
/// // SAFETY: the box owns two immutable, initialised elements until release.
/// let storage = unsafe { ReadOnlyHost::new(ptr, 2, true, move || drop(values)) };
/// assert_eq!(storage.span(0..2), Some(&[1, 2][..]));
/// ```
pub struct ReadOnlyHost<T> {
    ptr: NonNull<T>,
    len: usize,
    span_initialised: bool,
    release: Option<Box<dyn FnOnce() + Send + Sync>>,
}

// SAFETY (S1): the constructor requires a stable immutable allocation through
// release. Transfer and sharing also require the corresponding traits of T.
unsafe impl<T: Send> Send for ReadOnlyHost<T> {}
// SAFETY (S1): only shared slices can be constructed, and T is Sync.
unsafe impl<T: Sync> Sync for ReadOnlyHost<T> {}

impl<T> ReadOnlyHost<T> {
    /// Adopt a foreign span without constructing a writable owner.
    ///
    /// # Safety
    /// `ptr` is aligned and the `len` elements fit in a single allocation
    /// with a byte length at most `isize::MAX`. The allocation remains stable
    /// and is not mutated until `release` runs. If `span_initialised` is true,
    /// every element must be a valid `T` throughout that period. The release
    /// handle must be callable on any thread. For an empty span an aligned
    /// dangling pointer is permitted.
    ///
    /// # Examples
    /// ```
    /// use tenferro_core::storage::ReadOnlyHost;
    /// let ptr = std::ptr::NonNull::<i32>::dangling();
    /// // SAFETY: nothing is borrowed or released for the empty span.
    /// let storage = unsafe { ReadOnlyHost::new(ptr, 0, false, || {}) };
    /// assert_eq!(storage.span(0..0), Some(&[][..]));
    /// ```
    pub unsafe fn new(
        ptr: NonNull<T>,
        len: usize,
        span_initialised: bool,
        release: impl FnOnce() + Send + Sync + 'static,
    ) -> Self {
        Self {
            ptr,
            len,
            span_initialised,
            release: Some(Box::new(release)),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn readable_prefix(&self, end: usize) -> bool {
        end <= self.len && (end == 0 || self.span_initialised)
    }

    /// Borrow a checked span, or return `None` without forming a reference
    /// if it is out of bounds or its initialisation is not established.
    ///
    /// # Examples
    /// ```
    /// use tenferro_core::storage::ReadOnlyHost;
    /// let ptr = std::ptr::NonNull::<i32>::dangling();
    /// // SAFETY: the span is empty.
    /// let storage = unsafe { ReadOnlyHost::new(ptr, 0, false, || {}) };
    /// assert!(storage.span(0..1).is_none());
    /// ```
    pub fn span(&self, range: std::ops::Range<usize>) -> Option<&[T]> {
        let count = range.end.checked_sub(range.start)?;
        if range.end > self.len {
            return None;
        }
        if count == 0 {
            return Some(&[]);
        }
        if !self.span_initialised {
            return None;
        }
        // SAFETY (S1, S6): the constructor established provenance, alignment,
        // immutability and validity for the entire span, and the range fits it.
        Some(unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().add(range.start), count) })
    }
}

impl<T> Drop for ReadOnlyHost<T> {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release();
        }
    }
}
