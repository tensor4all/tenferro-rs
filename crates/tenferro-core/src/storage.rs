//! Native and imported host storage (S1).

mod native;
pub use native::HostPool;
pub(crate) use native::Native;

use crate::tensor::{DType, Element, TensorError};
use std::{any::Any, mem::MaybeUninit, ptr::NonNull, sync::Arc};

// Claims do not participate in host storage ownership. Keep immutable foreign
// allocations separate from native buffers so they cannot become writable.
#[derive(Clone)]
pub(crate) enum HostBlock {
    Native(Native),
    Adopted {
        owner: Arc<dyn Any + Send + Sync>,
        len: usize,
    },
    ReadOnly {
        owner: Arc<dyn Any + Send + Sync>,
        len: usize,
        readable: bool,
    },
    /// Non-owning read view used only while a donated target owns the block.
    Borrowed {
        ptr: NonNull<u8>,
        len: usize,
        dtype: DType,
    },
}

// SAFETY: the borrowed variant is created and dropped inside one validated
// invocation, while the donated target keeps the allocation alive on the same
// thread. All owning variants are Send and Sync.
unsafe impl Send for HostBlock {}
unsafe impl Sync for HostBlock {}

impl HostBlock {
    pub(crate) fn backing_len(&self) -> usize {
        match self {
            HostBlock::Native(owner) => owner.len(),
            HostBlock::Adopted { len, .. }
            | HostBlock::ReadOnly { len, .. }
            | HostBlock::Borrowed { len, .. } => *len,
        }
    }

    pub(crate) fn is_native(&self) -> bool {
        matches!(self, HostBlock::Native(_))
    }

    pub(crate) fn base_address(&self, dtype: DType) -> Result<usize, TensorError> {
        macro_rules! address {
            ($t:ty) => {{
                match self {
                    HostBlock::Native(owner) => owner.payload_address(),
                    HostBlock::Adopted { owner, .. } => owner
                        .downcast_ref::<hostbuf::Buffer<$t>>()
                        .ok_or(TensorError::DType)?
                        .as_slice()
                        .as_ptr() as usize,
                    HostBlock::ReadOnly { owner, .. } => owner
                        .downcast_ref::<ReadOnlyHost<$t>>()
                        .ok_or(TensorError::DType)?
                        .base_address(),
                    HostBlock::Borrowed {
                        ptr,
                        dtype: block_dtype,
                        ..
                    } => {
                        if *block_dtype != <$t>::TYPE {
                            return Err(TensorError::DType);
                        }
                        ptr.as_ptr() as usize
                    }
                }
            }};
        }
        Ok(match dtype {
            DType::F32 => address!(f32),
            DType::F64 => address!(f64),
            DType::I32 => address!(i32),
            DType::I64 => address!(i64),
            DType::Bool => address!(bool),
            DType::C32 => address!(num_complex::Complex32),
            DType::C64 => address!(num_complex::Complex64),
        })
    }

    pub(crate) fn is_read_only(&self) -> bool {
        matches!(
            self,
            HostBlock::ReadOnly { .. } | HostBlock::Borrowed { .. }
        )
    }

    pub(crate) fn writable_exclusive(&self) -> bool {
        match self {
            HostBlock::Native(owner) => owner.is_unique(),
            HostBlock::Adopted { owner, .. } => Arc::strong_count(owner) == 1,
            HostBlock::ReadOnly { .. } | HostBlock::Borrowed { .. } => false,
        }
    }

    pub(crate) fn writable_slice_mut<T: Element>(&mut self) -> Option<&mut [T]> {
        match self {
            HostBlock::Native(owner) => owner.as_unique_slice_mut::<T>(),
            HostBlock::Adopted { owner, .. } => Arc::get_mut(owner)
                .and_then(|any| (any as &mut dyn Any).downcast_mut::<hostbuf::Buffer<T>>())
                .map(|buffer| buffer.as_mut_slice()),
            HostBlock::ReadOnly { .. } | HostBlock::Borrowed { .. } => None,
        }
    }

    pub(crate) fn maybe_uninit_mut<T: Element>(&mut self) -> Option<&mut [MaybeUninit<T>]> {
        match self {
            HostBlock::Native(owner) => owner.as_maybe_uninit_mut::<T>(),
            HostBlock::Adopted { .. } => {
                let slice = self.writable_slice_mut::<T>()?;
                // SAFETY (K2): MaybeUninit<T> has the same layout as T; the
                // caller overwrites every logical element before finish.
                Some(unsafe {
                    std::slice::from_raw_parts_mut(
                        slice.as_mut_ptr().cast::<MaybeUninit<T>>(),
                        slice.len(),
                    )
                })
            }
            HostBlock::ReadOnly { .. } | HostBlock::Borrowed { .. } => None,
        }
    }

    pub(crate) fn borrowed(&self, dtype: DType) -> Result<Self, TensorError> {
        macro_rules! ptr {
            ($t:ty) => {{
                match self {
                    HostBlock::Native(owner) => {
                        owner.as_slice::<$t>().ok_or(TensorError::DType)?.as_ptr() as *mut u8
                    }
                    HostBlock::Adopted { owner, .. } => owner
                        .downcast_ref::<hostbuf::Buffer<$t>>()
                        .ok_or(TensorError::DType)?
                        .as_slice()
                        .as_ptr() as *mut u8,
                    HostBlock::ReadOnly { .. } | HostBlock::Borrowed { .. } => {
                        return Err(TensorError::ReadOnly)
                    }
                }
            }};
        }
        let ptr = match dtype {
            DType::F32 => ptr!(f32),
            DType::F64 => ptr!(f64),
            DType::I32 => ptr!(i32),
            DType::I64 => ptr!(i64),
            DType::Bool => ptr!(bool),
            DType::C32 => ptr!(num_complex::Complex32),
            DType::C64 => ptr!(num_complex::Complex64),
        };
        Ok(HostBlock::Borrowed {
            // SAFETY: a slice pointer from a live allocation is never null.
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            len: self.backing_len(),
            dtype,
        })
    }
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

    pub(crate) fn base_address(&self) -> usize {
        self.ptr.as_ptr() as usize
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
