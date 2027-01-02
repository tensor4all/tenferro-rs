//! Where bytes live and who owns them (S1–S6).

mod allocation;
mod counted;
pub(crate) mod first_touch;
mod native;
pub use allocation::AllocationId;

/// Number of parallel first-touch passes started on this thread.
///
/// Test and benchmark instrumentation for tenferro-rs#3527; not stable API.
#[doc(hidden)]
#[must_use]
pub fn first_touch_count() -> u64 {
    first_touch::touch_count()
}
use allocation::Extent;
use counted::Counted;
pub(crate) use native::Native;
pub use native::{HostPool, PoolStats};

use crate::{
    error::Error,
    tensor::{Element, ExternalType, TensorError},
};
use std::{
    any::Any,
    fmt,
    mem::MaybeUninit,
    num::NonZeroU64,
    ops::Range,
    ptr::NonNull,
    slice,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

/// The bytes of a tensor. Cloning shares them.
#[derive(Clone)]
pub(crate) enum Storage {
    Host(HostBlock),
    Device(DeviceBlock),
    External(ExternalPayload),
    /// An output that the entry has not allocated yet, or a donated operand
    /// whose storage moved into its target. No user can reach such a tensor.
    Vacant,
}

impl Storage {
    #[inline]
    pub(crate) fn is_vacant(&self) -> bool {
        matches!(self, Self::Vacant)
    }

    /// The device memory, if it is a backend's `M`.
    #[inline]
    pub(crate) fn device<M: DeviceMemory>(&self) -> Option<&M> {
        let Self::Device(block) = self else {
            return None;
        };
        (block.memory() as &dyn Any).downcast_ref()
    }

    /// K3b: storage that may be written through this handle alone. The answer
    /// lasts for a caller that owns the tensor or borrows it exclusively, as
    /// the entry does with destinations and consumed operands.
    #[inline]
    pub(crate) fn check_writable(&self) -> Result<(), Error> {
        let (writable, exclusive) = match self {
            Self::Host(block) => return Ok(block.check_writable()?),
            Self::Device(block) => (block.0.writable, block.is_exclusive()),
            Self::External(_) | Self::Vacant => (false, false),
        };
        match (writable, exclusive) {
            (true, true) => Ok(()),
            (true, false) => Err(TensorError::SharedStorage.into()),
            (false, _) => Err(TensorError::ReadOnly.into()),
        }
    }

    /// S2: storage whose elements an output may take over. Adopted host
    /// buffers stay with the owner that releases them.
    #[inline]
    pub(crate) fn is_donatable(&self) -> bool {
        match self {
            Self::Host(block) => block.is_native() && block.check_writable().is_ok(),
            Self::Device(_) => self.check_writable().is_ok(),
            Self::External(_) | Self::Vacant => false,
        }
    }

    /// Whether the allocation holds elements `0..end` of `size` bytes.
    #[inline]
    pub(crate) fn holds(&self, end: usize, size: usize) -> bool {
        match self {
            Self::Host(block) => end <= block.len,
            Self::Device(block) => end
                .checked_mul(size)
                .is_some_and(|bytes| bytes <= block.0.extent.len()),
            Self::External(_) => true,
            Self::Vacant => false,
        }
    }

    /// Bytes of an element span, comparable within one address space (K3).
    #[inline]
    pub(crate) fn reach(&self, span: Range<usize>, size: usize) -> Result<Reach, Error> {
        let (space, base) = match self {
            Self::Host(block) => (0, block.base.as_ptr().addr()),
            Self::Device(block) => (block.0.extent.space(), block.0.extent.start()),
            // Opaque payloads and missing storage expose no bytes.
            Self::External(_) | Self::Vacant => return Ok(Reach::NONE),
        };
        let address = |index: usize| {
            let bytes = index.checked_mul(size)?;
            base.checked_add(bytes)
        };
        match (address(span.start), address(span.end)) {
            (Some(start), Some(end)) => Ok(Reach { space, start, end }),
            _ => Err(Error::Layout),
        }
    }
}

/// A byte range inside host memory (space 0) or one device allocation.
#[derive(Clone, Copy)]
pub(crate) struct Reach {
    space: u64,
    start: usize,
    end: usize,
}

impl Reach {
    const NONE: Self = Self {
        space: 0,
        start: 0,
        end: 0,
    };

    #[inline]
    pub(crate) fn overlaps(self, other: Self) -> bool {
        // Empty ranges overlap nothing.
        self.space == other.space && self.start.max(other.start) < self.end.min(other.end)
    }
}

/// Identity of one ordered device stream and its memory (S3).
///
/// # Examples
///
/// ```
/// use tenferro_core::storage::Domain;
/// assert_ne!(Domain::new(), Domain::new());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Domain(NonZeroU64);

impl Domain {
    /// Creates a domain that differs from every other one of the process.
    ///
    /// # Examples
    ///
    /// ```
    /// let domain = tenferro_core::storage::Domain::new();
    /// assert_eq!(domain, domain);
    /// ```
    #[allow(clippy::new_without_default)] // Each call gives another identity.
    pub fn new() -> Self {
        Self(next_id())
    }
}

/// Process-wide identity for domains, device allocations and submissions.
pub(crate) fn next_id() -> NonZeroU64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    // 2^64 increments cannot happen; the fallback only avoids a panic path.
    NonZeroU64::new(id).unwrap_or(NonZeroU64::MIN)
}

/// Device memory of one tensor allocation, implemented by a backend (S3).
///
/// Dropping the box is the release: on any thread, the implementation hands
/// the allocation and its completion frontier to retirement state that may
/// outlive the engine.
///
/// Everything but [`quarantine`](Self::quarantine) is asked once, when the
/// memory becomes a tensor, and checked there (K3, K3b).
///
/// # Examples
///
/// ```
/// use tenferro_core::storage::{AllocationId, DeviceMemory, Domain};
/// #[derive(Debug)]
/// struct Fake(Domain, AllocationId);
/// impl DeviceMemory for Fake {
///     fn domain(&self) -> Domain { self.0 }
///     fn allocation(&self) -> AllocationId { self.1.clone() }
///     fn byte_len(&self) -> usize { 64 }
///     fn alignment(&self) -> usize { 16 }
///     fn is_writable(&self) -> bool { true }
/// }
/// let memory: Box<dyn DeviceMemory> = Box::new(Fake(Domain::new(), AllocationId::new()));
/// assert!(memory.is_writable());
/// ```
pub trait DeviceMemory: Any + fmt::Debug + Send + Sync {
    /// The domain whose stream orders all work on this memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::storage::{DeviceMemory, Domain};
    /// fn domain(memory: &dyn DeviceMemory) -> Domain { memory.domain() }
    /// ```
    fn domain(&self) -> Domain;

    /// The allocation that these bytes are part of: a clone of the one identity
    /// that all descriptors of the allocation share. Bytes that another live
    /// descriptor reaches are neither written nor donated.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::storage::{AllocationId, DeviceMemory};
    /// fn allocation(memory: &dyn DeviceMemory) -> AllocationId { memory.allocation() }
    /// ```
    fn allocation(&self) -> AllocationId;

    /// Usable bytes from [`byte_offset`](Self::byte_offset) on.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::storage::DeviceMemory;
    /// fn byte_len(memory: &dyn DeviceMemory) -> usize { memory.byte_len() }
    /// ```
    fn byte_len(&self) -> usize;

    /// Start of these bytes within the allocation. Only imports that share an
    /// allocation need another value than zero.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::storage::DeviceMemory;
    /// fn byte_offset(memory: &dyn DeviceMemory) -> usize { memory.byte_offset() }
    /// ```
    fn byte_offset(&self) -> usize {
        0
    }

    /// A power of two that divides the device address of the first of these
    /// bytes. A kernel needs elements aligned to their size, 16 bytes for the
    /// largest one; memory with less is refused.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::storage::DeviceMemory;
    /// fn holds_complex64(memory: &dyn DeviceMemory) -> bool { memory.alignment() >= 16 }
    /// ```
    fn alignment(&self) -> usize;

    /// Whether kernels may write here. `true` promises that the provider
    /// permits writes and that every other use of these bytes goes through a
    /// tensor with the same [`allocation`](Self::allocation). This holds for
    /// an import as well; one that cannot promise it returns `false`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::storage::DeviceMemory;
    /// fn is_writable(memory: &dyn DeviceMemory) -> bool { memory.is_writable() }
    /// ```
    fn is_writable(&self) -> bool;

    /// Why the memory must not be used now, if work that may write it has no
    /// proven completion (S5).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::storage::DeviceMemory;
    /// fn quarantine(memory: &dyn DeviceMemory) -> Option<String> { memory.quarantine() }
    /// ```
    fn quarantine(&self) -> Option<String> {
        None
    }
}

/// Shared ownership of device memory.
#[derive(Clone)]
pub(crate) struct DeviceBlock(Counted<DeviceSpan>);

/// Device memory with what it said when it was accepted. Later checks use
/// these facts, so an answer cannot change between a check and its use.
struct DeviceSpan {
    /// Dropped before `memory`: no tensor uses the bytes any more, and the
    /// release may run code of the backend.
    extent: Extent,
    memory: Box<dyn DeviceMemory>,
    domain: Domain,
    writable: bool,
}

impl DeviceBlock {
    /// Accepts memory for elements `0..end` of `size` bytes each (K3). Both
    /// ways into a tensor, allocation and import, pass here.
    pub(crate) fn new(
        memory: Box<dyn DeviceMemory>,
        end: usize,
        size: usize,
    ) -> Result<Self, (TensorError, Box<dyn DeviceMemory>)> {
        let (offset, bytes) = (memory.byte_offset(), memory.byte_len());
        let fits = end.checked_mul(size).is_some_and(|needed| needed <= bytes);
        let Some(last) = offset.checked_add(bytes).filter(|_| fits) else {
            return Err((TensorError::Length, memory));
        };
        let alignment = memory.alignment();
        // Without elements no address is ever used.
        if end > 0 && !(alignment.is_power_of_two() && alignment >= size) {
            return Err((TensorError::Alignment, memory));
        }
        Ok(Self(Counted::new(DeviceSpan {
            extent: Extent::new(memory.allocation(), offset..last),
            domain: memory.domain(),
            writable: memory.is_writable(),
            memory,
        })))
    }

    pub(crate) fn memory(&self) -> &dyn DeviceMemory {
        &*self.0.memory
    }

    #[inline]
    pub(crate) fn domain(&self) -> Domain {
        self.0.domain
    }

    /// S2, K3b: whether these bytes are reached through this handle alone at
    /// this moment. The count of the handle covers its clones, the extent every
    /// other descriptor that is registered for the allocation.
    ///
    /// This is a check at admission and not a lock. It excludes overlapping
    /// descriptors that are registered when it runs; it does not prevent that
    /// one is registered later, even while the call still runs. Such a
    /// descriptor does no harm to the call: it is used only by work of the same
    /// domain, whose stream orders that after the work of the call (S3).
    fn is_exclusive(&self) -> bool {
        self.0.appears_exclusive() && self.0.extent.is_exclusive()
    }

    /// S3, S5: memory that an engine of `domain` may use now.
    pub(crate) fn check_usable(&self, domain: Domain) -> Result<(), Error> {
        if self.0.domain != domain {
            return Err(Error::Domain);
        }
        let quarantine = self.0.memory.quarantine();
        quarantine.map_or(Ok(()), |cause| Err(Error::Quarantined(cause)))
    }
}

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
// INVARIANT: the read-only owner is never read; it is held for its release.
#[allow(dead_code)]
enum Owner {
    Native(Native),
    Adopted(Counted<dyn Any + Send + Sync>),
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
            owner: Owner::Adopted(Counted::erased(buffer)),
        }
    }

    pub(crate) fn read_only<T: Element>(host: ReadOnlyHost<T>) -> Self {
        Self {
            base: host.ptr.cast(),
            len: host.len,
            owner: Owner::ReadOnly(Arc::new(host)),
        }
    }

    #[inline]
    fn is_native(&self) -> bool {
        matches!(self.owner, Owner::Native(_))
    }

    /// The payload bytes of a freshly allocated native block, once.
    pub(crate) fn fresh_bytes_mut(&mut self) -> Option<&mut [MaybeUninit<u8>]> {
        match &mut self.owner {
            Owner::Native(owner) => owner.fresh_bytes_mut(),
            Owner::Adopted(_) | Owner::ReadOnly(_) => None,
        }
    }

    /// K3b: whether a write would be admitted now. It gives no access; the
    /// write itself proves it again in [`span_mut`](Self::span_mut).
    #[inline]
    pub(crate) fn check_writable(&self) -> Result<(), TensorError> {
        match &self.owner {
            Owner::Native(owner) => shared_unless(owner.appears_exclusive()),
            Owner::Adopted(owner) => shared_unless(owner.appears_exclusive()),
            Owner::ReadOnly(_) => Err(TensorError::ReadOnly),
        }
    }

    /// S2, K3b: proves that this is the only handle of writable storage, and
    /// stays it while it is borrowed.
    #[inline]
    fn prove_writable(&mut self) -> Result<(), TensorError> {
        match &mut self.owner {
            Owner::Native(owner) => shared_unless(owner.is_exclusive()),
            Owner::Adopted(owner) => shared_unless(owner.is_exclusive()),
            Owner::ReadOnly(_) => Err(TensorError::ReadOnly),
        }
    }

    /// Borrows the elements of `span`.
    ///
    /// # Safety
    /// `T` is the element type of the block and every element of `span` is
    /// initialised.
    #[inline]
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
    #[inline]
    pub(crate) unsafe fn span_mut<T: Element>(
        &mut self,
        span: Range<usize>,
    ) -> Result<&mut [MaybeUninit<T>], TensorError> {
        self.prove_writable()?;
        if span.start > span.end || span.end > self.len {
            return Err(TensorError::Length);
        }
        // SAFETY (K3b): `prove_writable` showed that this exclusive borrow
        // holds the only handle, the span is inside the allocation, and the
        // caller established the type.
        Ok(unsafe {
            slice::from_raw_parts_mut(
                self.base.cast::<MaybeUninit<T>>().as_ptr().add(span.start),
                span.len(),
            )
        })
    }
}

#[inline]
fn shared_unless(exclusive: bool) -> Result<(), TensorError> {
    if exclusive {
        Ok(())
    } else {
        Err(TensorError::SharedStorage)
    }
}

/// Shared, type-erased ownership of an external payload. It has no byte view;
/// the only access is by the concrete type (S1).
///
/// # Examples
/// ```
/// use tenferro_core::storage::ExternalPayload;
/// let payload = ExternalPayload::new(String::from("opaque"));
/// assert_eq!(payload.get::<String>().map(String::as_str), Some("opaque"));
/// assert!(payload.get::<u64>().is_none());
/// ```
#[derive(Clone)]
pub struct ExternalPayload {
    owner: Arc<dyn Any + Send + Sync>,
    ty: ExternalType,
}

impl ExternalPayload {
    /// Owns a payload without exposing its representation.
    ///
    /// # Examples
    /// ```
    /// let payload = tenferro_core::storage::ExternalPayload::new(42_u32);
    /// assert_eq!(payload.get::<u32>(), Some(&42));
    /// ```
    pub fn new<T: Send + Sync + 'static>(value: T) -> Self {
        Self {
            owner: Arc::new(value),
            ty: ExternalType::of::<T>(),
        }
    }

    /// Borrows the payload only when its concrete type matches.
    ///
    /// # Examples
    /// ```
    /// let payload = tenferro_core::storage::ExternalPayload::new(42_u32);
    /// assert_eq!(payload.get::<i32>(), None);
    /// ```
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.owner.downcast_ref()
    }

    /// The identity of the payload's type.
    ///
    /// # Examples
    /// ```
    /// use tenferro_core::{storage::ExternalPayload, tensor::ExternalType};
    /// assert_eq!(ExternalPayload::new(1_u8).ty(), ExternalType::of::<u8>());
    /// ```
    pub fn ty(&self) -> ExternalType {
        self.ty
    }
}

impl fmt::Debug for ExternalPayload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ExternalPayload").field(&self.ty).finish()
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

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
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

impl<T> fmt::Debug for ReadOnlyHost<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadOnlyHost")
            .field("len", &self.len)
            .field("span_initialised", &self.span_initialised)
            .finish_non_exhaustive()
    }
}

impl<T> Drop for ReadOnlyHost<T> {
    fn drop(&mut self) {
        if let Some(release) = self.release.take() {
            release();
        }
    }
}
