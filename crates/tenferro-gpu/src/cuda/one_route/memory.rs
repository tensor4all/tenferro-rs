//! Device memory of one allocation, or of a part that was imported.

use std::{
    fmt,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

use t4a_cuda_runtime as rt;
use tenferro_core::{
    op::Error,
    storage::{AllocationId, DeviceMemory, Domain},
};

use super::retire::{Import, Retirement, Uses};

/// Every allocation of an engine starts at a multiple of this many bytes.
pub(super) const ALIGNMENT: usize = 256;

/// Memory of one CUDA engine.
///
/// It may outlive the engine and be dropped on any thread. The drop enqueues
/// the release on the stream of the engine, after all work submitted before
/// (S3).
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::Tensor;
/// use tenferro_gpu::cuda::one_route::Memory;
/// fn is_cuda(x: &Tensor) -> bool { x.device::<Memory>().is_some() }
/// ```
pub struct Memory {
    /// Empty only while it is dropped. The lock is held for single calls of the
    /// runtime, which never come back here.
    buffer: Mutex<Option<Buffer>>,
    place: Place,
    domain: Domain,
    uses: Uses,
    retirement: Arc<Retirement<Buffer>>,
}

/// What the core asks about memory. It never changes.
#[derive(Debug)]
pub(super) struct Place {
    pub(super) allocation: AllocationId,
    /// Start within the allocation.
    pub(super) offset: usize,
    pub(super) bytes: usize,
    pub(super) alignment: usize,
    pub(super) writable: bool,
}

/// A buffer of the runtime. The core tracks which elements of a tensor are
/// initialised, so the difference matters only to the runtime.
pub(super) enum Buffer {
    Fresh(rt::UninitBuffer),
    /// Written completely.
    Filled(rt::Buffer),
    /// Of another library. Its import counts until the buffer is released.
    Imported(
        rt::Buffer,
        #[expect(dead_code, reason = "only its drop matters")] Import,
    ),
}

impl Buffer {
    fn len(&self) -> usize {
        match self {
            Self::Fresh(buffer) => buffer.len(),
            Self::Filled(buffer) | Self::Imported(buffer, _) => buffer.len(),
        }
    }
}

impl Memory {
    /// Memory that the engine allocated, and that nothing else reaches.
    pub(super) fn new(
        buffer: Buffer,
        domain: Domain,
        retirement: &Arc<Retirement<Buffer>>,
    ) -> Self {
        let place = Place {
            allocation: AllocationId::new(),
            offset: 0,
            bytes: buffer.len(),
            alignment: ALIGNMENT,
            writable: true,
        };
        Self::at(place, buffer, domain, Uses::default(), retirement)
    }

    pub(super) fn at(
        place: Place,
        buffer: Buffer,
        domain: Domain,
        uses: Uses,
        retirement: &Arc<Retirement<Buffer>>,
    ) -> Self {
        Self {
            buffer: Mutex::new(Some(buffer)),
            place,
            domain,
            uses,
            retirement: Arc::clone(retirement),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Option<Buffer>> {
        // The buffer is whole whenever a callee may panic.
        self.buffer.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Records that work which is submitted now writes this memory.
    pub(super) fn wrote(&self) {
        self.retirement.wrote(&self.uses, self.place.bytes);
    }

    /// Records that work which is submitted now reads this memory.
    pub(super) fn read(&self) {
        self.retirement.read(&self.uses);
    }

    /// Lends the buffer to one call of the runtime.
    pub(super) fn with<R>(&self, call: impl FnOnce(&Buffer) -> R) -> Result<R, Error> {
        self.lock().as_ref().map(call).ok_or_else(gone)
    }

    /// Lends the buffer as an initialised one, which it stays.
    ///
    /// # Safety
    /// Work that writes every byte of this memory was enqueued on the stream of
    /// its engine, before any work that reads it.
    pub(super) unsafe fn with_filled<R>(
        &self,
        call: impl FnOnce(&rt::Buffer) -> R,
    ) -> Result<R, Error> {
        let mut slot = self.lock();
        let filled = match slot.take().ok_or_else(gone)? {
            // SAFETY: forwarded to the caller.
            Buffer::Fresh(buffer) => Buffer::Filled(unsafe { buffer.assume_init() }),
            filled => filled,
        };
        match slot.insert(filled) {
            Buffer::Filled(buffer) | Buffer::Imported(buffer, _) => Ok(call(buffer)),
            Buffer::Fresh(_) => Err(gone()),
        }
    }
}

/// INVARIANT: only `drop` empties the slot, and nobody can borrow the memory
/// then. It is an error so that a mistake here does not panic.
fn gone() -> Error {
    Error::Device("the device memory is already released".into())
}

impl DeviceMemory for Memory {
    fn domain(&self) -> Domain {
        self.domain
    }

    fn allocation(&self) -> AllocationId {
        self.place.allocation.clone()
    }

    fn byte_len(&self) -> usize {
        self.place.bytes
    }

    fn byte_offset(&self) -> usize {
        self.place.offset
    }

    fn alignment(&self) -> usize {
        self.place.alignment
    }

    fn is_writable(&self) -> bool {
        self.place.writable
    }

    fn quarantine(&self) -> Option<String> {
        self.retirement.quarantine(&self.uses)
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        if let Some(buffer) = self.lock().take() {
            self.retirement
                .release(buffer, self.place.bytes, &self.uses);
        }
    }
}

impl fmt::Debug for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Memory")
            .field("place", &self.place)
            .field("domain", &self.domain)
            .finish_non_exhaustive()
    }
}
