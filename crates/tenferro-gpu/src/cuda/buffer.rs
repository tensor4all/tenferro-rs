//! The device memory behind one CUDA tensor: a buffer of the runtime's pool, or a block of the
//! device allocator (#3030).
//!
//! With `TENFERRO_CUDA_ALLOCATOR=vmm`, tensor storage comes from the coalescing allocator of
//! [`crate::device_alloc`], on the runtime's stream; otherwise it comes from the stream-ordered
//! `CUmemoryPool` that `t4a-cuda-runtime` owns. Both stay live in every runtime: small launch
//! geometry, extension scratch and the transfer staging still come from the pool, and a tensor
//! built from a pool buffer (an upload through the runtime, a cross-runtime copy) keeps it.
//!
//! **Why a device block is safe to hand to a launch as a raw address.** A runtime has one
//! stream, every launch and copy that names a tensor of a runtime runs on that stream (the
//! engine refuses a tensor of another allocation domain before it builds a launch), and the
//! allocator gives a freed block only to later work on the same stream. So a block dropped right
//! after its last use was enqueued is reused only by work ordered after that use — the same
//! guarantee `cuMemFreeAsync` gives a pool buffer. The pool path keeps the runtime's own
//! registration and domain checks.

use cudarc::driver::sys;
use t4a_cuda_runtime::{Arg, Buffer, RawResource, RawScope, UninitBuffer};

use super::runtime::CudaRuntime;
use super::vmm::DeviceAllocation;

/// Alignment of every tensor allocation, in bytes: what the pool path always requested, and
/// the alignment `cuMemAlloc` guarantees (the device allocator's blocks share it).
pub(crate) const STORAGE_ALIGN: usize = 256;

/// One initialised device allocation that a tensor, or a launch argument, owns.
///
/// A seam type: the doc-hidden launch, vendor and contraction entries take it, so the
/// repository's seam tests can drive them with buffers they upload themselves.
#[doc(hidden)]
pub enum CudaBuffer {
    /// A buffer of the runtime's pool.
    Pool(Buffer),
    /// A block of the device allocator.
    #[allow(private_interfaces)]
    Device(DeviceAllocation),
}

impl CudaBuffer {
    /// Length in bytes.
    pub fn len(&self) -> usize {
        match self {
            Self::Pool(buffer) => buffer.len(),
            Self::Device(block) => block.byte_len(),
        }
    }

    /// Whether the allocation holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The kernel argument that passes this allocation's device address.
    pub fn arg(&self) -> Arg<'_> {
        match self {
            Self::Pool(buffer) => Arg::DevicePtr(buffer),
            Self::Device(block) => Arg::U64(block.address()),
        }
    }

    /// The resource a raw scope registers for this allocation; `None` for a device block,
    /// which is not a runtime buffer and needs no registration (see the module docs).
    pub(crate) fn resource(&self) -> Option<RawResource<'_>> {
        match self {
            Self::Pool(buffer) => Some(RawResource::Buffer(buffer)),
            Self::Device(_) => None,
        }
    }

    /// The device address inside `scope`.
    ///
    /// # Errors
    ///
    /// The runtime's refusal of a pool buffer it does not own or that was not registered.
    pub(crate) fn device_ptr(&self, scope: &RawScope<'_>) -> t4a_cuda_runtime::Result<u64> {
        match self {
            Self::Pool(buffer) => scope.device_ptr(buffer),
            Self::Device(block) => Ok(block.address()),
        }
    }

    /// The device address of the checked span `offset..offset + len` inside `scope`.
    ///
    /// # Errors
    ///
    /// [`t4a_cuda_runtime::Error::OutOfRange`] when the span leaves the allocation, and the
    /// runtime's refusal of a pool buffer it does not own or that was not registered.
    pub(crate) fn device_ptr_range(
        &self,
        scope: &RawScope<'_>,
        offset: usize,
        len: usize,
    ) -> t4a_cuda_runtime::Result<u64> {
        match self {
            Self::Pool(buffer) => scope.device_ptr_range(buffer, offset, len),
            Self::Device(block) => {
                check_span(block.byte_len(), offset, len)?;
                Ok(block.address() + offset as u64)
            }
        }
    }
}

impl From<Buffer> for CudaBuffer {
    fn from(buffer: Buffer) -> Self {
        Self::Pool(buffer)
    }
}

impl std::fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let source = match self {
            Self::Pool(_) => "pool",
            Self::Device(_) => "device allocator",
        };
        f.debug_struct("CudaBuffer")
            .field("source", &source)
            .field("len", &self.len())
            .finish()
    }
}

/// A device allocation whose contents a launch has not written yet.
pub(crate) enum CudaUninitBuffer {
    /// An uninitialised buffer of the runtime's pool.
    Pool(UninitBuffer),
    /// A block of the device allocator.
    Device(DeviceAllocation),
}

impl CudaUninitBuffer {
    /// Length in bytes.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Pool(buffer) => buffer.len(),
            Self::Device(block) => block.byte_len(),
        }
    }

    /// The kernel argument for a launch that fully overwrites this allocation.
    pub(crate) fn arg(&self) -> Arg<'_> {
        match self {
            Self::Pool(buffer) => Arg::DevicePtrUninit(buffer),
            Self::Device(block) => Arg::U64(block.address()),
        }
    }

    /// Declare the contents initialised.
    ///
    /// # Safety
    ///
    /// As [`UninitBuffer::assume_init`]: every byte must have been written by work admitted on
    /// the runtime's stream, ordered before any read.
    pub(crate) unsafe fn assume_init(self) -> CudaBuffer {
        match self {
            // SAFETY: forwarded to the caller's contract.
            Self::Pool(buffer) => CudaBuffer::Pool(unsafe { buffer.assume_init() }),
            Self::Device(block) => CudaBuffer::Device(block),
        }
    }
}

impl std::fmt::Debug for CudaUninitBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let source = match self {
            Self::Pool(_) => "pool",
            Self::Device(_) => "device allocator",
        };
        f.debug_struct("CudaUninitBuffer")
            .field("source", &source)
            .finish_non_exhaustive()
    }
}

/// The registered resources of `buffers`: one per pool buffer, none for a device block.
pub(crate) fn resources<'a, const N: usize>(buffers: [&'a CudaBuffer; N]) -> Vec<RawResource<'a>> {
    buffers
        .into_iter()
        .filter_map(CudaBuffer::resource)
        .collect()
}

/// Check `offset + required <= len`, overflow included, in the runtime's error vocabulary.
fn check_span(len: usize, offset: usize, required: usize) -> t4a_cuda_runtime::Result<()> {
    match offset.checked_add(required) {
        Some(end) if end <= len => Ok(()),
        _ => Err(t4a_cuda_runtime::Error::OutOfRange {
            len,
            offset,
            required,
        }),
    }
}

/// A pool buffer for a transfer the runtime serves only on pool buffers: the tensor's own, or a
/// pool copy of a device block that lives as long as the view.
pub(crate) enum PoolView<'a> {
    /// The tensor's own pool buffer.
    Borrowed(&'a Buffer),
    /// A pool copy of a device block.
    Owned(Buffer),
}

impl std::ops::Deref for PoolView<'_> {
    type Target = Buffer;

    fn deref(&self) -> &Buffer {
        match self {
            Self::Borrowed(buffer) => buffer,
            Self::Owned(buffer) => buffer,
        }
    }
}

/// A driver status as this crate's error.
fn driver_status(status: sys::CUresult, op: &'static str, call: &str) -> crate::Result<()> {
    if status == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(crate::Error::runtime_state(
            op,
            format!("{call} failed with {status:?}"),
        ))
    }
}

impl CudaRuntime {
    /// Read every byte of `buffer` back to the host, waiting for the work queued before it.
    ///
    /// # Errors
    ///
    /// As [`CudaRuntime::pool_view`], and the runtime's refusal of the download.
    pub(crate) fn download_storage(&self, buffer: &CudaBuffer) -> crate::Result<Vec<u8>> {
        let view = self.pool_view(buffer)?;
        let mut guard = self.submit();
        let mut pending = guard
            .download(&view)
            .map_err(|error| crate::Error::runtime_state_source("cuda download", error))?;
        pending
            .wait()
            .map_err(|error| crate::Error::runtime_state_source("cuda download", error))
    }

    /// Live device bytes of this runtime: the pool's live allocations plus the device
    /// allocator's used blocks, so a live-bytes trace sees tensors under either allocator.
    pub(crate) fn live_storage_bytes(&self) -> u64 {
        let pool = self.stats().live_bytes as u64;
        pool.saturating_add(
            self.device_alloc_stats()
                .map_or(0, |stats| stats.used_bytes),
        )
    }

    /// Whether tensor storage of `bytes` comes from the device allocator.
    ///
    /// An empty request always goes to the pool, which serves it without touching the device.
    fn storage_from_device_alloc(&self, bytes: usize) -> bool {
        bytes > 0 && self.device_alloc_enabled()
    }

    /// A device-allocator block of `bytes` for tensor storage.
    fn device_block(&self, op: &'static str, bytes: usize) -> crate::Result<DeviceAllocation> {
        self.device_allocate(bytes as u64)
            .map_err(|error| crate::Error::runtime_state_source(op, error))
    }

    /// Allocate tensor storage of `bytes` whose contents a launch will write in full.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeStateSource`] when the device allocator (after its out-of-memory
    /// retry) or the pool cannot serve the request.
    pub(crate) fn alloc_storage_uninit(&self, bytes: usize) -> crate::Result<CudaUninitBuffer> {
        if self.storage_from_device_alloc(bytes) {
            return self
                .device_block("cuda allocate", bytes)
                .map(CudaUninitBuffer::Device);
        }
        self.submit()
            .alloc_uninit(bytes, STORAGE_ALIGN)
            .map(CudaUninitBuffer::Pool)
            .map_err(|error| crate::Error::runtime_state_source("cuda allocate", error))
    }

    /// Allocate zero-filled tensor storage of `bytes`.
    ///
    /// # Errors
    ///
    /// As [`CudaRuntime::alloc_storage_uninit`], and the driver's refusal of the fill.
    pub(crate) fn alloc_storage_zeroed(&self, bytes: usize) -> crate::Result<CudaBuffer> {
        if !self.storage_from_device_alloc(bytes) {
            return self
                .submit()
                .alloc_zeroed(bytes, STORAGE_ALIGN)
                .map(CudaBuffer::Pool)
                .map_err(|error| crate::Error::runtime_state_source("cuda allocate", error));
        }
        let block = self.device_block("cuda allocate", bytes)?;
        let address = block.address();
        // SAFETY: the fill writes the `bytes` bytes of a block this runtime's allocator just
        // handed out for work on this stream.
        unsafe {
            self.with_raw_locked(Vec::new(), |raw| {
                let stream = raw.stream() as usize as sys::CUstream;
                driver_status(
                    sys::cuMemsetD8Async(address, 0, bytes, stream),
                    "cuda allocate",
                    "cuMemsetD8Async",
                )
            })
        }??;
        Ok(CudaBuffer::Device(block))
    }

    /// Upload `bytes` into fresh tensor storage.
    ///
    /// The bytes go through the runtime's own bounded pinned staging into a pool buffer either
    /// way; with the device allocator on, one device-to-device copy then moves them into a block,
    /// and the pool buffer is freed in stream order behind that copy.
    ///
    /// # Errors
    ///
    /// The runtime's refusal of the upload, and as [`CudaRuntime::alloc_storage_uninit`].
    pub(crate) fn upload_storage(&self, bytes: &[u8]) -> crate::Result<CudaBuffer> {
        let staged = CudaBuffer::Pool(
            self.submit()
                .upload(bytes)
                .map_err(|error| crate::Error::runtime_state_source("cuda upload", error))?,
        );
        if !self.storage_from_device_alloc(bytes.len()) {
            return Ok(staged);
        }
        let block = self.device_block("cuda upload", bytes.len())?;
        self.copy_device(&staged, block.address(), bytes.len(), "cuda upload")?;
        Ok(CudaBuffer::Device(block))
    }

    /// `buffer` as a pool buffer: itself, or a pool copy of a device block.
    ///
    /// The runtime's download and cross-runtime copy take pool buffers; a block takes one
    /// device-to-device copy first, ordered on this stream before the transfer.
    ///
    /// # Errors
    ///
    /// The pool's refusal of the copy's buffer, and the driver's refusal of the copy.
    pub(crate) fn pool_view<'a>(&self, buffer: &'a CudaBuffer) -> crate::Result<PoolView<'a>> {
        let block = match buffer {
            CudaBuffer::Pool(buffer) => return Ok(PoolView::Borrowed(buffer)),
            CudaBuffer::Device(block) => block,
        };
        let (source, bytes) = (block.address(), block.byte_len());
        // SAFETY: the copy reads the `bytes` bytes of a block of this runtime and writes every
        // byte of a pool buffer allocated in the same scope; both are on this stream.
        let staged = unsafe {
            self.with_raw_locked(Vec::new(), |raw| {
                // Zero-filled, because the scope registers only initialised buffers; the fill
                // is overwritten by the copy queued right behind it.
                let staged = raw
                    .alloc_zeroed(bytes, STORAGE_ALIGN)
                    .map_err(|error| crate::Error::runtime_state_source("cuda copy", error))?;
                let destination = raw
                    .register(&staged)
                    .map_err(|error| crate::Error::runtime_state_source("cuda copy", error))?;
                let stream = raw.stream() as usize as sys::CUstream;
                driver_status(
                    sys::cuMemcpyDtoDAsync_v2(destination, source, bytes, stream),
                    "cuda copy",
                    "cuMemcpyDtoDAsync_v2",
                )?;
                Ok::<Buffer, crate::Error>(staged)
            })
        }??;
        Ok(PoolView::Owned(staged))
    }

    /// Enqueue a copy of the first `bytes` bytes of `source` to the device address
    /// `destination`, which must name `bytes` writable bytes of this runtime used only on its
    /// stream.
    fn copy_device(
        &self,
        source: &CudaBuffer,
        destination: u64,
        bytes: usize,
        op: &'static str,
    ) -> crate::Result<()> {
        // SAFETY: the source span is checked against its allocation inside the scope; the
        // destination is the caller's contract. Both are used on this runtime's stream.
        unsafe {
            self.with_raw_locked(resources([source]), |raw| {
                let from = source
                    .device_ptr_range(&raw, 0, bytes)
                    .map_err(|error| crate::Error::runtime_state_source(op, error))?;
                let stream = raw.stream() as usize as sys::CUstream;
                driver_status(
                    sys::cuMemcpyDtoDAsync_v2(destination, from, bytes, stream),
                    op,
                    "cuMemcpyDtoDAsync_v2",
                )
            })
        }?
    }
}

#[cfg(test)]
mod tests;
