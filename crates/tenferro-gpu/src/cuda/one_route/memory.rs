//! Device memory of one allocation.

use std::{fmt, mem::ManuallyDrop, sync::Arc};

use t4a_cuda_runtime as rt;
use tenferro_core::storage::{AllocationId, DeviceMemory, Domain};

use super::retire::Retirement;

/// Every allocation starts at a multiple of this many bytes.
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
    buffer: ManuallyDrop<Buffer>,
    domain: Domain,
    allocation: AllocationId,
    retirement: Arc<Retirement<Buffer>>,
}

/// An owned allocation of the runtime. The core tracks which elements of a
/// tensor are initialised, so the difference matters only to the runtime.
pub(super) enum Buffer {
    Fresh(rt::UninitBuffer),
    Filled(rt::Buffer),
}

impl Buffer {
    fn len(&self) -> usize {
        match self {
            Self::Fresh(buffer) => buffer.len(),
            Self::Filled(buffer) => buffer.len(),
        }
    }
}

impl Memory {
    pub(super) fn new(
        buffer: Buffer,
        domain: Domain,
        retirement: &Arc<Retirement<Buffer>>,
    ) -> Self {
        Self {
            buffer: ManuallyDrop::new(buffer),
            domain,
            allocation: AllocationId::new(),
            retirement: Arc::clone(retirement),
        }
    }

    pub(super) fn buffer(&self) -> &Buffer {
        &self.buffer
    }
}

impl DeviceMemory for Memory {
    fn domain(&self) -> Domain {
        self.domain
    }

    fn allocation(&self) -> AllocationId {
        self.allocation.clone()
    }

    fn byte_len(&self) -> usize {
        self.buffer.len()
    }

    fn alignment(&self) -> usize {
        ALIGNMENT
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn quarantine(&self) -> Option<String> {
        self.retirement.lost()
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        let bytes = self.buffer.len();
        // SAFETY: the buffer is taken once, here, and not used afterwards.
        let buffer = unsafe { ManuallyDrop::take(&mut self.buffer) };
        self.retirement.release(buffer, bytes);
    }
}

impl fmt::Debug for Memory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Memory")
            .field("bytes", &self.buffer.len())
            .field("domain", &self.domain)
            .field("allocation", &self.allocation)
            .finish_non_exhaustive()
    }
}
