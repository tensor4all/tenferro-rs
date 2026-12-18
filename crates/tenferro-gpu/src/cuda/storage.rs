//! CUDA storage: one `t4a-cuda-runtime` allocation, carried as the seam's buffer.

use super::runtime::CudaRuntime;
use super::CudaBackend;

/// One device allocation owned by a CUDA runtime.
///
/// The seam buffer carries the runtime's domain identity, a stable allocation id and the
/// runtime's own allocation handle. `t4a-cuda-runtime` addresses are stable for the
/// allocation's life, so no relocation pin is needed.
pub(crate) type CudaStorage = crate::gpu::DeviceStorage<CudaBackend>;

/// Storage for a fresh allocation of `runtime`: the identity comes from `runtime`, so the
/// handle and its identity cannot disagree.
pub(crate) use crate::gpu::fresh_storage;

impl crate::gpu::StorageRuntime for CudaRuntime {
    type Backend = CudaBackend;

    fn allocation_domain_id(&self) -> tenferro_tensor::AllocationDomainId {
        CudaRuntime::allocation_domain_id(self)
    }

    fn device_ordinal(&self) -> usize {
        CudaRuntime::device_ordinal(self)
    }
}

impl crate::gpu::HasLen for t4a_cuda_runtime::Buffer {
    fn len(&self) -> usize {
        t4a_cuda_runtime::Buffer::len(self)
    }
}
