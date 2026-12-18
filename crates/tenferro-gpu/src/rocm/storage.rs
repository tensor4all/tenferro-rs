//! ROCm storage: one `t4a-hip-runtime` allocation, carried as the seam's buffer.

use super::runtime::RocmRuntime;
use super::RocmBackend;

/// One device allocation owned by a ROCm runtime.
///
/// The seam buffer carries the runtime's domain identity, a stable allocation id and the
/// runtime's own allocation handle. `t4a-hip-runtime` addresses are stable for the
/// allocation's life, so no relocation pin is needed.
pub(crate) type RocmStorage = crate::gpu::DeviceStorage<RocmBackend>;

/// Storage for a fresh allocation of `runtime`: the identity comes from `runtime`, so the
/// handle and its identity cannot disagree.
pub(crate) use crate::gpu::fresh_storage;

impl crate::gpu::StorageRuntime for RocmRuntime {
    type Backend = RocmBackend;

    fn allocation_domain_id(&self) -> tenferro_tensor::AllocationDomainId {
        RocmRuntime::allocation_domain_id(self)
    }

    fn device_ordinal(&self) -> usize {
        RocmRuntime::device_ordinal(self)
    }
}

impl crate::gpu::HasLen for t4a_hip_runtime::Buffer {
    fn len(&self) -> usize {
        t4a_hip_runtime::Buffer::len(self)
    }
}
