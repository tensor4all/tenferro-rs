//! ROCm storage: one `t4a-hip-runtime` allocation, carried as the seam's buffer.

use tenferro_tensor::{AllocationDomainId, AllocationId, BackendStorage};

use super::runtime::RocmRuntime;
use super::RocmBackend;

/// Next allocation identity, process-wide; every buffer of every runtime takes one.
static NEXT_ALLOCATION_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// One device allocation owned by a ROCm runtime.
///
/// The seam buffer carries the runtime's domain identity, a stable allocation id and the
/// runtime's own allocation handle. `t4a-hip-runtime` addresses are stable for the
/// allocation's life, so no relocation pin is needed.
pub(crate) struct RocmStorage {
    pub(crate) buffer: crate::gpu::Buffer<RocmBackend>,
}

impl RocmStorage {
    /// Number of bytes in the allocation.
    pub(crate) fn bytes(&self) -> usize {
        self.buffer.len()
    }

    /// Device ordinal of the allocation.
    pub(crate) fn device_ordinal(&self) -> usize {
        self.buffer.identity().device
    }

    /// The runtime's allocation domain.
    pub(crate) fn domain(&self) -> AllocationDomainId {
        self.buffer.identity().domain
    }

    /// The runtime allocation handle, for a copy or a vendor call.
    pub(crate) fn allocation(&self) -> &t4a_hip_runtime::Buffer {
        self.buffer.allocation()
    }

    /// Identity of the allocation, so two views can be told to share one.
    pub(crate) fn allocation_id(&self) -> AllocationId {
        self.buffer.identity().allocation
    }
}

impl std::fmt::Debug for RocmStorage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocmStorage")
            .field("bytes", &self.bytes())
            .field("device", &self.device_ordinal())
            .finish()
    }
}

impl<T: Send + Sync + 'static> BackendStorage<T> for RocmStorage {
    fn backend_family(&self) -> &'static str {
        "rocm"
    }

    fn len(&self) -> usize {
        self.bytes() / std::mem::size_of::<T>().max(1)
    }

    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain())
    }

    fn allocation_id(&self) -> Option<AllocationId> {
        Some(RocmStorage::allocation_id(self))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Storage for a fresh allocation of `runtime`: the identity comes from `runtime`, so the
/// handle and its identity cannot disagree.
pub(crate) fn fresh_storage(
    runtime: &RocmRuntime,
    allocation: t4a_hip_runtime::Buffer,
) -> RocmStorage {
    let id = NEXT_ALLOCATION_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let bytes = allocation.len();
    RocmStorage {
        buffer: crate::gpu::Buffer::new(
            crate::gpu::StorageIdentity {
                domain: runtime.allocation_domain_id(),
                allocation: AllocationId::from_backend_id(id),
                device: runtime.device_ordinal(),
            },
            bytes,
            allocation,
        ),
    }
}
