//! The runtime switch selecting `t4a_cuda_runtime::CachingAllocator` (#3030).
//!
//! **The switch.** `TENFERRO_CUDA_ALLOCATOR=vmm` opens `t4a-cuda-runtime` through
//! [`t4a_cuda_runtime::Runtime::open_with_allocator`] backed by a per-runtime
//! [`t4a_cuda_runtime::CachingAllocator`] (PyTorch's `CUDACachingAllocator` with expandable VMM
//! segments: small/large pools, best-fit split/coalesce, event-delayed cross-stream reuse, and
//! OOM cache-release retry, with no constant caps or thresholds). Because every `Buffer` and
//! `UninitBuffer` of that runtime goes through the allocator hook, tensor storage, cuTENSOR
//! workspaces, and raw-scope scratch all share one coalescing allocator.
//!
//! Unset, or any other value, keeps [`t4a_cuda_runtime::Runtime::open`] (the driver's
//! stream-ordered `CUmemoryPool`), which stays the default until the A100 acceptance run (#3030).
//!
//! **Trace.** With `TENFERRO_CUDA_POOL_TRACE` on as well, `Runtime::stats()` surfaces the
//! allocator's `(allocated_bytes, reserved_bytes)` through `pool_used_bytes` /
//! `pool_reserved_bytes`, and [`crate::cuda::runtime::CudaRuntimeState::drop`] prints a
//! [`t4a_cuda_runtime::CachingAllocatorStats`] summary at teardown, before
//! `Domain::drop()` / `DeviceAllocator::close()` runs (nothing reads it afterwards).

use std::sync::Arc;

use crate::cuda::{CudaDeviceError, CudaDeviceId};

#[cfg(test)]
use super::CudaRuntime;

/// The environment variable that selects `t4a_cuda_runtime::CachingAllocator` when set to `vmm`
/// (unset or any other value keeps the default `CUmemoryPool`).
pub(crate) const ALLOCATOR_ENV: &str = "TENFERRO_CUDA_ALLOCATOR";

/// Which allocator a runtime's device buffers (tensor storage and workspaces) come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllocatorChoice {
    /// The driver's stream-ordered `CUmemoryPool` of `t4a-cuda-runtime` (the default).
    Pool,
    /// The coalescing VMM caching allocator (`t4a_cuda_runtime::CachingAllocator`).
    Vmm,
}

/// The allocator `value` (the variable's value, `None` when unset) selects.
pub(crate) fn choice_from(value: Option<&std::ffi::OsStr>) -> AllocatorChoice {
    match value.and_then(std::ffi::OsStr::to_str).map(str::trim) {
        Some(value) if value.eq_ignore_ascii_case("vmm") => AllocatorChoice::Vmm,
        _ => AllocatorChoice::Pool,
    }
}

/// The allocator this process's environment selects.
pub(crate) fn configured_choice() -> AllocatorChoice {
    choice_from(std::env::var_os(ALLOCATOR_ENV).as_deref())
}

/// Open `t4a_cuda_runtime::Runtime` on `device_id` using `choice`.
///
/// For [`AllocatorChoice::Pool`], opens the default stream-ordered `CUmemoryPool` runtime and
/// returns `None` for the caching allocator. For [`AllocatorChoice::Vmm`], creates a
/// [`t4a_cuda_runtime::CachingAllocator`] on the same device ordinal and opens the runtime with
/// [`t4a_cuda_runtime::Runtime::open_with_allocator`], so every buffer (tensor storage, uploads,
/// workspaces, and scratch) comes from that single allocator.
pub(crate) fn open_runtime(
    device_id: CudaDeviceId,
    config: t4a_cuda_runtime::Config,
    choice: AllocatorChoice,
) -> Result<
    (
        t4a_cuda_runtime::Runtime,
        Option<Arc<t4a_cuda_runtime::CachingAllocator>>,
    ),
    CudaDeviceError,
> {
    let ordinal = device_id.ordinal() as usize;
    match choice {
        AllocatorChoice::Pool => {
            let runtime = t4a_cuda_runtime::Runtime::open(ordinal, config).map_err(|error| {
                CudaDeviceError::Initialization {
                    device: device_id,
                    operation: "t4a_cuda_runtime::Runtime::open",
                    source: Box::new(error),
                }
            })?;
            Ok((runtime, None))
        }
        AllocatorChoice::Vmm => {
            let caching = t4a_cuda_runtime::CachingAllocator::new(ordinal).map_err(|error| {
                CudaDeviceError::Initialization {
                    device: device_id,
                    operation: "t4a_cuda_runtime::CachingAllocator::new",
                    source: Box::new(error),
                }
            })?;
            let hook: Arc<dyn t4a_cuda_runtime::DeviceAllocator> =
                Arc::clone(&caching) as Arc<dyn t4a_cuda_runtime::DeviceAllocator>;
            let runtime = t4a_cuda_runtime::Runtime::open_with_allocator(ordinal, config, hook)
                .map_err(|error| CudaDeviceError::Initialization {
                    device: device_id,
                    operation: "t4a_cuda_runtime::Runtime::open_with_allocator",
                    source: Box::new(error),
                })?;
            Ok((runtime, Some(caching)))
        }
    }
}

/// Format [`t4a_cuda_runtime::CachingAllocatorStats`] for the `TENFERRO_CUDA_POOL_TRACE`
/// teardown summary line (printed before `DeviceAllocator::close()`).
pub(crate) fn format_stats(stats: &t4a_cuda_runtime::CachingAllocatorStats) -> String {
    format!(
        "allocated_bytes {} reserved_bytes {} active_bytes {} segments {} \
         num_alloc_retries {} num_ooms {} num_sync_all_streams {} \
         num_device_alloc {} num_device_free {}",
        stats.allocated_bytes,
        stats.reserved_bytes,
        stats.active_bytes,
        stats.segments,
        stats.num_alloc_retries,
        stats.num_ooms,
        stats.num_sync_all_streams,
        stats.num_device_alloc,
        stats.num_device_free,
    )
}

#[cfg(test)]
impl CudaRuntime {
    /// Whether this runtime opened with `TENFERRO_CUDA_ALLOCATOR=vmm`.
    pub(crate) fn caching_allocator_enabled(&self) -> bool {
        self.inner.caching_allocator.is_some()
    }

    /// Snapshot of this runtime's caching allocator counters, or `None` under the default pool.
    pub(crate) fn caching_allocator_stats(
        &self,
    ) -> Option<t4a_cuda_runtime::CachingAllocatorStats> {
        self.inner
            .caching_allocator
            .as_ref()
            .map(|allocator| allocator.stats())
    }
}

#[cfg(test)]
mod tests;
