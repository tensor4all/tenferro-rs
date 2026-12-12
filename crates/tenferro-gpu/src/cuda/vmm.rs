//! The runtime allocator selection for `t4a_cuda_runtime::CachingAllocator` (#3030).
//!
//! **The switch.** Unset or `TENFERRO_CUDA_ALLOCATOR=vmm` opens `t4a-cuda-runtime` through
//! [`t4a_cuda_runtime::Runtime::open_with_allocator`] backed by a per-runtime
//! [`t4a_cuda_runtime::CachingAllocator`] (PyTorch's `CUDACachingAllocator` with expandable VMM
//! segments: small/large pools, best-fit split/coalesce, event-delayed cross-stream reuse, and
//! OOM cache-release retry, with no constant caps or thresholds). Because every `Buffer` and
//! `UninitBuffer` of that runtime goes through the allocator hook, tensor storage, cuTENSOR
//! workspaces, and raw-scope scratch all share one coalescing allocator.
//!
//! `TENFERRO_CUDA_ALLOCATOR=pool` selects [`t4a_cuda_runtime::Runtime::open`] (the driver's
//! stream-ordered `CUmemoryPool`). Any other value is refused loudly with
//! [`CudaDeviceError::Initialization`] naming the accepted values (`vmm`, `pool`).
//!
//! **VMM-unavailable fallback.** When `vmm` is selected and the device reports
//! `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 0` (for example on vGPU or WSL),
//! runtime open falls back to `CUmemoryPool` and emits one warning per process to stderr.
//!
//! **Trace.** With `TENFERRO_CUDA_POOL_TRACE` on as well, `Runtime::stats()` surfaces the
//! allocator's `(allocated_bytes, reserved_bytes)` through `pool_used_bytes` /
//! `pool_reserved_bytes`, and [`crate::cuda::runtime::CudaRuntimeState::drop`] prints a
//! [`t4a_cuda_runtime::CachingAllocatorStats`] summary at teardown, before
//! `Domain::drop()` / `DeviceAllocator::close()` runs (nothing reads it afterwards).

use std::sync::{Arc, Once};

use crate::cuda::{CudaDeviceError, CudaDeviceId};

#[cfg(test)]
use super::CudaRuntime;

/// The environment variable that selects the CUDA device allocator (`vmm` by default, or `pool`
/// for the driver's stream-ordered `CUmemoryPool`; any other value is refused).
pub(crate) const ALLOCATOR_ENV: &str = "TENFERRO_CUDA_ALLOCATOR";

/// Which allocator a runtime's device buffers (tensor storage and workspaces) come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllocatorChoice {
    /// The coalescing VMM caching allocator (`t4a_cuda_runtime::CachingAllocator`, the default).
    Vmm,
    /// The driver's stream-ordered `CUmemoryPool` of `t4a-cuda-runtime`.
    Pool,
}

/// `TENFERRO_CUDA_ALLOCATOR` held a value other than `vmm` or `pool`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "invalid {ALLOCATOR_ENV} value {value:?}; accepted values are \"vmm\" (default) and \"pool\""
)]
pub(crate) struct InvalidAllocatorChoice {
    value: String,
}

/// Parse `TENFERRO_CUDA_ALLOCATOR` (`None` when unset).
///
/// Unset and `vmm` (case-insensitive, surrounding whitespace ignored) select
/// [`AllocatorChoice::Vmm`]; `pool` selects [`AllocatorChoice::Pool`]. Any other value is refused
/// with [`InvalidAllocatorChoice`] naming the accepted values (`vmm`, `pool`).
pub(crate) fn choice_from(
    value: Option<&std::ffi::OsStr>,
) -> Result<AllocatorChoice, InvalidAllocatorChoice> {
    let Some(raw) = value else {
        return Ok(AllocatorChoice::Vmm);
    };
    match raw.to_str().map(str::trim) {
        Some(trimmed) if trimmed.eq_ignore_ascii_case("vmm") => Ok(AllocatorChoice::Vmm),
        Some(trimmed) if trimmed.eq_ignore_ascii_case("pool") => Ok(AllocatorChoice::Pool),
        _ => Err(InvalidAllocatorChoice {
            value: raw.to_string_lossy().into_owned(),
        }),
    }
}

/// Wrap an [`InvalidAllocatorChoice`] as a [`CudaDeviceError::Initialization`] for `device_id`.
pub(crate) fn invalid_choice_error(
    device_id: CudaDeviceId,
    error: InvalidAllocatorChoice,
) -> CudaDeviceError {
    CudaDeviceError::Initialization {
        device: device_id,
        operation: "parse TENFERRO_CUDA_ALLOCATOR",
        source: Box::new(error),
    }
}

/// The allocator this process's environment selects.
pub(crate) fn configured_choice(
    device_id: CudaDeviceId,
) -> Result<AllocatorChoice, CudaDeviceError> {
    choice_from(std::env::var_os(ALLOCATOR_ENV).as_deref())
        .map_err(|error| invalid_choice_error(device_id, error))
}

/// One warning per process, however many runtimes open on a device without VMM support.
static VMM_UNAVAILABLE_WARNING: Once = Once::new();

/// Decide the effective allocator backend from the parsed `TENFERRO_CUDA_ALLOCATOR` selection and
/// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` (`vmm_supported_attr`, non-zero when
/// the device supports CUDA virtual memory management).
///
/// When [`AllocatorChoice::Vmm`] is selected and `vmm_supported_attr == 0`, falls back to
/// [`AllocatorChoice::Pool`] and invokes `emit_warning` at most once through `warning_once`.
pub(crate) fn resolve_allocator(
    choice: AllocatorChoice,
    vmm_supported_attr: i32,
    warning_once: &Once,
    emit_warning: impl FnOnce(),
) -> AllocatorChoice {
    match choice {
        AllocatorChoice::Pool => AllocatorChoice::Pool,
        AllocatorChoice::Vmm if vmm_supported_attr != 0 => AllocatorChoice::Vmm,
        AllocatorChoice::Vmm => {
            warning_once.call_once(emit_warning);
            AllocatorChoice::Pool
        }
    }
}

/// Write the one-per-process VMM-unavailable fallback warning to `sink`.
pub(crate) fn write_vmm_unavailable_warning(
    sink: &mut impl std::io::Write,
    device_id: CudaDeviceId,
) {
    crate::cuda::runtime::write_best_effort_warning(
        sink,
        format_args!(
            "tenferro-gpu: CUDA device {} does not support virtual memory management \
             (CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 0); falling back to the \
             stream-ordered CUmemoryPool allocator (set {ALLOCATOR_ENV}=pool to silence this \
             warning)",
            device_id.ordinal(),
        ),
    );
}

/// Query `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` for `device_id`.
///
/// `cuDeviceGetAttribute` operates on a `CUdevice` handle and requires only driver initialization
/// (`cuInit`, already performed by `cuda_devices()`), not an active CUDA context.
fn query_vmm_supported_attr(device_id: CudaDeviceId) -> Result<i32, CudaDeviceError> {
    let ordinal =
        i32::try_from(device_id.ordinal()).map_err(|error| CudaDeviceError::Initialization {
            device: device_id,
            operation: "cuDeviceGet",
            source: Box::new(error),
        })?;
    let cu_device = cudarc::driver::result::device::get(ordinal).map_err(|error| {
        CudaDeviceError::Initialization {
            device: device_id,
            operation: "cuDeviceGet",
            source: Box::new(error),
        }
    })?;
    // SAFETY: `cu_device` was returned by `cuDeviceGet` after driver initialization.
    unsafe {
        cudarc::driver::result::device::get_attribute(
            cu_device,
            cudarc::driver::sys::CUdevice_attribute_enum::CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
        )
    }
    .map_err(|error| CudaDeviceError::Initialization {
        device: device_id,
        operation: "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)",
        source: Box::new(error),
    })
}

/// Open `t4a_cuda_runtime::Runtime` on `device_id` using `choice`.
///
/// For [`AllocatorChoice::Pool`], opens the stream-ordered `CUmemoryPool` runtime and returns
/// `None` for the caching allocator. For [`AllocatorChoice::Vmm`], queries
/// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` first: if the device lacks VMM
/// support (`0`), falls back to `CUmemoryPool` with one process-wide warning; otherwise creates a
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
    let effective = match choice {
        AllocatorChoice::Pool => resolve_allocator(choice, 0, &VMM_UNAVAILABLE_WARNING, || {}),
        AllocatorChoice::Vmm => {
            let vmm_attr = query_vmm_supported_attr(device_id)?;
            resolve_allocator(choice, vmm_attr, &VMM_UNAVAILABLE_WARNING, || {
                write_vmm_unavailable_warning(&mut std::io::stderr(), device_id);
            })
        }
    };
    let ordinal = device_id.ordinal() as usize;
    match effective {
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
    /// Whether this runtime opened with `t4a_cuda_runtime::CachingAllocator` (`vmm`).
    pub(crate) fn caching_allocator_enabled(&self) -> bool {
        self.inner.caching_allocator.is_some()
    }

    /// Snapshot of this runtime's caching allocator counters, or `None` under `CUmemoryPool`.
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
