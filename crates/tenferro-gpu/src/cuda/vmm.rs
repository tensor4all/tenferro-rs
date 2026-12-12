//! The runtime allocator selection for `t4a_cuda_runtime::CachingAllocator` (#3030).
//!
//! **The switch.** Unset, empty, or whitespace-only `TENFERRO_CUDA_ALLOCATOR` defaults to
//! [`t4a_cuda_runtime::Runtime::open_with_allocator`] backed by a per-runtime
//! [`t4a_cuda_runtime::CachingAllocator`] (PyTorch's `CUDACachingAllocator` with expandable VMM
//! segments: small/large pools, best-fit split/coalesce, event-delayed cross-stream reuse, and
//! OOM cache-release retry, with no constant caps or thresholds). Because every `Buffer` and
//! `UninitBuffer` of that runtime goes through the allocator hook, tensor storage, cuTENSOR
//! workspaces, and raw-scope scratch all share one coalescing allocator.
//!
//! `TENFERRO_CUDA_ALLOCATOR=vmm` explicitly requires `CachingAllocator` (refusing to silently
//! downgrade if the device lacks VMM support or the attribute query fails).
//! `TENFERRO_CUDA_ALLOCATOR=pool` selects [`t4a_cuda_runtime::Runtime::open`] (the driver's
//! stream-ordered `CUmemoryPool`). Any other value is refused loudly with
//! [`CudaDeviceError::Initialization`] naming the accepted values (`vmm`, `pool`).
//!
//! **VMM-unavailable fallback.** On the unset/empty default path, when the device reports
//! `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 0` (for example on vGPU or WSL) or
//! querying that attribute fails, runtime open falls back to `CUmemoryPool` and emits one warning
//! per process to stderr.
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

/// The environment variable that selects the CUDA device allocator (unset/empty defaults to `vmm`
/// with fallback to `pool` when VMM is unavailable; `vmm` requires VMM; `pool` selects the
/// driver's stream-ordered `CUmemoryPool`; any other value is refused).
pub(crate) const ALLOCATOR_ENV: &str = "TENFERRO_CUDA_ALLOCATOR";

/// What `TENFERRO_CUDA_ALLOCATOR` requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllocatorChoice {
    /// Unset, empty, or whitespace-only: open `CachingAllocator` (`vmm`) when the device supports
    /// VMM, otherwise fall back to `CUmemoryPool` with one warning per process.
    Default,
    /// Explicit `TENFERRO_CUDA_ALLOCATOR=vmm`: require `CachingAllocator` and refuse opening if
    /// the device lacks VMM support or the attribute query fails.
    Vmm,
    /// Explicit `TENFERRO_CUDA_ALLOCATOR=pool`: open the driver's stream-ordered `CUmemoryPool`.
    Pool,
}

/// The concrete device allocator backend `open_runtime` opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllocatorBackend {
    /// The coalescing VMM caching allocator (`t4a_cuda_runtime::CachingAllocator`).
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

/// `TENFERRO_CUDA_ALLOCATOR=vmm` was explicitly requested on a device without VMM support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error(
    "{ALLOCATOR_ENV}=vmm was explicitly requested, but CUDA device {ordinal} reports \
     CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 0 (set {ALLOCATOR_ENV}=pool or \
     unset it to fall back to CUmemoryPool)"
)]
pub(crate) struct VmmUnsupportedError {
    ordinal: u32,
}

/// Parse `TENFERRO_CUDA_ALLOCATOR` (`None` when unset).
///
/// Unset, empty, and whitespace-only values select [`AllocatorChoice::Default`]; explicit `vmm`
/// (case-insensitive, surrounding whitespace ignored) selects [`AllocatorChoice::Vmm`]; `pool`
/// selects [`AllocatorChoice::Pool`]. Any other value is refused with [`InvalidAllocatorChoice`]
/// naming the accepted values (`vmm`, `pool`).
pub(crate) fn choice_from(
    value: Option<&std::ffi::OsStr>,
) -> Result<AllocatorChoice, InvalidAllocatorChoice> {
    let Some(raw) = value else {
        return Ok(AllocatorChoice::Default);
    };
    match raw.to_str().map(str::trim) {
        Some("") => Ok(AllocatorChoice::Default),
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
/// the result of querying `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`
/// (`vmm_supported_attr`, `Ok(v)` with `v != 0` when the device supports CUDA virtual memory
/// management).
///
/// - [`AllocatorChoice::Pool`] always selects [`AllocatorBackend::Pool`] with no warning
///   (test-only seam exercised by `vmm::tests`; `open_runtime` short-circuits
///   [`AllocatorChoice::Pool`] directly before querying VMM attributes).
/// - [`AllocatorChoice::Default`] (unset or empty/whitespace) selects [`AllocatorBackend::Vmm`]
///   when `vmm_supported_attr` is `Ok(v)` with `v != 0`; when it is `Ok(0)` or `Err(_)`, it falls
///   back to [`AllocatorBackend::Pool`] and invokes `emit_warning` at most once through
///   `warning_once`.
/// - [`AllocatorChoice::Vmm`] (explicit `vmm`) selects [`AllocatorBackend::Vmm`] when
///   `vmm_supported_attr` is `Ok(v)` with `v != 0`, propagates `Err(error)` when the query fails,
///   and returns [`CudaDeviceError::Initialization`] wrapping [`VmmUnsupportedError`] when
///   `vmm_supported_attr` is `Ok(0)` (refusing to silently downgrade an explicit `vmm` request).
pub(crate) fn resolve_allocator(
    device_id: CudaDeviceId,
    choice: AllocatorChoice,
    vmm_supported_attr: Result<i32, CudaDeviceError>,
    warning_once: &Once,
    emit_warning: impl FnOnce(),
) -> Result<AllocatorBackend, CudaDeviceError> {
    match choice {
        AllocatorChoice::Pool => Ok(AllocatorBackend::Pool),
        AllocatorChoice::Default => match vmm_supported_attr {
            Ok(v) if v != 0 => Ok(AllocatorBackend::Vmm),
            Ok(_) | Err(_) => {
                warning_once.call_once(emit_warning);
                Ok(AllocatorBackend::Pool)
            }
        },
        AllocatorChoice::Vmm => match vmm_supported_attr {
            Ok(v) if v != 0 => Ok(AllocatorBackend::Vmm),
            Ok(_) => Err(CudaDeviceError::Initialization {
                device: device_id,
                operation: "check CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED",
                source: Box::new(VmmUnsupportedError {
                    ordinal: device_id.ordinal(),
                }),
            }),
            Err(error) => Err(error),
        },
    }
}

/// Write the one-per-process VMM-unavailable fallback warning to `sink`.
///
/// `query_error` is `None` when the device reported
/// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 0`, or `Some(detail)` when
/// querying that attribute returned an error on the default path.
pub(crate) fn write_vmm_unavailable_warning(
    sink: &mut impl std::io::Write,
    device_id: CudaDeviceId,
    query_error: Option<&str>,
) {
    match query_error {
        None => crate::cuda::runtime::write_best_effort_warning(
            sink,
            format_args!(
                "tenferro-gpu: CUDA device {} does not support virtual memory management \
                 (CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED == 0); falling back to \
                 the stream-ordered CUmemoryPool allocator (set {ALLOCATOR_ENV}=pool to silence \
                 this warning)",
                device_id.ordinal(),
            ),
        ),
        Some(detail) => crate::cuda::runtime::write_best_effort_warning(
            sink,
            format_args!(
                "tenferro-gpu: failed to query \
                 CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED on CUDA device {} \
                 ({detail}); falling back to the stream-ordered CUmemoryPool allocator (set \
                 {ALLOCATOR_ENV}=pool to silence this warning)",
                device_id.ordinal(),
            ),
        ),
    }
}

/// Query `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` for `device_id`.
///
/// `cuDeviceGetAttribute` operates on a `CUdevice` handle and requires only driver initialization
/// (`cuInit(0)`), not an active CUDA context. Calls the non-panicking driver probe and idempotent
/// `cuInit(0)` defensively so callers (including standalone tests) do not rely solely on a prior
/// `cuda_devices()` call having initialized the driver.
pub(crate) fn query_vmm_supported_attr(device_id: CudaDeviceId) -> Result<i32, CudaDeviceError> {
    // Non-panicking probe first so a missing driver library returns `Err` instead of unwinding
    // inside `cudarc` (matching `cuda/device.rs::CudaDriverApi::initialize`).
    t4a_cuda_runtime::device_count().map_err(|error| CudaDeviceError::Initialization {
        device: device_id,
        operation: "t4a_cuda_runtime::device_count",
        source: Box::new(error),
    })?;
    cudarc::driver::result::init().map_err(|error| CudaDeviceError::Initialization {
        device: device_id,
        operation: "cuInit",
        source: Box::new(error),
    })?;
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
    // SAFETY: `cu_device` was returned by `cuDeviceGet` after `cuInit(0)` succeeded above.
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
/// For [`AllocatorChoice::Pool`], opens the stream-ordered `CUmemoryPool` runtime directly without
/// querying VMM attributes and returns `None` for the caching allocator. For
/// [`AllocatorChoice::Default`] and [`AllocatorChoice::Vmm`], queries
/// `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`: on the default path, a `0`
/// attribute or query error falls back to `CUmemoryPool` with one process-wide warning; on an
/// explicit `vmm` request, a `0` attribute or query error returns
/// [`CudaDeviceError::Initialization`]. When VMM is supported, creates a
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
        AllocatorChoice::Pool => AllocatorBackend::Pool,
        AllocatorChoice::Default | AllocatorChoice::Vmm => {
            // `CudaRuntime::with_allocator` calls `cuda_devices()` (which runs `cuInit(0)`) before
            // reaching here, and `query_vmm_supported_attr` also calls `cuInit(0)` defensively so
            // the driver-initialized invariant does not depend solely on call ordering.
            let vmm_attr = query_vmm_supported_attr(device_id);
            let query_error = vmm_attr.as_ref().err().map(ToString::to_string);
            resolve_allocator(
                device_id,
                choice,
                vmm_attr,
                &VMM_UNAVAILABLE_WARNING,
                || {
                    write_vmm_unavailable_warning(
                        &mut std::io::stderr(),
                        device_id,
                        query_error.as_deref(),
                    );
                },
            )?
        }
    };
    let ordinal = device_id.ordinal() as usize;
    match effective {
        AllocatorBackend::Pool => {
            let runtime = t4a_cuda_runtime::Runtime::open(ordinal, config).map_err(|error| {
                CudaDeviceError::Initialization {
                    device: device_id,
                    operation: "t4a_cuda_runtime::Runtime::open",
                    source: Box::new(error),
                }
            })?;
            Ok((runtime, None))
        }
        AllocatorBackend::Vmm => {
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
