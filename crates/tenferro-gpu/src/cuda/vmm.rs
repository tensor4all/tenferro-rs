//! The CUDA driver behind the device allocator (#3030), and the runtime switch that selects it.
//!
//! [`CudaDriverVmm`] implements [`VmmBackend`] with the driver's virtual-memory calls
//! (`cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, ...) and falls back to
//! `cuMemAlloc` on a device without virtual-memory management. The allocator itself is
//! [`crate::device_alloc::Allocator`], which knows nothing about CUDA.
//!
//! **The switch.** `TENFERRO_CUDA_ALLOCATOR=vmm` selects the new allocator when a runtime opens;
//! unset, or any other value, keeps the old pool (the driver's stream-ordered `CUmemoryPool`
//! owned by `t4a-cuda-runtime`), which stays the default until the A100 acceptance run (#3030
//! plan step 3). With the switch on, tensor storage (see [`super::buffer`]) and cuTENSOR
//! contraction workspaces come from the new allocator, on the runtime's stream.
//!
//! **Trace.** With `TENFERRO_CUDA_POOL_TRACE` on as well, each new peak of mapped memory prints
//! one line with the allocator's counters (reserved, mapped, used, largest free, idle chunks),
//! and the runtime prints the final counters when it closes.

use std::sync::Mutex;

use cudarc::driver::sys;

use crate::device_alloc::{AllocError, Allocator, BackendError, Stats, StreamKey, VmmBackend};
use crate::gpu::GpuError;

use super::CudaRuntime;

/// The environment variable that selects the device allocator when a runtime opens.
pub(crate) const ALLOCATOR_ENV: &str = "TENFERRO_CUDA_ALLOCATOR";

/// Which allocator a runtime's tensor storage and cuTENSOR workspaces come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllocatorChoice {
    /// The driver's stream-ordered pool of `t4a-cuda-runtime` (the default).
    Pool,
    /// The coalescing VMM allocator of [`crate::device_alloc`].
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

/// Map a driver status to the allocator's error vocabulary.
fn check(status: sys::CUresult, call: &'static str) -> Result<(), BackendError> {
    match status {
        sys::CUresult::CUDA_SUCCESS => Ok(()),
        sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY => Err(BackendError::OutOfMemory { call }),
        other => Err(BackendError::Driver {
            call,
            detail: format!("{other:?}"),
        }),
    }
}

/// A recorded `CUevent`, owned by the allocator until it is destroyed.
pub(crate) struct Event(sys::CUevent);

// SAFETY: an event handle is context scoped, not thread affine; the allocator uses it only
// under its mutex with the runtime's context current.
unsafe impl Send for Event {}

/// The CUDA driver as a [`VmmBackend`] for one device.
///
/// Every method is called by the allocator with the owning runtime's context current (inside
/// a raw scope of that runtime).
pub(crate) struct CudaDriverVmm {
    ordinal: i32,
    vmm: bool,
    total_bytes: u64,
}

impl CudaDriverVmm {
    /// The backend for the device of the current context, whose ordinal is `ordinal` and whose
    /// memory is `total_bytes`. Must be called with that context current.
    pub(crate) fn for_current_context(ordinal: usize, total_bytes: u64) -> Self {
        let mut device: sys::CUdevice = 0;
        let mut supported: std::ffi::c_int = 0;
        // SAFETY: both out-parameters are live locals; the caller made the context current.
        let vmm = unsafe {
            sys::cuCtxGetDevice(&mut device) == sys::CUresult::CUDA_SUCCESS
                && sys::cuDeviceGetAttribute(
                    &mut supported,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
                    device,
                ) == sys::CUresult::CUDA_SUCCESS
        } && supported != 0;
        Self {
            ordinal: i32::try_from(ordinal).unwrap_or(i32::MAX),
            vmm,
            total_bytes,
        }
    }

    fn location(&self) -> sys::CUmemLocation {
        sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: self.ordinal,
        }
    }

    fn prop(&self) -> sys::CUmemAllocationProp {
        sys::CUmemAllocationProp {
            type_: sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED,
            requestedHandleTypes: sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE,
            location: self.location(),
            win32HandleMetaData: std::ptr::null_mut(),
            allocFlags: sys::CUmemAllocationProp_st__bindgen_ty_1 {
                compressionType: 0,
                gpuDirectRDMACapable: 0,
                usage: 0,
                reserved: [0; 4],
            },
        }
    }
}

fn to_usize(bytes: u64, call: &'static str) -> Result<usize, BackendError> {
    usize::try_from(bytes).map_err(|_| BackendError::OutOfMemory { call })
}

impl VmmBackend for CudaDriverVmm {
    type Phys = sys::CUmemGenericAllocationHandle;
    type Event = Event;

    fn vmm_supported(&self) -> bool {
        self.vmm
    }

    fn granularity(&mut self) -> Result<u64, BackendError> {
        let prop = self.prop();
        let mut granularity = 0usize;
        // SAFETY: `prop` is fully initialised and outlives the call; the out-parameter is a
        // live local.
        check(
            unsafe {
                sys::cuMemGetAllocationGranularity(
                    &mut granularity,
                    &prop,
                    sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                )
            },
            "cuMemGetAllocationGranularity",
        )?;
        Ok(granularity as u64)
    }

    fn device_total_bytes(&self) -> u64 {
        self.total_bytes
    }

    fn reserve_va(&mut self, bytes: u64) -> Result<u64, BackendError> {
        let size = to_usize(bytes, "cuMemAddressReserve")?;
        let mut va: sys::CUdeviceptr = 0;
        // SAFETY: the out-parameter is a live local; no fixed address is requested.
        check(
            unsafe { sys::cuMemAddressReserve(&mut va, size, 0, 0, 0) },
            "cuMemAddressReserve",
        )?;
        Ok(va)
    }

    fn free_va(&mut self, va: u64, bytes: u64) {
        if let Ok(size) = usize::try_from(bytes) {
            // SAFETY: the allocator reserved this range and unmapped every page of it.
            let _ = unsafe { sys::cuMemAddressFree(va, size) };
        }
    }

    fn create_phys(&mut self, bytes: u64) -> Result<Self::Phys, BackendError> {
        let size = to_usize(bytes, "cuMemCreate")?;
        let prop = self.prop();
        let mut handle: sys::CUmemGenericAllocationHandle = 0;
        // SAFETY: `prop` is fully initialised; the out-parameter is a live local.
        check(
            unsafe { sys::cuMemCreate(&mut handle, size, &prop, 0) },
            "cuMemCreate",
        )?;
        Ok(handle)
    }

    fn release_phys(&mut self, phys: Self::Phys) {
        // SAFETY: the allocator created the handle and unmapped it everywhere.
        let _ = unsafe { sys::cuMemRelease(phys) };
    }

    fn map(&mut self, va: u64, bytes: u64, phys: &Self::Phys) -> Result<(), BackendError> {
        let size = to_usize(bytes, "cuMemMap")?;
        // SAFETY: `va` lies in a range the allocator reserved and is not mapped; `phys` holds
        // exactly `bytes`.
        check(unsafe { sys::cuMemMap(va, size, 0, *phys, 0) }, "cuMemMap")
    }

    fn unmap(&mut self, va: u64, bytes: u64) -> Result<(), BackendError> {
        let size = to_usize(bytes, "cuMemUnmap")?;
        // SAFETY: the allocator mapped this page and synchronized every stream that could use it.
        check(unsafe { sys::cuMemUnmap(va, size) }, "cuMemUnmap")
    }

    fn set_access(&mut self, va: u64, bytes: u64) -> Result<(), BackendError> {
        let size = to_usize(bytes, "cuMemSetAccess")?;
        let desc = sys::CUmemAccessDesc {
            location: self.location(),
            flags: sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
        };
        // SAFETY: every page of the range is mapped; `desc` outlives the call.
        check(
            unsafe { sys::cuMemSetAccess(va, size, &desc, 1) },
            "cuMemSetAccess",
        )
    }

    fn alloc(&mut self, bytes: u64) -> Result<u64, BackendError> {
        let size = to_usize(bytes, "cuMemAlloc")?;
        let mut ptr: sys::CUdeviceptr = 0;
        // SAFETY: the out-parameter is a live local.
        check(unsafe { sys::cuMemAlloc_v2(&mut ptr, size) }, "cuMemAlloc")?;
        Ok(ptr)
    }

    fn free(&mut self, ptr: u64) {
        // SAFETY: the allocator allocated `ptr` and synchronized every stream that could use it.
        let _ = unsafe { sys::cuMemFree_v2(ptr) };
    }

    fn record_event(&mut self, stream: StreamKey) -> Result<Event, BackendError> {
        let mut event: sys::CUevent = std::ptr::null_mut();
        // SAFETY: the out-parameter is a live local.
        check(
            unsafe {
                sys::cuEventCreate(
                    &mut event,
                    sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as std::ffi::c_uint,
                )
            },
            "cuEventCreate",
        )?;
        // SAFETY: `stream` is a stream of the current context; the event was just created.
        if let Err(error) = check(
            unsafe { sys::cuEventRecord(event, stream as usize as sys::CUstream) },
            "cuEventRecord",
        ) {
            // SAFETY: the event was created above and never recorded.
            let _ = unsafe { sys::cuEventDestroy_v2(event) };
            return Err(error);
        }
        Ok(Event(event))
    }

    fn event_done(&mut self, event: &Event) -> Result<bool, BackendError> {
        // SAFETY: the event is live until `destroy_event`.
        match unsafe { sys::cuEventQuery(event.0) } {
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            status => check(status, "cuEventQuery").map(|()| true),
        }
    }

    fn event_wait(&mut self, event: &Event) -> Result<(), BackendError> {
        // SAFETY: the event is live until `destroy_event`.
        check(
            unsafe { sys::cuEventSynchronize(event.0) },
            "cuEventSynchronize",
        )
    }

    fn destroy_event(&mut self, event: Event) {
        // SAFETY: the allocator destroys each event once, after it completed.
        let _ = unsafe { sys::cuEventDestroy_v2(event.0) };
    }

    fn synchronize(&mut self, stream: StreamKey) -> Result<(), BackendError> {
        // SAFETY: `stream` is a stream of the current context.
        check(
            unsafe { sys::cuStreamSynchronize(stream as usize as sys::CUstream) },
            "cuStreamSynchronize",
        )
    }
}

/// How the trace names the allocator's mode.
fn mode_name(allocator: &Allocator<CudaDriverVmm>) -> &'static str {
    if allocator.uses_vmm() {
        "vmm"
    } else {
        "cuMemAlloc fallback"
    }
}

/// A runtime's device allocator, created on its first request (the backend needs the context).
#[derive(Default)]
pub(crate) struct DeviceAlloc {
    allocator: Option<Allocator<CudaDriverVmm>>,
    /// The most mapped bytes seen, for the trace's peak lines.
    peak_mapped_bytes: u64,
}

impl DeviceAlloc {
    /// Allocate on `stream`, creating the allocator first if needed. The runtime's context must
    /// be current.
    fn allocate(
        &mut self,
        stream: StreamKey,
        bytes: u64,
        ordinal: usize,
        total_bytes: u64,
    ) -> Result<u64, AllocError> {
        let allocator = match &mut self.allocator {
            Some(allocator) => allocator,
            slot => slot.insert(Allocator::new(CudaDriverVmm::for_current_context(
                ordinal,
                total_bytes,
            ))?),
        };
        let address = allocator.allocate(stream, bytes)?;
        if super::pool_trace::enabled() {
            let stats = allocator.stats();
            if stats.mapped_bytes > self.peak_mapped_bytes {
                self.peak_mapped_bytes = stats.mapped_bytes;
                eprintln!(
                    "tenferro-gpu: {} device allocator ({}) new mapped peak: {stats}",
                    super::pool_trace::TRACE_ENV,
                    mode_name(allocator)
                );
            }
        }
        Ok(address)
    }

    fn stats(&self) -> Option<Stats> {
        self.allocator.as_ref().map(Allocator::stats)
    }

    /// Tear the allocator down inside a raw scope of `runtime`, whose stream already drained.
    /// When the scope cannot be opened the allocator is leaked rather than torn down without
    /// its context.
    pub(crate) fn close(self, runtime: &mut t4a_cuda_runtime::Runtime) {
        let Some(mut allocator) = self.allocator else {
            return;
        };
        if super::pool_trace::enabled() {
            eprintln!(
                "tenferro-gpu: {} device allocator ({}) at close: {}",
                super::pool_trace::TRACE_ENV,
                mode_name(&allocator),
                allocator.stats()
            );
        }
        // SAFETY: the closure enqueues nothing; it gives memory back with the runtime's context
        // current, after the runtime's stream was synchronized.
        let closed = unsafe { runtime.with_raw(Vec::new(), |_raw| allocator.teardown()) };
        if closed.is_err() {
            std::mem::forget(allocator);
        }
    }
}

/// One block of the device allocator, freed when dropped.
///
/// Dropping it after its last use was enqueued on the runtime's stream is safe: the allocator
/// hands the bytes only to later work on the same stream, and unmaps them only after
/// synchronizing that stream.
///
/// The block refers to its runtime weakly. A tensor can be parked in the runtime's own state
/// (a dropped pending transfer waits in its detached queue), and a strong reference there would
/// keep the runtime alive through itself. Once the last runtime handle is gone the stream has
/// been drained and the allocator torn down, so a block that outlives it has nothing to free.
pub(crate) struct DeviceAllocation {
    address: u64,
    bytes: u64,
    runtime: std::sync::Weak<super::runtime::CudaRuntimeState>,
}

impl DeviceAllocation {
    /// The device address.
    pub(crate) fn address(&self) -> u64 {
        self.address
    }

    /// The requested bytes.
    pub(crate) fn len(&self) -> u64 {
        self.bytes
    }

    /// The requested bytes, as a host size (the request was a `usize`, or checked against one).
    pub(crate) fn byte_len(&self) -> usize {
        usize::try_from(self.bytes).unwrap_or(usize::MAX)
    }
}

impl Drop for DeviceAllocation {
    fn drop(&mut self) {
        let Some(inner) = self.runtime.upgrade() else {
            return;
        };
        let runtime = CudaRuntime { inner };
        let Some(state) = runtime.inner.device_alloc.as_ref() else {
            return;
        };
        let address = self.address;
        // A same-stream free makes no driver call, so it runs under the allocator's own lock
        // alone: a tensor can be dropped anywhere, including inside a raw scope that already
        // holds the runtime's submission lock. A block used on another stream records events,
        // which needs the context.
        {
            let mut guard = state.lock().unwrap_or_else(|poison| poison.into_inner());
            if let Some(allocator) = guard.allocator.as_mut() {
                if !allocator.free_needs_driver(address) {
                    let _ = allocator.free(address);
                    return;
                }
            } else {
                return;
            }
        }
        let _ = runtime.with_current_context("device allocator free", || {
            let mut state = state.lock().unwrap_or_else(|poison| poison.into_inner());
            if let Some(allocator) = state.allocator.as_mut() {
                let _ = allocator.free(address);
            }
        });
    }
}

impl CudaRuntime {
    /// Whether this runtime opened with `TENFERRO_CUDA_ALLOCATOR=vmm`.
    pub(crate) fn device_alloc_enabled(&self) -> bool {
        self.inner.device_alloc.is_some()
    }

    /// The device allocator's counters, `None` before its first request or with the old pool.
    pub(crate) fn device_alloc_stats(&self) -> Option<Stats> {
        self.inner.device_alloc.as_ref().and_then(|state| {
            state
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .stats()
        })
    }

    /// Allocate `bytes` from the device allocator for work on this runtime's stream.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unavailable`] when the runtime uses the old pool, when its context cannot be
    /// activated, or when the allocator cannot serve the request after its out-of-memory retry.
    pub(crate) fn device_allocate(&self, bytes: u64) -> Result<DeviceAllocation, GpuError> {
        let Some(state) = self.inner.device_alloc.as_ref() else {
            return Err(GpuError::Unavailable {
                detail: format!("{ALLOCATOR_ENV} does not select the device allocator"),
            });
        };
        let ordinal = self.device_ordinal();
        let total_bytes = self.device_info().total_memory_bytes();
        // SAFETY: the closure enqueues nothing on the stream; it makes driver memory calls with
        // the runtime's context current and reads the stream's handle.
        let address = unsafe {
            self.with_raw_locked(Vec::new(), |raw| {
                state
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .allocate(raw.stream(), bytes, ordinal, total_bytes)
            })
        }
        .map_err(|error| GpuError::Unavailable {
            detail: error.to_string(),
        })?
        .map_err(|error| GpuError::Unavailable {
            detail: error.to_string(),
        })?;
        Ok(DeviceAllocation {
            address,
            bytes,
            runtime: std::sync::Arc::downgrade(&self.inner),
        })
    }
}

/// The device allocator state a runtime opens with: `Some` when `choice` selects it.
pub(crate) fn state_for(choice: AllocatorChoice) -> Option<Mutex<DeviceAlloc>> {
    (choice == AllocatorChoice::Vmm).then(|| Mutex::new(DeviceAlloc::default()))
}

#[cfg(test)]
mod tests;
