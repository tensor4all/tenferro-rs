//! The ROCm runtime handle: one `t4a-hip-runtime` runtime, one device, one allocation
//! domain, one submission lock for explicit host transfers.

use std::sync::{Arc, Mutex};

use tenferro_tensor::AllocationDomainId;

use super::device::{rocm_device, RocmDeviceError, RocmDeviceId, RocmDeviceInfo};

/// Identity of one opened runtime; equal only for clones of the same handle.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
///
/// if rocm_available() {
///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
///     assert_eq!(runtime.identity(), runtime.identity());
/// }
/// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
/// ```
#[derive(Debug, Clone)]
pub struct RocmRuntimeIdentity {
    marker: Arc<u8>,
}

impl PartialEq for RocmRuntimeIdentity {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.marker, &other.marker)
    }
}

impl Eq for RocmRuntimeIdentity {}

/// Memory accounting of one ROCm runtime.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
///
/// if rocm_available() {
///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
///     let info = runtime.memory_info().map_err(tenferro_tensor::Error::from)?;
///     assert!(info.total_bytes >= info.reserved_bytes);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RocmMemoryInfo {
    /// `totalGlobalMem` of the device, in bytes.
    pub total_bytes: u64,
    /// Bytes allocated to live buffers of this runtime.
    pub used_bytes: u64,
    /// Bytes of physical backing the runtime's allocator holds, live or cached.
    pub reserved_bytes: u64,
}

/// One allocation domain of a ROCm device.
///
/// The runtime owns one HIP stream and one allocation pool per device (the
/// `t4a-hip-runtime` caching allocator; design doc Q2). Buffers carry a handle to it, so
/// a buffer outliving the engine is safe; the pool itself is freed when the runtime is
/// dropped, after a synchronise proves the stream drained.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
///
/// if rocm_available() {
///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
///     let buffer = runtime.upload_bytes(&[1, 2, 3, 4]).map_err(tenferro_tensor::Error::from)?;
///     let back = runtime.download_bytes(&buffer).map_err(tenferro_tensor::Error::from)?;
///     assert_eq!(back, vec![1, 2, 3, 4]);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct RocmRuntime {
    state: Arc<RocmRuntimeState>,
    marker: Arc<u8>,
}

struct RocmRuntimeState {
    device: RocmDeviceInfo,
    allocation_domain: AllocationDomainId,
    /// `None` only while the state is being torn down.
    runtime: Mutex<Option<t4a_hip_runtime::Runtime>>,
}

impl RocmRuntime {
    /// Open `device` and create its stream and allocation pool.
    ///
    /// # Errors
    ///
    /// [`RocmDeviceError`] when the HIP runtime is absent, unusable or refuses the
    /// device; see [`rocm_devices`](super::rocm_devices) for the absent/broken split.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     assert_eq!(runtime.device_ordinal(), 0);
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn new(device: RocmDeviceId) -> Result<Self, RocmDeviceError> {
        let info = rocm_device(device)?;
        let runtime = t4a_hip_runtime::Runtime::open(device.ordinal() as usize)
            .map_err(RocmDeviceError::wrap)?;
        Ok(Self {
            state: Arc::new(RocmRuntimeState {
                device: info,
                allocation_domain: AllocationDomainId::fresh(),
                runtime: Mutex::new(Some(runtime)),
            }),
            marker: Arc::new(0),
        })
    }

    /// Identity of this runtime.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     let _identity = runtime.identity();
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn identity(&self) -> RocmRuntimeIdentity {
        RocmRuntimeIdentity {
            marker: Arc::clone(&self.marker),
        }
    }

    /// What HIP reports for this runtime's device.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     assert!(!runtime.device().name().is_empty());
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn device(&self) -> &RocmDeviceInfo {
        &self.state.device
    }

    /// The device ordinal this runtime owns.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     assert_eq!(RocmRuntime::new(RocmDeviceId::from_ordinal(0))?.device_ordinal(), 0);
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn device_ordinal(&self) -> usize {
        self.state.device.id().ordinal() as usize
    }

    /// The allocation domain every buffer of this runtime belongs to.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     assert_eq!(runtime.allocation_domain_id(), runtime.allocation_domain_id());
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn allocation_domain_id(&self) -> AllocationDomainId {
        self.state.allocation_domain
    }

    /// Allocate `bytes` zeroed bytes from this runtime's pool.
    ///
    /// # Errors
    ///
    /// [`crate::Error`] with kind [`tenferro_tensor::ErrorKind::OutOfMemory`] when the
    /// allocation does not fit, and a runtime-state error for any other HIP failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     let buffer = runtime.alloc_zeroed(16).map_err(tenferro_tensor::Error::from)?;
    ///     assert_eq!(runtime.download_bytes(&buffer)?, vec![0u8; 16]);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn alloc_zeroed(&self, bytes: usize) -> crate::Result<t4a_hip_runtime::Buffer> {
        let mut guard = self.submit()?;
        let runtime = guard.as_mut().ok_or_else(|| {
            crate::Error::runtime_state("rocm allocation", "the runtime is closed")
        })?;
        runtime
            .alloc_zeroed(bytes)
            .map_err(|error| super::error::runtime_source("rocm allocation", error))
    }

    /// Copy `data` into a fresh device allocation, after every operation queued before it.
    ///
    /// The copy is blocking: the call returns once the host slice has been read, so the
    /// caller can free it immediately. Pending and pinned routes are not part of the
    /// skeleton (design doc Q8).
    ///
    /// # Errors
    ///
    /// Returns an error if the runtime lock is poisoned, the runtime is closed,
    /// device allocation fails (including out of memory), the host-to-device copy
    /// cannot be queued, or stream synchronisation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     let buffer = runtime.upload_bytes(&[7u8, 8, 9]).map_err(tenferro_tensor::Error::from)?;
    ///     assert_eq!(runtime.download_bytes(&buffer)?, vec![7, 8, 9]);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn upload_bytes(&self, data: &[u8]) -> crate::Result<t4a_hip_runtime::Buffer> {
        let mut guard = self.submit()?;
        let runtime = guard
            .as_mut()
            .ok_or_else(|| crate::Error::runtime_state("rocm upload", "the runtime is closed"))?;
        runtime
            .upload(data)
            .map_err(|error| super::error::runtime_source("rocm upload", error))
    }

    /// Copy a buffer of this runtime back to the host, after every operation queued
    /// before it.
    ///
    /// # Errors
    ///
    /// [`crate::Error::runtime_state`] for a buffer of another runtime, and a
    /// runtime-state error when the copy or the synchronisation fails.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     let buffer = runtime.upload_bytes(&[1u8]).map_err(tenferro_tensor::Error::from)?;
    ///     assert_eq!(runtime.download_bytes(&buffer)?, vec![1]);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn download_bytes(&self, buffer: &t4a_hip_runtime::Buffer) -> crate::Result<Vec<u8>> {
        let mut guard = self.submit()?;
        let runtime = guard
            .as_mut()
            .ok_or_else(|| crate::Error::runtime_state("rocm download", "the runtime is closed"))?;
        runtime
            .download(buffer)
            .map_err(|error| super::error::runtime_source("rocm download", error))
    }

    /// Wait for every operation queued on this runtime's stream.
    ///
    /// # Errors
    ///
    /// A runtime-state error, including an asynchronous failure of earlier work.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     runtime.synchronize()?;
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn synchronize(&self) -> crate::Result<()> {
        let mut guard = self.submit()?;
        let runtime = guard.as_mut().ok_or_else(|| {
            crate::Error::runtime_state("rocm synchronize", "the runtime is closed")
        })?;
        runtime
            .synchronize()
            .map_err(|error| super::error::runtime_source("rocm synchronize", error))
    }

    /// Memory accounting: the device total and the pool's live and reserved bytes.
    ///
    /// # Errors
    ///
    /// Returns a runtime-state error if the runtime lock is poisoned by an earlier
    /// panic or the runtime is closed. Reading the pool counters does not call HIP.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmRuntime};
    ///
    /// if rocm_available() {
    ///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
    ///     let info = runtime.memory_info()?;
    ///     assert!(info.total_bytes > 0);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn memory_info(&self) -> crate::Result<RocmMemoryInfo> {
        let guard = self.submit()?;
        let runtime = guard.as_ref().ok_or_else(|| {
            crate::Error::runtime_state("rocm memory info", "the runtime is closed")
        })?;
        let stats = runtime
            .pool_stats()
            .map_err(|error| super::error::runtime_source("rocm memory info", error))?;
        Ok(RocmMemoryInfo {
            total_bytes: self.state.device.total_memory_bytes(),
            used_bytes: stats.used_bytes,
            reserved_bytes: stats.reserved_bytes,
        })
    }

    fn submit(&self) -> crate::Result<std::sync::MutexGuard<'_, Option<t4a_hip_runtime::Runtime>>> {
        self.state.runtime.lock().map_err(|_| {
            crate::Error::runtime_state(
                "rocm runtime",
                "the runtime lock is poisoned by an earlier panic",
            )
        })
    }
}

impl std::fmt::Debug for RocmRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RocmRuntime")
            .field("device", &self.device_ordinal())
            .field("allocation_domain", &self.allocation_domain_id())
            .finish()
    }
}

impl Drop for RocmRuntimeState {
    fn drop(&mut self) {
        // Teardown contract (design doc §6): destroy the stream and pool only after a
        // synchronise proves the stream drained; otherwise leak them rather than free
        // memory an in-flight operation may still touch.
        let mut guard = match self.runtime.lock() {
            Ok(guard) => guard,
            Err(poison) => {
                // A poisoned lock means a submission panicked mid-operation, so the
                // stream drain is unproven; leak the runtime instead of tearing down
                // underneath it.
                if let Some(runtime) = poison.into_inner().take() {
                    std::mem::forget(runtime);
                }
                return;
            }
        };
        let Some(mut runtime) = guard.take() else {
            return;
        };
        match runtime.synchronize() {
            Ok(()) => {}
            Err(_) => std::mem::forget(runtime),
        }
    }
}
