//! Device and runtime memory figures for a caller that sizes work to the device (#3125).

use super::CudaRuntime;

/// A snapshot of device memory and of what one [`CudaRuntime`] holds on that device.
///
/// The two `device_*` fields come from `cuMemGetInfo` and describe the whole device: the free
/// figure already excludes memory held by other processes, by other runtimes in this process
/// and by this runtime's allocator. It is not "available memory": idle bytes this runtime's
/// allocator has reserved (`pool_reserved_bytes - pool_used_bytes`) are reusable by this runtime
/// but are not counted as free, and another process may take free memory at any time. No field
/// carries a freshness or accounting guarantee beyond the moment it was read, and the fields are
/// not read atomically with each other.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
///
/// if gpu_available() {
///     let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
///     let info = engine.runtime().memory_info()?;
///     let idle_reserved = info.pool_reserved_bytes.saturating_sub(info.pool_used_bytes);
///     println!(
///         "{} of {} device bytes free, {} more reserved and idle in this runtime",
///         info.device_free_bytes, info.device_total_bytes, idle_reserved
///     );
/// }
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaMemoryInfo {
    /// Free memory on the whole device (`cuMemGetInfo`), across every process and runtime.
    pub device_free_bytes: u64,
    /// Total memory of the device (`cuMemGetInfo`).
    pub device_total_bytes: u64,
    /// Bytes of the live device allocations of this runtime.
    pub live_bytes: u64,
    /// Bytes this runtime's allocator has in use.
    pub pool_used_bytes: u64,
    /// Bytes this runtime's allocator has reserved from the driver, in use or idle.
    pub pool_reserved_bytes: u64,
}

impl CudaRuntime {
    /// Read device-wide free and total memory and this runtime's allocation figures.
    ///
    /// See [`CudaMemoryInfo`] for what each figure covers; the result is a snapshot.
    ///
    /// # Errors
    ///
    /// [`crate::Error::RuntimeState`] when called from inside an active raw scope of this runtime
    /// on the same thread, and [`crate::Error::RuntimeStateSource`] when the runtime cannot make
    /// its context current or `cuMemGetInfo` fails.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
    ///
    /// if gpu_available() {
    ///     let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
    ///     let info = engine.runtime().memory_info()?;
    ///     assert!(info.device_free_bytes <= info.device_total_bytes);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn memory_info(&self) -> crate::Result<CudaMemoryInfo> {
        let stats = self.stats()?;
        let (device_free_bytes, device_total_bytes) = self.device_memory()?;
        Ok(CudaMemoryInfo {
            device_free_bytes,
            device_total_bytes,
            live_bytes: stats.live_bytes as u64,
            pool_used_bytes: stats.pool_used_bytes,
            pool_reserved_bytes: stats.pool_reserved_bytes,
        })
    }

    /// `cuMemGetInfo` on this runtime's device as `(free, total)` bytes, with its context current.
    pub(crate) fn device_memory(&self) -> crate::Result<(u64, u64)> {
        self.with_current_context("cuMemGetInfo", cudarc::driver::result::mem_get_info)?
            .map(|(free, total)| (free as u64, total as u64))
            .map_err(|error| crate::Error::runtime_state_source("cuMemGetInfo", error))
    }
}
