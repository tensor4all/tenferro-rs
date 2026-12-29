//! The CUDA backend: one engine over `t4a-cuda-runtime` and the `t4a-cuda-kernels`
//! catalogue (issue #2208).
//!
//! One [`CudaRuntime`] per engine owns the stream, the allocation domain, transfers and
//! pending handles; every operation reaches the kernel catalogue through the engine's typed
//! dispatchers, and the vendor libraries through [`raw::Session`].
//!
//! # Examples
//!
//! ```no_run
//! # fn main() -> Result<(), tenferro_gpu::cuda::CudaEngineError> {
//! use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};
//!
//! # #[cfg(feature = "cuda")]
//! if gpu_available() {
//!     let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
//!     let _ = engine.runtime();
//! }
//! # Ok(())
//! # }
//! ```

pub(crate) mod device;
mod device_record;
pub(crate) mod identity;

/// The `cudarc` crate tenferro-gpu is built against (issue #1940).
///
/// Downstream code that calls a CUDA vendor library (cuBLAS, cuSOLVER, ...) on tenferro buffers
/// through [`raw::Session`] should take its bindings from here, so they always match tenferro's
/// `cudarc` version and CUDA version selection. The re-export is not a stable API of its own: it
/// moves with tenferro's `cudarc` requirement.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::cudarc::cublas::sys::cublasOperation_t;
///
/// let no_transpose = cublasOperation_t::CUBLAS_OP_N;
/// assert_ne!(no_transpose, cublasOperation_t::CUBLAS_OP_T);
/// ```
pub use ::cudarc;
pub use device::{cuda_devices, CudaDeviceError, CudaDeviceId, CudaDeviceInfo};

pub use identity::{CudaComputeCapability, CudaDeviceUuid, GpuExtensionCapability};

/// The CUDA backend's seam identity.
///
/// Its allocation is the `t4a-cuda-runtime` buffer the runtime hands out; a
/// [`gpu::Buffer<CudaBackend>`] owns it, so no consumer reaches into tensor storage for a
/// device address.
#[doc(hidden)]
pub(crate) struct CudaBackend;

impl crate::gpu::Backend for CudaBackend {
    type Allocation = t4a_cuda_runtime::Buffer;
}

/// Whether any CUDA device is usable, probed through the CUDA runtime.
///
/// A capability query, not an action: it asks the runtime how many devices it can open and
/// reports whether that count is non-zero, so nothing is bound, allocated or configured and
/// the answer is the same however often it is asked. Call it before [`CudaEngine::open`] to
/// turn "this host has no CUDA device" into a skip instead of an error.
///
/// Only the cost of the probe is paid: a driver that is missing or refuses discovery counts
/// as unavailable rather than as a failure.
///
/// # Panics
///
/// Panics when `TENFERRO_REQUIRE_GPU` is set and no device is usable, which is how a hardware
/// lane refuses to report success without hardware. Leave the variable unset for the ordinary
/// query.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::gpu_available;
///
/// // The probe is idempotent: a host without a CUDA device simply reports `false`.
/// let available = gpu_available();
/// assert_eq!(available, gpu_available());
/// ```
pub fn gpu_available() -> bool {
    let available = t4a_cuda_runtime::device_count()
        .map(|count| count > 0)
        .unwrap_or(false);
    // The GPU lane sets `TENFERRO_REQUIRE_GPU=1`: there a missing device must fail the test
    // rather than skip it, so a hardware lane cannot report success without hardware.
    assert!(
        available || std::env::var_os("TENFERRO_REQUIRE_GPU").is_none(),
        "TENFERRO_REQUIRE_GPU is set but no CUDA device is usable"
    );
    available
}
/// The seam this adapter implements.
pub use crate::gpu;

mod cutensor;
mod dispatch;
pub mod dlpack;
mod engine;
mod error;
mod event_domain;
mod foreign_module;
mod fusion;
mod launch;
mod live_trace;
pub mod one_route;
mod pending;
mod pinned;
mod pool_trace;
mod publication;
pub mod raw;
mod runtime;
mod runtime_adapter;
mod trace_flag;

pub use runtime_adapter::{cuda_runtime_engine_registration, cuda_runtime_hardware_class};
mod storage;
mod structural;
mod tiled_route;
mod transfer;
pub(crate) mod vendor;
mod vmm;

mod capability;
pub use capability::cuda_capabilities;
#[cfg(feature = "test-hooks")]
pub use cutensor::fail_next_contraction_seal_after_enqueue;
pub use cutensor::{Contraction, Cutensor, Operand};
pub use engine::{CudaEngine, CudaEngineError};
pub use fusion::PreparedFusion;
pub use launch::{device_buffer, layout_arg, KernelModules};
pub use live_trace::LiveBytesTrace;
pub use pending::{PendingDownload, PendingUpload, RejectedTransfer, TransferSubmitError};
pub use pinned::PinnedHostBuffer;
pub use publication::{
    PublicationAdmissionError, PublicationDownload, PublicationError, RejectedPublication,
    SourcePublication,
};
pub use runtime::{
    CudaMemoryInfo, CudaRuntime, CudaRuntimeIdentity, PinnedStagingStats,
    DEFAULT_PINNED_STAGING_LIMIT_BYTES,
};
pub use tiled_route::TILED_MAX_SHARED_BYTES;
pub use transfer::{download_pending, download_tensor, upload_pending, upload_tensor};
pub use vendor::{Cublas, GemmRequest};

#[cfg(test)]
mod tests;
