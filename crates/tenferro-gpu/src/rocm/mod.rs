//! The ROCm (HIP) engine skeleton: one engine per device over `t4a-hip-runtime`
//! (issue [#3013](https://github.com/tensor4all/tenferro-rs/issues/3013), slice 1).
//!
//! The slice supplies placement, device discovery and selection, storage, explicit
//! host transfers and synchronisation. Contraction, linalg and FFT dispatch are later
//! slices; until they land, a [`RocmEngine`] serves no numerical operation, and no ROCm
//! library is linked: HIP, rocBLAS and rocSOLVER are opened at run time by
//! `t4a-hip-runtime`/`t4a-hip-sys`.
//!
//! # Examples
//!
//! ```
//! #[cfg(feature = "rocm")]
//! use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmEngine};
//!
//! #[cfg(feature = "rocm")]
//! fn first_rocm_backend() -> Result<Option<RocmEngine>, tenferro_gpu::rocm::RocmEngineError> {
//!     let devices = tenferro_gpu::rocm::rocm_devices()?;
//!     let Some(device) = devices.first() else {
//!         return Ok(None);
//!     };
//!     Ok(Some(RocmEngine::open(device.id())?))
//! }
//!
//! // This ordinary doctest checks the discovery-based selection API without
//! // requiring ROCm hardware at test time.
//! #[cfg(feature = "rocm")]
//! let _example: fn() -> Result<Option<RocmEngine>, tenferro_gpu::rocm::RocmEngineError> =
//!     first_rocm_backend;
//! ```

pub(crate) mod device;
mod engine;
mod error;
pub(crate) mod identity;
mod runtime;
mod storage;
mod transfer;

pub use device::{rocm_devices, RocmDeviceError, RocmDeviceId, RocmDeviceInfo};
pub use engine::{RocmEngine, RocmEngineError};
pub use identity::RocmGfxTarget;
pub use runtime::{RocmMemoryInfo, RocmRuntime, RocmRuntimeIdentity};
pub use transfer::{download_tensor, upload_tensor};

/// The ROCm backend's seam identity.
///
/// Its allocation is the `t4a-hip-runtime` buffer the runtime hands out; a
/// [`crate::gpu::Buffer<RocmBackend>`] owns it, so no consumer reaches into tensor
/// storage for a device address.
#[doc(hidden)]
pub(crate) struct RocmBackend;

impl crate::gpu::Backend for RocmBackend {
    type Allocation = t4a_hip_runtime::Buffer;
}

/// Whether any ROCm device is usable, probed through the HIP runtime.
///
/// A capability query, not an action: it asks HIP how many devices it sees and reports
/// whether that count is non-zero, so nothing is allocated or configured and the answer is
/// the same however often it is asked.
///
/// A host without ROCm reports `false`; a host whose ROCm is present but broken also
/// reports `false` here, because the probe result is folded to a bool. Call
/// [`rocm_devices`] for the typed error instead (design doc §9).
///
/// # Panics
///
/// Panics when `TENFERRO_REQUIRE_ROCM` is set and no device is usable, which is how a
/// hardware lane refuses to report success without hardware. Leave the variable unset for
/// the ordinary query.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::rocm_available;
///
/// // The probe is idempotent: a host without ROCm simply reports `false`.
/// let available = rocm_available();
/// assert_eq!(available, rocm_available());
/// ```
pub fn rocm_available() -> bool {
    let available = rocm_devices()
        .map(|devices| !devices.is_empty())
        .unwrap_or(false);
    // The ROCm device lane sets `TENFERRO_REQUIRE_ROCM=1`: there a missing device must
    // fail the test rather than skip it, so the lane cannot report success without
    // hardware. It is a separate variable from `TENFERRO_REQUIRE_GPU` so a `cuda,rocm`
    // build on the CUDA lane does not fail its ROCm probe (design doc Q5).
    assert!(
        available || std::env::var_os("TENFERRO_REQUIRE_ROCM").is_none(),
        "TENFERRO_REQUIRE_ROCM is set but no ROCm device is usable"
    );
    available
}
