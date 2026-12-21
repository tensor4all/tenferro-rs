//! The ROCm engine skeleton: one runtime, one device, explicit transfers.
//!
//! Operation dispatch (contraction, linalg, FFT) is the later slices of issue #3013; this
//! engine serves placement, allocation, storage and transfers.

use super::device::{RocmDeviceError, RocmDeviceId, RocmDeviceInfo};
use super::runtime::RocmRuntime;
use crate::gpu::GpuError;

/// Why opening a ROCm engine failed.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::{RocmEngine, RocmEngineError, RocmDeviceId};
///
/// match RocmEngine::open(RocmDeviceId::from_ordinal(0)) {
///     Ok(_engine) => {}
///     Err(
///         RocmEngineError::Unavailable { .. }
///         | RocmEngineError::Open(_)
///         | RocmEngineError::Seam(_),
///     ) => {}
/// }
/// ```
#[derive(Debug)]
pub enum RocmEngineError {
    /// No ROCm device is usable on this host.
    Unavailable {
        /// What was probed and why it failed.
        detail: String,
    },
    /// The runtime could not be opened.
    Open(RocmDeviceError),
    /// The engine was asked for something it does not serve.
    Seam(GpuError),
}

impl std::fmt::Display for RocmEngineError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RocmEngineError::Unavailable { detail } => {
                write!(formatter, "no ROCm device is usable: {detail}")
            }
            RocmEngineError::Open(error) => {
                write!(formatter, "cannot open the ROCm engine: {error}")
            }
            RocmEngineError::Seam(error) => write!(formatter, "ROCm engine failure: {error}"),
        }
    }
}

impl std::error::Error for RocmEngineError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RocmEngineError::Unavailable { .. } => None,
            RocmEngineError::Open(error) => Some(error),
            RocmEngineError::Seam(error) => Some(error),
        }
    }
}

impl From<RocmDeviceError> for RocmEngineError {
    fn from(error: RocmDeviceError) -> Self {
        RocmEngineError::Open(error)
    }
}

impl From<GpuError> for RocmEngineError {
    fn from(error: GpuError) -> Self {
        RocmEngineError::Seam(error)
    }
}

/// A ROCm engine: one runtime over one device.
///
/// Construction is the only selection step: the engine is bound to the device its
/// runtime opened, and a tensor of another vendor is refused rather than moved. Explicit
/// host transfers go through [`RocmRuntime`], which serialises on the runtime's
/// submission lock.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmEngine};
///
/// if rocm_available() {
///     let engine = RocmEngine::open(RocmDeviceId::from_ordinal(0))?;
///     assert_eq!(engine.device().id().ordinal(), 0);
/// }
/// # Ok::<(), tenferro_gpu::rocm::RocmEngineError>(())
/// ```
pub struct RocmEngine {
    runtime: RocmRuntime,
}

impl RocmEngine {
    /// Open an engine on `device`.
    ///
    /// # Errors
    ///
    /// [`RocmEngineError::Unavailable`] when the host has no usable ROCm device,
    /// [`RocmEngineError::Open`] when the runtime is present and fails, including a
    /// broken install and a device the runtime refuses.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{RocmDeviceId, RocmEngine};
    ///
    /// let opened = RocmEngine::open(RocmDeviceId::from_ordinal(0));
    /// assert!(opened.is_ok() || opened.is_err());
    /// ```
    pub fn open(device: RocmDeviceId) -> Result<Self, RocmEngineError> {
        // Ask discovery first, so "no device" is a typed unavailable answer instead of an
        // error from the runtime's open path.
        let devices = super::rocm_devices()?;
        if devices.is_empty() {
            return Err(RocmEngineError::Unavailable {
                detail: "HIP reports no visible ROCm device".to_owned(),
            });
        }
        if !devices.iter().any(|visible| visible.id() == device) {
            return Err(RocmEngineError::Unavailable {
                detail: format!(
                    "ordinal {} is not among the {} visible ROCm devices",
                    device.ordinal(),
                    devices.len()
                ),
            });
        }
        Ok(Self {
            runtime: RocmRuntime::new(device)?,
        })
    }

    /// The runtime this engine submits through.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmEngine};
    ///
    /// if rocm_available() {
    ///     let engine = RocmEngine::open(RocmDeviceId::from_ordinal(0))?;
    ///     let _runtime = engine.runtime();
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmEngineError>(())
    /// ```
    pub fn runtime(&self) -> &RocmRuntime {
        &self.runtime
    }

    /// What HIP reports for this engine's device.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmEngine};
    ///
    /// if rocm_available() {
    ///     let engine = RocmEngine::open(RocmDeviceId::from_ordinal(0))?;
    ///     assert!(engine.device().wave_size() >= 32);
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmEngineError>(())
    /// ```
    pub fn device(&self) -> &RocmDeviceInfo {
        self.runtime.device()
    }

    /// Wait for every operation queued on this engine's stream.
    ///
    /// # Errors
    ///
    /// A runtime-state error, including an asynchronous failure of earlier work.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, RocmDeviceId, RocmEngine};
    ///
    /// if rocm_available() {
    ///     let engine = RocmEngine::open(RocmDeviceId::from_ordinal(0))?;
    ///     engine.synchronize().map_err(tenferro_tensor::Error::from)?;
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn synchronize(&self) -> crate::Result<()> {
        self.runtime.synchronize()
    }
}

impl std::fmt::Debug for RocmEngine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RocmEngine")
            .field("runtime", &self.runtime)
            .finish()
    }
}
