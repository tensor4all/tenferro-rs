//! Device discovery: what HIP reports, and the provider-qualified ordinal tenferro uses.

use std::fmt;

use tenferro_tensor::BoxError;

use super::identity::RocmGfxTarget;

/// The HIP runtime failure that made discovery fail.
///
/// Absent is not broken (design doc §9): no library, or a library with no visible device,
/// is an empty list; a library that is present and does not work is this error.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::{rocm_devices, RocmDeviceError};
///
/// // The probe's only failure type: a present HIP runtime that does not work.
/// let devices: Result<Vec<_>, RocmDeviceError> = rocm_devices();
/// assert!(devices.is_ok() || devices.is_err());
/// ```
#[derive(Debug, thiserror::Error)]
#[error("the ROCm device probe failed")]
pub struct RocmDeviceError {
    #[source]
    source: BoxError,
}

impl RocmDeviceError {
    pub(crate) fn wrap(source: t4a_hip_runtime::Error) -> Self {
        Self {
            source: Box::new(source),
        }
    }
}

/// Provider-qualified identity of a ROCm device ordinal.
///
/// A device ID is an opaque ROCm provider value. Use [`Self::ordinal`] only when passing
/// the selected ordinal to HIP APIs. The ordinal is process-visible and may change when
/// `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` changes.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::RocmDeviceId;
///
/// let device = RocmDeviceId::from_ordinal(1);
/// assert_eq!(device.ordinal(), 1);
/// ```
#[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct RocmDeviceId(u32);

impl RocmDeviceId {
    /// Construct a device ID from its HIP ordinal.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::RocmDeviceId;
    ///
    /// const DEVICE: RocmDeviceId = RocmDeviceId::from_ordinal(0);
    /// assert_eq!(DEVICE.ordinal(), 0);
    /// ```
    pub const fn from_ordinal(ordinal: u32) -> Self {
        Self(ordinal)
    }

    /// Return the HIP ordinal represented by this device ID.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::RocmDeviceId;
    ///
    /// assert_eq!(RocmDeviceId::from_ordinal(2).ordinal(), 2);
    /// ```
    pub const fn ordinal(self) -> u32 {
        self.0
    }
}

impl fmt::Debug for RocmDeviceId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("RocmDeviceId")
            .field(&self.0)
            .finish()
    }
}

/// Immutable metadata describing one ROCm device.
///
/// Equality and debug output are deterministic only while the process-visible HIP
/// topology remains unchanged; they do not provide stable identity across topology
/// changes.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
///
/// if rocm_available() {
///     for device in rocm_devices()? {
///         println!("{} on {}", device.name(), device.gfx_target());
///     }
/// }
/// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RocmDeviceInfo {
    id: RocmDeviceId,
    name: String,
    gfx_target: RocmGfxTarget,
    wave_size: u32,
    integrated: bool,
    total_memory_bytes: u64,
    memory_pools: bool,
    runtime_version: i32,
    driver_version: i32,
}

impl RocmDeviceInfo {
    fn new(id: RocmDeviceId, info: t4a_hip_runtime::DeviceInfo) -> Self {
        Self {
            id,
            name: info.name,
            gfx_target: RocmGfxTarget::parse(&info.gcn_arch_name),
            wave_size: info.warp_size,
            integrated: info.integrated,
            total_memory_bytes: info.total_global_mem,
            memory_pools: info.memory_pools,
            runtime_version: info.runtime_version,
            driver_version: info.driver_version,
        }
    }

    /// This device's provider-qualified ID.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     let id = rocm_devices()?[0].id();
    ///     assert_eq!(id.ordinal(), 0);
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn id(&self) -> RocmDeviceId {
        self.id
    }

    /// This device's display name.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     let _name = rocm_devices()?[0].name().to_owned();
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The device's gfx target, without the `:xnack`/`:sramecc` target-feature suffix.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     let devices = rocm_devices()?;
    ///     assert!(devices[0].gfx_target().as_str().starts_with("gfx"));
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn gfx_target(&self) -> &RocmGfxTarget {
        &self.gfx_target
    }

    /// The wavefront width the device executes (32 on RDNA, 64 on CDNA).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     assert!(rocm_devices()?[0].wave_size() >= 32);
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn wave_size(&self) -> u32 {
        self.wave_size
    }

    /// Whether the GPU shares memory with the host (an APU such as gfx1150).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     let _integrated = rocm_devices()?[0].is_integrated();
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn is_integrated(&self) -> bool {
        self.integrated
    }

    /// `totalGlobalMem` in bytes, as HIP reports it.
    ///
    /// On an integrated GPU this depends on BIOS and kernel settings, so it is reported
    /// and never assumed.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     assert!(rocm_devices()?[0].total_memory_bytes() > 0);
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn total_memory_bytes(&self) -> u64 {
        self.total_memory_bytes
    }

    /// Whether the device advertises stream-ordered memory pools.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     let _pools = rocm_devices()?[0].supports_memory_pools();
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn supports_memory_pools(&self) -> bool {
        self.memory_pools
    }

    /// `hipRuntimeGetVersion` of the loaded runtime.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     assert!(rocm_devices()?[0].runtime_version() > 0);
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn runtime_version(&self) -> i32 {
        self.runtime_version
    }

    /// `hipDriverGetVersion` of the loaded driver.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::rocm::{rocm_available, rocm_devices};
    ///
    /// if rocm_available() {
    ///     assert!(rocm_devices()?[0].driver_version() > 0);
    /// }
    /// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
    /// ```
    pub fn driver_version(&self) -> i32 {
        self.driver_version
    }
}

/// List the ROCm devices HIP reports, in ordinal order.
///
/// The list is empty when `libamdhip64` does not load or the loaded runtime sees no
/// device; a candidate that exists and fails is [`RocmDeviceError`] (§9 of the design
/// doc, "absent is not broken").
///
/// HIP is loaded on Linux only (`t4a-hip-sys`'s loader is a stub elsewhere), so a macOS
/// or Windows host reports [`RocmDeviceError`] instead of an empty list.
///
/// # Errors
///
/// [`RocmDeviceError`] when the HIP runtime is present and fails, including a duplicate
/// `libamdhip64`, a missing symbol, and an empty `HSA_OVERRIDE_GFX_VERSION`; on a
/// non-Linux host, because that HIP runtime cannot be loaded at all.
///
/// # Examples
///
/// ```
/// # #[cfg(target_os = "linux")]
/// # {
/// use tenferro_gpu::rocm::rocm_devices;
///
/// let devices = rocm_devices()?;
/// // A host without a visible ROCm device is an empty list, not a failure.
/// assert!(devices.iter().all(|device| device.wave_size() >= 32));
/// # }
/// # Ok::<(), tenferro_gpu::rocm::RocmDeviceError>(())
/// ```
pub fn rocm_devices() -> Result<Vec<RocmDeviceInfo>, RocmDeviceError> {
    match t4a_hip_runtime::probe() {
        Ok(devices) => Ok(devices
            .into_iter()
            .map(|info| {
                let ordinal = u32::try_from(info.ordinal).unwrap_or(u32::MAX);
                RocmDeviceInfo::new(RocmDeviceId::from_ordinal(ordinal), info)
            })
            .collect()),
        // No library, or a library that sees no device: absent, not broken.
        Err(t4a_hip_runtime::Error::Unavailable { .. }) => Ok(Vec::new()),
        Err(error) => Err(RocmDeviceError::wrap(error)),
    }
}

/// Describe one ROCm device.
pub(crate) fn rocm_device(device: RocmDeviceId) -> Result<RocmDeviceInfo, RocmDeviceError> {
    t4a_hip_runtime::device_info(device.ordinal() as usize)
        .map(|info| RocmDeviceInfo::new(device, info))
        .map_err(RocmDeviceError::wrap)
}
