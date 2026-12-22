//! Zero-copy import of CUDA tensors described by DLPack 1.x (tenferro-rs#2815).
//!
//! A producer (CUDA.jl, PyTorch, JAX) describes one device allocation with a
//! [`DLManagedTensorVersioned`]. [`DlpackTensor::from_raw`] takes ownership of that descriptor,
//! and [`CudaEngine::import_dlpack`] turns it into an ordinary tensor of the engine's allocation
//! domain without allocating device memory and without copying. The imported tensor is read-only
//! inside tenferro; the producer's deleter runs exactly once, after every device read has
//! completed. The full contract is `docs/design/dlpack-cuda-interop.md`.
//!
//! # Examples
//!
//! ```
//! use tenferro_gpu::cuda::dlpack::{DlpackImportError, DlpackTensor};
//!
//! // SAFETY: a null descriptor is refused without being read.
//! let refused = unsafe { DlpackTensor::from_raw(std::ptr::null_mut()) };
//! assert!(matches!(refused, Err(DlpackImportError::NullManagedTensor)));
//! ```

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Weak};

use tenferro_tensor::{
    AllocationId, Complex32, Complex64, DType, StorageBuffer, Tensor, TensorScalar, TypedTensor,
};

use super::engine::CudaEngine;

pub use t4a_cuda_runtime::{ForeignImportError, ReadyOn};

/// The DLPack major version this module reads.
pub const DLPACK_MAJOR_VERSION: u32 = 1;
/// The DLPack minor version whose header this module mirrors.
pub const DLPACK_MINOR_VERSION: u32 = 0;

/// Descriptor flag: the consumer must not write the memory.
pub const DLPACK_FLAG_BITMASK_READ_ONLY: u64 = 1 << 0;
/// Descriptor flag: the producer copied the data to build this descriptor.
pub const DLPACK_FLAG_BITMASK_IS_COPIED: u64 = 1 << 1;

/// `DLDeviceType` of ordinary CUDA device memory.
pub const K_DL_CUDA: i32 = 2;

/// `DLDataTypeCode` of signed integers.
pub const K_DL_INT: u8 = 0;
/// `DLDataTypeCode` of IEEE floating point numbers.
pub const K_DL_FLOAT: u8 = 2;
/// `DLDataTypeCode` of complex numbers; `bits` counts both components.
pub const K_DL_COMPLEX: u8 = 5;

/// Base alignment every CUDA kernel and cuTENSOR descriptor of this crate assumes.
const MIN_ALIGNMENT: usize = 16;

/// The version of the DLPack ABI a descriptor was written with.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::*;
///
/// let version = DLPackVersion { major: DLPACK_MAJOR_VERSION, minor: DLPACK_MINOR_VERSION };
/// assert_eq!((version.major, version.minor), (1, 0));
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DLPackVersion {
    /// Major version; a different value is a different ABI.
    pub major: u32,
    /// Minor version; additions only.
    pub minor: u32,
}

/// The device a DLPack tensor lives on.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::{DLDevice, K_DL_CUDA};
///
/// let first_gpu = DLDevice { device_type: K_DL_CUDA, device_id: 0 };
/// assert_eq!(first_gpu.device_type, 2);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DLDevice {
    /// The `DLDeviceType` value.
    pub device_type: i32,
    /// The device ordinal.
    pub device_id: i32,
}

/// The element type of a DLPack tensor.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::{DLDataType, K_DL_COMPLEX};
///
/// // `Complex64` holds two 64-bit components.
/// let complex64 = DLDataType { code: K_DL_COMPLEX, bits: 128, lanes: 1 };
/// assert_eq!(complex64.bits / 8, 16);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DLDataType {
    /// The `DLDataTypeCode` value.
    pub code: u8,
    /// Bits of one lane.
    pub bits: u8,
    /// Vector lanes; `1` for a scalar element.
    pub lanes: u16,
}

/// The plain DLPack tensor descriptor (`DLTensor`).
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::*;
///
/// // A 2 x 3 column-major `f32` matrix, as CUDA.jl stores it.
/// let (mut shape, mut strides) = ([2_i64, 3], [1_i64, 2]);
/// let mut describe = |address: u64| DLTensor {
///     data: address as usize as *mut std::ffi::c_void,
///     device: DLDevice { device_type: K_DL_CUDA, device_id: 0 },
///     ndim: 2,
///     dtype: DLDataType { code: K_DL_FLOAT, bits: 32, lanes: 1 },
///     shape: shape.as_mut_ptr(),
///     strides: strides.as_mut_ptr(),
///     byte_offset: 0,
/// };
/// assert_eq!(describe(0x1000).ndim, 2);
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DLTensor {
    /// Address of the allocation; a device address for CUDA memory.
    pub data: *mut c_void,
    /// The device that owns `data`.
    pub device: DLDevice,
    /// Number of axes.
    pub ndim: i32,
    /// The element type.
    pub dtype: DLDataType,
    /// `ndim` extents.
    pub shape: *mut i64,
    /// `ndim` strides in elements, or null for compact row-major.
    pub strides: *mut i64,
    /// Bytes from `data` to the first element.
    pub byte_offset: u64,
}

/// An owned DLPack tensor (`DLManagedTensorVersioned`).
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::{DLManagedTensorVersioned, DLPACK_FLAG_BITMASK_READ_ONLY};
///
/// fn is_read_only(managed: &DLManagedTensorVersioned) -> bool {
///     managed.flags & DLPACK_FLAG_BITMASK_READ_ONLY != 0
/// }
/// # let _ = is_read_only;
/// ```
#[repr(C)]
#[derive(Debug)]
pub struct DLManagedTensorVersioned {
    /// The ABI version; the fields up to `flags` are stable across major versions.
    pub version: DLPackVersion,
    /// The producer's own context.
    pub manager_ctx: *mut c_void,
    /// Releases the descriptor and the producer's hold on the memory.
    pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensorVersioned)>,
    /// `DLPACK_FLAG_BITMASK_*` bits.
    pub flags: u64,
    /// The tensor itself.
    pub dl_tensor: DLTensor,
}

/// Why a DLPack descriptor cannot be imported.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::DlpackImportError;
///
/// let error = DlpackImportError::NonZeroByteOffset { byte_offset: 8 };
/// assert!(error.to_string().contains("byte_offset 8"));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DlpackImportError {
    /// The descriptor pointer is null.
    #[error("the DLPack managed tensor is null")]
    NullManagedTensor,
    /// The descriptor was written with another major ABI version.
    #[error("DLPack version {major}.{minor} is not supported, expected major version 1")]
    UnsupportedVersion {
        /// The descriptor's major version.
        major: u32,
        /// The descriptor's minor version.
        minor: u32,
    },
    /// The descriptor carries a flag this import does not implement.
    #[error("DLPack flags {flags:#x} are not supported")]
    UnsupportedFlags {
        /// The descriptor's flags.
        flags: u64,
    },
    /// The descriptor has no deleter, so its owner could never be released.
    #[error("the DLPack managed tensor has no deleter")]
    MissingDeleter,
    /// The memory is not ordinary CUDA device memory.
    #[error("DLPack device type {device_type} (device {device_id}) is not CUDA device memory")]
    UnsupportedDevice {
        /// The descriptor's `DLDeviceType`.
        device_type: i32,
        /// The descriptor's ordinal.
        device_id: i32,
    },
    /// The descriptor names another CUDA device than the engine's.
    #[error("the DLPack tensor is on CUDA device {found}, the engine on device {expected}")]
    DeviceMismatch {
        /// The engine's ordinal.
        expected: usize,
        /// The descriptor's ordinal.
        found: i32,
    },
    /// The element type has no CUDA tensor counterpart.
    #[error("DLPack dtype (code {code}, bits {bits}, lanes {lanes}) is not supported")]
    UnsupportedDType {
        /// The `DLDataTypeCode`.
        code: u8,
        /// Bits per lane.
        bits: u8,
        /// Vector lanes.
        lanes: u16,
    },
    /// A typed import named another scalar type than the descriptor's.
    #[error("the DLPack tensor holds {found:?}, the import asked for {expected:?}")]
    TypedMismatch {
        /// The requested element type.
        expected: DType,
        /// The descriptor's element type.
        found: DType,
    },
    /// The shape is negative, missing or too large to address.
    #[error("invalid DLPack shape: {reason}")]
    InvalidShape {
        /// What is wrong with it.
        reason: &'static str,
    },
    /// The strides do not describe a compact column-major tensor.
    ///
    /// Null strides mean compact row-major in DLPack, so they are reported here (as an empty
    /// list) when more than one extent exceeds one.
    #[error("DLPack strides {strides:?} are not compact column-major")]
    NonCompactLayout {
        /// The descriptor's strides in elements; empty when they were null.
        strides: Vec<i64>,
    },
    /// The first element does not start at `data`.
    #[error("DLPack byte_offset {byte_offset} is not supported, expected 0")]
    NonZeroByteOffset {
        /// The descriptor's offset.
        byte_offset: u64,
    },
    /// The CUDA runtime refused the pointer, its context or the readiness handle.
    #[error(transparent)]
    Runtime(#[from] ForeignImportError),
}

/// A refused import, handing the descriptor back unconsumed.
///
/// Nothing was copied and the deleter was not called. Dropping `tensor` calls it; to keep the
/// descriptor, take it back with [`DlpackTensor::into_raw`].
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::{DlpackImportError, DlpackTensor, ImportRejected};
///
/// /// Keep a descriptor with an unsupported layout, to copy it explicitly instead.
/// fn to_copy(rejected: ImportRejected) -> Option<DlpackTensor> {
///     match rejected.error {
///         DlpackImportError::NonCompactLayout { .. } => Some(rejected.tensor),
///         _ => None,
///     }
/// }
/// # let _ = to_copy;
/// ```
#[derive(Debug, thiserror::Error)]
#[error("DLPack import rejected: {error}")]
pub struct ImportRejected {
    /// Why the import was refused.
    #[source]
    pub error: DlpackImportError,
    /// The caller's descriptor.
    pub tensor: DlpackTensor,
}

/// One owned DLPack descriptor. Dropping it calls the producer's deleter.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::*;
///
/// unsafe extern "C" fn delete(raw: *mut DLManagedTensorVersioned) {
///     // SAFETY: the descriptor below was leaked from a `Box`, and is deleted once.
///     drop(unsafe { Box::from_raw(raw) });
/// }
/// // An empty tensor needs no device memory.
/// let mut shape = [0_i64];
/// let raw = Box::into_raw(Box::new(DLManagedTensorVersioned {
///     version: DLPackVersion { major: DLPACK_MAJOR_VERSION, minor: DLPACK_MINOR_VERSION },
///     manager_ctx: std::ptr::null_mut(),
///     deleter: Some(delete),
///     flags: DLPACK_FLAG_BITMASK_READ_ONLY,
///     dl_tensor: DLTensor {
///         data: std::ptr::null_mut(),
///         device: DLDevice { device_type: K_DL_CUDA, device_id: 0 },
///         ndim: 1,
///         dtype: DLDataType { code: K_DL_FLOAT, bits: 32, lanes: 1 },
///         shape: shape.as_mut_ptr(),
///         strides: std::ptr::null_mut(),
///         byte_offset: 0,
///     },
/// }));
/// // SAFETY: `raw` is a valid, uniquely owned descriptor and `shape` outlives it.
/// let tensor = unsafe { DlpackTensor::from_raw(raw) }?;
/// drop(tensor); // calls `delete`
/// # Ok::<(), DlpackImportError>(())
/// ```
pub struct DlpackTensor {
    raw: NonNull<DLManagedTensorVersioned>,
}

// SAFETY: `from_raw` requires a descriptor whose ownership may move between threads and whose
// deleter may be called from any host thread.
unsafe impl Send for DlpackTensor {}

impl DlpackTensor {
    /// Take ownership of a producer's descriptor.
    ///
    /// # Safety
    ///
    /// `raw` is null, or points to a valid `DLManagedTensorVersioned` that the caller owns and
    /// gives up. For a descriptor of major version 1:
    ///
    /// - `shape`, and `strides` unless null, point to `ndim` readable values;
    /// - the described span is device memory that stays valid until the deleter is called;
    /// - every element is initialized by writes ordered before the [`ReadyOn`] the descriptor is
    ///   imported with. For [`ReadyOn::synchronized`] those writes have already completed;
    /// - nothing writes the span until the deleter is called or
    ///   [`ForeignLease::outstanding`] is zero.
    ///
    /// The deleter, for a descriptor of any version:
    ///
    /// - may be called from any host thread;
    /// - does not call back into tenferro. It runs while the runtime's submission lock is held,
    ///   so such a call would deadlock. A garbage-collected producer only queues a notification
    ///   there, and drops its root later on a thread of its own.
    ///
    /// # Errors
    ///
    /// [`DlpackImportError::NullManagedTensor`] when `raw` is null.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::dlpack::DlpackTensor;
    ///
    /// // SAFETY: a null descriptor is refused without being read.
    /// assert!(unsafe { DlpackTensor::from_raw(std::ptr::null_mut()) }.is_err());
    /// ```
    pub unsafe fn from_raw(raw: *mut DLManagedTensorVersioned) -> Result<Self, DlpackImportError> {
        NonNull::new(raw)
            .map(|raw| Self { raw })
            .ok_or(DlpackImportError::NullManagedTensor)
    }

    /// Give the descriptor back; the caller becomes responsible for calling its deleter.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::dlpack::{DLManagedTensorVersioned, DlpackTensor};
    ///
    /// fn hand_back(tensor: DlpackTensor) -> *mut DLManagedTensorVersioned {
    ///     tensor.into_raw()
    /// }
    /// # let _ = hand_back;
    /// ```
    #[must_use = "the descriptor leaks unless its deleter is called"]
    pub fn into_raw(self) -> *mut DLManagedTensorVersioned {
        std::mem::ManuallyDrop::new(self).raw.as_ptr()
    }

    /// Validate the descriptor for an engine on `device`, without touching the device.
    fn describe(&self, device: usize) -> Result<Description, DlpackImportError> {
        let raw = self.raw.as_ptr();
        // SAFETY: `from_raw` requires a valid descriptor. Only the version is read before the
        // major version is known, because the tensor's layout depends on it.
        let version = unsafe { std::ptr::addr_of!((*raw).version).read() };
        if version.major != DLPACK_MAJOR_VERSION {
            return Err(DlpackImportError::UnsupportedVersion {
                major: version.major,
                minor: version.minor,
            });
        }
        // SAFETY: a descriptor of major version 1 has exactly this layout.
        let managed = unsafe { &*raw };
        let known = DLPACK_FLAG_BITMASK_READ_ONLY | DLPACK_FLAG_BITMASK_IS_COPIED;
        if managed.flags & !known != 0 {
            return Err(DlpackImportError::UnsupportedFlags {
                flags: managed.flags,
            });
        }
        if managed.deleter.is_none() {
            return Err(DlpackImportError::MissingDeleter);
        }
        let tensor = &managed.dl_tensor;
        if tensor.device.device_type != K_DL_CUDA {
            return Err(DlpackImportError::UnsupportedDevice {
                device_type: tensor.device.device_type,
                device_id: tensor.device.device_id,
            });
        }
        if usize::try_from(tensor.device.device_id) != Ok(device) {
            return Err(DlpackImportError::DeviceMismatch {
                expected: device,
                found: tensor.device.device_id,
            });
        }
        let (dtype, element) = dtype_of(tensor.dtype)?;
        let rank = usize::try_from(tensor.ndim).map_err(|_| DlpackImportError::InvalidShape {
            reason: "ndim is negative",
        })?;
        if rank > 0 && tensor.shape.is_null() {
            return Err(DlpackImportError::InvalidShape {
                reason: "shape is null",
            });
        }
        // SAFETY: `from_raw` requires `ndim` readable values behind both pointers.
        let (extents, strides) = unsafe {
            (
                axis_values(tensor.shape, rank).unwrap_or(&[]),
                axis_values(tensor.strides, rank),
            )
        };
        let shape = extents
            .iter()
            .map(|&extent| usize::try_from(extent))
            .collect::<Result<Vec<usize>, _>>()
            .map_err(|_| DlpackImportError::InvalidShape {
                reason: "an extent is negative",
            })?;
        // The tensor constructor derives the same strides, so a shape accepted here cannot be
        // refused after the descriptor has been consumed.
        let compact = tenferro_tensor::col_major_strides(&shape).map_err(|_| {
            DlpackImportError::InvalidShape {
                reason: "the strides overflow",
            }
        })?;
        let empty = shape.contains(&0);
        let layout_ok = empty
            || match strides {
                // Null strides are row-major, which is column-major only for a vector.
                None => shape.iter().filter(|&&extent| extent > 1).count() <= 1,
                Some(strides) => shape.iter().zip(strides).zip(&compact).all(
                    |((&extent, &stride), &expected)| {
                        extent <= 1 || i64::try_from(expected) == Ok(stride)
                    },
                ),
            };
        if !layout_ok {
            return Err(DlpackImportError::NonCompactLayout {
                strides: strides.map(<[i64]>::to_vec).unwrap_or_default(),
            });
        }
        let bytes = shape
            .iter()
            .try_fold(element, |bytes, &extent| bytes.checked_mul(extent))
            .filter(|&bytes| isize::try_from(bytes).is_ok());
        let bytes = match bytes {
            _ if empty => 0,
            Some(bytes) => bytes,
            None => {
                return Err(DlpackImportError::InvalidShape {
                    reason: "the byte length overflows",
                })
            }
        };
        if bytes > 0 && tensor.byte_offset != 0 {
            return Err(DlpackImportError::NonZeroByteOffset {
                byte_offset: tensor.byte_offset,
            });
        }
        Ok(Description {
            dtype,
            shape,
            bytes,
            address: tensor.data as usize as u64,
        })
    }
}

impl std::fmt::Debug for DlpackTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DlpackTensor").finish_non_exhaustive()
    }
}

impl Drop for DlpackTensor {
    fn drop(&mut self) {
        let raw = self.raw.as_ptr();
        // SAFETY: the descriptor is owned and still alive; `deleter` sits before the
        // version-dependent part, so it is readable whatever the major version.
        if let Some(deleter) = unsafe { std::ptr::addr_of!((*raw).deleter).read() } {
            // SAFETY: the deleter is called once, with the descriptor it belongs to.
            unsafe { deleter(raw) };
        }
    }
}

/// The `rank` values behind `values`, or `None` for a null pointer.
///
/// # Safety
///
/// A non-null `values` points to `rank` readable values that outlive the returned slice.
unsafe fn axis_values<'a>(values: *const i64, rank: usize) -> Option<&'a [i64]> {
    if values.is_null() {
        return None;
    }
    // SAFETY: forwarded to the caller's contract.
    Some(unsafe { std::slice::from_raw_parts(values, rank) })
}

/// What a validated descriptor describes.
#[derive(Debug, PartialEq, Eq)]
struct Description {
    dtype: DType,
    shape: Vec<usize>,
    bytes: usize,
    address: u64,
}

/// The tensor dtype and element size of a DLPack element type.
///
/// `bool` is left out: a device byte other than 0 or 1 would become an invalid `bool` on
/// download.
fn dtype_of(dtype: DLDataType) -> Result<(DType, usize), DlpackImportError> {
    let found = match (dtype.code, dtype.bits) {
        (K_DL_FLOAT, 32) => DType::F32,
        (K_DL_FLOAT, 64) => DType::F64,
        (K_DL_COMPLEX, 64) => DType::C32,
        (K_DL_COMPLEX, 128) => DType::C64,
        (K_DL_INT, 32) => DType::I32,
        (K_DL_INT, 64) => DType::I64,
        _ => return Err(unsupported_dtype(dtype)),
    };
    if dtype.lanes != 1 {
        return Err(unsupported_dtype(dtype));
    }
    Ok((found, usize::from(dtype.bits) / 8))
}

fn unsupported_dtype(dtype: DLDataType) -> DlpackImportError {
    DlpackImportError::UnsupportedDType {
        code: dtype.code,
        bits: dtype.bits,
        lanes: dtype.lanes,
    }
}

/// The runtime-side owner of an imported allocation: releasing it calls the deleter.
struct DlpackOwner(DlpackTensor);

impl t4a_cuda_runtime::ForeignOwner for DlpackOwner {
    fn release(self: Box<Self>) {
        drop(self.0);
    }
}

/// Tells a producer when tenferro has finished with one imported allocation.
///
/// tenferro cannot see a write made outside it, so a producer that wants to update the memory in
/// place first drops every tenferro value built from the import, retires the runs the engine
/// still tracks with [`ExecutionEngine::synchronize`](tenferro_runtime::ExecutionEngine), then
/// calls [`CudaRuntime::synchronize`](super::CudaRuntime::synchronize), and checks that
/// [`ForeignLease::outstanding`] is zero. The lease itself does not keep the memory borrowed.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::dlpack::ForeignLease;
///
/// fn may_update_in_place(lease: &ForeignLease) -> bool {
///     lease.outstanding() == 0
/// }
/// # let _ = may_update_in_place;
/// ```
#[derive(Clone)]
pub struct ForeignLease {
    allocation: Arc<t4a_cuda_runtime::ForeignAllocation>,
}

impl ForeignLease {
    /// Imports of the same allocation, in this runtime, that are still in use.
    ///
    /// Overlapping imports share one count, so it is zero only when none of them is held by a
    /// tensor, a view, an eager leaf, a saved residual or queued device work, and each one's
    /// deleter has returned. Imports into another runtime are counted there. The count only falls
    /// when the runtime is entered, for example by
    /// [`CudaRuntime::synchronize`](super::CudaRuntime::synchronize). It stays above zero if a
    /// device failure makes completion impossible to prove.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::dlpack::ForeignLease;
    ///
    /// fn in_use(lease: &ForeignLease) -> bool {
    ///     lease.outstanding() > 0
    /// }
    /// # let _ = in_use;
    /// ```
    pub fn outstanding(&self) -> usize {
        self.allocation.outstanding()
    }

    /// Whether this import's own deleter has returned.
    ///
    /// An overlapping import may still be in use; [`ForeignLease::outstanding`] is the check to
    /// make before writing the memory.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::dlpack::ForeignLease;
    ///
    /// fn deleter_has_run(lease: &ForeignLease) -> bool {
    ///     lease.released()
    /// }
    /// # let _ = deleter_has_run;
    /// ```
    pub fn released(&self) -> bool {
        self.allocation.released()
    }
}

impl std::fmt::Debug for ForeignLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForeignLease")
            .field("outstanding", &self.outstanding())
            .field("released", &self.released())
            .finish()
    }
}

/// Allocation identities of the live foreign allocations of one runtime, by reported base.
///
/// Overlapping imports must report one [`AllocationId`], or the alias checks would treat them as
/// distinct memory. The runtime already gives them one shared borrow record `R` and starts a new
/// one once the allocation has been released, so an entry is valid exactly while its record is
/// the import's record: a base address the producer's allocator reuses gets a fresh identity.
#[derive(Debug)]
pub(crate) struct ForeignIdentities<R> {
    entries: HashMap<u64, (AllocationId, Weak<R>)>,
    /// Entry count at which dead records are swept, so a sweep is amortized over the inserts.
    sweep_at: usize,
}

const MIN_IDENTITY_SWEEP: usize = 64;

impl<R> Default for ForeignIdentities<R> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            sweep_at: MIN_IDENTITY_SWEEP,
        }
    }
}

impl<R> ForeignIdentities<R> {
    /// The identity of the allocation at `base` that `record` tracks.
    fn identity(
        &mut self,
        base: u64,
        record: &Arc<R>,
        fresh: impl FnOnce() -> AllocationId,
    ) -> AllocationId {
        if let Some((id, known)) = self.entries.get(&base) {
            // A `Weak` keeps the record's address reserved, so equal pointers are one record.
            if std::ptr::eq(known.as_ptr(), Arc::as_ptr(record)) {
                return *id;
            }
        }
        if self.entries.len() >= self.sweep_at {
            self.entries
                .retain(|_, (_, record)| record.strong_count() > 0);
            self.sweep_at = (2 * self.entries.len()).max(MIN_IDENTITY_SWEEP);
        }
        let id = fresh();
        self.entries.insert(base, (id, Arc::downgrade(record)));
        id
    }
}

impl CudaEngine {
    /// Import a CUDA allocation described by DLPack as a tensor of this engine, without a copy.
    ///
    /// The tensor reads the producer's memory in place and belongs to this engine's allocation
    /// domain, so it is an operand of every CUDA operation and an eager AD leaf like any other
    /// device tensor. It is read-only: writing to it fails with
    /// [`Error::ReadOnlyStorage`](crate::Error::ReadOnlyStorage). The producer's deleter runs
    /// once, inside a later call into this engine's runtime, after the last tenferro value is
    /// gone and its device reads have completed.
    ///
    /// `ready` orders the producer's writes before tenferro's reads. The descriptor must name
    /// this engine's device, hold `f32`, `f64`, `Complex32`, `Complex64`, `i32` or `i64`
    /// elements, and be compact column-major with a zero `byte_offset`.
    ///
    /// # Errors
    ///
    /// [`ImportRejected`] with the reason and the unconsumed descriptor. The reason is
    /// [`DlpackImportError::UnsupportedVersion`], [`DlpackImportError::UnsupportedFlags`],
    /// [`DlpackImportError::MissingDeleter`], [`DlpackImportError::UnsupportedDevice`],
    /// [`DlpackImportError::DeviceMismatch`], [`DlpackImportError::UnsupportedDType`],
    /// [`DlpackImportError::InvalidShape`], [`DlpackImportError::NonCompactLayout`] or
    /// [`DlpackImportError::NonZeroByteOffset`] for the descriptor itself, and
    /// [`DlpackImportError::Runtime`] when the CUDA runtime refuses the pointer, its context or
    /// `ready`, or already tracks its maximum of live imports. An unsupported descriptor is never
    /// copied or converted.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::dlpack::{DlpackTensor, ForeignLease, ImportRejected, ReadyOn};
    /// use tenferro_gpu::cuda::CudaEngine;
    /// use tenferro_tensor::Tensor;
    ///
    /// fn import(
    ///     engine: &mut CudaEngine,
    ///     tensor: DlpackTensor,
    /// ) -> Result<(Tensor, ForeignLease), ImportRejected> {
    ///     // The producer synchronized its stream before handing the descriptor over.
    ///     engine.import_dlpack(tensor, ReadyOn::synchronized())
    /// }
    /// # let _ = import;
    /// ```
    pub fn import_dlpack(
        &mut self,
        tensor: DlpackTensor,
        ready: ReadyOn,
    ) -> Result<(Tensor, ForeignLease), ImportRejected> {
        let description = match tensor.describe(self.runtime().device_ordinal()) {
            Ok(description) => description,
            Err(error) => return Err(ImportRejected { error, tensor }),
        };
        match description.dtype {
            DType::F32 => self.import_erased::<f32>(tensor, description, ready),
            DType::F64 => self.import_erased::<f64>(tensor, description, ready),
            DType::C32 => self.import_erased::<Complex32>(tensor, description, ready),
            DType::C64 => self.import_erased::<Complex64>(tensor, description, ready),
            DType::I32 => self.import_erased::<i32>(tensor, description, ready),
            DType::I64 => self.import_erased::<i64>(tensor, description, ready),
            DType::Bool | DType::External(_) => {
                unreachable!("`dtype_of` maps DLPack types to the six dtypes above only")
            }
        }
    }

    /// [`CudaEngine::import_dlpack`] for a caller that knows the element type.
    ///
    /// # Errors
    ///
    /// As [`CudaEngine::import_dlpack`], and [`DlpackImportError::TypedMismatch`] when the
    /// descriptor holds another element type than `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::dlpack::{DlpackTensor, ForeignLease, ImportRejected, ReadyOn};
    /// use tenferro_gpu::cuda::CudaEngine;
    /// use tenferro_tensor::TypedTensor;
    ///
    /// fn import(
    ///     engine: &mut CudaEngine,
    ///     tensor: DlpackTensor,
    /// ) -> Result<(TypedTensor<f32>, ForeignLease), ImportRejected> {
    ///     engine.import_dlpack_typed::<f32>(tensor, ReadyOn::synchronized())
    /// }
    /// # let _ = import;
    /// ```
    pub fn import_dlpack_typed<T: TensorScalar + Send + Sync + 'static>(
        &mut self,
        tensor: DlpackTensor,
        ready: ReadyOn,
    ) -> Result<(TypedTensor<T>, ForeignLease), ImportRejected> {
        let described = tensor
            .describe(self.runtime().device_ordinal())
            .and_then(|description| {
                if description.dtype == T::dtype() {
                    Ok(description)
                } else {
                    Err(DlpackImportError::TypedMismatch {
                        expected: T::dtype(),
                        found: description.dtype,
                    })
                }
            });
        match described {
            Ok(description) => self.import_described(tensor, description, ready),
            Err(error) => Err(ImportRejected { error, tensor }),
        }
    }

    fn import_erased<T: TensorScalar + Send + Sync + 'static>(
        &mut self,
        tensor: DlpackTensor,
        description: Description,
        ready: ReadyOn,
    ) -> Result<(Tensor, ForeignLease), ImportRejected> {
        self.import_described::<T>(tensor, description, ready)
            .map(|(tensor, lease)| (Tensor::from_typed(tensor), lease))
    }

    /// Import a descriptor that `describe` accepted and whose element type is `T`.
    fn import_described<T: TensorScalar + Send + Sync + 'static>(
        &mut self,
        tensor: DlpackTensor,
        description: Description,
        ready: ReadyOn,
    ) -> Result<(TypedTensor<T>, ForeignLease), ImportRejected> {
        let runtime = self.runtime();
        let imported = {
            let guard = runtime.submit();
            // SAFETY: `DlpackTensor::from_raw` requires the described span to stay valid and
            // unwritten until the deleter is called, and to be initialized by writes ordered
            // before `ready`; `DlpackOwner` calls that deleter from `release` only. tenferro
            // itself never writes the span: `CudaStorage::is_read_only` refuses it.
            unsafe {
                guard.import_foreign(
                    description.address,
                    description.bytes,
                    std::mem::size_of::<T>().max(MIN_ALIGNMENT),
                    ready,
                    DlpackOwner(tensor),
                )
            }
        };
        let (buffer, allocation) = match imported {
            Ok(imported) => imported,
            Err(rejected) => {
                return Err(ImportRejected {
                    error: rejected.error.into(),
                    tensor: rejected.owner.0,
                })
            }
        };
        let storage = super::storage::foreign_storage(runtime, buffer, &allocation);
        let Ok(typed) = TypedTensor::from_buffer_col_major(
            description.shape,
            StorageBuffer::Backend(Box::new(storage)),
            super::transfer::placement(runtime),
        ) else {
            unreachable!("`describe` accepted this shape for a buffer of exactly its byte length")
        };
        Ok((typed, ForeignLease { allocation }))
    }
}

/// The identity of an imported allocation, shared by its overlapping imports.
pub(crate) fn foreign_identity(
    identities: &mut ForeignIdentities<t4a_cuda_runtime::ForeignBorrowRecord>,
    allocation: &t4a_cuda_runtime::ForeignAllocation,
    fresh: impl FnOnce() -> AllocationId,
) -> AllocationId {
    if allocation.range_bytes() == 0 {
        // An empty import has no address to share.
        return fresh();
    }
    identities.identity(allocation.base(), allocation.borrow_record(), fresh)
}

#[cfg(test)]
mod tests;
