//! Backend-neutral GPU seam: storage identity, the allocation a buffer carries, and the
//! failure vocabulary every GPU backend reports through.
//!
//! Nothing here names a CUDA (or any other vendor) type. A backend implements [`Backend`]
//! to name its own allocation handle; the shared layer stores and passes allocations as
//! [`Buffer<B>`] and never reads a vendor type. The seam exists so a second backend
//! (ROCm/HIP, then Metal) is added without touching the dispatch, transfer or publication
//! code.
//!
//! # Examples
//!
//! ```
//! use tenferro_gpu::gpu::{GpuError, SeamError};
//!
//! let error = GpuError::unsupported("gemm", "the vendor adapter is not installed");
//! assert_eq!(error.kind(), SeamError::Unsupported);
//! ```

use tenferro_tensor::{AllocationDomainId, AllocationId, BackendStorage};

/// A failure a GPU backend reports through the seam.
///
/// The provider-specific error types keep their own variants and ownership packages
/// (a rejected submission hands the submitted value back, for example); this type is
/// the seam's *cause* vocabulary only, and every backend maps into it one way.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[doc(hidden)]
pub enum GpuError {
    /// No device or runtime is available for the request.
    Unavailable {
        /// What was probed and why it failed.
        detail: String,
    },
    /// The operation is not served by this backend or this build.
    Unsupported {
        /// Operation name.
        op: &'static str,
        /// Why it is not served.
        detail: String,
    },
    /// A buffer or device belongs to another backend or allocation domain.
    ForeignDomain,
    /// The backend cannot admit the work within its pending budget.
    Backpressure {
        /// Bytes the admission needs.
        bytes: usize,
    },
    /// The backend allocator could not satisfy a request.
    OutOfMemory {
        /// Bytes the request asked for.
        bytes: usize,
        /// What the allocator reported.
        detail: String,
    },
    /// The runtime or engine has been closed.
    Closed,
    /// The transfer failed, with the route that failed.
    Transfer {
        /// Whether the failed route staged through host memory.
        staged: bool,
        /// What the backend reported.
        detail: String,
    },
    /// An earlier failure left the backend unusable.
    Broken {
        /// The original failure.
        detail: String,
    },
}

/// The category of a [`GpuError`], for callers that only branch on the class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum SeamError {
    /// No device or runtime.
    Unavailable,
    /// Not served by this backend or build.
    Unsupported,
    /// Another backend or domain.
    ForeignDomain,
    /// Out of pending budget.
    Backpressure,
    /// Out of device memory.
    OutOfMemory,
    /// Closed.
    Closed,
    /// A transfer failed.
    Transfer,
    /// Unusable after an earlier failure.
    Broken,
}

impl GpuError {
    /// The category of this failure.
    #[doc(hidden)]
    pub fn kind(&self) -> SeamError {
        match self {
            GpuError::Unavailable { .. } => SeamError::Unavailable,
            GpuError::Unsupported { .. } => SeamError::Unsupported,
            GpuError::ForeignDomain => SeamError::ForeignDomain,
            GpuError::Backpressure { .. } => SeamError::Backpressure,
            GpuError::OutOfMemory { .. } => SeamError::OutOfMemory,
            GpuError::Closed => SeamError::Closed,
            GpuError::Transfer { .. } => SeamError::Transfer,
            GpuError::Broken { .. } => SeamError::Broken,
        }
    }

    /// The cause of an unsupported operation.
    #[doc(hidden)]
    pub fn unsupported(op: &'static str, detail: impl Into<String>) -> GpuError {
        GpuError::Unsupported {
            op,
            detail: detail.into(),
        }
    }

    /// The cause of a transfer failure.
    #[doc(hidden)]
    pub fn transfer(staged: bool, detail: impl Into<String>) -> GpuError {
        GpuError::Transfer {
            staged,
            detail: detail.into(),
        }
    }
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::Unavailable { detail } => write!(f, "GPU backend unavailable: {detail}"),
            GpuError::Unsupported { op, detail } => write!(f, "{op} is not served: {detail}"),
            GpuError::ForeignDomain => f.write_str("the operand belongs to another GPU domain"),
            GpuError::Backpressure { bytes } => {
                write!(f, "the GPU pending budget cannot admit {bytes} bytes")
            }
            GpuError::OutOfMemory { bytes, detail } => {
                write!(f, "GPU out of memory requesting {bytes} bytes: {detail}")
            }
            GpuError::Closed => f.write_str("the GPU runtime has been closed"),
            GpuError::Transfer { staged, detail } => {
                let route = if *staged { "staged" } else { "direct" };
                write!(f, "{route} transfer failed: {detail}")
            }
            GpuError::Broken { detail } => {
                write!(
                    f,
                    "the GPU backend is unusable after an earlier failure: {detail}"
                )
            }
        }
    }
}

impl std::error::Error for GpuError {}

/// Identity of one storage allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub struct StorageIdentity {
    /// Shared-allocation domain of the runtime that owns the allocation.
    pub domain: AllocationDomainId,
    /// Stable identity of the allocation inside that domain.
    pub allocation: AllocationId,
    /// Device ordinal that owns the allocation.
    pub device: usize,
}

/// One GPU backend: the concrete types the seam carries without naming them.
///
/// The shared layer stores and passes allocations through [`Buffer`] and never reads a
/// backend type. A second backend supplies its own allocation handle here; the execution
/// vocabulary that lets it reuse the dispatch, transfer and publication code lands with
/// that vocabulary's first implementor rather than as an unused declaration.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::gpu::{Backend, Buffer, StorageIdentity};
/// use tenferro_tensor::AllocationDomainId;
///
/// struct ExampleBackend;
/// impl Backend for ExampleBackend {
///     type Allocation = u64;
/// }
///
/// let identity = StorageIdentity {
///     domain: AllocationDomainId::fresh(),
///     allocation: tenferro_tensor::AllocationId::from_backend_id(2),
///     device: 0,
/// };
/// let buffer = Buffer::<ExampleBackend>::new(identity, 64, 0xdead_beef);
/// assert_eq!(buffer.len(), 64);
/// assert_eq!(*buffer.allocation(), 0xdead_beef);
/// ```
pub trait Backend: Send + 'static {
    /// One device allocation. The [`Buffer`] that carries it owns it.
    type Allocation: Send + 'static;
    /// The storage family this backend reports, for example `"cuda"` or `"rocm"`.
    const FAMILY: &'static str = "gpu";
}

/// A backend allocation the seam carries by identity, owning the handle itself.
///
/// The handle is the backend's; the seam carries the identity every consumer needs
/// (domain, allocation, device), the byte length, and the allocation the adapter serves
/// vendor and kernel calls with. A constructor is the backend allocator's, so identity
/// and handle cannot disagree.
#[doc(hidden)]
pub struct Buffer<B: Backend> {
    identity: StorageIdentity,
    bytes: usize,
    allocation: B::Allocation,
}

impl<B: Backend> Buffer<B> {
    /// Build a seam buffer from a backend's identity, byte length and allocation.
    #[doc(hidden)]
    pub fn new(identity: StorageIdentity, bytes: usize, allocation: B::Allocation) -> Buffer<B> {
        Buffer {
            identity,
            bytes,
            allocation,
        }
    }

    /// The allocation's identity.
    #[doc(hidden)]
    pub fn identity(&self) -> StorageIdentity {
        self.identity
    }

    /// Allocation length in bytes.
    #[doc(hidden)]
    pub fn len(&self) -> usize {
        self.bytes
    }

    /// Whether the allocation is empty.
    #[doc(hidden)]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// The backend's own allocation handle.
    #[doc(hidden)]
    pub fn allocation(&self) -> &B::Allocation {
        &self.allocation
    }
}

impl<B: Backend> std::fmt::Debug for Buffer<B> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Buffer")
            .field("identity", &self.identity)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// One dtype dispatch for the upload route, shared by every backend.
///
/// The dtype table is the same for CUDA and ROCm: each arm unwraps the typed view and
/// hands it to the backend's `$route` function, and `External` is refused rather than
/// guessed. `$route` and `typed` resolve in the calling module.
macro_rules! upload_by_dtype {
    ($runtime:expr, $tensor:expr, $route:ident, $op:literal) => {{
        let runtime = $runtime;
        let tensor = $tensor;
        match tensor.dtype() {
            DType::F64 => Ok(Tensor::from_typed($route::<f64>(
                runtime,
                typed::<f64>(tensor)?,
            )?)),
            DType::F32 => Ok(Tensor::from_typed($route::<f32>(
                runtime,
                typed::<f32>(tensor)?,
            )?)),
            DType::I32 => Ok(Tensor::from_typed($route::<i32>(
                runtime,
                typed::<i32>(tensor)?,
            )?)),
            DType::I64 => Ok(Tensor::from_typed($route::<i64>(
                runtime,
                typed::<i64>(tensor)?,
            )?)),
            DType::C32 => Ok(Tensor::from_typed($route::<Complex32>(
                runtime,
                typed::<Complex32>(tensor)?,
            )?)),
            DType::C64 => Ok(Tensor::from_typed($route::<Complex64>(
                runtime,
                typed::<Complex64>(tensor)?,
            )?)),
            DType::Bool => Ok(Tensor::from_typed($route::<bool>(
                runtime,
                typed::<bool>(tensor)?,
            )?)),
            DType::External(_) => Err(crate::Error::unsupported(
                $op,
                format!("the transfer route does not serve {:?}", tensor.dtype()),
            )),
        }
    }};
}

pub(crate) use upload_by_dtype;

/// One backend allocation carried by the seam, generic over the backend.
///
/// A backend names its handle through [`Backend::Allocation`] and its family through
/// [`Backend::FAMILY`]; the identity, byte length and storage trait behavior are the
/// same for every vendor, so they live here once instead of in each vendor module.
#[doc(hidden)]
pub(crate) struct DeviceStorage<B: Backend> {
    pub(crate) buffer: Buffer<B>,
}

/// Next allocation identity, process-wide; every buffer of every runtime takes one.
static NEXT_ALLOCATION_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl<B: Backend> DeviceStorage<B> {
    /// Number of bytes in the allocation.
    pub(crate) fn bytes(&self) -> usize {
        self.buffer.len()
    }

    /// Device ordinal of the allocation.
    pub(crate) fn device_ordinal(&self) -> usize {
        self.buffer.identity().device
    }

    /// The runtime's allocation domain.
    pub(crate) fn domain(&self) -> AllocationDomainId {
        self.buffer.identity().domain
    }

    /// The runtime allocation handle, for a copy or a vendor call.
    pub(crate) fn allocation(&self) -> &B::Allocation {
        self.buffer.allocation()
    }

    /// Identity of the allocation, so two views can be told to share one.
    pub(crate) fn allocation_id(&self) -> AllocationId {
        self.buffer.identity().allocation
    }
}

/// A backend runtime whose allocations the seam can wrap: the identity comes from the
/// runtime, so a fresh allocation's handle and identity cannot disagree.
pub(crate) trait StorageRuntime {
    /// The backend this runtime belongs to.
    type Backend: Backend;
    /// The runtime's allocation domain.
    fn allocation_domain_id(&self) -> AllocationDomainId;
    /// The runtime's device ordinal.
    fn device_ordinal(&self) -> usize;
}

/// Build the storage of a fresh allocation of `runtime`.
pub(crate) fn fresh_storage<R: StorageRuntime>(
    runtime: &R,
    allocation: <R::Backend as Backend>::Allocation,
) -> DeviceStorage<R::Backend>
where
    <R::Backend as Backend>::Allocation: HasLen,
{
    let domain = runtime.allocation_domain_id();
    let device = runtime.device_ordinal();
    let bytes = allocation.len();
    fresh_storage_parts(domain, device, allocation, bytes)
}

/// The byte length of a backend allocation handle.
pub(crate) trait HasLen {
    /// Number of bytes the allocation holds.
    fn len(&self) -> usize;
}

fn fresh_storage_parts<B: Backend>(
    domain: AllocationDomainId,
    device: usize,
    allocation: B::Allocation,
    bytes: usize,
) -> DeviceStorage<B> {
    let id = NEXT_ALLOCATION_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DeviceStorage {
        buffer: Buffer::new(
            StorageIdentity {
                domain,
                allocation: AllocationId::from_backend_id(id),
                device,
            },
            bytes,
            allocation,
        ),
    }
}

impl<B: Backend> std::fmt::Debug for DeviceStorage<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceStorage")
            .field("family", &B::FAMILY)
            .field("bytes", &self.bytes())
            .field("device", &self.device_ordinal())
            .finish()
    }
}

impl<B: Backend, T: Send + Sync + 'static> BackendStorage<T> for DeviceStorage<B>
where
    B::Allocation: Sync,
{
    fn backend_family(&self) -> &'static str {
        B::FAMILY
    }

    fn len(&self) -> usize {
        self.bytes() / std::mem::size_of::<T>().max(1)
    }

    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain())
    }

    fn allocation_id(&self) -> Option<AllocationId> {
        Some(DeviceStorage::<B>::allocation_id(self))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// The typed view behind `tensor`, or the runtime-state refusal every transfer reports.
pub(crate) fn typed_scalar<'a, T: tenferro_tensor::TensorScalar>(
    op: &'static str,
    tensor: &'a tenferro_tensor::Tensor,
) -> crate::Result<&'a tenferro_tensor::TypedTensor<T>> {
    tensor
        .as_typed::<T>()
        .ok_or_else(|| crate::Error::runtime_state(op, "expected a preset scalar"))
}
