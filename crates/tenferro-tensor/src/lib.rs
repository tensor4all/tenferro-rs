//! Core tensor types, views, backend traits, and backend-independent contracts.
//!
//! # Owned Tensors And Views
//!
//! [`TypedTensor<T>`](TypedTensor) and the dtype-erased [`Tensor`] enum are
//! owned tensor values. They are the right representation when a result is
//! materialized as compact column-major storage.
//!
//! [`TypedTensorView`] is a borrowed typed view over an existing tensor buffer.
//! It carries logical shape, arbitrary strides, and an offset, so metadata-only
//! layout changes such as transposes, slices, and broadcasts can be represented
//! without copying. Backend-aware code materializes and copies views through
//! [`TensorViewCanonicalization`], preserving placement and backend execution
//! policy.
//!
//! [`TensorRead`] is the dtype-erased borrowed input type used by eager kernels
//! and backend dispatch. It can borrow either an owned [`Tensor`] or a
//! [`TensorView`] with arbitrary strides. Prefer `TensorRead` for read-only
//! operation inputs so callers are not forced to materialize layout-only views.
//!
//! [`TensorValue`] is the owned lazy-value form. Use it when an API must store
//! a view result beyond the lifetime of a borrowed input, then expose a
//! short-lived `TensorRead` at kernel-dispatch time.
//!
//! Use [`Tensor::as_slice`] or [`TypedTensorView::as_slice`] only when compact
//! contiguous storage is part of the API contract. Use shape/stride-aware kernel
//! paths or `TensorRead` otherwise.
//!
//! # Examples
//!
//! ```rust
//! use tenferro_tensor::{Tensor, TypedTensor};
//!
//! let a = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap());
//! assert_eq!(a.shape(), &[2]);
//! ```

/// Backend-independent rank/layout, dtype and scalar metadata re-exported from
/// `tenferro-tensor-core`. It holds metadata only: every tensor type, including
/// the default scalar set, is exported from this crate's root.
pub mod core {
    pub use tenferro_tensor_core::{
        col_major_strides, DType, DynRank, ErrorKind, IntoShapeVec, Rank, Result, ShapeMismatch,
        ShapeVec, SliceSpec, StrideVec, TensorLayout, TensorRank, TensorScalar, ValidationError,
        ValidationKind,
    };
}

// Re-exported so the exported dispatch macros can name them with `$crate` paths.
pub use num_complex::Complex;

/// The 32-bit complex scalar the exported dispatch macros name.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::Complex32;
///
/// assert_eq!(Complex32::new(1.0, 2.0).im, 2.0);
/// ```
pub type Complex32 = Complex<f32>;

/// The 64-bit complex scalar the exported dispatch macros name.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::Complex64;
///
/// assert_eq!(Complex64::new(1.0, 2.0).re, 1.0);
/// ```
pub type Complex64 = Complex<f64>;

pub use tenferro_tensor_core::{
    normalize_axes, normalize_axis, AxisVec, ErrorKind, IntoRankShape, IntoShapeVec, ShapeMismatch,
    ShapeVec, SliceSpec, StrideVec, ValidationError, ValidationKind, INLINE_RANK,
};

mod default_scalars;
mod dest;
mod memory;
mod scalar_set;
mod view;

pub mod backend;
pub mod cache;
pub mod capability;
pub mod config;
pub mod dispatch;
pub mod error;
pub mod fusible;
mod native_engine;
pub mod prelude;
pub mod types;
pub mod validate;

pub use backend::{
    default_binary_scalar_read, default_fill_scalar, default_select_scalar_read, scalar_splat,
    ActivationOp, ContractionScalar, DotGeneralAccumulation, ElementwiseReadOp, Engine,
    ScalarBinaryOp, ScalarOperandSide, SessionCachedDot, TensorAnalytic, TensorBackendOps,
    TensorBuffer, TensorDeviceTransfer, TensorDot, TensorElementwise, TensorFusion, TensorIndexing,
    TensorRandom, TensorReduction, TensorStructural, TensorViewCanonicalization,
};
pub use cache::{CacheStats, RuntimeCacheControl};
pub use capability::{
    capability_entry, capability_output_dtype, BackendId, CapabilityAxis, CapabilityQuery,
    OperationCapability, SupportLevel, TensorBackendCapability,
};
pub use config::{
    degenerate_dot_kind, CompareDir, DegenerateDotKind, DotGeneralConfig, GatherConfig, PadConfig,
    ScatterConfig, SliceConfig,
};
pub use dest::{Conj, Dest, DestMode, DotGeneralOptions};
pub use error::{BoxError, Error, ReinterpretError, Result};
pub use native_engine::NativeSessionRef;
pub use scalar_set::ScalarSet;
pub use types::erased_host::ErasedHostTensor;
pub use view::{AsView, Erased, Repr, Typed};

pub use default_scalars::{DefaultScalars, DefaultScalarsRef, DefaultScalarsView};

pub use memory::{
    AllocationDomainId, AllocationId, BackendStorage, BackendStorageHandle, CpuDomainId,
    DeviceAccessError, DeviceAccessRequest, DeviceId, DeviceKind, GpuBackendKind, HostAccessError,
    HostBuffer, HostReadGuard, HostWriteGuard, MemoryKind, Placement, PreparedDeviceAccess,
    StorageBuffer,
};
pub use types::{
    col_major_strides, reshape_layout, shape_vec, slice_layout, stride_vec, tensor_layout,
    ColMajorView, ColMajorViewMut, DType, DynRank, Dynamic, Gpu, Host, Rank, Representation,
    SharedTensorAllocationDomain, StridedSliceSpec, Tensor, TensorLayout, TensorRank, TensorRead,
    TensorScalar, TensorStorageRef, TensorStorageRefMut, TensorValue, TensorView, TensorViewMut,
    TensorWrite, TypedTensor, TypedTensorView, TypedTensorViewMut, TypedTensorViewMutSplit,
    TypedTensorWrite,
};

mod storage;

#[doc(hidden)]
pub use storage::{
    AccessError, AllocationKey, BackendAllocation, ProviderCapabilities, ProviderKind,
    ProviderReadMapping, ProviderWriteMapping, RootBoundSpan, RootResourceExtent, RootResourceId,
    SpanValidationError,
};
pub use storage::{AllocationGroup, DescriptorSlot, GroupError};

#[cfg(test)]
pub(crate) mod tests;
