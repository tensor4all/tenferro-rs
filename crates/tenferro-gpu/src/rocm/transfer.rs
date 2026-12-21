//! Explicit host transfers on a ROCm runtime.
//!
//! Every entry point runs on the runtime's own stream under its submission lock and is
//! blocking: the runtime has no pending/pinned route yet (design doc Q8), and nothing
//! else in tenferro transfers implicitly.

use tenferro_tensor::{
    Complex32, Complex64, DType, DeviceId, DeviceKind, GpuBackendKind, MemoryKind, Placement,
    StorageBuffer, Tensor, TensorScalar, TypedTensor,
};

use super::runtime::RocmRuntime;
use super::storage::{fresh_storage, RocmStorage};

/// The typed tensor behind `tensor`, or a typed refusal.
fn typed<T: TensorScalar>(tensor: &Tensor) -> crate::Result<&TypedTensor<T>> {
    tensor
        .as_typed::<T>()
        .ok_or_else(|| crate::Error::runtime_state("rocm transfer", "expected a preset scalar"))
}

/// The placement of a tensor resident in `runtime`.
pub(crate) fn placement(runtime: &RocmRuntime) -> Placement {
    Placement {
        memory_kind: MemoryKind::Device,
        device: Some(DeviceId {
            kind: DeviceKind::Gpu(GpuBackendKind::Rocm),
            ordinal: runtime.device_ordinal(),
        }),
        cpu_affinity: None,
    }
}

/// One uploaded device allocation per dtype, wrapped as a tensor.
fn upload_typed<T: TensorScalar + Send + Sync + 'static>(
    runtime: &RocmRuntime,
    typed: &TypedTensor<T>,
) -> crate::Result<TypedTensor<T>> {
    let host = typed.host_data()?;
    let bytes: &[u8] = unsafe {
        // SAFETY: a `TensorScalar` payload is plain data with no padding-sensitive
        // invariant, and the slice borrows `host` for the call.
        std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), std::mem::size_of_val(host))
    };
    let buffer = runtime.upload_bytes(bytes)?;
    let storage = fresh_storage(runtime, buffer);
    TypedTensor::from_buffer_col_major(
        typed.shape().to_vec(),
        StorageBuffer::Backend(Box::new(storage)),
        placement(runtime),
    )
}

/// Upload a host tensor into a fresh device allocation of `runtime`.
///
/// The upload returns once the copy has completed, yielding a compact ROCm-resident
/// tensor. No implicit transfer happens anywhere else in tenferro: callers upload host
/// inputs explicitly before invoking ROCm operations.
///
/// # Errors
///
/// [`crate::Error::runtime_state`] when `tensor` is not host-resident or its preset
/// scalar payload cannot be accessed, a runtime-state or out-of-memory error when the
/// HIP allocation or copy fails, and [`crate::Error::unsupported`] for
/// [`DType::External`].
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_gpu::rocm::{rocm_available, upload_tensor, RocmDeviceId, RocmRuntime};
/// use tenferro_tensor::Tensor;
///
/// if rocm_available() {
///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
///     let host = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
///     let device = upload_tensor(&runtime, &host)?;
///     assert_eq!(device.placement().memory_kind, tenferro_tensor::MemoryKind::Device);
/// }
/// # Ok(())
/// # }
/// ```
pub fn upload_tensor(runtime: &RocmRuntime, tensor: &Tensor) -> crate::Result<Tensor> {
    match tensor.dtype() {
        DType::F64 => Ok(Tensor::from_typed(upload_typed(
            runtime,
            typed::<f64>(tensor)?,
        )?)),
        DType::F32 => Ok(Tensor::from_typed(upload_typed(
            runtime,
            typed::<f32>(tensor)?,
        )?)),
        DType::I32 => Ok(Tensor::from_typed(upload_typed(
            runtime,
            typed::<i32>(tensor)?,
        )?)),
        DType::I64 => Ok(Tensor::from_typed(upload_typed(
            runtime,
            typed::<i64>(tensor)?,
        )?)),
        DType::C32 => Ok(Tensor::from_typed(upload_typed(
            runtime,
            typed::<Complex32>(tensor)?,
        )?)),
        DType::C64 => Ok(Tensor::from_typed(upload_typed(
            runtime,
            typed::<Complex64>(tensor)?,
        )?)),
        DType::Bool => Ok(Tensor::from_typed(upload_typed(
            runtime,
            typed::<bool>(tensor)?,
        )?)),
        DType::External(_) => Err(crate::Error::unsupported(
            "rocm transfer",
            format!("the transfer route does not serve {:?}", tensor.dtype()),
        )),
    }
}

/// Download a ROCm-resident tensor of `runtime` into host storage.
///
/// The copy waits for completion before the newly allocated host tensor is returned.
///
/// # Errors
///
/// [`crate::Error::runtime_state`] when `tensor` is not a ROCm allocation owned by
/// `runtime`, a runtime-state error when the copy or synchronisation fails,
/// [`crate::Error::backend_source`] when host allocation fails, and
/// [`crate::Error::unsupported`] for [`DType::External`].
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_gpu::rocm::{
///     download_tensor, rocm_available, upload_tensor, RocmDeviceId, RocmRuntime,
/// };
/// use tenferro_tensor::Tensor;
///
/// if rocm_available() {
///     let runtime = RocmRuntime::new(RocmDeviceId::from_ordinal(0))?;
///     let host = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0])?;
///     let device = upload_tensor(&runtime, &host)?;
///     let back = download_tensor(&runtime, &device)?;
///     assert_eq!(back.as_slice::<f64>()?, &[3.0, 4.0]);
/// }
/// # Ok(())
/// # }
/// ```
pub fn download_tensor(runtime: &RocmRuntime, tensor: &Tensor) -> crate::Result<Tensor> {
    fn take<T: TensorScalar + Send + Sync + 'static>(
        runtime: &RocmRuntime,
        tensor: &Tensor,
    ) -> crate::Result<TypedTensor<T>> {
        let typed = typed::<T>(tensor)?;
        let storage = match typed.buffer() {
            StorageBuffer::Host(_) => {
                return Err(crate::Error::runtime_state(
                    "rocm download",
                    "expected a ROCm allocation",
                ))
            }
            StorageBuffer::Backend(buffer) => buffer
                .as_ref()
                .as_any()
                .downcast_ref::<RocmStorage>()
                .ok_or_else(|| {
                    crate::Error::runtime_state(
                        "rocm download",
                        "expected a ROCm allocation of this backend",
                    )
                })?,
        };
        if storage.domain() != runtime.allocation_domain_id() {
            return Err(crate::Error::runtime_state(
                "rocm download",
                "expected a ROCm allocation of this runtime",
            ));
        }
        let bytes = runtime.download_bytes(storage.allocation())?;
        let element_bytes = std::mem::size_of::<T>().max(1);
        let elements = bytes.len() / element_bytes;
        let mut values: Vec<T> = Vec::new();
        values
            .try_reserve_exact(elements)
            .map_err(|error| crate::Error::backend_source("rocm download", error))?;
        values.extend(bytes.chunks_exact(element_bytes).map(|word| {
            // SAFETY: the chunk has exactly the element size and `T` is plain data.
            unsafe { std::ptr::read_unaligned(word.as_ptr().cast::<T>()) }
        }));
        TypedTensor::from_buffer_col_major(
            typed.shape().to_vec(),
            StorageBuffer::Host(values.into()),
            Placement::default(),
        )
    }
    match tensor.dtype() {
        DType::F64 => Ok(Tensor::from_typed(take::<f64>(runtime, tensor)?)),
        DType::F32 => Ok(Tensor::from_typed(take::<f32>(runtime, tensor)?)),
        DType::I32 => Ok(Tensor::from_typed(take::<i32>(runtime, tensor)?)),
        DType::I64 => Ok(Tensor::from_typed(take::<i64>(runtime, tensor)?)),
        DType::C32 => Ok(Tensor::from_typed(take::<Complex32>(runtime, tensor)?)),
        DType::C64 => Ok(Tensor::from_typed(take::<Complex64>(runtime, tensor)?)),
        DType::Bool => Ok(Tensor::from_typed(take::<bool>(runtime, tensor)?)),
        DType::External(_) => Err(crate::Error::unsupported(
            "rocm transfer",
            format!("the transfer route does not serve {:?}", tensor.dtype()),
        )),
    }
}
