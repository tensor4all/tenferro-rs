//! Explicit host transfers on a CUDA runtime.
//!
//! Every entry point runs on the runtime's own stream under its submission lock: one
//! admission at a time, ordered with the engine that owns the runtime.

use std::sync::Arc;

use tenferro_tensor::{
    Complex32, Complex64, DType, DeviceId, DeviceKind, GpuBackendKind, MemoryKind, Placement,
    StorageBuffer, Tensor, TensorScalar, TypedTensor,
};

use super::runtime::CudaRuntime;
use super::storage::CudaStorage;

/// The typed tensor behind `tensor`, or a typed refusal.
fn typed<T: TensorScalar>(tensor: &Tensor) -> crate::Result<&TypedTensor<T>> {
    tensor
        .as_typed::<T>()
        .ok_or_else(|| crate::Error::runtime_state("cuda transfer", "expected a preset scalar"))
}

pub(crate) fn placement(runtime: &CudaRuntime) -> Placement {
    Placement {
        memory_kind: MemoryKind::Device,
        device: Some(DeviceId {
            kind: DeviceKind::Gpu(GpuBackendKind::Cuda),
            ordinal: runtime.device_ordinal(),
        }),
        cpu_affinity: None,
    }
}

/// One uploaded device allocation per dtype, wrapped as a tensor.
fn upload_typed<T: TensorScalar + Send + Sync + 'static>(
    runtime: &CudaRuntime,
    typed: &TypedTensor<T>,
) -> crate::Result<TypedTensor<T>> {
    let host = typed.host_data()?;
    let bytes: &[u8] = unsafe {
        // SAFETY: a `TensorScalar` payload is plain data with no padding-sensitive
        // invariant, and the slice borrows `host` for the call.
        std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), std::mem::size_of_val(host))
    };
    runtime.note_host_upload();
    let buffer = {
        let mut guard = runtime.submit();
        guard
            .upload(bytes)
            .map_err(|error| crate::cuda::error::runtime_source("cuda upload", error))?
    };
    let storage = super::storage::fresh_storage(runtime, buffer);
    TypedTensor::from_buffer_col_major(
        typed.shape().to_vec(),
        StorageBuffer::Backend(Box::new(storage)),
        placement(runtime),
    )
}

/// Upload a host tensor into a fresh device allocation of `runtime`.
///
/// The upload borrows `tensor` and runs on `runtime`'s stream under its
/// submission lock, returning a compact CUDA-resident tensor. No implicit
/// transfer happens anywhere else in tenferro: callers and extension authors
/// upload host inputs explicitly before invoking CUDA operations.
///
/// # Errors
///
/// Returns [`crate::Error::RuntimeState`] when `tensor` is not host-resident
/// or its preset scalar payload cannot be accessed,
/// [`crate::Error::RuntimeStateSource`] when the CUDA runtime cannot allocate
/// or enqueue the copy, and [`crate::Error::Unsupported`] for
/// [`DType::External`].
///
/// # Examples
///
/// ```rust
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_gpu::cuda::{
///     download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine,
/// };
/// use tenferro_tensor::Tensor;
///
/// if gpu_available() {
///     let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
///     let host = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
///     let device = upload_tensor(engine.runtime(), &host)?;
///     let back = download_tensor(engine.runtime(), &device)?;
///     assert_eq!(back.as_slice::<f64>()?, &[1.0, 2.0]);
/// }
/// # Ok(())
/// # }
/// ```
pub fn upload_tensor(runtime: &CudaRuntime, tensor: &Tensor) -> crate::Result<Tensor> {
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
            "cuda transfer",
            format!("the transfer route does not serve {:?}", tensor.dtype()),
        )),
    }
}

/// Download a CUDA-resident tensor of `runtime` into host storage.
///
/// The copy runs on `runtime`'s stream under its submission lock and waits for
/// completion before returning the newly allocated host tensor.
///
/// # Errors
///
/// Returns [`crate::Error::RuntimeState`] when `tensor` is not a CUDA
/// allocation owned by `runtime`, [`crate::Error::RuntimeStateSource`] when
/// the driver copy fails, [`crate::Error::BackendSource`] when host allocation
/// fails, and [`crate::Error::Unsupported`] for [`DType::External`].
///
/// # Examples
///
/// ```rust
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use tenferro_gpu::cuda::{
///     download_tensor, gpu_available, upload_tensor, CudaDeviceId, CudaEngine,
/// };
/// use tenferro_tensor::Tensor;
///
/// if gpu_available() {
///     let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0))?;
///     let host = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0])?;
///     let device = upload_tensor(engine.runtime(), &host)?;
///     let back = download_tensor(engine.runtime(), &device)?;
///     assert_eq!(back.as_slice::<f64>()?, &[3.0, 4.0]);
/// }
/// # Ok(())
/// # }
/// ```
pub fn download_tensor(runtime: &CudaRuntime, tensor: &Tensor) -> crate::Result<Tensor> {
    fn take<T: TensorScalar + Send + Sync + 'static>(
        runtime: &CudaRuntime,
        tensor: &Tensor,
    ) -> crate::Result<TypedTensor<T>> {
        let typed = typed::<T>(tensor)?;
        let storage = match typed.buffer() {
            StorageBuffer::Host(_) => {
                return Err(crate::Error::runtime_state(
                    "cuda download",
                    "expected a CUDA allocation",
                ))
            }
            StorageBuffer::Backend(buffer) => buffer
                .as_ref()
                .as_any()
                .downcast_ref::<CudaStorage>()
                .ok_or_else(|| {
                    crate::Error::runtime_state(
                        "cuda download",
                        "expected a CUDA allocation of this backend",
                    )
                })?,
        };
        if storage.domain() != runtime.allocation_domain_id() {
            return Err(crate::Error::runtime_state(
                "cuda download",
                "expected a CUDA allocation of this runtime",
            ));
        }
        let bytes = {
            let mut guard = runtime.submit();
            let mut pending = guard
                .download(storage.allocation())
                .map_err(|error| crate::cuda::error::runtime_source("cuda download", error))?;
            pending
                .wait()
                .map_err(|error| crate::cuda::error::runtime_source("cuda download", error))?
        };
        let element_bytes = std::mem::size_of::<T>().max(1);
        let elements = bytes.len() / element_bytes;
        let mut values: Vec<T> = Vec::new();
        values
            .try_reserve_exact(elements)
            .map_err(|error| crate::Error::backend_source("cuda download", error))?;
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
            "cuda transfer",
            format!("the transfer route does not serve {:?}", tensor.dtype()),
        )),
    }
}

/// Submit an explicit host-to-device copy into an existing CUDA allocation.
///
/// The copy runs on the runtime's own stream, writes straight from the pinned source
/// into the destination allocation, and returns a [`PendingUpload`] handle. Success
/// from [`PendingUpload::wait`] observes completion and returns the destination tensor
/// together with the reusable pinned source buffer. Dropping the handle detaches the
/// transfer into the runtime's retirement queue; use `drop(handle)` for intentional
/// detachment. A submission refused before admission
/// ([`TransferSubmitError::Rejected`]) returns the package unchanged; a
/// [`TransferSubmitError::Runtime`] failure consumes it from the caller, and when the
/// failure happens after the copy was enqueued the package is retained provider-privately
/// in the runtime's retirement queue until a successful synchronisation proves completion.
/// Asynchronous completion failures are reported by [`PendingUpload::wait`] and
/// [`PendingUpload::is_ready`].
///
/// # Errors
///
/// [`TransferSubmitError::Rejected`] when the destination is not a CUDA allocation of
/// this runtime, belongs to another runtime, or the source length differs, and
/// [`TransferSubmitError::Runtime`] when the runtime cannot admit the copy.
#[doc(hidden)]
pub fn upload_pending(
    runtime: &CudaRuntime,
    source: super::pinned::PinnedHostBuffer,
    destination: Tensor,
) -> Result<super::pending::PendingUpload, super::pending::TransferSubmitError> {
    use super::pending::{PendingUpload, RejectedTransfer, TransferSubmitError};

    let Some(storage) = super::pending::cuda_storage(&destination) else {
        return Err(TransferSubmitError::Rejected(Box::new(RejectedTransfer {
            buffer: source,
            value: destination,
            reason: "the destination is not a CUDA allocation",
        })));
    };
    if storage.domain() != runtime.allocation_domain_id() {
        return Err(TransferSubmitError::Rejected(Box::new(RejectedTransfer {
            buffer: source,
            value: destination,
            reason: "the destination belongs to another runtime",
        })));
    }
    if storage.is_read_only() {
        return Err(TransferSubmitError::Rejected(Box::new(RejectedTransfer {
            buffer: source,
            value: destination,
            reason: "the destination storage is read-only",
        })));
    }
    if source.len() != storage.bytes() {
        return Err(TransferSubmitError::Rejected(Box::new(RejectedTransfer {
            buffer: source,
            value: destination,
            reason: "the pinned source length differs from the destination allocation",
        })));
    }

    runtime.note_host_upload();
    let completion = {
        let mut guard = runtime.submit();
        let host = source.as_slice().as_ptr();
        let bytes = source.len();
        let mut enqueued = false;
        let stream_result = unsafe {
            // SAFETY: the device pointer addresses `bytes` bytes of this runtime's
            // allocation and the host pointer addresses `bytes` pinned bytes that the
            // package keeps alive until the copy's completion is observed.
            guard.with_raw(
                vec![t4a_cuda_runtime::RawResource::Buffer(storage.allocation())],
                |raw| {
                    let device = raw.device_ptr(storage.allocation()).map_err(|error| {
                        crate::cuda::error::runtime_source("cuda transfer", error)
                    })?;
                    let stream = raw.stream() as usize as *mut cudarc::driver::sys::CUstream_st;
                    let status = cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                        device,
                        host.cast(),
                        bytes,
                        stream,
                    );
                    if status != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                        return Err(crate::Error::runtime_state(
                            "cuda upload",
                            format!("cuMemcpyHtoDAsync_v2 failed with {status:?}"),
                        ));
                    }
                    enqueued = true;
                    Ok::<(), crate::Error>(())
                },
            )
        };
        let submitted = match stream_result {
            Ok(inner) => inner,
            Err(error) => {
                // A seal failure can follow a successful enqueue: keep the pinned
                // source and destination alive until a synchronisation proves done.
                super::pending::settle_failed_submission(
                    enqueued,
                    (source, destination),
                    |package| runtime.detach(Box::new(package), None),
                );
                return Err(TransferSubmitError::Runtime(Box::new(error)));
            }
        };
        submitted.map_err(|error| TransferSubmitError::Runtime(Box::new(error)))?;
        match guard.checkpoint() {
            Ok(completion) => completion,
            Err(error) => {
                // The copy is already queued on the stream; its source and destination
                // must outlive the unrecorded completion.
                super::pending::settle_failed_submission(true, (source, destination), |package| {
                    runtime.detach(Box::new(package), None)
                });
                return Err(TransferSubmitError::Runtime(Box::new(error)));
            }
        }
    };
    Ok(PendingUpload::new(
        source,
        destination,
        completion,
        Arc::clone(&runtime.inner),
    ))
}

/// Submit an explicit device-to-host copy of `value` into a pinned buffer.
///
/// Success returns a [`PendingDownload`] handle. Success from
/// [`PendingDownload::wait`] observes completion and returns the value tensor together
/// with the filled pinned buffer. Dropping the handle detaches the transfer into the
/// runtime's retirement queue; use `drop(handle)` for intentional detachment. A
/// submission refused before admission ([`TransferSubmitError::Rejected`]) returns the
/// package unchanged; a [`TransferSubmitError::Runtime`] failure consumes it from the
/// caller, and when the failure happens after the copy was enqueued the package is
/// retained provider-privately in the runtime's retirement queue until a successful
/// synchronisation proves completion.
/// Asynchronous completion failures are reported by [`PendingDownload::wait`] and
/// [`PendingDownload::is_ready`].
///
/// # Errors
///
/// [`TransferSubmitError::Rejected`] when the value is not a CUDA allocation of this
/// runtime, belongs to another runtime, or the buffer length differs from the payload
/// size, and [`TransferSubmitError::Runtime`] when the runtime cannot admit the copy.
#[doc(hidden)]
pub fn download_pending(
    runtime: &CudaRuntime,
    value: Tensor,
    mut buffer: super::pinned::PinnedHostBuffer,
) -> Result<super::pending::PendingDownload, super::pending::TransferSubmitError> {
    use super::pending::{PendingDownload, RejectedTransfer, TransferSubmitError};

    let Some(storage) = super::pending::cuda_storage(&value) else {
        return Err(TransferSubmitError::Rejected(Box::new(RejectedTransfer {
            buffer,
            value,
            reason: "the value is not a CUDA allocation",
        })));
    };
    if storage.domain() != runtime.allocation_domain_id() {
        return Err(TransferSubmitError::Rejected(Box::new(RejectedTransfer {
            buffer,
            value,
            reason: "the value belongs to another runtime",
        })));
    }
    if buffer.len() != storage.bytes() {
        return Err(TransferSubmitError::Rejected(Box::new(RejectedTransfer {
            buffer,
            value,
            reason: "the pinned buffer is shorter than the payload",
        })));
    }

    let mut submission = runtime.submit();
    let mut enqueued = false;
    let completion = match submit_download(&mut submission, storage, &mut buffer, &mut enqueued) {
        Ok(completion) => completion,
        Err(error) => {
            if enqueued {
                runtime.detach(Box::new((value, buffer)), None);
            }
            return Err(TransferSubmitError::Runtime(Box::new(error)));
        }
    };
    drop(submission);
    Ok(PendingDownload::new(
        value,
        buffer,
        completion,
        Arc::clone(&runtime.inner),
    ))
}

/// Validate that a pinned download destination has exactly the payload's byte length.
pub(crate) fn validate_download_buffer(
    buffer_len: usize,
    payload_len: usize,
    op: &'static str,
) -> crate::Result<()> {
    if buffer_len != payload_len {
        return Err(crate::Error::runtime_state(
            op,
            "the pinned buffer length differs from the payload",
        ));
    }
    Ok(())
}

/// Submit the device-to-host copy for `storage` into `buffer` and record its
/// completion. The caller must retain any failed post-enqueue package before
/// releasing the submission lock so reclamation cannot miss it.
pub(crate) fn submit_download(
    submission: &mut std::sync::MutexGuard<'_, t4a_cuda_runtime::Runtime>,
    storage: &super::storage::CudaStorage,
    buffer: &mut super::pinned::PinnedHostBuffer,
    enqueued: &mut bool,
) -> crate::Result<t4a_cuda_runtime::Completion> {
    {
        // The copy writes through the mutable borrow: a pointer derived from a shared view
        // would not authorize the device write.
        let host = buffer.as_mut_slice().as_mut_ptr();
        let bytes = storage.bytes();
        let stream_result = unsafe {
            // SAFETY: the device pointer addresses `bytes` bytes of this runtime's
            // allocation and the host pointer addresses at least `bytes` pinned bytes
            // that the package keeps alive until the copy's completion is observed.
            submission.with_raw(
                vec![t4a_cuda_runtime::RawResource::Buffer(storage.allocation())],
                |raw| {
                    let device = raw.device_ptr(storage.allocation()).map_err(|error| {
                        crate::cuda::error::runtime_source("cuda transfer", error)
                    })?;
                    let stream = raw.stream() as usize as *mut cudarc::driver::sys::CUstream_st;
                    let status = cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                        host.cast(),
                        device,
                        bytes,
                        stream,
                    );
                    if status != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
                        return Err(crate::Error::runtime_state(
                            "cuda download",
                            format!("cuMemcpyDtoHAsync_v2 failed with {status:?}"),
                        ));
                    }
                    *enqueued = true;
                    Ok::<(), crate::Error>(())
                },
            )
        };
        stream_result
            .map_err(|error| crate::cuda::error::runtime_source("cuda download", error))??;
        submission
            .checkpoint()
            .map_err(|error| crate::cuda::error::runtime_source("cuda download", error))
    }
}
