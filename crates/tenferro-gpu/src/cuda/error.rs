//! Classification of `t4a-cuda-runtime` failures into tenferro errors.

use std::error::Error as StdError;

/// Wrap a CUDA-side failure for `op`.
///
/// A `t4a_cuda_runtime::Error::OutOfMemory`, a [`crate::gpu::GpuError::OutOfMemory`] or an
/// already typed [`crate::Error::OutOfMemory`] anywhere in the [`StdError::source`] chain of
/// `source` becomes [`crate::Error::OutOfMemory`] (kind
/// [`tenferro_tensor::ErrorKind::OutOfMemory`]) with the requested size, so a caller can recover
/// from OOM without depending on `t4a-cuda-runtime` (#3126). The chain matters because some
/// paths wrap the t4a error first, for example `CudaDeviceError::Initialization` from
/// `CudaRuntime::upload_bytes`. Every other source keeps the runtime-state classification it had
/// before. The underlying error stays attached as the source in both cases.
pub(crate) fn runtime_source<E>(op: &'static str, source: E) -> crate::Error
where
    E: StdError + Send + Sync + 'static,
{
    match out_of_memory_in_chain(&source) {
        Some(bytes) => crate::Error::out_of_memory(op, bytes, source),
        None => crate::Error::runtime_state_source(op, source),
    }
}

/// The requested size of the first out-of-memory error in `error`'s source chain, or `None`
/// when the chain holds no out-of-memory error. The inner `Option` is the size, when known.
fn out_of_memory_in_chain(error: &(dyn StdError + 'static)) -> Option<Option<usize>> {
    let mut current = Some(error);
    while let Some(error) = current {
        if let Some(t4a_cuda_runtime::Error::OutOfMemory { bytes }) =
            error.downcast_ref::<t4a_cuda_runtime::Error>()
        {
            return Some(Some(*bytes));
        }
        if let Some(crate::gpu::GpuError::OutOfMemory { bytes, .. }) =
            error.downcast_ref::<crate::gpu::GpuError>()
        {
            return Some(Some(*bytes));
        }
        if let Some(typed) = error.downcast_ref::<crate::Error>() {
            if matches!(typed, crate::Error::OutOfMemory { .. }) {
                return Some(typed.requested_bytes());
            }
        }
        current = error.source();
    }
    None
}
