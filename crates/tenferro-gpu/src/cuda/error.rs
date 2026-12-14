//! Classification of `t4a-cuda-runtime` failures into tenferro errors.

use std::any::Any;
use std::error::Error as StdError;

/// Wrap a CUDA-side failure for `op`.
///
/// A `t4a_cuda_runtime::Error::OutOfMemory` becomes [`crate::Error::OutOfMemory`]
/// (kind [`tenferro_tensor::ErrorKind::OutOfMemory`]) with the requested size, so
/// a caller can recover from OOM without depending on `t4a-cuda-runtime` (#3126).
/// Every other source keeps the runtime-state classification it had before.
/// The t4a error stays attached as the source in both cases.
pub(crate) fn runtime_source<E>(op: &'static str, source: E) -> crate::Error
where
    E: StdError + Send + Sync + 'static,
{
    match (&source as &dyn Any).downcast_ref::<t4a_cuda_runtime::Error>() {
        Some(t4a_cuda_runtime::Error::OutOfMemory { bytes }) => {
            let bytes = *bytes;
            crate::Error::out_of_memory(op, Some(bytes), source)
        }
        _ => crate::Error::runtime_state_source(op, source),
    }
}
