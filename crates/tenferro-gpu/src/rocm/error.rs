//! Classification of `t4a-hip-runtime` failures into tenferro errors.

use std::error::Error as StdError;

/// Wrap a HIP-side failure for `op`.
///
/// A [`t4a_hip_runtime::Error::OutOfMemory`] anywhere in the [`StdError::source`] chain of
/// `source` becomes [`crate::Error::OutOfMemory`] (kind
/// [`tenferro_tensor::ErrorKind::OutOfMemory`]) with the requested size, so a caller can
/// recover from OOM without depending on `t4a-hip-runtime`. Every other source keeps the
/// runtime-state classification. The underlying error stays attached as the source in both
/// cases.
pub(crate) fn runtime_source<E>(op: &'static str, source: E) -> crate::Error
where
    E: StdError + Send + Sync + 'static,
{
    match out_of_memory_in_chain(&source) {
        Some(bytes) => crate::Error::out_of_memory(op, Some(bytes), source),
        None => crate::Error::runtime_state_source(op, source),
    }
}

/// The requested size of the first out-of-memory error in `error`'s source chain.
fn out_of_memory_in_chain(error: &(dyn StdError + 'static)) -> Option<usize> {
    let mut current = Some(error);
    while let Some(error) = current {
        if let Some(t4a_hip_runtime::Error::OutOfMemory { bytes }) =
            error.downcast_ref::<t4a_hip_runtime::Error>()
        {
            return Some(*bytes);
        }
        current = error.source();
    }
    None
}
