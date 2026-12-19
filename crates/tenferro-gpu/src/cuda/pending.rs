//! Pending upload/download handles: submission, readiness, waiting and the drop,
//! forget and rejection semantics.

use std::sync::Arc;

use tenferro_tensor::Tensor;

use super::pinned::PinnedHostBuffer;
use super::runtime::{CudaRuntime, CudaRuntimeState};
use super::storage::CudaStorage;

/// A submission refused before admission, with the submitted package returned.
#[derive(Debug)]
#[doc(hidden)]
pub struct RejectedTransfer {
    /// The pinned source, unchanged and reusable.
    pub buffer: PinnedHostBuffer,
    /// The destination value, unchanged and reusable.
    pub value: Tensor,
    /// Why the submission was refused.
    pub reason: &'static str,
}

/// A failure of an explicit transfer submission.
///
/// The rejected variant carries the submitted package (a pinned buffer and a tensor), so
/// it is boxed to keep the error type small.
#[derive(Debug)]
#[non_exhaustive]
#[doc(hidden)]
pub enum TransferSubmitError {
    /// The submission was refused before any work was admitted; the package is
    /// returned so the caller can retry with a valid destination.
    Rejected(Box<RejectedTransfer>),
    /// The runtime could not admit the transfer; the source keeps the typed cause.
    Runtime(tenferro_tensor::BoxError),
}

impl std::fmt::Display for TransferSubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TransferSubmitError::Rejected(rejected) => {
                write!(f, "transfer rejected: {}", rejected.reason)
            }
            TransferSubmitError::Runtime(detail) => {
                write!(f, "transfer submission failed: {detail}")
            }
        }
    }
}

impl std::error::Error for TransferSubmitError {}

/// A submitted host-to-device copy whose completion has not been observed yet.
///
/// Successful `wait(self)` observes completion and returns the destination tensor and
/// the reusable pinned source buffer. Dropping the handle detaches the transfer into
/// the runtime's retirement queue immediately; the caller cannot observe an
/// asynchronous completion error or recover the resources afterwards. Use
/// `drop(handle)` to detach deliberately; `core::mem::forget` leaks it deliberately.
#[must_use = "dropping a pending upload detaches the transfer; call `wait()` to observe completion and recover the tensor and pinned buffer, or `drop(handle)` to detach deliberately"]
#[doc(hidden)]
pub struct PendingUpload {
    package: Option<(PinnedHostBuffer, Tensor)>,
    completion: Option<t4a_cuda_runtime::Completion>,
    state: Arc<CudaRuntimeState>,
}

impl PendingUpload {
    pub(crate) fn new(
        buffer: PinnedHostBuffer,
        value: Tensor,
        completion: t4a_cuda_runtime::Completion,
        state: Arc<CudaRuntimeState>,
    ) -> Self {
        Self {
            package: Some((buffer, value)),
            completion: Some(completion),
            state,
        }
    }

    /// Whether the copy has completed. Never blocks.
    ///
    /// # Errors
    ///
    /// The runtime's asynchronous failure, if the stream reported one.
    #[doc(hidden)]
    pub fn is_ready(&mut self) -> crate::Result<bool> {
        let Some(completion) = self.completion.as_mut() else {
            return Ok(true);
        };
        completion
            .poll()
            .map(|ready| ready.is_some())
            .map_err(|error| crate::cuda::error::runtime_source("cuda pending", error))
    }

    /// Wait for the copy and return the destination and the reusable source.
    ///
    /// Success returns the destination tensor and the pinned source buffer, so
    /// dropping the handle is not needed. This observes the asynchronous completion.
    ///
    /// # Errors
    ///
    /// The runtime's asynchronous failure, if the stream reported one.
    #[doc(hidden)]
    pub fn wait(mut self) -> crate::Result<(Tensor, PinnedHostBuffer)> {
        if let Some(completion) = self.completion.as_mut() {
            completion
                .wait()
                .map_err(|error| crate::cuda::error::runtime_source("cuda pending", error))?;
        }
        let (buffer, value) = self
            .package
            .take()
            .expect("a pending upload returns its package exactly once");
        Ok((value, buffer))
    }
}

impl std::fmt::Debug for PendingUpload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingUpload")
            .field("ready", &self.completion.is_none())
            .finish()
    }
}

impl Drop for PendingUpload {
    fn drop(&mut self) {
        // Detach: the package stays with the runtime until the stream is observed, so
        // the queued copy's source and destination are neither freed nor reused early.
        if let Some(package) = self.package.take() {
            let runtime = CudaRuntime {
                inner: Arc::clone(&self.state),
            };
            runtime.detach(Box::new(package), self.completion.take());
        }
    }
}

/// A submitted device-to-host copy whose completion has not been observed yet.
///
/// The copy writes straight into the pinned buffer inside the runtime's raw scope, so
/// successful `wait(self)` observes completion and returns the value tensor with the
/// filled pinned buffer. Dropping the handle detaches the transfer into the runtime's
/// retirement queue immediately; the caller cannot observe an asynchronous completion
/// error or recover the resources afterwards. Use `drop(handle)` to detach
/// deliberately.
#[must_use = "dropping a pending download detaches the transfer; call `wait()` to observe completion and recover the value and pinned buffer, or `drop(handle)` to detach deliberately"]
#[doc(hidden)]
pub struct PendingDownload {
    package: Option<(Tensor, PinnedHostBuffer)>,
    completion: Option<t4a_cuda_runtime::Completion>,
    state: Arc<CudaRuntimeState>,
}

impl PendingDownload {
    pub(crate) fn new(
        value: Tensor,
        buffer: PinnedHostBuffer,
        completion: t4a_cuda_runtime::Completion,
        state: Arc<CudaRuntimeState>,
    ) -> Self {
        Self {
            package: Some((value, buffer)),
            completion: Some(completion),
            state,
        }
    }

    /// Whether the copy has completed. Never blocks.
    ///
    /// # Errors
    ///
    /// The runtime's asynchronous failure, if the stream reported one.
    #[doc(hidden)]
    pub fn is_ready(&mut self) -> crate::Result<bool> {
        let Some(completion) = self.completion.as_mut() else {
            return Ok(true);
        };
        completion
            .poll()
            .map(|ready| ready.is_some())
            .map_err(|error| crate::cuda::error::runtime_source("cuda pending", error))
    }

    /// Wait for the copy and return the value with the filled pinned buffer.
    ///
    /// Success observes completion and returns the value tensor and the filled pinned
    /// buffer. Asynchronous failures are also reported by [`Self::is_ready`].
    ///
    /// # Errors
    ///
    /// The runtime's asynchronous failure, if the stream reported one.
    #[doc(hidden)]
    pub fn wait(mut self) -> crate::Result<(Tensor, PinnedHostBuffer)> {
        if let Some(completion) = self.completion.as_mut() {
            completion
                .wait()
                .map_err(|error| crate::cuda::error::runtime_source("cuda pending", error))?;
        }
        Ok(self
            .package
            .take()
            .expect("a pending download returns its package exactly once"))
    }
}

impl std::fmt::Debug for PendingDownload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingDownload")
            .field("ready", &self.completion.is_none())
            .finish()
    }
}

impl Drop for PendingDownload {
    fn drop(&mut self) {
        if let Some(package) = self.package.take() {
            let runtime = CudaRuntime {
                inner: Arc::clone(&self.state),
            };
            runtime.detach(Box::new(package), self.completion.take());
        }
    }
}

/// Dispose of the package after a submission failure.
///
/// A failure before the copy was enqueued may drop the package normally. A failure after
/// enqueueing must not free a pinned buffer the queued DMA may still read or write, so it
/// is retained through `retain` (the runtime's detached queue, with no completion handle)
/// until a synchronisation proves the stream drained.
pub(crate) fn settle_failed_submission<T>(enqueued: bool, package: T, retain: impl FnOnce(T)) {
    if enqueued {
        retain(package);
    } else {
        drop(package);
    }
}

/// The CUDA allocation behind `value`, for every preset dtype.
pub(crate) fn cuda_storage(value: &Tensor) -> Option<&CudaStorage> {
    use tenferro_tensor::{Complex32, Complex64, DType};
    fn pick<T: tenferro_tensor::TensorScalar + Send + Sync + 'static>(
        value: &Tensor,
    ) -> Option<&CudaStorage> {
        let typed = value.as_typed::<T>()?;
        match typed.buffer() {
            tenferro_tensor::StorageBuffer::Backend(buffer) => {
                buffer.as_ref().as_any().downcast_ref::<CudaStorage>()
            }
            tenferro_tensor::StorageBuffer::Host(_) => None,
        }
    }
    match value.dtype() {
        DType::F64 => pick::<f64>(value),
        DType::F32 => pick::<f32>(value),
        DType::I32 => pick::<i32>(value),
        DType::I64 => pick::<i64>(value),
        DType::C32 => pick::<Complex32>(value),
        DType::C64 => pick::<Complex64>(value),
        // A comparison's result is a Bool allocation like any other, so the storage lookup serves
        // it; only a caller-defined payload has no backend storage to find.
        DType::Bool => pick::<bool>(value),
        DType::External(_) => None,
    }
}
