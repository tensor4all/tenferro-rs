//! Source publication: a produced value with a frontier another engine can wait on.
//!
//! A publication retains the producing runtime, the value's allocation and one
//! completion checkpoint recorded on the producing stream. Admission never
//! synchronises; a reader either polls [`SourcePublication::frontier_ready`] or waits
//! with [`SourcePublication::await_frontier`].

use std::sync::Arc;

use tenferro_tensor::Tensor;

use super::pending::TransferSubmitError;
use super::runtime::{CudaRuntime, CudaRuntimeState};

/// A publication refused before admission, with the submitted value returned.
#[derive(Debug)]
#[doc(hidden)]
pub struct RejectedPublication {
    /// The value, unchanged and reusable.
    pub value: Tensor,
    /// Why the publication was refused.
    pub reason: &'static str,
}

/// A failure of publication admission.
#[derive(Debug)]
#[non_exhaustive]
#[doc(hidden)]
pub enum PublicationAdmissionError {
    /// The admission was refused before any state was published.
    Rejected(Box<RejectedPublication>),
    /// The runtime could not record the frontier; the source keeps the typed cause.
    Runtime(tenferro_tensor::BoxError),
}

impl std::fmt::Display for PublicationAdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PublicationAdmissionError::Rejected(rejected) => {
                write!(f, "publication rejected: {}", rejected.reason)
            }
            PublicationAdmissionError::Runtime(source) => {
                write!(f, "publication admission failed: {source}")
            }
        }
    }
}

impl std::error::Error for PublicationAdmissionError {}

/// A failure of a published value's copy.
#[derive(Debug)]
#[non_exhaustive]
#[doc(hidden)]
pub enum PublicationError {
    /// The copy could not be submitted.
    Transfer(TransferSubmitError),
    /// The frontier or the copy failed asynchronously; the source keeps the typed cause.
    Runtime(tenferro_tensor::BoxError),
}

impl std::fmt::Display for PublicationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PublicationError::Transfer(error) => write!(f, "{error}"),
            PublicationError::Runtime(source) => write!(f, "publication failure: {source}"),
        }
    }
}

impl std::error::Error for PublicationError {}

/// A produced value whose producing frontier is retained.
///
/// Waiting for the frontier never blocks admission: the checkpoint was recorded when
/// the value was published. Dropping the publication detaches it into the runtime's
/// retirement queue; `core::mem::forget` leaks it deliberately.
#[doc(hidden)]
pub struct SourcePublication {
    value: Option<Arc<Tensor>>,
    frontier: Option<t4a_cuda_runtime::Completion>,
    state: Arc<CudaRuntimeState>,
}

impl SourcePublication {
    pub(crate) fn new(
        value: Tensor,
        frontier: t4a_cuda_runtime::Completion,
        state: Arc<CudaRuntimeState>,
    ) -> Self {
        Self {
            value: Some(Arc::new(value)),
            frontier: Some(frontier),
            state,
        }
    }

    /// Payload length in bytes.
    #[doc(hidden)]
    pub fn bytes(&self) -> usize {
        super::pending::cuda_storage(self.value.as_ref().expect("published value"))
            .map(|storage| storage.bytes())
            .unwrap_or(0)
    }

    /// Whether the producing frontier has completed. Never blocks.
    ///
    /// # Errors
    ///
    /// [`PublicationError::Runtime`] when the producing stream reported a failure.
    #[doc(hidden)]
    pub fn frontier_ready(&mut self) -> Result<bool, PublicationError> {
        let Some(frontier) = self.frontier.as_mut() else {
            return Ok(true);
        };
        frontier
            .poll()
            .map(|ready| ready.is_some())
            .map_err(|error| PublicationError::Runtime(Box::new(error)))
    }

    /// Wait for the producing frontier.
    ///
    /// # Errors
    ///
    /// [`PublicationError::Runtime`] when the producing stream reported a failure.
    #[doc(hidden)]
    pub fn await_frontier(&mut self) -> Result<(), PublicationError> {
        let Some(frontier) = self.frontier.as_mut() else {
            return Ok(());
        };
        frontier
            .wait()
            .map_err(|error| PublicationError::Runtime(Box::new(error)))
    }

    /// Copy the published value into a pinned buffer, ordered behind its frontier.
    ///
    /// The publication retains its tensor; success returns a [`PublicationDownload`]
    /// handle whose [`PublicationDownload::wait`] observes completion and returns
    /// `((), buffer)` with the filled pinned buffer. Dropping the handle detaches the
    /// copy into the runtime's retirement queue; use `drop(handle)` for intentional
    /// detachment. A submission failure after enqueue retains both the source and the
    /// pinned buffer in that queue until a successful synchronisation proves completion.
    ///
    /// # Errors
    ///
    /// [`PublicationError::Runtime`] when the copy cannot be admitted or the published
    /// value is not a CUDA allocation. Asynchronous completion failures are reported
    /// only by [`PublicationDownload::wait`] and [`PublicationDownload::is_ready`].
    #[doc(hidden)]
    pub fn download_into(
        &self,
        mut buffer: super::pinned::PinnedHostBuffer,
    ) -> Result<PublicationDownload, PublicationError> {
        let value = self.value.as_ref().expect("published value");
        let storage = super::pending::cuda_storage(value).ok_or_else(|| {
            PublicationError::Runtime(Box::new(std::io::Error::other(
                "the published value is not a CUDA allocation",
            )))
        })?;
        super::transfer::validate_download_buffer(
            buffer.len(),
            storage.bytes(),
            "cuda publication download",
        )
        .map_err(|error| PublicationError::Runtime(Box::new(error)))?;
        let runtime = CudaRuntime {
            inner: Arc::clone(&self.state),
        };
        let mut submission = runtime.submit();
        let mut enqueued = false;
        let completion = match super::transfer::submit_download(
            &mut submission,
            storage,
            &mut buffer,
            &mut enqueued,
        ) {
            Ok(completion) => completion,
            Err(error) => {
                // The producer frontier does not cover the DMA's use of either owner.
                if enqueued {
                    runtime.detach(Box::new((Arc::clone(value), buffer)), None);
                }
                return Err(PublicationError::Runtime(Box::new(error)));
            }
        };
        drop(submission);
        Ok(PublicationDownload {
            buffer: Some(buffer),
            completion: Some(completion),
            state: Arc::clone(&self.state),
        })
    }
}

impl Drop for SourcePublication {
    fn drop(&mut self) {
        if let Some(value) = self.value.take() {
            let runtime = CudaRuntime {
                inner: Arc::clone(&self.state),
            };
            runtime.detach(Box::new(value), self.frontier.take());
        }
    }
}

/// A published value's copy into a pinned buffer.
///
/// The copy writes straight into the buffer, so successful `wait(self)` observes
/// completion and returns `((), buffer)` with the filled pinned buffer; the publication
/// keeps owning the value. Dropping the handle detaches the copy into the runtime's
/// retirement queue immediately, so the caller cannot observe an asynchronous
/// completion error or recover the buffer; use `drop(handle)` to detach deliberately.
#[must_use = "dropping a publication download detaches the copy; call `wait()` to observe completion and return the filled pinned buffer, or `drop(handle)` to detach deliberately"]
#[doc(hidden)]
pub struct PublicationDownload {
    buffer: Option<super::pinned::PinnedHostBuffer>,
    completion: Option<t4a_cuda_runtime::Completion>,
    state: Arc<CudaRuntimeState>,
}

impl PublicationDownload {
    /// Whether the copy has completed. Never blocks.
    ///
    /// # Errors
    ///
    /// [`PublicationError::Runtime`] when the copy failed asynchronously.
    #[doc(hidden)]
    pub fn is_ready(&mut self) -> Result<bool, PublicationError> {
        let Some(completion) = self.completion.as_mut() else {
            return Ok(true);
        };
        completion
            .poll()
            .map(|ready| ready.is_some())
            .map_err(|error| PublicationError::Runtime(Box::new(error)))
    }

    /// Wait for the copy and return the filled buffer.
    ///
    /// Success observes completion and returns `((), buffer)` with the filled pinned
    /// buffer; the publication keeps its tensor.
    ///
    /// # Errors
    ///
    /// [`PublicationError::Runtime`] when the copy failed asynchronously.
    #[doc(hidden)]
    pub fn wait(mut self) -> Result<((), super::pinned::PinnedHostBuffer), PublicationError> {
        if let Some(completion) = self.completion.as_mut() {
            completion
                .wait()
                .map_err(|error| PublicationError::Runtime(Box::new(error)))?;
        }
        Ok((
            (),
            self.buffer
                .take()
                .expect("a publication download returns its buffer exactly once"),
        ))
    }
}

impl Drop for PublicationDownload {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let runtime = CudaRuntime {
                inner: Arc::clone(&self.state),
            };
            runtime.detach(Box::new(buffer), self.completion.take());
        }
    }
}
