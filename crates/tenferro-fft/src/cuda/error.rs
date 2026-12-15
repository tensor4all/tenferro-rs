/// Errors raised while preparing or executing a CUDA FFT request.
#[derive(Debug, thiserror::Error)]
pub(crate) enum CudaFftError {
    /// A descriptor value cannot be represented or used by cuFFT.
    #[error("invalid cuFFT configuration field: {field}")]
    InvalidConfiguration { field: &'static str },
    /// A required cuFFT symbol is absent from an opened library.
    #[error("failed to load cuFFT symbol {name}: {source}")]
    SymbolLoad {
        name: String,
        #[source]
        source: libloading::Error,
    },
    /// No candidate library could be opened.
    #[error("failed to load cuFFT library (tried {paths}): {source}; attempts: {attempts}")]
    LibraryLoad {
        paths: String,
        attempts: String,
        #[source]
        source: libloading::Error,
    },
    /// The ordered loader was called without any candidates.
    #[error("no cuFFT library candidates configured")]
    NoLibraryCandidates,
    /// A cuFFT API call returned a non-success result code.
    #[error("cuFFT call {function} failed with status {status}")]
    CufftStatus { function: &'static str, status: i32 },
    /// One line of a batched in-place transform needs more work area than the
    /// fixed limit allows, so no smaller batch can help.
    #[error("a batched in-place FFT of length {n} needs a {required}-byte cuFFT work area for one line, above the {limit}-byte limit; nothing was transformed")]
    WorkAreaLimit {
        n: i64,
        required: usize,
        limit: usize,
    },
    /// A CUDA runtime or scoped interop operation failed.
    #[error("CUDA interop failed during {operation}: {source}")]
    Interop {
        operation: &'static str,
        #[source]
        source: tenferro_tensor::BoxError,
    },
    /// A primary execution failure with a typed stream-synchronization failure
    /// retained as suppressed diagnostics.
    #[error("primary cuFFT error: {primary}; suppressed error: {suppressed}")]
    WithSuppressed {
        #[source]
        primary: Box<Self>,
        suppressed: Box<Self>,
    },
    /// An internal construction invariant was violated.
    #[error("internal cuFFT plan invariant failed: {message}")]
    InternalInvariant { message: &'static str },
}

fn out_of_memory_bytes(error: &CudaFftError) -> Option<Option<usize>> {
    match error {
        CudaFftError::Interop { source, .. } => source
            .downcast_ref::<tenferro_tensor::Error>()
            .filter(|inner| inner.kind() == tenferro_tensor::ErrorKind::OutOfMemory)
            .map(tenferro_tensor::Error::requested_bytes),
        CudaFftError::WithSuppressed { primary, .. } => out_of_memory_bytes(primary),
        _ => None,
    }
}

/// Translate a descriptor configuration failure to structured tensor validation.
pub(crate) fn into_tensor_error(op: &'static str, source: CudaFftError) -> tenferro_tensor::Error {
    match source {
        CudaFftError::InvalidConfiguration { field } => tenferro_tensor::Error::invalid_argument(
            op,
            field,
            "cuFFT descriptor configuration is invalid",
        ),
        CudaFftError::InternalInvariant { message } => {
            tenferro_tensor::Error::Internal(message.into())
        }
        CudaFftError::LibraryLoad { .. } | CudaFftError::SymbolLoad { .. } => {
            tenferro_tensor::Error::io_source(op, source)
        }
        // Keep the typed refusal (length, required bytes, limit) as the source.
        CudaFftError::WorkAreaLimit { .. } => tenferro_tensor::Error::extension(
            op,
            crate::FFT_EXTENSION_FAMILY_ID,
            tenferro_tensor::ErrorKind::Unsupported,
            source,
        ),
        source => {
            if let Some(bytes) = out_of_memory_bytes(&source) {
                tenferro_tensor::Error::out_of_memory(op, bytes, source)
            } else {
                tenferro_tensor::Error::backend_source(op, source)
            }
        }
    }
}

impl CudaFftError {
    pub(crate) fn interop(operation: &'static str, source: tenferro_tensor::Error) -> Self {
        Self::Interop {
            operation,
            source: Box::new(source),
        }
    }

    pub(crate) fn internal(message: &'static str) -> Self {
        Self::InternalInvariant { message }
    }

    pub(crate) fn with_suppressed(primary: Self, suppressed: Self) -> Self {
        Self::WithSuppressed {
            primary: Box::new(primary),
            suppressed: Box::new(suppressed),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_interop(operation: &'static str) -> Self {
        Self::Interop {
            operation,
            source: Box::new(std::io::Error::other("fake CUDA interop failure")),
        }
    }
}
