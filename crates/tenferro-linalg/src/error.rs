//! Domain errors owned by the linear-algebra extension.
//!
//! Numerical failures and unsupported dtypes remain linalg-owned values until
//! they cross into the tensor/runtime boundary. That boundary wraps the value
//! as a typed extension source, so callers can classify the failure without
//! losing the operation-specific payload.
//!
//! # Examples
//!
//! ```rust
//! use tenferro_linalg::Error;
//! use tenferro_tensor::{ErrorKind, DType};
//!
//! let error = Error::UnsupportedDType {
//!     op: "svd",
//!     dtype: DType::I32,
//! };
//! assert_eq!(error.kind(), ErrorKind::Unsupported);
//! ```

use tenferro_tensor::{DType, ErrorKind};

pub use crate::cpu::tlinalg_error::map_error;

/// Typed diagnostics for provider status and workspace contracts.
#[derive(Debug, thiserror::Error)]
pub(crate) enum BackendError {
    #[cfg(feature = "cuda")]
    #[error("{library} call {call} returned status {status}")]
    ProviderStatus {
        library: &'static str,
        call: &'static str,
        status: i32,
    },
    #[error("{library} routine {routine} returned an invalid workspace: {detail}")]
    InvalidWorkspace {
        library: &'static str,
        routine: &'static str,
        detail: String,
    },
}

/// Failures owned by a linalg algorithm or provider boundary.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::Error;
/// use tenferro_tensor::ErrorKind;
///
/// let error = Error::Singular { op: "solve" };
/// assert_eq!(error.kind(), ErrorKind::NumericalFailure);
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The algorithm could not converge for the supplied numeric input.
    #[error("{op} did not converge")]
    NonConvergence {
        /// Linalg operation that failed to converge.
        op: &'static str,
    },
    /// The input or a required computed quantity was non-finite.
    #[error("{op} encountered non-finite {role}")]
    NonFinite {
        /// Linalg operation that encountered the non-finite value.
        op: &'static str,
        /// Input or computed quantity that was non-finite.
        role: &'static str,
    },
    /// The input matrix or factorization became singular.
    #[error("{op} is singular")]
    Singular {
        /// Linalg operation that encountered a singular matrix.
        op: &'static str,
    },
    /// The selected linalg operation has no implementation for this dtype.
    #[error("{op} does not support dtype {dtype:?}")]
    UnsupportedDType {
        /// Linalg operation that rejected the dtype.
        op: &'static str,
        /// Rejected input dtype.
        dtype: DType,
    },
}

impl Error {
    /// Return the stable coarse classification for this linalg failure.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_linalg::Error;
    /// use tenferro_tensor::ErrorKind;
    ///
    /// assert_eq!(
    ///     Error::NonConvergence { op: "svd" }.kind(),
    ///     ErrorKind::NumericalFailure
    /// );
    /// ```
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::NonConvergence { .. } | Self::NonFinite { .. } | Self::Singular { .. } => {
                ErrorKind::NumericalFailure
            }
            Self::UnsupportedDType { .. } => ErrorKind::Unsupported,
        }
    }
}

/// Result type for linalg-owned domain operations.
///
/// # Examples
///
/// ```rust
/// use tenferro_linalg::{Error, Result};
///
/// let result: Result<()> = Err(Error::Singular { op: "solve" });
/// assert!(result.is_err());
/// ```
pub type Result<T> = std::result::Result<T, Error>;

/// Wrap a linalg-owned source at the tensor extension boundary.
pub(crate) fn into_tensor_error(op: &'static str, source: Error) -> tenferro_tensor::Error {
    tenferro_tensor::Error::extension(
        op,
        crate::extension::LINALG_EXTENSION_FAMILY_ID,
        source.kind(),
        source,
    )
}

/// Name a compiled-out linalg feature. Read the dtype only in reduced builds.
#[inline]
pub(crate) fn disabled_dtype_feature(dtype: impl FnOnce() -> DType) -> Option<&'static str> {
    #[cfg(not(all(
        feature = "dtype-f64",
        feature = "dtype-f32",
        feature = "dtype-c64",
        feature = "dtype-c32"
    )))]
    {
        match dtype() {
            #[cfg(not(feature = "dtype-f64"))]
            DType::F64 => Some("dtype-f64"),
            #[cfg(not(feature = "dtype-f32"))]
            DType::F32 => Some("dtype-f32"),
            #[cfg(not(feature = "dtype-c64"))]
            DType::C64 => Some("dtype-c64"),
            #[cfg(not(feature = "dtype-c32"))]
            DType::C32 => Some("dtype-c32"),
            _ => None,
        }
    }
    #[cfg(all(
        feature = "dtype-f64",
        feature = "dtype-f32",
        feature = "dtype-c64",
        feature = "dtype-c32"
    ))]
    {
        let _ = dtype;
        None
    }
}

/// Construct a typed unsupported-dtype tensor error for linalg backends.
/// A dtype whose `dtype-*` kernels were compiled out reports `Error::Unsupported` naming the
/// missing feature instead.
pub(crate) fn unsupported_dtype(op: &'static str, dtype: DType) -> tenferro_tensor::Error {
    if let Some(feature) = disabled_dtype_feature(|| dtype) {
        return tenferro_tensor::Error::unsupported(
            op,
            format!(
                "{dtype:?} kernels are not compiled in: `{feature}` is not enabled on tenferro-linalg \
                 (enable the feature; the operation never casts or falls back to another dtype)"
            ),
        );
    }
    into_tensor_error(op, Error::UnsupportedDType { op, dtype })
}

/// Preserve a provider status as a typed backend source.
#[cfg(feature = "cuda")]
pub(crate) fn backend_status(
    op: &'static str,
    library: &'static str,
    call: &'static str,
    status: i32,
) -> tenferro_tensor::Error {
    tenferro_tensor::Error::backend_source(
        op,
        BackendError::ProviderStatus {
            library,
            call,
            status,
        },
    )
}

/// Preserve an invalid provider workspace response as a typed backend source.
///
/// The shape is provider-independent: the extracted provider reports it through this adapter.
pub(crate) fn invalid_workspace(
    op: &'static str,
    library: &'static str,
    routine: &'static str,
    detail: impl Into<String>,
) -> tenferro_tensor::Error {
    tenferro_tensor::Error::backend_source(
        op,
        BackendError::InvalidWorkspace {
            library,
            routine,
            detail: detail.into(),
        },
    )
}

/// Adapt a `tlinalg-gpu` vendor-binding failure to the tensor error the extension returns.
///
/// The variants keep the typed sources the pre-extraction code produced: a load failure is an I/O
/// source, a provider status is a [`BackendError::ProviderStatus`], a missing optional symbol is a
/// runtime-state error.
#[cfg(feature = "cuda")]
pub(crate) fn gpu_error(error: tlinalg_gpu::Error) -> tenferro_tensor::Error {
    match error {
        tlinalg_gpu::Error::Load { op, source } => tenferro_tensor::Error::io_source(op, source),
        tlinalg_gpu::Error::RuntimeState { op, detail } => {
            tenferro_tensor::Error::runtime_state(op, detail)
        }
        tlinalg_gpu::Error::ProviderStatus {
            op,
            library,
            call,
            status,
        } => backend_status(op, library, call, status),
        // `tlinalg_gpu::Error` is `#[non_exhaustive]`: a new variant is an unclassified runtime
        // state until it is mapped here.
        other => tenferro_tensor::Error::runtime_state(other.op(), other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    fn provider_status_keeps_typed_backend_source() {
        let error = backend_status("svd", "cuSOLVER", "cusolverDnSgesvd", 7);

        assert_eq!(error.kind(), ErrorKind::BackendFailure);
        assert!(matches!(
            error.source().and_then(|source| source.downcast_ref()),
            Some(BackendError::ProviderStatus {
                library: "cuSOLVER",
                call: "cusolverDnSgesvd",
                status: 7,
            })
        ));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gpu_error_keeps_each_failure_class() {
        use tlinalg_gpu::vendor::cuda::cusolver::LoadError;

        // A library that cannot be loaded is an I/O failure with the op and typed source kept.
        let load = gpu_error(tlinalg_gpu::Error::Load {
            op: "cuda_linalg",
            source: LoadError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "no library",
            )),
        });
        assert_eq!(load.kind(), ErrorKind::Io);
        assert!(load
            .source()
            .and_then(|source| source.downcast_ref::<LoadError>())
            .is_some());

        // A non-success vendor status stays a backend failure with the typed provider status.
        let status = gpu_error(tlinalg_gpu::Error::ProviderStatus {
            op: "svd",
            library: "cuSOLVER",
            call: "cusolverDnSgesvd",
            status: 7,
        });
        assert_eq!(status.kind(), ErrorKind::BackendFailure);
        assert!(matches!(
            status.source().and_then(|source| source.downcast_ref()),
            Some(BackendError::ProviderStatus {
                library: "cuSOLVER",
                call: "cusolverDnSgesvd",
                status: 7,
            })
        ));

        // A symbol the loaded library does not export is a runtime-state refusal, not a status.
        let state = gpu_error(tlinalg_gpu::Error::RuntimeState {
            op: "eigh",
            detail: "cusolverDnXsyevBatched is not exported".to_owned(),
        });
        assert_eq!(state.kind(), ErrorKind::RuntimeState);
    }

    #[test]
    fn invalid_workspace_keeps_typed_backend_source() {
        let error = invalid_workspace("eigh", "LAPACK", "dsyevd", "query was zero");

        assert_eq!(error.kind(), ErrorKind::BackendFailure);
        assert!(matches!(
            error.source().and_then(|source| source.downcast_ref()),
            Some(BackendError::InvalidWorkspace {
                library: "LAPACK",
                routine: "dsyevd",
                detail,
            }) if detail == "query was zero"
        ));
    }
}
