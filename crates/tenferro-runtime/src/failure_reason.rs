//! Failure classification for [`Error`].
//!
//! `Error::reason` inspects typed prepare failures owned by `runtime`, so it
//! lives above `runtime` while the `Error` type itself stays below it.

use std::error::Error as StdError;

use tenferro_tensor::ErrorKind;

use crate::error::{Error, RuntimeFailureReasonRef};
use crate::runtime::{PrepareError, UnsupportedReason};

#[cfg(test)]
mod tests;

impl Error {
    /// Return a borrowed stable reason for this runtime failure.
    ///
    /// Classification checks the primary error of [`Error::WithSuppressed`],
    /// then walks the standard source chain. It never parses display text and
    /// does not allocate; the original error, kind, phase, display, and source
    /// chain remain unchanged.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_runtime::{Error, ErrorPhase, RuntimeFailureReasonRef};
    ///
    /// let error = Error::unsupported("compare", ErrorPhase::Compile, "not available");
    /// assert_eq!(
    ///     error.reason(),
    ///     RuntimeFailureReasonRef::UnsupportedOperation { operation: "compare" }
    /// );
    /// assert_eq!(Error::Internal("validation".into()).reason(), RuntimeFailureReasonRef::Other);
    /// ```
    pub fn reason(&self) -> RuntimeFailureReasonRef<'_> {
        if let Self::WithSuppressed { primary, .. } = self {
            return primary.reason();
        }
        if let Some(reason) = direct_reason(self) {
            return reason;
        }

        let mut source = StdError::source(self);
        while let Some(error) = source {
            if let Some(reason) = error.downcast_ref::<Error>().and_then(direct_reason) {
                return reason;
            }
            if let Some(reason) = prepare_reason(error) {
                return reason;
            }
            source = StdError::source(error);
        }
        RuntimeFailureReasonRef::Other
    }
}

fn direct_reason(error: &Error) -> Option<RuntimeFailureReasonRef<'_>> {
    match error {
        Error::Unsupported { op, .. } => {
            Some(RuntimeFailureReasonRef::UnsupportedOperation { operation: op })
        }
        Error::UnsupportedAdRule { op, .. } => {
            Some(RuntimeFailureReasonRef::UnsupportedOperation { operation: op })
        }
        Error::TensorRuntime(error) => tensor_reason(error),
        Error::Extension { family, kind, .. } if *kind == ErrorKind::Unsupported => {
            Some(RuntimeFailureReasonRef::UnsupportedOperation { operation: family })
        }
        _ => None,
    }
}

fn tensor_reason(error: &tenferro_tensor::Error) -> Option<RuntimeFailureReasonRef<'_>> {
    match error {
        tenferro_tensor::Error::Unsupported { op, .. }
        | tenferro_tensor::Error::UnsupportedDType { op, .. }
        | tenferro_tensor::Error::UnsupportedDTypeConversion { op, .. } => {
            Some(RuntimeFailureReasonRef::UnsupportedOperation { operation: op })
        }
        _ => None,
    }
}

fn prepare_reason<'a>(error: &'a (dyn StdError + 'static)) -> Option<RuntimeFailureReasonRef<'a>> {
    let prepare = error.downcast_ref::<PrepareError>()?;
    Some(match prepare {
        PrepareError::MissingExtension { family_id } => {
            RuntimeFailureReasonRef::MissingExtension { family: family_id }
        }
        PrepareError::NoInputIngress {
            input_index,
            placement,
        } => RuntimeFailureReasonRef::NoInputIngress {
            input_index: *input_index,
            placement,
        },
        PrepareError::Unsupported {
            reason: UnsupportedReason::Operation { operation },
        } => RuntimeFailureReasonRef::UnsupportedOperation { operation },
        _ => return None,
    })
}
