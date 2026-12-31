use std::{
    any::Any,
    mem,
    panic::{catch_unwind, AssertUnwindSafe},
};

use crate::tensor::TensorError;

/// Failure of validation or execution.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::Error;
/// assert_eq!(Error::Shape.to_string(), "invalid operation shape or arity");
///
/// // An op reports its own failures with their type.
/// let error = Error::Kernel(Box::new(std::fmt::Error));
/// assert!(matches!(&error, Error::Kernel(source) if source.is::<std::fmt::Error>()));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Invalid inferred or supplied geometry, or a foreign symbolic extent.
    #[error("invalid operation shape or arity")]
    Shape,
    /// No kernel for this invocation.
    #[error("unsupported invocation")]
    Unsupported,
    /// The call belongs to a different op instance.
    #[error("validated call opened by a different op")]
    WrongOp,
    /// A kernel returned without a complete output.
    #[error("output was not completed")]
    Unwritten,
    /// A target layout is not injective or falls outside its storage.
    #[error("invalid target layout")]
    Layout,
    /// A fresh-only operation was requested on an initialized target.
    #[error("target is not fresh")]
    NotFresh,
    /// An initialized-only operation was requested on a fresh target, or a
    /// donated operand was loaded into a target that does not hold it.
    #[error("target is not initialized")]
    NotInitialised,
    /// A deferred output was written before, or allocated twice, or an exact
    /// output was given a second shape (O3).
    #[error("output extent was published out of order")]
    Extent,
    /// Two destination or read spans overlap physically.
    #[error("target overlaps another operand")]
    Overlap,
    /// A combine coefficient is not representable in the output dtype.
    #[error("combine coefficient is not representable in the output dtype")]
    Coefficient,
    /// A submission token does not belong to the current acquisition of this
    /// target (K2).
    #[error("submission token is not for this acquisition of the target")]
    Token,
    /// The memory is not where this engine executes; transfers are explicit.
    #[error("operand is not in the memory of this engine")]
    Placement,
    /// Device memory of another domain; only a transfer crosses domains (S4).
    #[error("device operand belongs to another domain")]
    Domain,
    /// Unproven device work may still write this storage (S5, E5).
    #[error("device storage is quarantined: {0}")]
    Quarantined(String),
    /// A panic or unproven completion broke this engine; recovery is required.
    #[error("engine broken: {0}")]
    EngineBroken(String),
    /// Recovery failed; the engine stays broken with its original cause (E5a).
    #[error(
        "engine broken: {cause}; recovery failed: {reason}; \
         the device context, and usually the process, must be restarted"
    )]
    RecoveryFailed {
        /// What broke the engine first.
        cause: String,
        /// Why the backend could not recover.
        reason: String,
    },
    /// A device or its driver refused or failed an operation, and no work is
    /// left whose completion is unknown. The engine stays usable (E5).
    #[error("device error: {0}")]
    Device(String),
    /// An engine cannot be split into the requested lanes (E4). Nothing ran.
    #[error("invalid lanes: {0}")]
    Lanes(String),
    /// The kernel ran and failed in a way that only its op can describe, for
    /// example on a singular matrix. The source is the error type of the op's
    /// crate, to downcast to. The engine stays usable (E5), and the elements of
    /// a caller destination are initialised but unspecified (K5).
    #[error("{0}")]
    Kernel(#[source] Box<dyn std::error::Error + Send + Sync>),
    /// The tensor cannot be constructed or mapped.
    #[error(transparent)]
    Tensor(#[from] TensorError),
}

/// The message of a panic, as the cause that broke an engine (E5). It ends the
/// panic for good: a payload whose destructor panics does not start another.
#[cold]
pub(crate) fn panic_cause(payload: Box<dyn Any + Send>) -> String {
    let cause = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("non-string kernel panic")
        .to_owned();
    if let Err(another) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
        // Its destructor may panic as well, so it is leaked.
        mem::forget(another);
    }
    cause
}
