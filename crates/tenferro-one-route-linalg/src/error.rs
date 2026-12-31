use tenferro_core::op::Error;

/// A numerical failure or a refused argument, carried by [`Error::Kernel`].
///
/// None of them breaks the engine.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::{apply, Error}, tensor::Tensor};
/// use tenferro_one_route_linalg::{LinalgError, Solve};
/// let mut engine = tenferro_cpu::one_route::serial();
/// let singular = Tensor::new([2, 2], &[1.0, 2.0, 2.0, 4.0])?;
/// let b = Tensor::new([2], &[1.0, 1.0])?;
/// let Err(Error::Kernel(source)) = apply(&Solve::default(), &mut engine, [&singular.into_dyn(), &b.into_dyn()]) else {
///     panic!("the matrix is singular")
/// };
/// assert!(matches!(source.downcast_ref(), Some(LinalgError::Singular { op: "solve" })));
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LinalgError {
    /// The iteration did not converge, or a matrix given to Cholesky is not
    /// positive definite.
    #[error("{op} did not converge")]
    NonConvergence {
        /// The operation.
        op: &'static str,
    },
    /// An operand or a computed quantity that decides the result is infinite or
    /// NaN.
    #[error("{op} encountered non-finite {role}")]
    NonFinite {
        /// The operation.
        op: &'static str,
        /// What was not finite.
        role: &'static str,
    },
    /// The matrix is singular.
    #[error("{op} is singular")]
    Singular {
        /// The operation.
        op: &'static str,
    },
    /// An option of the op, or the content of an operand, is not valid.
    #[error("{op}: invalid {argument} ({message})")]
    InvalidArgument {
        /// The operation.
        op: &'static str,
        /// The argument.
        argument: &'static str,
        /// What is wrong with it.
        message: String,
    },
    /// The provider refused a call that this crate made wrongly: a defect here.
    #[error(transparent)]
    Provider(tlinalg::Error),
}

impl From<LinalgError> for Error {
    fn from(error: LinalgError) -> Self {
        Self::Kernel(Box::new(error))
    }
}

/// Translates a failure of the provider.
#[cold]
pub(crate) fn failed(error: tlinalg::Error) -> Error {
    match error {
        tlinalg::Error::NonConvergence { op } => LinalgError::NonConvergence { op: op.as_str() },
        tlinalg::Error::Singular { op } => LinalgError::Singular { op: op.as_str() },
        tlinalg::Error::NonFinite { op, role } => LinalgError::NonFinite {
            op: op.as_str(),
            role: role.as_str(),
        },
        tlinalg::Error::InvalidArgument { op, role, detail } => LinalgError::InvalidArgument {
            op: op.as_str(),
            argument: role,
            message: detail,
        },
        other => LinalgError::Provider(other),
    }
    .into()
}

/// Checks a tolerance: finite and not negative.
pub(crate) fn tolerance(op: &'static str, argument: &'static str, value: f64) -> Result<(), Error> {
    if value.is_finite() && value >= 0.0 {
        return Ok(());
    }
    Err(LinalgError::InvalidArgument {
        op,
        argument,
        message: format!("must be finite and non-negative, got {value}"),
    }
    .into())
}

#[cfg(test)]
mod tests;
