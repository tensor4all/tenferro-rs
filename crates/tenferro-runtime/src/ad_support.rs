//! Internal support surface used by `tenferro-ad`.

pub use crate::checkpoint::{RetainedIntoError, RetainedValue};
pub use crate::metadata::tensor_meta_from_tensor;

/// Allocate one fresh traced leaf key.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::ad_support::next_input_key;
///
/// let first = next_input_key();
/// let second = next_input_key();
/// assert_ne!(first, second);
/// ```
pub fn next_input_key() -> tenferro_ops::input_key::TensorInputKey {
    crate::traced::next_input_key()
}

/// A sub-program as a frozen program, the form semantic AD transforms take.
///
/// It binds nothing: captures are ordinary trailing inputs.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{ad_support, DType, TraceContext};
///
/// let recorded = TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
///     Ok(vec![inputs[0].neg()?])
/// })?;
/// let frozen = ad_support::frozen_subprogram(recorded.subprogram());
/// assert_eq!(frozen.program.inputs().len(), 1);
/// assert!(frozen.bindings.is_empty());
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
pub fn frozen_subprogram(subprogram: &crate::program::Subprogram) -> crate::program::FrozenProgram {
    subprogram.to_frozen()
}

/// The sub-programs an operation carries, in call order.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::program::SemanticOperationView;
/// use tenferro_runtime::ad_support;
///
/// fn carries_calls(operation: SemanticOperationView<'_>) -> bool {
///     !ad_support::operation_subprograms(operation).is_empty()
/// }
/// # let _ = carries_calls;
/// ```
pub fn operation_subprograms(
    operation: crate::program::SemanticOperationView<'_>,
) -> Vec<crate::program::Subprogram> {
    operation
        .subprogram_calls()
        .iter()
        .map(|call| call.program.clone())
        .collect()
}

#[cfg(test)]
mod tests;
