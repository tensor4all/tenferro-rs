//! Differentiating the sub-programs an operation carries.
//!
//! See `docs/design/subprograms.md`, "Differentiation".

use std::fmt;

use tenferro_runtime::ad_support::frozen_subprogram;
use tenferro_runtime::program::Subprogram;

use super::SemanticExtensionRuleSet;
use crate::semantic_transform::{
    semantic_jvp_in, semantic_vjp_in, SemanticAdProgram, SemanticAdTransformError,
};
use crate::transform_cache::AdTransformCache;

/// The rule set and the transform cache of the enclosing AD transform.
///
/// An extension AD rule gets it from its request, for example
/// [`SemanticLinearizeRequest::subprogram_ad`](super::SemanticLinearizeRequest::subprogram_ad),
/// and differentiates a sub-program with the rules that differentiate the
/// operation itself. Inside an [`AdContext`](crate::AdContext) or an eager
/// runtime, transforms are kept in that owner's transform cache.
///
/// # Examples
///
/// ```
/// use tenferro_ad::semantic_extension::SubprogramAd;
/// use tenferro_runtime::program::Subprogram;
///
/// /// The adjoint of `(x, theta) -> A(theta) x` in `x`, as its own
/// /// sub-program with the inputs `x`, `theta` and the cotangent.
/// fn adjoint(
///     ad: SubprogramAd<'_>,
///     operator: &Subprogram,
/// ) -> Result<Subprogram, Box<dyn std::error::Error>> {
///     let adjoint = ad.vjp(operator, &[true, false], &[true])?;
///     Ok(adjoint.into_subprogram()?.subprogram().clone())
/// }
/// # let _ = adjoint;
/// ```
#[derive(Clone, Copy)]
pub struct SubprogramAd<'a> {
    pub(crate) rules: &'a SemanticExtensionRuleSet,
    cache: Option<&'a AdTransformCache>,
}

impl fmt::Debug for SubprogramAd<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SubprogramAd")
            .field("rules", &self.rules)
            .field("cached", &self.cache.is_some())
            .finish()
    }
}

impl<'a> SubprogramAd<'a> {
    pub(crate) const fn new(
        rules: &'a SemanticExtensionRuleSet,
        cache: Option<&'a AdTransformCache>,
    ) -> Self {
        Self { rules, cache }
    }

    /// Build the forward-mode derivative of a sub-program.
    ///
    /// `active_inputs` has one entry per input, parameters first and then
    /// captures. The result's inputs are the sub-program's inputs followed by
    /// one tangent per active input.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::semantic_extension::SubprogramAd;
    /// use tenferro_ad::semantic_transform::{SemanticAdProgram, SemanticAdTransformError};
    /// use tenferro_runtime::program::Subprogram;
    ///
    /// fn in_all_inputs(
    ///     ad: SubprogramAd<'_>,
    ///     program: &Subprogram,
    /// ) -> Result<SemanticAdProgram, SemanticAdTransformError> {
    ///     ad.jvp(program, &vec![true; program.program().inputs().len()])
    /// }
    /// # let _ = in_all_inputs;
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of
    /// [`semantic_jvp`](crate::semantic_transform::semantic_jvp), or
    /// [`SemanticAdTransformError::Cache`] when the cache is not accessible.
    pub fn jvp(
        &self,
        program: &Subprogram,
        active_inputs: &[bool],
    ) -> Result<SemanticAdProgram, SemanticAdTransformError> {
        let source = frozen_subprogram(program);
        match self.cache {
            Some(cache) => cache.jvp_program(self.rules, &source, active_inputs),
            None => semantic_jvp_in(&source, active_inputs, *self),
        }
    }

    /// Build the reverse-mode derivative of a sub-program.
    ///
    /// `active_inputs` has one entry per input, parameters first and then
    /// captures, and `active_outputs` one per output. The result's inputs are
    /// the sub-program's inputs followed by one cotangent per active output.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::semantic_extension::SubprogramAd;
    /// use tenferro_ad::semantic_transform::{SemanticAdProgram, SemanticAdTransformError};
    /// use tenferro_runtime::program::Subprogram;
    ///
    /// fn pullback_in_first_input(
    ///     ad: SubprogramAd<'_>,
    ///     program: &Subprogram,
    /// ) -> Result<SemanticAdProgram, SemanticAdTransformError> {
    ///     let mut active = vec![false; program.program().inputs().len()];
    ///     active[0] = true;
    ///     ad.vjp(program, &active, &vec![true; program.program().outputs().len()])
    /// }
    /// # let _ = pullback_in_first_input;
    /// ```
    ///
    /// # Errors
    ///
    /// Returns the errors of
    /// [`semantic_vjp`](crate::semantic_transform::semantic_vjp), or
    /// [`SemanticAdTransformError::Cache`] when the cache is not accessible.
    pub fn vjp(
        &self,
        program: &Subprogram,
        active_inputs: &[bool],
        active_outputs: &[bool],
    ) -> Result<SemanticAdProgram, SemanticAdTransformError> {
        let source = frozen_subprogram(program);
        match self.cache {
            Some(cache) => cache.vjp_program(self.rules, &source, active_inputs, active_outputs),
            None => semantic_vjp_in(&source, active_inputs, active_outputs, *self),
        }
    }
}
