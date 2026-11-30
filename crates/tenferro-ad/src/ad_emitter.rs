//! The emission surface of the core AD rules.
//!
//! A core derivative rule appends semantic operations and reads the metadata
//! of the values it has been handed. [`AdEmitter`] is exactly that surface and
//! nothing else, so a rule body can be exercised against a recording emitter
//! without building or running a program.
//!
//! [`SemanticProgramBuilder`] is the concrete emitter. The drivers, the
//! post-passes and `finish_derivative` stay on it: they are graph-only.

use std::hash::Hash;

use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::ShapeExtent;
use tenferro_runtime::program::{
    CoreSemanticOp, ProgramBuildError, ProgramValue, ProgramValueMetadata, SemanticProgramBuilder,
};

/// What a core AD rule needs from the program it emits into.
///
/// The rules call exactly these four methods. A rule that needs more (a
/// value's producer, its other uses, an existing binding) is a sign that this
/// trait is missing a method; add that method deliberately instead of
/// reaching through to the concrete program type.
///
/// # Examples
///
/// ```
/// use tenferro_ad::ad_emitter::AdEmitter;
/// use tenferro_ops::dim_expr::DimExpr;
/// use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
/// use tenferro_runtime::DType;
///
/// fn square<E: AdEmitter>(emitter: &mut E, x: E::Value) -> E::Value {
///     emitter.add_op(CoreSemanticOp::Mul, &[x, x]).unwrap()[0]
/// }
///
/// let mut builder = SemanticProgramBuilder::new();
/// let x = builder.input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(2)]))?;
/// square(&mut builder, x);
/// assert_eq!(builder.operation_count(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait AdEmitter {
    /// Opaque SSA value token owned by this emitter.
    type Value: Copy + Eq + Hash;

    /// Emit one core semantic operation and return its outputs.
    ///
    /// # Errors
    ///
    /// Returns the emitter's build error for foreign values, wrong arity, or
    /// invalid metadata.
    fn add_op(
        &mut self,
        op: CoreSemanticOp,
        inputs: &[Self::Value],
    ) -> Result<Box<[Self::Value]>, ProgramBuildError>;

    /// Read the dtype and declared shape of `value`.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramBuildError::ForeignValue`] for a value this emitter
    /// does not own.
    fn value_metadata(
        &self,
        value: Self::Value,
    ) -> Result<&ProgramValueMetadata, ProgramBuildError>;

    /// Resolve the declared extents of `value` against the bound input shapes.
    ///
    /// # Errors
    ///
    /// Returns [`ProgramBuildError::ForeignValue`] for a value this emitter
    /// does not own.
    fn resolved_extents(
        &self,
        value: Self::Value,
    ) -> Result<Vec<ShapeExtent<DimExpr>>, ProgramBuildError>;

    /// Rewrite a shape payload so symbolic input dimensions refer to
    /// operation inputs, appending the inputs it needs to `operation_inputs`.
    /// The identity for exact shapes.
    fn translate_input_shape_payload(
        &self,
        payload: &[DimExpr],
        operation_inputs: &mut Vec<Self::Value>,
    ) -> Vec<DimExpr>;
}

impl AdEmitter for SemanticProgramBuilder {
    type Value = ProgramValue;

    fn add_op(
        &mut self,
        op: CoreSemanticOp,
        inputs: &[ProgramValue],
    ) -> Result<Box<[ProgramValue]>, ProgramBuildError> {
        SemanticProgramBuilder::add_op(self, op, inputs)
    }

    fn value_metadata(
        &self,
        value: ProgramValue,
    ) -> Result<&ProgramValueMetadata, ProgramBuildError> {
        SemanticProgramBuilder::value_metadata(self, value)
    }

    fn resolved_extents(
        &self,
        value: ProgramValue,
    ) -> Result<Vec<ShapeExtent<DimExpr>>, ProgramBuildError> {
        SemanticProgramBuilder::resolved_extents(self, value)
    }

    fn translate_input_shape_payload(
        &self,
        payload: &[DimExpr],
        operation_inputs: &mut Vec<ProgramValue>,
    ) -> Vec<DimExpr> {
        SemanticProgramBuilder::translate_input_shape_payload(self, payload, operation_inputs)
    }
}

#[cfg(test)]
mod tests;
