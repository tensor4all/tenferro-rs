//! Validation of sub-program calls when an operation is given them.
//!
//! See `docs/design/subprograms.md`, "Calls and identity".

use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::ext_op::ExtensionOp;
use tenferro_ops::shape_extent::ShapeExtent;
use tenferro_tensor::DType;

use super::{Subprogram, SubprogramCall};
use crate::program::{
    ProgramBuildError, ProgramShapeRelation, ProgramValueMetadata, SemanticProgram, ShapeGuard,
};
use crate::shape_infer::{infer_extension_subprogram_inputs, resolve_dim_expr_from_shapes};

/// Why sub-programs could not be attached to an operation.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::program::SubprogramCallError;
///
/// let error = SubprogramCallError::Count {
///     family: "example.apply.v1",
///     expected: 1,
///     actual: 0,
/// };
/// assert!(error.to_string().contains("example.apply.v1"));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SubprogramCallError {
    /// The number of sub-programs differs from the payload's declaration.
    #[error("extension family {family:?} carries {expected} sub-programs, got {actual}")]
    Count {
        /// Extension family of the operation.
        family: &'static str,
        /// Sub-programs the payload declares.
        expected: usize,
        /// Sub-programs passed.
        actual: usize,
    },
    /// The payload stated a different number of parameters than the callee has.
    #[error("sub-program {index} has {expected} parameters, the operation states {actual}")]
    ParameterCount {
        /// Sub-program position.
        index: usize,
        /// Parameters the callee declares.
        expected: usize,
        /// Parameters the payload stated.
        actual: usize,
    },
    /// A parameter or capture has another dtype than the callee's input.
    #[error("sub-program {index} input {input} expects dtype {expected:?}, got {actual:?}")]
    DType {
        /// Sub-program position.
        index: usize,
        /// Callee input position, parameters first and then captures.
        input: usize,
        /// Callee dtype.
        expected: DType,
        /// Dtype passed.
        actual: DType,
    },
    /// An externally defined scalar has another canonical identity.
    #[error("sub-program {index} input {input} has another scalar identity")]
    ScalarIdentity {
        /// Sub-program position.
        index: usize,
        /// Callee input position, parameters first and then captures.
        input: usize,
    },
    /// A parameter or capture has another rank than the callee's input.
    #[error("sub-program {index} input {input} expects rank {expected}, got {actual}")]
    Rank {
        /// Sub-program position.
        index: usize,
        /// Callee input position, parameters first and then captures.
        input: usize,
        /// Callee rank.
        expected: usize,
        /// Rank passed.
        actual: usize,
    },
    /// Two constant extents that the callee requires to be equal differ.
    #[error("sub-program {index} requires extent {expected}, got {actual}")]
    Extent {
        /// Sub-program position.
        index: usize,
        /// Extent the callee requires.
        expected: usize,
        /// Extent that results from the operands.
        actual: usize,
    },
    /// The callee contains an operation with effects, which the carrying
    /// operation could not order.
    #[error("sub-program {index} contains an operation with effects")]
    Effectful {
        /// Sub-program position.
        index: usize,
    },
    /// A callee output has an extent that is only bounded or unknown.
    #[error("sub-program {index} has an output extent that is not exact")]
    NonExactOutput {
        /// Sub-program position.
        index: usize,
    },
}

/// Validated calls plus the shape guards they add to the carrying operation.
#[derive(Default)]
pub(crate) struct AttachedCalls {
    pub(crate) calls: Vec<SubprogramCall>,
    /// Guards in the enclosing program's symbols.
    pub(crate) guards: Vec<ShapeGuard>,
}

/// Validate `programs` against an operation whose operands (its own, then the
/// captures of each program in order) have `operands` metadata.
///
/// `program_shapes` are the same operands' extents in the enclosing program's
/// symbols. The caller has checked the operand count.
pub(crate) fn attach_calls(
    op: &dyn ExtensionOp,
    operands: &[&ProgramValueMetadata],
    program_shapes: &[Vec<DimExpr>],
    programs: &[Subprogram],
) -> Result<AttachedCalls, ProgramBuildError> {
    // Operation-local symbols: `InputDim` names an operand of this operation.
    let local_shapes: Vec<Vec<DimExpr>> = program_shapes
        .iter()
        .enumerate()
        .map(|(input_idx, shape)| {
            shape
                .iter()
                .enumerate()
                .map(|(axis, extent)| match extent {
                    DimExpr::Const(value) => DimExpr::Const(*value),
                    _ => DimExpr::InputDim { input_idx, axis },
                })
                .collect()
        })
        .collect();
    let local_refs: Vec<&[DimExpr]> = local_shapes.iter().map(Vec::as_slice).collect();
    let program_refs: Vec<&[DimExpr]> = program_shapes.iter().map(Vec::as_slice).collect();
    let own = op.input_count();
    let own_dtypes: Vec<DType> = operands.iter().take(own).map(|meta| meta.dtype()).collect();

    let mut calls = Vec::with_capacity(programs.len());
    let mut guards = Vec::new();
    let mut next_capture = own;
    for (index, program) in programs.iter().enumerate() {
        let callee = program.program();
        let callee_inputs = callee
            .inputs()
            .iter()
            .map(|&value| callee.value_metadata(value))
            .collect::<Result<Vec<_>, _>>()
            .map_err(super::invalid_callee)?;
        let inferred =
            infer_extension_subprogram_inputs(op, index, &own_dtypes, &local_refs[..own])
                .map_err(super::metadata_error)?;
        if inferred.output_metas.len() != program.parameter_count() {
            return Err(SubprogramCallError::ParameterCount {
                index,
                expected: program.parameter_count(),
                actual: inferred.output_metas.len(),
            }
            .into());
        }
        for constraint in &inferred.constraints {
            require_equal(
                index,
                &constraint.lhs,
                &constraint.rhs,
                &program_refs,
                op.family_id(),
                &mut guards,
            )?;
        }

        let mut input_meta = Vec::with_capacity(callee_inputs.len());
        for (input, &expected) in callee_inputs.iter().enumerate() {
            let (dtype, shape, identity) = match inferred.output_metas.get(input) {
                // An external dtype takes its identity from the callee: the
                // payload states dtype and shape only.
                Some((dtype, shape)) => (*dtype, shape.clone(), expected.scalar_identity()),
                None => {
                    let operand = next_capture;
                    next_capture += 1;
                    let meta = operands[operand];
                    (
                        meta.dtype(),
                        local_shapes[operand].clone(),
                        meta.scalar_identity(),
                    )
                }
            };
            if dtype != expected.dtype() {
                return Err(SubprogramCallError::DType {
                    index,
                    input,
                    expected: expected.dtype(),
                    actual: dtype,
                }
                .into());
            }
            if identity != expected.scalar_identity() {
                return Err(SubprogramCallError::ScalarIdentity { index, input }.into());
            }
            if shape.len() != expected.shape().len() {
                return Err(SubprogramCallError::Rank {
                    index,
                    input,
                    expected: expected.shape().len(),
                    actual: shape.len(),
                }
                .into());
            }
            let mut meta = ProgramValueMetadata::new(dtype, shape);
            if let Some(identity) = identity {
                meta = meta.with_scalar_identity(identity);
            }
            input_meta.push(meta);
        }

        let input_shapes: Vec<Vec<DimExpr>> = input_meta.iter().map(exact_shape).collect();
        let input_refs: Vec<&[DimExpr]> = input_shapes.iter().map(Vec::as_slice).collect();
        let resolve = |expr: &DimExpr| {
            resolve_dim_expr_from_shapes(expr, &input_refs).map_err(super::metadata_error)
        };

        // What the callee declares about its inputs, stated over the operands.
        for (input, &expected) in callee_inputs.iter().enumerate() {
            for (axis, extent) in expected.shape().iter().enumerate() {
                if let ShapeExtent::Exact(declared) = extent {
                    require_equal(
                        index,
                        &resolve(declared)?,
                        &input_shapes[input][axis],
                        &program_refs,
                        op.family_id(),
                        &mut guards,
                    )?;
                }
            }
        }
        for operation in callee.operations() {
            if !operation.effects().is_empty() {
                return Err(SubprogramCallError::Effectful { index }.into());
            }
            for guard in operation.shape_guards() {
                let lhs = resolve(guard.lhs())?;
                let rhs = resolve(guard.rhs())?;
                let family = guard.source_family().unwrap_or(op.family_id());
                if guard.relation() == ProgramShapeRelation::Equal {
                    require_equal(index, &lhs, &rhs, &program_refs, family, &mut guards)?;
                } else {
                    guards.push(program_guard(
                        guard.relation(),
                        &lhs,
                        &rhs,
                        &program_refs,
                        family,
                    )?);
                }
            }
        }

        let output_meta = callee
            .outputs()
            .iter()
            .map(|&value| {
                let meta = callee
                    .value_metadata(value)
                    .map_err(super::invalid_callee)?;
                let shape = meta
                    .shape()
                    .iter()
                    .map(|extent| match extent {
                        ShapeExtent::Exact(expr) => resolve(expr),
                        ShapeExtent::UpperBound(_) | ShapeExtent::Unknown => {
                            Err(SubprogramCallError::NonExactOutput { index }.into())
                        }
                    })
                    .collect::<Result<Vec<_>, ProgramBuildError>>()?;
                let mut output = ProgramValueMetadata::new(meta.dtype(), shape);
                if let Some(identity) = meta.scalar_identity() {
                    output = output.with_scalar_identity(identity);
                }
                Ok(output)
            })
            .collect::<Result<Vec<_>, ProgramBuildError>>()?;

        calls.push(SubprogramCall::new(
            program.clone(),
            input_meta.into(),
            output_meta.into(),
        ));
    }
    Ok(AttachedCalls { calls, guards })
}

/// Check values that replace the inputs of `callee` when it is inlined.
///
/// The callee's operations keep their own shape guards, so only what the
/// declarations fix now is compared here.
pub(crate) fn check_inline_inputs(
    callee: &SemanticProgram,
    inputs: &[&ProgramValueMetadata],
) -> Result<(), ProgramBuildError> {
    const INDEX: usize = 0;
    for (input, (&declared, actual)) in callee.inputs().iter().zip(inputs).enumerate() {
        let expected = callee
            .value_metadata(declared)
            .map_err(super::invalid_callee)?;
        if actual.dtype() != expected.dtype() {
            return Err(SubprogramCallError::DType {
                index: INDEX,
                input,
                expected: expected.dtype(),
                actual: actual.dtype(),
            }
            .into());
        }
        if actual.scalar_identity() != expected.scalar_identity() {
            return Err(SubprogramCallError::ScalarIdentity {
                index: INDEX,
                input,
            }
            .into());
        }
        if actual.shape().len() != expected.shape().len() {
            return Err(SubprogramCallError::Rank {
                index: INDEX,
                input,
                expected: expected.shape().len(),
                actual: actual.shape().len(),
            }
            .into());
        }
        for extents in expected.shape().iter().zip(actual.shape()) {
            if let (
                ShapeExtent::Exact(DimExpr::Const(expected)),
                ShapeExtent::Exact(DimExpr::Const(actual)),
            ) = extents
                && expected != actual
            {
                return Err(SubprogramCallError::Extent {
                    index: INDEX,
                    expected: *expected,
                    actual: *actual,
                }
                .into());
            }
        }
    }
    Ok(())
}

fn exact_shape(meta: &ProgramValueMetadata) -> Vec<DimExpr> {
    // `input_meta` is built from expressions above, so every extent is exact.
    meta.shape()
        .iter()
        .filter_map(|extent| match extent {
            ShapeExtent::Exact(expr) => Some(expr.clone()),
            ShapeExtent::UpperBound(_) | ShapeExtent::Unknown => None,
        })
        .collect()
}

/// Require two operation-local extents to be equal: reject two different
/// constants now, and otherwise record a guard unless they are identical.
fn require_equal(
    index: usize,
    required: &DimExpr,
    actual: &DimExpr,
    program_shapes: &[&[DimExpr]],
    family: &'static str,
    guards: &mut Vec<ShapeGuard>,
) -> Result<(), ProgramBuildError> {
    if required == actual {
        return Ok(());
    }
    if let (DimExpr::Const(expected), DimExpr::Const(actual)) = (required, actual) {
        return Err(SubprogramCallError::Extent {
            index,
            expected: *expected,
            actual: *actual,
        }
        .into());
    }
    guards.push(program_guard(
        ProgramShapeRelation::Equal,
        required,
        actual,
        program_shapes,
        family,
    )?);
    Ok(())
}

fn program_guard(
    relation: ProgramShapeRelation,
    lhs: &DimExpr,
    rhs: &DimExpr,
    program_shapes: &[&[DimExpr]],
    family: &'static str,
) -> Result<ShapeGuard, ProgramBuildError> {
    let resolve = |expr: &DimExpr| {
        resolve_dim_expr_from_shapes(expr, program_shapes).map_err(super::metadata_error)
    };
    Ok(ShapeGuard::new(relation, resolve(lhs)?, resolve(rhs)?).with_source_family(family))
}
