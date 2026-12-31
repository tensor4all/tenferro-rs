// Solve residual policy reference: PyTorch 8dd3b763, FunctionsManual.cpp,
// linalg_solve_backward (saved LU/pivots for gB, saved X for gA).
// Emission below reuses tenferro's existing prepared-solve and cotangent helpers.
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use computegraph::traits::GraphOperation;
use computegraph::types::{LocalValueId, OperationRole, ValueKey, ValueRef};
use tenferro_ad::extension::PrimitiveRuleBuilder;
use tenferro_ad::extension::PrimitiveTransposeInput;
use tenferro_ad::extension::{ShapeGuardContext, TensorMeta};
use tenferro_ad::semantic_extension::{
    AdValue, ResidualSpec, SemanticAdError, SemanticAdRuleRole, SemanticExtensionRegistryError,
    SemanticExtensionRuleSet, SemanticLinearTransposeRequest, SemanticLinearTransposeRule,
    SemanticLinearizeRequest, SemanticLinearizeResult, SemanticLinearizeRule,
};
use tenferro_runtime::program::{
    CoreSemanticOp, ProgramValue, ProgramValueMetadata, SemanticProgramBuilder,
};
use tenferro_runtime::DimExpr;
use tenferro_runtime::ShapeExtent;
use tenferro_runtime::StdTensorOp;
use tenferro_runtime::SymDim;
use tenferro_runtime::TensorInputKey;
use tenferro_tensor::{PadConfig, SliceConfig};

use super::LinalgAdRule;
use crate::extension::{LinalgExtensionOp, LinalgOp};
use crate::LINALG_EXTENSION_FAMILY_ID;

/// Return the linalg semantic-program AD rule set.
///
/// # Errors
///
/// Returns [`SemanticExtensionRegistryError::MalformedFamilyId`] if the linalg
/// family identifier is invalid, or
/// [`SemanticExtensionRegistryError::DuplicateRule`] if a semantic rule role
/// is already registered.
///
/// # Examples
///
/// ```rust
/// let rules = tenferro_linalg::semantic_ad_rules().unwrap();
/// assert!(rules
///     .lookup_linearize(tenferro_linalg::LINALG_EXTENSION_FAMILY_ID)
///     .is_some());
/// assert!(rules
///     .lookup_linear_transpose(tenferro_linalg::LINALG_EXTENSION_FAMILY_ID)
///     .is_some());
/// assert!(rules
///     .lookup_primal_vjp(tenferro_linalg::LINALG_EXTENSION_FAMILY_ID)
///     .is_none());
/// ```
pub fn semantic_ad_rules() -> Result<SemanticExtensionRuleSet, SemanticExtensionRegistryError> {
    SemanticExtensionRuleSet::new()
        .with_linearize(Arc::new(LinalgAdRule))?
        .with_linear_transpose(Arc::new(LinalgAdRule))
}

impl SemanticLinearizeRule for LinalgAdRule {
    fn family_id(&self) -> &'static str {
        LINALG_EXTENSION_FAMILY_ID
    }

    fn linearize(
        &self,
        request: SemanticLinearizeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<SemanticLinearizeResult, SemanticAdError> {
        let op = semantic_linalg_op(request.op(), SemanticAdRuleRole::Linearize)?;
        if matches!(op.op(), LinalgOp::HouseholderQrThinQ { .. }) {
            return Err(SemanticAdError::Unsupported {
                family_id: LINALG_EXTENSION_FAMILY_ID,
                role: SemanticAdRuleRole::Linearize,
                message: "internal thin-Q residual is not differentiable".into(),
            });
        }
        if matches!(op.op(), LinalgOp::LuFactor | LinalgOp::SvdFull) {
            // These value-only operations can appear inside a differentiable
            // composite (for example, `solve` uses `LuFactor` outputs as
            // prepared-solve residuals).  Returning absent tangents lets the
            // composite rule differentiate through the primal inputs without
            // pretending that the factorization outputs are differentiable.
            // A caller requesting those outputs directly still observes that
            // no derivative output was produced, while VJP rejects their
            // unsupported transpose below.
            return Ok(SemanticLinearizeResult::new(
                std::iter::repeat_n(AdValue::Absent, request.primal_outputs().len()),
                [],
            ));
        }
        let legacy = LegacyInvocation::new(
            request.primal_inputs(),
            request.primal_outputs(),
            request.active_outputs(),
            builder,
        )?;
        let seed_values: Vec<_> = request
            .tangent_inputs()
            .iter()
            .copied()
            .map(AdValue::value)
            .collect();
        let tangent_inputs: Vec<_> = seed_values
            .iter()
            .enumerate()
            .map(|(index, value)| value.map(|_| index))
            .collect();
        let mut emitted = SemanticRuleBuilder::with_seeds(
            &seed_values,
            &legacy.external_values,
            &legacy.shape_sources,
            builder,
            SemanticAdRuleRole::Linearize,
        );
        let tangent_outputs = LinalgAdRule
            .linearize(
                op,
                &mut emitted,
                &legacy.input_keys,
                &legacy.output_keys,
                &tangent_inputs,
                &mut legacy.context.clone(),
            )
            .map_err(|error| legacy_error(SemanticAdRuleRole::Linearize, error))?;
        let locals = emitted.finish()?;
        Ok(SemanticLinearizeResult::new(
            tangent_outputs.into_iter().map(|value| {
                value
                    .and_then(|local| locals.get(local).copied().flatten())
                    .map_or(AdValue::Absent, AdValue::Value)
            }),
            [],
        ))
    }
}

impl SemanticLinearTransposeRule for LinalgAdRule {
    fn family_id(&self) -> &'static str {
        LINALG_EXTENSION_FAMILY_ID
    }

    fn residual_mask(&self) -> ResidualSpec {
        // Family-level conservative fallback when no concrete payload is given.
        // Payload-specific masks are declared in `residual_mask_for_op`.
        ResidualSpec::all_inputs().with_all_outputs()
    }

    fn residual_mask_for_op(&self, op: &dyn tenferro_ad::extension::ExtensionOp) -> ResidualSpec {
        match op.as_any().downcast_ref::<LinalgExtensionOp>() {
            Some(linalg) => residual_mask_for_linalg_op(linalg.op()),
            None => self.residual_mask(),
        }
    }

    fn linear_transpose(
        &self,
        request: SemanticLinearTransposeRequest<'_>,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let op = semantic_linalg_op(request.op(), SemanticAdRuleRole::LinearTranspose)?;
        let mask = request.residual_mask();
        let primal_inputs = (0..request.primal_input_count())
            .map(|index| {
                if mask.declares_input(index) {
                    request.primal_input_value(index).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let primal_outputs = (0..request.primal_output_count())
            .map(|index| {
                if mask.declares_output(index) {
                    request.primal_output_value(index).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let primal_input_metadata = (0..request.primal_input_count())
            .map(|index| request.primal_input_meta(index).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        let primal_output_metadata = (0..request.primal_output_count())
            .map(|index| request.primal_output_meta(index).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        match op.op() {
            LinalgOp::TriangularSolve {
                left_side,
                lower,
                transpose_a,
                unit_diagonal,
            } => semantic_triangular_solve_transpose(
                &primal_inputs,
                &primal_outputs,
                &primal_input_metadata,
                request.cotangent_outputs(),
                request.active_inputs(),
                request.residual_mask(),
                builder,
                left_side,
                lower,
                transpose_a,
                unit_diagonal,
            ),
            LinalgOp::LuSolvePrepared {
                transpose_a,
                conjugate_a,
            } => {
                let active_inputs = lu_solve_prepared_transpose_active_inputs(
                    request.active_inputs(),
                    SemanticAdRuleRole::LinearTranspose,
                )?;
                let (Some(a), Some(packed_lu), Some(pivots)) = (
                    primal_inputs.first().copied().flatten(),
                    primal_inputs.get(1).copied().flatten(),
                    primal_inputs.get(2).copied().flatten(),
                ) else {
                    return Err(semantic_internal(
                        SemanticAdRuleRole::LinearTranspose,
                        "lu_solve_prepared transpose requires residual inputs (a, packed_lu, pivots)",
                    ));
                };
                let mut result = vec![AdValue::Absent; 4];
                let (a_cotangent, b_cotangent) = semantic_prepared_solve_transpose(
                    builder,
                    SemanticPreparedSolve {
                        op: "lu_solve_prepared",
                        a,
                        packed_lu,
                        pivots,
                        solution: primal_outputs.first().copied().flatten(),
                    },
                    request.cotangent_outputs(),
                    (active_inputs[0], active_inputs[3]),
                    transpose_a,
                    conjugate_a,
                )?;
                result[0] = a_cotangent;
                result[3] = b_cotangent;
                Ok(result.into_boxed_slice())
            }
            // The fused solve saves its own factors as outputs 1 and 2, so the
            // adjoint solve reuses them instead of refactoring `a`. The factor
            // outputs carry no cotangent (see the `LuFactor` linearize rule).
            LinalgOp::LuFactorSolve => {
                let active_inputs = request.active_inputs();
                let (Some(&a_active), Some(&b_active), Some(a), Some(packed_lu), Some(pivots)) = (
                    active_inputs.first(),
                    active_inputs.get(1),
                    primal_inputs.first().copied().flatten(),
                    primal_outputs.get(1).copied().flatten(),
                    primal_outputs.get(2).copied().flatten(),
                ) else {
                    return Err(semantic_internal(
                        SemanticAdRuleRole::LinearTranspose,
                        "lu_factor_solve transpose expected inputs (a, b) and outputs (x, lu, pivots)",
                    ));
                };
                let (a_cotangent, b_cotangent) = semantic_prepared_solve_transpose(
                    builder,
                    SemanticPreparedSolve {
                        op: "lu_factor_solve",
                        a,
                        packed_lu,
                        pivots,
                        solution: primal_outputs.first().copied().flatten(),
                    },
                    request.cotangent_outputs(),
                    (a_active, b_active),
                    false,
                    false,
                )?;
                Ok(vec![a_cotangent, b_cotangent].into_boxed_slice())
            }
            LinalgOp::FullPivLuSolve { transpose_a } => semantic_linear_solve_transpose(
                &primal_inputs,
                &primal_outputs,
                &primal_input_metadata,
                &request,
                builder,
                false,
                transpose_a,
            ),
            LinalgOp::Solve => semantic_linear_solve_transpose(
                &primal_inputs,
                &primal_outputs,
                &primal_input_metadata,
                &request,
                builder,
                true,
                false,
            ),
            LinalgOp::LuFactor | LinalgOp::SvdFull | LinalgOp::HouseholderQrThinQ { .. } => {
                Err(SemanticAdError::Unsupported {
                    family_id: LINALG_EXTENSION_FAMILY_ID,
                    role: SemanticAdRuleRole::LinearTranspose,
                    message: format!("semantic linear transpose is unsupported for {:?}", op.op()),
                })
            }
            _ => semantic_linearized_transpose(
                op.op(),
                &primal_inputs,
                &primal_outputs,
                &primal_input_metadata,
                &primal_output_metadata,
                &request,
                builder,
            ),
        }
    }
}

pub(crate) fn residual_mask_for_linalg_op(op: LinalgOp) -> ResidualSpec {
    match op {
        LinalgOp::Cholesky => ResidualSpec::output(0),
        LinalgOp::Lu => ResidualSpec::output(0).with_output(1).with_output(2),
        LinalgOp::LuFactor => ResidualSpec::none(),
        LinalgOp::LuSolvePrepared { .. } => ResidualSpec::input(0)
            .with_input(1)
            .with_input(2)
            .with_output(0),
        LinalgOp::SignDetFromLuFactor => ResidualSpec::input(0).with_output(0),
        LinalgOp::LogAbsDetFromLuFactor => ResidualSpec::input(0),
        LinalgOp::FullPivLu => ResidualSpec::output(0)
            .with_output(1)
            .with_output(2)
            .with_output(3),
        LinalgOp::FullPivLuSolve { .. } | LinalgOp::Solve => ResidualSpec::input(0).with_output(0),
        LinalgOp::LuFactorSolve => ResidualSpec::input(0)
            .with_output(0)
            .with_output(1)
            .with_output(2),
        LinalgOp::Svd { .. } => ResidualSpec::output(0).with_output(1).with_output(2),
        LinalgOp::SvdFull => ResidualSpec::none(),
        LinalgOp::SvdVals { .. } => ResidualSpec::input(0),
        LinalgOp::Qr { .. } => ResidualSpec::output(0).with_output(1),
        LinalgOp::RankRevealingQr { .. } => ResidualSpec::none(),
        LinalgOp::HouseholderQrFactor => ResidualSpec::none(),
        LinalgOp::HouseholderQrFromFactors => ResidualSpec::input(0).with_input(1),
        LinalgOp::HouseholderQrAppend => ResidualSpec::input(0).with_input(2),
        LinalgOp::HouseholderQrR { .. } => ResidualSpec::input(0).with_input(1).with_output(0),
        LinalgOp::HouseholderQrQColumns { .. } => ResidualSpec::input(0).with_input(1),
        LinalgOp::HouseholderQrThinQ { .. } => ResidualSpec::none(),
        LinalgOp::HouseholderQrAppendTangent => ResidualSpec::input(2).with_input(3),
        LinalgOp::HouseholderQrSplitTangent { .. } => ResidualSpec::none(),
        LinalgOp::Eigh { .. } => ResidualSpec::output(0).with_output(1),
        LinalgOp::EighVals { .. } => ResidualSpec::input(0),
        LinalgOp::Eig { .. } => ResidualSpec::output(1),
        LinalgOp::EigVals { .. } => ResidualSpec::input(0),
        LinalgOp::TriangularSolve { .. } => ResidualSpec::input(0).with_output(0),
    }
}

fn lu_solve_prepared_transpose_active_inputs(
    active_inputs: &[bool],
    role: SemanticAdRuleRole,
) -> Result<[bool; 4], SemanticAdError> {
    let active_inputs: [bool; 4] = active_inputs.try_into().map_err(|_| {
        semantic_internal(
            role,
            format!(
                "lu_solve_prepared semantic transpose expected 4 active inputs, got {}",
                active_inputs.len()
            ),
        )
    })?;
    // Packed LU may be an active intermediate when `solve` lowers through
    // factorization. Pivot and parity slots remain non-cotangent-producing
    // residuals.
    Ok([active_inputs[0], false, false, active_inputs[3]])
}

/// Primal values of one prepared LU solve `op(A) x = b`.
struct SemanticPreparedSolve {
    op: &'static str,
    a: ProgramValue,
    packed_lu: ProgramValue,
    pivots: ProgramValue,
    solution: Option<ProgramValue>,
}

/// Cotangents `(gA, gB)` of a prepared LU solve `op(A) x = b`.
///
/// `gB = op(A)^{-H} gX` is one prepared solve against the saved factors with
/// both flags flipped, and `gA = -op(gB x^H)` reads the saved solution
/// (PyTorch `linalg_solve_backward`).
fn semantic_prepared_solve_transpose(
    builder: &mut SemanticProgramBuilder,
    primal: SemanticPreparedSolve,
    cotangent_outputs: &[AdValue],
    (a_active, b_active): (bool, bool),
    transpose_a: bool,
    conjugate_a: bool,
) -> Result<(AdValue, AdValue), SemanticAdError> {
    let Some(ct) = cotangent_outputs.first().copied().and_then(AdValue::value) else {
        return Ok((AdValue::Absent, AdValue::Absent));
    };
    if !a_active && !b_active {
        return Ok((AdValue::Absent, AdValue::Absent));
    }
    let rhs_cotangent = builder.add_extension(
        Arc::new(LinalgExtensionOp::new(LinalgOp::LuSolvePrepared {
            transpose_a: !transpose_a,
            conjugate_a: !conjugate_a,
        })),
        &[primal.a, primal.packed_lu, primal.pivots, ct],
    )?[0];
    let a_cotangent = if a_active {
        let solution = primal.solution.ok_or_else(|| {
            semantic_internal(
                SemanticAdRuleRole::LinearTranspose,
                format!("{} transpose requires its primal solution", primal.op),
            )
        })?;
        let rank = builder.value_metadata(primal.a)?.shape().len();
        let matrix_cotangent = semantic_solve_matrix_cotangent(
            builder,
            rhs_cotangent,
            solution,
            true,
            transpose_a,
            rank,
        )?;
        AdValue::Value(if conjugate_a {
            conjugate_if_complex(builder, matrix_cotangent)?
        } else {
            matrix_cotangent
        })
    } else {
        AdValue::Absent
    };
    let b_cotangent = if b_active {
        AdValue::Value(rhs_cotangent)
    } else {
        AdValue::Absent
    };
    Ok((a_cotangent, b_cotangent))
}

fn semantic_linear_solve_transpose(
    primal_inputs: &[Option<ProgramValue>],
    primal_outputs: &[Option<ProgramValue>],
    primal_input_metadata: &[ProgramValueMetadata],
    request: &SemanticLinearTransposeRequest<'_>,
    builder: &mut SemanticProgramBuilder,
    is_plain_solve: bool,
    transpose_a: bool,
) -> Result<Box<[AdValue]>, SemanticAdError> {
    let cotangent_outputs = request.cotangent_outputs();
    let active_inputs = request.active_inputs();
    let role = SemanticAdRuleRole::LinearTranspose;
    let op_name = if is_plain_solve {
        "solve"
    } else {
        "full_piv_lu_solve"
    };
    if primal_inputs.len() != 2
        || primal_outputs.len() != 1
        || primal_input_metadata.len() != 2
        || cotangent_outputs.len() != 1
        || active_inputs.len() != 2
    {
        return Err(semantic_internal(
            role,
            format!("{op_name} semantic transpose received malformed arity"),
        ));
    }
    let Some(ct) = cotangent_outputs.first().copied().and_then(AdValue::value) else {
        return Ok(vec![AdValue::Absent; 2].into_boxed_slice());
    };
    let mut result = vec![AdValue::Absent; 2];
    if !active_inputs[0] && !active_inputs[1] {
        return Ok(result.into_boxed_slice());
    }
    let matrix_shape = primal_input_metadata[0].shape();
    let matrix_rank = matrix_shape.len();
    let rhs_rank = primal_input_metadata[1].shape().len();
    if matrix_rank < 2 || rhs_rank < 2 {
        return Err(semantic_internal(
            role,
            format!("{op_name} semantic transpose expects matrix operands"),
        ));
    }
    if matrix_rank != rhs_rank {
        return Err(semantic_internal(
            role,
            format!("{op_name} semantic transpose expects equal-rank operands"),
        ));
    }
    if let (ShapeExtent::Exact(DimExpr::Const(rows)), ShapeExtent::Exact(DimExpr::Const(cols))) =
        (&matrix_shape[0], &matrix_shape[1])
        && rows != cols
    {
        return Err(semantic_internal(
            role,
            format!(
                "{op_name} semantic transpose expected square matrix operand, got {rows}x{cols}"
            ),
        ));
    }
    let primal_a = primal_inputs[0].ok_or_else(|| {
        semantic_internal(
            role,
            format!("{op_name} semantic transpose requires primal input 0"),
        )
    })?;
    let conjugated_a = conjugate_if_complex(builder, primal_a)?;
    let (adjoint_a, adjoint_op) = if is_plain_solve {
        let transposed = semantic_matrix_transpose(builder, conjugated_a, matrix_rank)?;
        (transposed, LinalgOp::Solve)
    } else {
        (
            conjugated_a,
            LinalgOp::FullPivLuSolve {
                transpose_a: !transpose_a,
            },
        )
    };
    let rhs_cotangent = builder.add_extension(
        Arc::new(LinalgExtensionOp::new(adjoint_op)),
        &[adjoint_a, ct],
    )?[0];
    if active_inputs[1] {
        result[1] = AdValue::Value(rhs_cotangent);
    }
    if active_inputs[0] {
        let solution = primal_outputs[0].ok_or_else(|| {
            semantic_internal(
                role,
                format!("{op_name} semantic transpose requires primal output 0"),
            )
        })?;
        let matrix_cotangent = semantic_solve_matrix_cotangent(
            builder,
            rhs_cotangent,
            solution,
            true,
            transpose_a,
            matrix_rank,
        )?;
        result[0] = AdValue::Value(matrix_cotangent);
    }
    Ok(result.into_boxed_slice())
}

#[allow(clippy::too_many_arguments)]
fn semantic_triangular_solve_transpose(
    primal_inputs: &[Option<ProgramValue>],
    primal_outputs: &[Option<ProgramValue>],
    primal_input_metadata: &[ProgramValueMetadata],
    cotangent_outputs: &[AdValue],
    active_inputs: &[bool],
    residual_mask: ResidualSpec,
    builder: &mut SemanticProgramBuilder,
    left_side: bool,
    lower: bool,
    transpose_a: bool,
    unit_diagonal: bool,
) -> Result<Box<[AdValue]>, SemanticAdError> {
    let role = SemanticAdRuleRole::LinearTranspose;
    if primal_inputs.len() != 2
        || primal_outputs.len() != 1
        || primal_input_metadata.len() != 2
        || cotangent_outputs.len() != 1
        || active_inputs.len() != 2
    {
        return Err(semantic_internal(
            role,
            "triangular_solve semantic transpose received malformed arity",
        ));
    }
    let Some(ct) = cotangent_outputs.first().copied().and_then(AdValue::value) else {
        return Ok(vec![AdValue::Absent; 2].into_boxed_slice());
    };

    let mut result = vec![AdValue::Absent; 2];
    if !active_inputs[0] && !active_inputs[1] {
        return Ok(result.into_boxed_slice());
    }

    let matrix_rank = primal_input_metadata[0].shape().len();
    let rhs_rank = primal_input_metadata[1].shape().len();
    if matrix_rank < 2 || rhs_rank < 2 {
        return Err(semantic_internal(
            role,
            "triangular_solve semantic transpose expects matrix operands",
        ));
    }
    if matrix_rank != rhs_rank {
        return Err(semantic_internal(
            role,
            "triangular_solve semantic transpose expects equal-rank operands",
        ));
    }

    let primal_a = primal_inputs[0].ok_or_else(|| {
        semantic_internal(
            role,
            "triangular_solve semantic transpose requires primal input 0",
        )
    })?;
    let conjugated_a = conjugate_if_complex(builder, primal_a)?;
    debug_assert!(
        residual_mask.declares_input(0),
        "linalg triangular_solve transpose read primal input 0 as a tensor operand but the \
         residual mask does not declare it; declare it in the linalg rule's residual mask"
    );
    let rhs_cotangent = builder.add_extension(
        Arc::new(LinalgExtensionOp::new(LinalgOp::TriangularSolve {
            left_side,
            lower,
            transpose_a: !transpose_a,
            unit_diagonal,
        })),
        &[conjugated_a, ct],
    )?[0];

    if active_inputs[1] {
        result[1] = AdValue::Value(rhs_cotangent);
    }
    if active_inputs[0] {
        debug_assert!(
            residual_mask.declares_output(0),
            "linalg triangular_solve transpose read primal output 0 as a tensor operand but the \
             residual mask does not declare it; declare it in the linalg rule's residual mask"
        );
        let primal_x = primal_outputs[0].ok_or_else(|| {
            semantic_internal(
                role,
                "triangular_solve semantic transpose requires primal output 0",
            )
        })?;
        let matrix_cotangent = semantic_solve_matrix_cotangent(
            builder,
            rhs_cotangent,
            primal_x,
            left_side,
            transpose_a,
            matrix_rank,
        )?;
        let k = if unit_diagonal {
            if lower {
                -1
            } else {
                1
            }
        } else {
            0
        };
        let projected = if lower {
            builder.add_op(CoreSemanticOp::Tril { k }, &[matrix_cotangent])?[0]
        } else {
            builder.add_op(CoreSemanticOp::Triu { k }, &[matrix_cotangent])?[0]
        };
        result[0] = AdValue::Value(projected);
    }

    Ok(result.into_boxed_slice())
}

fn semantic_linearized_transpose(
    linalg_op: LinalgOp,
    primal_inputs: &[Option<ProgramValue>],
    primal_outputs: &[Option<ProgramValue>],
    primal_input_metadata: &[ProgramValueMetadata],
    primal_output_metadata: &[ProgramValueMetadata],
    request: &SemanticLinearTransposeRequest<'_>,
    builder: &mut SemanticProgramBuilder,
) -> Result<Box<[AdValue]>, SemanticAdError> {
    let cotangent_outputs = request.cotangent_outputs();
    let active_inputs = request.active_inputs();
    let legacy = LegacyInvocation::from_optional(
        Some(linalg_op),
        primal_inputs,
        primal_outputs,
        primal_input_metadata,
        primal_output_metadata,
        &cotangent_outputs
            .iter()
            .map(|value| matches!(value, AdValue::Value(_)))
            .collect::<Vec<_>>(),
    );
    let tangent_inputs: Vec<_> = active_inputs
        .iter()
        .copied()
        .enumerate()
        .map(|(index, active)| active.then_some(index))
        .collect();
    let mut fragment = SemanticLinearFragmentBuilder::with_seed_count(primal_inputs.len());
    let tangent_outputs = LinalgAdRule
        .linearize(
            request.op(),
            &mut fragment,
            &legacy.input_keys,
            &legacy.output_keys,
            &tangent_inputs,
            &mut legacy.context.clone(),
        )
        .map_err(|error| legacy_error(SemanticAdRuleRole::LinearTranspose, error))?;
    fragment.transpose_linear_fragment(
        &tangent_outputs,
        cotangent_outputs,
        active_inputs,
        &legacy.external_values,
        &legacy.shape_sources,
        builder,
    )
}

struct ShapeSources {
    values: Vec<Option<ProgramValue>>,
    input_count: usize,
    op: Option<LinalgOp>,
}

impl ShapeSources {
    fn from_values(values: Vec<ProgramValue>) -> Self {
        let input_count = values.len();
        Self {
            values: values.into_iter().map(Some).collect(),
            input_count,
            op: None,
        }
    }

    fn from_optional(
        op: Option<LinalgOp>,
        primal_inputs: &[Option<ProgramValue>],
        primal_outputs: &[Option<ProgramValue>],
    ) -> Self {
        let mut values = Vec::with_capacity(primal_inputs.len() + primal_outputs.len());
        values.extend_from_slice(primal_inputs);
        values.extend_from_slice(primal_outputs);
        Self {
            values,
            input_count: primal_inputs.len(),
            op,
        }
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn get(&self, index: usize) -> Option<ProgramValue> {
        self.values.get(index).copied().flatten()
    }

    fn position(&self, target: ProgramValue) -> Option<usize> {
        self.values
            .iter()
            .position(|candidate| *candidate == Some(target))
    }

    /// Resolve a primal shape source `(input_idx, axis)` to an available
    /// declared `ProgramValue` and equivalent axis.
    ///
    /// When `input_idx == 0` is an undeclared primal matrix `A` for a
    /// decomposition whose residual mask retains only its factors, each axis
    /// of `A` maps identically to an axis of a declared factor output:
    /// `m` (axis 0) and batch axes (`>= 2`) match the left factor (`U`/`Q`/`L`/`V`),
    /// and `n` (axis 1) matches the right factor (`Vt`/`R`/`U`/`V`/`L`).
    fn resolve(&self, input_idx: usize, axis: usize) -> Option<(ProgramValue, usize)> {
        if let Some(value) = self.get(input_idx) {
            return Some((value, axis));
        }
        if input_idx != 0 {
            return None;
        }
        let outputs = self.values.get(self.input_count..)?;
        let fallback = match self.op? {
            LinalgOp::Cholesky => outputs.first().copied().flatten(),
            LinalgOp::Eigh { .. } | LinalgOp::Eig { .. } => outputs.get(1).copied().flatten(),
            LinalgOp::Svd { .. } => {
                if axis == 1 {
                    outputs.get(2).copied().flatten()
                } else {
                    outputs.first().copied().flatten()
                }
            }
            LinalgOp::Qr { .. } => {
                if axis == 1 {
                    outputs.get(1).copied().flatten()
                } else {
                    outputs.first().copied().flatten()
                }
            }
            LinalgOp::Lu | LinalgOp::FullPivLu => {
                if axis == 1 {
                    outputs.get(2).copied().flatten()
                } else {
                    outputs.get(1).copied().flatten()
                }
            }
            _ => None,
        };
        fallback.map(|value| (value, axis))
    }
}

struct LegacyInvocation {
    context: ShapeGuardContext,
    input_keys: Vec<ValueKey<StdTensorOp>>,
    output_keys: Vec<ValueKey<StdTensorOp>>,
    external_values: HashMap<ValueKey<StdTensorOp>, ProgramValue>,
    shape_sources: ShapeSources,
}

impl LegacyInvocation {
    fn new(
        primal_inputs: &[ProgramValue],
        primal_outputs: &[ProgramValue],
        active_outputs: &[bool],
        builder: &SemanticProgramBuilder,
    ) -> Result<Self, SemanticAdError> {
        let input_metadata: Vec<_> = primal_inputs
            .iter()
            .copied()
            .map(|value| builder.value_metadata(value).cloned())
            .collect::<Result<_, _>>()?;
        let output_metadata: Vec<_> = primal_outputs
            .iter()
            .copied()
            .map(|value| builder.value_metadata(value).cloned())
            .collect::<Result<_, _>>()?;
        let opt_inputs: Vec<_> = primal_inputs.iter().copied().map(Some).collect();
        let opt_outputs: Vec<_> = primal_outputs.iter().copied().map(Some).collect();
        Ok(Self::from_optional(
            None,
            &opt_inputs,
            &opt_outputs,
            &input_metadata,
            &output_metadata,
            active_outputs,
        ))
    }

    fn from_optional(
        op: Option<LinalgOp>,
        primal_inputs: &[Option<ProgramValue>],
        primal_outputs: &[Option<ProgramValue>],
        primal_input_metadata: &[ProgramValueMetadata],
        primal_output_metadata: &[ProgramValueMetadata],
        active_outputs: &[bool],
    ) -> Self {
        let values: Vec<Option<ProgramValue>> = primal_inputs
            .iter()
            .chain(primal_outputs)
            .copied()
            .collect();
        let metadata: Vec<ProgramValueMetadata> = primal_input_metadata
            .iter()
            .chain(primal_output_metadata)
            .cloned()
            .collect();
        let symbolic_inputs = synthetic_input_shapes(&metadata);
        let symbolic_input_refs: Vec<_> = symbolic_inputs.iter().map(Vec::as_slice).collect();
        let mut context = ShapeGuardContext::default();
        let mut external_values = HashMap::new();
        let keys: Vec<_> = values
            .iter()
            .copied()
            .zip(&metadata)
            .zip(1_u64..)
            .map(|((value, meta), id)| {
                let key = ValueKey::Input(TensorInputKey::User { id });
                context.insert_metadata(key.clone(), legacy_metadata(meta, &symbolic_input_refs));
                if let Some(value) = value {
                    external_values.insert(key.clone(), value);
                }
                key
            })
            .collect();
        let input_count = primal_inputs.len();
        let input_keys = keys[..input_count].to_vec();
        let output_keys = keys[input_count..].to_vec();
        let active_values: HashSet<_> = output_keys
            .iter()
            .zip(active_outputs)
            .filter(|(_, active)| **active)
            .map(|(key, _)| key.clone())
            .collect();
        context = context.with_linearize_active_values(Arc::new(active_values));
        Self {
            context,
            input_keys,
            output_keys,
            external_values,
            shape_sources: ShapeSources::from_optional(op, primal_inputs, primal_outputs),
        }
    }
}

fn legacy_metadata(metadata: &ProgramValueMetadata, input_shapes: &[&[SymDim]]) -> TensorMeta {
    let extents = metadata
        .shape()
        .iter()
        .cloned()
        .map(|extent| extent.map(|dim| SymDim::from_dim_expr(&dim, input_shapes)))
        .collect();
    TensorMeta::with_extents(metadata.dtype(), extents)
}

fn synthetic_input_shapes(metadata: &[ProgramValueMetadata]) -> Vec<Vec<SymDim>> {
    let mut ranks = Vec::<usize>::new();
    for expression in metadata
        .iter()
        .flat_map(ProgramValueMetadata::shape)
        .filter_map(ShapeExtent::bound_expr)
    {
        collect_input_ranks(expression, &mut ranks);
    }
    ranks
        .into_iter()
        .zip(1_u64..)
        .map(|(rank, id)| {
            (0..rank)
                .map(|axis| SymDim::tensor_axis(id, axis))
                .collect()
        })
        .collect()
}

fn collect_input_ranks(expression: &DimExpr, ranks: &mut Vec<usize>) {
    match expression {
        DimExpr::Const(_) => {}
        DimExpr::InputDim { input_idx, axis } => {
            if ranks.len() <= *input_idx {
                ranks.resize(*input_idx + 1, 0);
            }
            ranks[*input_idx] = ranks[*input_idx].max(*axis + 1);
        }
        DimExpr::Add(lhs, rhs)
        | DimExpr::Sub(lhs, rhs)
        | DimExpr::Mul(lhs, rhs)
        | DimExpr::FloorDiv(lhs, rhs)
        | DimExpr::Min(lhs, rhs)
        | DimExpr::Max(lhs, rhs) => {
            collect_input_ranks(lhs, ranks);
            collect_input_ranks(rhs, ranks);
        }
    }
}

#[derive(Clone, Debug)]
enum SemanticLinearFragmentOp {
    Core(CoreSemanticOp),
    Extension(Arc<dyn tenferro_ad::extension::ExtensionOp>),
    Unsupported(String),
}

#[derive(Clone)]
enum SemanticLinearFragmentInput {
    External(ValueKey<StdTensorOp>),
    Local(LocalValueId),
}

impl From<ValueRef<StdTensorOp>> for SemanticLinearFragmentInput {
    fn from(value: ValueRef<StdTensorOp>) -> Self {
        match value {
            ValueRef::External(key) => Self::External(key),
            ValueRef::Local(local) => Self::Local(local),
        }
    }
}

struct SemanticLinearFragmentOperation {
    operation: SemanticLinearFragmentOp,
    inputs: Vec<SemanticLinearFragmentInput>,
    role: OperationRole,
    outputs: Vec<LocalValueId>,
}

fn semantic_linear_fragment_op(operation: &StdTensorOp) -> SemanticLinearFragmentOp {
    match operation {
        StdTensorOp::Extension(extension) => {
            SemanticLinearFragmentOp::Extension(Arc::clone(extension))
        }
        core => CoreSemanticOp::try_from(core).map_or_else(
            |_| SemanticLinearFragmentOp::Unsupported(format!("{core:?}")),
            SemanticLinearFragmentOp::Core,
        ),
    }
}

struct SemanticRuleBuilder<'a, 'builder> {
    next_local: usize,
    locals: Vec<Option<ProgramValue>>,
    external_values: &'a HashMap<ValueKey<StdTensorOp>, ProgramValue>,
    shape_sources: &'a ShapeSources,
    builder: &'builder mut SemanticProgramBuilder,
    role: SemanticAdRuleRole,
    error: Option<SemanticAdError>,
}

impl<'a, 'builder> SemanticRuleBuilder<'a, 'builder> {
    fn with_seeds(
        seeds: &[Option<ProgramValue>],
        external_values: &'a HashMap<ValueKey<StdTensorOp>, ProgramValue>,
        shape_sources: &'a ShapeSources,
        builder: &'builder mut SemanticProgramBuilder,
        role: SemanticAdRuleRole,
    ) -> Self {
        Self {
            next_local: seeds.len(),
            locals: seeds.to_vec(),
            external_values,
            shape_sources,
            builder,
            role,
            error: None,
        }
    }

    fn finish(self) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
        if let Some(error) = self.error {
            Err(error)
        } else {
            Ok(self.locals)
        }
    }
}

impl PrimitiveRuleBuilder for SemanticRuleBuilder<'_, '_> {
    fn add_operation(
        &mut self,
        operation: StdTensorOp,
        inputs: Vec<ValueRef<StdTensorOp>>,
        _role: OperationRole,
    ) -> Vec<LocalValueId> {
        let output_count = GraphOperation::output_count(&operation);
        let outputs: Vec<_> = (self.next_local..self.next_local + output_count).collect();
        self.next_local += output_count;
        self.locals.resize(self.next_local, None);
        if self.error.is_none() {
            let fragment_op = semantic_linear_fragment_op(&operation);
            let fragment_inputs: Vec<_> = inputs.into_iter().map(Into::into).collect();
            let emitted = resolve_semantic_linear_fragment_inputs(
                &fragment_inputs,
                self.external_values,
                &self.locals,
                self.role,
            )
            .and_then(|resolved| {
                emit_semantic_linear_fragment_operation(
                    &fragment_op,
                    &resolved,
                    self.shape_sources,
                    self.builder,
                    None,
                    self.role,
                )
            });
            match emitted {
                Ok(values) => {
                    if values.len() != outputs.len() {
                        self.error = Some(semantic_internal(
                            self.role,
                            format!(
                                "semantic linalg AD operation emitted {} outputs for {} slots",
                                values.len(),
                                outputs.len()
                            ),
                        ));
                    } else {
                        for (local, value) in outputs.iter().copied().zip(values.iter().copied()) {
                            self.locals[local] = Some(value);
                        }
                    }
                }
                Err(error) => {
                    self.error = Some(error);
                }
            }
        }
        outputs
    }
}

/// Op-local semantic linear fragment used by the manifest's
/// `LinearizeThenTranspose` route. General linalg decomposition VJPs remain
/// derived by transposing their emitted linearization, but the fragment stores
/// semantic core ops or extension payloads instead of replaying legacy
/// `StdTensorOp` graphs into the destination builder.
struct SemanticLinearFragmentBuilder {
    seed_count: usize,
    next_local: usize,
    operations: Vec<SemanticLinearFragmentOperation>,
}

impl SemanticLinearFragmentBuilder {
    fn with_seed_count(seed_count: usize) -> Self {
        Self {
            seed_count,
            next_local: seed_count,
            operations: Vec::new(),
        }
    }

    fn transpose_linear_fragment(
        &self,
        tangent_outputs: &[Option<LocalValueId>],
        cotangent_outputs: &[AdValue],
        active_inputs: &[bool],
        external_values: &HashMap<ValueKey<StdTensorOp>, ProgramValue>,
        shape_sources: &ShapeSources,
        builder: &mut SemanticProgramBuilder,
    ) -> Result<Box<[AdValue]>, SemanticAdError> {
        let role = SemanticAdRuleRole::LinearTranspose;
        let mut fixed_ops = FixedCoreOps::default();
        let fixed_locals = self.emit_fixed_primal_ops(
            external_values,
            shape_sources,
            builder,
            &mut fixed_ops,
            role,
        )?;
        let mut cotangents = HashMap::<LocalValueId, ProgramValue>::new();
        for (tangent, cotangent) in tangent_outputs
            .iter()
            .copied()
            .zip(cotangent_outputs.iter().copied())
        {
            if let (Some(tangent), AdValue::Value(cotangent)) = (tangent, cotangent) {
                accumulate_local_cotangent(builder, &mut cotangents, tangent, cotangent)?;
            }
        }
        for operation in self.operations.iter().rev() {
            let Some(active_mask) = linear_active_mask(&operation.role) else {
                continue;
            };
            if !active_mask.iter().any(|active| *active) {
                continue;
            }
            let output_cotangents: Vec<_> = operation
                .outputs
                .iter()
                .map(|output| cotangents.remove(output))
                .collect();
            if output_cotangents.iter().all(Option::is_none) {
                continue;
            }
            let context = SemanticLinearFragmentTransposeContext {
                fragment: self,
                external_values,
                fixed_locals: &fixed_locals,
                shape_sources,
                role,
            };
            let input_cotangents = transpose_semantic_linear_fragment_operation(
                operation,
                &output_cotangents,
                active_mask,
                &context,
                builder,
                &mut fixed_ops,
            )?;
            for ((input, active), cotangent) in operation
                .inputs
                .iter()
                .zip(active_mask)
                .zip(input_cotangents)
            {
                if !active {
                    continue;
                }
                let (SemanticLinearFragmentInput::Local(input), Some(cotangent)) =
                    (input, cotangent)
                else {
                    return Err(semantic_internal(
                        role,
                        "linear linalg fragment has a non-local active input",
                    ));
                };
                accumulate_local_cotangent(builder, &mut cotangents, *input, cotangent)?;
            }
        }
        Ok(active_inputs
            .iter()
            .copied()
            .enumerate()
            .map(|(input, active)| {
                if active {
                    cotangents
                        .remove(&input)
                        .map_or(AdValue::Absent, AdValue::Value)
                } else {
                    AdValue::Absent
                }
            })
            .collect())
    }

    fn emit_fixed_primal_ops(
        &self,
        external_values: &HashMap<ValueKey<StdTensorOp>, ProgramValue>,
        shape_sources: &ShapeSources,
        builder: &mut SemanticProgramBuilder,
        fixed_ops: &mut FixedCoreOps,
        role: SemanticAdRuleRole,
    ) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
        let mut locals = vec![None; self.next_local];
        for operation in &self.operations {
            if linear_active_mask(&operation.role)
                .is_some_and(|mask| mask.iter().any(|active| *active))
            {
                continue;
            }
            let inputs = resolve_semantic_linear_fragment_inputs(
                &operation.inputs,
                external_values,
                &locals,
                role,
            )?;
            let outputs = emit_semantic_linear_fragment_operation(
                &operation.operation,
                &inputs,
                shape_sources,
                builder,
                Some(&mut *fixed_ops),
                role,
            )?;
            for (local, value) in operation
                .outputs
                .iter()
                .copied()
                .zip(outputs.iter().copied())
            {
                locals[local] = Some(value);
            }
        }
        Ok(locals)
    }
}

impl PrimitiveRuleBuilder for SemanticLinearFragmentBuilder {
    fn add_operation(
        &mut self,
        operation: StdTensorOp,
        inputs: Vec<ValueRef<StdTensorOp>>,
        role: OperationRole,
    ) -> Vec<LocalValueId> {
        let output_count = GraphOperation::output_count(&operation);
        let outputs: Vec<_> = (self.next_local..self.next_local + output_count).collect();
        self.next_local += output_count;
        self.operations.push(SemanticLinearFragmentOperation {
            operation: semantic_linear_fragment_op(&operation),
            inputs: inputs.into_iter().map(Into::into).collect(),
            role,
            outputs: outputs.clone(),
        });
        outputs
    }
}

fn linear_active_mask(role: &OperationRole) -> Option<&[bool]> {
    match role {
        OperationRole::Primary => None,
        OperationRole::Linearized { active_mask } => Some(active_mask),
    }
}

/// Core operations one linear-transpose call has emitted on fixed (primal)
/// values, so a structurally identical request reuses the earlier value.
///
/// A rule's linearization and the generic pullback of its matrix products both
/// emit transposes of the same fixed factors: `linearize_eigh_values` builds
/// `V^H` and `V^T` from one `V`, and `transpose_matrix_dot` adjoints the fixed
/// operand again. Every core semantic operation is pure, so reusing an equal
/// `(op, inputs)` result is exact. Scope is one transpose call: values emitted
/// for different extension operations are never shared through this memo.
#[derive(Default)]
struct FixedCoreOps {
    emitted: Vec<FixedCoreOp>,
}

struct FixedCoreOp {
    op: CoreSemanticOp,
    inputs: Box<[ProgramValue]>,
    outputs: Box<[ProgramValue]>,
}

impl FixedCoreOps {
    fn add_op(
        &mut self,
        builder: &mut SemanticProgramBuilder,
        op: CoreSemanticOp,
        inputs: &[ProgramValue],
    ) -> Result<Box<[ProgramValue]>, SemanticAdError> {
        if let Some(emitted) = self
            .emitted
            .iter()
            .find(|emitted| emitted.op == op && *emitted.inputs == *inputs)
        {
            return Ok(emitted.outputs.clone());
        }
        let outputs = builder.add_op(op.clone(), inputs)?;
        self.emitted.push(FixedCoreOp {
            op,
            inputs: inputs.into(),
            outputs: outputs.clone(),
        });
        Ok(outputs)
    }

    /// Adjoint of a fixed matrix operand. A real `x` that this memo produced as
    /// the leading-axes transpose of `y` adjoints back to `y` itself instead of
    /// a second transpose.
    fn matrix_adjoint(
        &mut self,
        builder: &mut SemanticProgramBuilder,
        value: ProgramValue,
        rank: usize,
    ) -> Result<ProgramValue, SemanticAdError> {
        let mut perm: Vec<_> = (0..rank).collect();
        perm.swap(0, 1);
        let complex = matches!(
            builder.value_metadata(value)?.dtype(),
            tenferro_tensor::DType::C32 | tenferro_tensor::DType::C64
        );
        if !complex
            && let Some(source) = self.emitted.iter().find_map(|emitted| {
                match (&emitted.op, &*emitted.inputs, &*emitted.outputs) {
                    (CoreSemanticOp::Transpose { perm: emitted_perm }, [source], [output])
                        if *output == value && *emitted_perm == perm =>
                    {
                        Some(*source)
                    }
                    _ => None,
                }
            })
        {
            return Ok(source);
        }
        let value = if complex {
            self.add_op(builder, CoreSemanticOp::Conj, &[value])?[0]
        } else {
            value
        };
        Ok(self.add_op(builder, CoreSemanticOp::Transpose { perm }, &[value])?[0])
    }
}

struct SemanticLinearFragmentTransposeContext<'a> {
    fragment: &'a SemanticLinearFragmentBuilder,
    external_values: &'a HashMap<ValueKey<StdTensorOp>, ProgramValue>,
    fixed_locals: &'a [Option<ProgramValue>],
    shape_sources: &'a ShapeSources,
    role: SemanticAdRuleRole,
}

fn resolve_semantic_linear_fragment_inputs(
    inputs: &[SemanticLinearFragmentInput],
    external_values: &HashMap<ValueKey<StdTensorOp>, ProgramValue>,
    locals: &[Option<ProgramValue>],
    role: SemanticAdRuleRole,
) -> Result<Vec<ProgramValue>, SemanticAdError> {
    inputs
        .iter()
        .map(|input| match input {
            SemanticLinearFragmentInput::External(key) => external_values.get(key).copied(),
            SemanticLinearFragmentInput::Local(local) => locals.get(*local).copied().flatten(),
        })
        .collect::<Option<_>>()
        .ok_or_else(|| {
            semantic_internal(
                role,
                "semantic linalg linear fragment references an unavailable fixed value",
            )
        })
}

fn emit_semantic_linear_fragment_operation(
    operation: &SemanticLinearFragmentOp,
    inputs: &[ProgramValue],
    shape_sources: &ShapeSources,
    builder: &mut SemanticProgramBuilder,
    fixed_ops: Option<&mut FixedCoreOps>,
    role: SemanticAdRuleRole,
) -> Result<Box<[ProgramValue]>, SemanticAdError> {
    match operation {
        SemanticLinearFragmentOp::Extension(extension) => {
            Ok(builder.add_extension(Arc::clone(extension), inputs)?)
        }
        SemanticLinearFragmentOp::Core(core) => {
            let fragment_core = core.clone();
            let (core, inputs) =
                localize_shape_expressions(core.clone(), inputs, shape_sources, builder, role)
                    .map_err(|error| match error {
                        SemanticAdError::Invariant {
                            family_id,
                            role,
                            message,
                        } => SemanticAdError::Invariant {
                            family_id,
                            role,
                            message: format!(
                                "{message}; linear fragment operation {fragment_core:?}"
                            ),
                        },
                        other => other,
                    })?;
            match fixed_ops {
                Some(fixed_ops) => fixed_ops.add_op(builder, core, &inputs),
                None => Ok(builder.add_op(core, &inputs)?),
            }
        }
        SemanticLinearFragmentOp::Unsupported(operation) => Err(semantic_internal(
            role,
            format!("linalg AD emitted a non-semantic standard operation {operation}"),
        )),
    }
}

fn localize_shape_expressions(
    operation: CoreSemanticOp,
    data_inputs: &[ProgramValue],
    shape_sources: &ShapeSources,
    builder: &SemanticProgramBuilder,
    role: SemanticAdRuleRole,
) -> Result<(CoreSemanticOp, Vec<ProgramValue>), SemanticAdError> {
    let mut inputs = data_inputs.to_vec();
    let operation = match operation {
        CoreSemanticOp::Reshape { to_shape } => CoreSemanticOp::Reshape {
            to_shape: localize_dims(
                &to_shape,
                data_inputs,
                shape_sources,
                1,
                &mut inputs,
                builder,
                role,
            )?,
        },
        CoreSemanticOp::BroadcastInDim { shape, dims } => CoreSemanticOp::BroadcastInDim {
            shape: localize_dims(
                &shape,
                data_inputs,
                shape_sources,
                1,
                &mut inputs,
                builder,
                role,
            )?,
            dims,
        },
        CoreSemanticOp::GatherDynamicSliceSizes {
            offset_dims,
            collapsed_slice_dims,
            start_index_map,
            index_vector_dim,
            slice_sizes,
        } => CoreSemanticOp::GatherDynamicSliceSizes {
            offset_dims,
            collapsed_slice_dims,
            start_index_map,
            index_vector_dim,
            slice_sizes: localize_dims(
                &slice_sizes,
                data_inputs,
                shape_sources,
                2,
                &mut inputs,
                builder,
                role,
            )?,
        },
        other => other,
    };
    Ok((operation, inputs))
}

fn localize_dims(
    dims: &[DimExpr],
    data_inputs: &[ProgramValue],
    shape_sources: &ShapeSources,
    fixed_data_arity: usize,
    operation_inputs: &mut Vec<ProgramValue>,
    builder: &SemanticProgramBuilder,
    role: SemanticAdRuleRole,
) -> Result<Vec<DimExpr>, SemanticAdError> {
    dims.iter()
        .map(|dim| {
            localize_dim(
                dim,
                data_inputs,
                shape_sources,
                fixed_data_arity,
                operation_inputs,
                builder,
                role,
            )
        })
        .collect()
}

fn localize_dim(
    dim: &DimExpr,
    data_inputs: &[ProgramValue],
    shape_sources: &ShapeSources,
    fixed_data_arity: usize,
    operation_inputs: &mut Vec<ProgramValue>,
    builder: &SemanticProgramBuilder,
    role: SemanticAdRuleRole,
) -> Result<DimExpr, SemanticAdError> {
    let binary = |lhs: &DimExpr,
                  rhs: &DimExpr,
                  constructor: fn(Box<DimExpr>, Box<DimExpr>) -> DimExpr,
                  operation_inputs: &mut Vec<ProgramValue>|
     -> Result<DimExpr, SemanticAdError> {
        Ok(constructor(
            Box::new(localize_dim(
                lhs,
                data_inputs,
                shape_sources,
                fixed_data_arity,
                operation_inputs,
                builder,
                role,
            )?),
            Box::new(localize_dim(
                rhs,
                data_inputs,
                shape_sources,
                fixed_data_arity,
                operation_inputs,
                builder,
                role,
            )?),
        ))
    };
    match dim {
        DimExpr::Const(value) => Ok(DimExpr::Const(*value)),
        DimExpr::InputDim { input_idx, axis } => {
            // Legacy linalg rules express shape dimensions in invocation
            // coordinates. Shape-aware primitive helpers append explicit
            // shape operands after the primitive's fixed data operands and
            // remap their dimensions into those local operand coordinates.
            // Keep those two coordinate spaces distinct; rank compatibility
            // cannot disambiguate them.
            let (source, resolved_axis) = if *input_idx >= fixed_data_arity {
                data_inputs
                    .get(*input_idx)
                    .copied()
                    .map(|value| (value, *axis))
                    .or_else(|| shape_sources.resolve(*input_idx, *axis))
            } else {
                shape_sources.resolve(*input_idx, *axis)
            }
            .ok_or_else(|| {
                semantic_internal(
                    role,
                    format!(
                        "linalg AD symbolic shape input {input_idx} is out of bounds for {} operation inputs and {} primal shape sources",
                        data_inputs.len(),
                        shape_sources.len()
                    ),
                )
            })?;
            let rank = builder.value_metadata(source)?.shape().len();
            if resolved_axis >= rank {
                return Err(semantic_internal(
                    role,
                    format!(
                        "linalg AD symbolic shape axis {resolved_axis} is out of bounds for source rank {rank}"
                    ),
                ));
            }
            let input_idx = operation_inputs
                .iter()
                .position(|value| *value == source)
                .unwrap_or_else(|| {
                    operation_inputs.push(source);
                    operation_inputs.len() - 1
                });
            debug_assert!(
                input_idx < data_inputs.len() + shape_sources.len(),
                "localized shape source must be an operation input"
            );
            Ok(DimExpr::InputDim {
                input_idx,
                axis: resolved_axis,
            })
        }
        DimExpr::Add(lhs, rhs) => binary(lhs, rhs, DimExpr::Add, operation_inputs),
        DimExpr::Sub(lhs, rhs) => binary(lhs, rhs, DimExpr::Sub, operation_inputs),
        DimExpr::Mul(lhs, rhs) => binary(lhs, rhs, DimExpr::Mul, operation_inputs),
        DimExpr::FloorDiv(lhs, rhs) => binary(lhs, rhs, DimExpr::FloorDiv, operation_inputs),
        DimExpr::Min(lhs, rhs) => binary(lhs, rhs, DimExpr::Min, operation_inputs),
        DimExpr::Max(lhs, rhs) => binary(lhs, rhs, DimExpr::Max, operation_inputs),
    }
}

fn transpose_semantic_linear_fragment_operation(
    operation: &SemanticLinearFragmentOperation,
    cotangent_outputs: &[Option<ProgramValue>],
    active_mask: &[bool],
    context: &SemanticLinearFragmentTransposeContext<'_>,
    builder: &mut SemanticProgramBuilder,
    fixed_ops: &mut FixedCoreOps,
) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
    let Some(cotangent) = cotangent_outputs.first().copied().flatten() else {
        return Ok(vec![None; operation.inputs.len()]);
    };
    let fixed = |index: usize| {
        if active_mask.get(index).copied().unwrap_or(false) {
            None
        } else {
            match operation.inputs.get(index) {
                Some(SemanticLinearFragmentInput::External(key)) => {
                    context.external_values.get(key).copied()
                }
                Some(SemanticLinearFragmentInput::Local(local)) => {
                    context.fixed_locals.get(*local).copied().flatten()
                }
                None => None,
            }
        }
    };
    let unary = |value| Ok(vec![Some(value)]);
    match &operation.operation {
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Add) => Ok(active_mask
            .iter()
            .map(|active| active.then_some(cotangent))
            .collect()),
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Sub) => {
            let rhs = builder.add_op(CoreSemanticOp::Neg, &[cotangent])?[0];
            Ok(vec![
                active_mask[0].then_some(cotangent),
                active_mask[1].then_some(rhs),
            ])
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Neg) => {
            let value = builder.add_op(CoreSemanticOp::Neg, &[cotangent])?[0];
            unary(value)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Conj) => {
            let value = builder.add_op(CoreSemanticOp::Conj, &[cotangent])?[0];
            unary(value)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Mul) => {
            transpose_mul(cotangent, active_mask, &fixed, builder, context.role)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::DotGeneral { config }) => {
            transpose_matrix_dot(
                cotangent,
                config,
                active_mask,
                &fixed,
                builder,
                fixed_ops,
                context.role,
            )
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::ReduceSum { axes }) => {
            transpose_reduce_sum(context, operation, cotangent, axes, active_mask, builder)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Transpose { perm }) => {
            let mut inverse = vec![0; perm.len()];
            for (output_axis, input_axis) in perm.iter().copied().enumerate() {
                inverse[input_axis] = output_axis;
            }
            let value =
                builder.add_op(CoreSemanticOp::Transpose { perm: inverse }, &[cotangent])?[0];
            unary(value)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Convert { from, to }) => {
            let value = builder.add_op(
                CoreSemanticOp::Convert {
                    from: *to,
                    to: *from,
                },
                &[cotangent],
            )?[0];
            unary(value)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::ExtractDiag { axis_a, axis_b }) => {
            let value = builder.add_op(
                CoreSemanticOp::EmbedDiag {
                    axis_a: *axis_a,
                    axis_b: *axis_b,
                },
                &[cotangent],
            )?[0];
            unary(value)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::EmbedDiag { axis_a, axis_b }) => {
            let value = builder.add_op(
                CoreSemanticOp::ExtractDiag {
                    axis_a: *axis_a,
                    axis_b: *axis_b,
                },
                &[cotangent],
            )?[0];
            unary(value)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Tril { k }) => {
            let value = builder.add_op(CoreSemanticOp::Tril { k: *k }, &[cotangent])?[0];
            unary(value)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Triu { k }) => {
            let value = builder.add_op(CoreSemanticOp::Triu { k: *k }, &[cotangent])?[0];
            unary(value)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Slice(config)) => {
            transpose_slice(context, operation, cotangent, config, active_mask, builder)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Pad(config)) => {
            transpose_pad(context, operation, cotangent, config, active_mask, builder)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Concatenate { axis, input_count }) => {
            transpose_concatenate(
                context,
                operation,
                cotangent,
                *axis,
                *input_count,
                active_mask,
                builder,
            )
        }
        SemanticLinearFragmentOp::Extension(extension) => transpose_linalg_extension(
            extension.as_ref(),
            operation,
            cotangent,
            active_mask,
            context.external_values,
            context.fixed_locals,
            builder,
        ),
        SemanticLinearFragmentOp::Unsupported(operation) => Err(semantic_internal(
            context.role,
            format!("unsupported linear linalg fragment operation {operation}"),
        )),
        other => Err(semantic_internal(
            context.role,
            format!("unsupported linear linalg fragment operation {other:?}"),
        )),
    }
}

fn transpose_slice(
    context: &SemanticLinearFragmentTransposeContext<'_>,
    operation: &SemanticLinearFragmentOperation,
    cotangent: ProgramValue,
    config: &SliceConfig,
    active_mask: &[bool],
    builder: &mut SemanticProgramBuilder,
) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
    if operation.inputs.len() != 1 || active_mask.len() != 1 {
        return Err(semantic_internal(
            context.role,
            "linear slice fragment has malformed arity",
        ));
    }
    if !active_mask[0] {
        return Ok(vec![None]);
    }
    let input_shape = resolve_fragment_concrete_shape(
        context,
        &operation.inputs[0],
        builder,
        "linear slice fragment requires a concrete input shape",
    )?;
    let rank = input_shape.len();
    if config.starts.len() != rank || config.limits.len() != rank || config.strides.len() != rank {
        return Err(semantic_internal(
            context.role,
            "linear slice config rank does not match its input rank",
        ));
    }
    let mut edge_padding_low = Vec::with_capacity(rank);
    let mut edge_padding_high = Vec::with_capacity(rank);
    let mut interior_padding = Vec::with_capacity(rank);
    for (axis, input_extent) in input_shape.iter().copied().enumerate() {
        let start = config.starts[axis];
        let limit = config.limits[axis];
        let stride = config.strides[axis];
        if stride == 0 || start > limit || limit > input_extent {
            return Err(semantic_internal(
                context.role,
                "linear slice config is invalid for its concrete input shape",
            ));
        }
        let selected_len = if limit == start {
            0
        } else {
            (limit - start).div_ceil(stride)
        };
        let covered = if selected_len == 0 {
            0
        } else {
            (selected_len - 1)
                .checked_mul(stride)
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| {
                    semantic_internal(context.role, "linear slice inverse padding overflowed")
                })?
        };
        edge_padding_low.push(i64::try_from(start).map_err(|_| {
            semantic_internal(context.role, "linear slice start does not fit in i64")
        })?);
        edge_padding_high.push(i64::try_from(input_extent - start - covered).map_err(|_| {
            semantic_internal(
                context.role,
                "linear slice high padding does not fit in i64",
            )
        })?);
        interior_padding.push(i64::try_from(stride - 1).map_err(|_| {
            semantic_internal(
                context.role,
                "linear slice interior padding does not fit in i64",
            )
        })?);
    }
    let value = builder.add_op(
        CoreSemanticOp::Pad(PadConfig {
            edge_padding_low,
            edge_padding_high,
            interior_padding,
        }),
        &[cotangent],
    )?[0];
    Ok(vec![Some(value)])
}

fn transpose_pad(
    context: &SemanticLinearFragmentTransposeContext<'_>,
    operation: &SemanticLinearFragmentOperation,
    cotangent: ProgramValue,
    config: &PadConfig,
    active_mask: &[bool],
    builder: &mut SemanticProgramBuilder,
) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
    if operation.inputs.len() != 1 || active_mask.len() != 1 {
        return Err(semantic_internal(
            context.role,
            "linear pad fragment has malformed arity",
        ));
    }
    if !active_mask[0] {
        return Ok(vec![None]);
    }
    let input_shape = resolve_fragment_concrete_shape(
        context,
        &operation.inputs[0],
        builder,
        "linear pad fragment requires a concrete input shape",
    )?;
    let rank = input_shape.len();
    if config.edge_padding_low.len() != rank
        || config.edge_padding_high.len() != rank
        || config.interior_padding.len() != rank
    {
        return Err(semantic_internal(
            context.role,
            "linear pad config rank does not match its input rank",
        ));
    }
    let mut starts = Vec::with_capacity(rank);
    let mut limits = Vec::with_capacity(rank);
    let mut strides = Vec::with_capacity(rank);
    let mut edge_padding_low = Vec::with_capacity(rank);
    let mut edge_padding_high = Vec::with_capacity(rank);
    for (axis, input_extent) in input_shape.iter().copied().enumerate() {
        let input_extent_i = input_extent as i128;
        let low = i128::from(config.edge_padding_low[axis]);
        let high = i128::from(config.edge_padding_high[axis]);
        let interior = i128::from(config.interior_padding[axis]);
        if interior < 0 {
            return Err(semantic_internal(
                context.role,
                "negative interior padding has no linear transpose",
            ));
        }
        let stride = interior + 1;
        let base = if input_extent == 0 {
            0
        } else {
            (input_extent_i - 1) * stride + 1
        };
        let output_extent = low + high + base;
        if output_extent < 0 {
            return Err(semantic_internal(
                context.role,
                "linear pad output extent is negative",
            ));
        }
        let ceil_div =
            |num: i128, den: i128| num.div_euclid(den) + i128::from(num.rem_euclid(den) != 0);
        let first_kept = if low < 0 { ceil_div(-low, stride) } else { 0 };
        let first_dropped_after = ceil_div(output_extent - low, stride);
        let start_index = first_kept.clamp(0, input_extent_i);
        let end_index = first_dropped_after
            .clamp(0, input_extent_i)
            .max(start_index);
        let (slice_start, slice_limit) = if end_index > start_index {
            (
                low + start_index * stride,
                low + (end_index - 1) * stride + 1,
            )
        } else {
            let empty = (low + start_index * stride).clamp(0, output_extent);
            (empty, empty)
        };
        if !(0 <= slice_start && slice_start <= slice_limit && slice_limit <= output_extent) {
            return Err(semantic_internal(
                context.role,
                "linear pad transpose produced an invalid slice",
            ));
        }
        starts.push(usize::try_from(slice_start).map_err(|_| {
            semantic_internal(context.role, "linear pad slice start does not fit in usize")
        })?);
        limits.push(usize::try_from(slice_limit).map_err(|_| {
            semantic_internal(context.role, "linear pad slice limit does not fit in usize")
        })?);
        strides.push(usize::try_from(stride).map_err(|_| {
            semantic_internal(
                context.role,
                "linear pad slice stride does not fit in usize",
            )
        })?);
        edge_padding_low.push(i64::try_from(start_index).map_err(|_| {
            semantic_internal(context.role, "linear pad low padding does not fit in i64")
        })?);
        edge_padding_high.push(i64::try_from(input_extent_i - end_index).map_err(|_| {
            semantic_internal(context.role, "linear pad high padding does not fit in i64")
        })?);
    }
    let sliced = builder.add_op(
        CoreSemanticOp::Slice(SliceConfig {
            starts,
            limits,
            strides,
        }),
        &[cotangent],
    )?[0];
    let value = if edge_padding_low.iter().all(|padding| *padding == 0)
        && edge_padding_high.iter().all(|padding| *padding == 0)
    {
        sliced
    } else {
        builder.add_op(
            CoreSemanticOp::Pad(PadConfig {
                edge_padding_low,
                edge_padding_high,
                interior_padding: vec![0; rank],
            }),
            &[sliced],
        )?[0]
    };
    Ok(vec![Some(value)])
}

fn transpose_concatenate(
    context: &SemanticLinearFragmentTransposeContext<'_>,
    operation: &SemanticLinearFragmentOperation,
    cotangent: ProgramValue,
    axis: usize,
    input_count: usize,
    active_mask: &[bool],
    builder: &mut SemanticProgramBuilder,
) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
    if operation.inputs.len() != input_count || active_mask.len() != input_count {
        return Err(semantic_internal(
            context.role,
            "linear concatenate fragment has malformed arity",
        ));
    }
    let mut result = vec![None; input_count];
    let mut axis_offset = 0_usize;
    for input_index in 0..input_count {
        let input_shape = resolve_fragment_concrete_shape(
            context,
            &operation.inputs[input_index],
            builder,
            "linear concatenate fragment requires concrete input shapes",
        )?;
        if axis >= input_shape.len() {
            return Err(semantic_internal(
                context.role,
                "linear concatenate axis is outside its input rank",
            ));
        }
        let next_axis_offset = axis_offset.checked_add(input_shape[axis]).ok_or_else(|| {
            semantic_internal(
                context.role,
                "linear concatenate cotangent offset overflowed",
            )
        })?;
        if active_mask[input_index] {
            let mut starts = vec![0; input_shape.len()];
            starts[axis] = axis_offset;
            let mut limits = input_shape;
            limits[axis] = next_axis_offset;
            let strides = vec![1; limits.len()];
            let sliced = builder.add_op(
                CoreSemanticOp::Slice(SliceConfig {
                    starts,
                    limits,
                    strides,
                }),
                &[cotangent],
            )?[0];
            result[input_index] = Some(sliced);
        }
        axis_offset = next_axis_offset;
    }
    Ok(result)
}

fn resolve_fragment_concrete_shape(
    context: &SemanticLinearFragmentTransposeContext<'_>,
    value: &SemanticLinearFragmentInput,
    builder: &SemanticProgramBuilder,
    missing_message: &'static str,
) -> Result<Vec<usize>, SemanticAdError> {
    let mut cache = HashMap::new();
    let dims = semantic_linear_fragment_value_shape(
        context.fragment,
        value,
        context.external_values,
        context.shape_sources,
        builder,
        context.role,
        &mut cache,
    )?
    .ok_or_else(|| semantic_internal(context.role, missing_message))?;
    dims.iter()
        .map(|dim| eval_concrete_fragment_dim(dim, context.shape_sources, builder))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| semantic_internal(context.role, missing_message))
}

fn eval_static_dim(dim: &DimExpr) -> Option<usize> {
    match dim {
        DimExpr::Const(value) => Some(*value),
        DimExpr::InputDim { .. } => None,
        DimExpr::Add(lhs, rhs) => eval_static_dim(lhs)?.checked_add(eval_static_dim(rhs)?),
        DimExpr::Sub(lhs, rhs) => eval_static_dim(lhs)?.checked_sub(eval_static_dim(rhs)?),
        DimExpr::Mul(lhs, rhs) => eval_static_dim(lhs)?.checked_mul(eval_static_dim(rhs)?),
        DimExpr::FloorDiv(lhs, rhs) => {
            let rhs = eval_static_dim(rhs)?;
            eval_static_dim(lhs)?.checked_div(rhs)
        }
        DimExpr::Min(lhs, rhs) => Some(eval_static_dim(lhs)?.min(eval_static_dim(rhs)?)),
        DimExpr::Max(lhs, rhs) => Some(eval_static_dim(lhs)?.max(eval_static_dim(rhs)?)),
    }
}

fn eval_concrete_fragment_dim(
    dim: &DimExpr,
    shape_sources: &ShapeSources,
    builder: &SemanticProgramBuilder,
) -> Option<usize> {
    match dim {
        DimExpr::Const(value) => Some(*value),
        DimExpr::InputDim { input_idx, axis } => {
            let (source, resolved_axis) = shape_sources.resolve(*input_idx, *axis)?;
            let meta = builder.value_metadata(source).ok()?;
            match meta.shape().get(resolved_axis)? {
                ShapeExtent::Exact(expr) => eval_static_dim(expr),
                _ => None,
            }
        }
        DimExpr::Add(lhs, rhs) => eval_concrete_fragment_dim(lhs, shape_sources, builder)?
            .checked_add(eval_concrete_fragment_dim(rhs, shape_sources, builder)?),
        DimExpr::Sub(lhs, rhs) => eval_concrete_fragment_dim(lhs, shape_sources, builder)?
            .checked_sub(eval_concrete_fragment_dim(rhs, shape_sources, builder)?),
        DimExpr::Mul(lhs, rhs) => eval_concrete_fragment_dim(lhs, shape_sources, builder)?
            .checked_mul(eval_concrete_fragment_dim(rhs, shape_sources, builder)?),
        DimExpr::FloorDiv(lhs, rhs) => {
            let rhs = eval_concrete_fragment_dim(rhs, shape_sources, builder)?;
            eval_concrete_fragment_dim(lhs, shape_sources, builder)?.checked_div(rhs)
        }
        DimExpr::Min(lhs, rhs) => Some(
            eval_concrete_fragment_dim(lhs, shape_sources, builder)?
                .min(eval_concrete_fragment_dim(rhs, shape_sources, builder)?),
        ),
        DimExpr::Max(lhs, rhs) => Some(
            eval_concrete_fragment_dim(lhs, shape_sources, builder)?
                .max(eval_concrete_fragment_dim(rhs, shape_sources, builder)?),
        ),
    }
}

fn transpose_reduce_sum(
    context: &SemanticLinearFragmentTransposeContext<'_>,
    operation: &SemanticLinearFragmentOperation,
    cotangent: ProgramValue,
    axes: &[usize],
    active_mask: &[bool],
    builder: &mut SemanticProgramBuilder,
) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
    if operation.inputs.len() != 1 || active_mask.len() != 1 {
        return Err(semantic_internal(
            context.role,
            "linear reduce_sum fragment has malformed arity",
        ));
    }
    if !active_mask[0] {
        return Ok(vec![None]);
    }
    let mut cache = HashMap::new();
    let input_shape = semantic_linear_fragment_value_shape(
        context.fragment,
        &operation.inputs[0],
        context.external_values,
        context.shape_sources,
        builder,
        context.role,
        &mut cache,
    )?
    .ok_or_else(|| {
        semantic_internal(
            context.role,
            "linear reduce_sum fragment is missing input shape metadata",
        )
    })?;
    if axes.iter().any(|axis| *axis >= input_shape.len()) {
        return Err(semantic_internal(
            context.role,
            format!(
                "linear reduce_sum axis is out of bounds for input rank {}",
                input_shape.len()
            ),
        ));
    }
    let dims: Vec<_> = (0..input_shape.len())
        .filter(|axis| !axes.contains(axis))
        .collect();
    let mut inputs = vec![cotangent];
    let shape = localize_dims(
        &input_shape,
        &[cotangent],
        context.shape_sources,
        1,
        &mut inputs,
        builder,
        context.role,
    )?;
    Ok(vec![Some(
        builder.add_op(CoreSemanticOp::BroadcastInDim { shape, dims }, &inputs)?[0],
    )])
}

fn semantic_linear_fragment_value_shape(
    fragment: &SemanticLinearFragmentBuilder,
    value: &SemanticLinearFragmentInput,
    external_values: &HashMap<ValueKey<StdTensorOp>, ProgramValue>,
    shape_sources: &ShapeSources,
    builder: &SemanticProgramBuilder,
    role: SemanticAdRuleRole,
    cache: &mut HashMap<LocalValueId, Option<Vec<DimExpr>>>,
) -> Result<Option<Vec<DimExpr>>, SemanticAdError> {
    match value {
        SemanticLinearFragmentInput::External(key) => {
            let source = external_values.get(key).copied().ok_or_else(|| {
                semantic_internal(
                    role,
                    "semantic linalg linear-fragment shape references missing external value",
                )
            })?;
            source_shape(source, shape_sources, builder, role).map(Some)
        }
        SemanticLinearFragmentInput::Local(local) => semantic_linear_fragment_local_shape(
            fragment,
            *local,
            external_values,
            shape_sources,
            builder,
            role,
            cache,
        ),
    }
}

fn semantic_linear_fragment_local_shape(
    fragment: &SemanticLinearFragmentBuilder,
    local: LocalValueId,
    external_values: &HashMap<ValueKey<StdTensorOp>, ProgramValue>,
    shape_sources: &ShapeSources,
    builder: &SemanticProgramBuilder,
    role: SemanticAdRuleRole,
    cache: &mut HashMap<LocalValueId, Option<Vec<DimExpr>>>,
) -> Result<Option<Vec<DimExpr>>, SemanticAdError> {
    if let Some(cached) = cache.get(&local) {
        return Ok(cached.clone());
    }
    let shape = if local < fragment.seed_count {
        // A retained factor has the seed's rank, but rectangular decompositions
        // can source rows and columns from different factors. Keep the seed
        // index so each axis is resolved separately when the shape is used.
        let (source, _) = shape_sources.resolve(local, 0).ok_or_else(|| {
            semantic_internal(
                role,
                format!("semantic linalg linear-fragment seed local {local} has no shape source"),
            )
        })?;
        let rank = builder.value_metadata(source)?.shape().len();
        Some(DimExpr::input_shape(local, rank))
    } else {
        let (operation, output_index) = fragment
            .operations
            .iter()
            .find_map(|operation| {
                operation
                    .outputs
                    .iter()
                    .position(|output| *output == local)
                    .map(|index| (operation, index))
            })
            .ok_or_else(|| {
                semantic_internal(
                    role,
                    format!(
                        "semantic linalg linear-fragment local {local} has no producing operation"
                    ),
                )
            })?;
        semantic_linear_fragment_operation_output_shape(
            fragment,
            operation,
            output_index,
            external_values,
            shape_sources,
            builder,
            role,
            cache,
        )?
    };
    cache.insert(local, shape.clone());
    Ok(shape)
}

fn source_shape(
    source: ProgramValue,
    shape_sources: &ShapeSources,
    builder: &SemanticProgramBuilder,
    role: SemanticAdRuleRole,
) -> Result<Vec<DimExpr>, SemanticAdError> {
    let index = shape_sources.position(source).ok_or_else(|| {
        semantic_internal(role, "shape source is not part of the linalg invocation")
    })?;
    let rank = builder.value_metadata(source)?.shape().len();
    Ok(DimExpr::input_shape(index, rank))
}

fn add_signed_dim(expr: DimExpr, amount: i64) -> Option<DimExpr> {
    if amount >= 0 {
        let offset = usize::try_from(amount).ok()?;
        Some(DimExpr::add(expr, DimExpr::Const(offset)))
    } else {
        let crop = usize::try_from(amount.checked_neg()?).ok()?;
        Some(DimExpr::sub(expr, DimExpr::Const(crop)))
    }
}

fn infer_pad_fragment_shape(shape: &[DimExpr], config: &PadConfig) -> Option<Vec<DimExpr>> {
    let rank = shape.len();
    if config.edge_padding_low.len() != rank
        || config.edge_padding_high.len() != rank
        || config.interior_padding.len() != rank
    {
        return None;
    }

    let mut out = Vec::with_capacity(rank);
    for (axis, dim) in shape.iter().enumerate() {
        let interior = config.interior_padding[axis];
        if interior < 0 {
            return None;
        }
        let edge_sum = config.edge_padding_low[axis].checked_add(config.edge_padding_high[axis])?;
        if let DimExpr::Const(extent) = dim {
            let base = if *extent == 0 {
                0
            } else {
                i64::try_from(*extent)
                    .ok()?
                    .checked_sub(1)?
                    .checked_mul(interior.checked_add(1)?)?
                    .checked_add(1)?
            };
            let padded = edge_sum.checked_add(base)?;
            out.push(DimExpr::Const(usize::try_from(padded).ok()?));
        } else if interior == 0 {
            out.push(add_signed_dim(dim.clone(), edge_sum)?);
        } else {
            let stride = DimExpr::Const(usize::try_from(interior.checked_add(1)?).ok()?);
            let gaps = DimExpr::sub(dim.clone(), DimExpr::Const(1));
            let stretched = DimExpr::add(DimExpr::mul(gaps, stride), DimExpr::Const(1));
            out.push(add_signed_dim(stretched, edge_sum)?);
        }
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn semantic_linear_fragment_operation_output_shape(
    fragment: &SemanticLinearFragmentBuilder,
    operation: &SemanticLinearFragmentOperation,
    output_index: usize,
    external_values: &HashMap<ValueKey<StdTensorOp>, ProgramValue>,
    shape_sources: &ShapeSources,
    builder: &SemanticProgramBuilder,
    role: SemanticAdRuleRole,
    cache: &mut HashMap<LocalValueId, Option<Vec<DimExpr>>>,
) -> Result<Option<Vec<DimExpr>>, SemanticAdError> {
    let input_shape = |input_index: usize,
                       cache: &mut HashMap<LocalValueId, Option<Vec<DimExpr>>>|
     -> Result<Option<Vec<DimExpr>>, SemanticAdError> {
        let input = operation.inputs.get(input_index).ok_or_else(|| {
            semantic_internal(
                role,
                "semantic linalg linear-fragment shape requested missing operation input",
            )
        })?;
        semantic_linear_fragment_value_shape(
            fragment,
            input,
            external_values,
            shape_sources,
            builder,
            role,
            cache,
        )
    };
    match &operation.operation {
        SemanticLinearFragmentOp::Extension(extension) => {
            let linalg = semantic_linalg_op(extension.as_ref(), role)?;
            match linalg.op() {
                LinalgOp::LuFactor => match output_index {
                    0 => input_shape(0, cache),
                    1 => Ok(input_shape(0, cache)?.map(|shape| {
                        let (rows, cols, batch) =
                            semantic_linear_fragment_matrix_shape_parts(&shape);
                        let mut pivots_shape =
                            vec![DimExpr::Min(Box::new(rows.clone()), Box::new(cols.clone()))];
                        pivots_shape.extend_from_slice(batch);
                        pivots_shape
                    })),
                    2 => Ok(input_shape(0, cache)?.map(|shape| shape[2..].to_vec())),
                    _ => Ok(None),
                },
                LinalgOp::LuSolvePrepared { .. } => input_shape(3, cache),
                LinalgOp::TriangularSolve { .. }
                | LinalgOp::Solve
                | LinalgOp::FullPivLuSolve { .. } => input_shape(1, cache),
                LinalgOp::HouseholderQrThinQ { .. } => Ok(input_shape(0, cache)?.map(|shape| {
                    let (rows, cols, batch) = semantic_linear_fragment_matrix_shape_parts(&shape);
                    let mut out = vec![
                        rows.clone(),
                        DimExpr::Min(Box::new(rows.clone()), Box::new(cols.clone())),
                    ];
                    out.extend_from_slice(batch);
                    out
                })),
                LinalgOp::HouseholderQrR { .. } => Ok(input_shape(0, cache)?.map(|shape| {
                    let (rows, cols, batch) = semantic_linear_fragment_matrix_shape_parts(&shape);
                    let mut out = vec![
                        DimExpr::Min(Box::new(rows.clone()), Box::new(cols.clone())),
                        cols.clone(),
                    ];
                    out.extend_from_slice(batch);
                    out
                })),
                // The eigenvalue-value rule re-emits `Eigh` inside the linear
                // fragment to reach the eigenvectors, so the fragment shape
                // resolver must describe both outputs: the eigenvector matrix
                // keeps the input shape, and the eigenvalues drop the column
                // axis of the matrix core.
                LinalgOp::Eigh { .. } => match output_index {
                    0 => Ok(input_shape(0, cache)?.map(|shape| {
                        shape
                            .into_iter()
                            .enumerate()
                            .filter_map(|(axis, dim)| (axis != 1).then_some(dim))
                            .collect()
                    })),
                    1 => input_shape(0, cache),
                    _ => Ok(None),
                },
                _ => Ok(None),
            }
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::ExtractDiag { axis_a, axis_b }) => {
            Ok(input_shape(0, cache)?
                .map(|shape| extract_diag_shape(&shape, *axis_a, *axis_b))
                .transpose()?)
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::ReduceSum { axes }) => {
            Ok(input_shape(0, cache)?.map(|shape| {
                shape
                    .into_iter()
                    .enumerate()
                    .filter_map(|(axis, dim)| (!axes.contains(&axis)).then_some(dim))
                    .collect()
            }))
        }
        SemanticLinearFragmentOp::Core(
            CoreSemanticOp::Convert { .. }
            | CoreSemanticOp::Add
            | CoreSemanticOp::Sub
            | CoreSemanticOp::Div
            | CoreSemanticOp::Neg
            | CoreSemanticOp::Conj
            // Hadamard products in a linalg linear fragment keep the operand
            // shape; the eigenvalue path emits one before its reduction, and the
            // transposed reduction needs that shape to restore the operands.
            | CoreSemanticOp::Mul
            | CoreSemanticOp::Tril { .. }
            | CoreSemanticOp::Triu { .. },
        ) => input_shape(0, cache),
        SemanticLinearFragmentOp::Core(CoreSemanticOp::DotGeneral { config }) => {
            match (input_shape(0, cache)?, input_shape(1, cache)?) {
                (Some(mut lhs), Some(rhs))
                    if lhs.len() == rhs.len() && is_matrix_dot(config, lhs.len()) =>
                {
                    lhs[1] = rhs[1].clone();
                    Ok(Some(lhs))
                }
                _ => Ok(None),
            }
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Slice(config)) => {
            let rank = config.starts.len();
            if config.limits.len() != rank
                || config.strides.len() != rank
                || input_shape(0, cache)?.is_some_and(|shape| shape.len() != rank)
            {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(rank);
            for ((&start, &limit), &stride) in config
                .starts
                .iter()
                .zip(&config.limits)
                .zip(&config.strides)
            {
                if stride == 0 || start > limit {
                    return Ok(None);
                }
                let len = if limit == start {
                    0
                } else {
                    (limit - start).div_ceil(stride)
                };
                out.push(DimExpr::Const(len));
            }
            Ok(Some(out))
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Pad(config)) => {
            let Some(mut shape) = input_shape(0, cache)? else {
                return Ok(None);
            };
            // Seed axes are InputDim references. Resolve known extents before
            // inferring interior padding so an empty axis has no gaps.
            for dim in &mut shape {
                if let Some(extent) = eval_concrete_fragment_dim(dim, shape_sources, builder) {
                    *dim = DimExpr::Const(extent);
                }
            }
            Ok(infer_pad_fragment_shape(&shape, config))
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Concatenate { axis, input_count }) => {
            if *input_count == 0 {
                return Ok(None);
            }
            let Some(mut out) = input_shape(0, cache)? else {
                return Ok(None);
            };
            if *axis >= out.len() {
                return Ok(None);
            }
            for idx in 1..*input_count {
                let Some(part) = input_shape(idx, cache)? else {
                    return Ok(None);
                };
                if part.len() != out.len() {
                    return Ok(None);
                }
                out[*axis] = DimExpr::add(out[*axis].clone(), part[*axis].clone());
            }
            Ok(Some(out))
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::EmbedDiag { axis_a, axis_b }) => {
            Ok(input_shape(0, cache)?.and_then(|mut shape| {
                if *axis_a >= shape.len() || *axis_b > shape.len() {
                    return None;
                }
                shape.insert(*axis_b, shape[*axis_a].clone());
                Some(shape)
            }))
        }
        SemanticLinearFragmentOp::Core(CoreSemanticOp::Transpose { perm }) => {
            Ok(input_shape(0, cache)?
                .map(|shape| perm.iter().map(|axis| shape[*axis].clone()).collect()))
        }
        _ => Ok(None),
    }
}

fn semantic_linear_fragment_matrix_shape_parts(
    shape: &[DimExpr],
) -> (&DimExpr, &DimExpr, &[DimExpr]) {
    (&shape[0], &shape[1], &shape[2..])
}

fn extract_diag_shape(
    shape: &[DimExpr],
    axis_a: usize,
    axis_b: usize,
) -> Result<Vec<DimExpr>, SemanticAdError> {
    if axis_a >= shape.len() || axis_b >= shape.len() || axis_a == axis_b {
        return Err(semantic_internal(
            SemanticAdRuleRole::LinearTranspose,
            "extract_diag shape derivation received invalid axes",
        ));
    }
    let diagonal = DimExpr::Min(
        Box::new(shape[axis_a].clone()),
        Box::new(shape[axis_b].clone()),
    );
    let mut output = Vec::with_capacity(shape.len() - 1);
    for (axis, dim) in shape.iter().enumerate() {
        if axis == axis_b {
            continue;
        }
        if axis == axis_a {
            output.push(diagonal.clone());
        } else {
            output.push(dim.clone());
        }
    }
    Ok(output)
}

fn transpose_mul(
    cotangent: ProgramValue,
    active_mask: &[bool],
    fixed: &impl Fn(usize) -> Option<ProgramValue>,
    builder: &mut SemanticProgramBuilder,
    role: SemanticAdRuleRole,
) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
    let mut result = vec![None; 2];
    for input in 0..2 {
        if !active_mask[input] {
            continue;
        }
        let coefficient = fixed(1 - input).ok_or_else(|| {
            semantic_internal(role, "linear multiply is missing its fixed coefficient")
        })?;
        let coefficient = conjugate_if_complex(builder, coefficient)?;
        result[input] = Some(builder.add_op(CoreSemanticOp::Mul, &[cotangent, coefficient])?[0]);
    }
    Ok(result)
}

fn is_matrix_dot(config: &tenferro_tensor::DotGeneralConfig, rank: usize) -> bool {
    rank >= 2
        && config.lhs_contracting_dims.as_slice() == [1]
        && config.rhs_contracting_dims.as_slice() == [0]
        && config.lhs_batch_dims == config.rhs_batch_dims
        && config.lhs_batch_dims.iter().copied().eq(2..rank)
}

fn transpose_matrix_dot(
    cotangent: ProgramValue,
    config: &tenferro_tensor::DotGeneralConfig,
    active_mask: &[bool],
    fixed: &impl Fn(usize) -> Option<ProgramValue>,
    builder: &mut SemanticProgramBuilder,
    fixed_ops: &mut FixedCoreOps,
    role: SemanticAdRuleRole,
) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
    let rank = 2 + config.lhs_batch_dims.len();
    if !is_matrix_dot(config, rank) {
        return Err(semantic_internal(
            role,
            "linalg AD emitted an unsupported dot-general configuration",
        ));
    }
    let mut result = vec![None; 2];
    if active_mask[0] {
        let rhs = fixed(1).ok_or_else(|| {
            semantic_internal(role, "linear matrix product is missing its fixed rhs")
        })?;
        let rhs_h = fixed_ops.matrix_adjoint(builder, rhs, rank)?;
        result[0] = Some(
            builder.add_op(
                CoreSemanticOp::DotGeneral {
                    config: config.clone(),
                },
                &[cotangent, rhs_h],
            )?[0],
        );
    }
    if active_mask[1] {
        let lhs = fixed(0).ok_or_else(|| {
            semantic_internal(role, "linear matrix product is missing its fixed lhs")
        })?;
        let lhs_h = fixed_ops.matrix_adjoint(builder, lhs, rank)?;
        result[1] = Some(
            builder.add_op(
                CoreSemanticOp::DotGeneral {
                    config: config.clone(),
                },
                &[lhs_h, cotangent],
            )?[0],
        );
    }
    Ok(result)
}

fn semantic_solve_matrix_cotangent(
    builder: &mut SemanticProgramBuilder,
    rhs_cotangent: ProgramValue,
    solution: ProgramValue,
    left_side: bool,
    transpose_a: bool,
    rank: usize,
) -> Result<ProgramValue, SemanticAdError> {
    let negative_rhs_cotangent = builder.add_op(CoreSemanticOp::Neg, &[rhs_cotangent])?[0];
    let solution_h = matrix_adjoint(builder, solution, rank)?;
    let config = semantic_matrix_multiply_config(rank)?;
    let matrix_cotangent = if left_side {
        builder.add_op(
            CoreSemanticOp::DotGeneral {
                config: config.clone(),
            },
            &[negative_rhs_cotangent, solution_h],
        )?[0]
    } else {
        builder.add_op(
            CoreSemanticOp::DotGeneral { config },
            &[solution_h, negative_rhs_cotangent],
        )?[0]
    };
    if transpose_a {
        semantic_matrix_transpose(builder, matrix_cotangent, rank)
    } else {
        Ok(matrix_cotangent)
    }
}

fn semantic_matrix_multiply_config(
    rank: usize,
) -> Result<tenferro_tensor::DotGeneralConfig, SemanticAdError> {
    if rank < 2 {
        return Err(semantic_internal(
            SemanticAdRuleRole::LinearTranspose,
            "matrix multiply semantic helper expects rank >= 2",
        ));
    }
    let batch_dims: Vec<usize> = (2..rank).collect();
    Ok(tenferro_tensor::DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: batch_dims.clone().iter().copied().collect(),
        rhs_batch_dims: batch_dims.iter().copied().collect(),
    })
}

fn semantic_matrix_transpose(
    builder: &mut SemanticProgramBuilder,
    value: ProgramValue,
    rank: usize,
) -> Result<ProgramValue, SemanticAdError> {
    if rank < 2 {
        return Err(semantic_internal(
            SemanticAdRuleRole::LinearTranspose,
            "matrix transpose semantic helper expects rank >= 2",
        ));
    }
    let mut perm: Vec<_> = (0..rank).collect();
    perm.swap(0, 1);
    Ok(builder.add_op(CoreSemanticOp::Transpose { perm }, &[value])?[0])
}

fn matrix_adjoint(
    builder: &mut SemanticProgramBuilder,
    value: ProgramValue,
    rank: usize,
) -> Result<ProgramValue, SemanticAdError> {
    let value = conjugate_if_complex(builder, value)?;
    let mut perm: Vec<_> = (0..rank).collect();
    perm.swap(0, 1);
    Ok(builder.add_op(CoreSemanticOp::Transpose { perm }, &[value])?[0])
}

fn conjugate_if_complex(
    builder: &mut SemanticProgramBuilder,
    value: ProgramValue,
) -> Result<ProgramValue, SemanticAdError> {
    if matches!(
        builder.value_metadata(value)?.dtype(),
        tenferro_tensor::DType::C32 | tenferro_tensor::DType::C64
    ) {
        Ok(builder.add_op(CoreSemanticOp::Conj, &[value])?[0])
    } else {
        Ok(value)
    }
}

fn transpose_linalg_extension(
    extension: &dyn tenferro_ad::extension::ExtensionOp,
    operation: &SemanticLinearFragmentOperation,
    cotangent: ProgramValue,
    active_mask: &[bool],
    external_values: &HashMap<ValueKey<StdTensorOp>, ProgramValue>,
    fixed_locals: &[Option<ProgramValue>],
    builder: &mut SemanticProgramBuilder,
) -> Result<Vec<Option<ProgramValue>>, SemanticAdError> {
    let role = SemanticAdRuleRole::LinearTranspose;
    let linalg = semantic_linalg_op(extension, role)?;
    if !matches!(
        linalg.op(),
        LinalgOp::TriangularSolve { .. }
            | LinalgOp::LuSolvePrepared { .. }
            | LinalgOp::FullPivLuSolve { .. }
            | LinalgOp::Solve
            | LinalgOp::HouseholderQrAppendTangent
    ) {
        return Err(semantic_internal(
            role,
            format!(
                "linear linalg fragment contains unsupported extension {:?}",
                linalg.op()
            ),
        ));
    }
    let mut context = ShapeGuardContext::default();
    let mut fixed_values = HashMap::new();
    let mut keys = Vec::with_capacity(operation.inputs.len());
    let mut shape_sources = Vec::with_capacity(operation.inputs.len());
    for ((input, active), id) in operation.inputs.iter().zip(active_mask).zip(10_000_u64..) {
        let key = ValueKey::Input(TensorInputKey::User { id });
        let value = if *active {
            cotangent
        } else {
            match input {
                SemanticLinearFragmentInput::External(key) => external_values.get(key).copied(),
                SemanticLinearFragmentInput::Local(local) => {
                    fixed_locals.get(*local).copied().flatten()
                }
            }
            .ok_or_else(|| {
                semantic_internal(role, "linear solve fragment is missing a fixed operand")
            })?
        };
        let metadata = builder.value_metadata(value)?.clone();
        let symbolic_shapes = synthetic_input_shapes(std::slice::from_ref(&metadata));
        let symbolic_shape_refs: Vec<_> = symbolic_shapes.iter().map(Vec::as_slice).collect();
        context.insert_metadata(
            key.clone(),
            legacy_metadata(&metadata, &symbolic_shape_refs),
        );
        if !active {
            fixed_values.insert(key.clone(), value);
        }
        shape_sources.push(value);
        keys.push(key);
    }
    let inputs: Vec<_> = keys
        .iter()
        .cloned()
        .map(PrimitiveTransposeInput::Residual)
        .collect();
    let shape_sources = ShapeSources::from_values(shape_sources);
    let mut emitted = SemanticRuleBuilder::with_seeds(
        &[Some(cotangent)],
        &fixed_values,
        &shape_sources,
        builder,
        role,
    );
    let outputs = LinalgAdRule
        .linear_transpose(
            extension,
            &mut emitted,
            &[Some(0)],
            &inputs,
            active_mask,
            &mut context,
        )
        .map_err(|error| legacy_error(role, error))?;
    let locals = emitted.finish()?;
    Ok(outputs
        .into_iter()
        .map(|output| output.and_then(|local| locals.get(local).copied().flatten()))
        .collect())
}

fn accumulate_local_cotangent(
    builder: &mut SemanticProgramBuilder,
    cotangents: &mut HashMap<LocalValueId, ProgramValue>,
    local: LocalValueId,
    cotangent: ProgramValue,
) -> Result<(), SemanticAdError> {
    if let Some(existing) = cotangents.get_mut(&local) {
        *existing = builder.add_op(CoreSemanticOp::Add, &[*existing, cotangent])?[0];
    } else {
        cotangents.insert(local, cotangent);
    }
    Ok(())
}

fn semantic_linalg_op(
    op: &dyn tenferro_ad::extension::ExtensionOp,
    role: SemanticAdRuleRole,
) -> Result<&LinalgExtensionOp, SemanticAdError> {
    op.as_any()
        .downcast_ref::<LinalgExtensionOp>()
        .ok_or_else(|| SemanticAdError::Unsupported {
            family_id: LINALG_EXTENSION_FAMILY_ID,
            role,
            message: "linalg semantic AD received an incompatible payload".into(),
        })
}

fn legacy_error(
    role: SemanticAdRuleRole,
    error: tenferro_ad::extension::ADRuleError,
) -> SemanticAdError {
    SemanticAdError::Rule {
        family_id: LINALG_EXTENSION_FAMILY_ID,
        role,
        source: Box::new(error),
    }
}

fn semantic_internal(role: SemanticAdRuleRole, message: impl Into<String>) -> SemanticAdError {
    SemanticAdError::Invariant {
        family_id: LINALG_EXTENSION_FAMILY_ID,
        role,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
