// Graph-emitting linalg AD rules (`linearize` / `transpose_rule`).
//
// Correctness here is validated NUMERICALLY, not by line coverage. Every
// differentiable output of these rules is checked against finite-difference
// and/or Torch oracles, and each op's per-output support status is asserted
// against the machine-readable manifest:
//   - finite-diff sweep: ../../../tests/traced_ad_explicit.rs
//     (`remaining_linalg_ops_jvp_match_finite_diff_except_full_piv_lu` covers
//     cholesky, qr, eig, eigh, lu, full_piv_lu, solve, triangular_solve;
//     plus svd/eigh/eig *values* tests)
//   - manifest: `super::support::all_linalg_ad_support` asserted by
//     ../../../tests/ad_support_manifest.rs
//   - oracle table: docs/oracle/tensor-ad-oracles-support.md
//
// These files therefore carry intentionally below-default per-file thresholds
// in coverage-thresholds.json; the uncovered lines are dtype-guard arms
// (real->complex casts, integer-dtype early returns) and F32/error branches the
// oracles do not exercise. See the "AD Rule Coverage" section of
// REPOSITORY_RULES.md before changing a rule or its threshold.
use std::sync::Arc;
use tenferro_ad::extension::PrimitiveRuleBuilder;

use computegraph::types::{LocalValueId, OperationRole, ValueKey, ValueRef};

use crate::dtype::real_values_dtype;
use crate::extension::{LinalgExtensionOp, LinalgOp};
use crate::flags::Uplo;
use crate::options::{EighBatchPolicy, EighDriver, EighGauge, QrGauge, SvdDriver, SvdGauge};
use tenferro_ad::extension::rule_support::resolve_and_guard;
pub(crate) use tenferro_ad::extension::rule_support::{
    conjugate_linear_if_dtype_complex, conjugate_primal_if_dtype_complex,
};
use tenferro_ad::extension::DimExprEvalError;
use tenferro_ad::extension::ShapeGuardContext;
use tenferro_ad::extension::{ADRuleError, ADRuleKind, ADRuleResult};
use tenferro_runtime::DimExpr;
use tenferro_runtime::StdTensorOp;
use tenferro_tensor::DType;

mod householder_qr;
mod solve;
mod support;

pub(crate) use householder_qr::{
    linearize_append as linearize_householder_qr_append,
    linearize_factor as linearize_householder_qr_factor,
    linearize_from_factors as linearize_householder_qr_from_factors,
    linearize_q_columns as linearize_householder_qr_q_columns,
    linearize_r as linearize_householder_qr_r,
};
pub(crate) use solve::{
    linearize_full_piv_lu_solve, linearize_lu_factor_solve, linearize_lu_solve_prepared,
    linearize_solve, linearize_triangular_solve, transpose_full_piv_lu_solve,
    transpose_lu_solve_prepared, transpose_solve, transpose_triangular_solve, TriangularSolveFlags,
};
use support::*;

/// Derive an op-local `Vec<DimExpr>` for the primal input of a 1-input linalg op.
///
/// Category C `input_shape` snapshots have been removed from the linalg op
/// variants; instead, AD rules resolve the primal input's shape through the
/// [`ShapeGuardContext`] metadata surface. Concrete shapes collapse to
/// `DimExpr::Const`; non-constant exact shapes and rank-known bounded metadata
/// fall back to `DimExpr::input_shape(0, rank)` so graph-emitting rules that only
/// need rank can preserve runtime shape sources.
fn primal_input_shape(
    ctx: &mut ShapeGuardContext,
    primal_in: &[ValueKey<StdTensorOp>],
) -> ADRuleResult<Option<Vec<DimExpr>>> {
    let input = ValueRef::External(primal_in[0].clone());
    if let Some(exact_shape) = ctx.shape_if_available(&input) {
        return if let Some(concrete) = exact_shape
            .iter()
            .map(|dim| dim.constant_value())
            .collect::<Option<Vec<_>>>()
        {
            Ok(Some(DimExpr::from_concrete(&concrete)))
        } else {
            let mut shape = Vec::<DimExpr>::with_capacity(exact_shape.len());
            for (axis, dim) in exact_shape.iter().enumerate() {
                if let Some(equal_axis) = exact_shape[..axis]
                    .iter()
                    .position(|candidate| candidate == dim)
                {
                    shape.push(shape[equal_axis].clone());
                } else {
                    shape.push(DimExpr::InputDim { input_idx: 0, axis });
                }
            }
            Ok(Some(shape))
        };
    }

    let rank = ctx.rank_of(&input)?;
    Ok(Some(DimExpr::input_shape(0, rank)))
}

fn primal_matrix_input_shape(
    ctx: &mut ShapeGuardContext,
    primal_in: &[ValueKey<StdTensorOp>],
) -> ADRuleResult<Option<Vec<DimExpr>>> {
    let Some(input_shape) = primal_input_shape(ctx, primal_in)? else {
        return Ok(None);
    };
    Ok((input_shape.len() >= 2).then_some(input_shape))
}

pub(crate) fn linalg_std_op(op: LinalgOp) -> StdTensorOp {
    StdTensorOp::Extension(Arc::new(LinalgExtensionOp::new(op)))
}

fn invalid_dim_expr(op: &'static str, err: impl std::fmt::Display) -> ADRuleError {
    ADRuleError::invalid_input(
        format!("tenferro-linalg.{op}"),
        ADRuleKind::Jvp,
        format!("invalid matrix dimension expression: {err}"),
    )
}

/// Resolve concrete rectangular dimensions, or recognize a structurally
/// square symbolic matrix without inventing concrete extent values.
fn concrete_rectangular_dims(
    m: &DimExpr,
    n: &DimExpr,
    ctx: &mut ShapeGuardContext,
    op: &'static str,
) -> ADRuleResult<Option<(usize, usize)>> {
    match resolve_and_guard(m, n, ctx) {
        Ok(dimensions) => Ok(Some(dimensions)),
        Err(
            DimExprEvalError::InputOutOfBounds { .. } | DimExprEvalError::AxisOutOfBounds { .. },
        ) => Ok(None),
        Err(error) => Err(invalid_dim_expr(op, error)),
    }
}

pub(crate) fn linearize_lu(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    primal_out: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None, None, None, None]);
    };

    let l_active = ctx.is_value_active_in_linearize(&primal_out[1]);
    let u_active = ctx.is_value_active_in_linearize(&primal_out[2]);
    if !l_active && !u_active {
        return Ok(vec![None, None, None, None]);
    }

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None, None, None, None]);
    };
    let input_shape = input_shape.as_slice();
    let (m, n, batch_shape) = matrix_shape_parts(input_shape, "linearize_lu");
    let concrete_dims = concrete_rectangular_dims(m, n, ctx, "linearize_lu")?;
    let rank = input_shape.len();
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;
    let p = ValueRef::External(primal_out[0].clone());
    let pd_a = matmul_linear(builder, p, ValueRef::Local(da), vec![false, true], rank);
    let (dl, du) = lu_factor_tangents(
        builder,
        LuTangentFactors {
            l: ValueRef::External(primal_out[1].clone()),
            u: ValueRef::External(primal_out[2].clone()),
            l_active,
            u_active,
        },
        LuTangentShape {
            m,
            n,
            batch_shape,
            concrete_dims,
            dtype,
            rank,
        },
        pd_a,
    );
    Ok(vec![None, dl, du, None])
}

/// The two factors of `B = L U` whose tangents [`lu_factor_tangents`] returns, and which of them
/// the caller needs.
struct LuTangentFactors {
    l: ValueRef<StdTensorOp>,
    u: ValueRef<StdTensorOp>,
    l_active: bool,
    u_active: bool,
}

/// The shape of the factored `m x n` matrix `B`, as the linearize rules resolve it.
struct LuTangentShape<'a> {
    m: &'a DimExpr,
    n: &'a DimExpr,
    batch_shape: &'a [DimExpr],
    concrete_dims: Option<(usize, usize)>,
    dtype: DType,
    rank: usize,
}

/// `(dL, dU)` of a pivot-free rectangular LU `B = L U` (`L` unit-lower `m x k`, `U` upper
/// `k x n`, `k = min(m, n)`) for a tangent `dB` of `B`.
///
/// `L` and `U` are embedded into square `m x m` and `n x n` factors, `X = L⁻¹ dB U⁻¹` is split
/// into its strictly lower and upper parts, and the tangents are cut back to `m x k` and `k x n`.
/// The partial-pivot rule passes `dB = P dA`, the complete-pivot rule `dB = P dA Qᵀ`.
fn lu_factor_tangents(
    builder: &mut dyn PrimitiveRuleBuilder,
    factors: LuTangentFactors,
    shape: LuTangentShape<'_>,
    d_b: LocalValueId,
) -> (Option<LocalValueId>, Option<LocalValueId>) {
    let LuTangentFactors {
        l,
        u,
        l_active,
        u_active,
    } = factors;
    let LuTangentShape {
        m,
        n,
        batch_shape,
        concrete_dims,
        dtype,
        rank,
    } = shape;
    let k = DimExpr::min(m.clone(), n.clone());
    let (l_square, u_square, symbolic_l_selector, symbolic_u_selector_t) =
        if let Some((m_size, n_size)) = concrete_dims {
            let l_square = if m_size > n_size {
                ValueRef::Local(augment_unit_lower_to_square_fixed(
                    builder,
                    l.clone(),
                    SquareAugmentSpec::new(dtype, m_size, n_size, batch_shape, rank),
                ))
            } else {
                l.clone()
            };
            let u_square = if n_size > m_size {
                ValueRef::Local(augment_upper_to_square_fixed(
                    builder,
                    u.clone(),
                    SquareAugmentSpec::new(dtype, m_size, n_size, batch_shape, rank),
                ))
            } else {
                u.clone()
            };
            (l_square, u_square, None, None)
        } else {
            let l_selector = leading_column_selector_symbolic(
                builder,
                dtype,
                k.clone(),
                m.clone(),
                batch_shape,
                l.clone(),
            );
            let u_selector = leading_column_selector_symbolic(
                builder,
                dtype,
                k,
                n.clone(),
                batch_shape,
                u.clone(),
            );
            let strict_lower = fixed_unary(builder, StdTensorOp::Tril { k: -1 }, l.clone());
            let strict_lower_square = matmul_fixed(
                builder,
                ValueRef::Local(strict_lower),
                ValueRef::Local(l_selector),
                rank,
            );
            let identity_m = leading_column_selector_symbolic(
                builder,
                dtype,
                m.clone(),
                m.clone(),
                batch_shape,
                l.clone(),
            );
            let l_square = fixed_add(
                builder,
                ValueRef::Local(strict_lower_square),
                ValueRef::Local(identity_m),
            );
            let u_selector_t = transpose_matrix_fixed(builder, ValueRef::Local(u_selector), rank);
            let embedded_u = matmul_fixed(builder, ValueRef::Local(u_selector_t), u.clone(), rank);
            let leading_identity = matmul_fixed(
                builder,
                ValueRef::Local(u_selector_t),
                ValueRef::Local(u_selector),
                rank,
            );
            let identity_n = leading_column_selector_symbolic(
                builder,
                dtype,
                n.clone(),
                n.clone(),
                batch_shape,
                u.clone(),
            );
            let trailing_identity = fixed_sub(
                builder,
                ValueRef::Local(identity_n),
                ValueRef::Local(leading_identity),
            );
            let u_square = fixed_add(
                builder,
                ValueRef::Local(embedded_u),
                ValueRef::Local(trailing_identity),
            );
            (
                ValueRef::Local(l_square),
                ValueRef::Local(u_square),
                Some(l_selector),
                Some(u_selector_t),
            )
        };

    let la = builder.add_operation(
        linalg_std_op(LinalgOp::TriangularSolve {
            left_side: true,
            lower: true,
            transpose_a: false,
            unit_diagonal: true,
        }),
        vec![l_square.clone(), ValueRef::Local(d_b)],
        OperationRole::Linearized {
            active_mask: vec![false, true],
        },
    )[0];
    let x = builder.add_operation(
        linalg_std_op(LinalgOp::TriangularSolve {
            left_side: false,
            lower: false,
            transpose_a: false,
            unit_diagonal: false,
        }),
        vec![u_square.clone(), ValueRef::Local(la)],
        OperationRole::Linearized {
            active_mask: vec![false, true],
        },
    )[0];

    let dl = if l_active {
        let x_lower = linear_unary(builder, StdTensorOp::Tril { k: -1 }, x);
        let dl_full = matmul_linear(
            builder,
            l_square,
            ValueRef::Local(x_lower),
            vec![false, true],
            rank,
        );
        Some(match (concrete_dims, symbolic_u_selector_t) {
            (Some((m_size, n_size)), _) if n_size > m_size => take_leading_cols_linear(
                builder,
                dl_full,
                LeadingMatrixSlice::new(m_size, n_size, dtype, batch_shape, l.clone(), rank),
            ),
            (None, Some(selector_t)) => matmul_linear(
                builder,
                ValueRef::Local(dl_full),
                ValueRef::Local(selector_t),
                vec![true, false],
                rank,
            ),
            _ => dl_full,
        })
    } else {
        None
    };
    let du = if u_active {
        let x_upper = linear_unary(builder, StdTensorOp::Triu { k: 0 }, x);
        let du_full = matmul_linear(
            builder,
            ValueRef::Local(x_upper),
            u_square,
            vec![true, false],
            rank,
        );
        Some(match (concrete_dims, symbolic_l_selector) {
            (Some((m_size, n_size)), _) if m_size > n_size => take_leading_rows_linear(
                builder,
                du_full,
                LeadingMatrixSlice::new(n_size, m_size, dtype, batch_shape, u.clone(), rank),
            ),
            (None, Some(selector)) => matmul_linear(
                builder,
                ValueRef::Local(selector),
                ValueRef::Local(du_full),
                vec![false, true],
                rank,
            ),
            _ => du_full,
        })
    } else {
        None
    };

    (dl, du)
}

pub(crate) fn linearize_logabsdet_from_lu_factor(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some((trace, dtype)) = linearize_logdet_trace(
        builder,
        primal_in,
        tangent_in,
        ctx,
        "linearize_logabsdet_from_lu_factor",
    )?
    else {
        return Ok(vec![None]);
    };
    Ok(vec![Some(convert_linear_to_dtype(
        builder,
        trace,
        dtype,
        real_values_dtype(dtype),
    ))])
}

pub(crate) fn linearize_signdet_from_lu_factor(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    primal_out: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    if !ctx.is_value_active_in_linearize(&primal_out[0]) {
        return Ok(vec![None]);
    }
    let Some((trace, dtype)) = linearize_logdet_trace(
        builder,
        primal_in,
        tangent_in,
        ctx,
        "linearize_signdet_from_lu_factor",
    )?
    else {
        return Ok(vec![None]);
    };
    if !matches!(dtype, DType::C32 | DType::C64) {
        return Ok(vec![None]);
    }

    let real_dtype = real_values_dtype(dtype);
    let trace_real = convert_linear_to_dtype(builder, trace, dtype, real_dtype);
    let trace_real_as_complex = convert_linear_to_dtype(builder, trace_real, real_dtype, dtype);
    let phase_trace = linear_sub(builder, trace, trace_real_as_complex);
    Ok(vec![Some(hadamard_fixed_linear(
        builder,
        ValueRef::External(primal_out[0].clone()),
        phase_trace,
    ))])
}

fn linearize_logdet_trace(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    ctx: &mut ShapeGuardContext,
    op_name: &'static str,
) -> ADRuleResult<Option<(LocalValueId, DType)>> {
    let Some(da) = tangent_in[0] else {
        return Ok(None);
    };

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(None);
    };
    let input_shape = input_shape.as_slice();
    let (rows, cols, _batch_shape) = matrix_shape_parts(input_shape, op_name);
    let concrete_dims = concrete_rectangular_dims(rows, cols, ctx, op_name)?;
    if concrete_dims.is_none() && rows != cols {
        return Err(ADRuleError::invalid_input(
            format!("tenferro-linalg.{op_name}"),
            ADRuleKind::Jvp,
            "determinant differentiation requires a provably square matrix",
        ));
    }
    if concrete_dims.is_some_and(|(rows_size, cols_size)| rows_size != cols_size) {
        return Ok(None);
    }

    let rank = input_shape.len();
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;
    let solved = solve_in_graph(
        builder,
        ValueRef::External(primal_in[0].clone()),
        ValueRef::Local(da),
        rank,
    );
    let diagonal = extract_diag_linear(builder, solved);
    let trace = builder.add_operation(
        StdTensorOp::ReduceSum { axes: vec![0] },
        vec![ValueRef::Local(diagonal)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0];
    Ok(Some((trace, dtype)))
}

pub(crate) fn linearize_full_piv_lu(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    primal_out: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None, None, None, None, None]);
    };

    let l_active = ctx.is_value_active_in_linearize(&primal_out[1]);
    let u_active = ctx.is_value_active_in_linearize(&primal_out[2]);
    if !l_active && !u_active {
        return Ok(vec![None, None, None, None, None]);
    }

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None, None, None, None, None]);
    };
    let input_shape = input_shape.as_slice();
    let (m, n, batch_shape) = matrix_shape_parts(input_shape, "linearize_full_piv_lu");
    // `P A Qᵀ = L U` with `P` and `Q` locally constant, so the tangent is the pivot-free LU tangent
    // of `B = P A Qᵀ` at `dB = P dA Qᵀ`, for square and rectangular `m x n` alike.
    let concrete_dims = concrete_rectangular_dims(m, n, ctx, "linearize_full_piv_lu")?;
    let rank = input_shape.len();
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;
    let p = ValueRef::External(primal_out[0].clone());
    let q = ValueRef::External(primal_out[3].clone());
    let q_t = transpose_matrix_fixed(builder, q, rank);
    let pd_a = matmul_linear(builder, p, ValueRef::Local(da), vec![false, true], rank);
    let pd_a_qt = matmul_linear(
        builder,
        ValueRef::Local(pd_a),
        ValueRef::Local(q_t),
        vec![true, false],
        rank,
    );
    let (dl, du) = lu_factor_tangents(
        builder,
        LuTangentFactors {
            l: ValueRef::External(primal_out[1].clone()),
            u: ValueRef::External(primal_out[2].clone()),
            l_active,
            u_active,
        },
        LuTangentShape {
            m,
            n,
            batch_shape,
            concrete_dims,
            dtype,
            rank,
        },
        pd_a_qt,
    );

    Ok(vec![None, dl, du, None, None])
}

pub(crate) fn linearize_eig(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    primal_out: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    input_dtype: DType,
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None, None]);
    };

    if !ctx.is_value_active_in_linearize(&primal_out[0]) {
        return Ok(vec![None, None]);
    }

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None, None]);
    };
    let input_shape = input_shape.as_slice();
    let rank = input_shape.len();
    let v = ValueRef::External(primal_out[1].clone());
    let da_complex = match input_dtype {
        DType::F64 => builder.add_operation(
            StdTensorOp::Convert {
                from: input_dtype,
                to: DType::C64,
            },
            vec![ValueRef::Local(da)],
            OperationRole::Linearized {
                active_mask: vec![true],
            },
        )[0],
        DType::F32 => builder.add_operation(
            StdTensorOp::Convert {
                from: input_dtype,
                to: DType::C32,
            },
            vec![ValueRef::Local(da)],
            OperationRole::Linearized {
                active_mask: vec![true],
            },
        )[0],
        DType::C64 | DType::C32 => da,
        DType::I32 | DType::I64 | DType::Bool => return Ok(vec![None, None]),
        // An externally defined scalar must fail explicitly here rather than
        // silently reporting that it has no derivative.
        DType::External(_) => {
            return Err(ADRuleError::invalid_input(
                "tenferro-linalg",
                ADRuleKind::Jvp,
                "an externally defined scalar has no linalg derivative",
            ));
        }
    };

    let dav = matmul_linear(
        builder,
        ValueRef::Local(da_complex),
        v.clone(),
        vec![true, false],
        rank,
    );
    let projected = solve_in_graph(builder, v, ValueRef::Local(dav), rank);
    let dw = extract_diag_linear(builder, projected);
    Ok(vec![Some(dw), None])
}

pub(crate) fn linearize_eig_values(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    input_dtype: DType,
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None]);
    };

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None]);
    };
    let input_shape = input_shape.as_slice();
    let rank = input_shape.len();
    let eig_outputs = builder.add_operation(
        linalg_std_op(LinalgOp::Eig { input_dtype }),
        vec![ValueRef::External(primal_in[0].clone())],
        OperationRole::Primary,
    );
    let v = ValueRef::Local(eig_outputs[1]);
    let da_complex = match input_dtype {
        DType::F64 => builder.add_operation(
            StdTensorOp::Convert {
                from: input_dtype,
                to: DType::C64,
            },
            vec![ValueRef::Local(da)],
            OperationRole::Linearized {
                active_mask: vec![true],
            },
        )[0],
        DType::F32 => builder.add_operation(
            StdTensorOp::Convert {
                from: input_dtype,
                to: DType::C32,
            },
            vec![ValueRef::Local(da)],
            OperationRole::Linearized {
                active_mask: vec![true],
            },
        )[0],
        DType::C64 | DType::C32 => da,
        DType::I32 | DType::I64 | DType::Bool => return Ok(vec![None]),
        // An externally defined scalar must fail explicitly here rather than
        // silently reporting that it has no derivative.
        DType::External(_) => {
            return Err(ADRuleError::invalid_input(
                "tenferro-linalg",
                ADRuleKind::Jvp,
                "an externally defined scalar has no linalg derivative",
            ));
        }
    };

    let dav = matmul_linear(
        builder,
        ValueRef::Local(da_complex),
        v.clone(),
        vec![true, false],
        rank,
    );
    let projected = solve_in_graph(builder, v, ValueRef::Local(dav), rank);
    let dw = extract_diag_linear(builder, projected);
    Ok(vec![Some(dw)])
}

// Given x and width in scaled units, restore one power of the scale.
// Neither the raw singular value nor the raw spectral gap is squared.
fn scaled_lorentzian(
    builder: &mut dyn PrimitiveRuleBuilder,
    x: LocalValueId,
    width: LocalValueId,
    scale: LocalValueId,
) -> LocalValueId {
    use ValueRef::Local;
    let x_sq = fixed_mul(builder, Local(x), Local(x));
    let width_sq = fixed_mul(builder, Local(width), Local(width));
    let denom = fixed_add(builder, Local(x_sq), Local(width_sq));
    let ratio = fixed_div(builder, Local(x), Local(denom));
    fixed_div(builder, Local(ratio), Local(scale))
}

// F is antisymmetric, so F .* (D S + (D S)^H) = W - W^H,
// W_ij = (F_ij s_j) D_ij. For V use s_i instead. Fold the last
// scale into the coefficient before applying it to the tangent.
fn svd_rotation(
    builder: &mut dyn PrimitiveRuleBuilder,
    scaled_f: LocalValueId,
    scale: LocalValueId,
    singular_values: LocalValueId,
    ds_mat: LocalValueId,
    rank: usize,
    dtype: DType,
) -> LocalValueId {
    use ValueRef::Local;
    let weighted = fixed_mul(builder, Local(scaled_f), Local(singular_values));
    let coeff = fixed_div(builder, Local(weighted), Local(scale));
    let coeff = convert_fixed_ref_to_dtype(builder, Local(coeff), real_values_dtype(dtype), dtype);
    let w = hadamard_fixed_linear(builder, coeff, ds_mat);
    let wh = adjoint_matrix_linear(builder, w, rank, dtype);
    linear_sub(builder, w, wh)
}

/// `s_inv` for the orthogonal-complement term of a factor with `rows` rows and
/// `k` columns: `s_inv` itself for `rows > k`, zero for a square factor.
///
/// A square factor has no complement, so `(I - U U^H) dA V` is pure roundoff
/// there. With concrete extents the caller drops the term. A program derived
/// with symbolic extents (every eager per-node derivative) has to keep it, and
/// at a zero singular value the derivative of `s_inv` is `1 / eps^2`, which
/// turns that roundoff into the result (tenferro-rs#3434). Selecting a constant
/// zero drops the value and all its derivatives.
fn complement_s_inv(
    builder: &mut dyn PrimitiveRuleBuilder,
    s_inv: LocalValueId,
    rows: &DimExpr,
    k: &DimExpr,
    batch_shape: &[DimExpr],
    dtype: DType,
) -> ADRuleResult<LocalValueId> {
    use ValueRef::Local;
    let op = "linearize_svd";
    // `rows - k` as a value: the sum of that many ones.
    let excess = DimExpr::Sub(Box::new(rows.clone()), Box::new(k.clone()));
    let ones = broadcast_scalar_constant_with_dtype(builder, 1.0, vec![excess], dtype, op)?;
    let excess = fixed_unary(
        builder,
        StdTensorOp::ReduceSum { axes: vec![0] },
        Local(ones),
    );
    let shape = vector_shape(k.clone(), batch_shape);
    let excess = broadcast_in_dim_fixed(builder, Local(excess), shape.clone(), vec![]);
    let zero = broadcast_scalar_constant_with_dtype(builder, 0.0, shape, dtype, op)?;
    let has_complement = fixed_binary(
        builder,
        StdTensorOp::Compare(tenferro_runtime::CompareDir::Gt),
        Local(excess),
        Local(zero),
    );
    Ok(builder.add_operation(
        StdTensorOp::Select,
        vec![Local(has_complement), Local(s_inv), Local(zero)],
        OperationRole::Primary,
    )[0])
}

pub(crate) fn linearize_svd(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    primal_out: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    eps: f64,
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None, None, None]);
    };

    let u_active = ctx.is_value_active_in_linearize(&primal_out[0]);
    let s_active = ctx.is_value_active_in_linearize(&primal_out[1]);
    let vt_active = ctx.is_value_active_in_linearize(&primal_out[2]);
    if !u_active && !s_active && !vt_active {
        return Ok(vec![None, None, None]);
    }

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None, None, None]);
    };
    let input_shape = input_shape.as_slice();
    let (m, n, batch_shape) = matrix_shape_parts(input_shape, "linearize_svd");
    let concrete_dims = concrete_rectangular_dims(m, n, ctx, "linearize_svd")?;
    let matrix_rank = input_shape.len();
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;
    let k = DimExpr::min(m.clone(), n.clone());
    let u = ValueRef::External(primal_out[0].clone());
    let s = ValueRef::External(primal_out[1].clone());
    let vt = ValueRef::External(primal_out[2].clone());
    let s_dtype = ctx.dtype_of(&s)?;

    let uh = adjoint_matrix_fixed(builder, u.clone(), matrix_rank, dtype);
    let v = adjoint_matrix_fixed(builder, vt.clone(), matrix_rank, dtype);
    let tmp = matmul_linear(
        builder,
        ValueRef::Local(uh),
        ValueRef::Local(da),
        vec![false, true],
        matrix_rank,
    );
    let ds_mat = matmul_linear(
        builder,
        ValueRef::Local(tmp),
        ValueRef::Local(v),
        vec![true, false],
        matrix_rank,
    );
    let ds = s_active.then(|| {
        let ds = extract_diag_linear(builder, ds_mat);
        convert_linear_to_dtype(builder, ds, dtype, s_dtype)
    });

    if !u_active && !vt_active {
        return Ok(vec![None, ds, None]);
    }

    if s_dtype == DType::F32 && eps > 0.0 && (!(eps as f32).is_finite() || eps as f32 == 0.0) {
        return Err(ADRuleError::invalid_input(
            "tenferro-linalg.linearize_svd",
            ADRuleKind::Jvp,
            format!("derivative_eps {eps} must remain positive and finite in F32"),
        ));
    }

    let diag_s = embed_diag_fixed(builder, s.clone());
    let ones_mat = one_like_fixed(builder, s_dtype, ValueRef::Local(diag_s), matrix_rank);
    let s_dim = matmul_fixed(
        builder,
        ValueRef::Local(ones_mat),
        ValueRef::Local(diag_s),
        matrix_rank,
    );
    let s_dim_t = matmul_fixed(
        builder,
        ValueRef::Local(diag_s),
        ValueRef::Local(ones_mat),
        matrix_rank,
    );
    // Use eps from SvdOptions::derivative_eps. With d = s_j - s_i and
    // t = max(|d|, sqrt(eps)), form (s_j^2 - s_i^2)/t^2 and eps/t^2.
    // Multiply each singular value by d/t before dividing by t again.
    // This gives zero for equal values and avoids overflowing their sum.
    use ValueRef::Local;
    let root_eps = broadcast_scalar_constant_with_dtype(
        builder,
        eps.sqrt(),
        matrix_shape(k.clone(), k.clone(), batch_shape),
        s_dtype,
        "linearize_svd",
    )?;
    let diff = fixed_sub(builder, Local(s_dim), Local(s_dim_t));
    let abs_diff = fixed_unary(builder, StdTensorOp::Abs, Local(diff));
    let scale = fixed_binary(
        builder,
        StdTensorOp::Maximum,
        Local(abs_diff),
        Local(root_eps),
    );
    let d = fixed_div(builder, Local(diff), Local(scale));
    let term = |builder: &mut dyn PrimitiveRuleBuilder, sigma| {
        let product = fixed_mul(builder, Local(d), Local(sigma));
        fixed_div(builder, Local(product), Local(scale))
    };
    let col = term(builder, s_dim);
    let row = term(builder, s_dim_t);
    let gap = fixed_add(builder, Local(col), Local(row));
    let root_width = fixed_div(builder, Local(root_eps), Local(scale));
    let width = fixed_mul(builder, Local(root_width), Local(root_width));
    // On the diagonal scale = sqrt(eps), so width and the normalized
    // denominator are already one. Select a constant zero to keep RoF/RoR
    // cotangents out of the diagonal gap and preserve off-diagonal -0.
    let raw = scaled_lorentzian(builder, gap, width, scale);
    let s_ones = one_like_fixed(builder, s_dtype, s.clone(), matrix_rank - 1);
    let eye = embed_diag_fixed(builder, Local(s_ones));
    let mask = fixed_sub(builder, Local(ones_mat), Local(eye));
    let offdiag = fixed_binary(
        builder,
        StdTensorOp::Compare(tenferro_runtime::CompareDir::Eq),
        Local(mask),
        Local(ones_mat),
    );
    let scaled_f = builder.add_operation(
        StdTensorOp::Select,
        vec![Local(offdiag), Local(raw), Local(mask)],
        OperationRole::Primary,
    )[0];

    let need_u_complement =
        u_active && concrete_dims.is_none_or(|(m_size, n_size)| m_size > n_size);
    let need_v_complement =
        vt_active && concrete_dims.is_none_or(|(m_size, n_size)| n_size > m_size);
    let s_inv = if u_active || need_v_complement {
        let epsilon = broadcast_scalar_constant_with_dtype(
            builder,
            eps,
            vector_shape(k.clone(), batch_shape),
            s_dtype,
            "linearize_svd",
        )?;
        // Exact rescaling of s/(s^2 + eps^2), including s = 0.
        let t = fixed_binary(builder, StdTensorOp::Maximum, s.clone(), Local(epsilon));
        let x = fixed_div(builder, s.clone(), Local(t));
        let width = fixed_div(builder, Local(epsilon), Local(t));
        Some(scaled_lorentzian(builder, x, width, t))
    } else {
        None
    };

    let du = if let Some(s_inv_id) = s_inv.filter(|_| u_active) {
        let s_inv_mat = embed_diag_fixed(builder, ValueRef::Local(s_inv_id));
        let s_inv_mat =
            convert_fixed_ref_to_dtype(builder, ValueRef::Local(s_inv_mat), s_dtype, dtype);

        let ds_h = adjoint_matrix_linear(builder, ds_mat, matrix_rank, dtype);
        let anti_hermitian = linear_sub(builder, ds_mat, ds_h);
        // Matches JAX's complex gauge correction: 0.5 * (dS - dS^H) * diag(1 / s).
        let d_udv_diag = hadamard_fixed_linear(builder, s_inv_mat, anti_hermitian);
        let d_udv_diag = linear_scale_with_dtype(
            builder,
            d_udv_diag,
            0.5,
            matrix_shape(k.clone(), k.clone(), batch_shape),
            dtype,
            "linearize_svd",
        )?;

        let du_inner = svd_rotation(builder, scaled_f, scale, s_dim, ds_mat, matrix_rank, dtype);
        let du_inner = linear_add(builder, du_inner, d_udv_diag);
        let mut du = matmul_linear(
            builder,
            u.clone(),
            ValueRef::Local(du_inner),
            vec![false, true],
            matrix_rank,
        );

        if need_u_complement {
            let d_av = matmul_linear(
                builder,
                ValueRef::Local(da),
                ValueRef::Local(v),
                vec![true, false],
                matrix_rank,
            );
            let ut_d_av = matmul_linear(
                builder,
                ValueRef::Local(uh),
                ValueRef::Local(d_av),
                vec![false, true],
                matrix_rank,
            );
            let u_ut_d_av = matmul_linear(
                builder,
                u.clone(),
                ValueRef::Local(ut_d_av),
                vec![false, true],
                matrix_rank,
            );
            let proj = linear_sub(builder, d_av, u_ut_d_av);
            let s_inv_id = if concrete_dims.is_some() {
                s_inv_id
            } else {
                complement_s_inv(builder, s_inv_id, m, &k, batch_shape, s_dtype)?
            };
            let s_inv_broadcast = broadcast_in_dim_fixed(
                builder,
                ValueRef::Local(s_inv_id),
                matrix_shape(m, &k, batch_shape),
                vector_to_matrix_broadcast_dims(batch_shape.len()),
            );
            let s_inv_broadcast = convert_fixed_ref_to_dtype(
                builder,
                ValueRef::Local(s_inv_broadcast),
                s_dtype,
                dtype,
            );
            let correction = hadamard_fixed_linear(builder, s_inv_broadcast, proj);
            du = linear_add(builder, du, correction);
        }
        Some(du)
    } else {
        None
    };

    let dvt = if vt_active {
        let dv_inner = svd_rotation(
            builder,
            scaled_f,
            scale,
            s_dim_t,
            ds_mat,
            matrix_rank,
            dtype,
        );
        let mut dv = matmul_linear(
            builder,
            ValueRef::Local(v),
            ValueRef::Local(dv_inner),
            vec![false, true],
            matrix_rank,
        );

        if let Some(s_inv_id) = s_inv.filter(|_| need_v_complement) {
            let da_h = adjoint_matrix_linear(builder, da, matrix_rank, dtype);
            let d_ahu = matmul_linear(
                builder,
                ValueRef::Local(da_h),
                u.clone(),
                vec![true, false],
                matrix_rank,
            );
            let vt_d_ahu = matmul_linear(
                builder,
                vt.clone(),
                ValueRef::Local(d_ahu),
                vec![false, true],
                matrix_rank,
            );
            let v_vt_d_ahu = matmul_linear(
                builder,
                ValueRef::Local(v),
                ValueRef::Local(vt_d_ahu),
                vec![false, true],
                matrix_rank,
            );
            let proj = linear_sub(builder, d_ahu, v_vt_d_ahu);
            let s_inv_id = if concrete_dims.is_some() {
                s_inv_id
            } else {
                complement_s_inv(builder, s_inv_id, n, &k, batch_shape, s_dtype)?
            };
            let s_inv_broadcast = broadcast_in_dim_fixed(
                builder,
                ValueRef::Local(s_inv_id),
                matrix_shape(n, &k, batch_shape),
                vector_to_matrix_broadcast_dims(batch_shape.len()),
            );
            let s_inv_broadcast = convert_fixed_ref_to_dtype(
                builder,
                ValueRef::Local(s_inv_broadcast),
                s_dtype,
                dtype,
            );
            let correction = hadamard_fixed_linear(builder, s_inv_broadcast, proj);
            dv = linear_add(builder, dv, correction);
        }

        Some(adjoint_matrix_linear(builder, dv, matrix_rank, dtype))
    } else {
        None
    };

    Ok(vec![du, ds, dvt])
}

pub(crate) fn linearize_svd_values(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    eps: f64,
    driver: SvdDriver,
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None]);
    };

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None]);
    };
    let input_shape = input_shape.as_slice();
    let matrix_rank = input_shape.len();
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;
    let svd_outputs = builder.add_operation(
        linalg_std_op(LinalgOp::Svd {
            derivative_eps: eps,
            gauge: SvdGauge::Raw,
            driver,
        }),
        vec![ValueRef::External(primal_in[0].clone())],
        OperationRole::Primary,
    );
    let u = ValueRef::Local(svd_outputs[0]);
    let vt = ValueRef::Local(svd_outputs[2]);
    let uh = adjoint_matrix_fixed(builder, u, matrix_rank, dtype);
    let v = adjoint_matrix_fixed(builder, vt, matrix_rank, dtype);
    let tmp = matmul_linear(
        builder,
        ValueRef::Local(uh),
        ValueRef::Local(da),
        vec![false, true],
        matrix_rank,
    );
    let ds_mat = matmul_linear(
        builder,
        ValueRef::Local(tmp),
        ValueRef::Local(v),
        vec![true, false],
        matrix_rank,
    );
    let values_dtype = real_values_dtype(dtype);
    let ds = extract_diag_linear(builder, ds_mat);
    Ok(vec![Some(convert_linear_to_dtype(
        builder,
        ds,
        dtype,
        values_dtype,
    ))])
}

pub(crate) fn linearize_eigh(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    primal_out: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    eps: f64,
    uplo: Uplo,
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None, None]);
    };

    let w_active = ctx.is_value_active_in_linearize(&primal_out[0]);
    let v_active = ctx.is_value_active_in_linearize(&primal_out[1]);
    if !w_active && !v_active {
        return Ok(vec![None, None]);
    }

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None, None]);
    };
    let input_shape = input_shape.as_slice();
    let (n, _, batch_shape) = matrix_shape_parts(input_shape, "linearize_eigh");
    let matrix_rank = input_shape.len();
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;
    let w = ValueRef::External(primal_out[0].clone());
    let w_dtype = ctx.dtype_of(&w)?;
    let v = ValueRef::External(primal_out[1].clone());
    let da_self_adjoint = self_adjoint_from_triangle_linear(
        builder,
        da,
        matrix_rank,
        dtype,
        vector_shape(n.clone(), batch_shape),
        uplo,
        "linearize_eigh",
    )?;

    let vh = adjoint_matrix_fixed(builder, v.clone(), matrix_rank, dtype);
    let tmp = matmul_linear(
        builder,
        ValueRef::Local(vh),
        ValueRef::Local(da_self_adjoint),
        vec![false, true],
        matrix_rank,
    );
    if !v_active {
        // Only the eigenvalues are differentiated, so the projection is not needed.
        let dw = eigenvalue_tangent(builder, v, tmp, matrix_rank, dtype);
        return Ok(vec![Some(dw), None]);
    }

    let projected = matmul_linear(
        builder,
        ValueRef::Local(tmp),
        v.clone(),
        vec![true, false],
        matrix_rank,
    );
    let dw = if w_active {
        let dw = extract_diag_linear(builder, projected);
        Some(convert_linear_to_dtype(builder, dw, dtype, w_dtype))
    } else {
        None
    };

    let diag_w = embed_diag_fixed(builder, w.clone());
    let ones_mat = one_like_fixed(builder, w_dtype, ValueRef::Local(diag_w), matrix_rank);
    let w_col = matmul_fixed(
        builder,
        ValueRef::Local(diag_w),
        ValueRef::Local(ones_mat),
        matrix_rank,
    );
    let w_row = matmul_fixed(
        builder,
        ValueRef::Local(ones_mat),
        ValueRef::Local(diag_w),
        matrix_rank,
    );
    let w_ones = one_like_fixed(builder, w_dtype, w.clone(), matrix_rank - 1);
    let diff = fixed_sub(builder, ValueRef::Local(w_row), ValueRef::Local(w_col));
    let f = regularized_offdiag_reciprocal(
        builder,
        diff,
        ones_mat,
        w_ones,
        OffdiagReciprocalSpec {
            eps,
            shape: matrix_shape(n.clone(), n.clone(), batch_shape),
            dtype: w_dtype,
            op: "linearize_eigh",
        },
    )?;
    let f = convert_fixed_ref_to_dtype(builder, ValueRef::Local(f), w_dtype, dtype);
    let fm = hadamard_fixed_linear(builder, f, projected);
    let dv = matmul_linear(
        builder,
        v,
        ValueRef::Local(fm),
        vec![false, true],
        matrix_rank,
    );

    Ok(vec![dw, Some(dv)])
}

struct OffdiagReciprocalSpec {
    eps: f64,
    shape: Vec<DimExpr>,
    dtype: DType,
    op: &'static str,
}

/// Regularized off-diagonal Cauchy reciprocal `F_ij = gap_ij / (gap_ij^2 + eps^2)`
/// for `i != j` and `F_ii = 0`.
///
/// The diagonal of `gap` is identically zero (`w_i - w_i` or `s_i^2 - s_i^2`).
/// Adding `I` to the denominator before dividing keeps `safe_denom_ii = 1 + eps^2`
/// instead of `eps^2`, avoiding `(eps^2)^2` underflow to `0` (`NaN`) in `F32`/`C32`
/// second derivatives. Selecting a constant zero on the diagonal projects
/// cotangents before division, avoiding cancellation of `+/- 1/eps^2` terms
/// in the eigenvalue or singular-value cotangents.
fn regularized_offdiag_reciprocal(
    builder: &mut dyn PrimitiveRuleBuilder,
    gap: LocalValueId,
    ones_mat: LocalValueId,
    diag_ones: LocalValueId,
    spec: OffdiagReciprocalSpec,
) -> ADRuleResult<LocalValueId> {
    let gap_sq = fixed_mul(builder, ValueRef::Local(gap), ValueRef::Local(gap));
    let eps_sq = fixed_scale_with_dtype(
        builder,
        ValueRef::Local(ones_mat),
        spec.eps * spec.eps,
        spec.shape,
        spec.dtype,
        spec.op,
    )?;
    let safe_gap = fixed_add(builder, ValueRef::Local(gap_sq), ValueRef::Local(eps_sq));
    let eye = embed_diag_fixed(builder, ValueRef::Local(diag_ones));
    let safe_denom = fixed_add(builder, ValueRef::Local(safe_gap), ValueRef::Local(eye));
    let raw = fixed_div(builder, ValueRef::Local(gap), ValueRef::Local(safe_denom));
    // Reuse I to form the mask. Select preserves even an off-diagonal -0
    // that adding the two strict triangles of the quotient would turn into +0.
    let mask = fixed_sub(builder, ValueRef::Local(ones_mat), ValueRef::Local(eye));
    let offdiag = fixed_binary(
        builder,
        StdTensorOp::Compare(tenferro_runtime::CompareDir::Eq),
        ValueRef::Local(mask),
        ValueRef::Local(ones_mat),
    );
    Ok(builder.add_operation(
        StdTensorOp::Select,
        vec![
            ValueRef::Local(offdiag),
            ValueRef::Local(raw),
            ValueRef::Local(mask),
        ],
        OperationRole::Primary,
    )[0])
}

pub(crate) fn linearize_eigh_values(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    eps: f64,
    driver: EighDriver,
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None]);
    };

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None]);
    };
    let input_shape = input_shape.as_slice();
    let matrix_rank = input_shape.len();
    let (n, _, batch_shape) = matrix_shape_parts(input_shape, "linearize_eigh_values");
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;
    let eigh_outputs = builder.add_operation(
        linalg_std_op(LinalgOp::Eigh {
            derivative_eps: eps,
            gauge: EighGauge::Raw,
            driver,
            // The values-only tangent has no batch policy, so its recomputed
            // spectrum accepts the per-matrix fallback.
            batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
            uplo: Uplo::Lower,
        }),
        vec![ValueRef::External(primal_in[0].clone())],
        OperationRole::Primary,
    );
    let v = ValueRef::Local(eigh_outputs[1]);
    let da_self_adjoint = self_adjoint_from_triangle_linear(
        builder,
        da,
        matrix_rank,
        dtype,
        vector_shape(n.clone(), batch_shape),
        Uplo::Lower,
        "linearize_eigh_values",
    )?;
    let vh = adjoint_matrix_fixed(builder, v.clone(), matrix_rank, dtype);
    let tmp = matmul_linear(
        builder,
        ValueRef::Local(vh),
        ValueRef::Local(da_self_adjoint),
        vec![false, true],
        matrix_rank,
    );
    Ok(vec![Some(eigenvalue_tangent(
        builder,
        v,
        tmp,
        matrix_rank,
        dtype,
    ))])
}

/// `diag(V^H dA V)` from `V^H dA`, without the projection itself.
///
/// The diagonal is the rowwise dot of `V^H dA` with `conj(V^H)`, which is `V^T`:
/// the Hadamard factor must be conjugated for complex inputs. A Hadamard product
/// plus one reduction replaces the second matmul, and the pullback of that
/// reduction then costs one matmul instead of two.
fn eigenvalue_tangent(
    builder: &mut dyn PrimitiveRuleBuilder,
    v: ValueRef<StdTensorOp>,
    vh_da: LocalValueId,
    matrix_rank: usize,
    dtype: DType,
) -> LocalValueId {
    let vt = transpose_matrix_fixed(builder, v, matrix_rank);
    let scaled = hadamard_fixed_linear(builder, ValueRef::Local(vt), vh_da);
    let reduced = builder.add_operation(
        StdTensorOp::ReduceSum { axes: vec![1] },
        vec![ValueRef::Local(scaled)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0];
    convert_linear_to_dtype(builder, reduced, dtype, real_values_dtype(dtype))
}

pub(crate) fn linearize_cholesky(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    primal_out: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None]);
    };

    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None]);
    };
    let input_shape = input_shape.as_slice();
    let matrix_rank = input_shape.len();
    let (n, _, batch_shape) = matrix_shape_parts(input_shape, "linearize_cholesky");
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;
    let l = ValueRef::External(primal_out[0].clone());
    let da_self_adjoint = self_adjoint_from_triangle_linear(
        builder,
        da,
        matrix_rank,
        dtype,
        vector_shape(n.clone(), batch_shape),
        Uplo::Lower,
        "linearize_cholesky",
    )?;
    let l_conj = conjugate_primal_if_dtype_complex(builder, l.clone(), dtype);

    let tmp = builder.add_operation(
        linalg_std_op(LinalgOp::TriangularSolve {
            left_side: false,
            lower: true,
            transpose_a: true,
            unit_diagonal: false,
        }),
        vec![l_conj, ValueRef::Local(da_self_adjoint)],
        OperationRole::Linearized {
            active_mask: vec![false, true],
        },
    )[0];
    let s = builder.add_operation(
        linalg_std_op(LinalgOp::TriangularSolve {
            left_side: true,
            lower: true,
            transpose_a: false,
            unit_diagonal: false,
        }),
        vec![l.clone(), ValueRef::Local(tmp)],
        OperationRole::Linearized {
            active_mask: vec![false, true],
        },
    )[0];

    let strict_lower = builder.add_operation(
        StdTensorOp::Tril { k: -1 },
        vec![ValueRef::Local(s)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0];
    let diag_s = extract_diag_linear(builder, s);
    let half_diag = linear_scale_with_dtype(
        builder,
        diag_s,
        0.5,
        vector_shape(n.clone(), batch_shape),
        dtype,
        "linearize_cholesky",
    )?;
    let half_diag_mat = embed_diag_linear(builder, half_diag);
    let phi_s = linear_add(builder, strict_lower, half_diag_mat);
    let dl = matmul_linear(
        builder,
        l,
        ValueRef::Local(phi_s),
        vec![false, true],
        matrix_rank,
    );

    Ok(vec![Some(dl)])
}

pub(crate) fn linearize_qr(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    primal_out: &[ValueKey<StdTensorOp>],
    tangent_in: &[Option<LocalValueId>],
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    let Some(da) = tangent_in[0] else {
        return Ok(vec![None, None]);
    };
    let q_active = ctx.is_value_active_in_linearize(&primal_out[0]);
    let r_active = ctx.is_value_active_in_linearize(&primal_out[1]);
    linearize_qr_with_factors(
        builder,
        primal_in,
        da,
        ValueRef::External(primal_out[0].clone()),
        ValueRef::External(primal_out[1].clone()),
        q_active,
        r_active,
        ctx,
    )
}

// INVARIANT: the operands, activity flags, and shape context are the complete QR rule contract.
#[allow(clippy::too_many_arguments)]
fn linearize_qr_with_factors(
    builder: &mut dyn PrimitiveRuleBuilder,
    primal_in: &[ValueKey<StdTensorOp>],
    da: LocalValueId,
    q: ValueRef<StdTensorOp>,
    r: ValueRef<StdTensorOp>,
    q_active: bool,
    r_active: bool,
    ctx: &mut ShapeGuardContext,
) -> ADRuleResult<Vec<Option<LocalValueId>>> {
    if !q_active && !r_active {
        return Ok(vec![None, None]);
    }
    let Some(input_shape) = primal_matrix_input_shape(ctx, primal_in)? else {
        return Ok(vec![None, None]);
    };
    let input_shape = input_shape.as_slice();
    let (m, n, batch_shape) = matrix_shape_parts(input_shape, "linearize_qr");
    let concrete_dims = concrete_rectangular_dims(m, n, ctx, "linearize_qr")?;
    let matrix_rank = input_shape.len();
    let dtype = ctx.dtype_of(&ValueRef::External(primal_in[0].clone()))?;

    if let Some((m_size, n_size)) = concrete_dims.filter(|(m_size, n_size)| n_size > m_size) {
        let qh = adjoint_matrix_fixed(builder, q.clone(), matrix_rank, dtype);
        let leading_selector =
            leading_column_selector_fixed(builder, dtype, m_size, n_size, batch_shape, r.clone());
        let leading_selector_t =
            transpose_matrix_fixed(builder, ValueRef::Local(leading_selector), matrix_rank);
        let da_leading = matmul_linear(
            builder,
            ValueRef::Local(da),
            ValueRef::Local(leading_selector_t),
            vec![true, false],
            matrix_rank,
        );
        let r_leading = matmul_fixed(
            builder,
            r.clone(),
            ValueRef::Local(leading_selector_t),
            matrix_rank,
        );
        let r_leading_h =
            adjoint_matrix_fixed(builder, ValueRef::Local(r_leading), matrix_rank, dtype);
        let da_leading_h = adjoint_matrix_linear(builder, da_leading, matrix_rank, dtype);
        let dx_rinv_h = builder.add_operation(
            linalg_std_op(LinalgOp::TriangularSolve {
                left_side: true,
                lower: true,
                transpose_a: false,
                unit_diagonal: false,
            }),
            vec![ValueRef::Local(r_leading_h), ValueRef::Local(da_leading_h)],
            OperationRole::Linearized {
                active_mask: vec![false, true],
            },
        )[0];
        let dx_rinv = adjoint_matrix_linear(builder, dx_rinv_h, matrix_rank, dtype);
        let qt_dx_rinv = matmul_linear(
            builder,
            ValueRef::Local(qh),
            ValueRef::Local(dx_rinv),
            vec![false, true],
            matrix_rank,
        );
        let qt_dx_rinv_h = adjoint_matrix_linear(builder, qt_dx_rinv, matrix_rank, dtype);
        let sym = linear_add(builder, qt_dx_rinv, qt_dx_rinv_h);
        let upper = builder.add_operation(
            StdTensorOp::Triu { k: 1 },
            vec![ValueRef::Local(sym)],
            OperationRole::Linearized {
                active_mask: vec![true],
            },
        )[0];
        let sym_diag = extract_diag_linear(builder, sym);
        let half_sym_diag = linear_scale_with_dtype(
            builder,
            sym_diag,
            0.5,
            vector_shape(m.clone(), batch_shape),
            dtype,
            "linearize_qr",
        )?;
        let half_sym_diag_mat = embed_diag_linear(builder, half_sym_diag);
        let dr_leading_hat = linear_add(builder, upper, half_sym_diag_mat);

        let dq = if q_active {
            let q_dr_leading_hat = matmul_linear(
                builder,
                q.clone(),
                ValueRef::Local(dr_leading_hat),
                vec![false, true],
                matrix_rank,
            );
            Some(linear_sub(builder, dx_rinv, q_dr_leading_hat))
        } else {
            None
        };

        let mut dr = if r_active {
            let dr_leading = matmul_linear(
                builder,
                ValueRef::Local(dr_leading_hat),
                ValueRef::Local(r_leading),
                vec![true, false],
                matrix_rank,
            );
            Some(matmul_linear(
                builder,
                ValueRef::Local(dr_leading),
                ValueRef::Local(leading_selector),
                vec![true, false],
                matrix_rank,
            ))
        } else {
            None
        };

        let trailing_cols = n_size - m_size;
        if r_active && trailing_cols > 0 {
            let trailing_selector = trailing_column_selector_fixed(
                builder,
                dtype,
                m_size,
                trailing_cols,
                batch_shape,
                r.clone(),
            );
            let trailing_selector_t =
                transpose_matrix_fixed(builder, ValueRef::Local(trailing_selector), matrix_rank);
            let da_trailing = matmul_linear(
                builder,
                ValueRef::Local(da),
                ValueRef::Local(trailing_selector_t),
                vec![true, false],
                matrix_rank,
            );
            let r_trailing = matmul_fixed(
                builder,
                r.clone(),
                ValueRef::Local(trailing_selector_t),
                matrix_rank,
            );
            let qt_da_trailing = matmul_linear(
                builder,
                ValueRef::Local(qh),
                ValueRef::Local(da_trailing),
                vec![false, true],
                matrix_rank,
            );
            let omega = linear_sub(builder, qt_dx_rinv, dr_leading_hat);
            let omega_r_trailing = matmul_linear(
                builder,
                ValueRef::Local(omega),
                ValueRef::Local(r_trailing),
                vec![true, false],
                matrix_rank,
            );
            let dr_trailing = linear_sub(builder, qt_da_trailing, omega_r_trailing);
            let dr_trailing_full = matmul_linear(
                builder,
                ValueRef::Local(dr_trailing),
                ValueRef::Local(trailing_selector),
                vec![true, false],
                matrix_rank,
            );
            if let Some(current_dr) = dr {
                dr = Some(linear_add(builder, current_dr, dr_trailing_full));
            }
        }

        return Ok(vec![dq, dr]);
    }

    if concrete_dims.is_none() {
        let k = DimExpr::min(m.clone(), n.clone());
        let qh = adjoint_matrix_fixed(builder, q.clone(), matrix_rank, dtype);
        let leading_selector = leading_column_selector_symbolic(
            builder,
            dtype,
            k.clone(),
            n.clone(),
            batch_shape,
            r.clone(),
        );
        let leading_selector_t =
            transpose_matrix_fixed(builder, ValueRef::Local(leading_selector), matrix_rank);
        let da_leading = matmul_linear(
            builder,
            ValueRef::Local(da),
            ValueRef::Local(leading_selector_t),
            vec![true, false],
            matrix_rank,
        );
        let r_leading = matmul_fixed(
            builder,
            r.clone(),
            ValueRef::Local(leading_selector_t),
            matrix_rank,
        );
        let r_leading_h =
            adjoint_matrix_fixed(builder, ValueRef::Local(r_leading), matrix_rank, dtype);
        let da_leading_h = adjoint_matrix_linear(builder, da_leading, matrix_rank, dtype);
        let dx_rinv_h = builder.add_operation(
            linalg_std_op(LinalgOp::TriangularSolve {
                left_side: true,
                lower: true,
                transpose_a: false,
                unit_diagonal: false,
            }),
            vec![ValueRef::Local(r_leading_h), ValueRef::Local(da_leading_h)],
            OperationRole::Linearized {
                active_mask: vec![false, true],
            },
        )[0];
        let dx_rinv = adjoint_matrix_linear(builder, dx_rinv_h, matrix_rank, dtype);
        let qt_dx_rinv = matmul_linear(
            builder,
            ValueRef::Local(qh),
            ValueRef::Local(dx_rinv),
            vec![false, true],
            matrix_rank,
        );
        let qt_dx_rinv_h = adjoint_matrix_linear(builder, qt_dx_rinv, matrix_rank, dtype);
        let sym = linear_add(builder, qt_dx_rinv, qt_dx_rinv_h);
        let upper = builder.add_operation(
            StdTensorOp::Triu { k: 1 },
            vec![ValueRef::Local(sym)],
            OperationRole::Linearized {
                active_mask: vec![true],
            },
        )[0];
        let sym_diag = extract_diag_linear(builder, sym);
        let half_sym_diag = linear_scale_with_dtype(
            builder,
            sym_diag,
            0.5,
            vector_shape(k, batch_shape),
            dtype,
            "linearize_qr",
        )?;
        let half_sym_diag_mat = embed_diag_linear(builder, half_sym_diag);
        let dr_leading_hat = linear_add(builder, upper, half_sym_diag_mat);

        let dq = if q_active {
            let q_dr_leading_hat = matmul_linear(
                builder,
                q.clone(),
                ValueRef::Local(dr_leading_hat),
                vec![false, true],
                matrix_rank,
            );
            Some(linear_sub(builder, dx_rinv, q_dr_leading_hat))
        } else {
            None
        };
        let dr = if r_active {
            let qt_da = matmul_linear(
                builder,
                ValueRef::Local(qh),
                ValueRef::Local(da),
                vec![false, true],
                matrix_rank,
            );
            let omega = linear_sub(builder, qt_dx_rinv, dr_leading_hat);
            let omega_r = matmul_linear(
                builder,
                ValueRef::Local(omega),
                r.clone(),
                vec![true, false],
                matrix_rank,
            );
            let base = linear_sub(builder, qt_da, omega_r);
            let base_leading = matmul_linear(
                builder,
                ValueRef::Local(base),
                ValueRef::Local(leading_selector_t),
                vec![true, false],
                matrix_rank,
            );
            let desired_leading = matmul_linear(
                builder,
                ValueRef::Local(dr_leading_hat),
                ValueRef::Local(r_leading),
                vec![true, false],
                matrix_rank,
            );
            let leading_correction = linear_sub(builder, desired_leading, base_leading);
            let full_correction = matmul_linear(
                builder,
                ValueRef::Local(leading_correction),
                ValueRef::Local(leading_selector),
                vec![true, false],
                matrix_rank,
            );
            Some(linear_add(builder, base, full_correction))
        } else {
            None
        };

        return Ok(vec![dq, dr]);
    }

    let r_h = adjoint_matrix_fixed(builder, r.clone(), matrix_rank, dtype);
    let da_h = adjoint_matrix_linear(builder, da, matrix_rank, dtype);
    let dx_rinv_h = builder.add_operation(
        linalg_std_op(LinalgOp::TriangularSolve {
            left_side: true,
            lower: true,
            transpose_a: false,
            unit_diagonal: false,
        }),
        vec![ValueRef::Local(r_h), ValueRef::Local(da_h)],
        OperationRole::Linearized {
            active_mask: vec![false, true],
        },
    )[0];
    let dx_rinv = adjoint_matrix_linear(builder, dx_rinv_h, matrix_rank, dtype);
    let qh = adjoint_matrix_fixed(builder, q.clone(), matrix_rank, dtype);
    let qt_dx_rinv = matmul_linear(
        builder,
        ValueRef::Local(qh),
        ValueRef::Local(dx_rinv),
        vec![false, true],
        matrix_rank,
    );
    let qt_dx_rinv_h = adjoint_matrix_linear(builder, qt_dx_rinv, matrix_rank, dtype);
    let sym = linear_add(builder, qt_dx_rinv, qt_dx_rinv_h);
    let upper = builder.add_operation(
        StdTensorOp::Triu { k: 1 },
        vec![ValueRef::Local(sym)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0];
    let sym_diag = extract_diag_linear(builder, sym);
    let half_sym_diag = linear_scale_with_dtype(
        builder,
        sym_diag,
        0.5,
        vector_shape(n.clone(), batch_shape),
        dtype,
        "linearize_qr",
    )?;
    let half_sym_diag_mat = embed_diag_linear(builder, half_sym_diag);
    let dr_hat = linear_add(builder, upper, half_sym_diag_mat);

    let dq = if q_active {
        let q_dr_hat = matmul_linear(
            builder,
            q.clone(),
            ValueRef::Local(dr_hat),
            vec![false, true],
            matrix_rank,
        );
        Some(linear_sub(builder, dx_rinv, q_dr_hat))
    } else {
        None
    };
    let dr = if r_active {
        Some(matmul_linear(
            builder,
            ValueRef::Local(dr_hat),
            r,
            vec![true, false],
            matrix_rank,
        ))
    } else {
        None
    };

    Ok(vec![dq, dr])
}

#[cfg(test)]
mod tests;
