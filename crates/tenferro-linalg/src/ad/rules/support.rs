use computegraph::types::{LocalValueId, OperationRole, ValueRef};
use num_complex::{Complex32, Complex64};
use tenferro_ad::extension::rule_support as ad_support;
use tenferro_ad::extension::{ADRuleError, ADRuleKind, ADRuleResult, PrimitiveRuleBuilder};
use tenferro_runtime::DimExpr;
use tenferro_runtime::StdTensorOp;
use tenferro_tensor::{DType, DotGeneralConfig, PadConfig};

use crate::extension::LinalgOp;
use crate::flags::Uplo;

use super::{conjugate_linear_if_dtype_complex, conjugate_primal_if_dtype_complex, linalg_std_op};

pub(super) fn solve_matrix_cotangent(
    builder: &mut dyn PrimitiveRuleBuilder,
    rhs_cotangent: LocalValueId,
    solution: ValueRef<StdTensorOp>,
    left_side: bool,
    transpose_a: bool,
    rank: usize,
    dtype: DType,
) -> LocalValueId {
    let negative_rhs_cotangent = linear_neg(builder, rhs_cotangent);
    let solution_h = adjoint_matrix_fixed(builder, solution, rank, dtype);
    let op_matrix_cotangent = if left_side {
        matmul_linear(
            builder,
            ValueRef::Local(negative_rhs_cotangent),
            ValueRef::Local(solution_h),
            vec![true, false],
            rank,
        )
    } else {
        matmul_linear(
            builder,
            ValueRef::Local(solution_h),
            ValueRef::Local(negative_rhs_cotangent),
            vec![false, true],
            rank,
        )
    };
    if transpose_a {
        transpose_matrix_linear(builder, op_matrix_cotangent, rank)
    } else {
        op_matrix_cotangent
    }
}

pub(super) fn solve_in_graph(
    builder: &mut dyn PrimitiveRuleBuilder,
    a: ValueRef<StdTensorOp>,
    b: ValueRef<StdTensorOp>,
    _rank: usize,
) -> LocalValueId {
    let lu_outputs = builder.add_operation(
        linalg_std_op(LinalgOp::LuFactor),
        vec![a.clone()],
        OperationRole::Primary,
    );
    builder.add_operation(
        linalg_std_op(LinalgOp::LuSolvePrepared {
            transpose_a: false,
            conjugate_a: false,
        }),
        vec![
            a,
            ValueRef::Local(lu_outputs[0]),
            ValueRef::Local(lu_outputs[1]),
            b,
        ],
        OperationRole::Linearized {
            active_mask: vec![false, false, false, true],
        },
    )[0]
}

pub(super) fn fixed_unary(
    builder: &mut dyn PrimitiveRuleBuilder,
    op: StdTensorOp,
    input: ValueRef<StdTensorOp>,
) -> LocalValueId {
    builder.add_operation(op, vec![input], OperationRole::Primary)[0]
}

pub(super) fn fixed_binary(
    builder: &mut dyn PrimitiveRuleBuilder,
    op: StdTensorOp,
    lhs: ValueRef<StdTensorOp>,
    rhs: ValueRef<StdTensorOp>,
) -> LocalValueId {
    builder.add_operation(op, vec![lhs, rhs], OperationRole::Primary)[0]
}

pub(super) fn linear_unary(
    builder: &mut dyn PrimitiveRuleBuilder,
    op: StdTensorOp,
    input: LocalValueId,
) -> LocalValueId {
    builder.add_operation(
        op,
        vec![ValueRef::Local(input)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0]
}

pub(super) fn linear_binary(
    builder: &mut dyn PrimitiveRuleBuilder,
    op: StdTensorOp,
    lhs: LocalValueId,
    rhs: LocalValueId,
) -> LocalValueId {
    builder.add_operation(
        op,
        vec![ValueRef::Local(lhs), ValueRef::Local(rhs)],
        OperationRole::Linearized {
            active_mask: vec![true, true],
        },
    )[0]
}

pub(super) fn fixed_add(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: ValueRef<StdTensorOp>,
    rhs: ValueRef<StdTensorOp>,
) -> LocalValueId {
    fixed_binary(builder, StdTensorOp::Add, lhs, rhs)
}

pub(super) fn fixed_mul(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: ValueRef<StdTensorOp>,
    rhs: ValueRef<StdTensorOp>,
) -> LocalValueId {
    fixed_binary(builder, StdTensorOp::Mul, lhs, rhs)
}

pub(super) fn fixed_div(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: ValueRef<StdTensorOp>,
    rhs: ValueRef<StdTensorOp>,
) -> LocalValueId {
    fixed_binary(builder, StdTensorOp::Div, lhs, rhs)
}

pub(super) fn convert_fixed_ref_to_dtype(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: ValueRef<StdTensorOp>,
    from: DType,
    to: DType,
) -> ValueRef<StdTensorOp> {
    if from == to {
        return input;
    }
    ValueRef::Local(
        builder.add_operation(
            StdTensorOp::Convert { from, to },
            vec![input],
            OperationRole::Linearized {
                active_mask: vec![false],
            },
        )[0],
    )
}

pub(super) fn fixed_scale_with_dtype(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: ValueRef<StdTensorOp>,
    factor: f64,
    shape: Vec<DimExpr>,
    dtype: DType,
    op: &'static str,
) -> ADRuleResult<LocalValueId> {
    let constant = broadcast_scalar_constant_with_dtype(builder, factor, shape, dtype, op)?;
    Ok(builder.add_operation(
        StdTensorOp::Mul,
        vec![ValueRef::Local(constant), input],
        OperationRole::Primary,
    )[0])
}

fn broadcast_scalar_constant_with_dtype(
    builder: &mut dyn PrimitiveRuleBuilder,
    factor: f64,
    shape: Vec<DimExpr>,
    dtype: DType,
    op: &'static str,
) -> ADRuleResult<LocalValueId> {
    let op_value = match dtype {
        DType::F64 => StdTensorOp::constant(factor),
        DType::F32 => StdTensorOp::constant(factor as f32),
        DType::C64 => StdTensorOp::constant(Complex64::new(factor, 0.0)),
        DType::C32 => StdTensorOp::constant(Complex32::new(factor as f32, 0.0)),
        DType::I32 | DType::I64 | DType::Bool | DType::External(_) => {
            return Err(ADRuleError::invalid_input(
                format!("tenferro-linalg.{op}"),
                ADRuleKind::Jvp,
                format!("dtype {dtype:?} is not supported by linalg decomposition derivatives"),
            ));
        }
    };
    Ok(broadcast_scalar_constant_with_op(builder, op_value, shape))
}

fn broadcast_scalar_constant_with_op(
    builder: &mut dyn PrimitiveRuleBuilder,
    op: StdTensorOp,
    shape: Vec<DimExpr>,
) -> LocalValueId {
    let constant = builder.add_operation(op, vec![], OperationRole::Primary)[0];
    if shape.is_empty() {
        return constant;
    }
    builder.add_operation(
        StdTensorOp::BroadcastInDim {
            shape,
            dims: vec![],
        },
        vec![ValueRef::Local(constant)],
        OperationRole::Primary,
    )[0]
}

pub(super) fn broadcast_in_dim_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: ValueRef<StdTensorOp>,
    shape: Vec<DimExpr>,
    dims: Vec<usize>,
) -> LocalValueId {
    fixed_unary(builder, StdTensorOp::BroadcastInDim { shape, dims }, input)
}

pub(super) fn pad_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: ValueRef<StdTensorOp>,
    rank: usize,
    edge_padding_low: Vec<i64>,
    edge_padding_high: Vec<i64>,
) -> LocalValueId {
    fixed_unary(
        builder,
        StdTensorOp::Pad(PadConfig {
            edge_padding_low,
            edge_padding_high,
            interior_padding: vec![0; rank],
        }),
        input,
    )
}

pub(super) fn fixed_sub(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: ValueRef<StdTensorOp>,
    rhs: ValueRef<StdTensorOp>,
) -> LocalValueId {
    let neg_rhs = fixed_unary(builder, StdTensorOp::Neg, rhs);
    fixed_add(builder, lhs, ValueRef::Local(neg_rhs))
}

pub(super) fn linear_add(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: LocalValueId,
    rhs: LocalValueId,
) -> LocalValueId {
    linear_binary(builder, StdTensorOp::Add, lhs, rhs)
}

pub(super) fn linear_neg(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
) -> LocalValueId {
    linear_unary(builder, StdTensorOp::Neg, input)
}

pub(super) fn linear_scale_with_dtype(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    factor: f64,
    shape: Vec<DimExpr>,
    dtype: DType,
    op: &'static str,
) -> ADRuleResult<LocalValueId> {
    let constant = broadcast_scalar_constant_with_dtype(builder, factor, shape, dtype, op)?;
    Ok(builder.add_operation(
        StdTensorOp::Mul,
        vec![ValueRef::Local(constant), ValueRef::Local(input)],
        OperationRole::Linearized {
            active_mask: vec![false, true],
        },
    )[0])
}

pub(super) fn linear_sub(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: LocalValueId,
    rhs: LocalValueId,
) -> LocalValueId {
    let neg_rhs = linear_neg(builder, rhs);
    linear_add(builder, lhs, neg_rhs)
}

pub(super) fn linear_div_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: LocalValueId,
    rhs: ValueRef<StdTensorOp>,
) -> LocalValueId {
    builder.add_operation(
        StdTensorOp::Div,
        vec![ValueRef::Local(lhs), rhs],
        OperationRole::Linearized {
            active_mask: vec![true, false],
        },
    )[0]
}

pub(super) fn convert_linear_to_dtype(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    from: DType,
    to: DType,
) -> LocalValueId {
    if from == to {
        return input;
    }
    builder.add_operation(
        StdTensorOp::Convert { from, to },
        vec![ValueRef::Local(input)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0]
}

pub(super) fn hadamard_fixed_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    fixed: ValueRef<StdTensorOp>,
    active: LocalValueId,
) -> LocalValueId {
    builder.add_operation(
        StdTensorOp::Mul,
        vec![fixed, ValueRef::Local(active)],
        OperationRole::Linearized {
            active_mask: vec![false, true],
        },
    )[0]
}

pub(super) fn one_like_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    anchor: ValueRef<StdTensorOp>,
    anchor_rank: usize,
) -> LocalValueId {
    ad_support::one_like(builder, dtype, anchor, anchor_rank)
}

pub(super) fn extract_diag_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
) -> LocalValueId {
    builder.add_operation(
        StdTensorOp::ExtractDiag {
            axis_a: 0,
            axis_b: 1,
        },
        vec![ValueRef::Local(input)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0]
}

pub(super) fn embed_diag_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
) -> LocalValueId {
    builder.add_operation(
        StdTensorOp::EmbedDiag {
            axis_a: 0,
            axis_b: 1,
        },
        vec![ValueRef::Local(input)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0]
}

pub(super) fn embed_diag_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: ValueRef<StdTensorOp>,
) -> LocalValueId {
    fixed_unary(
        builder,
        StdTensorOp::EmbedDiag {
            axis_a: 0,
            axis_b: 1,
        },
        input,
    )
}

pub(super) fn transpose_matrix_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: ValueRef<StdTensorOp>,
    rank: usize,
) -> LocalValueId {
    fixed_unary(
        builder,
        StdTensorOp::Transpose {
            perm: matrix_transpose_perm(rank),
        },
        input,
    )
}

pub(super) fn adjoint_matrix_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: ValueRef<StdTensorOp>,
    rank: usize,
    dtype: DType,
) -> LocalValueId {
    let input = conjugate_primal_if_dtype_complex(builder, input, dtype);
    transpose_matrix_fixed(builder, input, rank)
}

pub(super) fn adjoint_matrix_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    rank: usize,
    dtype: DType,
) -> LocalValueId {
    let conjugated = conjugate_linear_if_dtype_complex(builder, input, dtype);
    builder.add_operation(
        StdTensorOp::Transpose {
            perm: matrix_transpose_perm(rank),
        },
        vec![ValueRef::Local(conjugated)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0]
}

pub(super) fn transpose_matrix_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    rank: usize,
) -> LocalValueId {
    builder.add_operation(
        StdTensorOp::Transpose {
            perm: matrix_transpose_perm(rank),
        },
        vec![ValueRef::Local(input)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0]
}

pub(super) fn project_triangular_operand_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    lower: bool,
    unit_diagonal: bool,
) -> LocalValueId {
    let op = if lower {
        StdTensorOp::Tril {
            k: if unit_diagonal { -1 } else { 0 },
        }
    } else {
        StdTensorOp::Triu {
            k: if unit_diagonal { 1 } else { 0 },
        }
    };
    linear_unary(builder, op, input)
}

/// Symmetrize the triangle the primal decomposition read.
///
/// The eigensolver and Cholesky read one triangle of the Hermitian input and
/// ignore the other half, so the tangent of that half never reaches the
/// primal. Mirroring the read triangle across the diagonal — and halving the
/// diagonal of a complex input, whose diagonal is real — is the derivative of
/// that read.
pub(super) fn self_adjoint_from_triangle_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    rank: usize,
    dtype: DType,
    diag_shape: Vec<DimExpr>,
    uplo: Uplo,
    op: &'static str,
) -> ADRuleResult<LocalValueId> {
    let stored_triangle = builder.add_operation(
        match uplo {
            Uplo::Lower => StdTensorOp::Tril { k: -1 },
            Uplo::Upper => StdTensorOp::Triu { k: 1 },
        },
        vec![ValueRef::Local(input)],
        OperationRole::Linearized {
            active_mask: vec![true],
        },
    )[0];
    let stored_triangle_h = adjoint_matrix_linear(builder, stored_triangle, rank, dtype);
    let offdiag = linear_add(builder, stored_triangle, stored_triangle_h);

    let diag = extract_diag_linear(builder, input);
    let diag = if matches!(dtype, DType::F32 | DType::F64) {
        diag
    } else {
        let diag_h = conjugate_linear_if_dtype_complex(builder, diag, dtype);
        let diag_sum = linear_add(builder, diag, diag_h);
        linear_scale_with_dtype(builder, diag_sum, 0.5, diag_shape, dtype, op)?
    };
    let diag_mat = embed_diag_linear(builder, diag);
    Ok(linear_add(builder, offdiag, diag_mat))
}

pub(super) fn matmul_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: ValueRef<StdTensorOp>,
    rhs: ValueRef<StdTensorOp>,
    rank: usize,
) -> LocalValueId {
    builder.add_operation(
        StdTensorOp::DotGeneral {
            config: matrix_multiply_config(rank),
        },
        vec![lhs, rhs],
        OperationRole::Primary,
    )[0]
}

pub(super) fn matmul_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    lhs: ValueRef<StdTensorOp>,
    rhs: ValueRef<StdTensorOp>,
    active_mask: Vec<bool>,
    rank: usize,
) -> LocalValueId {
    builder.add_operation(
        StdTensorOp::DotGeneral {
            config: matrix_multiply_config(rank),
        },
        vec![lhs, rhs],
        OperationRole::Linearized { active_mask },
    )[0]
}

pub(super) fn matrix_multiply_config(rank: usize) -> DotGeneralConfig {
    // Private invariant: AD rule entries validate matrix rank before reaching
    // graph helpers, so this assert catches internal rule bugs only.
    assert!(rank >= 2, "matrix_multiply_config expects rank >= 2");
    let batch_dims: Vec<usize> = (2..rank).collect();
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: batch_dims.clone().iter().copied().collect(),
        rhs_batch_dims: batch_dims.iter().copied().collect(),
    }
}

pub(super) fn matrix_transpose_perm(rank: usize) -> Vec<usize> {
    // Private invariant: AD rule entries validate matrix rank before reaching
    // graph helpers, so this assert catches internal rule bugs only.
    assert!(rank >= 2, "matrix_transpose_perm expects rank >= 2");
    let mut perm: Vec<usize> = (0..rank).collect();
    perm.swap(0, 1);
    perm
}

pub(super) fn matrix_shape_parts<'a>(
    shape: &'a [DimExpr],
    op: &str,
) -> (&'a DimExpr, &'a DimExpr, &'a [DimExpr]) {
    // Private invariant: callers use `primal_matrix_input_shape` before
    // destructuring matrix shapes from metadata.
    assert!(shape.len() >= 2, "{op}: expected rank >= 2");
    (&shape[0], &shape[1], &shape[2..])
}

pub(super) fn matrix_shape(
    rows: impl Into<DimExpr>,
    cols: impl Into<DimExpr>,
    batch_shape: &[DimExpr],
) -> Vec<DimExpr> {
    let mut shape = vec![rows.into(), cols.into()];
    shape.extend_from_slice(batch_shape);
    shape
}

pub(super) fn vector_shape(dim: impl Into<DimExpr>, batch_shape: &[DimExpr]) -> Vec<DimExpr> {
    let mut shape = vec![dim.into()];
    shape.extend_from_slice(batch_shape);
    shape
}

pub(super) fn vector_to_matrix_broadcast_dims(batch_ndim: usize) -> Vec<usize> {
    let mut dims = Vec::with_capacity(1 + batch_ndim);
    dims.push(1);
    dims.extend(2..(2 + batch_ndim));
    dims
}

pub(super) fn leading_column_selector_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    leading_cols: usize,
    total_cols: usize,
    batch_shape: &[DimExpr],
    anchor: ValueRef<StdTensorOp>,
) -> LocalValueId {
    let eye = identity_matrix_fixed(builder, dtype, leading_cols, batch_shape, anchor);
    let rank = 2 + batch_shape.len();
    pad_fixed(
        builder,
        ValueRef::Local(eye),
        rank,
        vec![0; rank],
        pad_vec(rank, 1, (total_cols - leading_cols) as i64),
    )
}

pub(super) fn column_range_selector_symbolic(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    total_cols: DimExpr,
    start: usize,
    end: usize,
    batch_shape: &[DimExpr],
    anchor: ValueRef<StdTensorOp>,
) -> LocalValueId {
    let selected = end - start;
    let selected_dim = DimExpr::Const(selected);
    let one = ad_support::one_like(builder, dtype, anchor.clone(), 0);
    let ones = builder.add_operation(
        StdTensorOp::BroadcastInDim {
            shape: vector_shape(selected_dim.clone(), batch_shape),
            dims: vec![],
        },
        vec![ValueRef::Local(one)],
        OperationRole::Primary,
    )[0];
    let identity = fixed_unary(
        builder,
        StdTensorOp::EmbedDiag {
            axis_a: 0,
            axis_b: 1,
        },
        ValueRef::Local(ones),
    );
    let zero = ad_support::zero_like(builder, dtype, anchor, 0);
    let left = builder.add_operation(
        StdTensorOp::BroadcastInDim {
            shape: matrix_shape(selected_dim.clone(), DimExpr::Const(start), batch_shape),
            dims: vec![],
        },
        vec![ValueRef::Local(zero)],
        OperationRole::Primary,
    )[0];
    let right = builder.add_operation(
        StdTensorOp::BroadcastInDim {
            shape: matrix_shape(
                selected_dim,
                DimExpr::sub(total_cols, DimExpr::Const(end)),
                batch_shape,
            ),
            dims: vec![],
        },
        vec![ValueRef::Local(zero)],
        OperationRole::Primary,
    )[0];
    builder.add_operation(
        StdTensorOp::Concatenate {
            axis: 1,
            input_count: 3,
        },
        vec![
            ValueRef::Local(left),
            ValueRef::Local(identity),
            ValueRef::Local(right),
        ],
        OperationRole::Primary,
    )[0]
}

pub(super) fn leading_column_selector_symbolic(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    leading_cols: DimExpr,
    total_cols: DimExpr,
    batch_shape: &[DimExpr],
    anchor: ValueRef<StdTensorOp>,
) -> LocalValueId {
    let one = ad_support::one_like(builder, dtype, anchor.clone(), 0);
    let ones = builder.add_operation(
        StdTensorOp::BroadcastInDim {
            shape: vector_shape(leading_cols.clone(), batch_shape),
            dims: vec![],
        },
        vec![ValueRef::Local(one)],
        OperationRole::Primary,
    )[0];
    let identity = fixed_unary(
        builder,
        StdTensorOp::EmbedDiag {
            axis_a: 0,
            axis_b: 1,
        },
        ValueRef::Local(ones),
    );
    let zero = ad_support::zero_like(builder, dtype, anchor, 0);
    let trailing_cols = DimExpr::sub(total_cols, leading_cols.clone());
    let zeros = builder.add_operation(
        StdTensorOp::BroadcastInDim {
            shape: matrix_shape(leading_cols, trailing_cols, batch_shape),
            dims: vec![],
        },
        vec![ValueRef::Local(zero)],
        OperationRole::Primary,
    )[0];
    builder.add_operation(
        StdTensorOp::Concatenate {
            axis: 1,
            input_count: 2,
        },
        vec![ValueRef::Local(identity), ValueRef::Local(zeros)],
        OperationRole::Primary,
    )[0]
}

pub(super) fn trailing_column_selector_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    leading_cols: usize,
    trailing_cols: usize,
    batch_shape: &[DimExpr],
    anchor: ValueRef<StdTensorOp>,
) -> LocalValueId {
    let eye = identity_matrix_fixed(builder, dtype, trailing_cols, batch_shape, anchor);
    let rank = 2 + batch_shape.len();
    pad_fixed(
        builder,
        ValueRef::Local(eye),
        rank,
        pad_vec(rank, 1, leading_cols as i64),
        vec![0; rank],
    )
}

pub(super) fn identity_matrix_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    size: usize,
    batch_shape: &[DimExpr],
    anchor: ValueRef<StdTensorOp>,
) -> LocalValueId {
    ad_support::identity_matrix(builder, dtype, size, batch_shape, anchor, 0)
}

pub(super) fn pad_vec(rank: usize, axis: usize, amount: i64) -> Vec<i64> {
    let mut padding = vec![0; rank];
    padding[axis] = amount;
    padding
}

pub(super) fn pad_matrix_low(rank: usize, row_amount: i64, col_amount: i64) -> Vec<i64> {
    let mut padding = vec![0; rank];
    padding[0] = row_amount;
    padding[1] = col_amount;
    padding
}

pub(super) struct SquareAugmentSpec<'a> {
    dtype: DType,
    rows: usize,
    cols: usize,
    batch_shape: &'a [DimExpr],
    rank: usize,
}

impl<'a> SquareAugmentSpec<'a> {
    pub(super) fn new(
        dtype: DType,
        rows: usize,
        cols: usize,
        batch_shape: &'a [DimExpr],
        rank: usize,
    ) -> Self {
        Self {
            dtype,
            rows,
            cols,
            batch_shape,
            rank,
        }
    }
}

pub(super) fn augment_unit_lower_to_square_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    l: ValueRef<StdTensorOp>,
    spec: SquareAugmentSpec<'_>,
) -> LocalValueId {
    let strict_lower = fixed_unary(builder, StdTensorOp::Tril { k: -1 }, l.clone());
    let strict_lower_square = if spec.cols < spec.rows {
        pad_fixed(
            builder,
            ValueRef::Local(strict_lower),
            spec.rank,
            vec![0; spec.rank],
            pad_vec(spec.rank, 1, (spec.rows - spec.cols) as i64),
        )
    } else {
        strict_lower
    };
    let identity = identity_matrix_fixed(builder, spec.dtype, spec.rows, spec.batch_shape, l);
    fixed_add(
        builder,
        ValueRef::Local(strict_lower_square),
        ValueRef::Local(identity),
    )
}

pub(super) fn augment_upper_to_square_fixed(
    builder: &mut dyn PrimitiveRuleBuilder,
    u: ValueRef<StdTensorOp>,
    spec: SquareAugmentSpec<'_>,
) -> LocalValueId {
    let upper = fixed_unary(builder, StdTensorOp::Triu { k: 0 }, u.clone());
    if spec.rows == spec.cols {
        return upper;
    }

    let upper_square = pad_fixed(
        builder,
        ValueRef::Local(upper),
        spec.rank,
        vec![0; spec.rank],
        pad_vec(spec.rank, 0, (spec.cols - spec.rows) as i64),
    );
    let trailing_eye = identity_matrix_fixed(
        builder,
        spec.dtype,
        spec.cols - spec.rows,
        spec.batch_shape,
        u,
    );
    let trailing_eye = pad_fixed(
        builder,
        ValueRef::Local(trailing_eye),
        spec.rank,
        pad_matrix_low(spec.rank, spec.rows as i64, spec.rows as i64),
        vec![0; spec.rank],
    );
    fixed_add(
        builder,
        ValueRef::Local(upper_square),
        ValueRef::Local(trailing_eye),
    )
}

pub(super) struct LeadingMatrixSlice<'a> {
    leading: usize,
    total: usize,
    dtype: DType,
    batch_shape: &'a [DimExpr],
    anchor: ValueRef<StdTensorOp>,
    rank: usize,
}

impl<'a> LeadingMatrixSlice<'a> {
    pub(super) fn new(
        leading: usize,
        total: usize,
        dtype: DType,
        batch_shape: &'a [DimExpr],
        anchor: ValueRef<StdTensorOp>,
        rank: usize,
    ) -> Self {
        Self {
            leading,
            total,
            dtype,
            batch_shape,
            anchor,
            rank,
        }
    }
}

pub(super) fn take_leading_cols_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    spec: LeadingMatrixSlice<'_>,
) -> LocalValueId {
    let selector = leading_column_selector_fixed(
        builder,
        spec.dtype,
        spec.leading,
        spec.total,
        spec.batch_shape,
        spec.anchor,
    );
    let selector_t = transpose_matrix_fixed(builder, ValueRef::Local(selector), spec.rank);
    matmul_linear(
        builder,
        ValueRef::Local(input),
        ValueRef::Local(selector_t),
        vec![true, false],
        spec.rank,
    )
}

pub(super) fn take_leading_rows_linear(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    spec: LeadingMatrixSlice<'_>,
) -> LocalValueId {
    let selector = leading_column_selector_fixed(
        builder,
        spec.dtype,
        spec.leading,
        spec.total,
        spec.batch_shape,
        spec.anchor,
    );
    matmul_linear(
        builder,
        ValueRef::Local(selector),
        ValueRef::Local(input),
        vec![false, true],
        spec.rank,
    )
}

#[cfg(test)]
mod tests;
