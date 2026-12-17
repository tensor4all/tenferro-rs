//! Graph-building helpers for the AD rules of an operation-family crate.
//!
//! A rule emits its linearization and transpose through a
//! [`PrimitiveRuleBuilder`](super::PrimitiveRuleBuilder). The helpers here add
//! the small subgraphs that many rules share: zero and one constants shaped
//! like an existing value, a batched identity matrix, a conditional complex
//! conjugate, and a guarded resolution of two matrix extents. They emit core
//! `StdTensorOp` operations only, so rules written with them differentiate and
//! lower like any other core graph.
//!
//! # Examples
//!
//! ```
//! use computegraph::graph::GraphBuilder;
//! use computegraph::types::ValueRef;
//! use tenferro_ad::extension::rule_support::{
//!     conjugate_linear_if_dtype_complex, zero_like,
//! };
//! use tenferro_runtime::{StdTensorOp, TensorInputKey};
//! use tenferro_tensor::DType;
//!
//! let mut builder = GraphBuilder::<StdTensorOp>::new();
//! let anchor = builder.add_input(TensorInputKey::User { id: 0 });
//! let zero = zero_like(&mut builder, DType::C64, ValueRef::Local(anchor), 2);
//! let conjugated = conjugate_linear_if_dtype_complex(&mut builder, zero, DType::C64);
//! let graph = builder.build();
//! assert!(graph.values()[zero].producer.is_some());
//! assert!(graph.values()[conjugated].producer.is_some());
//! ```

use computegraph::types::{LocalValueId, ValueRef};
use tenferro_ops::ad::support;
use tenferro_ops::dim_expr::{DimExpr, DimExprEvalError};
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_ops::ShapeGuardContext;
use tenferro_tensor::DType;

use super::PrimitiveRuleBuilder;

/// Add a zero of `dtype` broadcast to the shape of `anchor`, a value of rank
/// `anchor_rank`; returns the new primal value.
///
/// # Examples
///
/// ```
/// use computegraph::graph::GraphBuilder;
/// use computegraph::types::ValueRef;
/// use tenferro_ad::extension::rule_support::zero_like;
/// use tenferro_runtime::{StdTensorOp, TensorInputKey};
/// use tenferro_tensor::DType;
///
/// let mut builder = GraphBuilder::<StdTensorOp>::new();
/// let anchor = builder.add_input(TensorInputKey::User { id: 0 });
/// let zero = zero_like(&mut builder, DType::F64, ValueRef::Local(anchor), 2);
/// let graph = builder.build();
/// assert!(graph.values()[zero].producer.is_some());
/// ```
pub fn zero_like(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    anchor: ValueRef<StdTensorOp>,
    anchor_rank: usize,
) -> LocalValueId {
    support::zero_like(builder, dtype, anchor, anchor_rank)
}

/// Add a one of `dtype` broadcast to the shape of `anchor`, a value of rank
/// `anchor_rank`; returns the new primal value. Rank zero gives a scalar one.
///
/// # Examples
///
/// ```
/// use computegraph::graph::GraphBuilder;
/// use computegraph::types::ValueRef;
/// use tenferro_ad::extension::rule_support::one_like;
/// use tenferro_runtime::{StdTensorOp, TensorInputKey};
/// use tenferro_tensor::DType;
///
/// let mut builder = GraphBuilder::<StdTensorOp>::new();
/// let anchor = builder.add_input(TensorInputKey::User { id: 0 });
/// let one = one_like(&mut builder, DType::F64, ValueRef::Local(anchor), 0);
/// let graph = builder.build();
/// assert!(graph.values()[one].producer.is_some());
/// ```
pub fn one_like(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    anchor: ValueRef<StdTensorOp>,
    anchor_rank: usize,
) -> LocalValueId {
    support::one_like(builder, dtype, anchor, anchor_rank)
}

/// Add a `size x size` identity matrix of `dtype` with trailing batch axes
/// `batch_shape`; returns the new primal value.
///
/// Symbolic batch extents must reference only input `shape_source_idx`,
/// whose value `shape_source` supplies them.
///
/// # Panics
///
/// Panics when a symbolic batch extent references an input other than
/// `shape_source_idx`; that is a bug in the calling rule.
///
/// # Examples
///
/// ```
/// use computegraph::graph::GraphBuilder;
/// use computegraph::types::ValueRef;
/// use tenferro_ad::extension::rule_support::identity_matrix;
/// use tenferro_runtime::{StdTensorOp, TensorInputKey};
/// use tenferro_tensor::DType;
///
/// let mut builder = GraphBuilder::<StdTensorOp>::new();
/// let anchor = builder.add_input(TensorInputKey::User { id: 0 });
/// let identity = identity_matrix(&mut builder, DType::F64, 2, &[], ValueRef::Local(anchor), 0);
/// let graph = builder.build();
/// assert!(graph.values()[identity].producer.is_some());
/// ```
pub fn identity_matrix(
    builder: &mut dyn PrimitiveRuleBuilder,
    dtype: DType,
    size: usize,
    batch_shape: &[DimExpr],
    shape_source: ValueRef<StdTensorOp>,
    shape_source_idx: usize,
) -> LocalValueId {
    support::identity_matrix(
        builder,
        dtype,
        size,
        batch_shape,
        shape_source,
        shape_source_idx,
    )
}

/// Conjugate a primal value when `dtype` is complex; return it unchanged
/// otherwise.
///
/// # Examples
///
/// ```
/// use computegraph::graph::GraphBuilder;
/// use computegraph::types::ValueRef;
/// use tenferro_ad::extension::rule_support::conjugate_primal_if_dtype_complex;
/// use tenferro_runtime::{StdTensorOp, TensorInputKey};
/// use tenferro_tensor::DType;
///
/// let mut builder = GraphBuilder::<StdTensorOp>::new();
/// let input = builder.add_input(TensorInputKey::User { id: 0 });
/// let conjugated =
///     conjugate_primal_if_dtype_complex(&mut builder, ValueRef::Local(input), DType::C64);
/// assert_ne!(conjugated, ValueRef::Local(input));
/// let graph = builder.build();
/// assert_eq!(graph.operations().len(), 1);
/// ```
pub fn conjugate_primal_if_dtype_complex(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: ValueRef<StdTensorOp>,
    dtype: DType,
) -> ValueRef<StdTensorOp> {
    support::conjugate_primal_if_dtype_complex(builder, input, dtype)
}

/// Conjugate a linear (tangent or cotangent) value when `dtype` is complex;
/// return it unchanged otherwise.
///
/// # Examples
///
/// ```
/// use computegraph::graph::GraphBuilder;
/// use tenferro_ad::extension::rule_support::conjugate_linear_if_dtype_complex;
/// use tenferro_runtime::{StdTensorOp, TensorInputKey};
/// use tenferro_tensor::DType;
///
/// let mut builder = GraphBuilder::<StdTensorOp>::new();
/// let input = builder.add_input(TensorInputKey::User { id: 0 });
/// let conjugated = conjugate_linear_if_dtype_complex(&mut builder, input, DType::C32);
/// let graph = builder.build();
/// assert!(graph.values()[conjugated].producer.is_some());
/// ```
pub fn conjugate_linear_if_dtype_complex(
    builder: &mut dyn PrimitiveRuleBuilder,
    input: LocalValueId,
    dtype: DType,
) -> LocalValueId {
    support::conjugate_linear_if_dtype_complex(builder, input, dtype)
}

/// Resolve two concrete matrix extents and record their ordering in `ctx`
/// as a shape guard, so a rule that branches on `m` versus `n` is
/// re-derived when that ordering changes.
///
/// # Examples
///
/// ```
/// use tenferro_ad::extension::rule_support::resolve_and_guard;
/// use tenferro_ad::extension::ShapeGuardContext;
/// use tenferro_runtime::DimExpr;
///
/// let mut ctx = ShapeGuardContext::default();
/// let (m, n) = resolve_and_guard(&DimExpr::Const(4), &DimExpr::Const(2), &mut ctx)?;
/// assert_eq!((m, n), (4, 2));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns [`DimExprEvalError`] when an extent is symbolic or cannot be
/// evaluated without input shapes.
pub fn resolve_and_guard(
    m: &DimExpr,
    n: &DimExpr,
    ctx: &mut ShapeGuardContext,
) -> Result<(usize, usize), DimExprEvalError> {
    tenferro_ops::ad::context::resolve_and_guard(m, n, ctx)
}
