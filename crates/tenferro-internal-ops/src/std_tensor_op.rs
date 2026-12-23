use std::hash::{Hash, Hasher};
use std::sync::Arc;

use computegraph::GraphOperation;
use num_complex::{Complex32, Complex64};

use crate::dim_expr::DimExpr;
use crate::ext_op::{ext_op_eq, hash_extension, ExtensionOp};
use crate::input_key::TensorInputKey;
use tenferro_tensor::{
    ActivationOp, CompareDir, DType, DotGeneralConfig, GatherConfig, PadConfig, ScatterConfig,
    SliceConfig, TensorScalar,
};

/// Scalar values that can be encoded as tensor constant operations.
///
/// # Examples
///
/// ```rust
/// use tenferro_ops::std_tensor_op::ConstantScalar;
///
/// assert_eq!(1.0_f64.constant_bytes(), 1.0_f64.to_le_bytes().to_vec());
/// ```
pub trait ConstantScalar: TensorScalar + private::Sealed {
    /// Encode the scalar value as little-endian constant bytes.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ops::std_tensor_op::ConstantScalar;
    ///
    /// assert_eq!(true.constant_bytes(), vec![1]);
    /// ```
    fn constant_bytes(self) -> Vec<u8>;
}

mod private {
    pub trait Sealed {}

    impl Sealed for f64 {}
    impl Sealed for f32 {}
    impl Sealed for i64 {}
    impl Sealed for i32 {}
    impl Sealed for bool {}
    impl Sealed for num_complex::Complex64 {}
    impl Sealed for num_complex::Complex32 {}
}

impl ConstantScalar for f64 {
    fn constant_bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

impl ConstantScalar for f32 {
    fn constant_bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

impl ConstantScalar for i64 {
    fn constant_bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

impl ConstantScalar for i32 {
    fn constant_bytes(self) -> Vec<u8> {
        self.to_le_bytes().to_vec()
    }
}

impl ConstantScalar for bool {
    fn constant_bytes(self) -> Vec<u8> {
        vec![u8::from(self)]
    }
}

impl ConstantScalar for Complex64 {
    fn constant_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(16);
        bytes.extend_from_slice(&self.re.to_le_bytes());
        bytes.extend_from_slice(&self.im.to_le_bytes());
        bytes
    }
}

impl ConstantScalar for Complex32 {
    fn constant_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(8);
        bytes.extend_from_slice(&self.re.to_le_bytes());
        bytes.extend_from_slice(&self.im.to_le_bytes());
        bytes
    }
}

tenferro_core_ops::define_std_tensor_op!();

impl StdTensorOp {
    /// Create a scalar constant op from any supported tensor scalar.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use num_complex::Complex64;
    /// use tenferro_ops::std_tensor_op::StdTensorOp;
    /// use tenferro_tensor::DType;
    ///
    /// let real = StdTensorOp::constant(1.5_f64);
    /// let complex = StdTensorOp::constant(Complex64::new(1.0, -2.0));
    ///
    /// assert!(matches!(real, StdTensorOp::Constant { dtype: DType::F64, .. }));
    /// assert!(matches!(complex, StdTensorOp::Constant { dtype: DType::C64, .. }));
    /// ```
    pub fn constant<T: ConstantScalar>(value: T) -> Self {
        Self::Constant {
            dtype: T::dtype(),
            bytes: value.constant_bytes(),
        }
    }

    /// The semantic op of one activation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ops::std_tensor_op::StdTensorOp;
    /// use tenferro_tensor::ActivationOp;
    ///
    /// let op = StdTensorOp::activation(ActivationOp::Silu);
    /// assert!(matches!(op, StdTensorOp::Silu));
    /// assert_eq!(op.as_activation(), Some(ActivationOp::Silu));
    /// ```
    pub fn activation(op: ActivationOp) -> Self {
        match op {
            ActivationOp::Sigmoid => Self::Sigmoid,
            ActivationOp::Silu => Self::Silu,
            ActivationOp::Softplus => Self::Softplus,
            ActivationOp::Gelu => Self::Gelu,
            ActivationOp::GeluTanh => Self::GeluTanh,
        }
    }

    /// The activation this op is, or `None` for every other op.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ops::std_tensor_op::StdTensorOp;
    /// use tenferro_tensor::ActivationOp;
    ///
    /// assert_eq!(StdTensorOp::Gelu.as_activation(), Some(ActivationOp::Gelu));
    /// assert_eq!(StdTensorOp::Erf.as_activation(), None);
    /// ```
    pub fn as_activation(&self) -> Option<ActivationOp> {
        Some(match self {
            Self::Sigmoid => ActivationOp::Sigmoid,
            Self::Silu => ActivationOp::Silu,
            Self::Softplus => ActivationOp::Softplus,
            Self::Gelu => ActivationOp::Gelu,
            Self::GeluTanh => ActivationOp::GeluTanh,
            _ => return None,
        })
    }
}

impl PartialEq for StdTensorOp {
    fn eq(&self, other: &Self) -> bool {
        if std::mem::discriminant(self) != std::mem::discriminant(other) {
            return false;
        }
        match (self, other) {
            (Self::Add, Self::Add)
            | (Self::Sub, Self::Sub)
            | (Self::Mul, Self::Mul)
            | (Self::Neg, Self::Neg)
            | (Self::Conj, Self::Conj)
            | (Self::Div, Self::Div)
            | (Self::Rem, Self::Rem)
            | (Self::Abs, Self::Abs)
            | (Self::Sign, Self::Sign)
            | (Self::Maximum, Self::Maximum)
            | (Self::Minimum, Self::Minimum)
            | (Self::Select, Self::Select)
            | (Self::Clamp, Self::Clamp)
            | (Self::Exp, Self::Exp)
            | (Self::Log, Self::Log)
            | (Self::Sin, Self::Sin)
            | (Self::Cos, Self::Cos)
            | (Self::Tanh, Self::Tanh)
            | (Self::Sqrt, Self::Sqrt)
            | (Self::Rsqrt, Self::Rsqrt)
            | (Self::Pow, Self::Pow)
            | (Self::Expm1, Self::Expm1)
            | (Self::Log1p, Self::Log1p)
            | (Self::Erf, Self::Erf)
            | (Self::Erfc, Self::Erfc)
            | (Self::Xlogy, Self::Xlogy)
            | (Self::Sigmoid, Self::Sigmoid)
            | (Self::Silu, Self::Silu)
            | (Self::Softplus, Self::Softplus)
            | (Self::Gelu, Self::Gelu)
            | (Self::GeluTanh, Self::GeluTanh)
            | (Self::DynamicUpdateSlice, Self::DynamicUpdateSlice) => true,
            (Self::DotGeneral { config: a }, Self::DotGeneral { config: b }) => a == b,
            (Self::Transpose { perm: a }, Self::Transpose { perm: b }) => a == b,
            (Self::Reshape { to_shape: a }, Self::Reshape { to_shape: b }) => a == b,
            (
                Self::BroadcastInDim {
                    shape: sa,
                    dims: da,
                },
                Self::BroadcastInDim {
                    shape: sb,
                    dims: db,
                },
            ) => sa == sb && da == db,
            (Self::Convert { from: fa, to: ta }, Self::Convert { from: fb, to: tb }) => {
                fa == fb && ta == tb
            }
            (
                Self::Constant {
                    dtype: da,
                    bytes: ba,
                },
                Self::Constant {
                    dtype: db,
                    bytes: bb,
                },
            ) => da == db && ba == bb,
            (
                Self::RngSplit {
                    algorithm: aa,
                    shape: sa,
                },
                Self::RngSplit {
                    algorithm: ab,
                    shape: sb,
                },
            ) => aa == ab && sa == sb,
            (
                Self::RngUniform {
                    algorithm: aa,
                    dtype: da,
                    shape: sa,
                },
                Self::RngUniform {
                    algorithm: ab,
                    dtype: db,
                    shape: sb,
                },
            )
            | (
                Self::RngNormal {
                    algorithm: aa,
                    dtype: da,
                    shape: sa,
                },
                Self::RngNormal {
                    algorithm: ab,
                    dtype: db,
                    shape: sb,
                },
            )
            | (
                Self::RngInteger {
                    algorithm: aa,
                    dtype: da,
                    shape: sa,
                },
                Self::RngInteger {
                    algorithm: ab,
                    dtype: db,
                    shape: sb,
                },
            ) => aa == ab && da == db && sa == sb,
            (Self::RngFoldIn { algorithm: aa }, Self::RngFoldIn { algorithm: ab }) => aa == ab,
            (Self::ReduceSum { axes: a }, Self::ReduceSum { axes: b })
            | (Self::ReduceSumSquares { axes: a }, Self::ReduceSumSquares { axes: b })
            | (Self::ReduceProd { axes: a }, Self::ReduceProd { axes: b })
            | (Self::ReduceMax { axes: a }, Self::ReduceMax { axes: b })
            | (Self::ReduceMin { axes: a }, Self::ReduceMin { axes: b })
            | (Self::Reverse { axes: a }, Self::Reverse { axes: b }) => a == b,
            (
                Self::Softmax {
                    axis: a,
                    log: la,
                    masked: ma,
                },
                Self::Softmax {
                    axis: b,
                    log: lb,
                    masked: mb,
                },
            )
            | (
                Self::SoftmaxVjp {
                    axis: a,
                    log: la,
                    masked: ma,
                },
                Self::SoftmaxVjp {
                    axis: b,
                    log: lb,
                    masked: mb,
                },
            ) => a == b && la == lb && ma == mb,
            // `eps` is identified by its bits, so equality agrees with `Hash`.
            (
                Self::NormRow {
                    axis: a,
                    eps: ea,
                    center: ca,
                    weight: wa,
                    bias: ba,
                },
                Self::NormRow {
                    axis: b,
                    eps: eb,
                    center: cb,
                    weight: wb,
                    bias: bb,
                },
            ) => (a, ea.to_bits(), ca, wa, ba) == (b, eb.to_bits(), cb, wb, bb),
            (
                Self::NormRowVjpInput {
                    axis: a,
                    center: ca,
                    weight: wa,
                },
                Self::NormRowVjpInput {
                    axis: b,
                    center: cb,
                    weight: wb,
                },
            ) => (a, ca, wa) == (b, cb, wb),
            (
                Self::NormRowVjpParams {
                    axis: a,
                    center: ca,
                    weight: wa,
                    bias: ba,
                },
                Self::NormRowVjpParams {
                    axis: b,
                    center: cb,
                    weight: wb,
                    bias: bb,
                },
            ) => (a, ca, wa, ba) == (b, cb, wb, bb),
            (Self::Compare(a), Self::Compare(b)) => a == b,
            (
                Self::ExtractDiag {
                    axis_a: aa,
                    axis_b: ba,
                },
                Self::ExtractDiag {
                    axis_a: ab,
                    axis_b: bb,
                },
            )
            | (
                Self::EmbedDiag {
                    axis_a: aa,
                    axis_b: ba,
                },
                Self::EmbedDiag {
                    axis_a: ab,
                    axis_b: bb,
                },
            ) => aa == ab && ba == bb,
            (Self::Tril { k: a }, Self::Tril { k: b })
            | (Self::Triu { k: a }, Self::Triu { k: b }) => a == b,
            (Self::Gather(a), Self::Gather(b)) => a == b,
            (
                Self::GatherDynamicSliceSizes {
                    offset_dims: oa,
                    collapsed_slice_dims: ca,
                    start_index_map: sa,
                    index_vector_dim: ia,
                    slice_sizes: za,
                },
                Self::GatherDynamicSliceSizes {
                    offset_dims: ob,
                    collapsed_slice_dims: cb,
                    start_index_map: sb,
                    index_vector_dim: ib,
                    slice_sizes: zb,
                },
            ) => oa == ob && ca == cb && sa == sb && ia == ib && za == zb,
            (Self::Scatter(a), Self::Scatter(b)) => a == b,
            (Self::Slice(a), Self::Slice(b)) => a == b,
            (Self::DynamicSlice { slice_sizes: a }, Self::DynamicSlice { slice_sizes: b }) => {
                a == b
            }
            (Self::Pad(a), Self::Pad(b)) => a == b,
            (
                Self::Concatenate {
                    axis: a,
                    input_count: na,
                },
                Self::Concatenate {
                    axis: b,
                    input_count: nb,
                },
            ) => a == b && na == nb,
            (Self::ShapeOf { axis: a }, Self::ShapeOf { axis: b })
            | (Self::DynamicTruncate { axis: a }, Self::DynamicTruncate { axis: b })
            | (Self::PadToMatch { axis: a }, Self::PadToMatch { axis: b }) => a == b,
            (Self::Extension(a), Self::Extension(b)) => ext_op_eq(a.as_ref(), b.as_ref()),
            _ => false,
        }
    }
}

impl Eq for StdTensorOp {}

impl Hash for StdTensorOp {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Neg
            | Self::Conj
            | Self::Div
            | Self::Rem
            | Self::Abs
            | Self::Sign
            | Self::Maximum
            | Self::Minimum
            | Self::Select
            | Self::Clamp
            | Self::Exp
            | Self::Log
            | Self::Sin
            | Self::Cos
            | Self::Tanh
            | Self::Sqrt
            | Self::Rsqrt
            | Self::Pow
            | Self::Expm1
            | Self::Log1p
            | Self::Erf
            | Self::Erfc
            | Self::Sigmoid
            | Self::Silu
            | Self::Softplus
            | Self::Gelu
            | Self::GeluTanh
            | Self::Xlogy => {}
            Self::DotGeneral { config } => {
                config.hash(state);
            }
            Self::Transpose { perm } => perm.hash(state),
            Self::Reshape { to_shape } => {
                to_shape.hash(state);
            }
            Self::BroadcastInDim { shape, dims } => {
                shape.hash(state);
                dims.hash(state);
            }
            Self::Convert { from, to } => {
                from.hash(state);
                to.hash(state);
            }
            Self::Constant { dtype, bytes } => {
                dtype.hash(state);
                bytes.hash(state);
            }
            Self::RngSplit { algorithm, shape } => {
                algorithm.hash(state);
                shape.hash(state);
            }
            Self::RngFoldIn { algorithm } => algorithm.hash(state),
            Self::RngUniform {
                algorithm,
                dtype,
                shape,
            }
            | Self::RngNormal {
                algorithm,
                dtype,
                shape,
            }
            | Self::RngInteger {
                algorithm,
                dtype,
                shape,
            } => {
                algorithm.hash(state);
                dtype.hash(state);
                shape.hash(state);
            }
            Self::ReduceSum { axes } | Self::ReduceSumSquares { axes } => {
                axes.hash(state);
            }
            Self::Compare(dir) => dir.hash(state),
            Self::ExtractDiag { axis_a, axis_b } | Self::EmbedDiag { axis_a, axis_b } => {
                axis_a.hash(state);
                axis_b.hash(state);
            }
            Self::Tril { k } | Self::Triu { k } => k.hash(state),
            Self::Gather(config) => config.hash(state),
            Self::GatherDynamicSliceSizes {
                offset_dims,
                collapsed_slice_dims,
                start_index_map,
                index_vector_dim,
                slice_sizes,
            } => {
                offset_dims.hash(state);
                collapsed_slice_dims.hash(state);
                start_index_map.hash(state);
                index_vector_dim.hash(state);
                slice_sizes.hash(state);
            }
            Self::Scatter(config) => config.hash(state),
            Self::Slice(config) => config.hash(state),
            Self::DynamicSlice { slice_sizes } => slice_sizes.hash(state),
            Self::DynamicUpdateSlice => {}
            Self::Pad(config) => config.hash(state),
            Self::Concatenate { axis, input_count } => {
                axis.hash(state);
                input_count.hash(state);
            }
            Self::Reverse { axes } => axes.hash(state),
            Self::ShapeOf { axis } | Self::DynamicTruncate { axis } | Self::PadToMatch { axis } => {
                axis.hash(state)
            }
            Self::ReduceProd { axes } | Self::ReduceMax { axes } | Self::ReduceMin { axes } => {
                axes.hash(state);
            }
            Self::Softmax { axis, log, masked } | Self::SoftmaxVjp { axis, log, masked } => {
                axis.hash(state);
                log.hash(state);
                masked.hash(state);
            }
            Self::NormRow {
                axis,
                eps,
                center,
                weight,
                bias,
            } => (axis, eps.to_bits(), center, weight, bias).hash(state),
            Self::NormRowVjpInput {
                axis,
                center,
                weight,
            } => (axis, center, weight).hash(state),
            Self::NormRowVjpParams {
                axis,
                center,
                weight,
                bias,
            } => (axis, center, weight, bias).hash(state),
            Self::Extension(op) => hash_extension(op.as_ref(), state),
        }
    }
}

fn n_inputs_from_dim_exprs(min_inputs: usize, exprs: &[&[DimExpr]]) -> usize {
    let max_idx = exprs
        .iter()
        .flat_map(|exprs| exprs.iter())
        .filter_map(DimExpr::max_input_idx)
        .max()
        .map_or(0, |max_idx| max_idx + 1);
    max_idx.max(min_inputs)
}

impl GraphOperation for StdTensorOp {
    // This graph is metadata-only; execution owns tensors in the runtime
    // submission layer rather than as graph operands.
    type Operand = ();
    type Context = ();
    type InputKey = TensorInputKey;

    fn input_count(&self) -> usize {
        match self {
            Self::Add | Self::Sub | Self::Mul | Self::DotGeneral { .. } | Self::Gather(_) => 2,
            Self::GatherDynamicSliceSizes { slice_sizes, .. } => {
                n_inputs_from_dim_exprs(2, &[slice_sizes])
            }
            Self::Neg
            | Self::Conj
            | Self::Transpose { .. }
            | Self::Convert { .. }
            | Self::ExtractDiag { .. }
            | Self::EmbedDiag { .. }
            | Self::Tril { .. }
            | Self::Triu { .. }
            | Self::Slice(_)
            | Self::Pad(_)
            | Self::Reverse { .. }
            | Self::ShapeOf { .. } => 1,
            Self::DynamicTruncate { .. } | Self::PadToMatch { .. } => 2,
            Self::Reshape { to_shape } => n_inputs_from_dim_exprs(1, &[to_shape]),
            Self::BroadcastInDim { shape, .. } => n_inputs_from_dim_exprs(1, &[shape]),
            Self::ReduceSum { .. }
            | Self::ReduceSumSquares { .. }
            | Self::ReduceProd { .. }
            | Self::ReduceMax { .. }
            | Self::ReduceMin { .. } => 1,
            Self::Softmax { masked, .. } => 1 + usize::from(*masked),
            Self::SoftmaxVjp { masked, .. } => 2 + usize::from(*masked),
            Self::NormRow { weight, bias, .. } => 1 + usize::from(*weight) + usize::from(*bias),
            Self::NormRowVjpInput { center, weight, .. } => {
                3 + usize::from(*center) + usize::from(*weight)
            }
            Self::NormRowVjpParams { center, .. } => 3 + usize::from(*center),
            Self::Div
            | Self::Rem
            | Self::Maximum
            | Self::Minimum
            | Self::Pow
            | Self::Xlogy
            | Self::DynamicSlice { .. } => 2,
            Self::Constant { .. } => 0,
            Self::RngSplit { shape, .. } => n_inputs_from_dim_exprs(1, &[shape]),
            Self::RngUniform { shape, .. }
            | Self::RngNormal { shape, .. }
            | Self::RngInteger { shape, .. } => n_inputs_from_dim_exprs(1, &[shape]),
            Self::RngFoldIn { .. } => 2,
            Self::Scatter(_) | Self::DynamicUpdateSlice => 3,
            Self::Concatenate { input_count, .. } => *input_count,
            Self::Abs
            | Self::Sign
            | Self::Exp
            | Self::Log
            | Self::Sin
            | Self::Cos
            | Self::Tanh
            | Self::Sqrt
            | Self::Rsqrt
            | Self::Expm1
            | Self::Log1p
            | Self::Erf
            | Self::Erfc
            | Self::Sigmoid
            | Self::Silu
            | Self::Softplus
            | Self::Gelu
            | Self::GeluTanh => 1,
            Self::Select | Self::Clamp => 3,
            Self::Compare(_) => 2,
            Self::Extension(op) => ExtensionOp::input_count(op.as_ref()),
        }
    }

    fn output_count(&self) -> usize {
        match self {
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Neg
            | Self::Conj
            | Self::DotGeneral { .. }
            | Self::Transpose { .. }
            | Self::Reshape { .. }
            | Self::BroadcastInDim { .. }
            | Self::Convert { .. }
            | Self::ReduceSum { .. }
            | Self::ReduceSumSquares { .. }
            | Self::Div
            | Self::Rem
            | Self::Abs
            | Self::Sign
            | Self::Maximum
            | Self::Minimum
            | Self::Compare(_)
            | Self::Select
            | Self::Clamp
            | Self::Constant { .. }
            | Self::RngSplit { .. }
            | Self::RngFoldIn { .. }
            | Self::RngUniform { .. }
            | Self::RngNormal { .. }
            | Self::RngInteger { .. }
            | Self::Exp
            | Self::Log
            | Self::Sin
            | Self::Cos
            | Self::Tanh
            | Self::Sqrt
            | Self::Rsqrt
            | Self::Pow
            | Self::Expm1
            | Self::Log1p
            | Self::Erf
            | Self::Erfc
            | Self::Xlogy
            | Self::Sigmoid
            | Self::Silu
            | Self::Softplus
            | Self::Gelu
            | Self::GeluTanh
            | Self::ExtractDiag { .. }
            | Self::EmbedDiag { .. }
            | Self::Tril { .. }
            | Self::Triu { .. }
            | Self::Gather(_)
            | Self::GatherDynamicSliceSizes { .. }
            | Self::Scatter(_)
            | Self::Slice(_)
            | Self::DynamicSlice { .. }
            | Self::DynamicUpdateSlice
            | Self::Pad(_)
            | Self::Reverse { .. }
            | Self::ShapeOf { .. }
            | Self::DynamicTruncate { .. }
            | Self::PadToMatch { .. }
            | Self::ReduceProd { .. }
            | Self::ReduceMax { .. }
            | Self::ReduceMin { .. }
            | Self::Softmax { .. }
            | Self::SoftmaxVjp { .. }
            | Self::NormRowVjpInput { .. } => 1,
            Self::NormRow { center, .. } => 2 + usize::from(*center),
            Self::NormRowVjpParams { weight, bias, .. } => {
                usize::from(*weight) + usize::from(*bias)
            }
            Self::Concatenate { .. } => 1,
            Self::Extension(op) => ExtensionOp::output_count(op.as_ref()),
        }
    }
}
