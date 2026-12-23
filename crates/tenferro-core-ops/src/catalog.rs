/// High-level category for a core primitive operation.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::{descriptor, OpCategory, PrimitiveOpKind};
///
/// assert_eq!(
///     descriptor(PrimitiveOpKind::ShapeOf).category,
///     OpCategory::Host
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpCategory {
    Elementwise,
    Analytic,
    Structural,
    Reduction,
    Contraction,
    Indexing,
    Dynamic,
    /// Counter-based random number generation (tenferro-rs#2714).
    Random,
    Host,
}

/// Dtype compatibility policy for a core primitive operation.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::{descriptor, DTypePolicy, PrimitiveOpKind};
///
/// assert_eq!(
///     descriptor(PrimitiveOpKind::Compare).dtype_policy,
///     DTypePolicy::CompareToBool
/// );
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DTypePolicy {
    SameAny,
    SameNumeric,
    SameFloat,
    /// Preserve real numeric dtype and map complex magnitude to the matching real dtype.
    AbsToReal,
    SameFloatOrComplex,
    CompareToBool,
    BoolSelect,
    Convert,
    Shape,
    Constant,
    /// The output dtype is an attribute of the operation, not an input dtype,
    /// and the samples are `F32`, `F64`, `C32` or `C64` (`RngUniform`,
    /// `RngNormal`).
    AttributeFloatOrComplex,
    /// The output dtype is an attribute of the operation and the samples are
    /// `I32` or `I64` (`RngInteger`).
    AttributeInteger,
    /// A key-derived `I32` result (`RngSplit`, `RngFoldIn`): only `I32` is in
    /// the operation's vocabulary, whatever the queried dtype.
    Key,
}

/// Static metadata for one core primitive operation.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::{descriptor, PrimitiveOpKind};
///
/// let add = descriptor(PrimitiveOpKind::Add);
/// assert_eq!(add.min_inputs, 2);
/// assert_eq!(add.max_inputs, 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrimitiveOpDescriptor {
    /// Catalog key for this operation.
    pub kind: PrimitiveOpKind,
    /// Stable snake-case operation name for diagnostics and descriptors.
    pub name: &'static str,
    /// Broad execution category.
    pub category: OpCategory,
    /// Dtype compatibility policy.
    pub dtype_policy: DTypePolicy,
    /// Minimum number of inputs accepted by the op.
    pub min_inputs: u8,
    /// Maximum number of inputs accepted by the op.
    pub max_inputs: u8,
    /// Whether this op is executed by host/runtime logic rather than a tensor backend.
    pub host_only: bool,
}

macro_rules! primitive_ops {
    ($macro:ident) => {
        $macro! {
            Add, "add", Elementwise, SameNumeric, 2, 2, false;
            Sub, "sub", Elementwise, SameNumeric, 2, 2, false;
            Mul, "mul", Elementwise, SameNumeric, 2, 2, false;
            Neg, "neg", Elementwise, SameNumeric, 1, 1, false;
            Conj, "conj", Elementwise, SameFloatOrComplex, 1, 1, false;
            Div, "div", Elementwise, SameNumeric, 2, 2, false;
            Rem, "rem", Elementwise, SameNumeric, 2, 2, false;
            Abs, "abs", Elementwise, AbsToReal, 1, 1, false;
            Sign, "sign", Elementwise, SameNumeric, 1, 1, false;
            Maximum, "maximum", Elementwise, SameNumeric, 2, 2, false;
            Minimum, "minimum", Elementwise, SameNumeric, 2, 2, false;
            Compare, "compare", Elementwise, CompareToBool, 2, 2, false;
            Select, "select", Elementwise, BoolSelect, 3, 3, false;
            Clamp, "clamp", Elementwise, SameFloat, 3, 3, false;
            Exp, "exp", Analytic, SameFloatOrComplex, 1, 1, false;
            Log, "log", Analytic, SameFloatOrComplex, 1, 1, false;
            Sin, "sin", Analytic, SameFloatOrComplex, 1, 1, false;
            Cos, "cos", Analytic, SameFloatOrComplex, 1, 1, false;
            Tanh, "tanh", Analytic, SameFloatOrComplex, 1, 1, false;
            Sqrt, "sqrt", Analytic, SameFloatOrComplex, 1, 1, false;
            Rsqrt, "rsqrt", Analytic, SameFloatOrComplex, 1, 1, false;
            Pow, "pow", Analytic, SameNumeric, 2, 2, false;
            Expm1, "expm1", Analytic, SameFloatOrComplex, 1, 1, false;
            Log1p, "log1p", Analytic, SameFloatOrComplex, 1, 1, false;
            Erf, "erf", Analytic, SameFloat, 1, 1, false;
            Erfc, "erfc", Analytic, SameFloat, 1, 1, false;
            Xlogy, "xlogy", Analytic, SameFloat, 2, 2, false;
            Sigmoid, "sigmoid", Analytic, SameFloat, 1, 1, false;
            Silu, "silu", Analytic, SameFloat, 1, 1, false;
            Softplus, "softplus", Analytic, SameFloat, 1, 1, false;
            Gelu, "gelu", Analytic, SameFloat, 1, 1, false;
            GeluTanh, "gelu_tanh", Analytic, SameFloat, 1, 1, false;
            DotGeneral, "dot_general", Contraction, SameFloatOrComplex, 2, 2, false;
            ReduceSum, "reduce_sum", Reduction, SameNumeric, 1, 1, false;
            ReduceSumSquares, "reduce_sum_squares", Reduction, SameFloat, 1, 1, false;
            ReduceProd, "reduce_prod", Reduction, SameNumeric, 1, 1, false;
            ReduceMax, "reduce_max", Reduction, SameNumeric, 1, 1, false;
            ReduceMin, "reduce_min", Reduction, SameNumeric, 1, 1, false;
            Softmax, "softmax", Reduction, SameFloat, 1, 2, false;
            SoftmaxVjp, "softmax_vjp", Reduction, SameFloat, 2, 3, false;
            NormRow, "norm_row", Reduction, SameFloat, 1, 3, false;
            NormRowVjpInput, "norm_row_vjp_input", Reduction, SameFloat, 3, 5, false;
            NormRowVjpParams, "norm_row_vjp_params", Reduction, SameFloat, 3, 4, false;
            Transpose, "transpose", Structural, SameAny, 1, 1, false;
            Reshape, "reshape", Structural, SameAny, 1, 1, false;
            BroadcastInDim, "broadcast_in_dim", Structural, SameAny, 1, 1, false;
            Convert, "convert", Structural, Convert, 1, 1, false;
            ExtractDiag, "extract_diag", Structural, SameAny, 1, 1, false;
            EmbedDiag, "embed_diag", Structural, SameAny, 1, 1, false;
            Tril, "tril", Structural, SameAny, 1, 1, false;
            Triu, "triu", Structural, SameAny, 1, 1, false;
            Gather, "gather", Indexing, SameAny, 2, 2, false;
            GatherDynamicSliceSizes, "gather_dynamic_slice_sizes", Indexing, SameAny, 2, 2, false;
            Scatter, "scatter", Indexing, SameAny, 3, 3, false;
            Slice, "slice", Indexing, SameAny, 1, 1, false;
            DynamicSlice, "dynamic_slice", Indexing, SameAny, 2, 2, false;
            DynamicUpdateSlice, "dynamic_update_slice", Indexing, SameAny, 3, 3, false;
            Pad, "pad", Indexing, SameAny, 1, 1, false;
            Concatenate, "concatenate", Indexing, SameAny, 1, u8::MAX, false;
            Reverse, "reverse", Indexing, SameAny, 1, 1, false;
            ShapeOf, "shape_of", Host, Shape, 1, 1, true;
            DynamicTruncate, "dynamic_truncate", Dynamic, SameAny, 2, 2, true;
            PadToMatch, "pad_to_match", Dynamic, SameAny, 2, 2, true;
            Constant, "constant", Host, Constant, 0, 0, true;
            RngSplit, "rng_split", Random, Key, 1, 1, false;
            RngFoldIn, "rng_fold_in", Random, Key, 2, 2, false;
            RngUniform, "rng_uniform", Random, AttributeFloatOrComplex, 1, 1, false;
            RngNormal, "rng_normal", Random, AttributeFloatOrComplex, 1, 1, false;
            RngInteger, "rng_integer", Random, AttributeInteger, 3, 3, false;
        }
    };
}

macro_rules! define_kind {
    ($( $variant:ident, $name:literal, $category:ident, $policy:ident, $min:expr, $max:expr, $host:expr; )*) => {
        /// Catalog key for a core primitive operation.
        ///
        /// # Examples
        ///
        /// ```rust
        /// use tenferro_core_ops::{descriptor, PrimitiveOpKind};
        ///
        /// assert_eq!(descriptor(PrimitiveOpKind::Add).name, "add");
        /// ```
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum PrimitiveOpKind {
            $( $variant, )*
        }

        impl PrimitiveOpKind {
            /// Number of primitive operation kinds in the catalog.
            ///
            /// # Examples
            ///
            /// ```rust
            /// use tenferro_core_ops::PrimitiveOpKind;
            ///
            /// assert!(PrimitiveOpKind::COUNT > 0);
            /// ```
            pub const COUNT: usize = [$(PrimitiveOpKind::$variant),*].len();

            /// Return this kind's dense catalog index.
            ///
            /// # Examples
            ///
            /// ```rust
            /// use tenferro_core_ops::PrimitiveOpKind;
            ///
            /// assert_eq!(PrimitiveOpKind::Add.as_index(), 0);
            /// ```
            pub const fn as_index(self) -> usize {
                self as usize
            }
        }
    };
}

primitive_ops!(define_kind);

macro_rules! define_descriptors {
    ($( $variant:ident, $name:literal, $category:ident, $policy:ident, $min:expr, $max:expr, $host:expr; )*) => {
        const DESCRIPTORS: &[PrimitiveOpDescriptor] = &[
            $(
                PrimitiveOpDescriptor {
                    kind: PrimitiveOpKind::$variant,
                    name: $name,
                    category: OpCategory::$category,
                    dtype_policy: DTypePolicy::$policy,
                    min_inputs: $min,
                    max_inputs: $max,
                    host_only: $host,
                },
            )*
        ];

        /// Return the descriptor for a primitive operation kind.
        ///
        /// # Examples
        ///
        /// ```rust
        /// use tenferro_core_ops::{descriptor, PrimitiveOpKind};
        ///
        /// assert_eq!(descriptor(PrimitiveOpKind::Add).name, "add");
        /// ```
        pub fn descriptor(kind: PrimitiveOpKind) -> &'static PrimitiveOpDescriptor {
            match kind {
                $(
                    PrimitiveOpKind::$variant => &DESCRIPTORS[PrimitiveOpKind::$variant as usize],
                )*
            }
        }
    };
}

primitive_ops!(define_descriptors);

/// Return all core primitive operation descriptors in catalog order.
///
/// # Examples
///
/// ```rust
/// use tenferro_core_ops::all_primitive_descriptors;
///
/// assert!(all_primitive_descriptors()
///     .iter()
///     .any(|descriptor| descriptor.name == "add"));
/// ```
pub fn all_primitive_descriptors() -> &'static [PrimitiveOpDescriptor] {
    DESCRIPTORS
}

#[doc(hidden)]
#[macro_export]
macro_rules! define_std_tensor_op {
    () => {
        #[derive(Clone, Debug)]
        pub enum StdTensorOp {
            // Semiring arithmetic core
            Add,
            Sub,
            Mul,
            Neg,
            Conj,
            DotGeneral {
                config: DotGeneralConfig,
            },
            Transpose {
                perm: Vec<usize>,
            },
            Reshape {
                to_shape: Vec<DimExpr>,
            },
            BroadcastInDim {
                shape: Vec<DimExpr>,
                dims: Vec<usize>,
            },
            Convert {
                from: DType,
                to: DType,
            },
            Constant {
                dtype: DType,
                bytes: Vec<u8>,
            },
            /// `n` keys derived from one key; the output has shape `[n, 2]`
            /// (`shape`), so key `j` is the view `[j, :]`.
            RngSplit {
                algorithm: $crate::RngAlgorithm,
                shape: Vec<DimExpr>,
            },
            /// One key derived from `key` and the 32-bit `data` input.
            RngFoldIn {
                algorithm: $crate::RngAlgorithm,
            },
            /// Uniform samples on `[0, 1)` of `dtype` and `shape`.
            RngUniform {
                algorithm: $crate::RngAlgorithm,
                dtype: DType,
                shape: Vec<DimExpr>,
            },
            /// Standard normal samples of `dtype` and `shape`.
            RngNormal {
                algorithm: $crate::RngAlgorithm,
                dtype: DType,
                shape: Vec<DimExpr>,
            },
            /// Integers in `[lo, hi)` of `dtype` and `shape`.
            RngInteger {
                algorithm: $crate::RngAlgorithm,
                dtype: DType,
                shape: Vec<DimExpr>,
            },
            ReduceSum {
                axes: Vec<usize>,
            },
            ReduceSumSquares {
                axes: Vec<usize>,
            },

            // Elementwise (non-semiring)
            Div,
            Rem,
            Abs,
            Sign,
            Maximum,
            Minimum,
            Compare(CompareDir),
            Select,
            Clamp,

            // Analytic
            Exp,
            Log,
            Sin,
            Cos,
            Tanh,
            Sqrt,
            Rsqrt,
            Pow,
            Expm1,
            Log1p,
            Erf,
            Erfc,
            Xlogy,
            Sigmoid,
            Silu,
            Softplus,
            Gelu,
            GeluTanh,

            // Diagonal extraction / embedding (AD-closed pair)
            ExtractDiag {
                axis_a: usize,
                axis_b: usize,
            },
            EmbedDiag {
                axis_a: usize,
                axis_b: usize,
            },
            Tril {
                k: i64,
            },
            Triu {
                k: i64,
            },

            // Indexing
            Gather(GatherConfig),
            GatherDynamicSliceSizes {
                offset_dims: Vec<usize>,
                collapsed_slice_dims: Vec<usize>,
                start_index_map: Vec<usize>,
                index_vector_dim: usize,
                slice_sizes: Vec<DimExpr>,
            },
            Scatter(ScatterConfig),
            Slice(SliceConfig),
            DynamicSlice {
                slice_sizes: Vec<usize>,
            },
            DynamicUpdateSlice,
            Pad(PadConfig),
            Concatenate {
                axis: usize,
                input_count: usize,
            },
            Reverse {
                axes: Vec<usize>,
            },
            ShapeOf {
                axis: usize,
            },
            DynamicTruncate {
                axis: usize,
            },
            PadToMatch {
                axis: usize,
            },

            // Reductions
            ReduceProd {
                axes: Vec<usize>,
            },
            ReduceMax {
                axes: Vec<usize>,
            },
            ReduceMin {
                axes: Vec<usize>,
            },
            /// (Log-)softmax along `axis` of input 0; input 1 is the `Bool` mask,
            /// right-aligned with input 0, exactly when `masked`.
            Softmax {
                axis: usize,
                log: bool,
                masked: bool,
            },
            /// Closed-form VJP of `Softmax`: inputs are the forward output, its
            /// cotangent and, exactly when `masked`, the forward mask.
            SoftmaxVjp {
                axis: usize,
                log: bool,
                masked: bool,
            },
            /// `layer_norm` (`center`) or `rms_norm` along `axis`. Inputs are
            /// `x[, weight][, bias]`; outputs are `y[, mean], inv`, where the row
            /// statistics have the shape of `x` without `axis` and `mean` is
            /// present exactly when `center`.
            NormRow {
                axis: usize,
                eps: f64,
                center: bool,
                weight: bool,
                bias: bool,
            },
            /// Closed-form VJP of `NormRow` in `x`: inputs are
            /// `x, dy[, mean], inv[, weight]`.
            NormRowVjpInput {
                axis: usize,
                center: bool,
                weight: bool,
            },
            /// Closed-form VJP of `NormRow` in its affine parameters: inputs are
            /// `x, dy[, mean], inv`, outputs the requested `[dweight][, dbias]`.
            NormRowVjpParams {
                axis: usize,
                center: bool,
                weight: bool,
                bias: bool,
            },

            /// Out-of-tree extension carrier.
            ///
            /// See [`crate::ext_op`] and `docs/spec/extension-op.md`. Identity,
            /// hashing, equality, arity, shape inference, and AD rules are delegated
            /// to the inner [`ExtensionOp`] trait object.
            Extension(Arc<dyn ExtensionOp>),
        }

        impl StdTensorOp {
            /// Return the core primitive catalog kind for this graph operation.
            ///
            /// Extension operations do not claim a core primitive kind; they are
            /// dispatched through their extension family id instead.
            ///
            /// # Examples
            ///
            /// ```rust
            /// use tenferro_core_ops::PrimitiveOpKind;
            /// use tenferro_ops::std_tensor_op::StdTensorOp;
            ///
            /// assert_eq!(StdTensorOp::Add.primitive_kind(), Some(PrimitiveOpKind::Add));
            /// ```
            pub fn primitive_kind(&self) -> Option<$crate::PrimitiveOpKind> {
                let kind = match self {
                    Self::Add => $crate::PrimitiveOpKind::Add,
                    Self::Sub => $crate::PrimitiveOpKind::Sub,
                    Self::Mul => $crate::PrimitiveOpKind::Mul,
                    Self::Neg => $crate::PrimitiveOpKind::Neg,
                    Self::Conj => $crate::PrimitiveOpKind::Conj,
                    Self::DotGeneral { .. } => $crate::PrimitiveOpKind::DotGeneral,
                    Self::Transpose { .. } => $crate::PrimitiveOpKind::Transpose,
                    Self::Reshape { .. } => $crate::PrimitiveOpKind::Reshape,
                    Self::BroadcastInDim { .. } => $crate::PrimitiveOpKind::BroadcastInDim,
                    Self::Convert { .. } => $crate::PrimitiveOpKind::Convert,
                    Self::Constant { .. } => $crate::PrimitiveOpKind::Constant,
                    Self::RngSplit { .. } => $crate::PrimitiveOpKind::RngSplit,
                    Self::RngFoldIn { .. } => $crate::PrimitiveOpKind::RngFoldIn,
                    Self::RngUniform { .. } => $crate::PrimitiveOpKind::RngUniform,
                    Self::RngNormal { .. } => $crate::PrimitiveOpKind::RngNormal,
                    Self::RngInteger { .. } => $crate::PrimitiveOpKind::RngInteger,
                    Self::ReduceSum { .. } => $crate::PrimitiveOpKind::ReduceSum,
                    Self::ReduceSumSquares { .. } => $crate::PrimitiveOpKind::ReduceSumSquares,
                    Self::Div => $crate::PrimitiveOpKind::Div,
                    Self::Rem => $crate::PrimitiveOpKind::Rem,
                    Self::Abs => $crate::PrimitiveOpKind::Abs,
                    Self::Sign => $crate::PrimitiveOpKind::Sign,
                    Self::Maximum => $crate::PrimitiveOpKind::Maximum,
                    Self::Minimum => $crate::PrimitiveOpKind::Minimum,
                    Self::Compare(_) => $crate::PrimitiveOpKind::Compare,
                    Self::Select => $crate::PrimitiveOpKind::Select,
                    Self::Clamp => $crate::PrimitiveOpKind::Clamp,
                    Self::Exp => $crate::PrimitiveOpKind::Exp,
                    Self::Log => $crate::PrimitiveOpKind::Log,
                    Self::Sin => $crate::PrimitiveOpKind::Sin,
                    Self::Cos => $crate::PrimitiveOpKind::Cos,
                    Self::Tanh => $crate::PrimitiveOpKind::Tanh,
                    Self::Sqrt => $crate::PrimitiveOpKind::Sqrt,
                    Self::Rsqrt => $crate::PrimitiveOpKind::Rsqrt,
                    Self::Pow => $crate::PrimitiveOpKind::Pow,
                    Self::Expm1 => $crate::PrimitiveOpKind::Expm1,
                    Self::Log1p => $crate::PrimitiveOpKind::Log1p,
                    Self::Erf => $crate::PrimitiveOpKind::Erf,
                    Self::Erfc => $crate::PrimitiveOpKind::Erfc,
                    Self::Xlogy => $crate::PrimitiveOpKind::Xlogy,
                    Self::Sigmoid => $crate::PrimitiveOpKind::Sigmoid,
                    Self::Silu => $crate::PrimitiveOpKind::Silu,
                    Self::Softplus => $crate::PrimitiveOpKind::Softplus,
                    Self::Gelu => $crate::PrimitiveOpKind::Gelu,
                    Self::GeluTanh => $crate::PrimitiveOpKind::GeluTanh,
                    Self::ExtractDiag { .. } => $crate::PrimitiveOpKind::ExtractDiag,
                    Self::EmbedDiag { .. } => $crate::PrimitiveOpKind::EmbedDiag,
                    Self::Tril { .. } => $crate::PrimitiveOpKind::Tril,
                    Self::Triu { .. } => $crate::PrimitiveOpKind::Triu,
                    Self::Gather(_) => $crate::PrimitiveOpKind::Gather,
                    Self::GatherDynamicSliceSizes { .. } => {
                        $crate::PrimitiveOpKind::GatherDynamicSliceSizes
                    }
                    Self::Scatter(_) => $crate::PrimitiveOpKind::Scatter,
                    Self::Slice(_) => $crate::PrimitiveOpKind::Slice,
                    Self::DynamicSlice { .. } => $crate::PrimitiveOpKind::DynamicSlice,
                    Self::DynamicUpdateSlice => $crate::PrimitiveOpKind::DynamicUpdateSlice,
                    Self::Pad(_) => $crate::PrimitiveOpKind::Pad,
                    Self::Concatenate { .. } => $crate::PrimitiveOpKind::Concatenate,
                    Self::Reverse { .. } => $crate::PrimitiveOpKind::Reverse,
                    Self::ShapeOf { .. } => $crate::PrimitiveOpKind::ShapeOf,
                    Self::DynamicTruncate { .. } => $crate::PrimitiveOpKind::DynamicTruncate,
                    Self::PadToMatch { .. } => $crate::PrimitiveOpKind::PadToMatch,
                    Self::ReduceProd { .. } => $crate::PrimitiveOpKind::ReduceProd,
                    Self::ReduceMax { .. } => $crate::PrimitiveOpKind::ReduceMax,
                    Self::ReduceMin { .. } => $crate::PrimitiveOpKind::ReduceMin,
                    Self::Softmax { .. } => $crate::PrimitiveOpKind::Softmax,
                    Self::SoftmaxVjp { .. } => $crate::PrimitiveOpKind::SoftmaxVjp,
                    Self::NormRow { .. } => $crate::PrimitiveOpKind::NormRow,
                    Self::NormRowVjpInput { .. } => $crate::PrimitiveOpKind::NormRowVjpInput,
                    Self::NormRowVjpParams { .. } => $crate::PrimitiveOpKind::NormRowVjpParams,
                    Self::Extension(_) => return None,
                };
                Some(kind)
            }

            #[cfg(test)]
            pub(crate) fn sample_from_kind(kind: $crate::PrimitiveOpKind) -> Self {
                match kind {
                    $crate::PrimitiveOpKind::Add => Self::Add,
                    $crate::PrimitiveOpKind::Sub => Self::Sub,
                    $crate::PrimitiveOpKind::Mul => Self::Mul,
                    $crate::PrimitiveOpKind::Neg => Self::Neg,
                    $crate::PrimitiveOpKind::Conj => Self::Conj,
                    $crate::PrimitiveOpKind::DotGeneral => Self::DotGeneral {
                        config: DotGeneralConfig {
                            lhs_contracting_dims: [0].as_slice().into(),
                            rhs_contracting_dims: [0].as_slice().into(),
                            lhs_batch_dims: [].as_slice().into(),
                            rhs_batch_dims: [].as_slice().into(),
                        },
                    },
                    $crate::PrimitiveOpKind::Transpose => Self::Transpose { perm: vec![0] },
                    $crate::PrimitiveOpKind::Reshape => Self::Reshape {
                        to_shape: vec![DimExpr::Const(1)],
                    },
                    $crate::PrimitiveOpKind::BroadcastInDim => Self::BroadcastInDim {
                        shape: vec![DimExpr::Const(1)],
                        dims: vec![0],
                    },
                    $crate::PrimitiveOpKind::Convert => Self::Convert {
                        from: DType::F32,
                        to: DType::F64,
                    },
                    $crate::PrimitiveOpKind::Constant => Self::Constant {
                        dtype: DType::F64,
                        bytes: 0.0_f64.to_le_bytes().to_vec(),
                    },
                    $crate::PrimitiveOpKind::RngSplit => Self::RngSplit {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                        shape: vec![DimExpr::Const(1), DimExpr::Const(2)],
                    },
                    $crate::PrimitiveOpKind::RngFoldIn => Self::RngFoldIn {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                    },
                    $crate::PrimitiveOpKind::RngUniform => Self::RngUniform {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                        dtype: DType::F64,
                        shape: vec![DimExpr::Const(1)],
                    },
                    $crate::PrimitiveOpKind::RngNormal => Self::RngNormal {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                        dtype: DType::F64,
                        shape: vec![DimExpr::Const(1)],
                    },
                    $crate::PrimitiveOpKind::RngInteger => Self::RngInteger {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                        dtype: DType::I64,
                        shape: vec![DimExpr::Const(1)],
                    },
                    $crate::PrimitiveOpKind::ReduceSum => Self::ReduceSum { axes: vec![0] },
                    $crate::PrimitiveOpKind::ReduceSumSquares => {
                        Self::ReduceSumSquares { axes: vec![0] }
                    }
                    $crate::PrimitiveOpKind::Div => Self::Div,
                    $crate::PrimitiveOpKind::Rem => Self::Rem,
                    $crate::PrimitiveOpKind::Abs => Self::Abs,
                    $crate::PrimitiveOpKind::Sign => Self::Sign,
                    $crate::PrimitiveOpKind::Maximum => Self::Maximum,
                    $crate::PrimitiveOpKind::Minimum => Self::Minimum,
                    $crate::PrimitiveOpKind::Compare => Self::Compare(CompareDir::Eq),
                    $crate::PrimitiveOpKind::Select => Self::Select,
                    $crate::PrimitiveOpKind::Clamp => Self::Clamp,
                    $crate::PrimitiveOpKind::Exp => Self::Exp,
                    $crate::PrimitiveOpKind::Log => Self::Log,
                    $crate::PrimitiveOpKind::Sin => Self::Sin,
                    $crate::PrimitiveOpKind::Cos => Self::Cos,
                    $crate::PrimitiveOpKind::Tanh => Self::Tanh,
                    $crate::PrimitiveOpKind::Sqrt => Self::Sqrt,
                    $crate::PrimitiveOpKind::Rsqrt => Self::Rsqrt,
                    $crate::PrimitiveOpKind::Pow => Self::Pow,
                    $crate::PrimitiveOpKind::Expm1 => Self::Expm1,
                    $crate::PrimitiveOpKind::Log1p => Self::Log1p,
                    $crate::PrimitiveOpKind::Erf => Self::Erf,
                    $crate::PrimitiveOpKind::Erfc => Self::Erfc,
                    $crate::PrimitiveOpKind::Xlogy => Self::Xlogy,
                    $crate::PrimitiveOpKind::Sigmoid => Self::Sigmoid,
                    $crate::PrimitiveOpKind::Silu => Self::Silu,
                    $crate::PrimitiveOpKind::Softplus => Self::Softplus,
                    $crate::PrimitiveOpKind::Gelu => Self::Gelu,
                    $crate::PrimitiveOpKind::GeluTanh => Self::GeluTanh,
                    $crate::PrimitiveOpKind::ExtractDiag => Self::ExtractDiag {
                        axis_a: 0,
                        axis_b: 1,
                    },
                    $crate::PrimitiveOpKind::EmbedDiag => Self::EmbedDiag {
                        axis_a: 0,
                        axis_b: 1,
                    },
                    $crate::PrimitiveOpKind::Tril => Self::Tril { k: 0 },
                    $crate::PrimitiveOpKind::Triu => Self::Triu { k: 0 },
                    $crate::PrimitiveOpKind::Gather => Self::Gather(GatherConfig {
                        offset_dims: vec![],
                        collapsed_slice_dims: vec![0],
                        start_index_map: vec![0],
                        index_vector_dim: 1,
                        slice_sizes: vec![1],
                    }),
                    $crate::PrimitiveOpKind::GatherDynamicSliceSizes => {
                        Self::GatherDynamicSliceSizes {
                            offset_dims: vec![],
                            collapsed_slice_dims: vec![0],
                            start_index_map: vec![0],
                            index_vector_dim: 1,
                            slice_sizes: vec![DimExpr::Const(1)],
                        }
                    }
                    $crate::PrimitiveOpKind::Scatter => Self::Scatter(ScatterConfig {
                        update_window_dims: vec![],
                        inserted_window_dims: vec![0],
                        scatter_dims_to_operand_dims: vec![0],
                        index_vector_dim: 1,
                    }),
                    $crate::PrimitiveOpKind::Slice => Self::Slice(SliceConfig {
                        starts: vec![0],
                        limits: vec![1],
                        strides: vec![1],
                    }),
                    $crate::PrimitiveOpKind::DynamicSlice => Self::DynamicSlice {
                        slice_sizes: vec![1],
                    },
                    $crate::PrimitiveOpKind::DynamicUpdateSlice => Self::DynamicUpdateSlice,
                    $crate::PrimitiveOpKind::Pad => Self::Pad(PadConfig {
                        edge_padding_low: vec![0],
                        edge_padding_high: vec![0],
                        interior_padding: vec![0],
                    }),
                    $crate::PrimitiveOpKind::Concatenate => Self::Concatenate {
                        axis: 0,
                        input_count: 1,
                    },
                    $crate::PrimitiveOpKind::Reverse => Self::Reverse { axes: vec![0] },
                    $crate::PrimitiveOpKind::ShapeOf => Self::ShapeOf { axis: 0 },
                    $crate::PrimitiveOpKind::DynamicTruncate => Self::DynamicTruncate { axis: 0 },
                    $crate::PrimitiveOpKind::PadToMatch => Self::PadToMatch { axis: 0 },
                    $crate::PrimitiveOpKind::ReduceProd => Self::ReduceProd { axes: vec![0] },
                    $crate::PrimitiveOpKind::ReduceMax => Self::ReduceMax { axes: vec![0] },
                    $crate::PrimitiveOpKind::ReduceMin => Self::ReduceMin { axes: vec![0] },
                    $crate::PrimitiveOpKind::Softmax => Self::Softmax {
                        axis: 0,
                        log: false,
                        masked: false,
                    },
                    $crate::PrimitiveOpKind::SoftmaxVjp => Self::SoftmaxVjp {
                        axis: 0,
                        log: false,
                        masked: false,
                    },
                    $crate::PrimitiveOpKind::NormRow => Self::NormRow {
                        axis: 0,
                        eps: 1e-5,
                        center: true,
                        weight: false,
                        bias: false,
                    },
                    $crate::PrimitiveOpKind::NormRowVjpInput => Self::NormRowVjpInput {
                        axis: 0,
                        center: true,
                        weight: false,
                    },
                    $crate::PrimitiveOpKind::NormRowVjpParams => Self::NormRowVjpParams {
                        axis: 0,
                        center: true,
                        weight: true,
                        bias: true,
                    },
                }
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! define_elementwise_fusion_op {
    () => {
        /// Elementwise op kinds supported by backend fusion implementations.
        #[doc(hidden)]
        #[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
        pub enum ElementwiseFusionOp {
            Add,
            Subtract,
            Multiply,
            Negate,
            Conj,
            Divide,
            Remainder,
            Abs,
            Maximum,
            Minimum,
            Clamp,
            Exp,
            Log,
            Sin,
            Cos,
            Tanh,
            Sqrt,
            Rsqrt,
            Pow,
            Expm1,
            Log1p,
            Erf,
            Erfc,
            Xlogy,
            Sigmoid,
            Silu,
            Softplus,
            Gelu,
            GeluTanh,
        }

        #[cfg(test)]
        impl ElementwiseFusionOp {
            pub(crate) fn iter() -> impl Iterator<Item = Self> {
                [
                    Self::Add,
                    Self::Subtract,
                    Self::Multiply,
                    Self::Negate,
                    Self::Conj,
                    Self::Divide,
                    Self::Remainder,
                    Self::Abs,
                    Self::Maximum,
                    Self::Minimum,
                    Self::Clamp,
                    Self::Exp,
                    Self::Log,
                    Self::Sin,
                    Self::Cos,
                    Self::Tanh,
                    Self::Sqrt,
                    Self::Rsqrt,
                    Self::Pow,
                    Self::Expm1,
                    Self::Log1p,
                    Self::Erf,
                    Self::Erfc,
                    Self::Xlogy,
                    Self::Sigmoid,
                    Self::Silu,
                    Self::Softplus,
                    Self::Gelu,
                    Self::GeluTanh,
                ]
                .into_iter()
            }

            pub(crate) fn from_primitive_kind(kind: $crate::PrimitiveOpKind) -> Option<Self> {
                match kind {
                    $crate::PrimitiveOpKind::Add => Some(Self::Add),
                    $crate::PrimitiveOpKind::Sub => Some(Self::Subtract),
                    $crate::PrimitiveOpKind::Mul => Some(Self::Multiply),
                    $crate::PrimitiveOpKind::Neg => Some(Self::Negate),
                    $crate::PrimitiveOpKind::Conj => Some(Self::Conj),
                    $crate::PrimitiveOpKind::Div => Some(Self::Divide),
                    $crate::PrimitiveOpKind::Rem => Some(Self::Remainder),
                    $crate::PrimitiveOpKind::Abs => Some(Self::Abs),
                    $crate::PrimitiveOpKind::Maximum => Some(Self::Maximum),
                    $crate::PrimitiveOpKind::Minimum => Some(Self::Minimum),
                    $crate::PrimitiveOpKind::Clamp => Some(Self::Clamp),
                    $crate::PrimitiveOpKind::Exp => Some(Self::Exp),
                    $crate::PrimitiveOpKind::Log => Some(Self::Log),
                    $crate::PrimitiveOpKind::Sin => Some(Self::Sin),
                    $crate::PrimitiveOpKind::Cos => Some(Self::Cos),
                    $crate::PrimitiveOpKind::Tanh => Some(Self::Tanh),
                    $crate::PrimitiveOpKind::Sqrt => Some(Self::Sqrt),
                    $crate::PrimitiveOpKind::Rsqrt => Some(Self::Rsqrt),
                    $crate::PrimitiveOpKind::Pow => Some(Self::Pow),
                    $crate::PrimitiveOpKind::Expm1 => Some(Self::Expm1),
                    $crate::PrimitiveOpKind::Log1p => Some(Self::Log1p),
                    $crate::PrimitiveOpKind::Erf => Some(Self::Erf),
                    $crate::PrimitiveOpKind::Erfc => Some(Self::Erfc),
                    $crate::PrimitiveOpKind::Xlogy => Some(Self::Xlogy),
                    $crate::PrimitiveOpKind::Sigmoid => Some(Self::Sigmoid),
                    $crate::PrimitiveOpKind::Silu => Some(Self::Silu),
                    $crate::PrimitiveOpKind::Softplus => Some(Self::Softplus),
                    $crate::PrimitiveOpKind::Gelu => Some(Self::Gelu),
                    $crate::PrimitiveOpKind::GeluTanh => Some(Self::GeluTanh),
                    _ => None,
                }
            }

            pub(crate) fn primitive_kind(self) -> $crate::PrimitiveOpKind {
                match self {
                    Self::Add => $crate::PrimitiveOpKind::Add,
                    Self::Subtract => $crate::PrimitiveOpKind::Sub,
                    Self::Multiply => $crate::PrimitiveOpKind::Mul,
                    Self::Negate => $crate::PrimitiveOpKind::Neg,
                    Self::Conj => $crate::PrimitiveOpKind::Conj,
                    Self::Divide => $crate::PrimitiveOpKind::Div,
                    Self::Remainder => $crate::PrimitiveOpKind::Rem,
                    Self::Abs => $crate::PrimitiveOpKind::Abs,
                    Self::Maximum => $crate::PrimitiveOpKind::Maximum,
                    Self::Minimum => $crate::PrimitiveOpKind::Minimum,
                    Self::Clamp => $crate::PrimitiveOpKind::Clamp,
                    Self::Exp => $crate::PrimitiveOpKind::Exp,
                    Self::Log => $crate::PrimitiveOpKind::Log,
                    Self::Sin => $crate::PrimitiveOpKind::Sin,
                    Self::Cos => $crate::PrimitiveOpKind::Cos,
                    Self::Tanh => $crate::PrimitiveOpKind::Tanh,
                    Self::Sqrt => $crate::PrimitiveOpKind::Sqrt,
                    Self::Rsqrt => $crate::PrimitiveOpKind::Rsqrt,
                    Self::Pow => $crate::PrimitiveOpKind::Pow,
                    Self::Expm1 => $crate::PrimitiveOpKind::Expm1,
                    Self::Log1p => $crate::PrimitiveOpKind::Log1p,
                    Self::Erf => $crate::PrimitiveOpKind::Erf,
                    Self::Erfc => $crate::PrimitiveOpKind::Erfc,
                    Self::Xlogy => $crate::PrimitiveOpKind::Xlogy,
                    Self::Sigmoid => $crate::PrimitiveOpKind::Sigmoid,
                    Self::Silu => $crate::PrimitiveOpKind::Silu,
                    Self::Softplus => $crate::PrimitiveOpKind::Softplus,
                    Self::Gelu => $crate::PrimitiveOpKind::Gelu,
                    Self::GeluTanh => $crate::PrimitiveOpKind::GeluTanh,
                }
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! define_exec_op {
    () => {
        #[derive(Clone, Debug)]
        pub enum ExecOp {
            Transpose {
                perm: Vec<usize>,
            },
            Reshape {
                shape: Vec<DimExpr>,
            },
            BroadcastInDim {
                shape: Vec<DimExpr>,
                dims: Vec<usize>,
            },
            Convert {
                to: DType,
            },
            Constant {
                dtype: DType,
                bytes: Vec<u8>,
            },
            /// `n` keys derived from one key; the output has shape `[n, 2]`.
            RngSplit {
                algorithm: $crate::RngAlgorithm,
                shape: Vec<DimExpr>,
            },
            /// One key derived from `key` and the 32-bit `data` input.
            RngFoldIn {
                algorithm: $crate::RngAlgorithm,
            },
            /// Uniform samples on `[0, 1)`.
            RngUniform {
                algorithm: $crate::RngAlgorithm,
                dtype: DType,
                shape: Vec<DimExpr>,
            },
            /// Standard normal samples.
            RngNormal {
                algorithm: $crate::RngAlgorithm,
                dtype: DType,
                shape: Vec<DimExpr>,
            },
            /// Integers in `[lo, hi)`.
            RngInteger {
                algorithm: $crate::RngAlgorithm,
                dtype: DType,
                shape: Vec<DimExpr>,
            },
            DotGeneral(DotGeneralConfig),
            DotGeneralWithConj {
                config: DotGeneralConfig,
                lhs_conj: bool,
                rhs_conj: bool,
            },
            ReduceSum {
                axes: Vec<usize>,
            },
            ReduceSumSquares {
                axes: Vec<usize>,
            },
            ExtractDiag {
                axis_a: usize,
                axis_b: usize,
            },
            EmbedDiag {
                axis_a: usize,
                axis_b: usize,
            },
            Tril {
                k: i64,
            },
            Triu {
                k: i64,
            },
            Add,
            Subtract,
            Multiply,
            Negate,
            Conj,
            Divide,
            Remainder,
            Abs,
            Sign,
            Maximum,
            Minimum,
            Compare(CompareDir),
            Select,
            Clamp,
            Exp,
            Log,
            Sin,
            Cos,
            Tanh,
            Sqrt,
            Rsqrt,
            Pow,
            Expm1,
            Log1p,
            Erf,
            Erfc,
            Xlogy,
            Sigmoid,
            Silu,
            Softplus,
            Gelu,
            GeluTanh,
            Gather(GatherConfig),
            GatherDynamicSliceSizes {
                offset_dims: Vec<usize>,
                collapsed_slice_dims: Vec<usize>,
                start_index_map: Vec<usize>,
                index_vector_dim: usize,
                slice_sizes: Vec<DimExpr>,
            },
            Scatter(ScatterConfig),
            Slice(SliceConfig),
            DynamicSlice {
                slice_sizes: Vec<usize>,
            },
            DynamicUpdateSlice,
            Pad(PadConfig),
            Concatenate {
                axis: usize,
            },
            Reverse {
                axes: Vec<usize>,
            },
            ShapeOf {
                axis: usize,
            },
            DynamicTruncate {
                axis: usize,
            },
            PadToMatch {
                axis: usize,
            },
            ReduceProd {
                axes: Vec<usize>,
            },
            ReduceMax {
                axes: Vec<usize>,
            },
            ReduceMin {
                axes: Vec<usize>,
            },
            /// (Log-)softmax along `axis` of input 0; input 1 is the `Bool` mask,
            /// right-aligned with input 0, exactly when `masked`.
            Softmax {
                axis: usize,
                log: bool,
                masked: bool,
            },
            /// Closed-form VJP of `Softmax`: inputs are the forward output, its
            /// cotangent and, exactly when `masked`, the forward mask.
            SoftmaxVjp {
                axis: usize,
                log: bool,
                masked: bool,
            },
            /// `layer_norm` (`center`) or `rms_norm` along `axis`. Inputs are
            /// `x[, weight][, bias]`; outputs are `y[, mean], inv`, where the row
            /// statistics have the shape of `x` without `axis` and `mean` is
            /// present exactly when `center`.
            NormRow {
                axis: usize,
                eps: f64,
                center: bool,
                weight: bool,
                bias: bool,
            },
            /// Closed-form VJP of `NormRow` in `x`: inputs are
            /// `x, dy[, mean], inv[, weight]`.
            NormRowVjpInput {
                axis: usize,
                center: bool,
                weight: bool,
            },
            /// Closed-form VJP of `NormRow` in its affine parameters: inputs are
            /// `x, dy[, mean], inv`, outputs the requested `[dweight][, dbias]`.
            NormRowVjpParams {
                axis: usize,
                center: bool,
                weight: bool,
                bias: bool,
            },
            /// Out-of-tree extension carrier in the execution IR.
            ///
            /// Payload and dispatch are defined by the inner [`ExtensionOp`]. The
            /// execution pipeline treats extensions as single-instruction FFI
            /// boundaries (spec Section 8), dispatched through the executor's
            /// registered extension runtime, unless the payload exposes a fusible
            /// elementwise body (spec Section 4): the native planner may then
            /// splice that body into an adjacent elementwise region.
            Extension(Arc<dyn ExtensionOp>),
        }

        impl ExecOp {
            pub(crate) fn primitive_kind(&self) -> Option<$crate::PrimitiveOpKind> {
                let kind = match self {
                    Self::Transpose { .. } => $crate::PrimitiveOpKind::Transpose,
                    Self::Reshape { .. } => $crate::PrimitiveOpKind::Reshape,
                    Self::BroadcastInDim { .. } => $crate::PrimitiveOpKind::BroadcastInDim,
                    Self::Convert { .. } => $crate::PrimitiveOpKind::Convert,
                    Self::Constant { .. } => $crate::PrimitiveOpKind::Constant,
                    Self::RngSplit { .. } => $crate::PrimitiveOpKind::RngSplit,
                    Self::RngFoldIn { .. } => $crate::PrimitiveOpKind::RngFoldIn,
                    Self::RngUniform { .. } => $crate::PrimitiveOpKind::RngUniform,
                    Self::RngNormal { .. } => $crate::PrimitiveOpKind::RngNormal,
                    Self::RngInteger { .. } => $crate::PrimitiveOpKind::RngInteger,
                    Self::DotGeneral(_) | Self::DotGeneralWithConj { .. } => {
                        $crate::PrimitiveOpKind::DotGeneral
                    }
                    Self::ReduceSum { .. } => $crate::PrimitiveOpKind::ReduceSum,
                    Self::ReduceSumSquares { .. } => $crate::PrimitiveOpKind::ReduceSumSquares,
                    Self::ExtractDiag { .. } => $crate::PrimitiveOpKind::ExtractDiag,
                    Self::EmbedDiag { .. } => $crate::PrimitiveOpKind::EmbedDiag,
                    Self::Tril { .. } => $crate::PrimitiveOpKind::Tril,
                    Self::Triu { .. } => $crate::PrimitiveOpKind::Triu,
                    Self::Add => $crate::PrimitiveOpKind::Add,
                    Self::Subtract => $crate::PrimitiveOpKind::Sub,
                    Self::Multiply => $crate::PrimitiveOpKind::Mul,
                    Self::Negate => $crate::PrimitiveOpKind::Neg,
                    Self::Conj => $crate::PrimitiveOpKind::Conj,
                    Self::Divide => $crate::PrimitiveOpKind::Div,
                    Self::Remainder => $crate::PrimitiveOpKind::Rem,
                    Self::Abs => $crate::PrimitiveOpKind::Abs,
                    Self::Sign => $crate::PrimitiveOpKind::Sign,
                    Self::Maximum => $crate::PrimitiveOpKind::Maximum,
                    Self::Minimum => $crate::PrimitiveOpKind::Minimum,
                    Self::Compare(_) => $crate::PrimitiveOpKind::Compare,
                    Self::Select => $crate::PrimitiveOpKind::Select,
                    Self::Clamp => $crate::PrimitiveOpKind::Clamp,
                    Self::Exp => $crate::PrimitiveOpKind::Exp,
                    Self::Log => $crate::PrimitiveOpKind::Log,
                    Self::Sin => $crate::PrimitiveOpKind::Sin,
                    Self::Cos => $crate::PrimitiveOpKind::Cos,
                    Self::Tanh => $crate::PrimitiveOpKind::Tanh,
                    Self::Sqrt => $crate::PrimitiveOpKind::Sqrt,
                    Self::Rsqrt => $crate::PrimitiveOpKind::Rsqrt,
                    Self::Pow => $crate::PrimitiveOpKind::Pow,
                    Self::Expm1 => $crate::PrimitiveOpKind::Expm1,
                    Self::Log1p => $crate::PrimitiveOpKind::Log1p,
                    Self::Erf => $crate::PrimitiveOpKind::Erf,
                    Self::Erfc => $crate::PrimitiveOpKind::Erfc,
                    Self::Xlogy => $crate::PrimitiveOpKind::Xlogy,
                    Self::Sigmoid => $crate::PrimitiveOpKind::Sigmoid,
                    Self::Silu => $crate::PrimitiveOpKind::Silu,
                    Self::Softplus => $crate::PrimitiveOpKind::Softplus,
                    Self::Gelu => $crate::PrimitiveOpKind::Gelu,
                    Self::GeluTanh => $crate::PrimitiveOpKind::GeluTanh,
                    Self::Gather(_) => $crate::PrimitiveOpKind::Gather,
                    Self::GatherDynamicSliceSizes { .. } => {
                        $crate::PrimitiveOpKind::GatherDynamicSliceSizes
                    }
                    Self::Scatter(_) => $crate::PrimitiveOpKind::Scatter,
                    Self::Slice(_) => $crate::PrimitiveOpKind::Slice,
                    Self::DynamicSlice { .. } => $crate::PrimitiveOpKind::DynamicSlice,
                    Self::DynamicUpdateSlice => $crate::PrimitiveOpKind::DynamicUpdateSlice,
                    Self::Pad(_) => $crate::PrimitiveOpKind::Pad,
                    Self::Concatenate { .. } => $crate::PrimitiveOpKind::Concatenate,
                    Self::Reverse { .. } => $crate::PrimitiveOpKind::Reverse,
                    Self::ShapeOf { .. } => $crate::PrimitiveOpKind::ShapeOf,
                    Self::DynamicTruncate { .. } => $crate::PrimitiveOpKind::DynamicTruncate,
                    Self::PadToMatch { .. } => $crate::PrimitiveOpKind::PadToMatch,
                    Self::ReduceProd { .. } => $crate::PrimitiveOpKind::ReduceProd,
                    Self::ReduceMax { .. } => $crate::PrimitiveOpKind::ReduceMax,
                    Self::ReduceMin { .. } => $crate::PrimitiveOpKind::ReduceMin,
                    Self::Softmax { .. } => $crate::PrimitiveOpKind::Softmax,
                    Self::SoftmaxVjp { .. } => $crate::PrimitiveOpKind::SoftmaxVjp,
                    Self::NormRow { .. } => $crate::PrimitiveOpKind::NormRow,
                    Self::NormRowVjpInput { .. } => $crate::PrimitiveOpKind::NormRowVjpInput,
                    Self::NormRowVjpParams { .. } => $crate::PrimitiveOpKind::NormRowVjpParams,
                    Self::Extension(_) => return None,
                };
                Some(kind)
            }

            pub(crate) fn from_std_tensor_op(
                op: &tenferro_ops::std_tensor_op::StdTensorOp,
            ) -> Self {
                match op {
                    tenferro_ops::std_tensor_op::StdTensorOp::Add => Self::Add,
                    tenferro_ops::std_tensor_op::StdTensorOp::Sub => Self::Subtract,
                    tenferro_ops::std_tensor_op::StdTensorOp::Mul => Self::Multiply,
                    tenferro_ops::std_tensor_op::StdTensorOp::Neg => Self::Negate,
                    tenferro_ops::std_tensor_op::StdTensorOp::Conj => Self::Conj,
                    tenferro_ops::std_tensor_op::StdTensorOp::Div => Self::Divide,
                    tenferro_ops::std_tensor_op::StdTensorOp::Rem => Self::Remainder,
                    tenferro_ops::std_tensor_op::StdTensorOp::Abs => Self::Abs,
                    tenferro_ops::std_tensor_op::StdTensorOp::Sign => Self::Sign,
                    tenferro_ops::std_tensor_op::StdTensorOp::Maximum => Self::Maximum,
                    tenferro_ops::std_tensor_op::StdTensorOp::Minimum => Self::Minimum,
                    tenferro_ops::std_tensor_op::StdTensorOp::Compare(dir) => {
                        Self::Compare(dir.clone())
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Select => Self::Select,
                    tenferro_ops::std_tensor_op::StdTensorOp::Clamp => Self::Clamp,
                    tenferro_ops::std_tensor_op::StdTensorOp::Exp => Self::Exp,
                    tenferro_ops::std_tensor_op::StdTensorOp::Log => Self::Log,
                    tenferro_ops::std_tensor_op::StdTensorOp::Sin => Self::Sin,
                    tenferro_ops::std_tensor_op::StdTensorOp::Cos => Self::Cos,
                    tenferro_ops::std_tensor_op::StdTensorOp::Tanh => Self::Tanh,
                    tenferro_ops::std_tensor_op::StdTensorOp::Sqrt => Self::Sqrt,
                    tenferro_ops::std_tensor_op::StdTensorOp::Rsqrt => Self::Rsqrt,
                    tenferro_ops::std_tensor_op::StdTensorOp::Pow => Self::Pow,
                    tenferro_ops::std_tensor_op::StdTensorOp::Expm1 => Self::Expm1,
                    tenferro_ops::std_tensor_op::StdTensorOp::Log1p => Self::Log1p,
                    tenferro_ops::std_tensor_op::StdTensorOp::Erf => Self::Erf,
                    tenferro_ops::std_tensor_op::StdTensorOp::Erfc => Self::Erfc,
                    tenferro_ops::std_tensor_op::StdTensorOp::Xlogy => Self::Xlogy,
                    tenferro_ops::std_tensor_op::StdTensorOp::Sigmoid => Self::Sigmoid,
                    tenferro_ops::std_tensor_op::StdTensorOp::Silu => Self::Silu,
                    tenferro_ops::std_tensor_op::StdTensorOp::Softplus => Self::Softplus,
                    tenferro_ops::std_tensor_op::StdTensorOp::Gelu => Self::Gelu,
                    tenferro_ops::std_tensor_op::StdTensorOp::GeluTanh => Self::GeluTanh,
                    tenferro_ops::std_tensor_op::StdTensorOp::Transpose { perm } => {
                        Self::Transpose { perm: perm.clone() }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Reshape { to_shape } => {
                        Self::Reshape {
                            shape: to_shape.clone(),
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::BroadcastInDim { shape, dims } => {
                        Self::BroadcastInDim {
                            shape: shape.clone(),
                            dims: dims.clone(),
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Convert { to, .. } => {
                        Self::Convert { to: *to }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Constant { dtype, bytes } => {
                        Self::Constant {
                            dtype: *dtype,
                            bytes: bytes.clone(),
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::RngSplit { algorithm, shape } => {
                        Self::RngSplit {
                            algorithm: *algorithm,
                            shape: shape.clone(),
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::RngFoldIn { algorithm } => {
                        Self::RngFoldIn {
                            algorithm: *algorithm,
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::RngUniform {
                        algorithm,
                        dtype,
                        shape,
                    } => Self::RngUniform {
                        algorithm: *algorithm,
                        dtype: *dtype,
                        shape: shape.clone(),
                    },
                    tenferro_ops::std_tensor_op::StdTensorOp::RngNormal {
                        algorithm,
                        dtype,
                        shape,
                    } => Self::RngNormal {
                        algorithm: *algorithm,
                        dtype: *dtype,
                        shape: shape.clone(),
                    },
                    tenferro_ops::std_tensor_op::StdTensorOp::RngInteger {
                        algorithm,
                        dtype,
                        shape,
                    } => Self::RngInteger {
                        algorithm: *algorithm,
                        dtype: *dtype,
                        shape: shape.clone(),
                    },
                    tenferro_ops::std_tensor_op::StdTensorOp::DotGeneral { config } => {
                        Self::DotGeneral(config.clone())
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::ReduceSum { axes } => {
                        Self::ReduceSum { axes: axes.clone() }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::ReduceSumSquares { axes } => {
                        Self::ReduceSumSquares { axes: axes.clone() }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::ReduceProd { axes } => {
                        Self::ReduceProd { axes: axes.clone() }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::ReduceMax { axes } => {
                        Self::ReduceMax { axes: axes.clone() }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::ReduceMin { axes } => {
                        Self::ReduceMin { axes: axes.clone() }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Softmax { axis, log, masked } => {
                        Self::Softmax {
                            axis: *axis,
                            log: *log,
                            masked: *masked,
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::SoftmaxVjp { axis, log, masked } => {
                        Self::SoftmaxVjp {
                            axis: *axis,
                            log: *log,
                            masked: *masked,
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::NormRow {
                        axis,
                        eps,
                        center,
                        weight,
                        bias,
                    } => Self::NormRow {
                        axis: *axis,
                        eps: *eps,
                        center: *center,
                        weight: *weight,
                        bias: *bias,
                    },
                    tenferro_ops::std_tensor_op::StdTensorOp::NormRowVjpInput {
                        axis,
                        center,
                        weight,
                    } => Self::NormRowVjpInput {
                        axis: *axis,
                        center: *center,
                        weight: *weight,
                    },
                    tenferro_ops::std_tensor_op::StdTensorOp::NormRowVjpParams {
                        axis,
                        center,
                        weight,
                        bias,
                    } => Self::NormRowVjpParams {
                        axis: *axis,
                        center: *center,
                        weight: *weight,
                        bias: *bias,
                    },
                    tenferro_ops::std_tensor_op::StdTensorOp::ExtractDiag { axis_a, axis_b } => {
                        Self::ExtractDiag {
                            axis_a: *axis_a,
                            axis_b: *axis_b,
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::EmbedDiag { axis_a, axis_b } => {
                        Self::EmbedDiag {
                            axis_a: *axis_a,
                            axis_b: *axis_b,
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Tril { k } => Self::Tril { k: *k },
                    tenferro_ops::std_tensor_op::StdTensorOp::Triu { k } => Self::Triu { k: *k },
                    tenferro_ops::std_tensor_op::StdTensorOp::Gather(config) => {
                        Self::Gather(config.clone())
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::GatherDynamicSliceSizes {
                        offset_dims,
                        collapsed_slice_dims,
                        start_index_map,
                        index_vector_dim,
                        slice_sizes,
                    } => Self::GatherDynamicSliceSizes {
                        offset_dims: offset_dims.clone(),
                        collapsed_slice_dims: collapsed_slice_dims.clone(),
                        start_index_map: start_index_map.clone(),
                        index_vector_dim: *index_vector_dim,
                        slice_sizes: slice_sizes.clone(),
                    },
                    tenferro_ops::std_tensor_op::StdTensorOp::Scatter(config) => {
                        Self::Scatter(config.clone())
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Slice(config) => {
                        Self::Slice(config.clone())
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::DynamicSlice { slice_sizes } => {
                        Self::DynamicSlice {
                            slice_sizes: slice_sizes.clone(),
                        }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::DynamicUpdateSlice => {
                        Self::DynamicUpdateSlice
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Pad(config) => {
                        Self::Pad(config.clone())
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Concatenate { axis, .. } => {
                        Self::Concatenate { axis: *axis }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Reverse { axes } => {
                        Self::Reverse { axes: axes.clone() }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::ShapeOf { axis } => {
                        Self::ShapeOf { axis: *axis }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::DynamicTruncate { axis } => {
                        Self::DynamicTruncate { axis: *axis }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::PadToMatch { axis } => {
                        Self::PadToMatch { axis: *axis }
                    }
                    tenferro_ops::std_tensor_op::StdTensorOp::Extension(op) => {
                        Self::Extension(op.clone())
                    }
                }
            }

            pub(crate) fn elementwise_fusion_op(&self) -> Option<ElementwiseFusionOp> {
                match self {
                    Self::Add => Some(ElementwiseFusionOp::Add),
                    Self::Subtract => Some(ElementwiseFusionOp::Subtract),
                    Self::Multiply => Some(ElementwiseFusionOp::Multiply),
                    Self::Negate => Some(ElementwiseFusionOp::Negate),
                    Self::Conj => Some(ElementwiseFusionOp::Conj),
                    Self::Divide => Some(ElementwiseFusionOp::Divide),
                    Self::Abs => Some(ElementwiseFusionOp::Abs),
                    Self::Maximum => Some(ElementwiseFusionOp::Maximum),
                    Self::Minimum => Some(ElementwiseFusionOp::Minimum),
                    Self::Clamp => Some(ElementwiseFusionOp::Clamp),
                    Self::Exp => Some(ElementwiseFusionOp::Exp),
                    Self::Log => Some(ElementwiseFusionOp::Log),
                    Self::Sin => Some(ElementwiseFusionOp::Sin),
                    Self::Cos => Some(ElementwiseFusionOp::Cos),
                    Self::Tanh => Some(ElementwiseFusionOp::Tanh),
                    Self::Sqrt => Some(ElementwiseFusionOp::Sqrt),
                    Self::Rsqrt => Some(ElementwiseFusionOp::Rsqrt),
                    Self::Pow => Some(ElementwiseFusionOp::Pow),
                    Self::Expm1 => Some(ElementwiseFusionOp::Expm1),
                    Self::Log1p => Some(ElementwiseFusionOp::Log1p),
                    Self::Erf => Some(ElementwiseFusionOp::Erf),
                    Self::Erfc => Some(ElementwiseFusionOp::Erfc),
                    Self::Xlogy => Some(ElementwiseFusionOp::Xlogy),
                    Self::Sigmoid => Some(ElementwiseFusionOp::Sigmoid),
                    Self::Silu => Some(ElementwiseFusionOp::Silu),
                    Self::Softplus => Some(ElementwiseFusionOp::Softplus),
                    Self::Gelu => Some(ElementwiseFusionOp::Gelu),
                    Self::GeluTanh => Some(ElementwiseFusionOp::GeluTanh),
                    _ => None,
                }
            }

            #[cfg(test)]
            pub(crate) fn input_arity_bounds(&self) -> Option<(u8, u8)> {
                self.primitive_kind().map(|kind| {
                    let descriptor = $crate::descriptor(kind);
                    (descriptor.min_inputs, descriptor.max_inputs)
                })
            }

            #[cfg(test)]
            pub(crate) fn sample_from_kind(kind: $crate::PrimitiveOpKind) -> Self {
                match kind {
                    $crate::PrimitiveOpKind::Transpose => Self::Transpose { perm: vec![0] },
                    $crate::PrimitiveOpKind::Reshape => Self::Reshape {
                        shape: vec![DimExpr::Const(1)],
                    },
                    $crate::PrimitiveOpKind::BroadcastInDim => Self::BroadcastInDim {
                        shape: vec![DimExpr::Const(1)],
                        dims: vec![0],
                    },
                    $crate::PrimitiveOpKind::Convert => Self::Convert { to: DType::F64 },
                    $crate::PrimitiveOpKind::Constant => Self::Constant {
                        dtype: DType::F64,
                        bytes: 0.0_f64.to_le_bytes().to_vec(),
                    },
                    $crate::PrimitiveOpKind::RngSplit => Self::RngSplit {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                        shape: vec![DimExpr::Const(1), DimExpr::Const(2)],
                    },
                    $crate::PrimitiveOpKind::RngFoldIn => Self::RngFoldIn {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                    },
                    $crate::PrimitiveOpKind::RngUniform => Self::RngUniform {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                        dtype: DType::F64,
                        shape: vec![DimExpr::Const(1)],
                    },
                    $crate::PrimitiveOpKind::RngNormal => Self::RngNormal {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                        dtype: DType::F64,
                        shape: vec![DimExpr::Const(1)],
                    },
                    $crate::PrimitiveOpKind::RngInteger => Self::RngInteger {
                        algorithm: $crate::RngAlgorithm::Philox4x32_10,
                        dtype: DType::I64,
                        shape: vec![DimExpr::Const(1)],
                    },
                    $crate::PrimitiveOpKind::DotGeneral => Self::DotGeneral(DotGeneralConfig {
                        lhs_contracting_dims: [0].as_slice().into(),
                        rhs_contracting_dims: [0].as_slice().into(),
                        lhs_batch_dims: [].as_slice().into(),
                        rhs_batch_dims: [].as_slice().into(),
                    }),
                    $crate::PrimitiveOpKind::ReduceSum => Self::ReduceSum { axes: vec![0] },
                    $crate::PrimitiveOpKind::ReduceSumSquares => {
                        Self::ReduceSumSquares { axes: vec![0] }
                    }
                    $crate::PrimitiveOpKind::ExtractDiag => Self::ExtractDiag {
                        axis_a: 0,
                        axis_b: 1,
                    },
                    $crate::PrimitiveOpKind::EmbedDiag => Self::EmbedDiag {
                        axis_a: 0,
                        axis_b: 1,
                    },
                    $crate::PrimitiveOpKind::Tril => Self::Tril { k: 0 },
                    $crate::PrimitiveOpKind::Triu => Self::Triu { k: 0 },
                    $crate::PrimitiveOpKind::Add => Self::Add,
                    $crate::PrimitiveOpKind::Sub => Self::Subtract,
                    $crate::PrimitiveOpKind::Mul => Self::Multiply,
                    $crate::PrimitiveOpKind::Neg => Self::Negate,
                    $crate::PrimitiveOpKind::Conj => Self::Conj,
                    $crate::PrimitiveOpKind::Div => Self::Divide,
                    $crate::PrimitiveOpKind::Rem => Self::Remainder,
                    $crate::PrimitiveOpKind::Abs => Self::Abs,
                    $crate::PrimitiveOpKind::Sign => Self::Sign,
                    $crate::PrimitiveOpKind::Maximum => Self::Maximum,
                    $crate::PrimitiveOpKind::Minimum => Self::Minimum,
                    $crate::PrimitiveOpKind::Compare => Self::Compare(CompareDir::Eq),
                    $crate::PrimitiveOpKind::Select => Self::Select,
                    $crate::PrimitiveOpKind::Clamp => Self::Clamp,
                    $crate::PrimitiveOpKind::Exp => Self::Exp,
                    $crate::PrimitiveOpKind::Log => Self::Log,
                    $crate::PrimitiveOpKind::Sin => Self::Sin,
                    $crate::PrimitiveOpKind::Cos => Self::Cos,
                    $crate::PrimitiveOpKind::Tanh => Self::Tanh,
                    $crate::PrimitiveOpKind::Sqrt => Self::Sqrt,
                    $crate::PrimitiveOpKind::Rsqrt => Self::Rsqrt,
                    $crate::PrimitiveOpKind::Pow => Self::Pow,
                    $crate::PrimitiveOpKind::Expm1 => Self::Expm1,
                    $crate::PrimitiveOpKind::Log1p => Self::Log1p,
                    $crate::PrimitiveOpKind::Erf => Self::Erf,
                    $crate::PrimitiveOpKind::Erfc => Self::Erfc,
                    $crate::PrimitiveOpKind::Xlogy => Self::Xlogy,
                    $crate::PrimitiveOpKind::Sigmoid => Self::Sigmoid,
                    $crate::PrimitiveOpKind::Silu => Self::Silu,
                    $crate::PrimitiveOpKind::Softplus => Self::Softplus,
                    $crate::PrimitiveOpKind::Gelu => Self::Gelu,
                    $crate::PrimitiveOpKind::GeluTanh => Self::GeluTanh,
                    $crate::PrimitiveOpKind::Gather => Self::Gather(GatherConfig {
                        offset_dims: vec![],
                        collapsed_slice_dims: vec![0],
                        start_index_map: vec![0],
                        index_vector_dim: 1,
                        slice_sizes: vec![1],
                    }),
                    $crate::PrimitiveOpKind::GatherDynamicSliceSizes => {
                        Self::GatherDynamicSliceSizes {
                            offset_dims: vec![],
                            collapsed_slice_dims: vec![0],
                            start_index_map: vec![0],
                            index_vector_dim: 1,
                            slice_sizes: vec![DimExpr::Const(1)],
                        }
                    }
                    $crate::PrimitiveOpKind::Scatter => Self::Scatter(ScatterConfig {
                        update_window_dims: vec![],
                        inserted_window_dims: vec![0],
                        scatter_dims_to_operand_dims: vec![0],
                        index_vector_dim: 1,
                    }),
                    $crate::PrimitiveOpKind::Slice => Self::Slice(SliceConfig {
                        starts: vec![0],
                        limits: vec![1],
                        strides: vec![1],
                    }),
                    $crate::PrimitiveOpKind::DynamicSlice => Self::DynamicSlice {
                        slice_sizes: vec![1],
                    },
                    $crate::PrimitiveOpKind::DynamicUpdateSlice => Self::DynamicUpdateSlice,
                    $crate::PrimitiveOpKind::Pad => Self::Pad(PadConfig {
                        edge_padding_low: vec![0],
                        edge_padding_high: vec![0],
                        interior_padding: vec![0],
                    }),
                    $crate::PrimitiveOpKind::Concatenate => Self::Concatenate { axis: 0 },
                    $crate::PrimitiveOpKind::Reverse => Self::Reverse { axes: vec![0] },
                    $crate::PrimitiveOpKind::ShapeOf => Self::ShapeOf { axis: 0 },
                    $crate::PrimitiveOpKind::DynamicTruncate => Self::DynamicTruncate { axis: 0 },
                    $crate::PrimitiveOpKind::PadToMatch => Self::PadToMatch { axis: 0 },
                    $crate::PrimitiveOpKind::ReduceProd => Self::ReduceProd { axes: vec![0] },
                    $crate::PrimitiveOpKind::ReduceMax => Self::ReduceMax { axes: vec![0] },
                    $crate::PrimitiveOpKind::ReduceMin => Self::ReduceMin { axes: vec![0] },
                    $crate::PrimitiveOpKind::Softmax => Self::Softmax {
                        axis: 0,
                        log: false,
                        masked: false,
                    },
                    $crate::PrimitiveOpKind::SoftmaxVjp => Self::SoftmaxVjp {
                        axis: 0,
                        log: false,
                        masked: false,
                    },
                    $crate::PrimitiveOpKind::NormRow => Self::NormRow {
                        axis: 0,
                        eps: 1e-5,
                        center: true,
                        weight: false,
                        bias: false,
                    },
                    $crate::PrimitiveOpKind::NormRowVjpInput => Self::NormRowVjpInput {
                        axis: 0,
                        center: true,
                        weight: false,
                    },
                    $crate::PrimitiveOpKind::NormRowVjpParams => Self::NormRowVjpParams {
                        axis: 0,
                        center: true,
                        weight: true,
                        bias: true,
                    },
                }
            }
        }
    };
}
