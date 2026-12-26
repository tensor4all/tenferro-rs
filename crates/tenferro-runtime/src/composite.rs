//! Composite operations shared by the traced, eager and concrete-session surfaces.
//!
//! `reduce_mean` and `take_along_axis` compose primitives through [`CompositeOps`]
//! on all three surfaces. The activation, softmax and normalization families use
//! semantic ops on eager and traced surfaces; their primitive formulations use
//! [`CompositePointwiseOps`] when executing as composites.
//!
//! This module is public only so `tenferro-ad` can implement [`CompositeOps`]
//! for its eager session; it is not a user-facing API.

use num_complex::{Complex32, Complex64};
use tenferro_ops::std_tensor_op::ConstantScalar;
use tenferro_tensor::backend::{NormRowForward, NormRowParamGrads, NormRowParams, NormRowStats};
use tenferro_tensor::{ActivationOp, CompareDir, DType, Error, GatherConfig, PadConfig, Tensor};

pub mod array_api;
pub(crate) mod session;

/// Which broadcast route a composite took (#2143 item 1).
///
/// Hidden observation surface for test and benchmark harnesses: it is how a
/// caller checks that the session softmax does not enter the materializing
/// `broadcast_in_dim_read` route. Recording is off by default.
#[doc(hidden)]
pub use session::BroadcastRoute;

/// Start or stop recording composite broadcast routes on every thread.
#[doc(hidden)]
pub fn set_broadcast_route_observation(enabled: bool) {
    session::set_broadcast_route_observation(enabled);
}

/// Take the composite broadcast routes recorded on this thread.
#[doc(hidden)]
pub fn take_broadcast_routes() -> Vec<BroadcastRoute> {
    session::take_broadcast_routes()
}

/// Elementwise unary primitives a composite may emit.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::composite::CompositeUnary;
/// assert_ne!(CompositeUnary::Exp, CompositeUnary::Log1p);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositeUnary {
    Neg,
    Exp,
    Log,
    Log1p,
    Tanh,
    Erf,
    Rsqrt,
}

/// Elementwise binary primitives a composite may emit (NumPy broadcasting).
///
/// # Examples
///
/// ```
/// use tenferro_runtime::composite::CompositeBinary;
/// assert_ne!(CompositeBinary::Add, CompositeBinary::Div);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositeBinary {
    Add,
    Sub,
    Mul,
    Div,
    /// NaN-propagating elementwise maximum.
    Maximum,
}

/// Reductions a composite may emit.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::composite::CompositeReduce;
/// assert_ne!(CompositeReduce::Sum, CompositeReduce::Max);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompositeReduce {
    Sum,
    Max,
    /// Sum of squares of a real tensor.
    SumSquares,
}

/// Additional primitives used by activation and row-operation composites.
#[doc(hidden)]
pub trait CompositePointwiseOps: CompositeOps {
    /// Apply an elementwise unary primitive.
    #[doc(hidden)]
    fn unary(
        &mut self,
        op: CompositeUnary,
        value: &Self::Value,
    ) -> Result<Self::Value, Self::Error>;

    /// Compare with broadcasting, producing `Bool`.
    #[doc(hidden)]
    fn compare(
        &mut self,
        lhs: &Self::Value,
        rhs: &Self::Value,
        dir: CompareDir,
    ) -> Result<Self::Value, Self::Error>;

    /// Select `on_true` where `condition` holds, else `on_false`, with broadcasting.
    #[doc(hidden)]
    fn select(
        &mut self,
        condition: &Self::Value,
        on_true: &Self::Value,
        on_false: &Self::Value,
    ) -> Result<Self::Value, Self::Error>;
}

/// The primitive vocabulary a public surface provides to the shared composites.
///
/// Its methods are hidden like this module: they are the per-surface wiring,
/// exercised through the composite functions' examples.
///
/// Binary operations follow the surface's NumPy-style broadcasting;
/// reductions take explicit, validated axes.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::composite::CompositeOps;
///
/// fn uses_composites<O: CompositeOps>(_ops: &mut O) {}
/// ```
pub trait CompositeOps {
    /// Tensor handle of the surface.
    type Value;
    /// Error type of the surface.
    type Error: From<Error>;

    /// Dtype of `value`.
    #[doc(hidden)]
    fn dtype(&self, value: &Self::Value) -> DType;

    /// Concrete shape of `value`.
    ///
    /// # Errors
    ///
    /// Returns a `ValidationError::InvalidArgument` when the shape is symbolic.
    #[doc(hidden)]
    fn shape(&self, value: &Self::Value) -> Result<Vec<usize>, Self::Error>;

    /// A rank-0 constant of a float or complex `dtype` (non-finite values allowed).
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedDType`] for a dtype without a real embedding,
    /// or the surface's constant-registration or upload error.
    #[doc(hidden)]
    fn scalar(&mut self, dtype: DType, value: f64) -> Result<Self::Value, Self::Error>;

    /// Apply an elementwise binary primitive with broadcasting.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::ShapeMismatch` for incompatible shapes,
    /// [`Error::UnsupportedDType`] for an unsupported dtype, or
    /// [`Error::BackendSource`] for a backend failure.
    #[doc(hidden)]
    fn binary(
        &mut self,
        op: CompositeBinary,
        lhs: &Self::Value,
        rhs: &Self::Value,
    ) -> Result<Self::Value, Self::Error>;

    /// Reduce over validated, non-empty `axes`.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::AxisOutOfBounds` for an invalid axis,
    /// [`Error::UnsupportedDType`] for an unsupported dtype, or
    /// [`Error::BackendSource`] for a backend failure.
    #[doc(hidden)]
    fn reduce(
        &mut self,
        op: CompositeReduce,
        value: &Self::Value,
        axes: &[usize],
    ) -> Result<Self::Value, Self::Error>;

    /// StableHLO `broadcast_in_dim`.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::ShapeMismatch` for incompatible shapes or
    /// [`Error::BackendSource`] for a backend failure.
    #[doc(hidden)]
    fn broadcast_in_dim(
        &mut self,
        value: &Self::Value,
        shape: &[usize],
        dims: &[usize],
    ) -> Result<Self::Value, Self::Error>;

    /// Broadcast `value` into `shape`, consuming `value`.
    ///
    /// A surface whose value owns its tensor and can carry a metadata-only view
    /// layout overrides this to return a view; the default materializes through
    /// [`Self::broadcast_in_dim`]. Callers that still need `value` afterwards, or
    /// that only hold a borrow of it, keep using `broadcast_in_dim`.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::ShapeMismatch` for incompatible shapes or
    /// [`Error::BackendSource`] for a backend failure.
    #[doc(hidden)]
    fn broadcast_in_dim_owned(
        &mut self,
        value: Self::Value,
        shape: &[usize],
        dims: &[usize],
    ) -> Result<Self::Value, Self::Error> {
        self.broadcast_in_dim(&value, shape, dims)
    }

    /// Broadcast `value` into `shape` for operands that are only read.
    ///
    /// A surface that can view the caller's borrowed storage overrides this to
    /// return that view; the default materializes through
    /// [`Self::broadcast_in_dim`].
    ///
    /// # Errors
    ///
    /// As [`Self::broadcast_in_dim`].
    #[doc(hidden)]
    fn broadcast_in_dim_borrowed(
        &mut self,
        value: &Self::Value,
        shape: &[usize],
        dims: &[usize],
    ) -> Result<Self::Value, Self::Error> {
        self.broadcast_in_dim(value, shape, dims)
    }

    /// Reshape to a shape with the same element count.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::ShapeMismatch` for incompatible shapes or
    /// [`Error::BackendSource`] for a backend failure.
    #[doc(hidden)]
    fn reshape(&mut self, value: &Self::Value, shape: &[usize])
        -> Result<Self::Value, Self::Error>;

    /// Concatenate along `axis`.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::ShapeMismatch` for incompatible shapes,
    /// [`Error::UnsupportedDType`] for an unsupported dtype, or
    /// [`Error::BackendSource`] for a backend failure.
    #[doc(hidden)]
    fn concatenate(
        &mut self,
        values: &[&Self::Value],
        axis: usize,
    ) -> Result<Self::Value, Self::Error>;

    /// Zero-pad with `low` / `high` elements per axis (no interior padding).
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::InvalidArgument` for an invalid configuration
    /// or [`Error::BackendSource`] for a backend failure.
    #[doc(hidden)]
    fn pad(
        &mut self,
        value: &Self::Value,
        low: &[usize],
        high: &[usize],
    ) -> Result<Self::Value, Self::Error>;

    /// StableHLO `gather`.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::InvalidArgument` for an invalid configuration
    /// or index, or [`Error::BackendSource`] for a backend failure.
    #[doc(hidden)]
    fn gather(
        &mut self,
        operand: &Self::Value,
        indices: &Self::Value,
        config: GatherConfig,
    ) -> Result<Self::Value, Self::Error>;
}

/// The [`PadConfig`] for zero edge padding of `low` / `high` elements per axis.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::composite::zero_pad_config;
/// let config = zero_pad_config(&[1], &[2]);
/// assert_eq!(config.edge_padding_low, vec![1]);
/// assert_eq!(config.interior_padding, vec![0]);
/// ```
#[must_use]
pub fn zero_pad_config(low: &[usize], high: &[usize]) -> PadConfig {
    // INVARIANT: composites pad by at most the index-tuple length (rank + 1).
    let edges = |values: &[usize]| values.iter().map(|&v| v as i64).collect();
    PadConfig {
        edge_padding_low: edges(low),
        edge_padding_high: edges(high),
        interior_padding: vec![0; low.len()],
    }
}

/// Little-endian bytes of the scalar `value` in `dtype`, converted as by
/// [`Tensor::full`].
///
/// # Examples
///
/// ```
/// use tenferro_runtime::composite::scalar_bytes;
/// use tenferro_tensor::DType;
/// assert_eq!(scalar_bytes(DType::F64, 1.5)?, 1.5_f64.to_le_bytes().to_vec());
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::Validation`] with
/// [`tenferro_tensor::ValidationError::InvalidArgument`] when `value` is
/// not representable in `dtype` or `dtype` is an externally defined scalar.
pub fn scalar_bytes(dtype: DType, value: f64) -> Result<Vec<u8>, Error> {
    fn bytes<T: ConstantScalar>(scalar: &Tensor) -> Result<Vec<u8>, Error> {
        // INVARIANT: `scalar` is rank 0, built by `Tensor::full` below, so it holds one element.
        Ok(scalar.as_slice::<T>()?[0].constant_bytes())
    }
    let scalar = Tensor::full(dtype, [0_usize; 0], value)?;
    match dtype {
        DType::F32 => bytes::<f32>(&scalar),
        DType::F64 => bytes::<f64>(&scalar),
        DType::I32 => bytes::<i32>(&scalar),
        DType::I64 => bytes::<i64>(&scalar),
        DType::Bool => bytes::<bool>(&scalar),
        DType::C32 => bytes::<Complex32>(&scalar),
        DType::C64 => bytes::<Complex64>(&scalar),
        // INVARIANT: `Tensor::full` above returns an error for every external dtype.
        DType::External(_) => unreachable!("Tensor::full rejects external dtypes"),
    }
}

/// Check that an activation's input is a real `F32`/`F64` tensor: the one dtype
/// rule of the five activation ops on the direct and traced surfaces (the eager
/// session states the same rule with the same typed error).
pub(crate) fn require_activation_dtype(op: ActivationOp, dtype: DType) -> Result<(), Error> {
    require_real_float(op.label(), dtype)
}

pub(crate) fn require_real_float(op: &'static str, dtype: DType) -> Result<(), Error> {
    if matches!(dtype, DType::F32 | DType::F64) {
        Ok(())
    } else {
        Err(Error::unsupported_dtype(
            op,
            dtype,
            format!("{op} is defined for real F32/F64 tensors"),
        ))
    }
}

fn validate_axis(op: &'static str, axis: usize, rank: usize) -> Result<(), Error> {
    if axis < rank {
        Ok(())
    } else {
        Err(Error::axis_out_of_bounds(op, axis, rank))
    }
}

fn validate_axes(op: &'static str, axes: &[usize], rank: usize) -> Result<(), Error> {
    for (position, &axis) in axes.iter().enumerate() {
        validate_axis(op, axis, rank)?;
        if axes[..position].contains(&axis) {
            return Err(Error::duplicate_axis(op, axis, "axes"));
        }
    }
    Ok(())
}

fn other_axes(rank: usize, axis: usize) -> Vec<usize> {
    (0..rank).filter(|&dim| dim != axis).collect()
}

fn reduced_shape(shape: &[usize], axes: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .enumerate()
        .filter(|(dim, _)| !axes.contains(dim))
        .map(|(_, &extent)| extent)
        .collect()
}

/// The constant `value` of `dtype` broadcast to `shape`: one constant and one
/// `broadcast_in_dim`, so the operands of the following binary ops already
/// match and no per-op reshape/broadcast is emitted.
fn splat<O: CompositeOps>(
    ops: &mut O,
    dtype: DType,
    value: f64,
    shape: &[usize],
) -> Result<O::Value, O::Error> {
    let scalar = ops.scalar(dtype, value)?;
    if shape.is_empty() {
        return Ok(scalar);
    }
    ops.broadcast_in_dim_owned(scalar, shape, &[])
}

/// `value * factor` with the factor splatted to `shape` (the value's shape).
///
/// The surfaces' `scale_real` multiplies by an unbroadcast rank-0 constant,
/// which the traced and eager CUDA paths do not accept; a splatted factor is
/// one constant and one broadcast on every surface.
fn scale_by<O: CompositeOps>(
    ops: &mut O,
    value: &O::Value,
    factor: f64,
    shape: &[usize],
) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(value);
    let factor = splat(ops, dtype, factor, shape)?;
    ops.binary(CompositeBinary::Mul, value, &factor)
}

/// `(x > 0, m)` with `m = -|x|` written as `select(x > 0, -x, x)`.
///
/// Unlike `-abs(x)`, the derivative of `m` at `x = 0` is `1` (the `x <= 0`
/// branch), which gives `softplus'(0) = sigmoid(0) = 1/2` and
/// `sigmoid'(0) = 1/4` through AD. `exp(m)` never overflows. `x > 0` is
/// computed as `x > -x` (equal for every value, `NaN` and `+-0` included), so
/// no zero constant is materialized.
fn positive_and_neg_abs<O: CompositePointwiseOps>(
    ops: &mut O,
    x: &O::Value,
) -> Result<(O::Value, O::Value), O::Error> {
    let negated = ops.unary(CompositeUnary::Neg, x)?;
    let positive = ops.compare(x, &negated, CompareDir::Gt)?;
    let neg_abs = ops.select(&positive, &negated, x)?;
    Ok((positive, neg_abs))
}

/// Logistic sigmoid `1 / (1 + exp(-x))` in an overflow-free form.
///
/// With `e = exp(-|x|)`, the result is `1 / (1 + e)` for `x > 0` and
/// `e / (1 + e)` otherwise, so every intermediate (and every derivative) is
/// finite for finite and infinite `x`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TraceContext, TracedTensor};
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![1], vec![0.0_f64])?;
/// let _y = x.sigmoid()?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`, or
/// the surface's primitive errors.
pub fn sigmoid<O: CompositePointwiseOps>(ops: &mut O, x: &O::Value) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    require_real_float("sigmoid", dtype)?;
    let shape = ops.shape(x)?;
    let (positive, neg_abs) = positive_and_neg_abs(ops, x)?;
    let e = ops.unary(CompositeUnary::Exp, &neg_abs)?;
    drop(neg_abs);
    let one = splat(ops, dtype, 1.0, &shape)?;
    let numerator = ops.select(&positive, &one, &e)?;
    drop(positive);
    let denominator = ops.binary(CompositeBinary::Add, &one, &e)?;
    drop((one, e));
    ops.binary(CompositeBinary::Div, &numerator, &denominator)
}

/// SiLU / swish `x * sigmoid(x)`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![1], vec![1.0_f64])?;
/// let _y = x.silu()?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`, or
/// the surface's primitive errors.
pub fn silu<O: CompositePointwiseOps>(ops: &mut O, x: &O::Value) -> Result<O::Value, O::Error> {
    let gate = sigmoid(ops, x)?;
    ops.binary(CompositeBinary::Mul, x, &gate)
}

/// Softplus `log(1 + exp(x))` in the stable form `max(x, 0) + log1p(exp(-|x|))`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![1], vec![0.0_f64])?;
/// let _y = x.softplus()?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`, or
/// the surface's primitive errors.
pub fn softplus<O: CompositePointwiseOps>(ops: &mut O, x: &O::Value) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    require_real_float("softplus", dtype)?;
    let (positive, neg_abs) = positive_and_neg_abs(ops, x)?;
    let e = ops.unary(CompositeUnary::Exp, &neg_abs)?;
    drop(neg_abs);
    let tail = ops.unary(CompositeUnary::Log1p, &e)?;
    drop(e);
    // `x + tail` for x > 0, `tail` otherwise: `max(x, 0) + tail` without a
    // zero constant.
    let shifted = ops.binary(CompositeBinary::Add, x, &tail)?;
    ops.select(&positive, &shifted, &tail)
}

/// Exact GELU `x/2 * (1 + erf(x / sqrt(2)))`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![1], vec![1.0_f64])?;
/// let _y = x.gelu()?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`, or
/// the surface's primitive errors.
pub fn gelu<O: CompositePointwiseOps>(ops: &mut O, x: &O::Value) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    require_real_float("gelu", dtype)?;
    let shape = ops.shape(x)?;
    let scaled = scale_by(ops, x, std::f64::consts::FRAC_1_SQRT_2, &shape)?;
    let erf = ops.unary(CompositeUnary::Erf, &scaled)?;
    drop(scaled);
    let one = splat(ops, dtype, 1.0, &shape)?;
    let gate = ops.binary(CompositeBinary::Add, &one, &erf)?;
    drop((one, erf));
    let gated = ops.binary(CompositeBinary::Mul, x, &gate)?;
    drop(gate);
    scale_by(ops, &gated, 0.5, &shape)
}

/// `sqrt(2 / pi)`, the GELU tanh-approximation scale.
const SQRT_2_OVER_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
/// Cubic coefficient of the GELU tanh approximation.
const GELU_TANH_CUBIC: f64 = 0.044_715;

/// GELU tanh approximation `x/2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![1], vec![1.0_f64])?;
/// let _y = x.gelu_tanh()?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`, or
/// the surface's primitive errors.
pub fn gelu_tanh<O: CompositePointwiseOps>(
    ops: &mut O,
    x: &O::Value,
) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    require_real_float("gelu_tanh", dtype)?;
    let shape = ops.shape(x)?;
    let square = ops.binary(CompositeBinary::Mul, x, x)?;
    let cube = ops.binary(CompositeBinary::Mul, &square, x)?;
    drop(square);
    let cube_term = scale_by(ops, &cube, GELU_TANH_CUBIC, &shape)?;
    drop(cube);
    let polynomial = ops.binary(CompositeBinary::Add, x, &cube_term)?;
    drop(cube_term);
    let inner = scale_by(ops, &polynomial, SQRT_2_OVER_PI, &shape)?;
    drop(polynomial);
    let tanh = ops.unary(CompositeUnary::Tanh, &inner)?;
    drop(inner);
    let one = splat(ops, dtype, 1.0, &shape)?;
    let gate = ops.binary(CompositeBinary::Add, &one, &tanh)?;
    drop((one, tanh));
    let gated = ops.binary(CompositeBinary::Mul, x, &gate)?;
    drop(gate);
    scale_by(ops, &gated, 0.5, &shape)
}

/// The dtypes `reduce_mean` is defined for.
pub(crate) fn require_mean_dtype(dtype: DType) -> Result<(), Error> {
    if matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
        return Ok(());
    }
    Err(Error::unsupported_dtype(
        "reduce_mean",
        dtype,
        "reduce_mean is defined for float and complex tensors",
    ))
}

/// Arithmetic mean over `axes` (`None` = every axis), dividing the sum by the count.
///
/// A mean over zero elements is `NaN` (0/0), like NumPy and PyTorch; an empty
/// axis list is the identity.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 3.0])?;
/// let _y = x.reduce_mean(None)?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] for integer or `Bool` input,
/// `AxisOutOfBounds` / `DuplicateAxis` validation errors for invalid axes, or
/// the surface's primitive errors.
pub fn reduce_mean<O: CompositeOps>(
    ops: &mut O,
    x: &O::Value,
    axes: Option<&[usize]>,
) -> Result<O::Value, O::Error> {
    require_mean_dtype(ops.dtype(x))?;
    let shape = ops.shape(x)?;
    let axes: Vec<usize> = axes.map_or_else(|| (0..shape.len()).collect(), <[usize]>::to_vec);
    validate_axes("reduce_mean", &axes, shape.len())?;
    mean_over(ops, x, &shape, &axes)
}

/// Mean over validated `axes` of a float or complex `x` with concrete `shape`.
fn mean_over<O: CompositeOps>(
    ops: &mut O,
    x: &O::Value,
    shape: &[usize],
    axes: &[usize],
) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    let count: usize = axes.iter().map(|&axis| shape[axis]).product();
    if count == 0 {
        // Reductions reject zero-length axes; the mean of nothing is 0/0.
        let nan = ops.scalar(dtype, f64::NAN)?;
        return ops.broadcast_in_dim_owned(nan, &reduced_shape(shape, axes), &[]);
    }
    if axes.is_empty() {
        let count = ops.scalar(dtype, 1.0)?;
        return ops.binary(CompositeBinary::Div, x, &count);
    }
    let sum = ops.reduce(CompositeReduce::Sum, x, axes)?;
    let count = splat(ops, dtype, count as f64, &reduced_shape(shape, axes))?;
    ops.binary(CompositeBinary::Div, &sum, &count)
}

/// An empty result shaped like `x` (`x` has a zero extent).
fn empty_like<O: CompositePointwiseOps>(ops: &mut O, x: &O::Value) -> Result<O::Value, O::Error> {
    ops.unary(CompositeUnary::Neg, x)
}

pub(crate) fn validate_mask(
    op: &'static str,
    mask_dtype: DType,
    mask: &[usize],
    x: &[usize],
) -> Result<(), Error> {
    if mask_dtype != DType::Bool {
        return Err(Error::dtype_mismatch(op, DType::Bool, mask_dtype));
    }
    let broadcastable = mask.len() <= x.len()
        && mask
            .iter()
            .rev()
            .zip(x.iter().rev())
            .all(|(&m, &extent)| m == extent || m == 1);
    if broadcastable {
        Ok(())
    } else {
        Err(Error::shape_mismatch(op, x.to_vec(), mask.to_vec()))
    }
}

/// Max-subtracted softmax or log-softmax along `axis`, optionally masked.
///
/// Policy (shared by every surface and backend):
/// - masked-out entries (`mask == false`) are treated as `-inf`: softmax 0,
///   log-softmax `-inf`, and their gradient is exactly zero, even when the
///   masked value itself is `NaN` or infinite;
/// - the masked output is re-masked (D2e(a)): a masked entry is always
///   `0` / `-inf` and its cotangent `dy` is ignored, so the backward pass sums
///   `dy` over kept entries only and a non-finite masked `dy` contributes
///   nothing;
/// - a slice whose entries are all masked out (or all `-inf`) yields softmax
///   `0` and log-softmax `-inf` with a finite gradient instead of the `NaN`
///   of the naive `-inf - (-inf)`; in the masked form that gradient is zero;
/// - a participating `NaN` or `+inf` makes the whole slice `NaN`;
/// - a zero-length `axis` returns an empty result.
fn softmax_impl<O: CompositePointwiseOps>(
    ops: &mut O,
    op: &'static str,
    x: &O::Value,
    mask: Option<&O::Value>,
    axis: usize,
    log: bool,
) -> Result<O::Value, O::Error> {
    let dtype = ops.dtype(x);
    require_real_float(op, dtype)?;
    let shape = ops.shape(x)?;
    validate_axis(op, axis, shape.len())?;
    if let Some(mask) = mask {
        let mask_shape = ops.shape(mask)?;
        validate_mask(op, ops.dtype(mask), &mask_shape, &shape)?;
    }
    if shape[axis] == 0 {
        return empty_like(ops, x);
    }
    let full_mask = broadcast_mask(ops, mask, &shape)?;
    let mask = full_mask.as_ref().or(mask);
    let masked = match mask {
        Some(mask) => {
            let neg_inf = splat(ops, dtype, f64::NEG_INFINITY, &shape)?;
            Some(ops.select(mask, x, &neg_inf)?)
        }
        None => None,
    };
    let x = masked.as_ref().unwrap_or(x);
    let keep = other_axes(shape.len(), axis);
    let reduced = reduced_shape(&shape, &[axis]);
    let (lowest, smallest_positive) = match dtype {
        DType::F32 => (f64::from(f32::MIN), f64::from(f32::MIN_POSITIVE)),
        _ => (f64::MIN, f64::MIN_POSITIVE),
    };

    let max = ops.reduce(CompositeReduce::Max, x, &[axis])?;
    // An all-masked slice has max -inf; clamping it to the lowest finite value
    // keeps `x - max` at -inf there instead of NaN, while a NaN max still
    // propagates (NaN-propagating maximum) and every other max is unchanged.
    let floor = splat(ops, dtype, lowest, &reduced)?;
    let safe_max = ops.binary(CompositeBinary::Maximum, &max, &floor)?;
    drop((max, floor));
    let safe_max = ops.broadcast_in_dim_owned(safe_max, &shape, &keep)?;
    let shifted = ops.binary(CompositeBinary::Sub, x, &safe_max)?;
    drop((safe_max, masked));
    let exp = ops.unary(CompositeUnary::Exp, &shifted)?;
    let sum = ops.reduce(CompositeReduce::Sum, &exp, &[axis])?;
    // Any participating slice sums to at least 1, an all-masked slice to 0;
    // clamping to the smallest positive normal keeps the value 0 / -inf and
    // the backward pass finite (the clamp, not `sum`, receives the gradient).
    let tiny = splat(ops, dtype, smallest_positive, &reduced)?;
    let safe_sum = ops.binary(CompositeBinary::Maximum, &sum, &tiny)?;
    drop((sum, tiny));
    let out = if log {
        drop(exp);
        let log_sum = ops.unary(CompositeUnary::Log, &safe_sum)?;
        let log_sum = ops.broadcast_in_dim_owned(log_sum, &shape, &keep)?;
        ops.binary(CompositeBinary::Sub, &shifted, &log_sum)?
    } else {
        drop(shifted);
        let safe_sum = ops.broadcast_in_dim_owned(safe_sum, &shape, &keep)?;
        ops.binary(CompositeBinary::Div, &exp, &safe_sum)?
    };
    match mask {
        // D2e(a): re-mask the output. A masked entry is written by the select
        // (`0` / `-inf`, also in a slice made `NaN` by a participating `NaN`),
        // so the select's VJP drops the cotangent there: AD sums `dy` over
        // kept entries only and a non-finite masked `dy` cannot poison the
        // slice, matching the `SoftmaxRow` family VJP.
        Some(mask) => {
            let fill = if log { f64::NEG_INFINITY } else { 0.0 };
            let fill = splat(ops, dtype, fill, &shape)?;
            ops.select(mask, &out, &fill)
        }
        None => Ok(out),
    }
}

/// Softmax along `axis` (max-subtracted).
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
/// let _y = x.softmax(0)?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`,
/// `AxisOutOfBounds` for an invalid axis, or the surface's primitive errors
/// (including a symbolic-shape error on the traced surface).
pub fn softmax<O: CompositePointwiseOps>(
    ops: &mut O,
    x: &O::Value,
    axis: usize,
) -> Result<O::Value, O::Error> {
    softmax_impl(ops, "softmax", x, None, axis, false)
}

/// Log-softmax along `axis` (max-subtracted).
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
/// let _y = x.log_softmax(0)?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`,
/// `AxisOutOfBounds` for an invalid axis, or the surface's primitive errors.
pub fn log_softmax<O: CompositePointwiseOps>(
    ops: &mut O,
    x: &O::Value,
    axis: usize,
) -> Result<O::Value, O::Error> {
    softmax_impl(ops, "log_softmax", x, None, axis, true)
}

/// Softmax along `axis` over the entries where the `Bool` `mask` is true.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
/// let mask = trace.from_vec_col_major(vec![2], vec![true, false])?;
/// let _y = x.masked_softmax(&mask, 0)?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`,
/// `DTypeMismatch` for a non-`Bool` mask, `ShapeMismatch` when the mask does
/// not broadcast to the input shape, `AxisOutOfBounds` for an invalid axis,
/// or the surface's primitive errors.
pub fn masked_softmax<O: CompositePointwiseOps>(
    ops: &mut O,
    x: &O::Value,
    mask: &O::Value,
    axis: usize,
) -> Result<O::Value, O::Error> {
    softmax_impl(ops, "masked_softmax", x, Some(mask), axis, false)
}

/// Log-softmax along `axis` over the entries where the `Bool` `mask` is true.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
/// let mask = trace.from_vec_col_major(vec![2], vec![true, false])?;
/// let _y = x.masked_log_softmax(&mask, 0)?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`,
/// `DTypeMismatch` for a non-`Bool` mask, `ShapeMismatch` when the mask does
/// not broadcast to the input shape, `AxisOutOfBounds` for an invalid axis,
/// or the surface's primitive errors.
pub fn masked_log_softmax<O: CompositePointwiseOps>(
    ops: &mut O,
    x: &O::Value,
    mask: &O::Value,
    axis: usize,
) -> Result<O::Value, O::Error> {
    softmax_impl(ops, "masked_log_softmax", x, Some(mask), axis, true)
}

/// The (masked) softmax or log-softmax semantic op over one backend session:
/// the backend's `SoftmaxRow` kernel, or this module's composite reference on a
/// backend without one.
///
/// The direct API, eager execution and traced execution all call this function,
/// so they reach the same implementation.
///
/// # Errors
///
/// Returns the validation errors of [`masked_softmax`], or a backend error.
#[doc(hidden)]
pub fn softmax_row_read(
    engine: &mut dyn tenferro_tensor::Engine,
    input: tenferro_tensor::TensorRead<'_>,
    mask: Option<tenferro_tensor::TensorRead<'_>>,
    axis: usize,
    log: bool,
) -> tenferro_tensor::Result<tenferro_tensor::Tensor> {
    if let Some(output) = engine.softmax_row_read(input.clone(), mask.clone(), axis, log)? {
        return Ok(output);
    }
    let op = match (log, mask.is_some()) {
        (false, false) => "softmax",
        (true, false) => "log_softmax",
        (false, true) => "masked_softmax",
        (true, true) => "masked_log_softmax",
    };
    session::run_session_composite(engine, |ops| {
        let input = session::SessionValue::borrowed(input.clone());
        let mask = mask.clone().map(session::SessionValue::borrowed);
        softmax_impl(ops, op, &input, mask.as_ref(), axis, log)
    })
}

/// VJP of [`softmax_row_read`] from the forward `output` and its `cotangent`:
/// the backend's `SoftmaxRow` VJP kernel, or [`softmax_vjp`] on a backend
/// without one.
///
/// # Errors
///
/// Returns a validation error for mismatched operands, or a backend error.
#[doc(hidden)]
pub fn softmax_row_vjp_read(
    engine: &mut dyn tenferro_tensor::Engine,
    output: tenferro_tensor::TensorRead<'_>,
    cotangent: tenferro_tensor::TensorRead<'_>,
    mask: Option<tenferro_tensor::TensorRead<'_>>,
    axis: usize,
    log: bool,
) -> tenferro_tensor::Result<tenferro_tensor::Tensor> {
    if let Some(gradient) =
        engine.softmax_row_vjp_read(output.clone(), cotangent.clone(), mask.clone(), axis, log)?
    {
        return Ok(gradient);
    }
    session::run_session_composite(engine, |ops| {
        let output = session::SessionValue::borrowed(output.clone());
        let cotangent = session::SessionValue::borrowed(cotangent.clone());
        let mask = mask.clone().map(session::SessionValue::borrowed);
        softmax_vjp(ops, &output, &cotangent, mask.as_ref(), axis, log)
    })
}

/// Closed-form softmax VJP: `y * (dy - sum(y * dy))`, or
/// `dy - exp(y) * sum(dy)` for log-softmax.
///
/// With a mask, `dy` is read as `0` at masked entries and the gradient there is
/// written as `0` by a select, so a non-finite masked `dy` contributes nothing.
fn softmax_vjp<O: CompositePointwiseOps>(
    ops: &mut O,
    output: &O::Value,
    cotangent: &O::Value,
    mask: Option<&O::Value>,
    axis: usize,
    log: bool,
) -> Result<O::Value, O::Error> {
    const OP: &str = "softmax_vjp";
    let dtype = ops.dtype(output);
    require_real_float(OP, dtype)?;
    if ops.dtype(cotangent) != dtype {
        return Err(Error::dtype_mismatch(OP, dtype, ops.dtype(cotangent)).into());
    }
    let shape = ops.shape(output)?;
    let cotangent_shape = ops.shape(cotangent)?;
    if cotangent_shape != shape {
        return Err(Error::shape_mismatch(OP, shape, cotangent_shape).into());
    }
    validate_axis(OP, axis, shape.len())?;
    if let Some(mask) = mask {
        let mask_shape = ops.shape(mask)?;
        validate_mask(OP, ops.dtype(mask), &mask_shape, &shape)?;
    }
    if shape[axis] == 0 {
        return empty_like(ops, output);
    }
    let full_mask = broadcast_mask(ops, mask, &shape)?;
    let mask = full_mask.as_ref().or(mask);
    let zero = splat(ops, dtype, 0.0, &shape)?;
    let kept = match mask {
        Some(mask) => Some(ops.select(mask, cotangent, &zero)?),
        None => None,
    };
    let cotangent = kept.as_ref().unwrap_or(cotangent);
    let keep = other_axes(shape.len(), axis);
    let gradient = if log {
        let total = ops.reduce(CompositeReduce::Sum, cotangent, &[axis])?;
        let total = ops.broadcast_in_dim_owned(total, &shape, &keep)?;
        let probability = ops.unary(CompositeUnary::Exp, output)?;
        let scaled = ops.binary(CompositeBinary::Mul, &probability, &total)?;
        ops.binary(CompositeBinary::Sub, cotangent, &scaled)?
    } else {
        let product = ops.binary(CompositeBinary::Mul, output, cotangent)?;
        let dot = ops.reduce(CompositeReduce::Sum, &product, &[axis])?;
        let dot = ops.broadcast_in_dim_owned(dot, &shape, &keep)?;
        let centered = ops.binary(CompositeBinary::Sub, cotangent, &dot)?;
        ops.binary(CompositeBinary::Mul, output, &centered)?
    };
    match mask {
        Some(mask) => ops.select(mask, &gradient, &zero),
        None => Ok(gradient),
    }
}

/// `mask` broadcast to `shape`, or `None` when it already has that shape.
///
/// Broadcasts explicitly, right-aligned and without a reshape: the implicit
/// broadcast of `select` reshapes away the unit dimensions first, which is
/// several times slower on the eager CPU path for a large `Bool` mask.
fn broadcast_mask<O: CompositeOps>(
    ops: &mut O,
    mask: Option<&O::Value>,
    shape: &[usize],
) -> Result<Option<O::Value>, O::Error> {
    let Some(mask) = mask else {
        return Ok(None);
    };
    let mask_shape = ops.shape(mask)?;
    if mask_shape == shape {
        return Ok(None);
    }
    let dims: Vec<usize> = (shape.len() - mask_shape.len()..shape.len()).collect();
    Ok(Some(ops.broadcast_in_dim(mask, shape, &dims)?))
}

fn validate_eps(op: &'static str, eps: f64) -> Result<(), Error> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(Error::invalid_argument(
            op,
            "eps",
            format!("eps must be finite and non-negative, got {eps}"),
        ))
    }
}

fn validate_affine<O: CompositeOps>(
    ops: &O,
    op: &'static str,
    dtype: DType,
    extent: usize,
    param: Option<&O::Value>,
) -> Result<(), O::Error> {
    if let Some(param) = param {
        let param_dtype = ops.dtype(param);
        if param_dtype != dtype {
            return Err(Error::dtype_mismatch(op, dtype, param_dtype).into());
        }
        let param_shape = ops.shape(param)?;
        if param_shape != [extent] {
            return Err(Error::shape_mismatch(op, vec![extent], param_shape).into());
        }
    }
    Ok(())
}

/// Shared tail of the normalizations: `normalized * weight + bias` along `axis`.
fn apply_affine<O: CompositeOps>(
    ops: &mut O,
    normalized: O::Value,
    shape: &[usize],
    axis: usize,
    weight: Option<&O::Value>,
    bias: Option<&O::Value>,
) -> Result<O::Value, O::Error> {
    let mut out = normalized;
    if let Some(weight) = weight {
        let weight = ops.broadcast_in_dim_borrowed(weight, shape, &[axis])?;
        out = ops.binary(CompositeBinary::Mul, &out, &weight)?;
    }
    if let Some(bias) = bias {
        let bias = ops.broadcast_in_dim_borrowed(bias, shape, &[axis])?;
        out = ops.binary(CompositeBinary::Add, &out, &bias)?;
    }
    Ok(out)
}

/// Shared validation of `layer_norm` / `rms_norm`; returns the concrete shape.
pub(crate) fn validate_norm<O: CompositeOps>(
    ops: &O,
    op: &'static str,
    x: &O::Value,
    axis: usize,
    weight: Option<&O::Value>,
    bias: Option<&O::Value>,
    eps: f64,
) -> Result<Vec<usize>, O::Error> {
    let dtype = ops.dtype(x);
    require_real_float(op, dtype)?;
    let shape = ops.shape(x)?;
    validate_axis(op, axis, shape.len())?;
    validate_eps(op, eps)?;
    validate_affine(ops, op, dtype, shape[axis], weight)?;
    validate_affine(ops, op, dtype, shape[axis], bias)?;
    Ok(shape)
}

/// Layer normalization along `axis`: `(x - mean) / sqrt(var + eps) * weight + bias`.
///
/// `var` is the biased (population) variance computed from the centered
/// values (two passes). `weight` and `bias` are optional rank-1 tensors of
/// length `x.shape[axis]`. A zero-variance slice normalizes to `0` (then
/// `bias`), and has a finite gradient, when `eps > 0`; with `eps = 0` it is
/// `0/0 = NaN`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 3.0])?;
/// let _y = x.layer_norm(0, None, None, 1e-5)?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`,
/// `AxisOutOfBounds` for an invalid axis, `InvalidArgument` for a negative or
/// non-finite `eps`, `DTypeMismatch` / `ShapeMismatch` for a weight or bias
/// that is not a same-dtype vector of the axis length, or the surface's
/// primitive errors.
pub fn layer_norm<O: CompositePointwiseOps>(
    ops: &mut O,
    x: &O::Value,
    axis: usize,
    weight: Option<&O::Value>,
    bias: Option<&O::Value>,
    eps: f64,
) -> Result<O::Value, O::Error> {
    let affine = NormAffine { weight, bias };
    Ok(norm_impl(ops, "layer_norm", x, axis, affine, eps, true, false)?.output)
}

/// RMS normalization along `axis`: `x / sqrt(mean(x^2) + eps) * weight + bias`.
///
/// `weight` and `bias` are optional rank-1 tensors of length
/// `x.shape[axis]`. An all-zero slice normalizes to `0` (then `bias`), and has
/// a finite gradient, when `eps > 0`; with `eps = 0` it is `0/0 = NaN`.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 3.0])?;
/// let _y = x.rms_norm(0, None, None, 1e-6)?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] unless the input is `F32`/`F64`,
/// `AxisOutOfBounds` for an invalid axis, `InvalidArgument` for a negative or
/// non-finite `eps`, `DTypeMismatch` / `ShapeMismatch` for a weight or bias
/// that is not a same-dtype vector of the axis length, or the surface's
/// primitive errors.
pub fn rms_norm<O: CompositePointwiseOps>(
    ops: &mut O,
    x: &O::Value,
    axis: usize,
    weight: Option<&O::Value>,
    bias: Option<&O::Value>,
    eps: f64,
) -> Result<O::Value, O::Error> {
    let affine = NormAffine { weight, bias };
    Ok(norm_impl(ops, "rms_norm", x, axis, affine, eps, false, false)?.output)
}

/// Optional affine parameters of a normalization.
struct NormAffine<'v, V> {
    weight: Option<&'v V>,
    bias: Option<&'v V>,
}

/// Outputs of [`norm_impl`]; the statistics have the shape of the input without
/// the normalized axis and are present only when requested.
struct NormParts<V> {
    output: V,
    mean: Option<V>,
    inv: Option<V>,
}

/// `layer_norm` (`center`) and `rms_norm`, with the row statistics on request.
#[allow(clippy::too_many_arguments)]
fn norm_impl<O: CompositePointwiseOps>(
    ops: &mut O,
    op: &'static str,
    x: &O::Value,
    axis: usize,
    affine: NormAffine<'_, O::Value>,
    eps: f64,
    center: bool,
    emit_stats: bool,
) -> Result<NormParts<O::Value>, O::Error> {
    let NormAffine { weight, bias } = affine;
    let shape = validate_norm(ops, op, x, axis, weight, bias, eps)?;
    let dtype = ops.dtype(x);
    let reduced = reduced_shape(&shape, &[axis]);
    if shape[axis] == 0 {
        let mean = (emit_stats && center)
            .then(|| splat(ops, dtype, 0.0, &reduced))
            .transpose()?;
        let inv = emit_stats
            .then(|| splat(ops, dtype, 0.0, &reduced))
            .transpose()?;
        let output = empty_like(ops, x)?;
        return Ok(NormParts { output, mean, inv });
    }
    let keep = other_axes(shape.len(), axis);
    let inv_count = 1.0 / shape[axis] as f64;
    // The same primitive sequence as the hand composition: sum, scale,
    // broadcast, subtract, fused sum of squares, scale, add eps, rsqrt.
    let (mean, centered) = if center {
        let sum = ops.reduce(CompositeReduce::Sum, x, &[axis])?;
        let mean = scale_by(ops, &sum, inv_count, &reduced)?;
        drop(sum);
        let (mean, wide) = broadcast_stat(ops, mean, &shape, &keep, emit_stats)?;
        let centered = ops.binary(CompositeBinary::Sub, x, &wide)?;
        (mean, Some(centered))
    } else {
        (None, None)
    };
    let source = centered.as_ref().unwrap_or(x);
    let squares = ops.reduce(CompositeReduce::SumSquares, source, &[axis])?;
    let variance = scale_by(ops, &squares, inv_count, &reduced)?;
    drop(squares);
    let eps = splat(ops, dtype, eps, &reduced)?;
    let shifted = ops.binary(CompositeBinary::Add, &variance, &eps)?;
    drop((variance, eps));
    let inv = ops.unary(CompositeUnary::Rsqrt, &shifted)?;
    drop(shifted);
    let (inv, wide) = broadcast_stat(ops, inv, &shape, &keep, emit_stats)?;
    let normalized = ops.binary(CompositeBinary::Mul, source, &wide)?;
    drop((centered, wide));
    let output = apply_affine(ops, normalized, &shape, axis, weight, bias)?;
    Ok(NormParts { output, mean, inv })
}

/// A row statistic when it is kept, and its broadcast.
type KeptAndWide<V> = (Option<V>, V);

/// A row statistic broadcast to `shape`, with the statistic itself when `keep_stat`.
fn broadcast_stat<O: CompositeOps>(
    ops: &mut O,
    stat: O::Value,
    shape: &[usize],
    dims: &[usize],
    keep_stat: bool,
) -> Result<KeptAndWide<O::Value>, O::Error> {
    if keep_stat {
        let wide = ops.broadcast_in_dim(&stat, shape, dims)?;
        Ok((Some(stat), wide))
    } else {
        Ok((None, ops.broadcast_in_dim_owned(stat, shape, dims)?))
    }
}

/// Saved values of a normalization that both of its row VJPs read.
struct NormResiduals<'v, V> {
    input: &'v V,
    mean: Option<&'v V>,
    inv: &'v V,
    cotangent: &'v V,
}

/// Shared validation of the norm VJPs; returns the concrete input shape.
fn validate_norm_vjp<O: CompositeOps>(
    ops: &O,
    op: &'static str,
    saved: &NormResiduals<'_, O::Value>,
    axis: usize,
) -> Result<Vec<usize>, O::Error> {
    let dtype = ops.dtype(saved.input);
    require_real_float(op, dtype)?;
    let shape = ops.shape(saved.input)?;
    validate_axis(op, axis, shape.len())?;
    let reduced = reduced_shape(&shape, &[axis]);
    let operands = [
        (Some(saved.cotangent), &shape),
        (saved.mean, &reduced),
        (Some(saved.inv), &reduced),
    ];
    for (value, expected) in operands {
        let Some(value) = value else { continue };
        if ops.dtype(value) != dtype {
            return Err(Error::dtype_mismatch(op, dtype, ops.dtype(value)).into());
        }
        let actual = ops.shape(value)?;
        if actual != *expected {
            return Err(Error::shape_mismatch(op, expected.clone(), actual).into());
        }
    }
    Ok(shape)
}

/// `(x - mean) * inv` (or `x * inv`), with `inv` broadcast to `shape`.
fn normalized_input<O: CompositeOps>(
    ops: &mut O,
    saved: &NormResiduals<'_, O::Value>,
    shape: &[usize],
    keep: &[usize],
) -> Result<(O::Value, O::Value), O::Error> {
    let inv = ops.broadcast_in_dim_borrowed(saved.inv, shape, keep)?;
    let xhat = match saved.mean {
        Some(mean) => {
            let mean = ops.broadcast_in_dim_borrowed(mean, shape, keep)?;
            let centered = ops.binary(CompositeBinary::Sub, saved.input, &mean)?;
            ops.binary(CompositeBinary::Mul, &centered, &inv)?
        }
        None => ops.binary(CompositeBinary::Mul, saved.input, &inv)?,
    };
    Ok((xhat, inv))
}

/// Closed-form VJP of a normalization in its input: with `g = dy * weight`,
/// `g_c = g - xhat * mean(g * xhat)`, `inv * (g_c - mean(g_c))`, without
/// `mean(g_c)` for rms.
fn norm_vjp_input<O: CompositePointwiseOps>(
    ops: &mut O,
    saved: &NormResiduals<'_, O::Value>,
    weight: Option<&O::Value>,
    axis: usize,
) -> Result<O::Value, O::Error> {
    const OP: &str = "norm_row_vjp_input";
    let shape = validate_norm_vjp(ops, OP, saved, axis)?;
    validate_affine(ops, OP, ops.dtype(saved.input), shape[axis], weight)?;
    if shape[axis] == 0 {
        return empty_like(ops, saved.input);
    }
    let keep = other_axes(shape.len(), axis);
    let (xhat, inv) = normalized_input(ops, saved, &shape, &keep)?;
    let weighted = match weight {
        Some(weight) => {
            let weight = ops.broadcast_in_dim_borrowed(weight, &shape, &[axis])?;
            Some(ops.binary(CompositeBinary::Mul, saved.cotangent, &weight)?)
        }
        None => None,
    };
    let g = weighted.as_ref().unwrap_or(saved.cotangent);
    let product = ops.binary(CompositeBinary::Mul, g, &xhat)?;
    let projection = row_mean(ops, &product, &shape, axis, &keep)?;
    drop(product);
    let along = ops.binary(CompositeBinary::Mul, &xhat, &projection)?;
    drop((projection, xhat));
    let corrected = ops.binary(CompositeBinary::Sub, g, &along)?;
    drop(along);
    if saved.mean.is_some() {
        let mean = row_mean(ops, &corrected, &shape, axis, &keep)?;
        let centered = ops.binary(CompositeBinary::Sub, &corrected, &mean)?;
        drop((corrected, mean));
        ops.binary(CompositeBinary::Mul, &centered, &inv)
    } else {
        ops.binary(CompositeBinary::Mul, &corrected, &inv)
    }
}

/// Mean of `value` over `axis`, broadcast back to `shape`.
fn row_mean<O: CompositeOps>(
    ops: &mut O,
    value: &O::Value,
    shape: &[usize],
    axis: usize,
    keep: &[usize],
) -> Result<O::Value, O::Error> {
    let sum = ops.reduce(CompositeReduce::Sum, value, &[axis])?;
    let reduced = reduced_shape(shape, &[axis]);
    let mean = scale_by(ops, &sum, 1.0 / shape[axis] as f64, &reduced)?;
    ops.broadcast_in_dim_owned(mean, shape, keep)
}

/// Closed-form VJP of a normalization in its `weight`, `sum(dy * xhat)` over
/// every axis but `axis`.
fn norm_vjp_weight<O: CompositeOps>(
    ops: &mut O,
    saved: &NormResiduals<'_, O::Value>,
    axis: usize,
) -> Result<O::Value, O::Error> {
    let shape = validate_norm_vjp(ops, "norm_row_vjp_params", saved, axis)?;
    let keep = other_axes(shape.len(), axis);
    let (xhat, _) = normalized_input(ops, saved, &shape, &keep)?;
    let product = ops.binary(CompositeBinary::Mul, saved.cotangent, &xhat)?;
    if keep.is_empty() {
        return Ok(product);
    }
    ops.reduce(CompositeReduce::Sum, &product, &keep)
}

/// Closed-form VJP of a normalization in its `bias`, `sum(dy)` over every axis
/// but `axis`.
fn norm_vjp_bias<O: CompositeOps>(
    ops: &mut O,
    saved: &NormResiduals<'_, O::Value>,
    axis: usize,
) -> Result<O::Value, O::Error> {
    let shape = validate_norm_vjp(ops, "norm_row_vjp_params", saved, axis)?;
    let keep = other_axes(shape.len(), axis);
    if keep.is_empty() {
        return ops.reshape(saved.cotangent, &shape);
    }
    ops.reduce(CompositeReduce::Sum, saved.cotangent, &keep)
}

/// The `layer_norm` / `rms_norm` semantic op over one backend session: the
/// backend's `NormRow` kernel, or this module's composite reference on a
/// backend without one.
///
/// The direct API, eager execution and traced execution all call this function,
/// so they reach the same implementation.
///
/// # Errors
///
/// Returns the validation errors of [`layer_norm`], or a backend error.
#[doc(hidden)]
pub fn norm_row_read(
    engine: &mut dyn tenferro_tensor::Engine,
    input: tenferro_tensor::TensorRead<'_>,
    weight: Option<tenferro_tensor::TensorRead<'_>>,
    bias: Option<tenferro_tensor::TensorRead<'_>>,
    params: NormRowParams,
) -> tenferro_tensor::Result<NormRowForward> {
    if let Some(forward) =
        engine.norm_row_read(input.clone(), weight.clone(), bias.clone(), params)?
    {
        return Ok(forward);
    }
    let op = if params.center {
        "layer_norm"
    } else {
        "rms_norm"
    };
    let mut ops = session::SessionComposite::new(engine);
    let input = session::SessionValue::borrowed(input);
    let weight = weight.map(session::SessionValue::borrowed);
    let bias = bias.map(session::SessionValue::borrowed);
    let affine = NormAffine {
        weight: weight.as_ref(),
        bias: bias.as_ref(),
    };
    let parts = norm_impl(
        &mut ops,
        op,
        &input,
        params.axis,
        affine,
        params.eps,
        params.center,
        params.emit_stats,
    )?;
    Ok(NormRowForward {
        output: ops.finish(parts.output)?,
        mean: parts.mean.map(|mean| ops.finish(mean)).transpose()?,
        inv: parts.inv.map(|inv| ops.finish(inv)).transpose()?,
    })
}

/// VJP of [`norm_row_read`] in its input, from the saved row statistics: the
/// backend's `NormRow` kernel, or the composite reference.
///
/// # Errors
///
/// Returns a validation error for mismatched operands, or a backend error.
#[doc(hidden)]
pub fn norm_row_vjp_input_read(
    engine: &mut dyn tenferro_tensor::Engine,
    input: tenferro_tensor::TensorRead<'_>,
    stats: NormRowStats<'_>,
    weight: Option<tenferro_tensor::TensorRead<'_>>,
    cotangent: tenferro_tensor::TensorRead<'_>,
    axis: usize,
) -> tenferro_tensor::Result<tenferro_tensor::Tensor> {
    if let Some(gradient) = engine.norm_row_vjp_input_read(
        input.clone(),
        stats.clone(),
        weight.clone(),
        cotangent.clone(),
        axis,
    )? {
        return Ok(gradient);
    }
    session::run_session_composite(engine, |ops| {
        let input = session::SessionValue::borrowed(input);
        let mean = stats.mean.map(session::SessionValue::borrowed);
        let inv = session::SessionValue::borrowed(stats.inv);
        let weight = weight.map(session::SessionValue::borrowed);
        let cotangent = session::SessionValue::borrowed(cotangent);
        let saved = NormResiduals {
            input: &input,
            mean: mean.as_ref(),
            inv: &inv,
            cotangent: &cotangent,
        };
        norm_vjp_input(ops, &saved, weight.as_ref(), axis)
    })
}

/// VJP of [`norm_row_read`] in its affine parameters, from the saved row
/// statistics: the backend's `NormRow` kernel, or the composite reference.
///
/// # Errors
///
/// Returns a validation error for mismatched operands, or a backend error.
#[doc(hidden)]
pub fn norm_row_vjp_params_read(
    engine: &mut dyn tenferro_tensor::Engine,
    input: tenferro_tensor::TensorRead<'_>,
    stats: NormRowStats<'_>,
    cotangent: tenferro_tensor::TensorRead<'_>,
    axis: usize,
    has_weight: bool,
    has_bias: bool,
) -> tenferro_tensor::Result<NormRowParamGrads> {
    if let Some(grads) = engine.norm_row_vjp_params_read(
        input.clone(),
        stats.clone(),
        cotangent.clone(),
        axis,
        has_weight,
        has_bias,
    )? {
        return Ok(grads);
    }
    let mut ops = session::SessionComposite::new(engine);
    let input = session::SessionValue::borrowed(input);
    let mean = stats.mean.map(session::SessionValue::borrowed);
    let inv = session::SessionValue::borrowed(stats.inv);
    let cotangent = session::SessionValue::borrowed(cotangent);
    let saved = NormResiduals {
        input: &input,
        mean: mean.as_ref(),
        inv: &inv,
        cotangent: &cotangent,
    };
    let mut dweight = None;
    if has_weight {
        let value = norm_vjp_weight(&mut ops, &saved, axis)?;
        dweight = Some(ops.finish(value)?);
    }
    let mut dbias = None;
    if has_bias {
        let value = norm_vjp_bias(&mut ops, &saved, axis)?;
        dbias = Some(ops.finish(value)?);
    }
    Ok(NormRowParamGrads { dweight, dbias })
}

/// One node of the `NormRow` op family: it maps the node's positional operands
/// and outputs to the calls above, for eager and traced execution alike.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::composite::NormRowNode;
/// use tenferro_tensor::{Tensor, TensorRead};
/// let x = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0])?;
/// let node = NormRowNode::new(0, true, false, false);
/// let mut engine = tenferro_cpu::CpuEngine::serial();
/// let outputs = node.forward(&mut engine, &[TensorRead::from_tensor(&x)], 0.0)?;
/// assert_eq!(outputs[0].as_slice::<f64>()?, &[-1.0, 1.0]);
/// assert_eq!(outputs[1].as_slice::<f64>()?, &[2.0]);
/// assert_eq!(outputs.len(), 3);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct NormRowNode {
    axis: usize,
    center: bool,
    weight: bool,
    bias: bool,
}

impl NormRowNode {
    /// The node attributes. `weight` and `bias` say which affine parameters the
    /// forward and the input VJP read, and which gradients the parameter VJP
    /// returns.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::composite::NormRowNode;
    /// // `rms_norm` along axis 1 with a weight.
    /// let node = NormRowNode::new(1, false, true, false);
    /// assert!(format!("{node:?}").contains("axis: 1"));
    /// ```
    pub fn new(axis: usize, center: bool, weight: bool, bias: bool) -> Self {
        Self {
            axis,
            center,
            weight,
            bias,
        }
    }

    /// `x[, weight][, bias]` to `y[, mean], inv`.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::InvalidArgument` when required operands are missing
    /// or `eps` is negative or non-finite, and [`Error::UnsupportedDType`] for
    /// non-F32/F64 input. Also propagates validation failures for an out-of-range
    /// axis or incompatible affine shapes or dtypes, and backend errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::composite::NormRowNode;
    /// use tenferro_tensor::{Tensor, TensorRead};
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let x = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 3.0])?;
    /// let node = NormRowNode::new(0, false, false, false);
    /// let outputs = node.forward(&mut engine, &[TensorRead::from_tensor(&x)], 0.0)?;
    /// assert_eq!(outputs[0].as_slice::<f64>()?, &[1.0, 1.0]);
    /// assert_eq!(outputs.len(), 2);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn forward(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        reads: &[tenferro_tensor::TensorRead<'_>],
        eps: f64,
    ) -> tenferro_tensor::Result<Vec<tenferro_tensor::Tensor>> {
        let mut operands = Operands::new("norm_row", reads);
        let input = operands.next()?;
        let weight = operands.next_if(self.weight)?;
        let bias = operands.next_if(self.bias)?;
        let params = NormRowParams {
            axis: self.axis,
            eps,
            center: self.center,
            emit_stats: true,
        };
        let forward = norm_row_read(engine, input, weight, bias, params)?;
        Ok([Some(forward.output), forward.mean, forward.inv]
            .into_iter()
            .flatten()
            .collect())
    }

    /// `x, dy[, mean], inv[, weight]` to `dx`.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::InvalidArgument` when required operands are missing.
    /// Returns [`Error::UnsupportedDType`] for non-F32/F64 input. Also propagates
    /// validation failures for an out-of-range axis or incompatible cotangent,
    /// statistic, or weight shapes or dtypes, and backend errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::composite::NormRowNode;
    /// use tenferro_tensor::{Tensor, TensorRead};
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let x = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 3.0])?;
    /// let dy = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, -1.0])?;
    /// let inv = Tensor::from_vec_col_major(vec![], vec![0.5_f64])?;
    /// let node = NormRowNode::new(0, false, false, false);
    /// let reads = [&x, &dy, &inv].map(TensorRead::from_tensor);
    /// let dx = node.vjp_input(&mut engine, &reads)?;
    /// assert_eq!(dx.as_slice::<f64>()?, &[0.5, -0.5]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn vjp_input(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        reads: &[tenferro_tensor::TensorRead<'_>],
    ) -> tenferro_tensor::Result<tenferro_tensor::Tensor> {
        let mut operands = Operands::new("norm_row_vjp_input", reads);
        let input = operands.next()?;
        let cotangent = operands.next()?;
        let mean = operands.next_if(self.center)?;
        let inv = operands.next()?;
        let weight = operands.next_if(self.weight)?;
        let stats = NormRowStats { mean, inv };
        norm_row_vjp_input_read(engine, input, stats, weight, cotangent, self.axis)
    }

    /// `x, dy[, mean], inv` to `[dweight][, dbias]`.
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::InvalidArgument` when required operands are missing.
    /// When computing a gradient, also propagates validation failures for an
    /// out-of-range axis or incompatible cotangent or statistic shapes or dtypes,
    /// [`Error::UnsupportedDType`] for non-F32/F64 input, and backend errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::composite::NormRowNode;
    /// use tenferro_tensor::{Tensor, TensorRead};
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let x = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 3.0])?;
    /// let dy = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, -1.0])?;
    /// let inv = Tensor::from_vec_col_major(vec![], vec![0.5_f64])?;
    /// let node = NormRowNode::new(0, false, true, true);
    /// let reads = [&x, &dy, &inv].map(TensorRead::from_tensor);
    /// let grads = node.vjp_params(&mut engine, &reads)?;
    /// assert_eq!(grads[0].as_slice::<f64>()?, &[1.5, -1.5]);
    /// assert_eq!(grads[1].as_slice::<f64>()?, &[1.0, -1.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn vjp_params(
        &self,
        engine: &mut dyn tenferro_tensor::Engine,
        reads: &[tenferro_tensor::TensorRead<'_>],
    ) -> tenferro_tensor::Result<Vec<tenferro_tensor::Tensor>> {
        let mut operands = Operands::new("norm_row_vjp_params", reads);
        let input = operands.next()?;
        let cotangent = operands.next()?;
        let mean = operands.next_if(self.center)?;
        let inv = operands.next()?;
        let stats = NormRowStats { mean, inv };
        let grads = norm_row_vjp_params_read(
            engine,
            input,
            stats,
            cotangent,
            self.axis,
            self.weight,
            self.bias,
        )?;
        Ok([grads.dweight, grads.dbias].into_iter().flatten().collect())
    }
}

/// Positional operands of a node, read in order.
struct Operands<'r, 'a> {
    op: &'static str,
    reads: std::slice::Iter<'r, tenferro_tensor::TensorRead<'a>>,
}

impl<'r, 'a> Operands<'r, 'a> {
    fn new(op: &'static str, reads: &'r [tenferro_tensor::TensorRead<'a>]) -> Self {
        Self {
            op,
            reads: reads.iter(),
        }
    }

    fn next(&mut self) -> Result<tenferro_tensor::TensorRead<'a>, Error> {
        self.reads.next().cloned().ok_or_else(|| {
            Error::invalid_argument(self.op, "inputs", "the node has too few operands")
        })
    }

    fn next_if(&mut self, present: bool) -> Result<Option<tenferro_tensor::TensorRead<'a>>, Error> {
        present.then(|| self.next()).transpose()
    }
}

/// `[0, 1, ..., n - 1]` (`n >= 1`) in an integer `dtype`, built on the
/// surface from rank-0 constants by doubling, so no host index data or
/// transfer is involved (`O(log n)` operations).
fn iota<O: CompositeOps>(ops: &mut O, dtype: DType, n: usize) -> Result<O::Value, O::Error> {
    if n == 1 {
        let zero = ops.scalar(dtype, 0.0)?;
        return ops.reshape(&zero, &[1]);
    }
    if n % 2 == 1 {
        let head = iota(ops, dtype, n - 1)?;
        let last = ops.scalar(dtype, coordinate(dtype, n - 1)?)?;
        let last = ops.reshape(&last, &[1])?;
        return ops.concatenate(&[&head, &last], 0);
    }
    let half = iota(ops, dtype, n / 2)?;
    let offset = ops.scalar(dtype, coordinate(dtype, n / 2)?)?;
    let upper = ops.binary(CompositeBinary::Add, &half, &offset)?;
    ops.concatenate(&[&half, &upper], 0)
}

/// `value` as an exact coordinate of `dtype`.
fn coordinate(dtype: DType, value: usize) -> Result<f64, Error> {
    let max = if dtype == DType::I32 {
        i32::MAX as usize
    } else {
        1 << 53
    };
    if value <= max {
        Ok(value as f64)
    } else {
        Err(coordinate_overflow(dtype))
    }
}

fn coordinate_overflow(dtype: DType) -> Error {
    Error::invalid_argument(
        "take_along_axis",
        "indices",
        format!("an operand extent does not fit the {dtype:?} index dtype"),
    )
}

/// Validate `take_along_axis` operands and return its result shape before any
/// provider work: `x`'s shape with `indices.shape[axis]` along `axis`.
pub(crate) fn take_along_axis_output_shape(
    shape: &[usize],
    index_shape: &[usize],
    index_dtype: DType,
    axis: usize,
) -> Result<Vec<usize>, Error> {
    const OP: &str = "take_along_axis";
    let rank = shape.len();
    validate_axis(OP, axis, rank)?;
    if index_shape.len() != rank {
        return Err(Error::rank_mismatch(OP, rank, index_shape.len()));
    }
    if !matches!(index_dtype, DType::I32 | DType::I64) {
        return Err(Error::unsupported_dtype(
            OP,
            index_dtype,
            "indices must be I32 or I64",
        ));
    }
    for dim in other_axes(rank, axis) {
        if index_shape[dim] != shape[dim] && index_shape[dim] != 1 {
            return Err(Error::shape_mismatch(
                OP,
                shape.to_vec(),
                index_shape.to_vec(),
            ));
        }
    }
    if shape[axis] == 0 && index_shape[axis] > 0 {
        return Err(Error::invalid_argument(
            OP,
            "indices",
            format!("cannot take indices from zero-length axis {axis}"),
        ));
    }
    let mut out_shape = shape.to_vec();
    out_shape[axis] = index_shape[axis];
    Ok(out_shape)
}

/// NumPy `take_along_axis`: `out[.., i, ..] = x[.., indices[.., i, ..], ..]` along `axis`.
///
/// `indices` (I32 or I64) has the rank of `x`; every other dimension of
/// `indices` equals the matching extent of `x` (a batch dimension, indexed
/// per element) or is `1` (broadcast: the whole extent is taken). The output
/// has `x`'s shape with `indices.shape[axis]` along `axis`. Indices must be in
/// `[0, x.shape[axis])`; out-of-range indices follow `gather`. Implemented as
/// one `gather` whose index tuples pair each index with its batch coordinates.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{TracedTensor};
/// use tenferro_runtime::TraceContext;
/// let trace = TraceContext::new();
/// let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
/// let idx = trace.from_vec_col_major(vec![1, 2], vec![1_i64, 0])?;
/// let _y = x.take_along_axis(&idx, 0)?;
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
///
/// # Errors
///
/// Returns `RankMismatch` / `ShapeMismatch` when `indices` does not have the
/// rank of `x` or a non-axis extent that is neither `1` nor `x`'s,
/// `AxisOutOfBounds` for an invalid axis, [`Error::UnsupportedDType`] for a
/// non-integer index dtype, `InvalidArgument` when taking from a zero-length
/// axis, or the surface's primitive errors.
pub fn take_along_axis<O: CompositeOps>(
    ops: &mut O,
    x: &O::Value,
    indices: &O::Value,
    axis: usize,
) -> Result<O::Value, O::Error> {
    let shape = ops.shape(x)?;
    let index_shape = ops.shape(indices)?;
    let index_dtype = ops.dtype(indices);
    let rank = shape.len();
    let _out_shape = take_along_axis_output_shape(&shape, &index_shape, index_dtype, axis)?;

    // Batch dimensions get an explicit coordinate in each index tuple; the
    // remaining (broadcast) dimensions are taken whole as gather windows.
    let batch_dims: Vec<usize> = (0..rank)
        .filter(|&dim| dim == axis || (index_shape[dim] == shape[dim] && shape[dim] != 1))
        .collect();
    let window_dims: Vec<usize> = (0..rank).filter(|dim| !batch_dims.contains(dim)).collect();
    let batch_shape: Vec<usize> = batch_dims.iter().map(|&dim| index_shape[dim]).collect();
    let mut tuple_shape = batch_shape.clone();
    tuple_shape.push(1);

    // Window dimensions of `indices` all have extent 1, so this drops them.
    let axis_component = ops.reshape(indices, &tuple_shape)?;
    let positions: Vec<usize> = (0..batch_dims.len())
        .filter(|&position| batch_dims[position] != axis)
        .collect();
    let mut start_index_map = vec![axis];
    start_index_map.extend(positions.iter().map(|&position| batch_dims[position]));
    // Index tuple `(indices, batch coordinates...)` = indices * e_0 + coordinates,
    // built with broadcasting arithmetic rather than a concatenation: traced
    // `concatenate` of distinct inputs fails to compile without input specs
    // (#2018), so it only ever joins constants here (in `iota`).
    let start_indices = if positions.is_empty() {
        axis_component
    } else {
        let components = positions.len() + 1;
        let one = ops.scalar(index_dtype, 1.0)?;
        let one = ops.reshape(&one, &[1])?;
        // e_c is the one-hot vector of length `components` with a 1 at c.
        let unit = |ops: &mut O, c: usize| ops.pad(&one, &[c], &[components - 1 - c]);
        let e0 = unit(ops, 0)?;
        let mut tuples = ops.binary(CompositeBinary::Mul, &axis_component, &e0)?;
        // An empty batch has no tuples to fill in.
        let positions = if batch_shape.contains(&0) {
            &[][..]
        } else {
            &positions[..]
        };
        for (offset, &position) in positions.iter().enumerate() {
            let values = iota(ops, index_dtype, batch_shape[position])?;
            let values = ops.broadcast_in_dim_owned(values, &tuple_shape, &[position])?;
            let ec = unit(ops, offset + 1)?;
            let placed = ops.binary(CompositeBinary::Mul, &values, &ec)?;
            tuples = ops.binary(CompositeBinary::Add, &tuples, &placed)?;
        }
        tuples
    };
    let slice_sizes = (0..rank)
        .map(|dim| {
            if batch_dims.contains(&dim) {
                1
            } else {
                shape[dim]
            }
        })
        .collect();
    let config = GatherConfig {
        offset_dims: window_dims,
        collapsed_slice_dims: batch_dims,
        start_index_map,
        index_vector_dim: batch_shape.len(),
        slice_sizes,
    };
    ops.gather(x, &start_indices, config)
}
