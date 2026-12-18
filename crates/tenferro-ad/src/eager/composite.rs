//! Eager NN operations on the borrowed [`EagerSession`]: the five activations,
//! each one semantic op run by the backend's per-op kernel and recorded as one
//! node, and the composites (normalizations, softmax, `take_along_axis`).
//!
//! The composites' formulation and edge-case policy are shared with the traced
//! and concrete-session surfaces through `tenferro_runtime::composite`; their AD
//! follows from the recorded primitives.
//!
//! An explicit broadcast inside a composite stays lazy ([`EagerValue::Broadcast`]).
//! When no gradient or semantic recording is needed and the operands live on a
//! GPU, the elementwise primitive that consumes it reads the base through a
//! zero-stride view, so the eager `broadcast_in_dim` (which duplicates its base)
//! does not run per call (#2701). Otherwise the broadcast is recorded as before.

use std::borrow::Cow;
use std::sync::Arc;

use tenferro_ops::broadcast::broadcast_shapes;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_runtime::composite::{
    self, zero_pad_config, CompositeBinary, CompositeOps, CompositeReduce, CompositeUnary,
};
use tenferro_tensor::{ActivationOp, CompareDir, DType, GatherConfig, Tensor, TensorRead};

use super::{EagerSession, EagerTensor};
use crate::{Error, Result};

/// A value of the eager composite surface.
enum EagerValue {
    /// An eager tensor.
    Tensor(EagerTensor),
    /// `base` broadcast into `shape` along `dims`, not yet materialized. A recorded
    /// consumer materializes it once and every later consumer reuses that tensor, so the
    /// trace holds one broadcast, as when the composite materialized it eagerly.
    Broadcast {
        base: EagerTensor,
        shape: Vec<usize>,
        dims: Vec<usize>,
        materialized: std::cell::OnceCell<EagerTensor>,
    },
}

impl From<&EagerTensor> for EagerValue {
    fn from(tensor: &EagerTensor) -> Self {
        Self::Tensor(tensor.clone())
    }
}

impl EagerValue {
    fn base(&self) -> &EagerTensor {
        match self {
            Self::Tensor(tensor) | Self::Broadcast { base: tensor, .. } => tensor,
        }
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Tensor(tensor) => tensor.shape(),
            Self::Broadcast { shape, .. } => shape,
        }
    }

    /// The value as a read: a broadcast is a zero-stride view of its base.
    fn read(&self) -> Result<TensorRead<'_>> {
        match self {
            Self::Tensor(tensor) => Ok(tensor.tensor_read()),
            Self::Broadcast {
                base, shape, dims, ..
            } => base
                .tensor_read()
                .broadcast_in_dim_view(shape, dims)
                .map_err(Error::TensorRuntime),
        }
    }
}

/// [`CompositeOps`] over a borrowed eager session.
struct EagerComposite<'s, 'a> {
    session: &'s mut EagerSession<'a>,
}

impl EagerComposite<'_, '_> {
    /// The eager tensor of `value`, recording a pending broadcast.
    fn tensor<'v>(&mut self, value: &'v EagerValue) -> Result<Cow<'v, EagerTensor>> {
        match value {
            EagerValue::Tensor(tensor) => Ok(Cow::Borrowed(tensor)),
            EagerValue::Broadcast {
                base,
                shape,
                dims,
                materialized,
            } => {
                if materialized.get().is_none() {
                    let tensor = self.session.broadcast_in_dim(base, shape, dims)?;
                    let _ = materialized.set(tensor);
                }
                Ok(Cow::Borrowed(
                    materialized
                        .get()
                        .expect("the broadcast was just materialized"),
                ))
            }
        }
    }

    /// The composite's result as an eager tensor.
    fn finish(&mut self, value: EagerValue) -> Result<EagerTensor> {
        match value {
            EagerValue::Tensor(tensor) => Ok(tensor),
            broadcast => Ok(self.tensor(&broadcast)?.into_owned()),
        }
    }

    /// `op` over `values` read through zero-stride views, when a pending broadcast is among them
    /// and no recording needs the materialized broadcast; `None` otherwise.
    fn untracked_on_views(
        &mut self,
        name: &'static str,
        values: &[&EagerValue],
        op: StdTensorOp,
    ) -> Result<Option<EagerValue>> {
        if !values
            .iter()
            .any(|value| matches!(value, EagerValue::Broadcast { .. }))
        {
            return Ok(None);
        }
        let bases: Vec<&EagerTensor> = values.iter().map(|value| value.base()).collect();
        if !super::ops::broadcast_views_allowed(&bases) {
            return Ok(None);
        }
        for base in &bases {
            self.session.ensure_runtime(base)?;
        }
        let shape = broadcast_shapes(values.iter().map(|value| value.shape())).map_err(|err| {
            Error::from(tenferro_tensor::Error::validation(
                name,
                tenferro_ops::broadcast::broadcast_error_to_validation(err),
            ))
        })?;
        let reads = values
            .iter()
            .map(|value| super::ops::trailing_broadcast_view(value.read()?, &shape))
            .collect::<Result<Vec<_>>>()?;
        let out = EagerTensor::untracked_op_on_reads(
            Arc::clone(&bases[0].ctx),
            &op,
            &reads,
            &mut *self.session.engine,
        )?;
        Ok(Some(EagerValue::Tensor(out)))
    }
}

impl CompositeOps for EagerComposite<'_, '_> {
    type Value = EagerValue;
    type Error = Error;

    fn dtype(&self, value: &EagerValue) -> DType {
        value.base().dtype()
    }

    fn shape(&self, value: &EagerValue) -> Result<Vec<usize>> {
        Ok(value.shape().to_vec())
    }

    fn scalar(&mut self, dtype: DType, value: f64) -> Result<EagerValue> {
        Ok(EagerValue::Tensor(self.session.session_constant(
            Tensor::full(dtype, [0_usize; 0], value)?,
        )?))
    }

    fn unary(&mut self, op: CompositeUnary, value: &EagerValue) -> Result<EagerValue> {
        let value = self.tensor(value)?;
        let value = value.as_ref();
        let session = &mut *self.session;
        Ok(EagerValue::Tensor(match op {
            CompositeUnary::Neg => session.neg(value),
            CompositeUnary::Exp => session.exp(value),
            CompositeUnary::Log => session.log(value),
            CompositeUnary::Log1p => session.log1p(value),
            CompositeUnary::Tanh => session.tanh(value),
            CompositeUnary::Erf => session.erf(value),
            CompositeUnary::Rsqrt => session.rsqrt(value),
        }?))
    }

    fn binary(
        &mut self,
        op: CompositeBinary,
        lhs: &EagerValue,
        rhs: &EagerValue,
    ) -> Result<EagerValue> {
        let (name, std_op) = match op {
            CompositeBinary::Add => ("add", StdTensorOp::Add),
            CompositeBinary::Sub => ("sub", StdTensorOp::Sub),
            CompositeBinary::Mul => ("mul", StdTensorOp::Mul),
            CompositeBinary::Div => ("div", StdTensorOp::Div),
            CompositeBinary::Maximum => ("maximum", StdTensorOp::Maximum),
        };
        if let Some(out) = self.untracked_on_views(name, &[lhs, rhs], std_op)? {
            return Ok(out);
        }
        let (lhs, rhs) = (self.tensor(lhs)?, self.tensor(rhs)?);
        let (lhs, rhs) = (lhs.as_ref(), rhs.as_ref());
        let session = &mut *self.session;
        Ok(EagerValue::Tensor(match op {
            CompositeBinary::Add => session.add(lhs, rhs),
            CompositeBinary::Sub => session.sub(lhs, rhs),
            CompositeBinary::Mul => session.mul(lhs, rhs),
            CompositeBinary::Div => session.div(lhs, rhs),
            CompositeBinary::Maximum => session.maximum(lhs, rhs),
        }?))
    }

    fn compare(
        &mut self,
        lhs: &EagerValue,
        rhs: &EagerValue,
        dir: CompareDir,
    ) -> Result<EagerValue> {
        if let Some(out) =
            self.untracked_on_views("compare", &[lhs, rhs], StdTensorOp::Compare(dir.clone()))?
        {
            return Ok(out);
        }
        let (lhs, rhs) = (self.tensor(lhs)?, self.tensor(rhs)?);
        Ok(EagerValue::Tensor(self.session.compare(
            lhs.as_ref(),
            rhs.as_ref(),
            dir,
        )?))
    }

    fn select(
        &mut self,
        condition: &EagerValue,
        on_true: &EagerValue,
        on_false: &EagerValue,
    ) -> Result<EagerValue> {
        if let Some(out) = self.untracked_on_views(
            "where_select",
            &[condition, on_true, on_false],
            StdTensorOp::Select,
        )? {
            return Ok(out);
        }
        let condition = self.tensor(condition)?;
        let on_true = self.tensor(on_true)?;
        let on_false = self.tensor(on_false)?;
        Ok(EagerValue::Tensor(self.session.where_select(
            condition.as_ref(),
            on_true.as_ref(),
            on_false.as_ref(),
        )?))
    }

    fn reduce(
        &mut self,
        op: CompositeReduce,
        value: &EagerValue,
        axes: &[usize],
    ) -> Result<EagerValue> {
        let value = self.tensor(value)?;
        let value = value.as_ref();
        // The composites hand over normalized axes; the public methods take
        // signed axes, and a normalized axis round-trips unchanged.
        let axes = axes
            .iter()
            .map(|&axis| crate::axis::signed_axis(axis))
            .collect::<Result<Vec<_>>>()?;
        let axes = Some(axes.as_slice());
        Ok(EagerValue::Tensor(match op {
            CompositeReduce::Sum => self.session.reduce_sum(value, axes),
            CompositeReduce::Max => self.session.reduce_max(value, axes),
            CompositeReduce::SumSquares => self.session.reduce_sum_squares(value, axes),
        }?))
    }

    fn broadcast_in_dim(
        &mut self,
        value: &EagerValue,
        shape: &[usize],
        dims: &[usize],
    ) -> Result<EagerValue> {
        let value = self.tensor(value)?;
        Ok(EagerValue::Tensor(self.session.broadcast_in_dim(
            value.as_ref(),
            shape,
            dims,
        )?))
    }

    fn broadcast_in_dim_owned(
        &mut self,
        value: EagerValue,
        shape: &[usize],
        dims: &[usize],
    ) -> Result<EagerValue> {
        match value {
            // Validate as the eager broadcast would, then keep it pending: the consumer reads the
            // base through a view or records the broadcast then.
            EagerValue::Tensor(base) => {
                if let Some(error) = tenferro_ops::broadcast::broadcast_in_dim_extent_error(
                    base.shape(),
                    shape,
                    dims,
                ) {
                    return Err(tenferro_tensor::Error::validation(
                        "EagerTensor::broadcast_in_dim",
                        tenferro_ops::broadcast::broadcast_error_to_validation(error),
                    )
                    .into());
                }
                Ok(EagerValue::Broadcast {
                    base,
                    shape: shape.to_vec(),
                    dims: dims.to_vec(),
                    materialized: std::cell::OnceCell::new(),
                })
            }
            pending => self.broadcast_in_dim(&pending, shape, dims),
        }
    }

    fn reshape(&mut self, value: &EagerValue, shape: &[usize]) -> Result<EagerValue> {
        let value = self.tensor(value)?;
        Ok(EagerValue::Tensor(
            self.session.reshape(value.as_ref(), shape.to_vec())?,
        ))
    }

    fn concatenate(&mut self, values: &[&EagerValue], axis: usize) -> Result<EagerValue> {
        let tensors = values
            .iter()
            .map(|value| self.tensor(value).map(Cow::into_owned))
            .collect::<Result<Vec<_>>>()?;
        let refs: Vec<&EagerTensor> = tensors.iter().collect();
        Ok(EagerValue::Tensor(
            self.session
                .concatenate(&refs, crate::axis::signed_axis(axis)?)?,
        ))
    }

    fn pad(&mut self, value: &EagerValue, low: &[usize], high: &[usize]) -> Result<EagerValue> {
        let value = self.tensor(value)?;
        Ok(EagerValue::Tensor(
            self.session
                .pad(value.as_ref(), zero_pad_config(low, high))?,
        ))
    }

    fn gather(
        &mut self,
        operand: &EagerValue,
        indices: &EagerValue,
        config: GatherConfig,
    ) -> Result<EagerValue> {
        let operand = self.tensor(operand)?;
        let indices = self.tensor(indices)?;
        Ok(EagerValue::Tensor(self.session.gather(
            operand.as_ref(),
            indices.as_ref(),
            config,
        )?))
    }
}

impl<'a> EagerSession<'a> {
    /// Run one shared composite formulation over eager values and return its eager result.
    fn run_composite(
        &mut self,
        f: impl FnOnce(&mut EagerComposite<'_, 'a>) -> Result<EagerValue>,
    ) -> Result<EagerTensor> {
        let mut ops = EagerComposite { session: self };
        let out = f(&mut ops)?;
        ops.finish(out)
    }

    /// Run `op` as one semantic op: the backend's per-op kernel, and one recorded
    /// node (with its own AD rules) when the input is tracked.
    ///
    /// Validation runs in the order of every NN entry point: the runtime of the
    /// input, then its dtype, before any backend work.
    fn activation(&mut self, op: ActivationOp, input: &EagerTensor) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let dtype = input.dtype();
        if !matches!(dtype, DType::F32 | DType::F64) {
            return Err(tenferro_tensor::Error::unsupported_dtype(
                op.label(),
                dtype,
                format!("{} is defined for real F32/F64 tensors", op.label()),
            )
            .into());
        }
        self.run_unary(input, StdTensorOp::activation(op))
    }

    /// Logistic sigmoid `1 / (1 + exp(-x))`, overflow-free.
    ///
    /// Evaluated as `1 / (1 + e)` for `x > 0` and `e / (1 + e)` otherwise, with
    /// `e = exp(-|x|)`; the derivative is finite everywhere (`sigmoid'(0) = 1/4`).
    /// Real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![-700.0_f64, 0.0, 1000.0])?)?;
    ///     s.sigmoid(&x)
    /// })?;
    /// let y = y.value()?;
    /// let y = y.as_slice::<f64>()?;
    /// assert_eq!(y[1], 0.5);
    /// assert!(y[0] > 0.0 && y[0] < 1e-300);
    /// assert_eq!(y[2], 1.0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for complex, integer, or `Bool`
    /// input, [`Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn sigmoid(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.activation(ActivationOp::Sigmoid, input)
    }

    /// SiLU (swish) `x * sigmoid(x)`.
    ///
    /// Real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![-1.0_f64, 0.0, 1.0])?)?;
    ///     s.silu(&x)
    /// })?;
    /// let y = y.value()?;
    /// let y = y.as_slice::<f64>()?;
    /// assert_eq!(y[1], 0.0);
    /// assert!((y[2] - 1.0 / (1.0 + (-1.0_f64).exp())).abs() < 1e-15);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for complex, integer, or `Bool`
    /// input, [`Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn silu(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.activation(ActivationOp::Silu, input)
    }

    /// Softplus `log(1 + exp(x))` in the stable form `max(x, 0) + log1p(exp(-|x|))`.
    ///
    /// Never overflows; `softplus'(0) = 1/2` and `softplus''(0) = 1/4`. Real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![-1000.0_f64, 0.0, 1000.0])?)?;
    ///     s.softplus(&x)
    /// })?;
    /// let y = y.value()?;
    /// let y = y.as_slice::<f64>()?;
    /// assert_eq!(y[0], 0.0);
    /// assert!((y[1] - 2.0_f64.ln()).abs() < 1e-15);
    /// assert_eq!(y[2], 1000.0);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for complex, integer, or `Bool`
    /// input, [`Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn softplus(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.activation(ActivationOp::Softplus, input)
    }

    /// Exact GELU `x/2 * (1 + erf(x / sqrt(2)))` (PyTorch `approximate="none"`).
    ///
    /// Real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![-1.0_f64, 0.0, 1.0])?)?;
    ///     s.gelu(&x)
    /// })?;
    /// let y = y.value()?;
    /// let y = y.as_slice::<f64>()?;
    /// assert_eq!(y[1], 0.0);
    /// assert!((y[2] - 0.841_344_746_068_542_9).abs() < 1e-15);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for complex, integer, or `Bool`
    /// input, [`Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn gelu(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.activation(ActivationOp::Gelu, input)
    }

    /// GELU tanh approximation (PyTorch `approximate="tanh"`).
    ///
    /// `x/2 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`; real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![-1.0_f64, 0.0, 1.0])?)?;
    ///     s.gelu_tanh(&x)
    /// })?;
    /// let y = y.value()?;
    /// let y = y.as_slice::<f64>()?;
    /// assert_eq!(y[1], 0.0);
    /// assert!((y[2] - 0.841_191_990_608_276_8).abs() < 1e-12);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for complex, integer, or `Bool`
    /// input, [`Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn gelu_tanh(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.activation(ActivationOp::GeluTanh, input)
    }

    /// Arithmetic mean over `axes` (`None` reduces every axis).
    ///
    /// Float and complex dtypes. The sum is divided by the element count; a mean
    /// over zero elements is `NaN`, and `Some(&[])` is the identity.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.reduce_mean(&x, Some(&[1]))
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[2.0, 3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for integer or `Bool` input, an
    /// `AxisOutOfBounds` / `DuplicateAxis` validation error for invalid axes,
    /// [`Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn reduce_mean(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        let axes = axes
            .map(|axes| {
                crate::axis::normalize_existing_axes(
                    "EagerSession::reduce_mean",
                    axes,
                    input.shape().len(),
                )
            })
            .transpose()?;
        let axes = axes.as_deref();
        // Axes are validated before the dtype dispatch inside the composite, so an
        // invalid axis list wins over an unsupported dtype here as it does on the
        // concrete surface.
        if let Some(axes) = axes {
            super::ops::validate_eager_axes(
                "EagerSession::reduce_mean",
                input.shape().len(),
                axes,
            )?;
        }
        self.run_composite(|ops| composite::reduce_mean(ops, &EagerValue::from(input), axes))
    }

    /// Max-subtracted softmax along `axis`.
    ///
    /// A slice that is entirely `-inf` returns zeros with a finite gradient instead
    /// of `NaN`; a participating `NaN` or `+inf` makes its slice `NaN`; a
    /// zero-length `axis` returns an empty result. Real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, f64::NEG_INFINITY])?)?;
    ///     s.softmax(&x, 0)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0, 0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-real input, an
    /// `AxisOutOfBounds` validation error for an invalid axis,
    /// [`Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn softmax(&mut self, input: &EagerTensor, axis: isize) -> Result<EagerTensor> {
        let axis = crate::axis::normalize_existing_axis(
            "EagerSession::softmax",
            axis,
            input.shape().len(),
        )?;
        self.ensure_runtime(input)?;
        if super::ops::untracked_fast_path_allowed(&[input]) {
            if let Some(output) =
                self.engine
                    .softmax_row_read(input.tensor_read(), None, axis, false)?
            {
                return EagerTensor::new_untracked_result(
                    std::sync::Arc::clone(&input.ctx),
                    output,
                );
            }
            if let Some(output) = self.engine.softmax_read(input.tensor_read(), axis)? {
                return EagerTensor::new_untracked_result(
                    std::sync::Arc::clone(&input.ctx),
                    output,
                );
            }
        }
        self.run_composite(|ops| composite::softmax(ops, &EagerValue::from(input), axis))
    }

    /// Max-subtracted log-softmax along `axis`.
    ///
    /// A slice that is entirely `-inf` returns `-inf` with a finite gradient
    /// instead of `NaN`. Real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0])?)?;
    ///     s.log_softmax(&x, 0)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[-std::f64::consts::LN_2; 2]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-real input, an
    /// `AxisOutOfBounds` validation error for an invalid axis,
    /// [`Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn log_softmax(&mut self, input: &EagerTensor, axis: isize) -> Result<EagerTensor> {
        let axis = crate::axis::normalize_existing_axis(
            "EagerSession::log_softmax",
            axis,
            input.shape().len(),
        )?;
        self.ensure_runtime(input)?;
        if super::ops::untracked_fast_path_allowed(&[input])
            && let Some(output) =
                self.engine
                    .softmax_row_read(input.tensor_read(), None, axis, true)?
        {
            return EagerTensor::new_untracked_result(std::sync::Arc::clone(&input.ctx), output);
        }
        self.run_composite(|ops| composite::log_softmax(ops, &EagerValue::from(input), axis))
    }

    /// Softmax along `axis` over the entries where the `Bool` `mask` is true.
    ///
    /// `mask` broadcasts to the input shape. Masked-out entries get probability `0`
    /// and a zero gradient whatever their value; a slice with no unmasked entry
    /// returns zeros with a zero gradient.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 1.0, f64::NAN])?)?;
    ///     let mask = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![true, true, false])?)?;
    ///     s.masked_softmax(&x, &mask, 0)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.5, 0.5, 0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-real input, a
    /// `DTypeMismatch` validation error for a non-`Bool` mask, `ShapeMismatch` for
    /// a mask that does not broadcast to the input, `AxisOutOfBounds` for an invalid
    /// axis, [`Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn masked_softmax(
        &mut self,
        input: &EagerTensor,
        mask: &EagerTensor,
        axis: isize,
    ) -> Result<EagerTensor> {
        let axis = crate::axis::normalize_existing_axis(
            "EagerSession::masked_softmax",
            axis,
            input.shape().len(),
        )?;
        self.ensure_runtime(input)?;
        self.ensure_runtime(mask)?;
        if super::ops::untracked_fast_path_allowed(&[input, mask])
            && let Some(output) = self.engine.softmax_row_read(
                input.tensor_read(),
                Some(mask.tensor_read()),
                axis,
                false,
            )?
        {
            return EagerTensor::new_untracked_result(std::sync::Arc::clone(&input.ctx), output);
        }
        self.run_composite(|ops| {
            composite::masked_softmax(ops, &EagerValue::from(input), &EagerValue::from(mask), axis)
        })
    }

    /// Log-softmax along `axis` over the entries where the `Bool` `mask` is true.
    ///
    /// Masked-out entries are `-inf` with a zero gradient; a slice with no unmasked
    /// entry is all `-inf` with a zero gradient.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0])?)?;
    ///     let mask = s.constant_from_host(Tensor::from_vec_col_major(vec![2], vec![true, false])?)?;
    ///     s.masked_log_softmax(&x, &mask, 0)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0, f64::NEG_INFINITY]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-real input, a
    /// `DTypeMismatch` validation error for a non-`Bool` mask, `ShapeMismatch` for
    /// a mask that does not broadcast to the input, `AxisOutOfBounds` for an invalid
    /// axis, [`Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn masked_log_softmax(
        &mut self,
        input: &EagerTensor,
        mask: &EagerTensor,
        axis: isize,
    ) -> Result<EagerTensor> {
        let axis = crate::axis::normalize_existing_axis(
            "EagerSession::masked_log_softmax",
            axis,
            input.shape().len(),
        )?;
        self.ensure_runtime(input)?;
        self.ensure_runtime(mask)?;
        if super::ops::untracked_fast_path_allowed(&[input, mask])
            && let Some(output) = self.engine.softmax_row_read(
                input.tensor_read(),
                Some(mask.tensor_read()),
                axis,
                true,
            )?
        {
            return EagerTensor::new_untracked_result(std::sync::Arc::clone(&input.ctx), output);
        }
        self.run_composite(|ops| {
            composite::masked_log_softmax(
                ops,
                &EagerValue::from(input),
                &EagerValue::from(mask),
                axis,
            )
        })
    }

    /// Layer normalization along `axis` with optional affine `weight` / `bias`.
    ///
    /// `(x - mean) / sqrt(var + eps) * weight + bias` with the biased variance of the
    /// centered values; `weight` and `bias` are rank-1 of length `shape[axis]`. A
    /// zero-variance slice normalizes to `0` (then `bias`) with a finite gradient
    /// when `eps > 0`. Real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0])?)?;
    ///     s.layer_norm(&x, 0, None, None, 0.0)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[-1.0, 1.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-real input, an
    /// `AxisOutOfBounds` validation error for an invalid axis, `InvalidArgument` for
    /// a negative or non-finite `eps`, `DTypeMismatch` / `ShapeMismatch` for a weight
    /// or bias that is not a same-dtype vector of the axis length,
    /// [`Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn layer_norm(
        &mut self,
        input: &EagerTensor,
        axis: isize,
        weight: Option<&EagerTensor>,
        bias: Option<&EagerTensor>,
        eps: f64,
    ) -> Result<EagerTensor> {
        let axis = crate::axis::normalize_existing_axis(
            "EagerSession::layer_norm",
            axis,
            input.shape().len(),
        )?;
        self.ensure_runtime(input)?;
        for param in [weight, bias].into_iter().flatten() {
            self.ensure_runtime(param)?;
        }
        let untracked = |t: Option<&EagerTensor>| {
            t.is_none_or(|t| super::ops::untracked_fast_path_allowed(&[t]))
        };
        if untracked(Some(input))
            && untracked(weight)
            && untracked(bias)
            && let Some(out) = self.engine.norm_row_read(
                input.tensor_read(),
                weight.map(EagerTensor::tensor_read),
                bias.map(EagerTensor::tensor_read),
                tenferro_tensor::backend::NormRowParams {
                    axis,
                    eps,
                    center: true,
                    emit_stats: false,
                },
            )?
        {
            return EagerTensor::new_untracked_result(
                std::sync::Arc::clone(&input.ctx),
                out.output,
            );
        }
        let (weight, bias) = (weight.map(EagerValue::from), bias.map(EagerValue::from));
        self.run_composite(|ops| {
            composite::layer_norm(
                ops,
                &EagerValue::from(input),
                axis,
                weight.as_ref(),
                bias.as_ref(),
                eps,
            )
        })
    }

    /// RMS normalization along `axis` with optional affine `weight` / `bias`.
    ///
    /// `x / sqrt(mean(x^2) + eps) * weight + bias`; `weight` and `bias` are rank-1 of
    /// length `shape[axis]`. An all-zero slice normalizes to `0` (then `bias`) with
    /// a finite gradient when `eps > 0`. Real `F32`/`F64` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 0.0])?)?;
    ///     s.rms_norm(&x, 0, None, None, 1e-6)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[0.0, 0.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-real input, an
    /// `AxisOutOfBounds` validation error for an invalid axis, `InvalidArgument` for
    /// a negative or non-finite `eps`, `DTypeMismatch` / `ShapeMismatch` for a weight
    /// or bias that is not a same-dtype vector of the axis length,
    /// [`Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn rms_norm(
        &mut self,
        input: &EagerTensor,
        axis: isize,
        weight: Option<&EagerTensor>,
        bias: Option<&EagerTensor>,
        eps: f64,
    ) -> Result<EagerTensor> {
        let axis = crate::axis::normalize_existing_axis(
            "EagerSession::rms_norm",
            axis,
            input.shape().len(),
        )?;
        self.ensure_runtime(input)?;
        for param in [weight, bias].into_iter().flatten() {
            self.ensure_runtime(param)?;
        }
        let untracked = |t: Option<&EagerTensor>| {
            t.is_none_or(|t| super::ops::untracked_fast_path_allowed(&[t]))
        };
        if untracked(Some(input))
            && untracked(weight)
            && untracked(bias)
            && let Some(out) = self.engine.norm_row_read(
                input.tensor_read(),
                weight.map(EagerTensor::tensor_read),
                bias.map(EagerTensor::tensor_read),
                tenferro_tensor::backend::NormRowParams {
                    axis,
                    eps,
                    center: false,
                    emit_stats: false,
                },
            )?
        {
            return EagerTensor::new_untracked_result(
                std::sync::Arc::clone(&input.ctx),
                out.output,
            );
        }
        let (weight, bias) = (weight.map(EagerValue::from), bias.map(EagerValue::from));
        self.run_composite(|ops| {
            composite::rms_norm(
                ops,
                &EagerValue::from(input),
                axis,
                weight.as_ref(),
                bias.as_ref(),
                eps,
            )
        })
    }

    /// NumPy-style `take_along_axis` over `gather`.
    ///
    /// `out[.., i, ..] = input[.., indices[.., i, ..], ..]` along `axis`. `indices`
    /// (I32/I64) has the input's rank; every other dimension is either the input's
    /// extent (batch-varying indices) or `1` (the whole extent is taken). Indices
    /// must be in bounds. The gradient flows to `input` only.
    ///
    /// # Examples
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// // Per-batch row gather: out[i, j, b] = x[idx[i, b], j, b].
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2, 2], (0..8).map(f64::from).collect::<Vec<_>>())?)?;
    ///     let idx = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 1, 2], vec![1_i64, 0, 0, 0])?)?;
    ///     s.take_along_axis(&x, &idx, 0)
    /// })?;
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0, 0.0, 3.0, 2.0, 4.0, 4.0, 6.0, 6.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a `RankMismatch` / `ShapeMismatch` validation error for incompatible
    /// index shapes, `AxisOutOfBounds` for an invalid axis, `InvalidArgument` when
    /// taking from a zero-length axis, a typed `UnsupportedDType` error for a
    /// non-integer index dtype, [`Error::ContextMismatch`] for a tensor from another
    /// runtime, or a backend error.
    pub fn take_along_axis(
        &mut self,
        input: &EagerTensor,
        indices: &EagerTensor,
        axis: isize,
    ) -> Result<EagerTensor> {
        let axis = crate::axis::normalize_existing_axis(
            "EagerSession::take_along_axis",
            axis,
            input.shape().len(),
        )?;
        self.run_composite(|ops| {
            composite::take_along_axis(
                ops,
                &EagerValue::from(input),
                &EagerValue::from(indices),
                axis,
            )
        })
    }
}
