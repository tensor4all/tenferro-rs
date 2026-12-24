//! Eager Array API predicates, truth reductions, `keepdims` reductions,
//! scalar-bound clamp and shape helpers (#3295).

use tenferro_runtime::composite::array_api::{self, CompositeArrayOps};
use tenferro_tensor::{CompareDir, DType};

use super::composite::{EagerComposite, EagerValue};
use super::{EagerSession, EagerTensor};
use crate::Result;

impl CompositeArrayOps for EagerComposite<'_, '_> {
    fn abs(&mut self, value: &EagerValue) -> Result<EagerValue> {
        let value = self.tensor(value)?;
        Ok(EagerValue::Tensor(self.session.abs(value.as_ref())?))
    }

    fn compare_values(
        &mut self,
        lhs: &EagerValue,
        rhs: &EagerValue,
        dir: CompareDir,
    ) -> Result<EagerValue> {
        let (lhs, rhs) = (self.tensor(lhs)?, self.tensor(rhs)?);
        Ok(EagerValue::Tensor(self.session.compare(
            lhs.as_ref(),
            rhs.as_ref(),
            dir,
        )?))
    }

    fn select_values(
        &mut self,
        condition: &EagerValue,
        on_true: &EagerValue,
        on_false: &EagerValue,
    ) -> Result<EagerValue> {
        let condition = self.tensor(condition)?;
        let (on_true, on_false) = (self.tensor(on_true)?, self.tensor(on_false)?);
        Ok(EagerValue::Tensor(self.session.where_select(
            condition.as_ref(),
            on_true.as_ref(),
            on_false.as_ref(),
        )?))
    }

    fn cast(&mut self, value: &EagerValue, to: DType) -> Result<EagerValue> {
        let value = self.tensor(value)?;
        Ok(EagerValue::Tensor(self.session.cast(value.as_ref(), to)?))
    }

    fn clamp_values(
        &mut self,
        value: &EagerValue,
        lower: &EagerValue,
        upper: &EagerValue,
    ) -> Result<EagerValue> {
        let value = self.tensor(value)?;
        let (lower, upper) = (self.tensor(lower)?, self.tensor(upper)?);
        Ok(EagerValue::Tensor(self.session.clamp(
            value.as_ref(),
            lower.as_ref(),
            upper.as_ref(),
        )?))
    }
}

/// Signed `axes` (`None`: every axis) against `rank`, normalized.
fn normalized_axes(op: &'static str, axes: Option<&[isize]>, rank: usize) -> Result<Vec<usize>> {
    match axes {
        Some(axes) => {
            let axes = crate::axis::normalize_existing_axes(op, axes, rank)?;
            super::ops::validate_eager_axes(op, rank, &axes)?;
            Ok(axes.to_vec())
        }
        None => Ok((0..rank).collect()),
    }
}

impl EagerSession<'_> {
    /// Elementwise NaN test; a complex value is NaN when either component is.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, f64::NAN, f64::INFINITY])?)?;
    ///     s.isnan(&x)
    /// })?;
    /// assert_eq!(y.shape(), &[3]);
    /// assert_eq!(y.value()?.as_slice::<bool>()?, &[false, true, false]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for `Bool` or external input,
    /// [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn isnan(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        self.run_composite(|ops| array_api::isnan(ops, &EagerValue::from(input)))
    }

    /// Elementwise finiteness test; a complex value is finite when both components are.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, f64::NAN, f64::INFINITY])?)?;
    ///     s.isfinite(&x)
    /// })?;
    /// assert_eq!(y.shape(), &[3]);
    /// assert_eq!(y.value()?.as_slice::<bool>()?, &[true, false, false]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for `Bool` or external input,
    /// [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn isfinite(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        self.run_composite(|ops| array_api::isfinite(ops, &EagerValue::from(input)))
    }

    /// Elementwise infinity test; a complex value is infinite when either component is.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![1.0_f64, f64::NAN, f64::INFINITY])?)?;
    ///     s.isinf(&x)
    /// })?;
    /// assert_eq!(y.shape(), &[3]);
    /// assert_eq!(y.value()?.as_slice::<bool>()?, &[false, false, true]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for `Bool` or external input,
    /// [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn isinf(&mut self, input: &EagerTensor) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        self.run_composite(|ops| array_api::isinf(ops, &EagerValue::from(input)))
    }

    /// Whether every element over `axes` is true (`None`: every axis); true over no
    /// elements.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2], vec![true, true, false, true])?)?;
    ///     s.all(&x, Some(&[0]))
    /// })?;
    /// assert_eq!(y.shape(), &[2]);
    /// assert_eq!(y.value()?.as_slice::<bool>()?, &[true, false]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-`Bool` input, `AxisOutOfBounds` or
    /// `DuplicateAxis` for invalid axes, [`crate::Error::ContextMismatch`] for a tensor from
    /// another runtime, or a backend error.
    pub fn all(&mut self, input: &EagerTensor, axes: Option<&[isize]>) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let axes = normalized_axes("EagerSession::all", axes, input.shape().len())?;
        self.run_composite(|ops| array_api::all(ops, &EagerValue::from(input), &axes))
    }

    /// Whether some element over `axes` is true (`None`: every axis); false over no
    /// elements.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2], vec![true, true, false, true])?)?;
    ///     s.any(&x, Some(&[0]))
    /// })?;
    /// assert_eq!(y.shape(), &[2]);
    /// assert_eq!(y.value()?.as_slice::<bool>()?, &[true, true]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-`Bool` input, `AxisOutOfBounds` or
    /// `DuplicateAxis` for invalid axes, [`crate::Error::ContextMismatch`] for a tensor from
    /// another runtime, or a backend error.
    pub fn any(&mut self, input: &EagerTensor, axes: Option<&[isize]>) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let axes = normalized_axes("EagerSession::any", axes, input.shape().len())?;
        self.run_composite(|ops| array_api::any(ops, &EagerValue::from(input), &axes))
    }

    /// Sum over `axes` (`None`: every axis), keeping each reduced axis with length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.reduce_sum_keepdims(&x, Some(&[0]))
    /// })?;
    /// assert_eq!(y.shape(), &[1, 2]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[3.0, 7.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_sum`, [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn reduce_sum_keepdims(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let shape = array_api::keepdims_shape("reduce_sum_keepdims", input.shape(), axes)?;
        let reduced = self.reduce_sum(input, axes)?;
        self.reshape(&reduced, shape)
    }

    /// Arithmetic mean over `axes` (`None`: every axis), keeping each reduced axis with
    /// length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.reduce_mean_keepdims(&x, Some(&[0]))
    /// })?;
    /// assert_eq!(y.shape(), &[1, 2]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.5, 3.5]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_mean`, [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn reduce_mean_keepdims(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let shape = array_api::keepdims_shape("reduce_mean_keepdims", input.shape(), axes)?;
        let reduced = self.reduce_mean(input, axes)?;
        self.reshape(&reduced, shape)
    }

    /// Maximum over `axes` (`None`: every axis), keeping each reduced axis with length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.reduce_max_keepdims(&x, Some(&[0]))
    /// })?;
    /// assert_eq!(y.shape(), &[1, 2]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[2.0, 4.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_max`, [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn reduce_max_keepdims(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let shape = array_api::keepdims_shape("reduce_max_keepdims", input.shape(), axes)?;
        let reduced = self.reduce_max(input, axes)?;
        self.reshape(&reduced, shape)
    }

    /// Minimum over `axes` (`None`: every axis), keeping each reduced axis with length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.reduce_min_keepdims(&x, Some(&[0]))
    /// })?;
    /// assert_eq!(y.shape(), &[1, 2]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0, 3.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_min`, [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn reduce_min_keepdims(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let shape = array_api::keepdims_shape("reduce_min_keepdims", input.shape(), axes)?;
        let reduced = self.reduce_min(input, axes)?;
        self.reshape(&reduced, shape)
    }

    /// Product over `axes` (`None`: every axis), keeping each reduced axis with length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?)?;
    ///     s.reduce_prod_keepdims(&x, Some(&[0]))
    /// })?;
    /// assert_eq!(y.shape(), &[1, 2]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[2.0, 12.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_prod`, [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a
    /// backend error.
    pub fn reduce_prod_keepdims(
        &mut self,
        input: &EagerTensor,
        axes: Option<&[isize]>,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let shape = array_api::keepdims_shape("reduce_prod_keepdims", input.shape(), axes)?;
        let reduced = self.reduce_prod(input, axes)?;
        self.reshape(&reduced, shape)
    }

    /// Elementwise clamp to the scalar bounds `[lower, upper]`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![3], vec![-2.0_f64, 0.5, 2.0])?)?;
    ///     s.clamp_scalar(&x, -1.0, 1.0)
    /// })?;
    /// assert_eq!(y.shape(), &[3]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[-1.0, 0.5, 1.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for input other than
    /// `F32`/`F64`, [`crate::Error::ContextMismatch`] for a tensor from
    /// another runtime, or a backend error.
    pub fn clamp_scalar(
        &mut self,
        input: &EagerTensor,
        lower: f64,
        upper: f64,
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        self.run_composite(|ops| {
            array_api::clamp_scalar(ops, &EagerValue::from(input), lower, upper)
        })
    }

    /// Insert axes of length 1 at the signed positions `axes` of the result.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?)?;
    ///     s.expand_dims(&x, &[0])
    /// })?;
    /// assert_eq!(y.shape(), &[1, 2]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes,
    /// [`crate::Error::ContextMismatch`] for a tensor from another runtime, or a backend error.
    pub fn expand_dims(&mut self, input: &EagerTensor, axes: &[isize]) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let shape = array_api::expand_dims_shape(input.shape(), axes)?;
        self.reshape(input, shape)
    }

    /// Remove the listed axes, each of which must have length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![1, 2], vec![1.0_f64, 2.0])?)?;
    ///     s.squeeze(&x, &[0])
    /// })?;
    /// assert_eq!(y.shape(), &[2]);
    /// assert_eq!(y.value()?.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, `ShapeMismatch` for
    /// an axis whose length is not 1, [`crate::Error::ContextMismatch`] for a tensor from another
    /// runtime, or a backend error.
    pub fn squeeze(&mut self, input: &EagerTensor, axes: &[isize]) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let shape = array_api::squeeze_shape(input.shape(), axes)?;
        self.reshape(input, shape)
    }

    /// Move the axes `source` to the positions `destination`, keeping the other axes in
    /// order.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_ad::{EagerRuntime, Tensor};
    /// let ctx = EagerRuntime::new()?;
    /// let y = ctx.with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
    ///     let x = s.constant_from_host(Tensor::from_vec_col_major(vec![1, 2], vec![1.0_f64, 2.0])?)?;
    ///     let y = s.moveaxis(&x, &[0], &[1])?;
    ///     // Like `transpose`, the result may be a view; copy it to read a slice.
    ///     s.duplicate_value(&y)
    /// })?;
    /// assert_eq!(y.shape(), &[2, 1]);
    /// assert_eq!(y.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_ad::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, `ShapeMismatch` for
    /// lists of different length, [`crate::Error::ContextMismatch`] for a tensor from another
    /// runtime, or a backend error.
    pub fn moveaxis(
        &mut self,
        input: &EagerTensor,
        source: &[isize],
        destination: &[isize],
    ) -> Result<EagerTensor> {
        self.ensure_runtime(input)?;
        let perm = array_api::moveaxis_perm(input.shape().len(), source, destination)?;
        self.transpose(input, &perm)
    }
}
