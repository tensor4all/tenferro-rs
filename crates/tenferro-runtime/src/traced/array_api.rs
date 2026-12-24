//! Traced Array API predicates, truth reductions, `keepdims` reductions,
//! scalar-bound clamp and shape helpers (#3295).

use tenferro_tensor::{CompareDir, DType};

use super::composite_ops::TracedComposite;
use super::TracedTensor;
use crate::composite::array_api::{self, CompositeArrayOps};
use crate::error::Result;

impl CompositeArrayOps for TracedComposite<'_> {
    fn abs(&mut self, value: &TracedTensor) -> Result<TracedTensor> {
        value.abs()
    }

    fn compare_values(
        &mut self,
        lhs: &TracedTensor,
        rhs: &TracedTensor,
        dir: CompareDir,
    ) -> Result<TracedTensor> {
        lhs.compare(rhs, dir)
    }

    fn select_values(
        &mut self,
        condition: &TracedTensor,
        on_true: &TracedTensor,
        on_false: &TracedTensor,
    ) -> Result<TracedTensor> {
        TracedTensor::where_select(condition, on_true, on_false)
    }

    fn cast(&mut self, value: &TracedTensor, to: DType) -> Result<TracedTensor> {
        value.cast(to)
    }

    fn clamp_values(
        &mut self,
        value: &TracedTensor,
        lower: &TracedTensor,
        upper: &TracedTensor,
    ) -> Result<TracedTensor> {
        value.clamp(lower, upper)
    }
}

/// Signed `axes` (`None`: every axis) against `rank`, normalized.
fn normalized_axes(op: &'static str, axes: Option<&[isize]>, rank: usize) -> Result<Vec<usize>> {
    match axes {
        Some(axes) => {
            let axes = crate::shape_packing::normalize_existing_axes(op, axes, rank)?;
            super::validate_traced_axes(rank, &axes, op)?;
            Ok(axes.to_vec())
        }
        None => Ok((0..rank).collect()),
    }
}

impl TracedTensor {
    /// Elementwise NaN test; a complex value is NaN when either component is.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![3], vec![1.0_f64, f64::NAN, f64::INFINITY])?;
    /// let y = x.isnan()?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![3]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `Error::TensorRuntime` wrapping `UnsupportedDType` for `Bool` or
    /// external input, `InvalidArgument` for a symbolic input shape, or a
    /// graph-registration error.
    pub fn isnan(&self) -> Result<TracedTensor> {
        array_api::isnan(&mut TracedComposite { ctx: &self.ctx }, self)
    }

    /// Elementwise finiteness test; a complex value is finite when both components are.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![3], vec![1.0_f64, f64::NAN, f64::INFINITY])?;
    /// let y = x.isfinite()?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![3]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `Error::TensorRuntime` wrapping `UnsupportedDType` for `Bool` or
    /// external input, `InvalidArgument` for a symbolic input shape, or a
    /// graph-registration error.
    pub fn isfinite(&self) -> Result<TracedTensor> {
        array_api::isfinite(&mut TracedComposite { ctx: &self.ctx }, self)
    }

    /// Elementwise infinity test; a complex value is infinite when either component is.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![3], vec![1.0_f64, f64::NAN, f64::INFINITY])?;
    /// let y = x.isinf()?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![3]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `Error::TensorRuntime` wrapping `UnsupportedDType` for `Bool` or
    /// external input, `InvalidArgument` for a symbolic input shape, or a
    /// graph-registration error.
    pub fn isinf(&self) -> Result<TracedTensor> {
        array_api::isinf(&mut TracedComposite { ctx: &self.ctx }, self)
    }

    /// Whether every element over `axes` is true (`None`: every axis); true over no
    /// elements.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![true, true, false, true])?;
    /// let y = x.all(Some(&[0]))?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-`Bool` input, `AxisOutOfBounds` or
    /// `DuplicateAxis` for invalid axes, `InvalidArgument` for a symbolic input shape, or a
    /// graph-registration error.
    pub fn all(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        let axes = normalized_axes("TracedTensor::all", axes, self.rank())?;
        array_api::all(&mut TracedComposite { ctx: &self.ctx }, self, &axes)
    }

    /// Whether some element over `axes` is true (`None`: every axis); false over no
    /// elements.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![true, true, false, true])?;
    /// let y = x.any(Some(&[0]))?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns a typed `UnsupportedDType` error for non-`Bool` input, `AxisOutOfBounds` or
    /// `DuplicateAxis` for invalid axes, `InvalidArgument` for a symbolic input shape, or a
    /// graph-registration error.
    pub fn any(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        let axes = normalized_axes("TracedTensor::any", axes, self.rank())?;
        array_api::any(&mut TracedComposite { ctx: &self.ctx }, self, &axes)
    }

    /// Sum over `axes` (`None`: every axis), keeping each reduced axis with length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = x.reduce_sum_keepdims(Some(&[0]))?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![1, 2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_sum`, `InvalidArgument` for a symbolic input shape, or a graph-registration
    /// error.
    pub fn reduce_sum_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        let shape =
            array_api::keepdims_shape("reduce_sum_keepdims", &self.concrete_shape()?, axes)?;
        self.reduce_sum(axes)?.reshape(shape)
    }

    /// Arithmetic mean over `axes` (`None`: every axis), keeping each reduced axis with
    /// length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = x.reduce_mean_keepdims(Some(&[0]))?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![1, 2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_mean`, `InvalidArgument` for a symbolic input shape, or a graph-registration
    /// error.
    pub fn reduce_mean_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        let shape =
            array_api::keepdims_shape("reduce_mean_keepdims", &self.concrete_shape()?, axes)?;
        self.reduce_mean(axes)?.reshape(shape)
    }

    /// Maximum over `axes` (`None`: every axis), keeping each reduced axis with length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = x.reduce_max_keepdims(Some(&[0]))?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![1, 2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_max`, `InvalidArgument` for a symbolic input shape, or a graph-registration
    /// error.
    pub fn reduce_max_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        let shape =
            array_api::keepdims_shape("reduce_max_keepdims", &self.concrete_shape()?, axes)?;
        self.reduce_max(axes)?.reshape(shape)
    }

    /// Minimum over `axes` (`None`: every axis), keeping each reduced axis with length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = x.reduce_min_keepdims(Some(&[0]))?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![1, 2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_min`, `InvalidArgument` for a symbolic input shape, or a graph-registration
    /// error.
    pub fn reduce_min_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        let shape =
            array_api::keepdims_shape("reduce_min_keepdims", &self.concrete_shape()?, axes)?;
        self.reduce_min(axes)?.reshape(shape)
    }

    /// Product over `axes` (`None`: every axis), keeping each reduced axis with length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = x.reduce_prod_keepdims(Some(&[0]))?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![1, 2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, the errors of
    /// `reduce_prod`, `InvalidArgument` for a symbolic input shape, or a graph-registration
    /// error.
    pub fn reduce_prod_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        let shape =
            array_api::keepdims_shape("reduce_prod_keepdims", &self.concrete_shape()?, axes)?;
        self.reduce_prod(axes)?.reshape(shape)
    }

    /// Elementwise clamp to the scalar bounds `[lower, upper]`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![3], vec![-2.0_f64, 0.5, 2.0])?;
    /// let y = x.clamp_scalar(-1.0, 1.0)?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![3]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `Error::TensorRuntime` wrapping `UnsupportedDType` for input
    /// other than `F32`/`F64`, `InvalidArgument` for a symbolic input shape, or a
    /// graph-registration error.
    pub fn clamp_scalar(&self, lower: f64, upper: f64) -> Result<TracedTensor> {
        array_api::clamp_scalar(&mut TracedComposite { ctx: &self.ctx }, self, lower, upper)
    }

    /// Insert axes of length 1 at the signed positions `axes` of the result.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let y = x.expand_dims(&[0])?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![1, 2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, `InvalidArgument` for
    /// a symbolic input shape, or a graph-registration error.
    pub fn expand_dims(&self, axes: &[isize]) -> Result<TracedTensor> {
        self.reshape(array_api::expand_dims_shape(&self.concrete_shape()?, axes)?)
    }

    /// Remove the listed axes, each of which must have length 1.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![1, 2], vec![1.0_f64, 2.0])?;
    /// let y = x.squeeze(&[0])?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, `ShapeMismatch` for
    /// an axis whose length is not 1, `InvalidArgument` for a symbolic input shape, or a
    /// graph-registration error.
    pub fn squeeze(&self, axes: &[isize]) -> Result<TracedTensor> {
        self.reshape(array_api::squeeze_shape(&self.concrete_shape()?, axes)?)
    }

    /// Move the axes `source` to the positions `destination`, keeping the other axes in
    /// order.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::{TraceContext, TracedTensor};
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![1, 2], vec![1.0_f64, 2.0])?;
    /// let y = x.moveaxis(&[0], &[1])?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![2, 1]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, `ShapeMismatch` for
    /// lists of different length, or a graph-registration error.
    pub fn moveaxis(&self, source: &[isize], destination: &[isize]) -> Result<TracedTensor> {
        self.transpose(&array_api::moveaxis_perm(self.rank(), source, destination)?)
    }
}
