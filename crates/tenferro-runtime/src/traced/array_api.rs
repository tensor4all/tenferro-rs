//! Traced Array API `keepdims` reductions and shape helpers (#3295).

use super::TracedTensor;
use crate::composite::array_api;
use crate::error::Result;

impl TracedTensor {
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
