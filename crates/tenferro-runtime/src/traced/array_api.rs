//! Traced Array API `keepdims` reductions and shape helpers (#3295).

use super::{graph_tensor_error, TracedTensor};
use crate::composite::{array_api, require_mean_dtype};
use crate::error::Result;
use crate::sym_dim::SymDim;
use tenferro_tensor::{CompareDir, DType};

/// One of the traced reductions, over signed axes.
type Reduction = fn(&TracedTensor, Option<&[isize]>) -> Result<TracedTensor>;

impl TracedTensor {
    /// The extent of every axis, symbolic ones included.
    fn axis_extents(&self) -> Result<Vec<SymDim>> {
        // INVARIANT: a tensor rank fits `isize`.
        (0..self.rank as isize)
            .map(|axis| self.axis_sym_dim(axis))
            .collect()
    }

    /// Run `reduce`, then insert each reduced axis again with length 1.
    fn keepdims(
        &self,
        op: &'static str,
        axes: Option<&[isize]>,
        reduce: Reduction,
    ) -> Result<TracedTensor> {
        // Only the axis checks: the extents come from the reduced value.
        array_api::keepdims_shape(op, &vec![0; self.rank], axes)
            .map_err(|e| graph_tensor_error(op, e))?;
        let reduced = reduce(self, axes)?;
        match axes {
            Some(axes) => reduced.expand_dims(axes),
            // INVARIANT: a tensor rank fits `isize`.
            None => reduced.expand_dims(&(0..self.rank as isize).collect::<Vec<_>>()),
        }
    }

    /// `reduce_mean`, extended to symbolic input shapes.
    ///
    /// With a symbolic shape the element count is not known while tracing, so
    /// it is recorded as the product, over the reduced axes, of the sum of one
    /// ones-vector per axis. A zero count divides the zero sum by one and adds
    /// `NaN` (`NaN + 0i` for complex), as the concrete-shape path returns; the
    /// complex quotient `0 / 0` would make the imaginary part `NaN` too.
    fn reduce_mean_any_shape(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        if self.is_concrete_shape() {
            return self.reduce_mean(axes);
        }
        require_mean_dtype(self.dtype).map_err(|e| graph_tensor_error("reduce_mean", e))?;
        let axes: Vec<isize> = match axes {
            Some(axes) => axes.to_vec(),
            // INVARIANT: a tensor rank fits `isize`.
            None => (0..self.rank as isize).collect(),
        };
        if axes.is_empty() {
            return Ok(self.clone());
        }
        let sum = self.reduce_sum(Some(&axes))?;
        let one = self.ctx.full(DType::I64, [0_usize; 0], 1.0)?;
        let mut count = one.clone();
        for &axis in &axes {
            let extent = self.axis_sym_dim(axis)?;
            let ones = one.broadcast_in_dim_sym(&[extent], &[], &[self])?;
            count = count.mul(&ones.reduce_sum(None)?)?;
        }
        // `select` takes concrete shapes only, so choose on rank-0 values and
        // broadcast the two results to the symbolic shape of the sum.
        let zero_count = self.ctx.full(DType::I64, [0_usize; 0], 0.0)?;
        let empty = count.compare(&zero_count, CompareDir::Eq)?;
        let constant = |value| self.ctx.full(self.dtype, [0_usize; 0], value);
        let divisor = TracedTensor::select(&empty, &constant(1.0)?, &count.cast(self.dtype)?)?;
        // `x + -0.0` is `x`, the sign of a zero included.
        let offset = TracedTensor::select(&empty, &constant(f64::NAN)?, &constant(-0.0)?)?;
        let shape = sum.axis_extents()?;
        let widen = |value: TracedTensor| value.broadcast_in_dim_sym(&shape, &[], &[&sum]);
        sum.div(&widen(divisor)?)?.add(&widen(offset)?)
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
    /// `reduce_sum`, or a graph-registration error.
    pub fn reduce_sum_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        self.keepdims("reduce_sum_keepdims", axes, Self::reduce_sum)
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
    /// `reduce_mean`, or a graph-registration error.
    pub fn reduce_mean_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        self.keepdims("reduce_mean_keepdims", axes, Self::reduce_mean_any_shape)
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
    /// `reduce_max`, or a graph-registration error.
    pub fn reduce_max_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        self.keepdims("reduce_max_keepdims", axes, Self::reduce_max)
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
    /// `reduce_min`, or a graph-registration error.
    pub fn reduce_min_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        self.keepdims("reduce_min_keepdims", axes, Self::reduce_min)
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
    /// `reduce_prod`, or a graph-registration error.
    pub fn reduce_prod_keepdims(&self, axes: Option<&[isize]>) -> Result<TracedTensor> {
        self.keepdims("reduce_prod_keepdims", axes, Self::reduce_prod)
    }

    /// Insert axes of length 1 at the signed positions `axes` of the result.
    ///
    /// Symbolic extents are carried into the result.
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
    /// Returns `AxisOutOfBounds` or `DuplicateAxis` for invalid axes, or a
    /// graph-registration error.
    pub fn expand_dims(&self, axes: &[isize]) -> Result<TracedTensor> {
        let shape = array_api::expand_dims_shape(&self.axis_extents()?, axes)
            .map_err(|e| graph_tensor_error("expand_dims", e))?;
        self.reshape_sym(&shape)
    }

    /// Remove the listed axes, each of which must have length 1.
    ///
    /// Unlisted axes may be symbolic. A listed axis must be known to be 1 while tracing.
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
    /// an axis whose length is not 1, `InvalidArgument` for a listed axis whose length is
    /// symbolic, or a graph-registration error.
    pub fn squeeze(&self, axes: &[isize]) -> Result<TracedTensor> {
        let extents = self.axis_extents()?;
        let known: Vec<Option<usize>> = extents.iter().map(SymDim::constant_value).collect();
        let shape: Vec<SymDim> = array_api::squeeze_kept_axes(&known, axes)
            .map_err(|e| graph_tensor_error("squeeze", e))?
            .into_iter()
            .map(|axis| extents[axis].clone())
            .collect();
        self.reshape_sym(&shape)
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
        let perm = array_api::moveaxis_perm(self.rank(), source, destination)
            .map_err(|e| graph_tensor_error("moveaxis", e))?;
        self.transpose(&perm)
    }

    /// Broadcast a rank-0 constant of `self.dtype` filled with `value` to `self`'s shape,
    /// carrying symbolic extents without reading `self`'s elements.
    fn full_like(&self, value: f64) -> Result<TracedTensor> {
        let scalar = self.ctx.full(self.dtype, [0_usize; 0], value)?;
        if self.rank == 0 {
            return Ok(scalar);
        }
        let shape = self.axis_extents()?;
        scalar.broadcast_in_dim_sym(&shape, &[], &[self])
    }

    /// Zero-filled constant with the shape and dtype of `self` (`false` for `Bool`).
    ///
    /// Symbolic extents are carried into the result using `self` only as a shape reference;
    /// `self`'s elements are never read and no gradient flows to `self` through the result.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::TraceContext;
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = x.zeros_like()?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![2, 2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::InvalidArgument` when `self`'s dtype is an externally defined
    /// scalar, or a graph-registration error.
    pub fn zeros_like(&self) -> Result<TracedTensor> {
        self.full_like(0.0)
    }

    /// One-filled constant with the shape and dtype of `self` (`true` for `Bool`).
    ///
    /// Symbolic extents are carried into the result using `self` only as a shape reference;
    /// `self`'s elements are never read and no gradient flows to `self` through the result.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use tenferro_runtime::TraceContext;
    /// let trace = TraceContext::new();
    /// let x = trace.from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let y = x.ones_like()?;
    /// assert_eq!(y.try_concrete_shape(), Some(vec![2, 2]));
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns `ValidationError::InvalidArgument` when `self`'s dtype is an externally defined
    /// scalar, or a graph-registration error.
    pub fn ones_like(&self) -> Result<TracedTensor> {
        self.full_like(1.0)
    }
}
