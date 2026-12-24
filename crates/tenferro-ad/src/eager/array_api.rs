//! Eager Array API `keepdims` reductions and shape helpers (#3295).

use tenferro_runtime::composite::array_api;

use super::{EagerSession, EagerTensor};
use crate::Result;

impl EagerSession<'_> {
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
