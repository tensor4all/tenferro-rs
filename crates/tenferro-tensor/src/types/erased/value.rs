//! `TensorValue` implementations shared by the dtype-erased tensor family.

use crate::config::SliceConfig;
use crate::storage::{AllocationGroup, DescriptorSlot};
use crate::types::erased::tensor::{duplicate_backing_storage, tensor_buffer_len, tensor_layout};
use crate::types::erased::view::tensor_view_with_layout;
use crate::types::layout::{reshape_layout_dyn, slice_layout, tensor_layout_error};
use crate::types::{
    shape_vec, stride_vec, Tensor, TensorRead, TensorValue, TensorValueViewError, TensorView,
};
use tenferro_tensor_core::{DType, DynRank, TensorLayout};

#[cfg(doc)]
use tenferro_tensor_core::ValidationError;

impl TensorValueViewError {
    /// Return the unchanged value and the typed validation/backend error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([1], vec![7.])?);
    /// let (value, error) = value.try_reshape_view([2]).unwrap_err().into_parts();
    /// assert_eq!(value.into_tensor()?.as_slice::<f64>()?, &[7.]);
    /// assert!(matches!(error, tenferro_tensor::Error::Validation { .. }));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn into_parts(self) -> (TensorValue, crate::Error) {
        (self.value, self.source)
    }

    fn new(value: TensorValue, source: crate::Error) -> Self {
        Self { value, source }
    }
}

impl std::fmt::Display for TensorValueViewError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.source, formatter)
    }
}

impl std::error::Error for TensorValueViewError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl TensorValue {
    /// Explicitly duplicate the physical owner represented by this value.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2], vec![3., 4.])?);
    /// let copy = value.duplicate()?.into_tensor()?;
    /// assert_eq!(copy.as_slice::<f64>()?, &[3., 4.]);
    /// assert_eq!(value.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] or [`crate::Error::Unsupported`]
    /// when the backend/storage owner cannot be duplicated.
    pub fn duplicate(&self) -> crate::Result<Self> {
        let tensor = duplicate_backing_storage(&self.owner)?;
        Self::from_parts(
            tensor,
            self.shape().to_vec(),
            self.strides().to_vec(),
            self.offset(),
        )
    }

    /// Retain a compact tensor as a move-only value.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2], vec![3., 4.])?);
    /// assert!(!value.is_view());
    /// assert_eq!(value.into_tensor()?.as_slice::<f64>()?, &[3., 4.]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn from_tensor(tensor: Tensor) -> Self {
        let layout = tensor_layout(&tensor);
        Self {
            owner: tensor,
            layout,
        }
    }

    /// # Errors
    ///
    /// Returns [`ValidationError::InvalidArgument`] or
    /// [`ValidationError::IntegerOverflow`] when the supplied layout is
    /// invalid for the tensor's physical buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let tensor = Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?;
    /// let view = TensorValue::from_parts(tensor, vec![2], vec![1], 2)?;
    /// assert_eq!(view.shape(), &[2]);
    /// assert_eq!(view.offset(), 2);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn from_parts(
        tensor: Tensor,
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: isize,
    ) -> crate::Result<Self> {
        let layout = TensorLayout::from_parts(
            shape_vec(&shape),
            stride_vec(&strides),
            offset,
            tensor_buffer_len(&tensor),
        )
        .map_err(|err| tensor_layout_error("TensorValue::from_parts", err))?;
        Ok(Self {
            owner: tensor,
            layout,
        })
    }

    // INVARIANT: unchanged-owner recovery is part of the consuming ownership
    // contract, so this intentionally carries the large move-only error.
    #[doc(hidden)]
    /// Move the value's sole physical owner into an allocation group.
    ///
    /// This preserves metadata-only views without copying. The consumed value
    /// always contains one unique owner, so no compatibility fallback exists.
    ///
    /// # Errors
    ///
    /// Returns the unchanged value when descriptor publication fails because
    /// of [`ValidationError::InvalidArgument`] or
    /// [`ValidationError::IntegerOverflow`].
    #[allow(clippy::result_large_err)]
    pub fn try_into_group_parts(
        self,
    ) -> std::result::Result<(AllocationGroup, DescriptorSlot, DType, Vec<usize>), Self> {
        let Self { owner, layout } = self;
        if owner.external_payload().is_some() {
            // A caller-owned payload owns no allocation group, so it is returned
            // unchanged instead of being forced into one.
            return Err(Self { owner, layout });
        }
        let dtype = owner.dtype();
        let shape = layout.shape().to_vec();
        let strides = layout.strides().to_vec();
        let offset = layout.offset();
        let (group, slot) = owner.into_group_parts();
        match group.update_descriptor_layout(slot, shape, strides, offset) {
            Ok(group) => Ok((group, slot, dtype, layout.shape().to_vec())),
            Err((_group, _error)) => {
                unreachable!("TensorValue layout was validated before group ownership transfer")
            }
        }
    }

    /// Consume a value with its owner's original layout and return that owner.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2], vec![3., 4.])?);
    /// assert_eq!(value.into_tensor()?.as_slice::<f64>()?, &[3., 4.]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Unsupported`] when the value's metadata-only
    /// view differs from its physical owner's layout.
    pub fn into_tensor(self) -> crate::Result<Tensor> {
        if self.layout != tensor_layout(&self.owner) {
            return Err(crate::Error::unsupported(
                "TensorValue::into_tensor",
                "a metadata-only view has no compact tensor owner",
            ));
        }
        Ok(self.owner)
    }

    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// assert_eq!(value.as_tensor().unwrap().as_slice::<f64>()?, &[1., 2., 3., 4.]);
    /// assert!(value.transpose_view([1, 0])?.as_tensor().is_none());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn as_tensor(&self) -> Option<&Tensor> {
        (self.layout == tensor_layout(&self.owner)).then_some(&self.owner)
    }

    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// assert!(!value.is_view());
    /// assert!(value.transpose_view([1, 0])?.is_view());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_view(&self) -> bool {
        self.as_tensor().is_none()
    }

    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// assert_eq!(value.dtype(), tenferro_tensor::DType::F64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dtype(&self) -> DType {
        self.owner.dtype()
    }

    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// assert_eq!(value.reshape_view([4])?.shape(), &[4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// assert_eq!(value.transpose_view([1, 0])?.strides(), &[2, 1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn strides(&self) -> &[isize] {
        self.layout.strides()
    }

    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// assert_eq!(value.offset(), 0);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn offset(&self) -> isize {
        self.layout.offset()
    }

    /// Borrow this value as a dtype-erased view, or `None` when it holds an
    /// externally defined payload.
    ///
    /// [`TensorView`] has one variant per preset scalar (`F32` ... `C64`) and none
    /// for a caller-owned element type, so a value built from
    /// [`Tensor::external`] has no view; read it through
    /// [`Tensor::external_payload`] instead.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, ErasedHostTensor, Host, Tensor, TensorValue, TypedTensor};
    ///
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// let view = value.tensor_view().ok_or("a preset f64 value has a view")?;
    /// assert_eq!(view.shape(), &[2, 2]);
    /// assert_eq!(view.dtype(), tenferro_tensor::DType::F64);
    ///
    /// let payload = ErasedHostTensor::new(
    ///     TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1., 2.])?,
    /// );
    /// let external = TensorValue::from_tensor(Tensor::external(payload));
    /// assert!(external.tensor_view().is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn tensor_view(&self) -> Option<TensorView<'_>> {
        tensor_view_with_layout(&self.owner, self.layout.clone())
    }

    /// Borrow this value as a [`TensorRead`], or `None` when it is a
    /// metadata-only view of an externally defined payload.
    ///
    /// A value whose layout equals its owner's is borrowed as the owner tensor,
    /// whatever its dtype. Any other value is borrowed through
    /// [`TensorValue::tensor_view`], which has no variant for a payload built with
    /// [`Tensor::external`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// let read = value.tensor_read().ok_or("a preset f64 value has a read")?;
    /// assert_eq!(read.shape(), &[2, 2]);
    /// assert_eq!(read.dtype(), tenferro_tensor::DType::F64);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn tensor_read(&self) -> Option<TensorRead<'_>> {
        match self.as_tensor() {
            Some(tensor) => Some(TensorRead::from_tensor(tensor)),
            None => self.tensor_view().map(TensorRead::from_view),
        }
    }

    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::InvalidPermutationLength`],
    /// [`tenferro_tensor_core::ValidationError::AxisOutOfBounds`], or
    /// [`tenferro_tensor_core::ValidationError::DuplicateAxis`] when `axes` is
    /// not a valid permutation of the value rank.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// let view = value.transpose_view([1, 0])?;
    /// assert_eq!(view.strides(), &[2, 1]);
    /// assert!(view.is_view());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn transpose_view(self, axes: impl AsRef<[usize]>) -> crate::Result<Self> {
        let layout = self
            .layout
            .transpose_view(axes)
            .map_err(|err| tensor_layout_error("TensorValue::transpose_view", err))?;
        Ok(Self {
            owner: self.owner,
            layout,
        })
    }
    // INVARIANT: unchanged-owner recovery is part of the consuming view
    // contract, so this intentionally carries the large move-only error.

    /// Return a metadata-only dynamic-rank reshape of this value, handing the
    /// unchanged value back with the error when the reshape is rejected.
    ///
    /// The source does not have to be strictly compact. Every axis with an
    /// extent greater than one must have the column-major stride implied by
    /// the axes before it, but the stride of a length-one axis is ignored, and
    /// a source with zero elements always qualifies. The element count of
    /// `shape` must equal the source element count. The result keeps the
    /// source offset and uses compact column-major strides. This is weaker
    /// than the strict check behind `is_col_major_contiguous` and `as_slice`,
    /// which still reject a non-empty source whose length-one axis has a
    /// stride other than the compact one.
    ///
    /// # Errors
    ///
    /// Returns [`TensorValueViewError`] holding the unchanged value and a
    /// [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::NonContiguousViewAsSlice`] when
    /// the view's strides cannot express the new shape,
    /// [`tenferro_tensor_core::ValidationError::ShapeMismatch`] (whose
    /// [`tenferro_tensor_core::ShapeMismatch::ReshapeElementCount`] source
    /// records the counts) when element counts differ,
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for shape
    /// arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// reshaped view exceeds the backing buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// let (recovered, error) = value.try_reshape_view([3]).unwrap_err().into_parts();
    /// assert_eq!(recovered.into_tensor()?.as_slice::<f64>()?, &[1., 2., 3., 4.]);
    /// assert!(matches!(error, tenferro_tensor::Error::Validation { .. }));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[allow(clippy::result_large_err)]
    pub fn try_reshape_view(
        self,
        shape: impl tenferro_tensor_core::IntoShapeVec,
    ) -> std::result::Result<Self, TensorValueViewError> {
        let shape = shape.into_shape_vec();
        let layout = match reshape_layout_dyn(
            &self.layout,
            &shape,
            tensor_buffer_len(&self.owner),
            "TensorValue::reshape_view",
        ) {
            Ok(layout) => layout,
            Err(error) => return Err(TensorValueViewError::new(self, error)),
        };
        Ok(Self {
            owner: self.owner,
            layout,
        })
    }

    /// Return a metadata-only dynamic-rank reshape of this value.
    ///
    /// The source does not have to be strictly compact. Every axis with an
    /// extent greater than one must have the column-major stride implied by
    /// the axes before it, but the stride of a length-one axis is ignored, and
    /// a source with zero elements always qualifies. The element count of
    /// `shape` must equal the source element count. The result keeps the
    /// source offset and uses compact column-major strides. This is weaker
    /// than the strict check behind `is_col_major_contiguous` and `as_slice`,
    /// which still reject a non-empty source whose length-one axis has a
    /// stride other than the compact one.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::NonContiguousViewAsSlice`] when
    /// the view's strides cannot express the new shape,
    /// [`tenferro_tensor_core::ValidationError::ShapeMismatch`] when element
    /// counts differ, or [`tenferro_tensor_core::ValidationError::IntegerOverflow`]
    /// / [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] for invalid
    /// target-shape arithmetic or bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// let view = value.reshape_view([4])?;
    /// assert_eq!(view.shape(), &[4]);
    /// assert_eq!(view.strides(), &[1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn reshape_view(
        self,
        shape: impl tenferro_tensor_core::IntoShapeVec,
    ) -> crate::Result<Self> {
        self.try_reshape_view(shape).map_err(|error| error.source)
    }

    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`] when a slice
    /// vector does not match the value rank,
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when a bound
    /// or stride cannot be represented or is invalid,
    /// [`tenferro_tensor_core::ValidationError::InvalidSliceStep`] or
    /// [`tenferro_tensor_core::ValidationError::InvalidSliceBounds`] for slice
    /// parameters, [`tenferro_tensor_core::ValidationError::IntegerOverflow`]
    /// for slice arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// result exceeds the backing buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?);
    /// let view = value.slice_view(&tenferro_tensor::SliceConfig {
    ///    starts: vec![0, 1], limits: vec![2, 2], strides: vec![1, 1],
    /// })?;
    /// assert_eq!(view.shape(), &[2, 1]);
    /// assert_eq!(view.offset(), 2);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn slice_view(self, config: &SliceConfig) -> crate::Result<Self> {
        let layout = slice_layout(
            &self.layout,
            config,
            tensor_buffer_len(&self.owner),
            "TensorValue::slice_view",
        )?;
        Ok(Self {
            owner: self.owner,
            layout,
        })
    }

    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`],
    /// [`tenferro_tensor_core::ValidationError::AxisOutOfBounds`], or
    /// [`tenferro_tensor_core::ValidationError::DuplicateAxis`] for invalid
    /// dimension mappings,
    /// [`tenferro_tensor_core::ValidationError::ShapeDataLengthMismatch`] for
    /// incompatible extents,
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// result exceeds the backing buffer, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for layout
    /// arithmetic overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorValue};
    /// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2], vec![3., 4.])?);
    /// let view = value.broadcast_in_dim_view([2, 3], [0])?;
    /// assert_eq!(view.shape(), &[2, 3]);
    /// assert_eq!(view.strides(), &[1, 0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn broadcast_in_dim_view(
        self,
        shape: impl tenferro_tensor_core::IntoShapeVec,
        dims: impl AsRef<[usize]>,
    ) -> crate::Result<Self> {
        let shape = shape.into_shape_vec();
        let layout = self
            .layout
            .broadcast_in_dim_view::<DynRank>(shape, dims, tensor_buffer_len(&self.owner))
            .map_err(|err| tensor_layout_error("TensorValue::broadcast_in_dim_view", err))?;
        Ok(Self {
            owner: self.owner,
            layout,
        })
    }
}
