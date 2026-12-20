//! Read and write inputs of the dtype-erased tensor family.

use crate::memory::{AllocationDomainId, Placement};
use crate::storage::GroupReadView;
use crate::types::erased::broadcast_typed_view;
use crate::types::erased::tensor::tensor_layout;
use crate::types::erased::view::tensor_view_with_layout;
use crate::types::layout::{
    assert_layout_col_major_contiguous, col_major_strides, layout_summary, tensor_layout_error,
};
use crate::types::{
    shape_vec, stride_vec, Host, Representation, Tensor, TensorRead, TensorScalar, TensorView,
    TensorViewMut, TensorWrite, TypedTensor, TypedTensorView, TypedTensorViewMut, TypedTensorWrite,
};
use num_complex::{Complex, Complex32, Complex64};
use tenferro_tensor_core::{DType, DynRank, TensorLayout, TensorRank};

#[cfg(doc)]
use crate::types::TensorValue;
#[cfg(doc)]
use tenferro_tensor_core::ValidationError;

impl<'a, T: 'static, R: TensorRank, D: Representation> TypedTensorView<'a, T, R, D> {
    /// Erase a borrowed view's rank and dtype for session dispatch without
    /// allocating tensor storage or promoting it into an allocation group.
    /// Common ranks use the existing inline shape and stride metadata.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Rank, TypedTensorView};
    /// let data = [1.0_f64, 2.0];
    /// let view = TypedTensorView::<_, Rank<1>>::from_slice_ranked([2], [1], 0, &data)?;
    /// let read = view.into_tensor_read()?;
    /// assert_eq!(read.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Returns [`crate::Error::Validation`] with
    /// [`ValidationError::IntegerOverflow`] for unrepresentable metadata or
    /// [`ValidationError::ViewOutOfBounds`] if the layout leaves its allocation.
    pub fn into_tensor_read(self) -> crate::Result<TensorRead<'a>>
    where
        T: TensorScalar,
    {
        let layout = TensorLayout::<DynRank>::from_parts(
            shape_vec(self.layout.shape()),
            stride_vec(self.layout.strides()),
            self.layout.offset(),
            self.buffer.len(),
        )
        .map_err(|err| tensor_layout_error("TypedTensorView::into_tensor_read", err))?;
        let view = TypedTensorView {
            buffer: self.buffer,
            root: self.root.map(GroupReadView::into_dyn),
            layout,
            placement: self.placement,
            _representation: std::marker::PhantomData,
        };
        Ok(TensorRead::from_view(T::tensor_view(view)))
    }
}

impl<'a, T> TypedTensorWrite<'a, T> {
    /// Create a writable target from an owned typed tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{TypedTensor, TypedTensorWrite};
    ///
    /// let mut tensor = TypedTensor::<f64>::from_vec_col_major(vec![1], vec![0.0])?;
    /// let write = TypedTensorWrite::from_tensor(&mut tensor);
    /// assert!(matches!(write, TypedTensorWrite::Tensor(_)));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn from_tensor(tensor: &'a mut TypedTensor<T>) -> Self {
        Self::Tensor(tensor)
    }

    /// Create a writable target from a mutable typed tensor view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};
    ///
    /// let mut data = [0.0_f64, 1.0];
    /// let view = TypedTensorViewMut::from_col_major(&[2], &mut data)?;
    /// let write = TypedTensorWrite::from_view(view);
    /// assert!(matches!(write, TypedTensorWrite::View(_)));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn from_view(view: TypedTensorViewMut<'a, T>) -> Self {
        Self::View(view)
    }
}

impl<'a, T: TensorScalar> TypedTensorWrite<'a, T> {
    /// Erase the scalar type while preserving the output layout.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TypedTensor, TypedTensorWrite};
    ///
    /// let mut tensor = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![0.0; 2])?;
    /// let write = TypedTensorWrite::from_tensor(&mut tensor).into_tensor_write();
    /// assert_eq!(write.dtype(), DType::F64);
    /// assert_eq!(write.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn into_tensor_write(self) -> TensorWrite<'a> {
        match self {
            Self::Tensor(tensor) => T::tensor_write(tensor),
            Self::View(view) => TensorWrite::from_view(T::tensor_view_mut(view)),
        }
    }
}

impl<'a, T> From<&'a mut TypedTensor<T>> for TypedTensorWrite<'a, T> {
    fn from(tensor: &'a mut TypedTensor<T>) -> Self {
        Self::from_tensor(tensor)
    }
}

impl<'a, T> From<TypedTensorViewMut<'a, T>> for TypedTensorWrite<'a, T> {
    fn from(view: TypedTensorViewMut<'a, T>) -> Self {
        Self::from_view(view)
    }
}

impl<'a> TensorRead<'a> {
    /// Checked narrowing of a read target to a host-marked view.
    ///
    /// This is the boundary a CPU entry point crosses once: an owned tensor is
    /// borrowed without copying, an existing view keeps its layout, and the
    /// result is a [`TensorView<'a, Host>`](TensorView) whose consumers read
    /// host elements without re-checking placement. `op` names the operation
    /// in the error, as the per-entry checks it replaces did.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let host = TensorRead::from_tensor(&tensor).try_host("cholesky")?;
    /// assert_eq!(host.dtype(), DType::F64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::UnsupportedDType`] attributed to `op` for a
    /// tensor built with [`Tensor::external`], which has no preset-scalar view,
    /// and [`crate::Error::RuntimeState`] attributed to `op` when the read
    /// borrows backend (device) storage; download the tensor to host first.
    pub fn try_host(self, op: &'static str) -> crate::Result<TensorView<'a, Host>> {
        let dtype = self.dtype();
        self.tensor_view()
            .ok_or_else(|| {
                crate::Error::unsupported_dtype(
                    op,
                    dtype,
                    "an externally defined payload has no host tensor view",
                )
            })?
            .try_host(op)
    }
}

impl<'a> TensorRead<'a> {
    /// Borrow an owned tensor as a read target without copying it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let read = TensorRead::from_tensor(&tensor);
    /// assert_eq!(read.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn from_tensor(tensor: &'a Tensor) -> Self {
        Self::Tensor(tensor)
    }

    /// Wrap a borrowed dtype-erased view as a read target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{TensorRead, TensorView};
    ///
    /// let read = TensorRead::from_view(TensorView::i32(&[2], &[3, 4])?);
    /// assert_eq!(read.as_slice::<i32>()?, &[3, 4]);
    /// assert!(read.as_tensor().is_none());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[inline]
    pub fn from_view(view: TensorView<'a>) -> Self {
        Self::View(view)
    }

    /// Convert this read target into a dtype-erased tensor view, or `None` when
    /// it borrows a tensor with an externally defined payload.
    ///
    /// Owned tensors are borrowed without copying their storage. Existing
    /// views are returned as is, preserving their layout and placement metadata.
    /// [`TensorView`] has one variant per preset scalar (`F32` ... `C64`) and none
    /// for a caller-owned element type, so a tensor built from
    /// [`Tensor::external`] has no view; read it through
    /// [`Tensor::external_payload`] instead.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DynRank, ErasedHostTensor, Host, Tensor, TensorRead, TypedTensor};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let view = TensorRead::from_tensor(&tensor)
    ///     .tensor_view()
    ///     .ok_or("a preset f64 tensor has a view")?;
    /// assert_eq!(view.shape(), &[2]);
    /// assert_eq!(view.as_slice::<f64>()?, &[1.0, 2.0]);
    ///
    /// let payload = ErasedHostTensor::new(
    ///     TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1.0, 2.0])?,
    /// );
    /// let external = Tensor::external(payload);
    /// assert!(TensorRead::from_tensor(&external).tensor_view().is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn tensor_view(self) -> Option<TensorView<'a>> {
        match self {
            Self::Tensor(tensor) => tensor_view_with_layout(tensor, tensor_layout(tensor)),
            Self::View(view) => Some(view),
        }
    }

    /// Present this read target through `layout` without copying elements.
    ///
    /// An owned preset is borrowed and an existing view keeps its buffer,
    /// retained root and placement; only the layout metadata changes. This is
    /// the primitive a retention handle uses to expose a structural view of a
    /// shared owner (tenferro-rs#2779), and the counterpart of
    /// [`TensorValue::from_parts`] for a borrowed source.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Tensor, TensorLayout, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
    /// let compact = TensorLayout::<DynRank>::compact(vec![2, 2].into_iter().collect())
    ///     .map_err(|err| tenferro_tensor::Error::validation("transpose_view", err))?;
    /// let transposed = compact
    ///     .transpose_view([1, 0])
    ///     .map_err(|err| tenferro_tensor::Error::validation("transpose_view", err))?;
    /// let read = TensorRead::from_tensor(&tensor).with_layout(transposed)?;
    /// assert_eq!(read.shape(), &[2, 2]);
    /// assert_eq!(read.strides()?, vec![2, 1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::UnsupportedDType`] for a caller-owned payload,
    /// which has no borrowed view, or a validation error when `layout` is not a
    /// checked view inside this read's backing storage.
    #[doc(hidden)]
    pub fn with_layout(self, layout: TensorLayout<DynRank>) -> crate::Result<Self> {
        let dtype = self.dtype();
        let view = self.tensor_view().ok_or_else(|| {
            crate::Error::unsupported_dtype(
                "TensorRead::with_layout",
                dtype,
                "a caller-owned payload has no borrowed view",
            )
        })?;
        // Revalidate the requested layout against the borrowed storage: a
        // retention handle builds it from validated metadata, so a rejection
        // here is a construction bug rather than caller input.
        let backing = match &view {
            TensorView::F32(view) => view.backing_len(),
            TensorView::F64(view) => view.backing_len(),
            TensorView::I32(view) => view.backing_len(),
            TensorView::I64(view) => view.backing_len(),
            TensorView::Bool(view) => view.backing_len(),
            TensorView::C32(view) => view.backing_len(),
            TensorView::C64(view) => view.backing_len(),
        };
        TensorLayout::<DynRank>::from_parts(
            shape_vec(layout.shape()),
            stride_vec(layout.strides()),
            layout.offset(),
            backing,
        )
        .map_err(|err| tensor_layout_error("TensorRead::with_layout", err))?;
        Ok(Self::View(match view {
            TensorView::F32(view) => TensorView::F32(view.relayout(layout)),
            TensorView::F64(view) => TensorView::F64(view.relayout(layout)),
            TensorView::I32(view) => TensorView::I32(view.relayout(layout)),
            TensorView::I64(view) => TensorView::I64(view.relayout(layout)),
            TensorView::Bool(view) => TensorView::Bool(view.relayout(layout)),
            TensorView::C32(view) => TensorView::C32(view.relayout(layout)),
            TensorView::C64(view) => TensorView::C64(view.relayout(layout)),
        }))
    }

    /// Build a metadata-only stride-0 broadcast of this read.
    ///
    /// An owned preset is borrowed and an existing view keeps its buffer,
    /// retained root and placement, so the result copies no elements and
    /// allocates no storage. A caller that can consume a read-only operand
    /// should use this instead of the materializing session
    /// `broadcast_in_dim_read`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])?;
    /// let read = TensorRead::from_tensor(&tensor).broadcast_in_dim_view(&[2, 3], &[1])?;
    /// assert_eq!(read.shape(), &[2, 3]);
    /// assert_eq!(read.strides()?, vec![0, 1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::UnsupportedDType`] for a caller-owned payload,
    /// which has no borrowed view, or a validation error when `dims` does not
    /// map this read's layout into `shape`.
    #[doc(hidden)]
    pub fn broadcast_in_dim_view(self, shape: &[usize], dims: &[usize]) -> crate::Result<Self> {
        let dtype = self.dtype();
        let view = self.tensor_view().ok_or_else(|| {
            crate::Error::unsupported_dtype(
                "TensorRead::broadcast_in_dim_view",
                dtype,
                "a caller-owned payload has no borrowed broadcast view",
            )
        })?;
        Ok(Self::View(match view {
            TensorView::F32(view) => TensorView::F32(broadcast_typed_view(view, shape, dims)?),
            TensorView::F64(view) => TensorView::F64(broadcast_typed_view(view, shape, dims)?),
            TensorView::I32(view) => TensorView::I32(broadcast_typed_view(view, shape, dims)?),
            TensorView::I64(view) => TensorView::I64(broadcast_typed_view(view, shape, dims)?),
            TensorView::Bool(view) => TensorView::Bool(broadcast_typed_view(view, shape, dims)?),
            TensorView::C32(view) => TensorView::C32(broadcast_typed_view(view, shape, dims)?),
            TensorView::C64(view) => TensorView::C64(broadcast_typed_view(view, shape, dims)?),
        }))
    }

    /// Borrow this read target as a typed compact host slice without allocation.
    ///
    /// This delegates to [`TensorView::as_slice`]. Cloning a `TensorRead` is a
    /// shallow clone of its borrowed reference or view metadata, so the returned
    /// slice retains the original `'a` storage lifetime and never outlives the
    /// storage borrowed by this read target. This method does not materialize,
    /// transfer, or otherwise canonicalize the input.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::DTypeMismatch`] when `T` does not match the
    /// input dtype, [`ValidationError::NonContiguousViewAsSlice`] for a
    /// noncompact view, a typed runtime-state host-access error for
    /// backend-owned storage, or [`crate::Error::UnsupportedDType`] for a
    /// tensor built with [`Tensor::external`], which has no preset-scalar view.
    /// Backend-owned inputs are never downloaded implicitly.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let read = TensorRead::from_tensor(&tensor);
    /// assert_eq!(read.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn as_slice<T: TensorScalar>(&self) -> crate::Result<&'a [T]> {
        self.clone()
            .tensor_view()
            .ok_or_else(|| {
                crate::Error::unsupported_dtype(
                    "TensorRead::as_slice",
                    self.dtype(),
                    "a caller-owned payload has no preset-scalar host slice; read it through Tensor::external_payload",
                )
            })?
            .as_slice()
    }

    /// Return the element dtype of this read target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![1], vec![1_i64])?;
    /// assert_eq!(TensorRead::from_tensor(&tensor).dtype(), DType::I64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dtype(&self) -> DType {
        match self {
            Self::Tensor(tensor) => tensor.dtype(),
            Self::View(view) => view.dtype(),
        }
    }

    /// Return the logical shape of this read target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])?;
    /// assert_eq!(TensorRead::from_tensor(&tensor).shape(), &[2, 1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Tensor(tensor) => tensor.shape(),
            Self::View(view) => view.shape(),
        }
    }

    /// Return the placement metadata carried by this read target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{MemoryKind, Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// let read = TensorRead::from_tensor(&tensor);
    /// assert_eq!(read.placement().memory_kind, MemoryKind::UnpinnedHost);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn placement(&self) -> &Placement {
        match self {
            Self::Tensor(tensor) => tensor.placement(),
            Self::View(view) => view.placement(),
        }
    }

    /// Return whether this read target borrows host-addressed memory.
    ///
    /// The one host/device answer a CPU entry point needs, decided by the
    /// payload and never by [`Placement::memory_kind`]; it is the same answer
    /// [`Self::try_host`] acts on, and the same one
    /// [`TypedTensor::is_host_memory`] gives for an owner.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// assert!(TensorRead::from_tensor(&tensor).is_host_memory());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_host_memory(&self) -> bool {
        match self {
            Self::Tensor(tensor) => tensor.is_host_memory(),
            Self::View(view) => view.is_host_memory(),
        }
    }

    /// Return the physical backend family of this read target, when backend-owned.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// assert_eq!(TensorRead::from_tensor(&tensor).backend_family(), None);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn backend_family(&self) -> Option<&'static str> {
        match self {
            Self::Tensor(tensor) => match tensor.dtype() {
                // A caller-owned payload is host memory without backend family.
                DType::External(_) => None,
                DType::F32 => tensor.as_typed::<f32>().and_then(|t| t.backend_family()),
                DType::F64 => tensor.as_typed::<f64>().and_then(|t| t.backend_family()),
                DType::I32 => tensor.as_typed::<i32>().and_then(|t| t.backend_family()),
                DType::I64 => tensor.as_typed::<i64>().and_then(|t| t.backend_family()),
                DType::Bool => tensor.as_typed::<bool>().and_then(|t| t.backend_family()),
                DType::C32 => tensor
                    .as_typed::<Complex<f32>>()
                    .and_then(|t| t.backend_family()),
                DType::C64 => tensor
                    .as_typed::<Complex<f64>>()
                    .and_then(|t| t.backend_family()),
            },
            Self::View(view) => view.backend_family(),
        }
    }

    /// Return the shared allocation domain of this read target, when present.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// assert_eq!(TensorRead::from_tensor(&tensor).allocation_domain(), None);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn allocation_domain(&self) -> Option<AllocationDomainId> {
        match self {
            Self::Tensor(tensor) => match tensor.dtype() {
                // A caller-owned payload has no allocation domain.
                DType::External(_) => None,
                DType::F32 => tensor.as_typed::<f32>().and_then(|t| t.allocation_domain()),
                DType::F64 => tensor.as_typed::<f64>().and_then(|t| t.allocation_domain()),
                DType::I32 => tensor.as_typed::<i32>().and_then(|t| t.allocation_domain()),
                DType::I64 => tensor.as_typed::<i64>().and_then(|t| t.allocation_domain()),
                DType::Bool => tensor
                    .as_typed::<bool>()
                    .and_then(|t| t.allocation_domain()),
                DType::C32 => tensor
                    .as_typed::<Complex<f32>>()
                    .and_then(|t| t.allocation_domain()),
                DType::C64 => tensor
                    .as_typed::<Complex<f64>>()
                    .and_then(|t| t.allocation_domain()),
            },
            Self::View(view) => view.allocation_domain(),
        }
    }

    /// Return strides in element units; owned tensors report compact column-major strides.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6])?;
    /// assert_eq!(TensorRead::from_tensor(&tensor).strides()?, vec![1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// column-major stride arithmetic overflows.
    pub fn strides(&self) -> crate::Result<Vec<isize>> {
        match self {
            Self::Tensor(tensor) => Ok(col_major_strides(tensor.shape())?.into_vec()),
            Self::View(view) => Ok(view.strides().to_vec()),
        }
    }

    /// Return the physical element offset; owned tensors always start at `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{TensorRead, TensorView, TypedTensorView};
    ///
    /// let data = [1.0_f64, 2.0, 3.0];
    /// let view = TensorView::F64(TypedTensorView::from_slice(vec![2], vec![1], 1, &data)?);
    /// assert_eq!(TensorRead::from_view(view).offset(), 1);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn offset(&self) -> isize {
        match self {
            Self::Tensor(_) => 0,
            Self::View(view) => view.offset(),
        }
    }

    /// Compute the physical element offset for a logical index.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6])?;
    /// let read = TensorRead::from_tensor(&tensor);
    /// assert_eq!(read.layout_linear_offset(&[1, 2])?, 5);
    /// assert!(read.layout_linear_offset(&[2, 0]).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`] when `indices`
    /// has the wrong rank, [`tenferro_tensor_core::ValidationError::InvalidArgument`]
    /// when an index is outside its axis extent, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when offset
    /// arithmetic overflows.
    pub fn layout_linear_offset(&self, indices: &[usize]) -> crate::Result<usize> {
        match self {
            Self::Tensor(tensor) => tensor.layout_linear_offset(indices),
            Self::View(view) => view.layout_linear_offset(indices),
        }
    }

    /// Return whether this read target is compact column-major.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead, TensorView, TypedTensorView};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert!(TensorRead::from_tensor(&tensor).is_col_major_contiguous()?);
    /// let data = [1.0_f64, 2.0, 3.0];
    /// let strided = TensorView::F64(TypedTensorView::from_slice(vec![2], vec![2], 0, &data)?);
    /// assert!(!TensorRead::from_view(strided).is_col_major_contiguous()?);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows.
    pub fn is_col_major_contiguous(&self) -> crate::Result<bool> {
        match self {
            Self::Tensor(tensor) => tensor.is_col_major_contiguous(),
            Self::View(view) => view.is_col_major_contiguous(),
        }
    }

    /// Return a compact string summary of this read target's layout metadata.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert_eq!(
    ///     TensorRead::from_tensor(&tensor).layout_summary(),
    ///     "shape=[2] strides=[1] offset=0"
    /// );
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn layout_summary(&self) -> String {
        let strides = match self.strides() {
            Ok(strides) => strides,
            Err(err) => return format!("layout unavailable: {err}"),
        };
        layout_summary(self.shape(), &strides, self.offset())
    }

    /// Assert this read target is compact column-major.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead, TensorView, TypedTensorView};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// TensorRead::from_tensor(&tensor).assert_col_major_contiguous()?;
    /// let data = [1.0_f64, 2.0, 3.0];
    /// let strided = TensorView::F64(TypedTensorView::from_slice(vec![2], vec![2], 0, &data)?);
    /// assert!(TensorRead::from_view(strided).assert_col_major_contiguous().is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows, or
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the
    /// view is not compact column-major.
    pub fn assert_col_major_contiguous(&self) -> crate::Result<()> {
        let strides = self.strides()?;
        assert_layout_col_major_contiguous(
            self.is_col_major_contiguous()?,
            self.shape(),
            &strides,
            self.offset(),
            "TensorRead::assert_col_major_contiguous",
        )
    }

    /// Return the borrowed owned tensor, or `None` when this read target is a view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead, TensorView};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// assert!(TensorRead::from_tensor(&tensor).as_tensor().is_some());
    /// assert!(TensorRead::from_view(TensorView::f64(&[1], &[1.0])?).as_tensor().is_none());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn as_tensor(&self) -> Option<&'a Tensor> {
        match self {
            Self::Tensor(tensor) => Some(*tensor),
            Self::View(_) => None,
        }
    }
}

impl<'a> TensorWrite<'a> {
    /// Checked narrowing of a write target to a host-marked mutable view.
    ///
    /// The write counterpart of [`TensorRead::try_host`]: an owned tensor is
    /// borrowed mutably without copying, an existing view keeps its layout, and
    /// the result is a [`TensorViewMut<'a, Host>`](TensorViewMut) whose
    /// consumers write host elements without re-checking placement. `op` names
    /// the operation in the error.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![0.0_f64; 2])?;
    /// let host = TensorWrite::from_tensor(&mut tensor).try_mut_host("solve_read_into")?;
    /// assert_eq!(host.dtype(), DType::F64);
    /// assert_eq!(host.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::UnsupportedDType`] attributed to `op` for a
    /// tensor built with [`Tensor::external`], which has no preset-scalar view,
    /// and [`crate::Error::RuntimeState`] attributed to `op` when the target
    /// borrows backend (device) storage; download the tensor to host first.
    pub fn try_mut_host(self, op: &'static str) -> crate::Result<TensorViewMut<'a, Host>> {
        match self {
            Self::Tensor(tensor) => {
                let dtype = tensor.dtype();
                tensor_view_mut_of(tensor).ok_or_else(|| {
                    crate::Error::unsupported_dtype(
                        op,
                        dtype,
                        "an externally defined payload has no host tensor view",
                    )
                })?
            }
            Self::View(view) => view,
        }
        .try_mut_host(op)
    }
}

/// Mutably borrow an owned tensor as a dtype-erased view, or `None` when it
/// holds an externally defined payload ([`TensorViewMut`] has no arm for it).
fn tensor_view_mut_of(tensor: &mut Tensor) -> Option<TensorViewMut<'_>> {
    Some(match tensor.dtype() {
        DType::F32 => TensorViewMut::F32(tensor.as_typed_mut::<f32>()?.as_view_mut()),
        DType::F64 => TensorViewMut::F64(tensor.as_typed_mut::<f64>()?.as_view_mut()),
        DType::I32 => TensorViewMut::I32(tensor.as_typed_mut::<i32>()?.as_view_mut()),
        DType::I64 => TensorViewMut::I64(tensor.as_typed_mut::<i64>()?.as_view_mut()),
        DType::Bool => TensorViewMut::Bool(tensor.as_typed_mut::<bool>()?.as_view_mut()),
        DType::C32 => TensorViewMut::C32(tensor.as_typed_mut::<Complex32>()?.as_view_mut()),
        DType::C64 => TensorViewMut::C64(tensor.as_typed_mut::<Complex64>()?.as_view_mut()),
        DType::External(_) => return None,
    })
}

impl<'a> TensorWrite<'a> {
    /// Borrow an owned tensor as a writable target without copying it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let write = TensorWrite::from_tensor(&mut tensor);
    /// assert_eq!(write.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn from_tensor(tensor: &'a mut Tensor) -> Self {
        Self::Tensor(tensor)
    }

    /// Wrap a borrowed mutable dtype-erased view as a writable target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorViewMut, TensorWrite};
    ///
    /// let mut data = [1.0_f64, 2.0];
    /// let write = TensorWrite::from_view(TensorViewMut::f64(&[2], &mut data)?);
    /// assert_eq!(write.dtype(), DType::F64);
    /// assert_eq!(write.as_read().as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn from_view(view: TensorViewMut<'a>) -> Self {
        Self::View(view)
    }

    /// Borrow this writable target as a read-only tensor input.
    ///
    /// This is useful for explicit read-modify-write kernels such as
    /// accumulation updates. The returned view borrows through `&self`, so it
    /// cannot outlive the current read-only borrow of the writable target.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?;
    /// let write = TensorWrite::from_tensor(&mut tensor);
    /// let read = write.as_read();
    /// assert_eq!(read.dtype(), DType::F64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn as_read(&self) -> TensorRead<'_> {
        match self {
            Self::Tensor(tensor) => TensorRead::from_tensor(tensor),
            Self::View(view) => TensorRead::from_view(view.as_read_only()),
        }
    }

    /// Return the element dtype of this writable target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![1], vec![1_i32])?;
    /// assert_eq!(TensorWrite::from_tensor(&mut tensor).dtype(), DType::I32);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dtype(&self) -> DType {
        match self {
            Self::Tensor(tensor) => tensor.dtype(),
            Self::View(view) => view.dtype(),
        }
    }

    /// Return the logical shape of this writable target.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])?;
    /// assert_eq!(TensorWrite::from_tensor(&mut tensor).shape(), &[2, 1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Tensor(tensor) => tensor.shape(),
            Self::View(view) => view.shape(),
        }
    }

    /// Return strides in element units; owned tensors report compact column-major strides.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6])?;
    /// assert_eq!(TensorWrite::from_tensor(&mut tensor).strides()?, vec![1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// column-major stride arithmetic overflows.
    pub fn strides(&self) -> crate::Result<Vec<isize>> {
        match self {
            Self::Tensor(tensor) => Ok(col_major_strides(tensor.shape())?.into_vec()),
            Self::View(view) => Ok(view.strides().to_vec()),
        }
    }

    /// Return whether this write target writes host-addressed memory.
    ///
    /// The one host/device answer for an output, decided by the payload and
    /// never by [`Placement::memory_kind`]. It is the same answer
    /// [`Self::try_mut_host`] acts on.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![0.0_f64; 2])?;
    /// assert!(TensorWrite::from_tensor(&mut tensor).is_host_memory());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_host_memory(&self) -> bool {
        match self {
            Self::Tensor(tensor) => tensor.is_host_memory(),
            Self::View(view) => view.is_host_memory(),
        }
    }

    /// Return the physical element offset; owned tensors always start at `0`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{TensorViewMut, TensorWrite, TypedTensorViewMut};
    ///
    /// let mut data = [1.0_f64, 2.0, 3.0];
    /// let view = TensorViewMut::F64(TypedTensorViewMut::from_slice(vec![2], vec![1], 1, &mut data)?);
    /// assert_eq!(TensorWrite::from_view(view).offset(), 1);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn offset(&self) -> isize {
        match self {
            Self::Tensor(_) => 0,
            Self::View(view) => view.offset(),
        }
    }

    /// Compute the physical element offset for a logical index.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2, 3], vec![0.0_f64; 6])?;
    /// let write = TensorWrite::from_tensor(&mut tensor);
    /// assert_eq!(write.layout_linear_offset(&[1, 2])?, 5);
    /// assert!(write.layout_linear_offset(&[0]).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`] when `indices`
    /// has the wrong rank, [`tenferro_tensor_core::ValidationError::InvalidArgument`]
    /// when an index is outside its axis extent, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when offset
    /// arithmetic overflows.
    pub fn layout_linear_offset(&self, indices: &[usize]) -> crate::Result<usize> {
        match self {
            Self::Tensor(tensor) => tensor.layout_linear_offset(indices),
            Self::View(view) => view.layout_linear_offset(indices),
        }
    }

    /// Return whether this writable target is compact column-major.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorViewMut, TensorWrite, TypedTensorViewMut};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert!(TensorWrite::from_tensor(&mut tensor).is_col_major_contiguous()?);
    /// let mut data = [1.0_f64, 2.0, 3.0];
    /// let strided = TensorViewMut::F64(TypedTensorViewMut::from_slice(vec![2], vec![2], 0, &mut data)?);
    /// assert!(!TensorWrite::from_view(strided).is_col_major_contiguous()?);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows.
    pub fn is_col_major_contiguous(&self) -> crate::Result<bool> {
        match self {
            Self::Tensor(tensor) => tensor.is_col_major_contiguous(),
            Self::View(view) => view.is_col_major_contiguous(),
        }
    }

    /// Return whether this write target names storage that is read-only
    /// inside tenferro.
    ///
    /// An owned host tensor is writable; a borrowed device allocation or a
    /// device allocation with an active read-only export is read-only.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![0.0_f64; 2])?;
    /// assert!(!TensorWrite::from_tensor(&mut tensor).is_read_only());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_read_only(&self) -> bool {
        match self {
            Self::Tensor(tensor) => tensor.is_read_only(),
            Self::View(view) => view.is_read_only(),
        }
    }

    /// Refuse a write destination whose storage is read-only inside tenferro.
    ///
    /// This is the one write admission check shared by owned tensors and
    /// views: it returns [`crate::Error::ReadOnlyStorage`] naming `op` before
    /// any write or vendor call.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::ReadOnlyStorage`] when [`Self::is_read_only`]
    /// is true.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![0.0_f64; 2])?;
    /// TensorWrite::from_tensor(&mut tensor).ensure_writable("copy_read_into")?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn ensure_writable(&self, op: &'static str) -> crate::Result<()> {
        if self.is_read_only() {
            Err(crate::Error::read_only_storage(op))
        } else {
            Ok(())
        }
    }

    /// Return a compact string summary of this writable target's layout metadata.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorWrite};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert_eq!(
    ///     TensorWrite::from_tensor(&mut tensor).layout_summary(),
    ///     "shape=[2] strides=[1] offset=0"
    /// );
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn layout_summary(&self) -> String {
        let strides = match self.strides() {
            Ok(strides) => strides,
            Err(err) => return format!("layout unavailable: {err}"),
        };
        layout_summary(self.shape(), &strides, self.offset())
    }

    /// Assert this writable target is compact column-major.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorViewMut, TensorWrite, TypedTensorViewMut};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// TensorWrite::from_tensor(&mut tensor).assert_col_major_contiguous()?;
    /// let mut data = [1.0_f64, 2.0, 3.0];
    /// let strided = TensorViewMut::F64(TypedTensorViewMut::from_slice(vec![2], vec![2], 0, &mut data)?);
    /// assert!(TensorWrite::from_view(strided).assert_col_major_contiguous().is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows, or
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the
    /// view is not compact column-major.
    pub fn assert_col_major_contiguous(&self) -> crate::Result<()> {
        let strides = self.strides()?;
        assert_layout_col_major_contiguous(
            self.is_col_major_contiguous()?,
            self.shape(),
            &strides,
            self.offset(),
            "TensorWrite::assert_col_major_contiguous",
        )
    }
}
