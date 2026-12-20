//! Dtype-erased `TensorView` and `TensorViewMut` methods.

use crate::memory::{AllocationDomainId, Placement};
use crate::types::erased::cast_view_slice;
use crate::types::layout::{assert_layout_col_major_contiguous, layout_summary};
use crate::types::{
    DynamicStorage, Host, HostStorage, Representation, Tensor, TensorScalar, TensorStorageRef,
    TensorView, TensorViewMut, TypedTensor, TypedTensorView, TypedTensorViewMut,
};
use num_complex::{Complex, Complex32, Complex64};
use tenferro_tensor_core::{DType, DynRank, TensorLayout, ValidationError};

// Written by hand because the representation markers are not `Clone`: the
// derive would demand `D: Clone` although no marker value is ever stored.
impl<D: Representation> Clone for TensorView<'_, D> {
    fn clone(&self) -> Self {
        match self {
            Self::F32(view) => Self::F32(view.clone()),
            Self::F64(view) => Self::F64(view.clone()),
            Self::I32(view) => Self::I32(view.clone()),
            Self::I64(view) => Self::I64(view.clone()),
            Self::Bool(view) => Self::Bool(view.clone()),
            Self::C32(view) => Self::C32(view.clone()),
            Self::C64(view) => Self::C64(view.clone()),
        }
    }
}

impl<'a> TensorView<'a> {
    /// Checked narrowing of a dtype-erased view to the host representation.
    ///
    /// See [`TypedTensorView::try_host`]: the narrowing succeeds exactly when
    /// the view borrows host elements, and a consumer of the
    /// `TensorView<'a, Host>` it returns needs no further placement check.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let host = TensorView::f64(&[2], &[1.0, 2.0])?.try_host("example")?;
    /// assert_eq!(host.dtype(), DType::F64);
    /// assert_eq!(host.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] attributed to `op` when the view
    /// borrows backend (device) storage; download the tensor to host first.
    pub fn try_host(self, op: &'static str) -> crate::Result<TensorView<'a, Host>> {
        Ok(map_tensor_view!(self, |view| view.try_host(op)?))
    }
}

impl<'a> TensorView<'a, Host> {
    /// Widen a host-marked view to the runtime union without copying.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let host = TensorView::i32(&[2], &[3, 4])?.try_host("example")?;
    /// let dynamic = host.into_dynamic();
    /// assert_eq!(dynamic.as_slice::<i32>()?, &[3, 4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn into_dynamic(self) -> TensorView<'a> {
        map_tensor_view!(self, |view| view.into_dynamic())
    }

    /// The element dtype of this host view.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let host = TensorView::i64(&[1], &[7])?.try_host("example")?;
    /// assert_eq!(host.dtype(), DType::I64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
            Self::C32(_) => DType::C32,
            Self::C64(_) => DType::C64,
        }
    }

    /// The logical shape of this host view.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TensorView;
    ///
    /// let host = TensorView::f32(&[2], &[1.0, 2.0])?.try_host("example")?;
    /// assert_eq!(host.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(view) => view.shape(),
            Self::F64(view) => view.shape(),
            Self::I32(view) => view.shape(),
            Self::I64(view) => view.shape(),
            Self::Bool(view) => view.shape(),
            Self::C32(view) => view.shape(),
            Self::C64(view) => view.shape(),
        }
    }

    /// Whether the view covers its whole host buffer in compact column-major
    /// order from offset zero, so it reads exactly like an owned tensor.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4])?;
    /// let host = TensorRead::from_tensor(&tensor).try_host("example")?;
    /// assert!(host.is_owned_layout());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_owned_layout(&self) -> bool {
        fn owned<T: 'static>(view: &TypedTensorView<'_, T, DynRank, Host>) -> bool {
            view.offset() == 0
                && view.backing_len() == view.n_elements()
                && matches!(view.is_col_major_contiguous(), Ok(true))
        }
        match self {
            Self::F32(view) => owned(view),
            Self::F64(view) => owned(view),
            Self::I32(view) => owned(view),
            Self::I64(view) => owned(view),
            Self::Bool(view) => owned(view),
            Self::C32(view) => owned(view),
            Self::C64(view) => owned(view),
        }
    }
}

impl<'a> TensorViewMut<'a> {
    /// Checked narrowing of a dtype-erased mutable view to the host
    /// representation.
    ///
    /// See [`TypedTensorViewMut::try_mut_host`]: the narrowing succeeds exactly
    /// when the view borrows host elements, and a consumer of the
    /// `TensorViewMut<'a, Host>` it returns needs no further placement check.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, TensorViewMut};
    ///
    /// let mut data = [1.0_f64, 2.0];
    /// let host = TensorViewMut::f64(&[2], &mut data)?.try_mut_host("example")?;
    /// assert_eq!(host.dtype(), DType::F64);
    /// assert_eq!(host.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] attributed to `op` when the view
    /// borrows backend (device) storage; download the tensor to host first.
    pub fn try_mut_host(self, op: &'static str) -> crate::Result<TensorViewMut<'a, Host>> {
        Ok(map_tensor_view_mut!(self, |view| view.try_mut_host(op)?))
    }
}

impl<'a> TensorViewMut<'a, Host> {
    /// Widen a host-marked mutable view to the runtime union without copying.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TensorViewMut;
    ///
    /// let mut data = [3_i32, 4];
    /// let host = TensorViewMut::i32(&[2], &mut data)?.try_mut_host("example")?;
    /// let dynamic = host.into_dynamic();
    /// assert_eq!(dynamic.as_read_only().as_slice::<i32>()?, &[3, 4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn into_dynamic(self) -> TensorViewMut<'a> {
        map_tensor_view_mut!(self, |view| view.into_dynamic())
    }

    /// The element dtype of this host view.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, TensorViewMut};
    ///
    /// let mut data = [7_i64];
    /// let host = TensorViewMut::i64(&[1], &mut data)?.try_mut_host("example")?;
    /// assert_eq!(host.dtype(), DType::I64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
            Self::C32(_) => DType::C32,
            Self::C64(_) => DType::C64,
        }
    }

    /// The logical shape of this host view.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TensorViewMut;
    ///
    /// let mut data = [1.0_f32, 2.0];
    /// let host = TensorViewMut::f32(&[2], &mut data)?.try_mut_host("example")?;
    /// assert_eq!(host.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(view) => view.shape(),
            Self::F64(view) => view.shape(),
            Self::I32(view) => view.shape(),
            Self::I64(view) => view.shape(),
            Self::Bool(view) => view.shape(),
            Self::C32(view) => view.shape(),
            Self::C64(view) => view.shape(),
        }
    }

    /// The strides of this host view in element units.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TensorViewMut;
    ///
    /// let mut data = [0.0_f64; 6];
    /// let host = TensorViewMut::f64(&[2, 3], &mut data)?.try_mut_host("example")?;
    /// assert_eq!(host.strides(), &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn strides(&self) -> &[isize] {
        match self {
            Self::F32(view) => view.strides(),
            Self::F64(view) => view.strides(),
            Self::I32(view) => view.strides(),
            Self::I64(view) => view.strides(),
            Self::Bool(view) => view.strides(),
            Self::C32(view) => view.strides(),
            Self::C64(view) => view.strides(),
        }
    }
}

/// Borrow `tensor` as a preset-scalar view with `layout`, or `None` for an
/// externally defined payload: `TensorView` has one variant per preset scalar and
/// none for a caller-owned element type, and [`Tensor::external`] is public, so
/// that case is reachable and is answered rather than asserted away (#2486).
pub(in crate::types) fn tensor_view_with_layout(
    tensor: &Tensor,
    layout: TensorLayout<DynRank>,
) -> Option<TensorView<'_>> {
    Some(match tensor.dtype() {
        DType::F32 => TensorView::F32(typed_view_with_layout(
            tensor
                .as_typed::<f32>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm")),
            layout,
        )),
        DType::F64 => TensorView::F64(typed_view_with_layout(
            tensor
                .as_typed::<f64>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm")),
            layout,
        )),
        DType::I32 => TensorView::I32(typed_view_with_layout(
            tensor
                .as_typed::<i32>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm")),
            layout,
        )),
        DType::I64 => TensorView::I64(typed_view_with_layout(
            tensor
                .as_typed::<i64>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm")),
            layout,
        )),
        DType::Bool => TensorView::Bool(typed_view_with_layout(
            tensor
                .as_typed::<bool>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm")),
            layout,
        )),
        DType::C32 => TensorView::C32(typed_view_with_layout(
            tensor
                .as_typed::<Complex<f32>>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm")),
            layout,
        )),
        DType::C64 => TensorView::C64(typed_view_with_layout(
            tensor
                .as_typed::<Complex<f64>>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm")),
            layout,
        )),
        DType::External(_) => return None,
    })
}

fn typed_view_with_layout<T: TensorScalar + 'static>(
    tensor: &TypedTensor<T>,
    layout: TensorLayout<DynRank>,
) -> TypedTensorView<'_, T> {
    match &tensor.storage {
        DynamicStorage::Host(HostStorage { data }) => TypedTensorView {
            buffer: TensorStorageRef::Host(data.as_slice()),
            root: None,
            layout,
            placement: tensor.placement.clone(),
            _representation: std::marker::PhantomData,
        },
        DynamicStorage::Group(core) => {
            let root = core.group.view::<T>().unwrap_or_else(|error| {
                unreachable!("typed tensor group descriptor mismatch: {error}")
            });
            let buffer = if let Some(allocation) = root.backend_allocation() {
                TensorStorageRef::Root(allocation)
            } else {
                TensorStorageRef::Host(tensor.group_host_slice())
            };
            TypedTensorView {
                buffer,
                root: Some(root),
                layout,
                placement: tensor.placement.clone(),
                _representation: std::marker::PhantomData,
            }
        }
    }
}

impl<'a> TensorView<'a> {
    /// Create a dynamic `f32` view over compact column-major host data.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let data = [1.0_f32, 2.0];
    /// let view = TensorView::f32(&[2], &data)?;
    /// assert_eq!(view.dtype(), DType::F32);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for compact
    /// shape or offset arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// compact shape reaches beyond `data`.
    pub fn f32(shape: &'a [usize], data: &'a [f32]) -> crate::Result<Self> {
        Ok(Self::F32(TypedTensorView::from_col_major(shape, data)?))
    }

    /// Create a dynamic `f64` view over compact column-major host data.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let data = [1.0_f64, 2.0];
    /// let view = TensorView::f64(&[2], &data)?;
    /// assert_eq!(view.dtype(), DType::F64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for compact
    /// shape or offset arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// compact shape reaches beyond `data`.
    pub fn f64(shape: &'a [usize], data: &'a [f64]) -> crate::Result<Self> {
        Ok(Self::F64(TypedTensorView::from_col_major(shape, data)?))
    }

    /// Create a dynamic `i64` view over compact column-major host data.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let data = [1_i64, 2];
    /// let view = TensorView::i64(&[2], &data)?;
    /// assert_eq!(view.dtype(), DType::I64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for compact
    /// shape or offset arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// compact shape reaches beyond `data`.
    pub fn i64(shape: &'a [usize], data: &'a [i64]) -> crate::Result<Self> {
        Ok(Self::I64(TypedTensorView::from_col_major(shape, data)?))
    }

    /// Create a dynamic `i32` view over compact column-major host data.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let data = [1_i32, 2];
    /// let view = TensorView::i32(&[2], &data)?;
    /// assert_eq!(view.dtype(), DType::I32);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for compact
    /// shape or offset arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// compact shape reaches beyond `data`.
    pub fn i32(shape: &'a [usize], data: &'a [i32]) -> crate::Result<Self> {
        Ok(Self::I32(TypedTensorView::from_col_major(shape, data)?))
    }

    /// Create a dynamic `bool` view over compact column-major host data.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let data = [true, false];
    /// let view = TensorView::bool(&[2], &data)?;
    /// assert_eq!(view.dtype(), DType::Bool);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for compact
    /// shape or offset arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// compact shape reaches beyond `data`.
    pub fn bool(shape: &'a [usize], data: &'a [bool]) -> crate::Result<Self> {
        Ok(Self::Bool(TypedTensorView::from_col_major(shape, data)?))
    }

    /// Create a dynamic `Complex32` view over compact column-major host data.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex32;
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let data = [Complex32::new(1.0, 2.0)];
    /// let view = TensorView::c32(&[1], &data)?;
    /// assert_eq!(view.dtype(), DType::C32);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for compact
    /// shape or offset arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// compact shape reaches beyond `data`.
    pub fn c32(shape: &'a [usize], data: &'a [Complex32]) -> crate::Result<Self> {
        Ok(Self::C32(TypedTensorView::from_col_major(shape, data)?))
    }

    /// Create a dynamic `Complex64` view over compact column-major host data.
    ///
    /// # Examples
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let data = [Complex64::new(1.0, 2.0)];
    /// let view = TensorView::c64(&[1], &data)?;
    /// assert_eq!(view.dtype(), DType::C64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for compact
    /// shape or offset arithmetic overflow, or
    /// [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`] when the
    /// compact shape reaches beyond `data`.
    pub fn c64(shape: &'a [usize], data: &'a [Complex64]) -> crate::Result<Self> {
        Ok(Self::C64(TypedTensorView::from_col_major(shape, data)?))
    }

    /// Return the element dtype of this borrowed view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorView};
    ///
    /// let view = TensorView::f64(&[2], &[1.0, 2.0])?;
    /// assert_eq!(view.dtype(), DType::F64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
            Self::C32(_) => DType::C32,
            Self::C64(_) => DType::C64,
        }
    }

    /// Return the logical shape of this borrowed view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TensorView;
    ///
    /// let view = TensorView::i32(&[2, 1], &[1, 2])?;
    /// assert_eq!(view.shape(), &[2, 1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(t) => t.shape(),
            Self::F64(t) => t.shape(),
            Self::I32(t) => t.shape(),
            Self::I64(t) => t.shape(),
            Self::Bool(t) => t.shape(),
            Self::C32(t) => t.shape(),
            Self::C64(t) => t.shape(),
        }
    }

    /// Borrow a contiguous host slice when the requested scalar matches this view's dtype.
    ///
    /// Backend buffers and non-contiguous views return an explicit error. No
    /// download or materialization is performed.
    ///
    /// # Errors
    ///
    /// Returns [`ValidationError::DTypeMismatch`] when `T` does not match the
    /// view dtype, [`ValidationError::NonContiguousViewAsSlice`] for a
    /// non-contiguous layout, or [`crate::Error::HostAccess`] for unavailable
    /// backend host access.
    pub fn as_slice<T: TensorScalar>(&self) -> crate::Result<&'a [T]> {
        if self.dtype() != T::dtype() {
            return Err(crate::Error::validation(
                "TensorView::as_slice",
                ValidationError::DTypeMismatch {
                    expected: T::dtype(),
                    actual: self.dtype(),
                },
            ));
        }
        match self {
            Self::F32(view) => cast_view_slice(view.as_slice()?),
            Self::F64(view) => cast_view_slice(view.as_slice()?),
            Self::I32(view) => cast_view_slice(view.as_slice()?),
            Self::I64(view) => cast_view_slice(view.as_slice()?),
            Self::Bool(view) => cast_view_slice(view.as_slice()?),
            Self::C32(view) => cast_view_slice(view.as_slice()?),
            Self::C64(view) => cast_view_slice(view.as_slice()?),
        }
    }

    /// Reinterpret a complex view as its sealed real representation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Complex64, DType, TensorView};
    ///
    /// let data = [Complex64::new(1.0, 2.0)];
    /// let real = TensorView::c64(&[1], &data)?.as_real_view()?;
    /// assert_eq!(real.dtype(), DType::F64);
    /// assert_eq!(real.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Unsupported`] for the wrong dtype pair and
    /// [`ValidationError::InvalidArgument`] or
    /// [`ValidationError::ViewOutOfBounds`] for invalid layout metadata.
    pub fn as_real_view(&self) -> crate::Result<Self> {
        match self {
            Self::C32(t) => t.as_real_view().map(Self::F32),
            Self::C64(t) => t.as_real_view().map(Self::F64),
            _ => Err(crate::Error::unsupported(
                "TensorView::as_real_view",
                "only complex views have a sealed real representation",
            )),
        }
    }

    /// Reinterpret a real view as its sealed complex representation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Complex64, DType, TensorView};
    ///
    /// let data = [1.0_f64, 2.0];
    /// let complex = TensorView::f64(&[2, 1], &data)?.as_complex_view()?;
    /// assert_eq!(complex.dtype(), DType::C64);
    /// assert_eq!(complex.as_slice::<Complex64>()?, &[Complex64::new(1.0, 2.0)]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Unsupported`] for the wrong dtype pair and
    /// [`ValidationError::InvalidArgument`] or
    /// [`ValidationError::ViewOutOfBounds`] for invalid layout metadata.
    pub fn as_complex_view(&self) -> crate::Result<Self> {
        match self {
            Self::F32(t) => t.as_complex_view().map(Self::C32),
            Self::F64(t) => t.as_complex_view().map(Self::C64),
            _ => Err(crate::Error::unsupported(
                "TensorView::as_complex_view",
                "only real views have a sealed complex representation",
            )),
        }
    }

    /// Return the placement metadata carried by this borrowed view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{MemoryKind, TensorView};
    ///
    /// let view = TensorView::f64(&[1], &[1.0])?;
    /// assert_eq!(view.placement().memory_kind, MemoryKind::UnpinnedHost);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn placement(&self) -> &Placement {
        match self {
            Self::F32(t) => t.placement(),
            Self::F64(t) => t.placement(),
            Self::I32(t) => t.placement(),
            Self::I64(t) => t.placement(),
            Self::Bool(t) => t.placement(),
            Self::C32(t) => t.placement(),
            Self::C64(t) => t.placement(),
        }
    }

    /// Return the physical backend family, when this view is backend-owned.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TensorView;
    ///
    /// let view = TensorView::f64(&[1], &[1.0])?;
    /// assert_eq!(view.backend_family(), None);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn backend_family(&self) -> Option<&'static str> {
        match self {
            Self::F32(t) => t.backend_family(),
            Self::F64(t) => t.backend_family(),
            Self::I32(t) => t.backend_family(),
            Self::I64(t) => t.backend_family(),
            Self::Bool(t) => t.backend_family(),
            Self::C32(t) => t.backend_family(),
            Self::C64(t) => t.backend_family(),
        }
    }

    /// Return whether this view borrows host-addressed memory.
    ///
    /// See [`TypedTensorView::is_host_memory`]; the borrowed payload answers,
    /// not the placement label.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TensorView;
    ///
    /// let view = TensorView::f64(&[1], &[1.0])?;
    /// assert!(view.is_host_memory());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_host_memory(&self) -> bool {
        match self {
            Self::F32(t) => t.is_host_memory(),
            Self::F64(t) => t.is_host_memory(),
            Self::I32(t) => t.is_host_memory(),
            Self::I64(t) => t.is_host_memory(),
            Self::Bool(t) => t.is_host_memory(),
            Self::C32(t) => t.is_host_memory(),
            Self::C64(t) => t.is_host_memory(),
        }
    }

    /// Return the shared allocation domain, when this view has one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TensorView;
    ///
    /// let view = TensorView::f64(&[1], &[1.0])?;
    /// assert_eq!(view.allocation_domain(), None);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn allocation_domain(&self) -> Option<AllocationDomainId> {
        match self {
            Self::F32(t) => t.allocation_domain(),
            Self::F64(t) => t.allocation_domain(),
            Self::I32(t) => t.allocation_domain(),
            Self::I64(t) => t.allocation_domain(),
            Self::Bool(t) => t.allocation_domain(),
            Self::C32(t) => t.allocation_domain(),
            Self::C64(t) => t.allocation_domain(),
        }
    }

    /// Return the backing-storage length of this view in elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TensorView;
    ///
    /// let data = [0.0_f64; 6];
    /// let view = TensorView::f64(&[2, 3], &data)?;
    /// assert_eq!(view.backing_len(), 6);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[doc(hidden)]
    pub fn backing_len(&self) -> usize {
        match self {
            Self::F32(t) => t.backing_len(),
            Self::F64(t) => t.backing_len(),
            Self::I32(t) => t.backing_len(),
            Self::I64(t) => t.backing_len(),
            Self::Bool(t) => t.backing_len(),
            Self::C32(t) => t.backing_len(),
            Self::C64(t) => t.backing_len(),
        }
    }

    /// Return strides in element units.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TensorView;
    ///
    /// let data = [0.0_f64; 6];
    /// let view = TensorView::f64(&[2, 3], &data)?;
    /// assert_eq!(view.strides(), &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn strides(&self) -> &[isize] {
        match self {
            Self::F32(t) => t.strides(),
            Self::F64(t) => t.strides(),
            Self::I32(t) => t.strides(),
            Self::I64(t) => t.strides(),
            Self::Bool(t) => t.strides(),
            Self::C32(t) => t.strides(),
            Self::C64(t) => t.strides(),
        }
    }

    /// Return the physical element offset.
    pub fn offset(&self) -> isize {
        match self {
            Self::F32(t) => t.offset(),
            Self::F64(t) => t.offset(),
            Self::I32(t) => t.offset(),
            Self::I64(t) => t.offset(),
            Self::Bool(t) => t.offset(),
            Self::C32(t) => t.offset(),
            Self::C64(t) => t.offset(),
        }
    }

    /// Compute the physical element offset for a logical index.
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
            Self::F32(t) => t.layout_linear_offset(indices),
            Self::F64(t) => t.layout_linear_offset(indices),
            Self::I32(t) => t.layout_linear_offset(indices),
            Self::I64(t) => t.layout_linear_offset(indices),
            Self::Bool(t) => t.layout_linear_offset(indices),
            Self::C32(t) => t.layout_linear_offset(indices),
            Self::C64(t) => t.layout_linear_offset(indices),
        }
    }

    /// Return whether this view is compact column-major.
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows.
    pub fn is_col_major_contiguous(&self) -> crate::Result<bool> {
        match self {
            Self::F32(t) => t.is_col_major_contiguous(),
            Self::F64(t) => t.is_col_major_contiguous(),
            Self::I32(t) => t.is_col_major_contiguous(),
            Self::I64(t) => t.is_col_major_contiguous(),
            Self::Bool(t) => t.is_col_major_contiguous(),
            Self::C32(t) => t.is_col_major_contiguous(),
            Self::C64(t) => t.is_col_major_contiguous(),
        }
    }

    /// Return a compact string summary of this view's layout metadata.
    pub fn layout_summary(&self) -> String {
        layout_summary(self.shape(), self.strides(), self.offset())
    }

    /// Assert this view is compact column-major.
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows, or
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the
    /// view is not compact column-major.
    pub fn assert_col_major_contiguous(&self) -> crate::Result<()> {
        assert_layout_col_major_contiguous(
            self.is_col_major_contiguous()?,
            self.shape(),
            self.strides(),
            self.offset(),
            "TensorView::assert_col_major_contiguous",
        )
    }

    /// Explicitly duplicate a compact host view into a fresh tensor.
    ///
    /// Backend views and non-contiguous layouts return a typed error; this
    /// operation never downloads or silently canonicalizes a view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{TensorView, TypedTensorView};
    ///
    /// let data = [1_i32, 2];
    /// let view = TensorView::I32(TypedTensorView::from_slice(vec![2], vec![1], 0, &data)?);
    /// let copy = view.duplicate()?;
    /// assert_eq!(copy.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::HostAccess`] for backend-owned views,
    /// [`ValidationError::NonContiguousViewAsSlice`] for non-contiguous views,
    /// or [`ValidationError::InvalidArgument`] for invalid layout metadata.
    pub fn duplicate(&self) -> crate::Result<Tensor> {
        fn duplicate_typed<T: TensorScalar>(
            view: &TypedTensorView<'_, T>,
        ) -> crate::Result<TypedTensor<T>> {
            let mut tensor = TypedTensor::<T>::from_vec_col_major(
                view.shape().to_vec(),
                view.as_slice()?.to_vec(),
            )?;
            tensor.set_placement(view.placement().clone())?;
            Ok(tensor)
        }

        match self {
            Self::F32(view) => duplicate_typed(view).map(Tensor::from_typed),
            Self::F64(view) => duplicate_typed(view).map(Tensor::from_typed),
            Self::I32(view) => duplicate_typed(view).map(Tensor::from_typed),
            Self::I64(view) => duplicate_typed(view).map(Tensor::from_typed),
            Self::Bool(view) => duplicate_typed(view).map(Tensor::from_typed),
            Self::C32(view) => duplicate_typed(view).map(Tensor::from_typed),
            Self::C64(view) => duplicate_typed(view).map(Tensor::from_typed),
        }
    }
}

macro_rules! tensor_view_mut_constructor {
    ($name:ident, $variant:ident, $scalar:ty) => {
        /// Create a dynamic mutable view over compact column-major host data.
        ///
        /// # Errors
        ///
        /// Returns [`crate::Error::Validation`] with
        /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
        /// compact layout arithmetic overflows, or
        /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the
        /// requested shape exceeds `data`.
        pub fn $name(shape: &'a [usize], data: &'a mut [$scalar]) -> crate::Result<Self> {
            Ok(Self::$variant(TypedTensorViewMut::from_col_major(
                shape, data,
            )?))
        }
    };
}

impl<'a> TensorViewMut<'a> {
    tensor_view_mut_constructor!(f32, F32, f32);
    tensor_view_mut_constructor!(f64, F64, f64);
    tensor_view_mut_constructor!(i32, I32, i32);
    tensor_view_mut_constructor!(i64, I64, i64);
    tensor_view_mut_constructor!(bool, Bool, bool);
    tensor_view_mut_constructor!(c32, C32, Complex32);
    tensor_view_mut_constructor!(c64, C64, Complex64);

    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::Bool(_) => DType::Bool,
            Self::C32(_) => DType::C32,
            Self::C64(_) => DType::C64,
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Self::F32(t) => t.shape(),
            Self::F64(t) => t.shape(),
            Self::I32(t) => t.shape(),
            Self::I64(t) => t.shape(),
            Self::Bool(t) => t.shape(),
            Self::C32(t) => t.shape(),
            Self::C64(t) => t.shape(),
        }
    }

    /// Return strides in element units.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TensorViewMut;
    ///
    /// let mut data = [0.0_f64; 6];
    /// let view = TensorViewMut::f64(&[2, 3], &mut data)?;
    /// assert_eq!(view.strides(), &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn strides(&self) -> &[isize] {
        match self {
            Self::F32(t) => t.strides(),
            Self::F64(t) => t.strides(),
            Self::I32(t) => t.strides(),
            Self::I64(t) => t.strides(),
            Self::Bool(t) => t.strides(),
            Self::C32(t) => t.strides(),
            Self::C64(t) => t.strides(),
        }
    }

    pub fn offset(&self) -> isize {
        match self {
            Self::F32(t) => t.offset(),
            Self::F64(t) => t.offset(),
            Self::I32(t) => t.offset(),
            Self::I64(t) => t.offset(),
            Self::Bool(t) => t.offset(),
            Self::C32(t) => t.offset(),
            Self::C64(t) => t.offset(),
        }
    }

    /// Return whether this mutable view writes host-addressed memory.
    ///
    /// See [`TypedTensorViewMut::is_host_memory`]; it is the same answer
    /// [`Self::try_mut_host`] acts on.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TensorViewMut;
    ///
    /// let mut data = [1.0_f64, 2.0];
    /// let view = TensorViewMut::f64(&[2], &mut data)?;
    /// assert!(view.is_host_memory());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_host_memory(&self) -> bool {
        match self {
            Self::F32(t) => t.is_host_memory(),
            Self::F64(t) => t.is_host_memory(),
            Self::I32(t) => t.is_host_memory(),
            Self::I64(t) => t.is_host_memory(),
            Self::Bool(t) => t.is_host_memory(),
            Self::C32(t) => t.is_host_memory(),
            Self::C64(t) => t.is_host_memory(),
        }
    }

    /// Return whether this mutable view's backend storage is read-only inside
    /// tenferro.
    pub(crate) fn is_read_only(&self) -> bool {
        match self {
            Self::F32(t) => crate::memory::storage_is_read_only(t.backend_buffer()),
            Self::F64(t) => crate::memory::storage_is_read_only(t.backend_buffer()),
            Self::I32(t) => crate::memory::storage_is_read_only(t.backend_buffer()),
            Self::I64(t) => crate::memory::storage_is_read_only(t.backend_buffer()),
            Self::Bool(t) => crate::memory::storage_is_read_only(t.backend_buffer()),
            Self::C32(t) => crate::memory::storage_is_read_only(t.backend_buffer()),
            Self::C64(t) => crate::memory::storage_is_read_only(t.backend_buffer()),
        }
    }

    /// Compute the physical element offset for a logical index.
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
            Self::F32(t) => t.layout_linear_offset(indices),
            Self::F64(t) => t.layout_linear_offset(indices),
            Self::I32(t) => t.layout_linear_offset(indices),
            Self::I64(t) => t.layout_linear_offset(indices),
            Self::Bool(t) => t.layout_linear_offset(indices),
            Self::C32(t) => t.layout_linear_offset(indices),
            Self::C64(t) => t.layout_linear_offset(indices),
        }
    }

    /// Return whether this view is compact column-major.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows.
    pub fn is_col_major_contiguous(&self) -> crate::Result<bool> {
        match self {
            Self::F32(t) => t.is_col_major_contiguous(),
            Self::F64(t) => t.is_col_major_contiguous(),
            Self::I32(t) => t.is_col_major_contiguous(),
            Self::I64(t) => t.is_col_major_contiguous(),
            Self::Bool(t) => t.is_col_major_contiguous(),
            Self::C32(t) => t.is_col_major_contiguous(),
            Self::C64(t) => t.is_col_major_contiguous(),
        }
    }

    pub fn layout_summary(&self) -> String {
        layout_summary(self.shape(), self.strides(), self.offset())
    }

    /// Assert this view is compact column-major.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows, or
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the
    /// view is not compact column-major.
    pub fn assert_col_major_contiguous(&self) -> crate::Result<()> {
        assert_layout_col_major_contiguous(
            self.is_col_major_contiguous()?,
            self.shape(),
            self.strides(),
            self.offset(),
            "TensorViewMut::assert_col_major_contiguous",
        )
    }

    /// Explicitly duplicate the compact host data visible through this
    /// mutable view into a new tensor owner.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{TensorViewMut, TypedTensorViewMut};
    ///
    /// let mut data = [1_i32, 2];
    /// let view = TensorViewMut::I32(TypedTensorViewMut::from_slice(
    ///     vec![2], vec![1], 0, &mut data,
    /// )?);
    /// let copy = view.duplicate()?;
    /// assert_eq!(copy.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::HostAccess`] for backend-owned views,
    /// [`ValidationError::NonContiguousViewAsSlice`] for non-contiguous views,
    /// or [`ValidationError::InvalidArgument`] for invalid layout metadata.
    pub fn duplicate(&self) -> crate::Result<Tensor> {
        self.as_read_only().duplicate()
    }

    /// Borrow this mutable view as a read-only dtype-erased view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TensorViewMut;
    ///
    /// let mut data = [1.0_f64, 2.0];
    /// let view = TensorViewMut::f64(&[2], &mut data)?;
    /// assert_eq!(view.as_read_only().as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn as_read_only(&self) -> TensorView<'_> {
        match self {
            Self::F32(t) => TensorView::F32(t.as_read_only()),
            Self::F64(t) => TensorView::F64(t.as_read_only()),
            Self::I32(t) => TensorView::I32(t.as_read_only()),
            Self::I64(t) => TensorView::I64(t.as_read_only()),
            Self::Bool(t) => TensorView::Bool(t.as_read_only()),
            Self::C32(t) => TensorView::C32(t.as_read_only()),
            Self::C64(t) => TensorView::C64(t.as_read_only()),
        }
    }
}
