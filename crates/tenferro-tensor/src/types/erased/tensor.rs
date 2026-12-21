//! Owned dtype-erased `Tensor` methods and conversions.

use crate::error::ReinterpretError;
use crate::memory::Placement;
use crate::storage::{AllocationGroup, AllocationSlot, DescriptorSlot};
use crate::types::layout::{
    assert_layout_col_major_contiguous, checked_view_offset_result, layout_summary,
};
use crate::types::typed::group_owner::host_metadata;
use crate::types::{erased_host, layout};
use crate::types::{
    row_major_reorder, shape_vec, stride_vec, strides_are_col_major_compact, DynamicStorage,
    GroupStorage, OwnedTensorGroup, PresetTensor, Tensor, TensorPayload, TensorScalar, TensorView,
    TensorViewMut, TypedTensor,
};
use num_complex::{Complex, Complex32, Complex64};
use std::any::Any;
use std::marker::PhantomData;
use tenferro_tensor_core::{DType, DynRank, TensorLayout};

#[cfg(doc)]
use crate::types::TensorRead;
#[cfg(doc)]
use tenferro_tensor_core::ValidationError;

impl Tensor {
    /// Carry an externally defined scalar as a caller-owned payload.
    ///
    /// The payload keeps its own element type and is recovered by that type, so no
    /// bytes are reinterpreted. Placement defaults to unpinned host memory, which
    /// is where a caller-owned payload lives.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, Tensor};
    /// use tenferro_tensor::{DynRank, ErasedHostTensor, Host, TypedTensor};
    ///
    /// let payload = ErasedHostTensor::new(
    ///     TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![1.0_f64])?,
    /// );
    /// let element = payload.element_type_id();
    /// let tensor = Tensor::external(payload);
    /// assert_eq!(tensor.dtype(), DType::External(element));
    /// assert_eq!(tensor.shape(), &[1]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[must_use]
    pub fn external(payload: erased_host::ErasedHostTensor) -> Self {
        Self {
            payload: TensorPayload::External(payload, Placement::default()),
        }
    }

    /// Build a tensor from a typed one, without naming its variant.
    ///
    /// A call site that constructs a tensor from a typed tensor should use this rather than a variant, so
    /// that changing how the erased representation is stored changes this function and not its 1290 call
    /// sites. The variants remain until the removal's last step, so both forms currently produce the same
    /// value.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let typed = tensor.into_typed::<f64>().unwrap();
    /// let rebuilt = Tensor::from_typed(typed);
    /// assert_eq!(rebuilt.as_typed::<f64>().unwrap().shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[must_use]
    pub fn from_typed<T: TensorScalar>(typed: TypedTensor<T>) -> Self {
        T::typed_tensor_into_tensor(typed)
    }

    /// Borrow the erased payload of an externally defined tensor.
    ///
    /// This is the counterpart of [`Tensor::external`] for dispatch: a table that matches on
    /// [`Tensor::dtype`] reaches the externally defined tag and needs the payload that tag stands
    /// for, just as the typed tags reach theirs through [`Tensor::as_typed`]. Every other tag
    /// returns `None`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    /// use tenferro_tensor::{DynRank, ErasedHostTensor, Host, TypedTensor};
    ///
    /// let payload = ErasedHostTensor::new(
    ///     TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![1.0_f64])?,
    /// );
    /// let tensor = Tensor::external(payload);
    /// assert!(tensor.external_payload().is_some());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[must_use]
    pub fn external_payload(&self) -> Option<&erased_host::ErasedHostTensor> {
        match &self.payload {
            TensorPayload::External(payload, _) => Some(payload),
            TensorPayload::Native(_) => None,
        }
    }

    /// Carry an externally defined payload with an explicit placement.
    ///
    /// [`Tensor::external`] defaults the placement to unpinned host memory, which is where
    /// a caller-owned payload normally lives; this entry point is for a caller that knows
    /// the placement it wants.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Placement, Tensor};
    /// use tenferro_tensor::{DynRank, ErasedHostTensor, Host, TypedTensor};
    ///
    /// let payload = ErasedHostTensor::new(
    ///     TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![1.0_f64])?,
    /// );
    /// let tensor = Tensor::external_with_placement(payload, Placement::default());
    /// assert!(tensor.external_payload().is_some());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[must_use]
    pub fn external_with_placement(
        payload: erased_host::ErasedHostTensor,
        placement: Placement,
    ) -> Self {
        Self {
            payload: TensorPayload::External(payload, placement),
        }
    }

    /// Mutably borrow the erased payload of an externally defined tensor.
    ///
    /// The counterpart of [`Tensor::external_payload`] for callers that update the payload
    /// in place, such as a mutation test that checks the copy boundary.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    /// use tenferro_tensor::{DynRank, ErasedHostTensor, Host, TypedTensor};
    ///
    /// let mut tensor = Tensor::external(ErasedHostTensor::new(
    ///     TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![1.0_f64])?,
    /// ));
    /// assert!(tensor.external_payload_mut().is_some());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[must_use]
    pub fn external_payload_mut(&mut self) -> Option<&mut erased_host::ErasedHostTensor> {
        match &mut self.payload {
            TensorPayload::External(payload, _) => Some(payload),
            TensorPayload::Native(_) => None,
        }
    }

    /// Relabel this owned host tensor's shape in place, without copying.
    ///
    /// An owned tensor is compact column-major, so a reshape with an equal
    /// element count only changes metadata. Returns `false`, leaving the tensor
    /// unchanged, for a backend-resident tensor, an externally defined payload
    /// or a mismatched element count, so the caller can fall back to a copying
    /// reshape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut tensor =
    ///     Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    /// assert!(tensor.try_reshape_in_place(&[6]));
    /// assert_eq!(tensor.shape(), &[6]);
    /// assert_eq!(tensor.as_slice::<f64>()?, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    /// assert!(!tensor.try_reshape_in_place(&[7]));
    /// assert_eq!(tensor.shape(), &[6]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn try_reshape_in_place(&mut self, shape: &[usize]) -> bool {
        match &mut self.payload {
            TensorPayload::Native(preset) => match preset {
                PresetTensor::F32(t) => t.try_reshape_in_place(shape),
                PresetTensor::F64(t) => t.try_reshape_in_place(shape),
                PresetTensor::I32(t) => t.try_reshape_in_place(shape),
                PresetTensor::I64(t) => t.try_reshape_in_place(shape),
                PresetTensor::Bool(t) => t.try_reshape_in_place(shape),
                PresetTensor::C32(t) => t.try_reshape_in_place(shape),
                PresetTensor::C64(t) => t.try_reshape_in_place(shape),
            },
            TensorPayload::External(..) => false,
        }
    }

    pub(crate) fn into_group_parts(self) -> (AllocationGroup, DescriptorSlot) {
        match self.payload {
            TensorPayload::Native(preset) => with_preset!(preset, |typed| typed.into_group_parts()),
            // INVARIANT: a caller-owned payload has no allocation group.
            TensorPayload::External(..) => {
                unreachable!("an externally defined payload has no allocation group")
            }
        }
    }
}

/// Copy a value's backing storage into a fresh owned tensor carrying `layout`.
///
/// A value layout is relative to its owner's backing root. For a plain compact
/// owner that root is the owner itself, and [`TypedTensor::duplicate`] is
/// enough. A root-preserving extraction (#2023) exports only its descriptor
/// extent over a wider root, so the copy has to carry the root and be rebased
/// onto the same descriptor layout.
pub(in crate::types) fn duplicate_backing_storage(tensor: &Tensor) -> crate::Result<Tensor> {
    fn typed<T: TensorScalar>(tensor: &TypedTensor<T>) -> crate::Result<Tensor> {
        // The owner's descriptor, not the outer value layout: the copy is an
        // owner of the same kind, and a value layout may be a strided view over
        // it that the owner must not adopt.
        let layout = tensor.physical_layout();
        // `as_view().host_storage()` reports the whole root for a host owner
        // (including one produced by an owning reinterpretation) and refuses a
        // backend owner, which `buffer()` cannot express.
        let root = tensor.as_view().host_storage()?.to_vec();
        let op = "TensorValue::duplicate";
        let (group, slot) =
            AllocationGroup::from_host_vec::<T, DynRank>(shape_vec(&[root.len()]), root)
                .map_err(|error| crate::Error::runtime_state_source(op, error))?;
        let group = group
            .update_descriptor_layout(
                slot,
                layout.shape().to_vec(),
                layout.strides().to_vec(),
                layout.offset(),
            )
            .map_err(|(_, error)| crate::Error::runtime_state_source(op, error))?;
        let allocation = group
            .allocation_index(slot)
            .unwrap_or_else(|_| unreachable!("the duplicate group carries a live descriptor"));
        let descriptor_layout = group
            .descriptor_layout(slot)
            .unwrap_or_else(|| unreachable!("the duplicate group carries a live descriptor"));
        let placement = tensor.placement().clone();
        Ok(tensor_from_group(
            group,
            slot,
            allocation,
            T::dtype(),
            descriptor_layout,
            placement,
        ))
    }

    match &tensor.payload {
        // A caller-owned payload keeps its existing duplication route: it has no
        // allocation group to rebuild.
        TensorPayload::External(..) => tensor.duplicate(),
        TensorPayload::Native(preset) => with_preset!(preset, |inner| typed(inner)),
    }
}

/// Return the physical layout a tensor's own storage presents.
#[doc(hidden)]
pub fn tensor_layout(tensor: &Tensor) -> TensorLayout<DynRank> {
    match &tensor.payload {
        // A caller-owned payload carries its own view layout, so strides and offset
        // come from the payload rather than from a compact assumption.
        TensorPayload::External(payload, _) => TensorLayout::<DynRank>::from_parts(
            shape_vec(payload.shape()),
            stride_vec(payload.strides()),
            payload.offset(),
            payload.payload_element_count(),
        )
        .unwrap_or_else(|_| {
            // INVARIANT: a payload is built from a validated host tensor, and the
            // only layout change is a permutation, so its strides stay inside the
            // payload it was created from and this construction cannot fail.
            unreachable!("a validated payload yields a layout inside its own storage")
        }),
        TensorPayload::Native(preset) => with_preset!(preset, |typed| typed.physical_layout()),
    }
}

pub(in crate::types) fn tensor_buffer_len(tensor: &Tensor) -> usize {
    match &tensor.payload {
        // A caller-owned payload stores its element count directly.
        TensorPayload::External(payload, _) => payload.element_count(),
        TensorPayload::Native(preset) => with_preset!(preset, |typed| typed.buffer_len()),
    }
}

/// Wrap an `f64` [`TypedTensor`] into the corresponding [`Tensor`] variant.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{Tensor, TypedTensor};
///
/// let typed = TypedTensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
/// let tensor: Tensor = typed.into();
/// assert_eq!(tensor.shape(), &[2]);
/// ```
impl From<TypedTensor<f64>> for Tensor {
    fn from(t: TypedTensor<f64>) -> Self {
        Tensor::from_typed(t)
    }
}

/// Wrap an `f32` [`TypedTensor`] into the corresponding [`Tensor`] variant.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{Tensor, TypedTensor};
///
/// let typed = TypedTensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0]).unwrap();
/// let tensor: Tensor = typed.into();
/// assert_eq!(tensor.shape(), &[2]);
/// ```
impl From<TypedTensor<f32>> for Tensor {
    fn from(t: TypedTensor<f32>) -> Self {
        Tensor::from_typed(t)
    }
}

/// Wrap an `i64` [`TypedTensor`] into the corresponding [`Tensor`] variant.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DType, Tensor, TypedTensor};
///
/// let typed = TypedTensor::from_vec_col_major(vec![2], vec![1_i64, 2]).unwrap();
/// let tensor: Tensor = typed.into();
/// assert_eq!(tensor.dtype(), DType::I64);
/// assert_eq!(tensor.shape(), &[2]);
/// ```
impl From<TypedTensor<i64>> for Tensor {
    fn from(t: TypedTensor<i64>) -> Self {
        Tensor::from_typed(t)
    }
}

/// Wrap an `i32` [`TypedTensor`] into the corresponding [`Tensor`] variant.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DType, Tensor, TypedTensor};
///
/// let typed = TypedTensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap();
/// let tensor: Tensor = typed.into();
/// assert_eq!(tensor.dtype(), DType::I32);
/// assert_eq!(tensor.shape(), &[2]);
/// ```
impl From<TypedTensor<i32>> for Tensor {
    fn from(t: TypedTensor<i32>) -> Self {
        Tensor::from_typed(t)
    }
}

/// Wrap a `bool` [`TypedTensor`] into the corresponding [`Tensor`] variant.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DType, Tensor, TypedTensor};
///
/// let typed = TypedTensor::from_vec_col_major(vec![2], vec![true, false]).unwrap();
/// let tensor: Tensor = typed.into();
/// assert_eq!(tensor.dtype(), DType::Bool);
/// assert_eq!(tensor.shape(), &[2]);
/// ```
impl From<TypedTensor<bool>> for Tensor {
    fn from(t: TypedTensor<bool>) -> Self {
        Tensor::from_typed(t)
    }
}

/// Wrap a [`Complex64`] [`TypedTensor`] into the corresponding [`Tensor`]
/// variant.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use tenferro_tensor::{Tensor, TypedTensor};
///
/// let typed = TypedTensor::from_vec_col_major(
///     vec![1],
///     vec![Complex64::new(1.0, 2.0)],
/// ).unwrap();
/// let tensor: Tensor = typed.into();
/// assert_eq!(tensor.shape(), &[1]);
/// ```
impl From<TypedTensor<Complex<f64>>> for Tensor {
    fn from(t: TypedTensor<Complex<f64>>) -> Self {
        Tensor::from_typed(t)
    }
}

/// Wrap a [`Complex32`] [`TypedTensor`] into the corresponding [`Tensor`]
/// variant.
///
/// # Examples
///
/// ```
/// use num_complex::Complex32;
/// use tenferro_tensor::{Tensor, TypedTensor};
///
/// let typed = TypedTensor::from_vec_col_major(
///     vec![1],
///     vec![Complex32::new(1.0, 2.0)],
/// ).unwrap();
/// let tensor: Tensor = typed.into();
/// assert_eq!(tensor.shape(), &[1]);
/// ```
impl From<TypedTensor<Complex<f32>>> for Tensor {
    fn from(t: TypedTensor<Complex<f32>>) -> Self {
        Tensor::from_typed(t)
    }
}

impl Tensor {
    /// Borrow a complex tensor as its sealed interleaved real representation.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Unsupported`] for a non-complex dtype and
    /// [`ValidationError::ViewOutOfBounds`] or
    /// [`ValidationError::InvalidArgument`] for invalid layout metadata.
    pub fn as_real_view(&self) -> crate::Result<TensorView<'_>> {
        match self.dtype() {
            DType::C32 => self
                .as_typed::<Complex<f32>>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm"))
                .as_real_view()
                .map(TensorView::F32),
            DType::C64 => self
                .as_typed::<Complex<f64>>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm"))
                .as_real_view()
                .map(TensorView::F64),
            other => Err(crate::Error::unsupported_dtype_conversion(
                "Tensor::as_real_view",
                other,
                DType::F32,
                "only complex tensors have a sealed real representation view",
            )),
        }
    }

    /// Borrow a complex tensor mutably as its sealed interleaved real representation.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Unsupported`] for a non-complex dtype and
    /// [`ValidationError::ViewOutOfBounds`] or
    /// [`ValidationError::InvalidArgument`] for invalid layout metadata.
    pub fn as_real_view_mut(&mut self) -> crate::Result<TensorViewMut<'_>> {
        match self.dtype() {
            DType::C32 => self
                .as_typed_mut::<Complex<f32>>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm"))
                .as_real_view_mut()
                .map(TensorViewMut::F32),
            DType::C64 => self
                .as_typed_mut::<Complex<f64>>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm"))
                .as_real_view_mut()
                .map(TensorViewMut::F64),
            other => Err(crate::Error::unsupported_dtype_conversion(
                "Tensor::as_real_view_mut",
                other,
                DType::F32,
                "only complex tensors have a sealed real representation view",
            )),
        }
    }

    /// Consume a complex tensor and reinterpret its owner as real without copying.
    ///
    /// # Errors
    ///
    /// Returns [`ReinterpretError::error`] containing
    /// [`ValidationError::InvalidArgument`] or
    /// [`ValidationError::ViewOutOfBounds`] while retaining the unchanged
    /// owner.
    pub fn into_real(self) -> Result<Self, ReinterpretError<Self>> {
        let dtype = self.dtype();
        match dtype {
            DType::C32 => {
                let tensor = <Complex<f32> as TensorScalar>::into_typed(self)
                    .unwrap_or_else(|_| unreachable!("the dtype guard selects this arm"));
                tensor
                    .into_real()
                    .map(Tensor::from_typed::<f32>)
                    .map_err(|error| {
                        let (owner, error) = error.into_parts();
                        ReinterpretError::new(Tensor::from_typed::<Complex<f32>>(owner), error)
                    })
            }
            DType::C64 => {
                let tensor = <Complex<f64> as TensorScalar>::into_typed(self)
                    .unwrap_or_else(|_| unreachable!("the dtype guard selects this arm"));
                tensor
                    .into_real()
                    .map(Tensor::from_typed::<f64>)
                    .map_err(|error| {
                        let (owner, error) = error.into_parts();
                        ReinterpretError::new(Tensor::from_typed::<Complex<f64>>(owner), error)
                    })
            }
            _ => Err(ReinterpretError::new(
                self,
                crate::Error::unsupported(
                    "Tensor::into_real",
                    "only complex tensors have a sealed real representation",
                ),
            )),
        }
    }

    /// Borrow an interleaved real tensor as its sealed complex representation.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Unsupported`] for a non-real dtype and
    /// [`ValidationError::ViewOutOfBounds`] or
    /// [`ValidationError::InvalidArgument`] for invalid layout metadata.
    pub fn as_complex_view(&self) -> crate::Result<TensorView<'_>> {
        match self.dtype() {
            DType::F32 => self
                .as_typed::<f32>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm"))
                .as_complex_view()
                .map(TensorView::C32),
            DType::F64 => self
                .as_typed::<f64>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm"))
                .as_complex_view()
                .map(TensorView::C64),
            other => Err(crate::Error::unsupported_dtype_conversion(
                "Tensor::as_complex_view",
                other,
                DType::C32,
                "only real tensors can have a sealed complex representation view",
            )),
        }
    }

    /// Borrow an interleaved real tensor mutably as its sealed complex representation.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Unsupported`] for a non-real dtype and
    /// [`ValidationError::ViewOutOfBounds`] or
    /// [`ValidationError::InvalidArgument`] for invalid layout metadata.
    pub fn as_complex_view_mut(&mut self) -> crate::Result<TensorViewMut<'_>> {
        match self.dtype() {
            DType::F32 => self
                .as_typed_mut::<f32>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm"))
                .as_complex_view_mut()
                .map(TensorViewMut::C32),
            DType::F64 => self
                .as_typed_mut::<f64>()
                .unwrap_or_else(|| unreachable!("the dtype guard selects this arm"))
                .as_complex_view_mut()
                .map(TensorViewMut::C64),
            other => Err(crate::Error::unsupported_dtype_conversion(
                "Tensor::as_complex_view_mut",
                other,
                DType::C32,
                "only real tensors can have a sealed complex representation view",
            )),
        }
    }

    /// Consume a real tensor and reinterpret its owner as complex without copying.
    ///
    /// # Errors
    ///
    /// Returns [`ReinterpretError::error`] containing
    /// [`ValidationError::InvalidArgument`] or
    /// [`ValidationError::ViewOutOfBounds`] while retaining the unchanged
    /// owner.
    pub fn into_complex(self) -> Result<Self, ReinterpretError<Self>> {
        let dtype = self.dtype();
        match dtype {
            DType::F32 => {
                let tensor = <f32 as TensorScalar>::into_typed(self)
                    .unwrap_or_else(|_| unreachable!("the dtype guard selects this arm"));
                tensor
                    .into_complex()
                    .map(Tensor::from_typed::<Complex<f32>>)
                    .map_err(|error| {
                        let (owner, error) = error.into_parts();
                        ReinterpretError::new(Tensor::from_typed::<f32>(owner), error)
                    })
            }
            DType::F64 => {
                let tensor = <f64 as TensorScalar>::into_typed(self)
                    .unwrap_or_else(|_| unreachable!("the dtype guard selects this arm"));
                tensor
                    .into_complex()
                    .map(Tensor::from_typed::<Complex<f64>>)
                    .map_err(|error| {
                        let (owner, error) = error.into_parts();
                        ReinterpretError::new(Tensor::from_typed::<f64>(owner), error)
                    })
            }
            _ => Err(ReinterpretError::new(
                self,
                crate::Error::unsupported(
                    "Tensor::into_complex",
                    "only real tensors have a sealed complex representation",
                ),
            )),
        }
    }

    /// Make an explicit owning copy of this dtype-erased tensor.
    ///
    /// `Tensor` deliberately does not implement [`Clone`]: copying can fail
    /// (device-only storage is rejected) and allocates a new, independent
    /// owner, so it is an explicit fallible call rather than an infallible
    /// `clone()`. The copy shares nothing with `self`; mutating one never
    /// affects the other. To share one tensor between several users without
    /// copying, wrap it in [`std::sync::Arc`] or borrow views of it.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tenferro_tensor::Tensor;
    ///
    /// let weights = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// // Two independent owners of the same values.
    /// let copy = weights.duplicate()?;
    /// assert_eq!(copy.as_slice::<f64>()?, weights.as_slice::<f64>()?);
    ///
    /// // A shared, read-only handle instead of a copy.
    /// let shared = Arc::new(weights);
    /// let other = Arc::clone(&shared);
    /// assert_eq!(other.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] or [`crate::Error::Unsupported`]
    /// when the selected backend/storage owner cannot be duplicated.
    pub fn duplicate(&self) -> crate::Result<Self> {
        match &self.payload {
            // A caller-owned payload is copied through its own entry point, which
            // keeps its element type and its view; sharing the payload instead
            // would alias the caller's storage.
            TensorPayload::External(payload, placement) => Ok(Self {
                payload: TensorPayload::External(payload.duplicate(), placement.clone()),
            }),
            TensorPayload::Native(_) => match self.dtype() {
                DType::F32 => self.duplicate_typed::<f32>(),
                DType::F64 => self.duplicate_typed::<f64>(),
                DType::I32 => self.duplicate_typed::<i32>(),
                DType::I64 => self.duplicate_typed::<i64>(),
                DType::Bool => self.duplicate_typed::<bool>(),
                DType::C32 => self.duplicate_typed::<Complex<f32>>(),
                DType::C64 => self.duplicate_typed::<Complex<f64>>(),
                DType::External(_) => unreachable!("a native payload carries a preset dtype"),
            },
        }
    }

    /// Duplicate a preset tensor through its typed owner.
    fn duplicate_typed<T: TensorScalar>(&self) -> crate::Result<Self> {
        self.as_typed::<T>()
            .unwrap_or_else(|| unreachable!("the caller selected this arm from the dtype"))
            .duplicate()
            .map(Self::from_typed)
    }

    /// Create a tensor from a shape and column-major flat data.
    ///
    /// This is the `Tensor`-level equivalent of
    /// `TypedTensor::<T>::from_vec_col_major`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 2.0, 4.0]).unwrap();
    /// assert_eq!(t.shape(), &[2, 2]);
    /// assert_eq!(t.as_slice::<f64>().unwrap(), &[1.0, 3.0, 2.0, 4.0]);
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::ShapeDataLengthMismatch`] when
    /// the shape product differs from `data.len()`, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when shape
    /// arithmetic overflows.
    pub fn from_vec_col_major<T: TensorScalar>(
        shape: impl tenferro_tensor_core::IntoShapeVec,
        data: Vec<T>,
    ) -> crate::Result<Self> {
        // Build the typed owner once and wrap it: routing the shape through
        // `T::into_tensor(Vec<usize>, _)` costs an exact-size `Vec` per construction
        // that the destination cannot keep, because the erased payload stores the
        // inline shape the typed constructor already produces (#2177).
        Ok(Self::from_typed(TypedTensor::<T>::from_vec_col_major(
            shape, data,
        )?))
    }

    /// Create a tensor from a shape and row-major (C-order) flat data.
    ///
    /// The values are reordered once into tenferro's column-major storage;
    /// no row-major owner is created. Use this for buffers authored in
    /// PyTorch/NumPy/C order instead of passing them to
    /// [`Self::from_vec_col_major`], which would reinterpret them silently.
    /// This is the `Tensor`-level equivalent of
    /// `TypedTensor::<T>::from_vec_row_major`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// // Row-major [[1, 2, 3], [4, 5, 6]].
    /// let t = Tensor::from_vec_row_major(vec![2, 3], vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    /// assert_eq!(t.shape(), &[2, 3]);
    /// assert_eq!(t.as_slice::<f64>()?, &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::ShapeDataLengthMismatch`] when
    /// the shape product differs from `data.len()`, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when shape
    /// arithmetic overflows.
    pub fn from_vec_row_major<T: TensorScalar>(
        shape: impl tenferro_tensor_core::IntoShapeVec,
        data: Vec<T>,
    ) -> crate::Result<Self> {
        // The reorder keeps its own `op` name, and the shape comes back as the inline
        // vector the typed constructor takes, so neither `.to_vec()` in the erased
        // route is needed (#2177).
        let (shape, reordered) = row_major_reorder::<T, tenferro_tensor_core::DynRank>(
            shape,
            data,
            "Tensor::from_vec_row_major",
        )?;
        Ok(Self::from_typed(TypedTensor::<T>::from_vec_col_major(
            shape, reordered,
        )?))
    }

    /// Create a zero-filled host tensor of a runtime `dtype`.
    ///
    /// `Bool` zeros are `false`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, Tensor};
    ///
    /// let t = Tensor::zeros(DType::I32, [2, 3])?;
    /// assert_eq!(t.as_slice::<i32>()?, &[0; 6]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the shape
    /// product overflows or `dtype` is an externally defined scalar.
    pub fn zeros(
        dtype: DType,
        shape: impl tenferro_tensor_core::IntoShapeVec,
    ) -> crate::Result<Self> {
        Self::full(dtype, shape, 0.0)
    }

    /// Create a one-filled host tensor of a runtime `dtype`.
    ///
    /// `Bool` ones are `true`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, Tensor};
    ///
    /// let t = Tensor::ones(DType::F64, [2])?;
    /// assert_eq!(t.as_slice::<f64>()?, &[1.0, 1.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the shape
    /// product overflows or `dtype` is an externally defined scalar.
    pub fn ones(
        dtype: DType,
        shape: impl tenferro_tensor_core::IntoShapeVec,
    ) -> crate::Result<Self> {
        Self::full(dtype, shape, 1.0)
    }

    /// Create a host tensor of a runtime `dtype` with every element `value`.
    ///
    /// `value` is rounded to `f32` for `F32` and `C32` and becomes the real part
    /// of a complex dtype. An integer dtype takes it only when it is an exact
    /// integer in range, and `Bool` only when it is `0` or `1`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Complex64, DType, Tensor};
    ///
    /// let t = Tensor::full(DType::C64, [2], 0.5)?;
    /// assert_eq!(t.as_slice::<Complex64>()?, &[Complex64::new(0.5, 0.0); 2]);
    /// assert!(Tensor::full(DType::I64, [2], 0.5).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the shape
    /// product overflows, `value` is not representable in `dtype`, or `dtype` is
    /// an externally defined scalar.
    pub fn full(
        dtype: DType,
        shape: impl tenferro_tensor_core::IntoShapeVec,
        value: f64,
    ) -> crate::Result<Self> {
        let shape = shape.into_shape_vec();
        let len = layout::checked_shape_product("Tensor::full", "shape", &shape)?;
        let not_representable = || {
            crate::Error::invalid_argument(
                "Tensor::full",
                "value",
                format!("{value} is not representable in {dtype:?}"),
            )
        };
        // Both bounds are exact in binary64, so they decide representability
        // without the saturating `as i64` cast: 2^53 and every integral binary64
        // value up to the largest one below 2^63 are exactly representable (and
        // NaN/infinity fail the `fract` test).
        const I64_MIN: f64 = -9_223_372_036_854_775_808.0; // -(2^63)
        const I64_MAX_EXCLUSIVE: f64 = 9_223_372_036_854_775_808.0; // 2^63
        let integer = (value.fract() == 0.0 && (I64_MIN..I64_MAX_EXCLUSIVE).contains(&value))
            .then_some(value as i64)
            .ok_or_else(not_representable);
        match dtype {
            DType::F32 => Self::from_vec_col_major(shape, vec![value as f32; len]),
            DType::F64 => Self::from_vec_col_major(shape, vec![value; len]),
            DType::I32 => {
                let value = i32::try_from(integer?).map_err(|_| not_representable())?;
                Self::from_vec_col_major(shape, vec![value; len])
            }
            DType::I64 => Self::from_vec_col_major(shape, vec![integer?; len]),
            DType::Bool => match integer? {
                0 => Self::from_vec_col_major(shape, vec![false; len]),
                1 => Self::from_vec_col_major(shape, vec![true; len]),
                _ => Err(not_representable()),
            },
            DType::C32 => {
                Self::from_vec_col_major(shape, vec![Complex32::new(value as f32, 0.0); len])
            }
            DType::C64 => Self::from_vec_col_major(shape, vec![Complex64::new(value, 0.0); len]),
            DType::External(_) => Err(crate::Error::invalid_argument(
                "Tensor::full",
                "dtype",
                "an externally defined scalar has no core value to fill with",
            )),
        }
    }

    /// Tensor shape.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Tensor, TypedTensor};
    ///
    /// let t = Tensor::from_typed(TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap());
    /// assert_eq!(t.shape(), &[2]);
    /// ```
    pub fn shape(&self) -> &[usize] {
        match &self.payload {
            TensorPayload::Native(preset) => with_preset!(preset, |typed| typed.shape()),
            // The payload keeps its shape from construction.
            TensorPayload::External(payload, _) => payload.shape(),
        }
    }

    /// Tensor dtype tag.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{DType, Tensor, TypedTensor};
    ///
    /// let t = Tensor::from_typed(TypedTensor::from_vec_col_major(vec![], vec![1.0]).unwrap());
    /// assert_eq!(t.dtype(), DType::F64);
    /// ```
    pub fn dtype(&self) -> DType {
        match &self.payload {
            TensorPayload::Native(preset) => match preset {
                PresetTensor::F32(_) => DType::F32,
                PresetTensor::F64(_) => DType::F64,
                PresetTensor::I32(_) => DType::I32,
                PresetTensor::I64(_) => DType::I64,
                PresetTensor::Bool(_) => DType::Bool,
                PresetTensor::C32(_) => DType::C32,
                PresetTensor::C64(_) => DType::C64,
            },
            // The payload carries its own element identity.
            TensorPayload::External(payload, _) => DType::External(payload.element_type_id()),
        }
    }

    /// Return placement metadata for this dtype-erased tensor.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{MemoryKind, Tensor};
    ///
    /// let t = Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    /// assert_eq!(t.placement().memory_kind, MemoryKind::UnpinnedHost);
    /// ```
    pub fn placement(&self) -> &Placement {
        match &self.payload {
            TensorPayload::Native(preset) => with_preset!(preset, |typed| typed.placement()),
            // The placement is stored with the payload.
            TensorPayload::External(_, placement) => placement,
        }
    }

    /// Return whether this tensor is backed by backend-native storage.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    /// assert!(!t.is_backend_buffer());
    /// ```
    pub fn is_backend_buffer(&self) -> bool {
        match &self.payload {
            TensorPayload::Native(preset) => with_preset!(preset, |typed| {
                matches!(&typed.storage, DynamicStorage::Group(core) if core.group.is_backend_buffer())
            }),
            // A caller-owned payload is host memory, never a backend buffer.
            TensorPayload::External(..) => false,
        }
    }

    /// Return whether this tensor's payload is host-addressed memory.
    ///
    /// The one host/device answer, decided by the payload and never by
    /// [`Placement::memory_kind`]: the same answer
    /// [`TypedTensor::is_host_memory`] gives for a typed owner and
    /// [`TensorRead::is_host_memory`] for a read target. A caller-owned payload
    /// holds host bytes, so it is host memory; erasing its dtype, not its
    /// placement, is what makes a preset-scalar view unavailable.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Tensor, TensorRead};
    ///
    /// let t = Tensor::from_vec_col_major(vec![1], vec![1.0_f64])?;
    /// assert!(t.is_host_memory());
    /// assert!(TensorRead::from_tensor(&t).is_host_memory());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_host_memory(&self) -> bool {
        match &self.payload {
            TensorPayload::Native(preset) => with_preset!(preset, |typed| typed.is_host_memory()),
            TensorPayload::External(..) => true,
        }
    }

    /// Return whether this tensor's backend storage is read-only inside tenferro.
    ///
    /// A host tensor is writable; a borrowed device allocation or a device
    /// allocation with an active read-only export is read-only.
    pub(crate) fn is_read_only(&self) -> bool {
        match &self.payload {
            TensorPayload::Native(preset) => {
                with_preset!(preset, |typed| crate::memory::storage_is_read_only(
                    typed.backend_buffer()
                ))
            }
            TensorPayload::External(..) => false,
        }
    }

    /// Compute the physical element offset for a logical index.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert_eq!(t.layout_linear_offset(&[1])?, 1);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`] when `indices`
    /// has the wrong rank, [`tenferro_tensor_core::ValidationError::InvalidArgument`]
    /// when an index is outside its axis extent, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when offset
    /// arithmetic overflows.
    pub fn layout_linear_offset(&self, indices: &[usize]) -> crate::Result<usize> {
        match &self.payload {
            TensorPayload::Native(_) => {
                let layout = tensor_layout(self);
                checked_view_offset_result(
                    layout.shape(),
                    layout.strides(),
                    layout.offset(),
                    indices,
                    "Tensor::layout_linear_offset",
                )
            }
            // A caller-owned payload's owner resolves its own offsets.
            TensorPayload::External(..) => Err(crate::Error::unsupported_dtype(
                "layout_linear_offset",
                self.dtype(),
                "an externally defined payload resolves its own offsets",
            )),
        }
    }

    /// Return whether this tensor is compact column-major.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert!(t.is_col_major_contiguous()?);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows.
    pub fn is_col_major_contiguous(&self) -> crate::Result<bool> {
        match &self.payload {
            // The fact is stored with the owner, set wherever its shape or strides are.
            TensorPayload::Native(preset) => {
                Ok(with_preset!(preset, |typed| typed.col_major_compact))
            }
            // The payload is a compact column-major host tensor by construction.
            TensorPayload::External(..) => Ok(true),
        }
    }

    /// Return a compact string summary of this tensor's layout metadata.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert!(t.layout_summary().contains("shape=[2]"));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn layout_summary(&self) -> String {
        let layout = tensor_layout(self);
        layout_summary(layout.shape(), layout.strides(), layout.offset())
    }

    /// Assert this tensor is compact column-major.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// t.assert_col_major_contiguous()?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when
    /// compactness arithmetic overflows, or
    /// [`tenferro_tensor_core::ValidationError::InvalidArgument`] when the
    /// tensor is not compact column-major.
    pub fn assert_col_major_contiguous(&self) -> crate::Result<()> {
        let layout = tensor_layout(self);
        assert_layout_col_major_contiguous(
            self.is_col_major_contiguous()?,
            layout.shape(),
            layout.strides(),
            layout.offset(),
            "Tensor::assert_col_major_contiguous",
        )
    }

    /// Try to borrow the host data as a typed slice.
    ///
    /// Returns an error if the tensor dtype does not match `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TypedTensor};
    ///
    /// let t = Tensor::from_typed(TypedTensor::from_vec_col_major(vec![3], vec![1.0, 2.0, 3.0]).unwrap());
    /// assert_eq!(t.as_slice::<f64>().unwrap(), [1.0, 2.0, 3.0].as_slice());
    /// assert!(t.as_slice::<f32>().is_err());
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::DTypeMismatch`] when `T` does
    /// not match the tensor dtype, or [`crate::Error::RuntimeState`] when the
    /// matching tensor uses backend storage that has not been downloaded.
    pub fn as_slice<T: TensorScalar>(&self) -> crate::Result<&[T]> {
        T::as_slice(self)
    }

    /// Borrow the typed tensor when the requested scalar matches this tensor's dtype.
    ///
    /// This is the accessor tag-based dispatch needs: it recovers the typed tensor — and with it the
    /// device buffer — from a value whose element type is only known at run time, so a caller can
    /// dispatch on [`Tensor::dtype`] instead of matching every variant. An externally defined scalar
    /// is not a typed tensor, so it returns `None` rather than guessing a representation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert!(tensor.as_typed::<f64>().is_some());
    /// assert!(tensor.as_typed::<f32>().is_none());
    /// assert_eq!(tensor.as_typed::<f64>().unwrap().shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[must_use]
    pub fn as_typed<T: TensorScalar>(&self) -> Option<&TypedTensor<T>> {
        if self.dtype() != T::dtype() {
            return None;
        }
        match &self.payload {
            TensorPayload::Native(preset) => with_preset!(preset, |typed| {
                (typed as &dyn Any).downcast_ref::<TypedTensor<T>>()
            }),
            TensorPayload::External(..) => None,
        }
    }

    /// Mutably borrow the typed tensor when the requested scalar matches this tensor's dtype.
    ///
    /// This is the mutable half of [`Tensor::as_typed`], for the tables whose arm calls a method that
    /// needs `&mut`, such as marking a freshly allocated output with its placement. An externally
    /// defined scalar is not a typed tensor, so it returns `None` for the same reason.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert!(tensor.as_typed_mut::<f64>().is_some());
    /// assert!(tensor.as_typed_mut::<f32>().is_none());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[must_use]
    pub fn as_typed_mut<T: TensorScalar>(&mut self) -> Option<&mut TypedTensor<T>> {
        if self.dtype() != T::dtype() {
            return None;
        }
        match &mut self.payload {
            TensorPayload::Native(preset) => with_preset!(preset, |typed| {
                (typed as &mut dyn Any).downcast_mut::<TypedTensor<T>>()
            }),
            TensorPayload::External(..) => None,
        }
    }

    /// Consume this tensor and return the owned typed tensor when the dtype matches.
    ///
    /// This is the consuming counterpart of [`Tensor::as_typed`], for the tables whose arm hands the typed
    /// tensor to a function that takes it by value — reusing its buffer rather than copying it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert!(tensor.into_typed::<f64>().is_ok());
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0])?;
    /// assert!(tensor.into_typed::<f64>().is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when `T` is
    /// not this tensor's dtype, with [`crate::Error::Validation`] and
    /// [`tenferro_tensor_core::ValidationError::DTypeMismatch`] as the cause.
    /// A matching tensor is handed over as it is, including one whose storage
    /// lives in a backend buffer.
    pub fn into_typed<T: TensorScalar>(
        self,
    ) -> std::result::Result<TypedTensor<T>, ReinterpretError<Self>> {
        T::into_typed(self)
    }

    /// Consume this tensor and return its owned column-major buffer when the
    /// dtype matches.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// let t = Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap();
    /// assert_eq!(t.into_vec_col_major::<f64>().unwrap().1, vec![2.0]);
    /// ```
    /// # Errors
    ///
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when `T` does
    /// not match the tensor dtype or when the matching tensor uses backend
    /// storage that has not been downloaded.
    pub fn into_vec_col_major<T: TensorScalar>(
        self,
    ) -> std::result::Result<(Vec<usize>, Vec<T>), ReinterpretError<Self>> {
        let typed = T::into_typed(self)?;
        match typed.into_vec_col_major() {
            Ok(parts) => Ok(parts),
            Err(failure) => {
                let (owner, error) = failure.into_parts();
                Err(ReinterpretError::new(Tensor::from_typed(owner), error))
            }
        }
    }
}

pub(crate) fn tensor_from_group(
    group: AllocationGroup,
    slot: DescriptorSlot,
    allocation_index: AllocationSlot,
    dtype: DType,
    layout: TensorLayout<DynRank>,
    placement: Placement,
) -> Tensor {
    fn typed<T: TensorScalar>(
        group: AllocationGroup,
        slot: DescriptorSlot,
        allocation_index: AllocationSlot,
        layout: TensorLayout<DynRank>,
        placement: Placement,
    ) -> TypedTensor<T> {
        let descriptor_dtype = group
            .descriptor_dtype(slot)
            .unwrap_or_else(|| unreachable!("tensor_from_group requires a live typed descriptor"));
        assert_eq!(
            descriptor_dtype,
            T::dtype(),
            "managed typed owner must match its descriptor dtype",
        );
        let (host_ptr, host_byte_len) = host_metadata::<T>(&group, slot);
        TypedTensor {
            shape: shape_vec(layout.shape()),
            placement,
            layout: stride_vec(layout.strides()),
            col_major_compact: strides_are_col_major_compact(layout.shape(), layout.strides()),
            storage: DynamicStorage::Group(GroupStorage {
                group: Box::new(OwnedTensorGroup {
                    group,
                    slot,
                    allocation_index,
                    host_ptr,
                    host_byte_len,
                    _rank: PhantomData,
                }),
            }),
        }
    }

    match dtype {
        DType::F32 => <f32 as TensorScalar>::typed_tensor_into_tensor(typed::<f32>(
            group,
            slot,
            allocation_index,
            layout,
            placement,
        )),
        DType::F64 => <f64 as TensorScalar>::typed_tensor_into_tensor(typed::<f64>(
            group,
            slot,
            allocation_index,
            layout,
            placement,
        )),
        DType::I32 => <i32 as TensorScalar>::typed_tensor_into_tensor(typed::<i32>(
            group,
            slot,
            allocation_index,
            layout,
            placement,
        )),
        DType::I64 => <i64 as TensorScalar>::typed_tensor_into_tensor(typed::<i64>(
            group,
            slot,
            allocation_index,
            layout,
            placement,
        )),
        DType::Bool => <bool as TensorScalar>::typed_tensor_into_tensor(typed::<bool>(
            group,
            slot,
            allocation_index,
            layout,
            placement,
        )),
        DType::C32 => <Complex<f32> as TensorScalar>::typed_tensor_into_tensor(
            typed::<Complex<f32>>(group, slot, allocation_index, layout, placement),
        ),
        DType::C64 => <Complex<f64> as TensorScalar>::typed_tensor_into_tensor(
            typed::<Complex<f64>>(group, slot, allocation_index, layout, placement),
        ),
        // INVARIANT: an allocation group is created from a sealed preset scalar,
        // so it can never carry an externally defined one. External payloads are
        // caller-owned and do not enter a group.
        DType::External(_) => unreachable!("allocation groups are preset-typed"),
    }
}
