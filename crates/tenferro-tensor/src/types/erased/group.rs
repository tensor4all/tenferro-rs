//! Allocation-group constructors for the dtype-erased tensor family.

use crate::memory::StorageBuffer;
use crate::storage::{
    AllocationGroup, DescriptorSlot, GroupError, GroupReadView, GroupTensorParts,
};
use crate::types::erased::tensor::tensor_from_group;
use crate::types::{
    Tensor, TensorRead, TensorScalar, TensorStorageRef, TensorView, TypedTensorView,
};
use num_complex::{Complex32, Complex64};
use tenferro_tensor_core::{DType, DynRank, TensorLayout};

pub(crate) fn tensor_view_from_group<'a, T: TensorScalar>(
    view: GroupReadView<'a, T, DynRank>,
) -> crate::Result<TensorView<'a>> {
    let buffer = if let Some(allocation) = view.backend_allocation() {
        TensorStorageRef::Root(allocation)
    } else {
        let storage = view.storage_buffer();
        match storage {
            Some(StorageBuffer::Host(data)) => TensorStorageRef::Host(data.as_slice()),
            Some(StorageBuffer::Backend(buffer)) => TensorStorageRef::Backend(buffer.as_ref()),
            // A sealed representation reinterpretation changes the descriptor's
            // dtype while the host root keeps its own, so the typed downcast
            // above cannot see it.
            None => match view.host_root_slice() {
                Some(data) => TensorStorageRef::Host(data),
                None => {
                    return Err(crate::Error::runtime_state(
                        "AllocationGroup::tensor_read",
                        "group descriptor has no backing storage",
                    ));
                }
            },
        }
    };
    let layout = view.descriptor().layout().clone();
    let placement = view.descriptor().placement().clone();
    let typed = TypedTensorView {
        buffer,
        root: Some(view.clone()),
        layout,
        placement,
        _representation: std::marker::PhantomData,
    };
    Ok(T::tensor_view(typed))
}

/// Move one tensor owner into its allocation group.
///
/// # Errors
///
/// Returns [`GroupError::InvalidDescriptor`] when the tensor is caller-owned: a
/// payload that tenferro does not define owns no pooled allocation group, so it is
/// retained directly instead of being forced into one.
fn tensor_group_parts(tensor: Tensor) -> Result<(AllocationGroup, DescriptorSlot), GroupError> {
    if tensor.external_payload().is_some() {
        return Err(GroupError::InvalidDescriptor {
            message: "a caller-owned payload has no allocation group".to_owned(),
        });
    }
    Ok(tensor.into_group_parts())
}

fn tensor_from_group_parts(parts: GroupTensorParts) -> Tensor {
    tensor_from_group(
        parts.group,
        parts.slot,
        parts.allocation,
        parts.dtype,
        parts.layout,
        parts.placement,
    )
}

impl Tensor {
    /// Build one move-only group for detached runtime input ownership.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::Tensor;
    ///
    /// let (group, bindings) = Tensor::pack_into_group(Vec::new())?;
    /// assert!(bindings.is_empty());
    /// assert!(format!("{group:?}").contains("AllocationGroup"));
    /// # Ok::<(), tenferro_tensor::GroupError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`GroupError::IndexOverflow`] when the input count cannot be
    /// represented by a descriptor slot, or [`GroupError::InvalidDescriptor`]
    /// when a tensor is caller-owned and therefore has no allocation group.
    pub fn pack_into_group(
        tensors: Vec<Tensor>,
    ) -> Result<(AllocationGroup, Box<[DescriptorSlot]>), GroupError> {
        let mut group = AllocationGroup::new();
        let mut bindings = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            let (source, source_slot) = tensor_group_parts(tensor)?;
            bindings.push(group.append_group(source, source_slot)?);
        }
        Ok((group, bindings.into_boxed_slice()))
    }

    /// Append this tensor owner to `group` and return its new descriptor slot
    /// without copying.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TypedTensor};
    ///
    /// let tensor = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?);
    /// let (mut group, _) = Tensor::pack_into_group(Vec::new())?;
    /// let slot = tensor.append_to_group(&mut group)?;
    /// let read = tenferro_tensor::TensorRead::from_group(&group, slot)?;
    /// assert_eq!(read.shape(), &[2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`GroupError::IndexOverflow`] when allocation or descriptor
    /// indices cannot be represented, or [`GroupError::InvalidDescriptor`]
    /// when the consumed tensor descriptor is invalid or the tensor is
    /// caller-owned and therefore has no allocation group.
    pub fn append_to_group(
        self,
        group: &mut AllocationGroup,
    ) -> Result<DescriptorSlot, GroupError> {
        let (source, source_slot) = tensor_group_parts(self)?;
        group.append_group(source, source_slot)
    }

    /// Extract one uniquely-owned descriptor of `group` as a standalone tensor
    /// while retaining all other group descriptors in place.
    ///
    /// This is structural: aliased allocations return a typed error and the
    /// group remains unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TypedTensor};
    ///
    /// let tensor = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?);
    /// let (mut group, slots) = Tensor::pack_into_group(vec![tensor])?;
    /// let taken = Tensor::take_from_group(&mut group, slots[0])?;
    /// assert_eq!(taken.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`GroupError::AliasedAllocation`] for an aliased allocation,
    /// [`GroupError::NonCompactDescriptor`] for a strided or non-root-spanning
    /// descriptor, or [`GroupError::InvalidDescriptor`] for an invalid slot;
    /// every extraction failure leaves the group unchanged.
    #[allow(clippy::result_large_err)]
    pub fn take_from_group(
        group: &mut AllocationGroup,
        slot: DescriptorSlot,
    ) -> Result<Tensor, GroupError> {
        group.take_tensor_parts(slot).map(tensor_from_group_parts)
    }

    // INVARIANT: returning the unchanged move-only group is the extraction
    // failure carrier required by the ownership contract.
    /// Consume `group` and extract one descriptor as a standalone tensor.
    ///
    /// Extraction is structural: it succeeds only when no other descriptor
    /// aliases the selected physical allocation. Failure returns the exact
    /// unchanged group and typed error without copying.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TypedTensor};
    ///
    /// let tensor = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?);
    /// let (group, slots) = Tensor::pack_into_group(vec![tensor])?;
    /// let owned = Tensor::from_group(group, slots[0]).map_err(|(_, error)| error)?;
    /// assert_eq!(owned.as_slice::<f64>()?, &[1.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`GroupError::AliasedAllocation`] when another descriptor
    /// references the allocation, [`GroupError::NonCompactDescriptor`] for a
    /// strided or non-root-spanning descriptor, or
    /// [`GroupError::InvalidDescriptor`] for an invalid slot. Each extraction
    /// failure returns the unchanged group.
    #[allow(clippy::result_large_err)]
    pub fn from_group(
        group: AllocationGroup,
        slot: DescriptorSlot,
    ) -> Result<Tensor, (AllocationGroup, GroupError)> {
        group.into_tensor_parts(slot).map(tensor_from_group_parts)
    }

    /// Consume `group` and extract one descriptor as a standalone tensor that
    /// presents `layout` over the retained root.
    ///
    /// This is [`Tensor::from_group`] for a handle whose metadata-only view
    /// (for example a compact slice at a nonzero offset) differs from the
    /// descriptor's recorded layout: the descriptor is re-laid out first, then
    /// extracted with the same compactness and aliasing checks, so the whole
    /// root is preserved and no element is copied.
    ///
    /// # Errors
    ///
    /// Returns the group and the typed error when the layout is invalid for the
    /// root or the extraction is refused (aliased, strided or non-root-spanning).
    /// A refused extraction leaves the descriptor presenting `layout`.
    #[doc(hidden)]
    #[allow(clippy::result_large_err)]
    pub fn from_group_with_layout(
        group: AllocationGroup,
        slot: DescriptorSlot,
        layout: &TensorLayout<DynRank>,
    ) -> Result<Tensor, (AllocationGroup, GroupError)> {
        let group = group.update_descriptor_layout(
            slot,
            layout.shape().to_vec(),
            layout.strides().to_vec(),
            layout.offset(),
        )?;
        Tensor::from_group(group, slot)
    }
}

impl<'a> TensorRead<'a> {
    /// Borrow one dtype-erased read view for a descriptor without materializing
    /// or cloning its physical owner.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead, TypedTensor};
    ///
    /// let tensor = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?);
    /// let (group, slots) = Tensor::pack_into_group(vec![tensor])?;
    /// let read = TensorRead::from_group(&group, slots[0])?;
    /// assert_eq!(read.shape(), &[2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`GroupError::DescriptorSlotOutOfBounds`],
    /// [`GroupError::DescriptorSlotVacant`], or [`GroupError::InvalidDescriptor`]
    /// when `slot` is not a valid descriptor.
    pub fn from_group(
        group: &'a AllocationGroup,
        slot: DescriptorSlot,
    ) -> Result<TensorRead<'a>, GroupError> {
        let dtype = group.checked_descriptor_dtype(slot)?;
        let view = match dtype {
            DType::F32 => tensor_view_from_group(group.view::<f32, DynRank>(slot)?),
            DType::F64 => tensor_view_from_group(group.view::<f64, DynRank>(slot)?),
            DType::I32 => tensor_view_from_group(group.view::<i32, DynRank>(slot)?),
            DType::I64 => tensor_view_from_group(group.view::<i64, DynRank>(slot)?),
            DType::Bool => tensor_view_from_group(group.view::<bool, DynRank>(slot)?),
            DType::C32 => tensor_view_from_group(group.view::<Complex32, DynRank>(slot)?),
            DType::C64 => tensor_view_from_group(group.view::<Complex64, DynRank>(slot)?),
            // INVARIANT: descriptors are created from a sealed preset scalar, so
            // a descriptor never describes an externally defined dtype.
            DType::External(_) => unreachable!("descriptors are preset-typed"),
        }
        .map_err(|error| GroupError::InvalidDescriptor {
            message: error.to_string(),
        })?;
        Ok(TensorRead::from_view(view))
    }

    /// Borrow dtype-erased read views for descriptor bindings without
    /// materializing or cloning any owner.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorRead, TypedTensor};
    ///
    /// let tensor = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0])?);
    /// let (group, slots) = Tensor::pack_into_group(vec![tensor])?;
    /// let reads = TensorRead::from_group_slots(&group, &slots)?;
    /// assert_eq!(reads.len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`GroupError::DescriptorSlotOutOfBounds`],
    /// [`GroupError::DescriptorSlotVacant`], or [`GroupError::InvalidDescriptor`]
    /// when a binding does not identify a valid descriptor.
    pub fn from_group_slots(
        group: &'a AllocationGroup,
        slots: &[DescriptorSlot],
    ) -> Result<Vec<TensorRead<'a>>, GroupError> {
        slots
            .iter()
            .map(|&slot| TensorRead::from_group(group, slot))
            .collect()
    }
}
