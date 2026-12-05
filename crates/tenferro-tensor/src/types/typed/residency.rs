//! Placement, residency and backend-access methods of `TypedTensor`.

use crate::error::ReinterpretError;
use crate::memory::{
    CpuDomainId, HostReadGuard, HostWriteGuard, MemoryKind, Placement, PreparedDeviceAccess,
    StorageBuffer,
};
use crate::storage::{AllocationGroup, AllocationSlot, DescriptorSlot};
use crate::types::layout::{
    checked_view_element_count, tensor_layout_error, try_checked_shape_len, try_compact_layout,
};
use crate::types::typed::group_owner::host_metadata;
use crate::types::{
    col_major_strides, host_read_guard, host_write_guard, shape_vec, stride_vec,
    strides_are_col_major_compact, Dynamic, DynamicStorage, Gpu, GroupStorage, Host, HostData,
    HostStorage, OwnedTensorGroup, TensorScalar, TypedTensor,
};
use tenferro_tensor_core::{DynRank, TensorLayout, TensorRank, ValidationError};

#[cfg(doc)]
use crate::memory::HostAccessError;
#[cfg(doc)]
use crate::storage::BackendAllocation;

impl<T, R: TensorRank> TypedTensor<T, R, Dynamic> {
    /// Borrow host elements through one owning read mapping.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let tensor = TypedTensor::<i32>::from_vec_col_major(vec![2], vec![1, 2])?;
    /// let guard = tensor.map_read()?;
    /// assert_eq!(&guard[..], &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`crate::Error::HostAccess`] with
    /// [`HostAccessError::Unsupported`] when the group's allocation is not
    /// host-accessible, or [`crate::Error::Validation`] with
    /// [`ValidationError::NonContiguousViewAsSlice`] or
    /// [`ValidationError::ViewOutOfBounds`] when the owner has no contiguous
    /// logical extent inside its backing storage.
    pub fn map_read(&self) -> crate::Result<HostReadGuard<'_, T>> {
        match &self.storage {
            DynamicStorage::Host(host) => Ok(host_read_guard(host.data.as_slice())),
            DynamicStorage::Group(core) => {
                // A root-preserving extraction exports only its descriptor
                // extent (#2023), so the mapping must not expose the root.
                let range = group_logical_range(&core.group, "TypedTensor::map_read")?;
                let data = core.group.host_slice::<T>()?;
                data.get(range).map(host_read_guard).ok_or_else(|| {
                    crate::Error::validation(
                        "TypedTensor::map_read",
                        ValidationError::ViewOutOfBounds,
                    )
                })
            }
        }
    }

    /// Exclusively borrow host elements through one owning write mapping.
    ///
    /// Publish data with [`HostWriteGuard::copy_from_slice`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Error, TypedTensor};
    /// let mut tensor = TypedTensor::<i32>::from_vec_col_major(vec![2], vec![1, 2])?;
    /// tensor
    ///     .map_write()?
    ///     .copy_from_slice(&[3, 4])
    ///     .map_err(|err| Error::host_access("map_write", err))?;
    /// assert_eq!(tensor.host_data()?, &[3, 4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`crate::Error::HostAccess`] with
    /// [`HostAccessError::Unsupported`] when the group's allocation is not
    /// host-writable, or [`crate::Error::Validation`] with
    /// [`ValidationError::NonContiguousViewAsSlice`] or
    /// [`ValidationError::ViewOutOfBounds`] when the owner has no contiguous
    /// logical extent inside its backing storage.
    pub fn map_write(&mut self) -> crate::Result<HostWriteGuard<'_, T>>
    where
        T: Clone,
    {
        match &mut self.storage {
            DynamicStorage::Host(host) => Ok(host_write_guard(host.data.as_mut_slice())),
            DynamicStorage::Group(core) => {
                let range = group_logical_range(&core.group, "TypedTensor::map_write")?;
                let data = core.group.host_slice_mut::<T>()?;
                data.get_mut(range).map(host_write_guard).ok_or_else(|| {
                    crate::Error::validation(
                        "TypedTensor::map_write",
                        ValidationError::ViewOutOfBounds,
                    )
                })
            }
        }
    }
}

impl<T, R: TensorRank> TypedTensor<T, R, Gpu> {
    /// Adopt a backend-owned buffer as a statically group-backed owner.
    ///
    /// A host buffer belongs to the [`Host`] representation; pass it to
    /// `TypedTensor::<T, R, Host>` instead of silently regrouping it here.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{BackendStorageHandle, Placement, StorageBuffer, TypedTensor};
    /// let handle = BackendStorageHandle::<f32>::new_with_len(1, 2);
    /// let gpu = TypedTensor::<f32, tenferro_tensor::DynRank, tenferro_tensor::Gpu>::from_backend_buffer_col_major(
    ///     vec![2],
    ///     StorageBuffer::Backend(Box::new(handle)),
    ///     Placement::default(),
    /// )?;
    /// assert!(gpu.is_backend_buffer());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Returns [`crate::Error::Validation`] when the compact shape disagrees
    /// with the buffer length, [`crate::Error::RuntimeState`] for a host buffer,
    /// or a runtime-state error when the allocation group cannot be built.
    pub fn from_backend_buffer_col_major(
        shape: impl tenferro_tensor_core::IntoRankShape<R>,
        buffer: StorageBuffer<T>,
        placement: Placement,
    ) -> crate::Result<Self>
    where
        T: TensorScalar + Send + Sync + 'static,
    {
        let op = "TypedTensor::from_backend_buffer_col_major";
        let layout = try_compact_layout(shape, op)?;
        try_checked_shape_len(layout.shape(), buffer.len(), op)?;
        let group_shape = R::shape_from_vec(shape_vec(layout.shape()))
            .map_err(|err| tensor_layout_error(op, err))?;
        match buffer {
            StorageBuffer::Host(_) => Err(crate::Error::runtime_state(
                op,
                "a host buffer is plain host storage; use TypedTensor::<T, R, Host>::from_vec_col_major",
            )),
            StorageBuffer::Backend(buffer) => {
                let group = OwnedTensorGroup::from_backend_buffer(
                    group_shape.clone(),
                    StorageBuffer::Backend(buffer),
                    placement.clone(),
                )?;
                Ok(TypedTensor {
                    shape: group_shape,
                    placement,
                    layout: stride_vec(layout.strides()),
                    col_major_compact: strides_are_col_major_compact(layout.shape(), layout.strides()),
                    storage: GroupStorage {
                        group: Box::new(group),
                    },
                })
            }
        }
    }

    /// Move this group-backed owner into the runtime union without rewriting it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Dynamic, DynRank, Host, TypedTensor};
    /// let gpu = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![7.0])?.promote()?;
    /// let dynamic: TypedTensor<f64, DynRank, Dynamic> = gpu.into_dynamic();
    /// assert_eq!(dynamic.host_data()?, &[7.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn into_dynamic(self) -> TypedTensor<T, R, Dynamic> {
        TypedTensor {
            shape: self.shape,
            placement: self.placement,
            layout: self.layout,
            col_major_compact: self.col_major_compact,
            storage: DynamicStorage::Group(self.storage),
        }
    }

    /// Whether this group's descriptor names a non-CPU provider.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let gpu = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![7.0])?.promote()?;
    /// // A promoted host payload stays on the CPU provider.
    /// assert!(!gpu.is_backend_buffer());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_backend_buffer(&self) -> bool {
        self.storage.group.is_backend_buffer()
    }

    /// Borrow host elements when the group's allocation is host-accessible.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let gpu = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1.0, 2.0])?.promote()?;
    /// assert_eq!(gpu.host_data()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`crate::Error::RuntimeState`] for a device-only allocation and
    /// the non-compact-descriptor validation error for a strided owner.
    pub fn host_data(&self) -> crate::Result<&[T]> {
        let data = self.storage.group.host_slice::<T>()?;
        let range = group_logical_range(&self.storage.group, "TypedTensor::host_data")?;
        data.get(range).ok_or_else(|| {
            crate::Error::validation("TypedTensor::host_data", ValidationError::ViewOutOfBounds)
        })
    }

    /// Exclusively borrow host elements when the group's allocation is host-accessible.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let mut gpu = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1.0, 2.0])?.promote()?;
    /// gpu.host_data_mut()?[0] = 3.0;
    /// assert_eq!(gpu.host_data()?, &[3.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`crate::Error::RuntimeState`] for a device-only allocation and
    /// the non-compact-descriptor validation error for a strided owner.
    pub fn host_data_mut(&mut self) -> crate::Result<&mut [T]> {
        let range = group_logical_range(&self.storage.group, "TypedTensor::host_data_mut")?;
        let data = self.storage.group.host_slice_mut::<T>()?;
        data.get_mut(range).ok_or_else(|| {
            crate::Error::validation(
                "TypedTensor::host_data_mut",
                ValidationError::ViewOutOfBounds,
            )
        })
    }

    /// Prepare this group-backed owner for one provider-native read binding.
    ///
    /// # Errors
    /// Returns a provider preparation error when the group has no device-read
    /// path for this layout.
    #[doc(hidden)]
    pub fn prepare_device_read(
        &self,
        op: &'static str,
    ) -> crate::Result<Box<dyn PreparedDeviceAccess + '_>>
    where
        T: TensorScalar + 'static,
    {
        let layout = group_physical_layout(&self.storage.group);
        self.storage
            .group
            .prepare_device_read_for_layout::<T>(&layout)
            .map_err(|error| crate::Error::runtime_state_source(op, error))
    }

    /// Prepare this group-backed owner for one provider-native write binding.
    ///
    /// # Errors
    /// Returns a provider preparation error when the group has no device-write
    /// path for this layout.
    #[doc(hidden)]
    pub fn prepare_device_write(
        &mut self,
        op: &'static str,
    ) -> crate::Result<Box<dyn PreparedDeviceAccess + '_>>
    where
        T: TensorScalar + 'static,
    {
        let layout = group_physical_layout(&self.storage.group);
        self.storage
            .group
            .prepare_device_write_for_layout::<T>(&layout)
            .map_err(|error| crate::Error::runtime_state_source(op, error))
    }
}

impl<T, R: TensorRank> TypedTensor<T, R, Dynamic> {
    /// Checked narrowing to the statically host-owned representation.
    ///
    /// Fails without consuming ownership of the source tensor.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let dynamic = TypedTensor::<i32>::from_vec_col_major(vec![1], vec![7])?;
    /// let host = dynamic.into_host().unwrap();
    /// assert_eq!(host.as_slice(), &[7]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when it is
    /// group-backed rather than plain host storage.
    #[allow(clippy::result_large_err)]
    pub fn into_host(self) -> Result<TypedTensor<T, R, Host>, ReinterpretError<Self>> {
        let TypedTensor {
            shape,
            placement,
            layout,
            col_major_compact,
            storage,
        } = self;
        match storage {
            // This is the only way a value becomes `TypedTensor<_, _, Host>`, so it is where the
            // representation's one invariant is established: a host-backed tensor never carries a
            // device memory label. `TypedTensor::set_placement` refuses that label on host storage,
            // and the buffers that reach here are built with a matching one, so the narrowing only
            // has to move the payload across; an entry point that takes `Host` may skip a runtime
            // placement check (the CPU entry points narrow once, through `TensorRead::try_host`).
            DynamicStorage::Host(host) => Ok(TypedTensor {
                shape,
                placement,
                layout,
                col_major_compact,
                storage: host,
            }),
            DynamicStorage::Group(group) => Err(ReinterpretError::new(
                TypedTensor {
                    shape,
                    placement,
                    layout,
                    col_major_compact,
                    storage: DynamicStorage::Group(group),
                },
                crate::Error::runtime_state(
                    "TypedTensor::into_host",
                    "the tensor is group-backed rather than plain host storage",
                ),
            )),
        }
    }

    /// Checked narrowing to the group-backed representation.
    ///
    /// Fails without consuming ownership of the source tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Gpu, Host, TypedTensor};
    /// let host = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![2.0])?;
    /// let dynamic = host.promote()?.into_dynamic();
    /// let gpu: TypedTensor<f64, DynRank, Gpu> = dynamic.into_gpu().map_err(|f| f.into_parts().1)?;
    /// assert_eq!(gpu.host_data()?, &[2.0]);
    /// let plain = TypedTensor::<f64>::from_vec_col_major(vec![1], vec![2.0])?;
    /// assert!(plain.into_gpu().is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when it is a
    /// plain host owner rather than a group-backed one.
    #[allow(clippy::result_large_err)]
    pub fn into_gpu(self) -> Result<TypedTensor<T, R, Gpu>, ReinterpretError<Self>> {
        let TypedTensor {
            shape,
            placement,
            layout,
            col_major_compact,
            storage,
        } = self;
        match storage {
            DynamicStorage::Group(group) => Ok(TypedTensor {
                shape,
                placement,
                layout,
                col_major_compact,
                storage: group,
            }),
            DynamicStorage::Host(host) => Err(ReinterpretError::new(
                TypedTensor {
                    shape,
                    placement,
                    layout,
                    col_major_compact,
                    storage: DynamicStorage::Host(host),
                },
                crate::Error::runtime_state(
                    "TypedTensor::into_gpu",
                    "the tensor is a plain host owner rather than group-backed storage",
                ),
            )),
        }
    }
}

impl<T, R: TensorRank> TypedTensor<T, R, Dynamic> {
    /// Replace placement metadata without changing the storage buffer.
    ///
    /// Placement is metadata on top of the payload, and it must describe it:
    /// a plain host payload accepts [`MemoryKind::PinnedHost`],
    /// [`MemoryKind::UnpinnedHost`] or [`MemoryKind::Other`], a backend payload
    /// accepts [`MemoryKind::Device`], [`MemoryKind::Managed`] or
    /// [`MemoryKind::Other`], and the two contradicting pairs are refused.
    /// This is the only place a payload and a label meet after construction, so
    /// refusing here is what lets every consumer answer "is this host memory?"
    /// from the payload alone instead of re-reading the label.
    ///
    /// Only the runtime union can be relabelled. A [`Host`] or [`Gpu`] owner
    /// keeps the placement it was built with; move it through `into_dynamic()`
    /// first to relabel it.
    ///
    /// ```compile_fail
    /// use tenferro_tensor::{DynRank, Host, Placement, TypedTensor};
    /// let mut host = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![1.0])?;
    /// host.set_placement(Placement::default());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{MemoryKind, Placement, TypedTensor};
    ///
    /// let mut t = TypedTensor::<f64>::from_vec_col_major(vec![1], vec![1.0]).unwrap();
    /// t.set_placement(Placement {
    ///     memory_kind: MemoryKind::PinnedHost,
    ///     device: None,
    ///     cpu_affinity: None,
    /// })?;
    /// assert_eq!(t.placement().memory_kind, MemoryKind::PinnedHost);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] when `placement.memory_kind`
    /// names a memory class the payload cannot be, and stores nothing in that
    /// case.
    pub fn set_placement(&mut self, placement: Placement) -> crate::Result<()> {
        validate_placement_for_payload(
            "TypedTensor::set_placement",
            self.is_host_memory(),
            &placement,
        )?;
        self.placement = placement;
        Ok(())
    }

    /// Replace only CPU routing/locality metadata without changing storage.
    ///
    /// Device, memory kind, backend allocation domain, and allocation identity
    /// remain unchanged.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{CpuDomainId, TypedTensor};
    ///
    /// let mut tensor = TypedTensor::<f64>::from_vec_col_major(vec![1], vec![1.0])?;
    /// tensor.set_cpu_affinity(Some(CpuDomainId::new(4)));
    /// assert_eq!(tensor.placement().cpu_affinity, Some(CpuDomainId::new(4)));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn set_cpu_affinity(&mut self, cpu_affinity: Option<CpuDomainId>) {
        self.placement.cpu_affinity = cpu_affinity;
    }

    /// Whether this owner's payload is host-addressed memory.
    ///
    /// This is the one host/device answer in the workspace: the payload
    /// decides, never [`Placement::memory_kind`]. A plain host payload and a
    /// CPU-resident allocation group are host memory; a group backed by another
    /// provider is not. CPU and linalg entry points both ask this question, so
    /// a tensor cannot be host memory for one and device memory for the other.
    /// [`Self::set_placement`] refuses a label this answer contradicts, so the
    /// two never disagree.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TypedTensor;
    ///
    /// let host = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0])?;
    /// assert!(host.is_host_memory());
    /// assert!(host.as_view().is_host_memory());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn is_host_memory(&self) -> bool {
        match &self.storage {
            DynamicStorage::Host(_) => true,
            // The same root fact `as_view()` reads to choose a host slice over a
            // root handle, so an owner and its views cannot answer differently.
            DynamicStorage::Group(core) => core.group.payload_is_host_memory(),
        }
    }

    /// Layout that reflects the owned storage rather than the compact shape.
    ///
    /// [`Self::layout`] reports the compact construction layout. A
    /// root-preserving extraction may instead carry a nonzero descriptor offset
    /// and fewer logical elements than the backing root, so callers that
    /// canonicalize an owned tensor must use this accessor.
    pub(crate) fn physical_layout(&self) -> TensorLayout<R> {
        match &self.storage {
            DynamicStorage::Host(_) => self.compact_layout(),
            DynamicStorage::Group(core) => group_physical_layout(&core.group),
        }
    }
}

/// Descriptor layout of a group-backed owner over its whole backing root.
///
/// The descriptor is the storage truth for a root-preserving extraction, so its
/// offset and backing length override the compact logical shape cached on the
/// tensor.
fn group_physical_layout<R: TensorRank>(core: &OwnedTensorGroup<R>) -> TensorLayout<R> {
    let descriptor = core
        .group
        .descriptor_layout(core.slot)
        .unwrap_or_else(|| unreachable!("a live group carries its descriptor layout"));
    let shape = R::shape_from_vec(shape_vec(descriptor.shape()))
        .unwrap_or_else(|err| unreachable!("validated descriptor shape: {err:?}"));
    let strides = R::strides_from_vec(stride_vec(descriptor.strides()))
        .unwrap_or_else(|err| unreachable!("validated descriptor strides: {err:?}"));
    let buffer_len = core
        .group
        .descriptor_backing_len(core.slot)
        .unwrap_or_else(|| unreachable!("a live group carries its root length"));
    TensorLayout::<R>::from_parts(shape, strides, descriptor.offset(), buffer_len)
        .unwrap_or_else(|err| unreachable!("validated descriptor layout: {err:?}"))
}

/// Contiguous logical element range of a group-backed owner inside its root.
pub(in crate::types) fn group_logical_range<R: TensorRank>(
    core: &OwnedTensorGroup<R>,
    op: &'static str,
) -> crate::Result<std::ops::Range<usize>> {
    core.group
        .descriptor_logical_range(core.slot)
        .ok_or_else(|| crate::Error::validation(op, ValidationError::NonContiguousViewAsSlice))
}

impl<T> TypedTensor<T, DynRank, Dynamic> {
    /// Relabel this owned tensor's shape in place, without touching its elements.
    ///
    /// An owned tensor is always compact column-major, so a reshape with the
    /// same element count is metadata-only. Returns `false`, leaving the tensor
    /// unchanged, for an overflowing shape, a mismatched element count, or a
    /// group-backed tensor whose descriptor is not the whole compact root; a
    /// copying reshape then reports the error.
    ///
    /// A group-backed tensor is the runtime union's device form: the descriptor
    /// owns the layout, so a successful relabel rewrites the descriptor too. That
    /// is what lets the execution path move a device buffer instead of copying it
    /// (tenferro-rs#2790), and it stays metadata-only because only a descriptor
    /// that is compact from offset zero over its whole root qualifies.
    pub fn try_reshape_in_place(&mut self, shape: &[usize]) -> bool
    where
        T: TensorScalar,
    {
        const OP: &str = "TypedTensor::try_reshape_in_place";
        let (Ok(from), Ok(to)) = (
            checked_view_element_count(self.shape.as_ref(), OP),
            checked_view_element_count(shape, OP),
        ) else {
            return false;
        };
        if from != to {
            return false;
        }
        let Ok(layout) = col_major_strides(shape) else {
            return false;
        };
        match &self.storage {
            DynamicStorage::Host(_) => {
                self.shape = shape_vec(shape);
                self.layout = layout;
                self.col_major_compact = true;
                true
            }
            DynamicStorage::Group(storage) => {
                let core = &*storage.group;
                // A sub-view of a wider root is compact too, but its logical
                // elements do not start at offset zero of the allocation, so
                // relabelling would read the wrong bytes.
                let Ok(range) = group_logical_range(core, OP) else {
                    return false;
                };
                if range != (0..from) {
                    return false;
                }
                // The descriptor is the storage truth, so it has to be rewritten
                // before the cached shape and layout are.
                let placeholder = DynamicStorage::Host(HostStorage {
                    data: HostData::new(Vec::new()),
                });
                let DynamicStorage::Group(storage) =
                    std::mem::replace(&mut self.storage, placeholder)
                else {
                    unreachable!("the storage was just matched as group-backed")
                };
                let OwnedTensorGroup {
                    group,
                    slot,
                    allocation_index,
                    ..
                } = *storage.group;
                let reshaped = group
                    .update_descriptor_layout(slot, shape.to_vec(), layout.to_vec(), 0)
                    .map_err(|(group, _error)| group);
                let group = match reshaped {
                    Ok(group) => group,
                    Err(group) => {
                        // The descriptor is unchanged, so the tensor goes back as
                        // it was and the caller's copying reshape reports.
                        self.restore_group(group, slot, allocation_index);
                        return false;
                    }
                };
                self.restore_group(group, slot, allocation_index);
                self.shape = shape_vec(shape);
                self.layout = layout;
                self.col_major_compact = true;
                true
            }
        }
    }

    /// Put a consumed group back into this tensor, re-deriving its host view.
    fn restore_group(
        &mut self,
        group: AllocationGroup,
        slot: DescriptorSlot,
        allocation_index: AllocationSlot,
    ) where
        T: TensorScalar,
    {
        let (host_ptr, host_byte_len) = host_metadata::<T>(&group, slot);
        self.storage = DynamicStorage::Group(GroupStorage {
            group: Box::new(OwnedTensorGroup {
                group,
                slot,
                allocation_index,
                host_ptr,
                host_byte_len,
                _rank: std::marker::PhantomData,
            }),
        });
    }
}

/// Refuse a label a payload demonstrably contradicts.
///
/// One fact has one owner: the payload. A plain host payload is a Rust slice, so
/// `MemoryKind::Device` or `Managed` on one names memory it definitely does not
/// have; that is the contradiction this check refuses, and it is what keeps
/// "host memory labelled device-resident" out of the workspace.
///
/// The opposite direction stays legal on purpose. A backend payload is an opaque
/// [`BackendAllocation`](crate::BackendAllocation), so this crate cannot decide
/// whether the handle is device memory or host-mapped; the runtime labels such a
/// payload with the caller's storage class, and `MemoryKind::Other` is likewise
/// unmodelled. Refusing those would turn a routing key into an unrepresentable
/// state without removing a single alias risk.
///
/// Enforced where an owned tensor is built with an explicit placement and in
/// [`TypedTensor::set_placement`], the only two ways a payload and a label meet.
pub(in crate::types) fn validate_placement_for_payload(
    op: &'static str,
    payload_is_host: bool,
    placement: &Placement,
) -> crate::Result<()> {
    let contradicts = payload_is_host
        && matches!(
            placement.memory_kind,
            MemoryKind::Device | MemoryKind::Managed
        );
    if contradicts {
        return Err(crate::Error::runtime_state(
            op,
            format!(
                "the placement says {:?} but the payload is plain host memory; a host payload cannot be device memory",
                placement.memory_kind
            ),
        ));
    }
    Ok(())
}
