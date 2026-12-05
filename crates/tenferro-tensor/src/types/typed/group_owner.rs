//! Allocation-group owner support for `TypedTensor`.

use crate::memory::{Placement, PreparedDeviceAccess, StorageBuffer};
use crate::storage::{AllocationGroup, DescriptorSlot, GroupError, GroupReadView, GroupWriteView};
use crate::types::{HostData, OwnedTensorGroup, TensorScalar};
use std::fmt::Debug;
use std::marker::PhantomData;
use std::mem::size_of;
use std::num::NonZeroUsize;
use tenferro_tensor_core::{DynRank, TensorLayout, TensorRank};

impl<T> std::fmt::Debug for HostData<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HostData")
            .field("pooled", &self.recycler.is_some())
            .finish_non_exhaustive()
    }
}

impl<T> HostData<T> {
    pub(in crate::types) fn new(data: Vec<T>) -> Self {
        Self {
            buffer: StorageBuffer::Host(data),
            recycler: None,
        }
    }

    pub(in crate::types) fn into_vec(mut self) -> Vec<T> {
        self.recycler = None;
        match std::mem::replace(&mut self.buffer, StorageBuffer::Host(Vec::new())) {
            StorageBuffer::Host(data) => data,
            StorageBuffer::Backend(_) => unreachable!("plain host storage is host-owned"),
        }
    }

    pub(in crate::types) fn as_slice(&self) -> &[T] {
        match &self.buffer {
            StorageBuffer::Host(data) => data,
            StorageBuffer::Backend(_) => unreachable!("plain host storage is host-owned"),
        }
    }

    pub(in crate::types) fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.buffer {
            StorageBuffer::Host(data) => data,
            StorageBuffer::Backend(_) => unreachable!("plain host storage is host-owned"),
        }
    }
}

impl<T> Drop for HostData<T> {
    fn drop(&mut self) {
        let Some(recycler) = self.recycler.take().and_then(|weak| weak.upgrade()) else {
            return;
        };
        if let StorageBuffer::Host(data) = &mut self.buffer {
            recycler.recycle(std::mem::take(data));
        }
    }
}

impl<R: TensorRank> Debug for OwnedTensorGroup<R> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OwnedTensorGroup")
            .field("slot", &self.slot)
            .finish_non_exhaustive()
    }
}

impl<R: TensorRank> OwnedTensorGroup<R> {
    pub(in crate::types) fn from_host_vec<T: TensorScalar>(
        shape: R::Shape,
        data: Vec<T>,
    ) -> crate::Result<Self> {
        let (group, slot) = AllocationGroup::from_host_vec::<T, R>(shape, data)
            .map_err(|error| group_error("TypedTensor::from_host_vec", error))?;
        let allocation_index = group
            .allocation_index(slot)
            .map_err(|error| group_error("TypedTensor::from_host_vec", error))?;
        let (host_ptr, host_byte_len) = host_metadata::<T>(&group, slot);
        Ok(Self {
            group,
            slot,
            allocation_index,
            host_ptr,
            host_byte_len,
            _rank: PhantomData,
        })
    }

    pub(in crate::types) fn from_backend_buffer<T: TensorScalar + Send + Sync + 'static>(
        shape: R::Shape,
        buffer: StorageBuffer<T>,
        placement: Placement,
    ) -> crate::Result<Self> {
        let (mut group, slot) = AllocationGroup::from_backend_buffer::<T, R>(shape, buffer)
            .map_err(|error| group_error("TypedTensor::from_backend_buffer", error))?;
        group
            .set_descriptor_placement(slot, placement)
            .map_err(|error| group_error("TypedTensor::from_backend_buffer", error))?;
        let allocation_index = group
            .allocation_index(slot)
            .map_err(|error| group_error("TypedTensor::from_backend_buffer", error))?;
        let (host_ptr, host_byte_len) = host_metadata::<T>(&group, slot);
        Ok(Self {
            group,
            slot,
            allocation_index,
            host_ptr,
            host_byte_len,
            _rank: PhantomData,
        })
    }

    pub(in crate::types) fn view<T: TensorScalar>(&self) -> crate::Result<GroupReadView<'_, T, R>> {
        self.group
            .view(self.slot)
            .map_err(|error| group_error("TypedTensor::group_view", error))
    }

    pub(in crate::types) fn view_dyn<T: TensorScalar>(
        &self,
    ) -> crate::Result<GroupReadView<'_, T, DynRank>> {
        self.group
            .view(self.slot)
            .map_err(|error| group_error("TypedTensor::group_view", error))
    }

    pub(in crate::types) fn view_mut<T: TensorScalar>(
        &mut self,
    ) -> crate::Result<GroupWriteView<'_, T, R>> {
        self.group
            .view_mut(self.slot)
            .map_err(|error| group_error("TypedTensor::group_view_mut", error))
    }

    pub(in crate::types) fn view_mut_dyn<T: TensorScalar>(
        &mut self,
    ) -> crate::Result<GroupWriteView<'_, T, DynRank>> {
        self.group
            .view_mut(self.slot)
            .map_err(|error| group_error("TypedTensor::group_view_mut", error))
    }

    pub(in crate::types) fn prepare_device_read_for_layout<T: TensorScalar>(
        &self,
        layout: &TensorLayout<R>,
    ) -> crate::Result<Box<dyn PreparedDeviceAccess + '_>> {
        self.group
            .prepare_device_read_for_layout::<T, R>(self.slot, layout)
            .map_err(|error| {
                crate::Error::runtime_state_source("TypedTensor::prepare_device_read", error)
            })
    }

    pub(in crate::types) fn prepare_device_write_for_layout<T: TensorScalar>(
        &mut self,
        layout: &TensorLayout<R>,
    ) -> crate::Result<Box<dyn PreparedDeviceAccess + '_>> {
        self.group
            .prepare_device_write_for_layout::<T, R>(self.slot, layout)
            .map_err(|error| {
                crate::Error::runtime_state_source("TypedTensor::prepare_device_write", error)
            })
    }

    pub(in crate::types) fn host_buffer<T: 'static>(&self) -> Option<&StorageBuffer<T>> {
        self.group.host_buffer_at::<T>(self.allocation_index)
    }

    pub(in crate::types) fn host_slice<T>(&self) -> crate::Result<&[T]> {
        let Some(pointer) = self.host_ptr else {
            return Err(crate::Error::runtime_state(
                "TypedTensor::host_data",
                "backend storage cannot be borrowed as host data; download explicitly first",
            ));
        };
        let element_size = size_of::<T>();
        let Some(element_count) = self.host_byte_len.checked_div(element_size) else {
            return Err(crate::Error::runtime_state(
                "TypedTensor::host_data",
                "host allocation byte length is not aligned to the requested dtype",
            ));
        };
        // SAFETY: the pointer and byte length were captured from the unique
        // root's full host allocation; the root cannot resize while borrowed.
        Ok(unsafe { std::slice::from_raw_parts(pointer.get() as *const T, element_count) })
    }

    pub(in crate::types) fn host_slice_mut<T>(&mut self) -> crate::Result<&mut [T]> {
        let Some(pointer) = self.host_ptr else {
            return Err(crate::Error::runtime_state(
                "TypedTensor::host_data_mut",
                "backend storage cannot be borrowed as host data; download explicitly first",
            ));
        };
        let element_size = size_of::<T>();
        let Some(element_count) = self.host_byte_len.checked_div(element_size) else {
            return Err(crate::Error::runtime_state(
                "TypedTensor::host_data_mut",
                "host allocation byte length is not aligned to the requested dtype",
            ));
        };
        // SAFETY: the pointer and byte length were captured from the unique
        // root; this method has the only mutable borrow of that root.
        Ok(unsafe { std::slice::from_raw_parts_mut(pointer.get() as *mut T, element_count) })
    }

    pub(in crate::types) fn backend_buffer<T: 'static>(&self) -> Option<&StorageBuffer<T>> {
        self.group.backend_buffer::<T>(self.slot)
    }

    pub(in crate::types) fn backend_buffer_mut<T: 'static>(
        &mut self,
    ) -> Option<&mut StorageBuffer<T>> {
        self.group.backend_buffer_mut::<T>(self.slot)
    }

    // INVARIANT: the failure carrier must return the unchanged group owner, so
    // the wide `(Self, Error)` pair is deliberate rather than a boxing bug.
    #[allow(clippy::result_large_err)]
    pub(in crate::types) fn into_host_vec<T: 'static>(
        self,
    ) -> std::result::Result<Vec<T>, (Self, crate::Error)> {
        if self.backend_buffer::<T>().is_some() {
            return Err((
                self,
                crate::Error::runtime_state(
                    "TypedTensor::into_host_vec",
                    "backend buffers cannot be exported as host Vec; download the tensor first",
                ),
            ));
        }
        let OwnedTensorGroup {
            group,
            slot,
            allocation_index,
            host_ptr,
            host_byte_len,
            ..
        } = self;
        match group.into_host_vec::<T>(slot) {
            Ok(data) => Ok(data),
            Err((group, error)) => Err((
                OwnedTensorGroup {
                    group,
                    slot,
                    allocation_index,
                    host_ptr,
                    host_byte_len,
                    _rank: PhantomData,
                },
                crate::Error::runtime_state("TypedTensor::into_host_vec", error),
            )),
        }
    }

    pub(in crate::types) fn into_parts(self) -> (AllocationGroup, DescriptorSlot) {
        (self.group, self.slot)
    }

    #[allow(clippy::result_large_err)]
    pub(in crate::types) fn reinterpret<T: TensorScalar, U: TensorScalar>(
        self,
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: isize,
    ) -> Result<OwnedTensorGroup<DynRank>, (Self, crate::Error)> {
        let OwnedTensorGroup {
            group,
            slot,
            allocation_index,
            host_ptr,
            host_byte_len,
            _rank: _,
        } = self;
        match group.reinterpret_descriptor::<T, U>(slot, shape, strides, offset) {
            Ok(group) => Ok(OwnedTensorGroup {
                group,
                slot,
                allocation_index,
                host_ptr,
                host_byte_len,
                _rank: PhantomData,
            }),
            Err((group, error)) => Err((
                OwnedTensorGroup {
                    group,
                    slot,
                    allocation_index,
                    host_ptr,
                    host_byte_len,
                    _rank: PhantomData,
                },
                group_error("TypedTensor::reinterpret", error),
            )),
        }
    }
}

pub(in crate::types) fn host_metadata<T: TensorScalar>(
    group: &AllocationGroup,
    slot: DescriptorSlot,
) -> (Option<NonZeroUsize>, usize) {
    group
        .host_root_metadata::<T>(slot)
        .map_or((None, 0), |(pointer, byte_len)| {
            // INVARIANT: `host_root_metadata` reports the base address of the group's live
            // host allocation, which is non-null for any slice, empty included.
            (NonZeroUsize::new(pointer), byte_len)
        })
}

pub(in crate::types) fn group_error(op: &'static str, error: GroupError) -> crate::Error {
    crate::Error::runtime_state(op, error.to_string())
}

impl<R: TensorRank> OwnedTensorGroup<R> {
    /// Whether this group's slot is host-addressed memory.
    pub(in crate::types) fn payload_is_host_memory(&self) -> bool {
        !self.group.slot_root_is_backend(self.slot)
    }

    /// Whether this group's descriptor names a non-CPU provider.
    pub(in crate::types) fn is_backend_buffer(&self) -> bool {
        !matches!(
            self.group.provider_kind(self.slot),
            None | Some(crate::storage::ProviderKind::Cpu)
        )
    }
}
