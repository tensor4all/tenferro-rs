//! Constructors for typed tensors and typed tensor views.

use crate::error::ReinterpretError;
use crate::memory::{
    default_placement, AllocationDomainId, AllocationId, BackendStorage, Placement,
    PreparedDeviceAccess, StorageBuffer,
};
use crate::storage::{AllocationGroup, DescriptorSlot};
use crate::types::layout::{
    tensor_layout_error, try_checked_shape_len, try_compact_layout, try_shape_product,
};
use crate::types::typed::group_owner::{group_error, host_metadata};
use crate::types::typed::residency::{group_logical_range, validate_placement_for_payload};
use crate::types::{
    promote_host_group, row_major_reorder, shape_vec, shape_vec_zeros, stride_vec,
    strides_are_col_major_compact, DynamicStorage, GroupStorage, HostData, HostStorage,
    OwnedTensorGroup, Representation, TensorScalar, TensorStorageRef, TensorStorageRefMut,
    TypedTensor, TypedTensorView, TypedTensorViewMut,
};
use num_traits::{One, Zero};
use std::marker::PhantomData;
use std::mem::size_of;
use tenferro_tensor_core::{DynRank, Rank, TensorLayout, TensorRank, ValidationError};

#[cfg(doc)]
use crate::types::Tensor;

fn typed_tensor_from_vec_col_major<T, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
    data: Vec<T>,
    op: &'static str,
) -> crate::Result<TypedTensor<T, R>> {
    try_typed_tensor_from_host_col_major(shape, HostData::new(data), default_placement(), op)
}

fn try_typed_tensor_from_host_col_major<T, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
    data: HostData<T>,
    placement: Placement,
    op: &'static str,
) -> crate::Result<TypedTensor<T, R>> {
    let shape = shape
        .into_rank_shape()
        .map_err(|err| tensor_layout_error(op, err))?;
    let layout = tenferro_tensor_core::col_major_strides(shape.as_ref())
        .map_err(|err| tensor_layout_error(op, err))?;
    try_checked_shape_len(shape.as_ref(), data.as_slice().len(), op)?;
    validate_placement_for_payload(op, true, &placement)?;
    Ok(TypedTensor {
        shape,
        placement,
        layout,
        col_major_compact: true,
        storage: DynamicStorage::Host(HostStorage { data }),
    })
}

fn typed_tensor_zeros<T: TensorScalar + Zero, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
) -> crate::Result<TypedTensor<T, R>> {
    try_typed_tensor_zeros(shape)
}

fn try_typed_tensor_zeros<T: TensorScalar + Clone + Zero, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
) -> crate::Result<TypedTensor<T, R>> {
    let layout = try_compact_layout(shape, "zeros")?;
    let n = try_shape_product(layout.shape(), "zeros")?;
    typed_tensor_from_vec_col_major(
        R::shape_from_vec(shape_vec(layout.shape()))
            .map_err(|err| tensor_layout_error("zeros", err))?,
        vec![T::zero(); n],
        "zeros",
    )
}

fn typed_tensor_ones<T: TensorScalar + One + Zero, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
) -> crate::Result<TypedTensor<T, R>> {
    try_typed_tensor_ones(shape)
}

fn try_typed_tensor_ones<T: TensorScalar + Clone + One + Zero, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
) -> crate::Result<TypedTensor<T, R>> {
    let layout = try_compact_layout(shape, "ones")?;
    let n = try_shape_product(layout.shape(), "ones")?;
    typed_tensor_from_vec_col_major(
        R::shape_from_vec(shape_vec(layout.shape()))
            .map_err(|err| tensor_layout_error("ones", err))?,
        vec![T::one(); n],
        "ones",
    )
}

fn typed_tensor_from_buffer_col_major<T: TensorScalar + Send + Sync + 'static, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
    buffer: StorageBuffer<T>,
    placement: Placement,
) -> crate::Result<TypedTensor<T, R>> {
    try_typed_tensor_from_buffer_col_major(shape, buffer, placement)
}

#[doc(hidden)]
fn typed_tensor_from_backend_allocation<T: TensorScalar + Send + Sync + 'static, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
    allocation: Box<dyn crate::BackendAllocation>,
    placement: Placement,
) -> crate::Result<TypedTensor<T, R>> {
    let layout = try_compact_layout(shape, "from_backend_allocation")?;
    let group_shape = R::shape_from_vec(shape_vec(layout.shape()))
        .map_err(|err| tensor_layout_error("from_backend_allocation", err))?;
    let shape = group_shape.clone();
    let (mut group, slot) =
        AllocationGroup::from_backend_allocation::<T, R>(group_shape, allocation)
            .map_err(|error| group_error("TypedTensor::from_backend_allocation", error))?;
    group
        .set_descriptor_placement(slot, placement.clone())
        .map_err(|error| group_error("TypedTensor::from_backend_allocation", error))?;
    let allocation_index = group
        .allocation_index(slot)
        .map_err(|error| group_error("TypedTensor::from_backend_allocation", error))?;
    let (host_ptr, host_byte_len) = host_metadata::<T>(&group, slot);
    Ok(TypedTensor {
        shape,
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
    })
}

fn try_typed_tensor_from_buffer_col_major<
    T: TensorScalar + Send + Sync + 'static,
    R: TensorRank,
>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
    buffer: StorageBuffer<T>,
    placement: Placement,
) -> crate::Result<TypedTensor<T, R>> {
    match buffer {
        StorageBuffer::Host(data) => try_typed_tensor_from_host_col_major(
            shape,
            HostData::from_buffer(data),
            placement,
            "from_buffer_col_major",
        ),
        StorageBuffer::Backend(buffer) => {
            let layout = try_compact_layout(shape, "from_buffer_col_major")?;
            try_checked_shape_len(layout.shape(), buffer.len(), "from_buffer_col_major")?;
            let group_shape = R::shape_from_vec(shape_vec(layout.shape()))
                .map_err(|err| tensor_layout_error("from_buffer_col_major", err))?;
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
                storage: DynamicStorage::Group(GroupStorage {
                    group: Box::new(group),
                }),
            })
        }
    }
}

impl<T: TensorScalar + Zero, R: TensorRank> TypedTensor<T, R> {
    /// Allocate a zero-filled tensor.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TypedTensor;
    ///
    /// let t = TypedTensor::<f64>::zeros(vec![2, 3]).unwrap();
    /// assert_eq!(t.n_elements(), 6);
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when shape
    /// product or compact-stride arithmetic overflows.
    /// A vector or slice with a different static rank returns
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`].
    pub fn zeros(shape: impl tenferro_tensor_core::IntoRankShape<R>) -> crate::Result<Self> {
        typed_tensor_zeros(shape)
    }
}

impl<T: TensorScalar + One + Zero, R: TensorRank> TypedTensor<T, R> {
    /// Allocate a one-filled tensor.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TypedTensor;
    ///
    /// let t = TypedTensor::<f64>::ones(vec![2]).unwrap();
    /// assert_eq!(t.host_data().unwrap(), &[1.0, 1.0]);
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when shape
    /// product or compact-stride arithmetic overflows.
    /// A vector or slice with a different static rank returns
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`].
    pub fn ones(shape: impl tenferro_tensor_core::IntoRankShape<R>) -> crate::Result<Self> {
        typed_tensor_ones(shape)
    }
}

impl<T, R: TensorRank> TypedTensor<T, R> {
    /// Adopt a column-major host `Vec<T>` with no scalar, copy or thread-safety bound.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{Rank, TypedTensor};
    /// struct Custom(String);
    /// let tensor = TypedTensor::<Custom, Rank<2>>::from_vec_col_major(
    ///     [1, 2], vec![Custom("a".into()), Custom("b".into())],
    /// )?;
    /// assert_eq!(tensor.get(&[0, 1])?.0.as_str(), "b");
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Returns [`crate::Error::Validation`] for a rank mismatch, shape/data
    /// length mismatch or shape/stride arithmetic overflow.
    pub fn from_vec_col_major(
        shape: impl tenferro_tensor_core::IntoRankShape<R>,
        data: Vec<T>,
    ) -> crate::Result<Self> {
        typed_tensor_from_vec_col_major(shape, data, "from_vec_col_major")
    }

    /// Explicitly import row-major host values into column-major storage.
    ///
    /// Clones each input element once; no backend or scalar registration is used.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{Rank, TypedTensor};
    /// let tensor = TypedTensor::<i32, Rank<2>>::from_vec_row_major(
    ///     [2, 3], vec![1, 2, 3, 4, 5, 6],
    /// )?;
    /// assert_eq!(tensor.get(&[1, 0])?, &4);
    /// assert_eq!(tensor.get(&[0, 2])?, &3);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Returns [`crate::Error::Validation`] for a rank, shape-length or stride overflow,
    /// or when the shape product disagrees with the input length.
    pub fn from_vec_row_major(
        shape: impl tenferro_tensor_core::IntoRankShape<R>,
        data: Vec<T>,
    ) -> crate::Result<Self>
    where
        T: Clone,
    {
        let op = "from_vec_row_major";
        let (shape, reordered) = row_major_reorder(shape, data, op)?;
        typed_tensor_from_vec_col_major(shape, reordered, op)
    }

    /// Consume this compact tensor and return the original host `Vec<T>`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let tensor = TypedTensor::<i32>::from_vec_col_major(vec![2], vec![1, 2])?;
    /// let data = tensor.into_host_vec().map_err(|failure| failure.into_parts().1)?;
    /// assert_eq!(data, vec![1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when the
    /// storage is device-only, the managed root cannot export a host vector, or
    /// a group-backed descriptor is not compact column-major
    /// ([`tenferro_tensor_core::ValidationError::NonContiguousViewAsSlice`]).
    pub fn into_host_vec(self) -> std::result::Result<Vec<T>, ReinterpretError<Self>>
    where
        T: 'static,
    {
        let TypedTensor {
            shape,
            placement,
            layout,
            col_major_compact,
            storage,
        } = self;
        match storage {
            DynamicStorage::Host(HostStorage { data }) => Ok(data.into_vec()),
            DynamicStorage::Group(GroupStorage { group }) => {
                let range = match group_logical_range(&group, "TypedTensor::into_host_vec") {
                    Ok(range) => range,
                    Err(error) => {
                        return Err(ReinterpretError::new(
                            TypedTensor {
                                shape,
                                placement,
                                layout,
                                col_major_compact,
                                storage: DynamicStorage::Group(GroupStorage { group }),
                            },
                            error,
                        ))
                    }
                };
                match group.into_host_buffer::<T>() {
                    Ok(buffer) => {
                        let mut data = buffer.into_vec();
                        // INVARIANT: the live descriptor's compact logical range
                        // was validated inside its root span, so the exported
                        // vector covers it.
                        debug_assert!(range.end <= data.len(), "descriptor range exceeds its root");
                        if range.start == 0 && range.end == data.len() {
                            Ok(data)
                        } else {
                            data.truncate(range.end);
                            data.drain(..range.start);
                            // The exported vector represents the logical extent only,
                            // so it must not retain the root's capacity.
                            data.shrink_to_fit();
                            Ok(data)
                        }
                    }
                    Err((group, error)) => Err(ReinterpretError::new(
                        TypedTensor {
                            shape,
                            placement,
                            layout,
                            col_major_compact,
                            storage: DynamicStorage::Group(GroupStorage {
                                group: Box::new(group),
                            }),
                        },
                        error,
                    )),
                }
            }
        }
    }

    /// Consume the original host vector along with its column-major shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let tensor = TypedTensor::<i32>::from_vec_col_major(vec![2, 1], vec![1, 2])?;
    /// let (shape, data) = tensor.into_vec_col_major().map_err(|failure| failure.into_parts().1)?;
    /// assert_eq!(shape, vec![2, 1]);
    /// assert_eq!(data, vec![1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when the
    /// storage is device-only, the managed root cannot export a host vector, or
    /// a group-backed descriptor is not compact column-major
    /// ([`tenferro_tensor_core::ValidationError::NonContiguousViewAsSlice`]).
    pub fn into_vec_col_major(
        self,
    ) -> std::result::Result<(Vec<usize>, Vec<T>), ReinterpretError<Self>>
    where
        T: 'static,
    {
        let shape = self.shape().to_vec();
        match self.into_host_vec() {
            Ok(data) => Ok((shape, data)),
            Err(failure) => Err(failure),
        }
    }

    /// Borrow the plain host values of this tensor.
    ///
    /// A group-backed owner extracted from a larger root exposes only its
    /// logical, compact values; [`Self::as_view`] retains the whole backing
    /// root when a caller needs to inspect elements outside the extent.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let tensor = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0])?;
    /// assert_eq!(tensor.host_data()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`crate::Error::RuntimeState`] for device-only storage and the
    /// non-compact-descriptor validation error for a strided owner.
    pub fn host_data(&self) -> crate::Result<&[T]> {
        match &self.storage {
            DynamicStorage::Host(HostStorage { data }) => Ok(data.as_slice()),
            DynamicStorage::Group(core) => {
                let data = core.group.host_slice::<T>()?;
                let range = group_logical_range(&core.group, "TypedTensor::host_data")?;
                data.get(range).ok_or_else(|| {
                    crate::Error::validation(
                        "TypedTensor::host_data",
                        ValidationError::ViewOutOfBounds,
                    )
                })
            }
        }
    }

    /// Borrow the logical host values as a flat column-major slice without
    /// copying.
    ///
    /// This is the value view of [`Self::host_data`]: a root-preserving
    /// extraction exposes only its compact logical slice, never the root prefix
    /// and never elements outside its extent.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let tensor = TypedTensor::<String>::from_vec_col_major([2], vec!["a".into(), "b".into()])?;
    /// assert_eq!(tensor.as_slice()?, &["a", "b"]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Device-only storage returns [`crate::Error::RuntimeState`].
    pub fn as_slice(&self) -> crate::Result<&[T]> {
        self.host_data()
    }

    /// Mutably borrow the plain host values of this tensor.
    ///
    /// The exclusive borrow covers exactly the logical, compact values of a
    /// root-preserving owner, so writes cannot reach elements outside its
    /// extent.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let mut tensor = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0])?;
    /// tensor.host_data_mut()?[0] = 5.0;
    /// assert_eq!(tensor.host_data()?, &[5.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`crate::Error::RuntimeState`] for device-only storage and the
    /// non-compact-descriptor validation error for a strided owner.
    pub fn host_data_mut(&mut self) -> crate::Result<&mut [T]> {
        match &mut self.storage {
            DynamicStorage::Host(HostStorage { data }) => Ok(data.as_mut_slice()),
            DynamicStorage::Group(core) => {
                let range = group_logical_range(&core.group, "TypedTensor::host_data_mut")?;
                let data = core.group.host_slice_mut::<T>()?;
                data.get_mut(range).ok_or_else(|| {
                    crate::Error::validation(
                        "TypedTensor::host_data_mut",
                        ValidationError::ViewOutOfBounds,
                    )
                })
            }
        }
    }

    /// Borrow an element by checked column-major multi-index.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let tensor = TypedTensor::<String>::from_vec_col_major([2], vec!["a".into(), "b".into()])?;
    /// assert_eq!(tensor.get(&[1])?, "b");
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Invalid rank, coordinates or offset return [`crate::Error::Validation`];
    /// device-only storage returns [`crate::Error::RuntimeState`].
    pub fn get(&self, indices: &[usize]) -> crate::Result<&T> {
        let offset = self.linear_offset(indices)?;
        self.host_data()?.get(offset).ok_or_else(|| {
            crate::Error::validation("TypedTensor::get", ValidationError::ViewOutOfBounds)
        })
    }

    /// Exclusively borrow an element by checked column-major multi-index.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let mut tensor = TypedTensor::<String>::from_vec_col_major([1], vec!["a".into()])?;
    /// *tensor.get_mut(&[0])? = "b".into();
    /// assert_eq!(tensor.get(&[0])?, "b");
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Invalid rank, coordinates or offset return [`crate::Error::Validation`];
    /// device-only storage returns [`crate::Error::RuntimeState`].
    pub fn get_mut(&mut self, indices: &[usize]) -> crate::Result<&mut T> {
        let offset = self.linear_offset(indices)?;
        self.host_data_mut()?.get_mut(offset).ok_or_else(|| {
            crate::Error::validation("TypedTensor::get_mut", ValidationError::ViewOutOfBounds)
        })
    }

    /// Make an explicit independent host copy with the same shape and placement.
    ///
    /// The dynamic `TypedTensor` does not implement [`Clone`] (only the
    /// host-only representation does): the copy reads host data, rejects
    /// device-only storage, and creates a new owner, so it is fallible. See
    /// [`Tensor::duplicate`] for the sharing alternatives.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::TypedTensor;
    /// let tensor = TypedTensor::<String>::from_vec_col_major([1], vec!["a".into()])?;
    /// assert_eq!(tensor.duplicate()?.get(&[0])?, "a");
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Device-only storage returns [`crate::Error::RuntimeState`]; invalid
    /// host metadata returns [`crate::Error::Validation`].
    pub fn duplicate(&self) -> crate::Result<Self>
    where
        T: Clone,
    {
        let mut copy = Self::from_vec_col_major(
            R::shape_from_vec(shape_vec(self.shape()))
                .map_err(|err| tensor_layout_error("TypedTensor::duplicate", err))?,
            self.host_data()?.to_vec(),
        )?;
        copy.set_placement(self.placement().clone())?;
        Ok(copy)
    }

    /// Create a tensor from an existing buffer and compact column-major layout.
    ///
    /// This preserves the owned tensor invariant that layout metadata is
    /// compact column-major, including for backend-owned buffers.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{StorageBuffer, Placement, TypedTensor};
    ///
    /// let tensor = TypedTensor::<f64>::from_buffer_col_major(
    ///     vec![2],
    ///     StorageBuffer::Host(vec![1.0, 2.0].into()),
    ///     Placement {
    ///         memory_kind: tenferro_tensor::MemoryKind::UnpinnedHost,
    ///         device: None,
    ///         cpu_affinity: None,
    ///     },
    /// )
    /// .unwrap();
    /// assert_eq!(tensor.shape(), &[2]);
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::ShapeDataLengthMismatch`] when
    /// the shape product differs from the buffer length,
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when shape or
    /// stride arithmetic overflows, or
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`] when a supplied
    /// rank-specific shape cannot be represented.
    pub fn from_buffer_col_major(
        shape: impl tenferro_tensor_core::IntoRankShape<R>,
        buffer: StorageBuffer<T>,
        placement: Placement,
    ) -> crate::Result<Self>
    where
        T: TensorScalar + Send + Sync + 'static,
    {
        typed_tensor_from_buffer_col_major(shape, buffer, placement)
    }

    /// Consume a scalar-independent provider root into one compact tensor.
    #[doc(hidden)]
    pub fn from_backend_allocation(
        shape: impl tenferro_tensor_core::IntoRankShape<R>,
        allocation: Box<dyn crate::BackendAllocation>,
        placement: Placement,
    ) -> crate::Result<Self>
    where
        T: TensorScalar + Send + Sync + 'static,
    {
        typed_tensor_from_backend_allocation(shape, allocation, placement)
    }

    /// Convert this tensor into static rank metadata after validating its rank.
    ///
    /// The buffer and placement are preserved. This method changes only the
    /// compile-time rank marker on the owned compact column-major tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Rank, TypedTensor};
    ///
    /// let tensor = TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![1.0; 6]).unwrap();
    /// let Ok(ranked) = tensor.try_into_rank::<2>() else {
    ///     panic!("a rank-2 tensor converts to two axes")
    /// };
    /// assert_eq!(ranked.shape(), &[2, 3]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when the
    /// typed rank does not match the existing shape, with
    /// [`crate::Error::Validation`] and
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`] as the cause,
    /// or when the compact rank layout overflows.
    pub fn try_into_rank<const N: usize>(
        self,
    ) -> std::result::Result<TypedTensor<T, Rank<N>>, ReinterpretError<Self>> {
        let op = "TypedTensor::try_into_rank";
        let actual = self.shape().len();
        let shape: [usize; N] = match self.shape().try_into() {
            Ok(shape) => shape,
            Err(_) => {
                return Err(ReinterpretError::new(
                    self,
                    tensor_layout_error(
                        op,
                        ValidationError::RankMismatch {
                            expected: N,
                            actual,
                        },
                    ),
                ))
            }
        };
        let layout = match TensorLayout::<Rank<N>>::compact(shape) {
            Ok(layout) => layout,
            Err(error) => return Err(ReinterpretError::new(self, tensor_layout_error(op, error))),
        };
        let TypedTensor {
            placement, storage, ..
        } = self;
        let storage = match storage {
            DynamicStorage::Host(host) => DynamicStorage::Host(host),
            DynamicStorage::Group(GroupStorage { group }) => DynamicStorage::Group(GroupStorage {
                group: Box::new(OwnedTensorGroup {
                    group: group.group,
                    slot: group.slot,
                    allocation_index: group.allocation_index,
                    host_ptr: group.host_ptr,
                    host_byte_len: group.host_byte_len,
                    _rank: PhantomData,
                }),
            }),
        };
        Ok(TypedTensor {
            shape,
            placement,
            layout: stride_vec(layout.strides()),
            col_major_compact: strides_are_col_major_compact(layout.shape(), layout.strides()),
            storage,
        })
    }

    /// Return the storage backing this tensor.
    ///
    /// This is an explicit storage-inspection API for backend glue and tests.
    /// Host value inspection should prefer [`TypedTensor::host_data`] when the
    /// caller requires host storage.
    ///
    /// # Panics
    ///
    /// Panics only if the typed descriptor and its single group owner are
    /// internally inconsistent.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{StorageBuffer, TypedTensor};
    ///
    /// let t = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap();
    /// assert!(matches!(t.buffer(), StorageBuffer::Host(_)));
    /// ```
    pub fn buffer(&self) -> &StorageBuffer<T>
    where
        T: 'static,
    {
        match &self.storage {
            DynamicStorage::Host(HostStorage { data }) => &data.buffer,
            DynamicStorage::Group(core) => core
                .group
                .host_buffer::<T>()
                .or_else(|| core.group.backend_buffer::<T>())
                .unwrap_or_else(|| unreachable!("typed tensor group storage mismatch")),
        }
    }

    /// Return the provider family for this tensor when backend-owned.
    #[doc(hidden)]
    pub fn backend_family(&self) -> Option<&'static str>
    where
        T: TensorScalar + 'static,
    {
        self.as_view().backend_family()
    }

    /// Return the opaque backend buffer for backend-owned tensors.
    #[doc(hidden)]
    pub fn backend_buffer(&self) -> Option<&dyn BackendStorage<T>>
    where
        T: 'static,
    {
        match &self.storage {
            DynamicStorage::Host(..) => None,
            DynamicStorage::Group(core) => match core.group.backend_buffer::<T>() {
                Some(StorageBuffer::Backend(buffer)) => Some(buffer.as_ref()),
                Some(StorageBuffer::Host(_)) | None => None,
            },
        }
    }

    /// Whether this tensor's backend storage is read-only inside tenferro.
    pub(crate) fn backend_is_read_only(&self) -> bool
    where
        T: 'static,
    {
        self.backend_buffer()
            .is_some_and(|buffer| buffer.is_read_only())
    }

    /// Return the mutable backend buffer for an exclusive owner borrow.
    #[doc(hidden)]
    pub fn backend_buffer_mut(&mut self) -> Option<&mut dyn BackendStorage<T>>
    where
        T: 'static,
    {
        let DynamicStorage::Group(core) = &mut self.storage else {
            return None;
        };
        match core.group.backend_buffer_mut::<T>()? {
            StorageBuffer::Host(_) => None,
            StorageBuffer::Backend(buffer) => Some(buffer.as_mut()),
        }
    }

    /// Prepare this backend tensor for one provider-native read binding.
    #[doc(hidden)]
    pub fn prepare_device_read(
        &self,
        op: &'static str,
    ) -> crate::Result<Box<dyn PreparedDeviceAccess + '_>>
    where
        T: TensorScalar + 'static,
    {
        let DynamicStorage::Group(core) = &self.storage else {
            return Err(crate::Error::runtime_state_source(
                op,
                crate::AccessError::Unsupported { backend: "host" },
            ));
        };
        let layout = self.physical_layout();
        core.group
            .prepare_device_read_for_layout::<T>(&layout)
            .map_err(|error| crate::Error::runtime_state_source(op, error))
    }

    /// Prepare this backend tensor for one provider-native write binding.
    #[doc(hidden)]
    pub fn prepare_device_write(
        &mut self,
        op: &'static str,
    ) -> crate::Result<Box<dyn PreparedDeviceAccess + '_>>
    where
        T: TensorScalar + 'static,
    {
        let layout = self.physical_layout();
        let DynamicStorage::Group(core) = &mut self.storage else {
            return Err(crate::Error::runtime_state_source(
                op,
                crate::AccessError::Unsupported { backend: "host" },
            ));
        };
        core.group
            .prepare_device_write_for_layout::<T>(&layout)
            .map_err(|error| crate::Error::runtime_state_source(op, error))
    }

    /// Element count of the tensor's backing storage.
    ///
    /// A root-preserving owner reports its whole backing root, not just the
    /// logical view extent, so layout validation for views and reshapes bounds
    /// against the real allocation.
    pub(crate) fn buffer_len(&self) -> usize
    where
        T: 'static,
    {
        match &self.storage {
            DynamicStorage::Host(HostStorage { data }) => data.as_slice().len(),
            DynamicStorage::Group(core) => core
                .group
                .group
                .descriptor_backing_len(core.group.slot)
                .unwrap_or_else(|| unreachable!("typed tensor group descriptor mismatch")),
        }
    }

    /// Return the shared-allocation domain carried by the backend buffer.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TypedTensor;
    ///
    /// let tensor = TypedTensor::<f32>::from_vec_col_major(vec![1], vec![1.0])?;
    /// assert_eq!(tensor.allocation_domain(), None);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn allocation_domain(&self) -> Option<AllocationDomainId>
    where
        T: 'static,
    {
        match &self.storage {
            DynamicStorage::Host(..) => None,
            DynamicStorage::Group(core) => core
                .group
                .group
                .backend_identity(core.group.slot)
                .map(|(domain, _)| domain),
        }
    }

    /// Return the stable physical backend allocation identity.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TypedTensor;
    ///
    /// let tensor = TypedTensor::<f32>::from_vec_col_major(vec![1], vec![1.0])?;
    /// assert_eq!(tensor.allocation_id(), None);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn allocation_id(&self) -> Option<AllocationId>
    where
        T: 'static,
    {
        match &self.storage {
            DynamicStorage::Host(..) => None,
            DynamicStorage::Group(core) => core
                .group
                .group
                .backend_identity(core.group.slot)
                .map(|(_, allocation)| allocation),
        }
    }

    /// Borrow this tensor as a typed view preserving rank and layout metadata.
    ///
    /// The view carries the descriptor's physical layout, so a root-preserving
    /// extraction exposes its full backing allocation with the logical slice at
    /// the descriptor offset.
    ///
    /// # Panics
    ///
    /// Panics only if the typed descriptor and its single group owner are
    /// internally inconsistent.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Rank, TypedTensor};
    ///
    /// let tensor = TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 2], vec![1.0; 4]).unwrap();
    /// let view = tensor.as_view();
    /// assert_eq!(view.strides(), &[1, 2]);
    /// ```
    pub fn as_view(&self) -> TypedTensorView<'_, T, R>
    where
        T: 'static,
    {
        let layout = self.physical_layout();
        let placement = self.placement.clone();
        match &self.storage {
            DynamicStorage::Host(HostStorage { data }) => TypedTensorView {
                buffer: TensorStorageRef::Host(data.as_slice()),
                root: None,
                layout,
                placement,
                _representation: std::marker::PhantomData,
            },
            DynamicStorage::Group(core) => {
                // Managed owners are constructed only with their matching preset T.
                let root = core
                    .group
                    .group
                    .view_raw::<T, R>(core.group.slot)
                    .unwrap_or_else(|error| {
                        unreachable!("typed tensor group descriptor mismatch: {error}")
                    });
                let buffer = if let Some(allocation) = root.backend_allocation() {
                    TensorStorageRef::Root(allocation)
                } else {
                    TensorStorageRef::Host(core.group.host_slice::<T>().unwrap_or_default())
                };
                TypedTensorView {
                    buffer,
                    root: Some(root),
                    layout,
                    placement,
                    _representation: std::marker::PhantomData,
                }
            }
        }
    }

    /// Mutably borrow this tensor as a typed view preserving rank and layout metadata.
    ///
    /// # Panics
    ///
    /// Panics only if the typed descriptor and its single group owner are
    /// internally inconsistent.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TypedTensor;
    ///
    /// let mut tensor = TypedTensor::<i32>::from_vec_col_major(vec![1], vec![1]).unwrap();
    /// *tensor.as_view_mut().get_mut(&[0]).unwrap() = 2;
    /// assert_eq!(tensor.as_slice().unwrap(), &[2]);
    /// ```
    pub fn as_view_mut(&mut self) -> TypedTensorViewMut<'_, T, R>
    where
        T: TensorScalar + 'static,
    {
        let layout = self.physical_layout();
        let placement = self.placement.clone();
        match &mut self.storage {
            DynamicStorage::Host(HostStorage { data }) => TypedTensorViewMut {
                buffer: TensorStorageRefMut::Host(data.as_mut_slice()),
                root: None,
                layout,
                placement,
                _representation: std::marker::PhantomData,
            },
            DynamicStorage::Group(core) => {
                let mut root = core.group.view_mut::<T>().unwrap_or_else(|error| {
                    unreachable!("typed tensor group descriptor mismatch: {error}")
                });
                let buffer = if let Some(StorageBuffer::Backend(buffer)) = root.backend_buffer_mut()
                {
                    TensorStorageRefMut::Backend(buffer.as_mut())
                } else {
                    TensorStorageRefMut::Host(root.host_slice_mut().unwrap_or_else(|error| {
                        unreachable!("typed tensor group descriptor is not host-backed: {error}")
                    }))
                };
                TypedTensorViewMut {
                    buffer,
                    root: Some(root),
                    layout,
                    placement,
                    _representation: std::marker::PhantomData,
                }
            }
        }
    }

    /// Borrow a read-only strided region view over this tensor's backend
    /// (device) buffer from explicit layout metadata.
    ///
    /// This is a metadata-only view: no data is copied or transferred. The
    /// layout's reachable element span is validated against the backend
    /// buffer's physical length. Host-backed tensors are rejected with an
    /// explicit backend error; host regions are expressed with
    /// [`TypedTensorView::from_slice`] over host storage instead.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TypedTensor;
    ///
    /// // Host tensors are rejected: this constructor is for backend buffers.
    /// let host = TypedTensor::<f64>::from_vec_col_major(vec![4], vec![0.0; 4]).unwrap();
    /// let err = host.backend_region_view(vec![2, 2], vec![1, 2], 0).unwrap_err();
    /// assert!(err.to_string().contains("backend"));
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] when this tensor is host-backed;
    /// backend region views require a backend buffer. It returns
    /// [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`] for incompatible
    /// shape/stride ranks, [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`]
    /// when the region exceeds the backend buffer, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for layout
    /// arithmetic overflow.
    pub fn backend_region_view(
        &self,
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: isize,
    ) -> crate::Result<TypedTensorView<'_, T, DynRank>>
    where
        T: TensorScalar + 'static,
    {
        let op = "TypedTensor::backend_region_view";
        let DynamicStorage::Group(core) = &self.storage else {
            return Err(crate::Error::runtime_state(op, "expected a backend (device) allocation; host tensors use TypedTensorView::from_slice over host storage"));
        };
        let root = core.group.view_dyn::<T>()?;
        let Some(allocation) = root.backend_allocation() else {
            return Err(crate::Error::runtime_state(
                op,
                "expected a backend (device) allocation; host tensors use \
                 TypedTensorView::from_slice over host storage",
            ));
        };
        let element_len = allocation
            .root_extent()
            .byte_len()
            .checked_div(size_of::<T>())
            .ok_or_else(|| crate::Error::validation(op, ValidationError::IntegerOverflow))?;
        let layout =
            TensorLayout::from_parts(shape_vec(&shape), stride_vec(&strides), offset, element_len)
                .map_err(|err| tensor_layout_error(op, err))?;
        Ok(TypedTensorView {
            buffer: TensorStorageRef::Root(allocation),
            root: Some(root),
            layout,
            placement: self.placement.clone(),
            _representation: std::marker::PhantomData,
        })
    }

    /// Borrow a mutable strided region view over this tensor's backend
    /// (device) buffer from explicit layout metadata.
    ///
    /// This is the mutable counterpart of
    /// [`TypedTensor::backend_region_view`]. The layout's reachable element
    /// span is validated against the backend buffer's physical length, and
    /// layouts whose logical elements alias the same physical element are
    /// rejected. Host-backed tensors are rejected with an explicit backend
    /// error; mutable host regions must go through
    /// [`TypedTensorViewMut::try_multi_slice_mut`] or host constructors.
    ///
    /// The returned view borrows the tensor's backend owner exclusively for its
    /// lifetime. This keeps write authority tied to the owner; a second mutable
    /// region view must be created only after the first borrow ends.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::TypedTensor;
    ///
    /// // Host tensors are rejected: this constructor is for backend buffers.
    /// let mut host = TypedTensor::<f64>::from_vec_col_major(vec![4], vec![0.0; 4]).unwrap();
    /// let err = host.backend_region_view_mut(vec![2, 2], vec![1, 2], 0).unwrap_err();
    /// assert!(err.to_string().contains("backend"));
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] when this tensor is host-backed;
    /// mutable backend region views require a backend buffer. It returns
    /// [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::RankMismatch`] for incompatible
    /// shape/stride ranks, [`tenferro_tensor_core::ValidationError::ViewOutOfBounds`]
    /// when the region exceeds the backend buffer,
    /// [`tenferro_tensor_core::ValidationError::OverlappingMutableLayout`] when
    /// logical elements alias, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] for layout
    /// arithmetic overflow.
    pub fn backend_region_view_mut(
        &mut self,
        shape: Vec<usize>,
        strides: Vec<isize>,
        offset: isize,
    ) -> crate::Result<TypedTensorViewMut<'_, T, DynRank>>
    where
        T: TensorScalar + 'static,
    {
        let op = "TypedTensor::backend_region_view_mut";
        let placement = self.placement.clone();
        let DynamicStorage::Group(core) = &mut self.storage else {
            return Err(crate::Error::runtime_state(op, "expected a backend (device) buffer; mutable host regions use TypedTensorViewMut host constructors or try_multi_slice_mut"));
        };
        let mut root = core.group.view_mut_dyn::<T>()?;
        let Some(StorageBuffer::Backend(buffer)) = root.backend_buffer_mut() else {
            return Err(crate::Error::runtime_state(
                op,
                "expected a backend (device) buffer; mutable host regions use \
                 TypedTensorViewMut host constructors or try_multi_slice_mut",
            ));
        };
        let layout = TensorLayout::from_parts(
            shape_vec(&shape),
            stride_vec(&strides),
            offset,
            buffer.len(),
        )
        .map_err(|err| tensor_layout_error(op, err))?;
        layout
            .validate_mutable_no_overlap()
            .map_err(|err| tensor_layout_error(op, err))?;
        Ok(TypedTensorViewMut {
            buffer: TensorStorageRefMut::Backend(buffer.as_mut()),
            root: Some(root),
            layout,
            placement,
            _representation: std::marker::PhantomData,
        })
    }

    /// Consume this tensor and return its logical host storage, layout, and
    /// placement.
    ///
    /// A root-preserving owner exports only its compact logical values, exactly
    /// like [`TypedTensor::into_host_vec`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{StorageBuffer, TypedTensor};
    ///
    /// let t = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0])?;
    /// let Ok((buffer, layout, placement)) = t.into_parts() else {
    ///     panic!("a plain host owner extracts")
    /// };
    /// assert!(matches!(buffer, StorageBuffer::Host(_)));
    /// assert_eq!(layout.shape(), &[2]);
    /// assert!(placement.device.is_none());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when it uses
    /// backend storage (download it before extracting host storage) or when a
    /// group-backed descriptor is not compact column-major
    /// ([`tenferro_tensor_core::ValidationError::NonContiguousViewAsSlice`]).
    pub fn into_parts(
        self,
    ) -> std::result::Result<(StorageBuffer<T>, TensorLayout<R>, Placement), ReinterpretError<Self>>
    where
        T: TensorScalar,
    {
        let layout = TensorLayout::<R>::compact(
            R::shape_from_vec(shape_vec(self.shape()))
                .unwrap_or_else(|err| unreachable!("validated owned shape: {err:?}")),
        )
        .unwrap_or_else(|err| unreachable!("validated owned shape: {err}"));
        let TypedTensor {
            shape,
            placement: owned_placement,
            layout: owned_layout,
            col_major_compact,
            storage,
        } = self;
        match storage {
            DynamicStorage::Host(HostStorage { data }) => Ok((
                StorageBuffer::Host(data.into_buffer()),
                layout,
                owned_placement,
            )),
            DynamicStorage::Group(GroupStorage { group }) => {
                let range = match group_logical_range(&group, "TypedTensor::into_parts") {
                    Ok(range) => range,
                    Err(error) => {
                        return Err(ReinterpretError::new(
                            TypedTensor {
                                shape,
                                placement: owned_placement,
                                layout: owned_layout,
                                col_major_compact,
                                storage: DynamicStorage::Group(GroupStorage { group }),
                            },
                            error,
                        ))
                    }
                };
                match group.into_host_buffer::<T>() {
                    Ok(buffer) => {
                        if range.start == 0 && range.end == buffer.len() {
                            return Ok((StorageBuffer::Host(buffer), layout, owned_placement));
                        }
                        let mut data = buffer.into_vec();
                        debug_assert!(range.end <= data.len(), "descriptor range exceeds its root");
                        data.truncate(range.end);
                        data.drain(..range.start);
                        data.shrink_to_fit();
                        Ok((StorageBuffer::Host(data.into()), layout, owned_placement))
                    }
                    Err((group, error)) => Err(ReinterpretError::new(
                        TypedTensor {
                            shape,
                            placement: owned_placement,
                            layout: owned_layout,
                            col_major_compact,
                            storage: DynamicStorage::Group(GroupStorage {
                                group: Box::new(group),
                            }),
                        },
                        crate::Error::runtime_state("TypedTensor::into_parts", error.to_string()),
                    )),
                }
            }
        }
    }
}

impl<T: TensorScalar, R: TensorRank> TypedTensor<T, R> {
    pub(in crate::types) fn into_managed(self) -> Self {
        let TypedTensor {
            shape,
            placement,
            layout,
            col_major_compact,
            storage,
        } = self;
        match storage {
            DynamicStorage::Host(HostStorage { data }) => {
                let group = promote_host_group::<T, R>(shape.clone(), data)
                    .unwrap_or_else(|err| unreachable!("a validated host owner promotes: {err}"));
                Self {
                    shape,
                    placement,
                    layout,
                    col_major_compact,
                    storage: DynamicStorage::Group(GroupStorage {
                        group: Box::new(group),
                    }),
                }
            }
            DynamicStorage::Group(core) => Self {
                shape,
                placement,
                layout,
                col_major_compact,
                storage: DynamicStorage::Group(core),
            },
        }
    }

    pub(in crate::types) fn into_group_parts(self) -> (AllocationGroup, DescriptorSlot) {
        let TypedTensor {
            placement, storage, ..
        } = self.into_managed();
        let DynamicStorage::Group(GroupStorage { group }) = storage else {
            unreachable!("explicit group promotion produces managed storage")
        };
        let (mut group, slot) = group.into_parts();
        group.publish_live_descriptor_placement(slot, placement);
        (group, slot)
    }

    /// Borrow compact host-visible storage through one synchronization guard.
    #[doc(hidden)]
    pub fn with_host_read<U>(&self, f: impl FnOnce(&[T]) -> U) -> crate::Result<U>
    where
        T: TensorScalar + 'static,
    {
        self.as_view().with_host_read(f)
    }

    /// Borrow compact host-visible storage through one exclusive write guard.
    #[doc(hidden)]
    pub fn with_host_write<U>(&mut self, f: impl FnOnce(&mut [T]) -> U) -> crate::Result<U>
    where
        T: TensorScalar + 'static,
    {
        match &mut self.storage {
            DynamicStorage::Host(HostStorage { data }) => Ok(f(data.as_mut_slice())),
            DynamicStorage::Group(core) => {
                let slot = core.group.slot;
                let mut view = core
                    .group
                    .group
                    .view_mut::<T, R>(slot)
                    .map_err(|error| group_error("TypedTensor::with_host_write", error))?;
                let mut prepared = view.prepare_host_write().map_err(|error| {
                    crate::Error::runtime_state("TypedTensor::with_host_write", error.to_string())
                })?;
                let slice = prepared.as_slice_mut().ok_or_else(|| {
                    crate::Error::unsupported(
                        "TypedTensor::with_host_write",
                        "host guard access requires a compact descriptor",
                    )
                })?;
                Ok(f(slice))
            }
        }
    }

    /// Whole backing host buffer, including bytes outside a root-preserving
    /// extraction's logical extent (#2023).
    ///
    /// A mutable reinterpretation rebases the descriptor over the whole root,
    /// so it must borrow that root rather than the exported logical slice.
    pub(in crate::types) fn backing_host_slice_mut(&mut self) -> crate::Result<&mut [T]> {
        match &mut self.storage {
            DynamicStorage::Host(HostStorage { data }) => Ok(data.as_mut_slice()),
            DynamicStorage::Group(core) => core.group.host_slice_mut::<T>(),
        }
    }

    pub(in crate::types) fn group_host_slice(&self) -> &[T] {
        let DynamicStorage::Group(core) = &self.storage else {
            return &[];
        };
        core.group
            .view::<T>()
            .ok()
            .and_then(|view| view.host_slice().ok())
            .unwrap_or_default()
    }
}

impl<'a, T: 'static, R: TensorRank, D: Representation> TypedTensorView<'a, T, R, D> {
    /// Explicitly duplicate a compact host view into a new owner.
    ///
    /// Backend views require an explicit provider canonicalization or download
    /// boundary; this method never transfers or materializes them implicitly.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::TypedTensorView;
    ///
    /// let data = [1_i32, 2];
    /// let view = TypedTensorView::from_slice(vec![2], vec![1], 0, &data)?;
    /// let copy = view.duplicate()?;
    /// assert_eq!(copy.as_slice()?, &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::HostAccess`] or
    /// [`ValidationError::NonContiguousViewAsSlice`] when the view is backend
    /// owned or not contiguous, and [`ValidationError::InvalidArgument`] when
    /// the static-rank shape cannot be reconstructed.
    pub fn duplicate(&self) -> crate::Result<TypedTensor<T, R>>
    where
        T: Clone,
    {
        let data = self.as_slice()?.to_vec();
        let shape = R::shape_from_vec(shape_vec(self.shape()))
            .map_err(|err| tensor_layout_error("TypedTensorView::duplicate", err))?;
        let mut tensor = TypedTensor::from_vec_col_major(shape, data)?;
        tensor.set_placement(self.placement.clone())?;
        Ok(tensor)
    }

    /// Explicitly copy a host view, including strided/offset views, to a compact owner.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{Rank, TypedTensorView};
    /// let storage = [1, 4, 2, 5, 3, 6];
    /// let view = TypedTensorView::<_, Rank<2>>::from_slice_ranked(
    ///     [2, 3], [1, 2], 0, &storage,
    /// )?;
    /// let transposed = view.transpose_view([1, 0])?;
    /// assert_eq!(transposed.to_col_major()?.as_slice()?, &[1, 2, 3, 4, 5, 6]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Backend-only storage returns [`crate::Error::RuntimeState`]; invalid
    /// layout or rank conversion returns [`crate::Error::Validation`].
    pub fn to_col_major(&self) -> crate::Result<TypedTensor<T, R>>
    where
        T: Clone,
    {
        let data = self.host_storage()?;
        let mut coordinates = shape_vec_zeros(self.shape().len());
        let element_count = self.n_elements();
        let mut copied = Vec::with_capacity(element_count);
        for _ in 0..element_count {
            let offset = self.layout_linear_offset(&coordinates)?;
            let value = data.get(offset).ok_or_else(|| {
                crate::Error::validation(
                    "TypedTensorView::to_col_major",
                    ValidationError::ViewOutOfBounds,
                )
            })?;
            copied.push(value.clone());
            for axis in 0..coordinates.len() {
                coordinates[axis] += 1;
                if coordinates[axis] < self.shape()[axis] {
                    break;
                }
                coordinates[axis] = 0;
            }
        }
        let shape = R::shape_from_vec(shape_vec(self.shape()))
            .map_err(|err| tensor_layout_error("TypedTensorView::to_col_major", err))?;
        let mut tensor = TypedTensor::from_vec_col_major(shape, copied)?;
        tensor.set_placement(self.placement.clone())?;
        Ok(tensor)
    }
}
