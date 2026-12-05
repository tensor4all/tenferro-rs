use num_complex::{Complex, Complex32, Complex64};
use std::any::Any;
use std::fmt::Debug;
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::num::NonZeroUsize;

use crate::config::SliceConfig;
use crate::error::ReinterpretError;
use tenferro_tensor_core::ValidationError;
pub use tenferro_tensor_core::{DType, DynRank, Rank, TensorLayout, TensorRank};
use tenferro_tensor_core::{ShapeVec, StrideVec};

use crate::storage::{
    AllocationGroup, AllocationSlot, BackendAllocation, DescriptorSlot, GroupError, GroupReadView,
    GroupTensorParts, GroupWriteView,
};

use crate::types::typed::group_owner::host_metadata;

use crate::types::layout::{
    assert_layout_col_major_contiguous, checked_view_offset_result, layout_summary,
    reshape_layout_dyn, tensor_layout_error, try_checked_shape_len,
};

mod accessors;
mod col_major;
pub(crate) mod erased_host;
mod split_ranges;
mod strided_view;
#[cfg(test)]
mod tests;

use crate::memory::default_placement;
pub use crate::memory::{
    AllocationDomainId, AllocationId, BackendStorage, BackendStorageHandle, CpuDomainId,
    DeviceAccessError, DeviceAccessRequest, DeviceId, DeviceKind, GpuBackendKind, HostAccessError,
    HostReadGuard, HostWriteGuard, MemoryKind, Placement, PreparedDeviceAccess, StorageBuffer,
};
pub use col_major::{ColMajorView, ColMajorViewMut};
pub use strided_view::StridedSliceSpec;

/// Build the erased shape vector of one logical shape.
#[doc(hidden)]
pub fn shape_vec(shape: &[usize]) -> ShapeVec {
    shape.iter().copied().collect()
}

/// Build the erased stride vector of one logical layout.
#[doc(hidden)]
pub fn stride_vec(strides: &[isize]) -> StrideVec {
    strides.iter().copied().collect()
}

pub(crate) fn shape_vec_zeros(len: usize) -> ShapeVec {
    std::iter::repeat_n(0, len).collect()
}

/// Reorder explicit row-major host values into column-major order.
fn row_major_reorder<T: Clone, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
    data: Vec<T>,
    op: &'static str,
) -> crate::Result<(R::Shape, Vec<T>)> {
    let shape = shape
        .into_rank_shape()
        .map_err(|err| tensor_layout_error(op, err))?;
    tenferro_tensor_core::col_major_strides(shape.as_ref())
        .map_err(|err| tensor_layout_error(op, err))?;
    try_checked_shape_len(shape.as_ref(), data.len(), op)?;
    let mut row_strides = shape_vec_zeros(shape.as_ref().len());
    let mut stride = 1usize;
    for axis in (0..row_strides.len()).rev() {
        row_strides[axis] = stride;
        stride = stride
            .checked_mul(shape.as_ref()[axis])
            .ok_or_else(|| crate::Error::validation(op, ValidationError::IntegerOverflow))?;
    }
    let mut coordinates = shape_vec_zeros(row_strides.len());
    let mut source_offset = 0usize;
    let mut reordered = Vec::with_capacity(data.len());
    for _ in 0..data.len() {
        reordered.push(data[source_offset].clone());
        for axis in 0..coordinates.len() {
            coordinates[axis] += 1;
            if coordinates[axis] < shape.as_ref()[axis] {
                source_offset += row_strides[axis];
                break;
            }
            coordinates[axis] = 0;
            source_offset -= row_strides[axis] * (shape.as_ref()[axis] - 1);
        }
    }
    Ok((shape, reordered))
}

/// Read mapping over a host slice, as one owning guard.
fn host_read_guard<T>(data: &[T]) -> HostReadGuard<'_, T> {
    HostReadGuard::new(data)
}

/// Write mapping over an exclusive host slice, as one owning guard.
fn host_write_guard<T: Clone>(data: &mut [T]) -> HostWriteGuard<'_, T> {
    let len = data.len();
    HostWriteGuard::new(len, move |source| {
        data.clone_from_slice(source);
        Ok(())
    })
}

/// Promote a plain host payload into a group-backed root without copying elements.
fn promote_host_group<T: TensorScalar, R: TensorRank>(
    shape: R::Shape,
    host: HostData<T>,
) -> crate::Result<OwnedTensorGroup<R>> {
    let recycler = host.recycler.clone();
    let mut group = OwnedTensorGroup::from_host_vec(shape, host.into_vec())?;
    if let Some(recycler) = recycler {
        group
            .group
            .set_host_recycler(group.allocation_index.index(), recycler)
            .map_err(|error| crate::Error::runtime_state_source("TypedTensor::promote", error))?;
    }
    Ok(group)
}

/// Backend-neutral owner of one shared tensor allocation domain.
///
/// CPU operation crates use this object-safe boundary to allocate results in
/// the same managed domain without depending on a GPU provider crate.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use tenferro_tensor::SharedTensorAllocationDomain;
///
/// let _domain: Option<Arc<dyn SharedTensorAllocationDomain>> = None;
/// ```
pub trait SharedTensorAllocationDomain: Debug + Send + Sync + 'static {
    /// Return the stable identity shared by every allocation from this owner.
    fn id(&self) -> AllocationDomainId;

    /// Allocate an uninitialized compact column-major tensor in this domain.
    ///
    /// # Errors
    ///
    /// Returns a typed validation, unsupported-dtype, or backend allocation error.
    fn allocate(&self, dtype: DType, shape: &[usize]) -> crate::Result<Tensor>;
}

/// Sealed marker for the plain and pooled host payload of a [`TypedTensor`].
///
/// `TypedTensor<T, R, Host>` owns host elements directly, so it offers
/// infallible host access (`as_slice`, `get`, `get_mut`, `Index`/`IndexMut`)
/// and [`Clone`] without a runtime device check. `T` needs no `Copy`,
/// [`TensorScalar`] or arithmetic bound for that.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DynRank, Host, TypedTensor};
///
/// let tensor: TypedTensor<f64, DynRank, Host> =
///     TypedTensor::from_host_vec_col_major(vec![2], vec![1.0, 2.0])?;
/// assert_eq!(tensor.as_slice(), &[1.0, 2.0]);
/// assert_eq!(tensor[&[1]], 2.0);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Debug)]
pub struct Host;

/// Sealed marker for the group-backed payload of a [`TypedTensor`].
///
/// `TypedTensor<T, R, Gpu>` carries provider allocation authority, identity
/// and retirement state through its allocation group, so host access stays
/// fallible and must be prepared or mapped explicitly. The marker is not proof
/// of a particular device ordinal or provider.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DynRank, Gpu, Host, TypedTensor};
///
/// let host = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1.0, 2.0])?;
/// let gpu: TypedTensor<f64, DynRank, Gpu> = host.promote()?;
/// assert_eq!(gpu.host_data()?, &[1.0, 2.0]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Debug)]
pub struct Gpu;

/// Sealed marker for the runtime union of the host and group-backed payloads.
///
/// This is the default representation: one type for ordinary tensors that may
/// be host-resident or backend-resident at runtime.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{Dynamic, DynRank, Host, TypedTensor};
///
/// let host = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
/// let dynamic: TypedTensor<i32, DynRank, Dynamic> = host.into_dynamic();
/// assert_eq!(dynamic.host_data()?, &[1, 2]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Debug)]
pub struct Dynamic;

mod representation_sealed {
    pub trait Sealed {}
    impl Sealed for super::Host {}
    impl Sealed for super::Gpu {}
    impl Sealed for super::Dynamic {}
}

/// Sealed selector for the owned payload representation of a [`TypedTensor`].
///
/// The three markers are [`Host`], [`Gpu`] and [`Dynamic`]. The trait is
/// sealed: downstream crates select an existing representation, they do not
/// define one.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{Dynamic, DynRank, Host, Representation, TypedTensor};
///
/// fn extent<D: Representation>(tensor: &TypedTensor<f64, DynRank, D>) -> usize {
///     tensor.shape()[0]
/// }
/// let host = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![3], vec![0.0; 3])?;
/// assert_eq!(extent(&host), 3);
/// let dynamic: TypedTensor<f64, DynRank, Dynamic> = host.into_dynamic();
/// assert_eq!(extent(&dynamic), 3);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub trait Representation: representation_sealed::Sealed + 'static {
    /// Owned payload stored for this representation.
    #[doc(hidden)]
    type Storage<T, R: TensorRank>;

    /// Placement given to an owner of this representation built without one.
    ///
    /// Placement metadata is fixed when a [`Host`] or [`Gpu`] owner is built:
    /// only a [`Dynamic`] owner can replace it afterwards, through
    /// [`TypedTensor::set_placement`]. [`Host`] constructors use this
    /// placement, unpinned host memory with no device and no CPU affinity.
    /// [`Gpu`] and [`Dynamic`] use the same default when no placement is
    /// supplied; a device-resident owner receives its device placement from
    /// the constructor that adopts the backend buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, MemoryKind, Representation, TypedTensor};
    ///
    /// let expected = <Host as Representation>::default_placement();
    /// assert_eq!(expected.memory_kind, MemoryKind::UnpinnedHost);
    /// assert!(expected.device.is_none());
    /// let host = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![1], vec![1.0])?;
    /// assert_eq!(host.placement(), &expected);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn default_placement() -> Placement;
}

impl Representation for Host {
    #[doc(hidden)]
    type Storage<T, R: TensorRank> = HostStorage<T>;

    fn default_placement() -> Placement {
        default_placement()
    }
}

impl Representation for Gpu {
    #[doc(hidden)]
    type Storage<T, R: TensorRank> = GroupStorage<R>;

    fn default_placement() -> Placement {
        // The only Gpu constructor without an explicit placement is
        // `TypedTensor<_, _, Host>::promote`, which keeps the host owner's
        // placement: unpinned host memory on the CPU provider.
        default_placement()
    }
}

impl Representation for Dynamic {
    #[doc(hidden)]
    type Storage<T, R: TensorRank> = DynamicStorage<T, R>;

    fn default_placement() -> Placement {
        default_placement()
    }
}

/// Directly owned plain or pooled host elements.
#[doc(hidden)]
pub struct HostStorage<T> {
    data: HostData<T>,
}

/// Group-backed payload: provider allocation authority, identity and retirement.
#[doc(hidden)]
pub struct GroupStorage<R: TensorRank> {
    group: Box<OwnedTensorGroup<R>>,
}

/// Runtime union of the [`Host`] and [`Gpu`] owned payloads.
#[doc(hidden)]
pub enum DynamicStorage<T, R: TensorRank> {
    Host(HostStorage<T>),
    Group(GroupStorage<R>),
}

impl<T> std::fmt::Debug for HostStorage<T> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.data.fmt(formatter)
    }
}

impl<R: TensorRank> std::fmt::Debug for GroupStorage<R> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GroupStorage")
            .field("group", &self.group)
            .finish()
    }
}

impl<T, R: TensorRank> std::fmt::Debug for DynamicStorage<T, R> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Host(host) => formatter.debug_tuple("Host").field(host).finish(),
            Self::Group(group) => formatter.debug_tuple("Group").field(group).finish(),
        }
    }
}

/// Owned compact column-major typed tensor.
///
/// `T` is the element type, `R` the rank metadata (default [`DynRank`]) and `D`
/// the owned representation (default [`Dynamic`]). Shape and placement live on
/// the tensor itself, once, never inside a storage arm.
///
/// No bound is imposed on `T` by the type: plain host adoption only needs the
/// constructor's own requirements, and `T: Clone` is required only by the
/// copying constructors. A preset [`TensorScalar`] appears only where a dtype
/// identity or a numerical capability is actually used, never for plain host
/// ownership.
///
/// Owned tensors are compact column-major. Arbitrary strides and metadata-only
/// layout changes are represented by [`TypedTensorView`] and
/// [`TypedTensorViewMut`].
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DynRank, Host, Rank, Tensor, TypedTensor};
///
/// let t = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// assert_eq!(t.shape(), &[2, 2]);
///
/// let static_rank = TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 2], vec![1.0; 4]).unwrap();
/// assert_eq!(static_rank.rank(), 2);
///
/// let host: TypedTensor<i32, DynRank, Host> =
///     TypedTensor::from_host_vec_col_major(vec![2], vec![1, 2]).unwrap();
/// assert_eq!(host.get(&[1])?, &2);
///
/// let dynamic = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64; 4]).unwrap();
/// assert_eq!(dynamic.shape(), &[2, 2]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub struct TypedTensor<T, R: TensorRank = DynRank, D: Representation = Dynamic> {
    shape: R::Shape,
    placement: Placement,
    /// Column-major element strides, cached at construction so a strided view of
    /// this tensor borrows its layout instead of recomputing it per operation.
    layout: StrideVec,
    /// Whether `layout` is the compact column-major stride vector of `shape`,
    /// stored so that asking is a field read instead of a recomputation (#2769).
    /// Set wherever shape or strides are set.
    col_major_compact: bool,
    storage: D::Storage<T, R>,
}

/// Whether `strides` is exactly the compact column-major stride vector of
/// `shape`. A zero-extent shape gets no shortcut: the stored fact must agree
/// with the `debug_assert` in `TensorLayout::from_stored_compact_col_major`,
/// which a group-backed zero-extent owner with other strides would trip.
fn strides_are_col_major_compact(shape: &[usize], strides: &[isize]) -> bool {
    col_major_strides(shape).is_ok_and(|expected| expected.as_slice() == strides)
}

struct HostData<T> {
    buffer: StorageBuffer<T>,
    recycler: Option<std::sync::Weak<dyn crate::HostBufferRecycler<T>>>,
}

/// The sole owner handle for host tensors. The allocation group owns the
/// provider root; the descriptor slot carries only the logical view metadata.
pub(crate) struct OwnedTensorGroup<R: TensorRank> {
    group: AllocationGroup,
    slot: DescriptorSlot,
    allocation_index: AllocationSlot,
    // INVARIANT: this non-owning address points into the group root, whose host
    // vector cannot resize while the owning tensor is borrowed. It is stored as
    // `NonZeroUsize` rather than `NonNull<u8>`: the niche keeps the field at one
    // word, and unlike `NonNull` it preserves the `Send`/`Sync` auto traits the
    // typed tensor contract requires.
    host_ptr: Option<NonZeroUsize>,
    host_byte_len: usize,
    _rank: PhantomData<R>,
}

/// Borrowed tensor buffer reference used by read-only typed views.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::TensorStorageRef;
///
/// let data = [1_i32, 2];
/// let buffer = TensorStorageRef::Host(&data);
/// assert_eq!(buffer.len(), 2);
/// ```
#[derive(Debug)]
pub enum TensorStorageRef<'a, T> {
    Host(&'a [T]),
    Backend(&'a dyn BackendStorage<T>),
    #[doc(hidden)]
    Root(&'a dyn BackendAllocation),
}

/// Borrowed tensor buffer reference used by mutable typed views.
///
/// Backend buffers can be represented for residency metadata, but this crate
/// does not expose host mutation for backend-native allocations.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::TensorStorageRefMut;
///
/// let mut data = [1_i32, 2];
/// let buffer = TensorStorageRefMut::Host(&mut data);
/// assert_eq!(buffer.len(), 2);
/// ```
#[derive(Debug)]
pub enum TensorStorageRefMut<'a, T> {
    Host(&'a mut [T]),
    Backend(&'a mut dyn BackendStorage<T>),
}

/// Read-only borrowed view of typed tensor storage with arbitrary strides.
///
/// `TypedTensorView` is the typed representation for layout-only tensor
/// transformations. It borrows an existing host or backend allocation and
/// carries a logical shape, strides, and an offset. Slicing, reshaping when
/// stride-compatible, and [`transpose_view`](TypedTensorView::transpose_view)
/// update only metadata and do not copy storage.
///
/// Materialize through [`TensorStructural::to_contiguous_read`](crate::TensorStructural::to_contiguous_read)
/// on the active backend session when a compact owned [`TypedTensor`] is
/// required. Use [`TypedTensorView::as_slice`] only when the current view is
/// contiguous in the requested layout.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::{Rank, TypedTensorView};
///
/// let data = [1_i32, 2, 3, 4];
/// let view = TypedTensorView::<_, Rank<2>>::from_slice_ranked([2, 2], [1, 2], 0, &data)?;
/// assert_eq!(view.get(&[1, 1]), Some(&4));
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
/// Borrowed typed view of one tensor representation.
///
/// The buffer stays concrete on purpose: a generic-associated buffer would make
/// the projection invariant in `'a`, and the borrowed-read surface relies on
/// `TensorRead<'long>` shortening to `TensorRead<'short>`. `D` therefore marks
/// which representation produced the view - `Host` is only ever built from host
/// slices, with no retained region.
pub struct TypedTensorView<'a, T, R: TensorRank = DynRank, D: Representation = Dynamic> {
    buffer: TensorStorageRef<'a, T>,
    root: Option<GroupReadView<'a, T, R>>,
    layout: TensorLayout<R>,
    placement: Placement,
    _representation: std::marker::PhantomData<D>,
}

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

/// Mutable borrowed view of typed tensor storage with arbitrary strides.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::TypedTensorViewMut;
///
/// let mut data = [1_i32, 2, 3];
/// let mut view = TypedTensorViewMut::from_slice(vec![3], vec![-1], 2, &mut data)?;
/// *view.get_mut(&[2]).unwrap() = 10;
/// assert_eq!(view.as_read_only().get(&[2]), Some(&10));
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
/// Exclusive typed view of one tensor representation.
///
/// As with [`TypedTensorView`], the buffer stays concrete so the view keeps its
/// lifetime covariance, and `D` marks which representation produced the view.
pub struct TypedTensorViewMut<'a, T, R: TensorRank = DynRank, D: Representation = Dynamic> {
    buffer: TensorStorageRefMut<'a, T>,
    root: Option<GroupWriteView<'a, T, R>>,
    layout: TensorLayout<R>,
    placement: Placement,
    _representation: std::marker::PhantomData<D>,
}

/// Pair of mutable tensor views returned by disjoint multi-slice operations.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::{StridedSliceSpec, TypedTensorViewMut, TypedTensorViewMutSplit};
///
/// let mut data = [1_i32, 2, 3, 4];
/// let mut view = TypedTensorViewMut::from_slice(vec![4], vec![1], 0, &mut data)?;
/// let pair: TypedTensorViewMutSplit<'_, i32> = view
///     .try_multi_slice_mut(
///         &[StridedSliceSpec::new(0, Some(2), 1)],
///         &[StridedSliceSpec::new(2, Some(4), 1)],
///     )
///     ?
///     .unwrap();
/// assert_eq!(pair.0.shape(), &[2]);
/// assert_eq!(pair.1.shape(), &[2]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub type TypedTensorViewMutSplit<'a, T, R = DynRank> =
    (TypedTensorViewMut<'a, T, R>, TypedTensorViewMut<'a, T, R>);

/// Sealed trait for scalar types that can be stored in a [`Tensor`].
///
/// This trait is implemented for `f64`, `f32`, `i32`, `i64`, `bool`,
/// [`Complex64`], and [`Complex32`].
///
/// # Examples
///
/// ```
/// use tenferro_tensor::TensorScalar;
///
/// let tensor = <f64 as TensorScalar>::into_tensor(vec![2], vec![1.0, 2.0])?;
/// assert_eq!(tensor.as_slice::<f64>()?, [1.0, 2.0].as_slice());
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub trait TensorScalar:
    Copy + Clone + Send + Sync + 'static + crate::storage::StorageElement
{
    /// Real-valued counterpart of this scalar type.
    type Real: TensorScalar;

    /// The [`DType`] tag corresponding to this scalar type.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorScalar};
    ///
    /// assert_eq!(f64::dtype(), DType::F64);
    /// assert_eq!(f32::dtype(), DType::F32);
    /// ```
    fn dtype() -> DType;

    /// Wrap typed column-major data into a [`Tensor`] enum variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorScalar};
    ///
    /// let tensor = <f64 as TensorScalar>::into_tensor(vec![2], vec![1.0, 2.0])?;
    /// assert_eq!(tensor.dtype(), DType::F64);
    /// assert_eq!(tensor.shape(), &[2]);
    /// assert!(<f64 as TensorScalar>::into_tensor(vec![3], vec![1.0]).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::ShapeDataLengthMismatch`] when
    /// the shape product differs from `data.len()`, or
    /// [`tenferro_tensor_core::ValidationError::IntegerOverflow`] when shape
    /// arithmetic overflows.
    fn into_tensor(shape: Vec<usize>, data: Vec<Self>) -> crate::Result<Tensor>;

    /// Wrap a typed tensor into its dynamic [`Tensor`] enum variant.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, Tensor, TensorScalar, TypedTensor};
    ///
    /// let typed = TypedTensor::<f64>::from_vec_col_major(vec![1], vec![3.0])?;
    /// let tensor = <f64 as TensorScalar>::typed_tensor_into_tensor(typed);
    /// assert!(matches!(tensor.dtype(), DType::F64));
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn typed_tensor_into_tensor(tensor: TypedTensor<Self>) -> Tensor;

    /// Borrow a typed tensor as a dtype-erased [`TensorRead`] view.
    ///
    /// This keeps the typed tensor borrowed instead of copying host data into
    /// a new dynamic tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorScalar, TypedTensor};
    ///
    /// let tensor = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap();
    /// let read = f64::tensor_read(&tensor);
    /// assert_eq!(read.dtype(), DType::F64);
    /// assert_eq!(read.shape(), &[2]);
    /// ```
    fn tensor_read(tensor: &TypedTensor<Self>) -> TensorRead<'_>;

    /// Wrap a typed borrowed view as a dtype-erased [`TensorView`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorScalar, TypedTensorView};
    ///
    /// let data = [1.0_f64];
    /// let view = TypedTensorView::from_col_major(&[1], &data)?;
    /// assert_eq!(f64::tensor_view(view).dtype(), DType::F64);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn tensor_view<'a>(view: TypedTensorView<'a, Self>) -> TensorView<'a>;

    /// Wrap a typed mutable borrowed view as a dtype-erased [`TensorViewMut`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorScalar, TypedTensorViewMut};
    ///
    /// let mut data = [1.0_f64, 2.0];
    /// let view = TypedTensorViewMut::from_col_major(&[2], &mut data)?;
    /// let erased = f64::tensor_view_mut(view);
    /// assert_eq!(erased.dtype(), DType::F64);
    /// assert_eq!(erased.shape(), &[2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn tensor_view_mut<'a>(view: TypedTensorViewMut<'a, Self>) -> TensorViewMut<'a>;

    /// Mutably borrow a typed tensor as a dtype-erased [`TensorWrite`] view.
    ///
    /// This keeps the typed output borrowed instead of wrapping it in a
    /// temporary dynamic tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DType, TensorScalar, TypedTensor};
    ///
    /// let mut tensor = TypedTensor::<f64>::from_vec_col_major(vec![1], vec![0.0]).unwrap();
    /// let write = f64::tensor_write(&mut tensor);
    /// assert_eq!(write.dtype(), DType::F64);
    /// ```
    fn tensor_write(tensor: &mut TypedTensor<Self>) -> TensorWrite<'_>;

    /// Borrow the host data from a [`Tensor`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorScalar};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// assert_eq!(<f64 as TensorScalar>::as_slice(&tensor)?, &[1.0, 2.0]);
    /// assert!(<f32 as TensorScalar>::as_slice(&tensor).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::DTypeMismatch`] when `tensor`
    /// is not the scalar type represented by this implementation, or
    /// [`crate::Error::RuntimeState`] when the matching tensor uses backend
    /// storage that has not been downloaded.
    fn as_slice(tensor: &Tensor) -> crate::Result<&[Self]>;

    /// Mutably borrow the host data from a [`Tensor`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorScalar};
    ///
    /// let mut tensor = Tensor::from_vec_col_major(vec![1], vec![2.0_f64])?;
    /// <f64 as TensorScalar>::as_slice_mut(&mut tensor)?[0] = 3.0;
    ///
    /// assert_eq!(tensor.as_slice::<f64>()?, &[3.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`crate::Error::Validation`] with
    /// [`tenferro_tensor_core::ValidationError::DTypeMismatch`] when `tensor`
    /// is not the scalar type represented by this implementation, or
    /// [`crate::Error::RuntimeState`] when the matching tensor uses backend
    /// storage that has not been downloaded.
    fn as_slice_mut(tensor: &mut Tensor) -> crate::Result<&mut [Self]>;

    /// Extract a [`TypedTensor<Self>`] from a dynamic [`Tensor`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{Tensor, TensorScalar};
    ///
    /// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
    /// let Ok(typed) = <f64 as TensorScalar>::into_typed(tensor) else {
    ///     panic!("the dtype matches by construction")
    /// };
    ///
    /// assert_eq!(typed.as_slice()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    ///
    /// Returns [`ReinterpretError`] carrying the unchanged tensor when it is
    /// not the scalar type represented by this implementation, with
    /// [`crate::Error::Validation`] and
    /// [`tenferro_tensor_core::ValidationError::DTypeMismatch`] as the cause.
    fn into_typed(
        tensor: Tensor,
    ) -> std::result::Result<TypedTensor<Self>, ReinterpretError<Tensor>>;
}

macro_rules! impl_tensor_scalar {
    ($ty:ty, $real:ty, $variant:ident) => {
        impl TensorScalar for $ty {
            type Real = $real;

            #[inline]
            fn dtype() -> DType {
                <Self as crate::storage::StorageElement>::STORAGE_DTYPE
            }

            fn into_tensor(shape: Vec<usize>, data: Vec<Self>) -> crate::Result<Tensor> {
                TypedTensor::from_vec_col_major(shape, data).map(Self::typed_tensor_into_tensor)
            }

            fn typed_tensor_into_tensor(tensor: TypedTensor<Self>) -> Tensor {
                Tensor {
                    payload: TensorPayload::Native(PresetTensor::$variant(tensor)),
                }
            }

            fn tensor_read(tensor: &TypedTensor<Self>) -> TensorRead<'_> {
                TensorRead::from_view(TensorView::$variant(tensor.as_view()))
            }

            #[inline]
            fn tensor_view<'a>(view: TypedTensorView<'a, Self>) -> TensorView<'a> {
                TensorView::$variant(view)
            }

            #[inline]
            fn tensor_view_mut<'a>(view: TypedTensorViewMut<'a, Self>) -> TensorViewMut<'a> {
                TensorViewMut::$variant(view)
            }

            fn tensor_write(tensor: &mut TypedTensor<Self>) -> TensorWrite<'_> {
                TensorWrite::from_view(TensorViewMut::$variant(tensor.as_view_mut()))
            }

            fn as_slice(tensor: &Tensor) -> crate::Result<&[Self]> {
                tensor
                    .as_typed::<Self>()
                    .ok_or_else(|| {
                        crate::Error::validation(
                            "Tensor::as_slice",
                            ValidationError::DTypeMismatch {
                                expected: Self::dtype(),
                                actual: tensor.dtype(),
                            },
                        )
                    })?
                    .host_data()
            }

            fn as_slice_mut(tensor: &mut Tensor) -> crate::Result<&mut [Self]> {
                let actual = tensor.dtype();
                let typed = tensor.as_typed_mut::<Self>().ok_or_else(|| {
                    crate::Error::validation(
                        "Tensor::as_slice_mut",
                        ValidationError::DTypeMismatch {
                            expected: Self::dtype(),
                            actual,
                        },
                    )
                })?;
                typed.host_data_mut()
            }

            fn into_typed(
                tensor: Tensor,
            ) -> std::result::Result<TypedTensor<Self>, ReinterpretError<Tensor>> {
                let actual = tensor.dtype();
                match tensor.payload {
                    TensorPayload::Native(PresetTensor::$variant(typed)) => Ok(typed),
                    payload => Err(ReinterpretError::new(
                        Tensor { payload },
                        crate::Error::validation(
                            "TensorScalar::into_typed",
                            ValidationError::DTypeMismatch {
                                expected: Self::dtype(),
                                actual,
                            },
                        ),
                    )),
                }
            }
        }
    };
}

impl_tensor_scalar!(f64, f64, F64);
impl_tensor_scalar!(f32, f32, F32);
impl_tensor_scalar!(i64, i64, I64);
impl_tensor_scalar!(i32, i32, I32);
impl_tensor_scalar!(bool, bool, Bool);
impl_tensor_scalar!(Complex64, f64, C64);
impl_tensor_scalar!(Complex32, f32, C32);

/// Dynamic tensor enum over the supported scalar types.
///
/// The enum keeps dtype dynamic and rank dynamic. Use
/// [`TypedTensor<T, R>`](TypedTensor) directly when the scalar type or rank
/// should be represented in Rust's type system.
///
/// # Examples
///
/// ```rust
/// use tenferro_tensor::{Tensor, TypedTensor};
///
/// let t = Tensor::from_typed(TypedTensor::from_vec_col_major(vec![2], vec![1.0, 2.0]).unwrap());
/// assert_eq!(t.shape(), &[2]);
///
/// let erased = Tensor::from_vec_col_major(vec![1, 2], vec![1.0_f64, 2.0]).unwrap();
/// assert_eq!(erased.shape().len(), 2);
/// ```
/// The owning payload behind the erased [`Tensor`].
///
/// `Native` stores a preset scalar owner directly; `External` retains its
/// existing explicit caller-owned host payload.
#[derive(Debug)]
enum TensorPayload {
    Native(PresetTensor),
    External(erased_host::ErasedHostTensor, Placement),
}

#[derive(Debug)]
enum PresetTensor {
    F32(TypedTensor<f32>),
    F64(TypedTensor<f64>),
    I32(TypedTensor<i32>),
    I64(TypedTensor<i64>),
    Bool(TypedTensor<bool>),
    C32(TypedTensor<Complex32>),
    C64(TypedTensor<Complex64>),
}

macro_rules! with_preset {
    ($preset:expr, |$value:ident| $body:expr) => {
        match $preset {
            PresetTensor::F32($value) => $body,
            PresetTensor::F64($value) => $body,
            PresetTensor::I32($value) => $body,
            PresetTensor::I64($value) => $body,
            PresetTensor::Bool($value) => $body,
            PresetTensor::C32($value) => $body,
            PresetTensor::C64($value) => $body,
        }
    };
}

/// Dynamic tensor over the supported scalar types.
///
/// The erased tensor keeps dtype and rank dynamic: each preset scalar retains its
/// typed owner without constructing a group, while caller-owned scalars remain
/// `External` payloads recovered by their own type. Use [`TypedTensor<T, R>`](TypedTensor)
/// directly when the scalar type or rank should be represented in Rust's type system.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DType, Tensor};
///
/// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
/// assert_eq!(tensor.dtype(), DType::F64);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Debug)]
pub struct Tensor {
    payload: TensorPayload,
}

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

/// Dynamic read-only borrowed tensor view.
///
/// `TensorView` keeps dtype erased while borrowing typed view metadata and
/// storage. Use [`TypedTensorView`] directly when the scalar type is statically
/// known.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DType, TensorView, TypedTensorView};
///
/// let data = [1_i32, 2, 3, 4];
/// let typed = TypedTensorView::from_slice([2, 2], [1, 2], 0, &data)?;
/// let view = TensorView::I32(typed);
///
/// assert_eq!(view.dtype(), DType::I32);
/// assert_eq!(view.shape(), &[2, 2]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
///
/// `D` marks the representation the view was proven to borrow, as on
/// [`TypedTensorView`]. The default [`Dynamic`] view may borrow host or backend
/// storage; a `TensorView<'a, Host>` comes only from
/// [`TensorView::try_host`] or [`TensorRead::try_host`], so every arm borrows
/// host storage and a consumer reads it without a further placement check.
#[derive(Debug)]
pub enum TensorView<'a, D: Representation = Dynamic> {
    F32(TypedTensorView<'a, f32, DynRank, D>),
    F64(TypedTensorView<'a, f64, DynRank, D>),
    I32(TypedTensorView<'a, i32, DynRank, D>),
    I64(TypedTensorView<'a, i64, DynRank, D>),
    Bool(TypedTensorView<'a, bool, DynRank, D>),
    C32(TypedTensorView<'a, Complex<f32>, DynRank, D>),
    C64(TypedTensorView<'a, Complex<f64>, DynRank, D>),
}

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

/// Apply one expression to every arm of a [`TensorView`], keeping the arm.
macro_rules! map_tensor_view {
    ($view:expr, |$typed:ident| $body:expr) => {
        match $view {
            TensorView::F32($typed) => TensorView::F32($body),
            TensorView::F64($typed) => TensorView::F64($body),
            TensorView::I32($typed) => TensorView::I32($body),
            TensorView::I64($typed) => TensorView::I64($body),
            TensorView::Bool($typed) => TensorView::Bool($body),
            TensorView::C32($typed) => TensorView::C32($body),
            TensorView::C64($typed) => TensorView::C64($body),
        }
    };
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

/// Dynamic mutable borrowed tensor view.
///
/// `TensorViewMut` is the mutable counterpart to [`TensorView`]. It keeps the
/// dtype erased while preserving the typed mutable view's shape, strides, and
/// offset metadata.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DType, TensorViewMut, TypedTensorViewMut};
///
/// let mut data = [1.0_f64, 2.0];
/// let view = TensorViewMut::F64(TypedTensorViewMut::from_slice([2], [1], 0, &mut data)?);
/// assert_eq!(view.dtype(), DType::F64);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
///
/// `D` marks the representation the view was proven to borrow, as on
/// [`TypedTensorViewMut`]. The default [`Dynamic`] view may borrow host or
/// backend storage; a `TensorViewMut<'a, Host>` comes only from
/// [`TensorViewMut::try_mut_host`] or [`TensorWrite::try_mut_host`], so every
/// arm borrows host storage and a consumer writes it without a further
/// placement check.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum TensorViewMut<'a, D: Representation = Dynamic> {
    F32(TypedTensorViewMut<'a, f32, DynRank, D>),
    F64(TypedTensorViewMut<'a, f64, DynRank, D>),
    I32(TypedTensorViewMut<'a, i32, DynRank, D>),
    I64(TypedTensorViewMut<'a, i64, DynRank, D>),
    Bool(TypedTensorViewMut<'a, bool, DynRank, D>),
    C32(TypedTensorViewMut<'a, Complex<f32>, DynRank, D>),
    C64(TypedTensorViewMut<'a, Complex<f64>, DynRank, D>),
}

/// Apply one expression to every arm of a [`TensorViewMut`], keeping the arm.
macro_rules! map_tensor_view_mut {
    ($view:expr, |$typed:ident| $body:expr) => {
        match $view {
            TensorViewMut::F32($typed) => TensorViewMut::F32($body),
            TensorViewMut::F64($typed) => TensorViewMut::F64($body),
            TensorViewMut::I32($typed) => TensorViewMut::I32($body),
            TensorViewMut::I64($typed) => TensorViewMut::I64($body),
            TensorViewMut::Bool($typed) => TensorViewMut::Bool($body),
            TensorViewMut::C32($typed) => TensorViewMut::C32($body),
            TensorViewMut::C64($typed) => TensorViewMut::C64($body),
        }
    };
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

/// Read-only tensor input accepted by synchronous eager kernels.
///
/// `TensorRead` lets kernels accept either an owned tensor reference or a
/// borrowed [`TensorView`] without forcing callers to materialize first.
/// The `View` variant preserves arbitrary strides and offsets, so kernels that
/// support strided reads can consume transposes, slices, and broadcasts directly.
///
/// `TensorRead` is intentionally borrowed. It is an input-dispatch type, not an
/// owned lazy tensor value. APIs that need to store a lazy layout result should
/// keep an owned base tensor plus layout metadata, then expose a `TensorRead`
/// only for the duration of kernel dispatch.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{DType, Tensor, TensorRead};
///
/// let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
/// let read = TensorRead::from_tensor(&tensor);
///
/// assert_eq!(read.dtype(), DType::F64);
/// assert_eq!(read.shape(), &[2]);
/// ```
// Keep borrowed views inline to avoid allocation on read-only tensor dispatch paths.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum TensorRead<'a> {
    Tensor(&'a Tensor),
    View(TensorView<'a>),
}

/// Mutable typed tensor output accepted by synchronous eager kernels.
///
/// `TypedTensorWrite` is the typed counterpart to [`TensorWrite`]. It accepts
/// either an owned compact [`TypedTensor`] or an arbitrary-strided mutable
/// [`TypedTensorViewMut`] without erasing the scalar type at the public API
/// boundary.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{TypedTensorViewMut, TypedTensorWrite};
///
/// let mut data = [0.0_f64, 1.0, 0.0, 2.0];
/// let view = TypedTensorViewMut::from_slice([2], [2], 1, &mut data)?;
/// let write = TypedTensorWrite::from_view(view).into_tensor_write();
/// assert_eq!(write.shape(), &[2]);
/// assert_eq!(write.strides()?, [2]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum TypedTensorWrite<'a, T> {
    /// An owned compact typed tensor borrowed mutably for the write.
    Tensor(&'a mut TypedTensor<T>),
    /// An arbitrary-strided mutable typed tensor view.
    View(TypedTensorViewMut<'a, T>),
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

/// Mutable tensor output accepted by synchronous eager kernels.
///
/// `TensorWrite` mirrors [`TensorRead`] for output dispatch: it can target an
/// owned compact [`Tensor`] or a borrowed mutable [`TensorViewMut`]. The target
/// is never resized.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{Tensor, TensorWrite};
///
/// let mut tensor = Tensor::from_vec_col_major(vec![1], vec![0.0_f64])?;
/// let write = TensorWrite::from_tensor(&mut tensor);
/// assert_eq!(write.shape(), &[1]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum TensorWrite<'a> {
    Tensor(&'a mut Tensor),
    View(TensorViewMut<'a>),
}

/// Owned tensor value with one move-only physical owner and metadata-only layout.
///
/// `TensorValue` is intentionally not cloneable. View transformations consume
/// the value and move its existing owner; [`TensorValue::duplicate`] is the
/// explicit boundary for creating another physical allocation.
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
#[derive(Debug)]
pub struct TensorValue {
    owner: Tensor,
    layout: TensorLayout<DynRank>,
}

/// A consuming view transformation failed while retaining its unchanged owner.
///
/// # Examples
///
/// ```
/// use tenferro_tensor::{Tensor, TensorValue};
/// let value = TensorValue::from_tensor(Tensor::from_vec_col_major([2], vec![3., 4.])?);
/// let failure = value.try_reshape_view([3]).unwrap_err();
/// let (recovered, cause) = failure.into_parts();
/// assert_eq!(recovered.into_tensor()?.as_slice::<f64>()?, &[3., 4.]);
/// assert!(matches!(cause, tenferro_tensor::Error::Validation { .. }));
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
#[derive(Debug)]
pub struct TensorValueViewError {
    value: TensorValue,
    source: crate::Error,
}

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

/// Copy a value's backing storage into a fresh owned tensor carrying `layout`.
///
/// A value layout is relative to its owner's backing root. For a plain compact
/// owner that root is the owner itself, and [`TypedTensor::duplicate`] is
/// enough. A root-preserving extraction (#2023) exports only its descriptor
/// extent over a wider root, so the copy has to carry the root and be rebased
/// onto the same descriptor layout.
fn duplicate_backing_storage(tensor: &Tensor) -> crate::Result<Tensor> {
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

fn tensor_buffer_len(tensor: &Tensor) -> usize {
    match &tensor.payload {
        // A caller-owned payload stores its element count directly.
        TensorPayload::External(payload, _) => payload.element_count(),
        TensorPayload::Native(preset) => with_preset!(preset, |typed| typed.buffer_len()),
    }
}

fn cast_view_slice<S: 'static, T: TensorScalar>(source: &[S]) -> crate::Result<&[T]> {
    if size_of::<S>() != size_of::<T>() || align_of::<S>() != align_of::<T>() {
        return Err(crate::Error::invalid_argument(
            "TensorView::as_slice",
            "dtype",
            "matching dtypes must have identical scalar layout",
        ));
    }
    // SAFETY: the dtype check above is exhaustive over the sealed scalar set;
    // equal size/alignment preserve the element boundaries and the source
    // slice remains borrowed for the returned lifetime.
    Ok(unsafe { std::slice::from_raw_parts(source.as_ptr().cast::<T>(), source.len()) })
}

/// Re-layout a borrowed typed view while keeping its buffer, retained root and
/// placement.
///
/// #2143 item 1: an eager implicit broadcast is a metadata change, so the view
/// keeps reading the same storage through zero strides instead of copying the
/// broadcast tensor into a fresh allocation.
fn broadcast_typed_view<'a, T: 'static, R: TensorRank>(
    view: TypedTensorView<'a, T, R>,
    shape: &[usize],
    dims: &[usize],
) -> crate::Result<TypedTensorView<'a, T, R>> {
    let shape = R::shape_from_vec(shape_vec(shape))
        .map_err(|err| tensor_layout_error("TensorRead::broadcast_in_dim_view", err))?;
    let layout = view
        .layout()
        .broadcast_in_dim_view::<R>(shape, dims, view.backing_len())
        .map_err(|err| tensor_layout_error("TensorRead::broadcast_in_dim_view", err))?;
    Ok(TypedTensorView {
        buffer: view.buffer,
        root: view.root,
        layout,
        placement: view.placement,
        _representation: std::marker::PhantomData,
    })
}

/// Borrow `tensor` as a preset-scalar view with `layout`, or `None` for an
/// externally defined payload: `TensorView` has one variant per preset scalar and
/// none for a caller-owned element type, and [`Tensor::external`] is public, so
/// that case is reachable and is answered rather than asserted away (#2486).
fn tensor_view_with_layout(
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

pub(crate) fn tensor_view_from_group<'a, T: TensorScalar>(
    view: GroupReadView<'a, T, DynRank>,
) -> crate::Result<TensorView<'a>> {
    let buffer = if let Some(allocation) = view.backend_allocation() {
        TensorStorageRef::Root(allocation)
    } else {
        let storage = view.storage_buffer();
        match storage {
            Some(StorageBuffer::Host(data)) => TensorStorageRef::Host(data),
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

pub(crate) mod layout;
pub use layout::{col_major_strides, reshape_layout, slice_layout};
mod typed;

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

// INVARIANT: retained for crate-local layout tests while tensor indexing
// helpers remain split across the tensor and CPU crates.
#[allow(dead_code)]
pub(crate) fn flat_to_multi(mut flat: usize, shape: &[usize], out: &mut [usize]) {
    for i in 0..shape.len() {
        if shape[i] == 0 {
            out[i] = 0;
        } else {
            out[i] = flat % shape[i];
            flat /= shape[i];
        }
    }
}
