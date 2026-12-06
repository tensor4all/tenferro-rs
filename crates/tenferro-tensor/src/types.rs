use num_complex::{Complex, Complex32, Complex64};
use std::fmt::Debug;
use std::marker::PhantomData;
use std::num::NonZeroUsize;

use crate::error::ReinterpretError;
use tenferro_tensor_core::ValidationError;
pub use tenferro_tensor_core::{DType, DynRank, Rank, TensorLayout, TensorRank};
use tenferro_tensor_core::{ShapeVec, StrideVec};

use crate::storage::{
    AllocationGroup, AllocationSlot, BackendAllocation, DescriptorSlot, GroupReadView,
    GroupWriteView,
};

use crate::types::layout::{tensor_layout_error, try_checked_shape_len};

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

pub(crate) mod layout;
pub use erased::tensor::tensor_layout;
pub use layout::{col_major_strides, reshape_layout, slice_layout};
mod erased;
mod typed;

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
