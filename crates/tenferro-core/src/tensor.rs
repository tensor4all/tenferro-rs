//! Tensor dtype and rank claims (T1–T7).

use std::{
    any::TypeId,
    fmt,
    marker::PhantomData,
    mem::MaybeUninit,
    ops::{Deref, Range},
    ptr,
};

use num_complex::{Complex32, Complex64};
use strided_view::{RawStridedMut, RawStridedRef};
use thiserror::Error;

use crate::{
    error::Error,
    layout::{Layout, LayoutError},
    op::{Dims, Meta},
    storage::{
        DeviceBlock, DeviceMemory, ExternalPayload, HostBlock, HostPool, Native, ReadOnlyHost,
        Storage,
    },
    target::gather,
};

/// An erased dtype or rank claim.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::{Dyn, Tensor};
/// let erased: Tensor<Dyn, Dyn> = Tensor::new([2], &[1.0, 2.0])?.into_dyn();
/// assert_eq!(erased.layout().dims(), [2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct Dyn;

/// A compile-time rank claim.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::{Rank, Tensor};
/// let matrix: Tensor<f64, Rank<2>> = Tensor::new([1, 2], &[1.0, 2.0])?;
/// assert_eq!(matrix.layout().dims(), [1, 2]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct Rank<const N: usize>;

/// Runtime element type of a tensor (T5).
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::{DType, Tensor};
/// assert_eq!(Tensor::new([1], &[true]).unwrap().dtype(), DType::Bool);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// Single precision real.
    F32,
    /// Double precision real.
    F64,
    /// Signed 32-bit integer.
    I32,
    /// Signed 64-bit integer.
    I64,
    /// Boolean.
    Bool,
    /// Single precision complex.
    C32,
    /// Double precision complex.
    C64,
    /// Elements of an external payload, identified by the payload's type.
    External(ExternalType),
}

impl DType {
    /// Size of one element in bytes; external elements have none.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::{DType, ExternalType};
    /// assert_eq!(DType::C64.size(), Some(16));
    /// assert_eq!(DType::External(ExternalType::of::<String>()).size(), None);
    /// ```
    #[inline]
    pub const fn size(self) -> Option<usize> {
        Some(match self {
            Self::Bool => 1,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 | Self::C32 => 8,
            Self::C64 => 16,
            Self::External(_) => return None,
        })
    }
}

/// Runs `$body` with `$t` bound to the native element type of `$dtype`.
macro_rules! with_element {
    ($dtype:expr, $t:ident => $body:expr, _ => $other:expr) => {{
        macro_rules! arm {
            ($ty:ty) => {{
                type $t = $ty;
                $body
            }};
        }
        match $dtype {
            $crate::tensor::DType::F32 => arm!(f32),
            $crate::tensor::DType::F64 => arm!(f64),
            $crate::tensor::DType::I32 => arm!(i32),
            $crate::tensor::DType::I64 => arm!(i64),
            $crate::tensor::DType::Bool => arm!(bool),
            $crate::tensor::DType::C32 => arm!(num_complex::Complex32),
            $crate::tensor::DType::C64 => arm!(num_complex::Complex64),
            $crate::tensor::DType::External(_) => $other,
        }
    }};
}
pub(crate) use with_element;

/// Identity of an external payload type.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::ExternalType;
/// struct Tropical;
/// assert_eq!(ExternalType::of::<Tropical>(), ExternalType::of::<Tropical>());
/// assert_ne!(ExternalType::of::<Tropical>(), ExternalType::of::<u8>());
/// ```
#[derive(Clone, Copy)]
pub struct ExternalType(&'static TypeEntry);

struct TypeEntry {
    id: TypeId,
    name: fn() -> &'static str,
}

impl ExternalType {
    /// The identity of `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// let _ = tenferro_core::tensor::ExternalType::of::<String>();
    /// ```
    pub fn of<T: 'static>() -> Self {
        Self(
            const {
                &TypeEntry {
                    id: TypeId::of::<T>(),
                    name: std::any::type_name::<T>,
                }
            },
        )
    }
}

impl PartialEq for ExternalType {
    fn eq(&self, other: &Self) -> bool {
        self.0.id == other.0.id
    }
}
impl Eq for ExternalType {}

impl fmt::Debug for ExternalType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str((self.0.name)())
    }
}

mod sealed {
    pub trait Ty {}
    pub trait Rk {}
}

/// Sealed dtype claim, either a native element or [`Dyn`].
///
/// # Examples
///
/// ```
/// fn accepts<D: tenferro_core::tensor::Ty>() {}
/// accepts::<f64>();
/// ```
pub trait Ty: sealed::Ty {
    /// Expected dtype, if claimed.
    const DTYPE: Option<DType>;
}

/// Sealed rank claim, either [`Rank<N>`] or [`Dyn`].
///
/// # Examples
///
/// ```
/// fn accepts<R: tenferro_core::tensor::Rk>() {}
/// accepts::<tenferro_core::tensor::Rank<0>>();
/// ```
pub trait Rk: sealed::Rk {
    /// Expected rank, if claimed.
    const RANK: Option<usize>;
}

/// Sealed native host element type.
///
/// # Examples
///
/// ```
/// fn accepts<T: tenferro_core::tensor::Element>() {}
/// accepts::<bool>();
/// ```
pub trait Element: Ty + Copy + Send + Sync + 'static {
    /// Runtime dtype corresponding to this Rust type.
    const TYPE: DType;

    /// The complex conjugate, which is the value itself unless it is complex.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Element;
    /// assert_eq!(2.0_f64.conjugate(), 2.0);
    /// ```
    #[must_use = "conjugation returns the result"]
    #[inline]
    fn conjugate(self) -> Self {
        self
    }
}

impl sealed::Ty for Dyn {}
impl Ty for Dyn {
    const DTYPE: Option<DType> = None;
}
impl sealed::Rk for Dyn {}
impl Rk for Dyn {
    const RANK: Option<usize> = None;
}
impl<const N: usize> sealed::Rk for Rank<N> {}
impl<const N: usize> Rk for Rank<N> {
    const RANK: Option<usize> = Some(N);
}

macro_rules! elements {
    ($($t:ty => $dtype:ident $({ $conjugate:item })?),* $(,)?) => {$(
        impl sealed::Ty for $t {}
        impl Ty for $t {
            const DTYPE: Option<DType> = Some(DType::$dtype);
        }
        impl Element for $t {
            const TYPE: DType = DType::$dtype;
            $(#[inline] $conjugate)?
        }
    )*};
}
elements!(f32 => F32, f64 => F64, i32 => I32, i64 => I64, bool => Bool,
          Complex32 => C32 { fn conjugate(self) -> Self { self.conj() } },
          Complex64 => C64 { fn conjugate(self) -> Self { self.conj() } });

/// An invalid tensor layout, claim, or host mapping.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::{Tensor, TensorError};
/// assert!(matches!(Tensor::new([2], &[1.0]), Err(TensorError::Length)));
/// ```
#[derive(Debug, Error)]
pub enum TensorError {
    /// Invalid element geometry.
    #[error(transparent)]
    Layout(#[from] LayoutError),
    /// The storage does not hold the elements that the shape describes.
    #[error("backing length does not match shape")]
    Length,
    /// The host cannot read this memory; `to_host` transfers it.
    #[error("storage is not host memory")]
    NotHost,
    /// Native host allocation failed or its byte layout was too large.
    #[error("cannot allocate native host storage")]
    HostAllocation,
    /// Runtime dtype does not match the requested claim.
    #[error("dtype claim does not match tensor")]
    DType,
    /// Runtime rank does not match the requested claim.
    #[error("rank claim does not match tensor")]
    Rank,
    /// The backing span is not known to contain valid elements throughout.
    #[error("host span is not known to be initialised")]
    Uninitialised,
    /// Invalid host descriptor.
    #[error(transparent)]
    View(#[from] strided_view::StridedError),
    /// A caller destination shares its allocation with another live handle.
    #[error("destination storage is shared")]
    SharedStorage,
    /// The layout maps several indices to one element, so it cannot be written.
    #[error("layout repeats elements")]
    Aliased,
    /// The start of device memory is not aligned to the size of an element.
    #[error("device memory is not aligned for the dtype")]
    Alignment,
    /// A read-only allocation cannot be a mutable destination.
    #[error("destination storage is read-only")]
    ReadOnly,
}

/// A tensor with optional dtype and rank claims. Weakening borrows the same tensor.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::{Rank, Tensor};
/// let a = Tensor::new([1], &[1.0_f64]).unwrap();
/// let erased: &Tensor = &a;
/// let checked: Tensor<f64, Rank<1>> = erased.cast().unwrap();
/// assert_eq!(checked.layout().dims(), &[1]);
/// let mut slot: Tensor = checked.cast().unwrap();
/// fn replace(a: &mut Tensor, b: Tensor) { *a = b; }
/// replace(&mut slot, Tensor::new([], &[false]).unwrap().cast().unwrap());
/// ```
/// ```compile_fail
/// use tenferro_core::tensor::{Rank, Tensor};
/// let a: Tensor<f32, Rank<1>> = Tensor::new([1], &[1.0_f64]).unwrap();
/// ```
/// ```compile_fail
/// use tenferro_core::tensor::{Rank, Tensor};
/// let a: Tensor<f64, Rank<2>> = Tensor::new([1], &[1.0_f64]).unwrap();
/// ```
/// ```compile_fail
/// use tenferro_core::tensor::Tensor;
/// fn replace(a: &mut Tensor, b: Tensor) { *a = b; }
/// let mut a = Tensor::new([1], &[1.0_f64]).unwrap();
/// replace(&mut a, Tensor::new([], &[false]).unwrap().cast().unwrap());
/// ```
#[repr(C)]
pub struct Tensor<D: Ty = Dyn, R: Rk = Dyn> {
    storage: Storage,
    layout: Layout,
    dtype: DType,
    /// S6: every element of the layout's enclosing span is initialised.
    readable: bool,
    claim: PhantomData<fn() -> (D, R)>,
}

/// A borrowed tensor: storage and layout, without element access.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::Tensor;
/// let a = Tensor::new([2], &[1.0, 2.0])?;
/// let view = a.view();
/// assert_eq!(view.map()?.host::<f64>()?.data(), &[1.0, 2.0]);
/// # Ok::<(), tenferro_core::tensor::TensorError>(())
/// ```
#[derive(Clone, Copy)]
pub struct View<'a>(&'a Tensor);

impl<'a> View<'a> {
    /// The runtime element type.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::{DType, Tensor};
    /// assert_eq!(Tensor::new([], &[1_i32])?.view().dtype(), DType::I32);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    #[inline]
    pub fn dtype(self) -> DType {
        self.0.dtype
    }

    /// The geometry, with offsets relative to the storage.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// assert_eq!(Tensor::new([1], &[1_i32])?.view().layout().dims(), &[1]);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    #[inline]
    pub fn layout(self) -> &'a Layout {
        &self.0.layout
    }

    /// Borrows host memory; see [`Tensor::map`].
    ///
    /// # Errors
    /// Returns [`TensorError::NotHost`] or [`TensorError::Uninitialised`], as
    /// [`Tensor::map`] does.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// assert!(Tensor::new([1], &[1_i32])?.view().map().is_ok());
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    #[inline]
    pub fn map(self) -> Result<HostGuard<'a>, TensorError> {
        self.0.map()
    }

    /// A tensor that shares the storage and may outlive the borrow.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([1], &[1_i32])?;
    /// let kept = a.view().to_tensor();
    /// drop(a);
    /// assert_eq!(kept.layout().dims(), &[1]);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn to_tensor(self) -> Tensor {
        self.0.with_layout(self.0.layout.clone())
    }

    /// The device memory, if it is a backend's `M`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{storage::DeviceMemory, tensor::View};
    /// fn memory<'a, M: DeviceMemory>(x: View<'a>) -> Option<&'a M> { x.device() }
    /// ```
    #[inline]
    pub fn device<M: DeviceMemory>(self) -> Option<&'a M> {
        self.0.device()
    }

    /// The external payload, if it is a `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{storage::ExternalPayload, tensor::Tensor};
    /// let a = Tensor::from_external([1], ExternalPayload::new(7_u8))?;
    /// assert_eq!(a.view().external::<u8>(), Some(&7));
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn external<T: 'static>(self) -> Option<&'a T> {
        self.0.external()
    }

    #[inline]
    pub(crate) fn tensor(self) -> &'a Tensor {
        self.0
    }
}

impl fmt::Debug for View<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.0, f)
    }
}

impl<D: Ty, R: Rk> fmt::Debug for Tensor<D, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let place = match &self.storage {
            Storage::Host(_) => "host",
            Storage::Device(_) => "device",
            Storage::External(_) => "external",
            Storage::Vacant => "vacant",
        };
        f.debug_struct("Tensor")
            .field("dtype", &self.dtype)
            .field("dims", &self.layout.dims())
            .field("storage", &place)
            .finish()
    }
}

impl Tensor {
    /// An output that has no storage yet. The entry completes its layout.
    #[inline]
    pub(crate) const fn vacant(dtype: DType) -> Self {
        Self {
            storage: Storage::Vacant,
            layout: Layout::scalar(),
            dtype,
            readable: false,
            claim: PhantomData,
        }
    }

    /// Names the dtype of a tensor that has no storage yet.
    #[inline]
    pub(crate) fn set_vacant_dtype(&mut self, dtype: DType) {
        debug_assert!(self.storage.is_vacant());
        // Without the padding of the plain types, which a block copy reads
        // back before its parts have left the store buffer.
        match dtype {
            DType::F32 => self.dtype = DType::F32,
            DType::F64 => self.dtype = DType::F64,
            DType::I32 => self.dtype = DType::I32,
            DType::I64 => self.dtype = DType::I64,
            DType::Bool => self.dtype = DType::Bool,
            DType::C32 => self.dtype = DType::C32,
            DType::C64 => self.dtype = DType::C64,
            DType::External(ty) => self.dtype = DType::External(ty),
        }
    }

    #[inline]
    pub(crate) fn storage(&self) -> &Storage {
        &self.storage
    }

    #[inline]
    pub(crate) fn storage_mut(&mut self) -> &mut Storage {
        &mut self.storage
    }

    #[inline]
    pub(crate) fn layout_mut(&mut self) -> &mut Layout {
        &mut self.layout
    }

    /// Records that a kernel finished the output.
    ///
    /// # Safety
    /// Every element of the layout's enclosing span is initialised (S6), or
    /// will be by enqueued device work.
    pub(crate) unsafe fn set_readable(&mut self) {
        self.readable = true;
    }

    #[inline]
    pub(crate) fn meta(&self) -> Meta {
        Meta::new(self.dtype, Dims::of(&self.layout))
    }

    /// Exclusive elements of the layout's enclosing span, and nothing else of
    /// the allocation (K3 narrowing). The layout stays accessible.
    ///
    /// # Safety
    /// The caller answers for S6 and K2: no uninitialised element is read, and
    /// none is left behind in a tensor that a user can reach.
    #[inline]
    pub(crate) unsafe fn span_mut<T: Element>(
        &mut self,
    ) -> Result<(&mut [MaybeUninit<T>], &mut Layout), TensorError> {
        if self.dtype != T::TYPE {
            return Err(TensorError::DType);
        }
        let span = self.layout.span();
        let Storage::Host(block) = &mut self.storage else {
            return Err(TensorError::NotHost);
        };
        // SAFETY: the dtype names the element type of the block; the caller
        // answers for initialisation.
        Ok((unsafe { block.span_mut(span) }?, &mut self.layout))
    }

    /// Like [`Self::span_mut`] for initialised elements.
    #[inline]
    pub(crate) fn initialised_span_mut<T: Element>(
        &mut self,
    ) -> Result<(&mut [T], &Layout), TensorError> {
        if !self.readable {
            return Err(TensorError::Uninitialised);
        }
        // SAFETY (S6): `readable` covers the whole span, and a `&mut [T]`
        // cannot uninitialise an element.
        let (span, layout) = unsafe { self.span_mut::<T>()? };
        Ok((unsafe { &mut *(ptr::from_mut(span) as *mut [T]) }, layout))
    }

    /// Wraps device memory that holds `layout` elements of `dtype`.
    ///
    /// # Errors
    /// Returns the memory unchanged with [`TensorError::DType`] for an
    /// external dtype, [`TensorError::Length`] when the layout does not fit,
    /// or [`TensorError::Alignment`] when an element would be misaligned.
    ///
    /// # Safety
    /// Every element that the layout's enclosing span covers is initialised
    /// with a valid value of `dtype`, or will be by work that the memory's
    /// domain orders before any later use. The answers of `memory` are true, in
    /// particular [`DeviceMemory::allocation`], by which the core finds other
    /// tensors of the same bytes, and [`DeviceMemory::is_writable`], which
    /// promises that no one else reads or writes them behind the core's back.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{layout::Layout, storage::DeviceMemory, tensor::{DType, Tensor}};
    /// fn import(memory: Box<dyn DeviceMemory>, n: usize) -> Option<Tensor> {
    ///     let layout = Layout::compact(&[n]).ok()?;
    ///     // SAFETY: this example's caller initialised the elements.
    ///     unsafe { Tensor::from_device(layout, DType::F64, memory) }.ok()
    /// }
    /// ```
    pub unsafe fn from_device(
        layout: Layout,
        dtype: DType,
        memory: Box<dyn DeviceMemory>,
    ) -> Result<Self, (TensorError, Box<dyn DeviceMemory>)> {
        let Some(size) = dtype.size() else {
            return Err((TensorError::DType, memory));
        };
        let block = DeviceBlock::new(memory, layout.span().end, size)?;
        Ok(Self {
            storage: Storage::Device(block),
            layout,
            dtype,
            readable: true,
            claim: PhantomData,
        })
    }
}

impl<const N: usize> Tensor<Dyn, Rank<N>> {
    /// Wraps an external payload that represents a tensor of shape `dims`.
    ///
    /// Only an op that accepts the payload's type can use the elements (T5).
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] on index overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{storage::ExternalPayload, tensor::{DType, ExternalType, Tensor}};
    /// let a = Tensor::from_external([2], ExternalPayload::new(vec![1_u8, 2]))?;
    /// assert_eq!(a.dtype(), DType::External(ExternalType::of::<Vec<u8>>()));
    /// assert!(a.map().is_err());
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn from_external(dims: [usize; N], payload: ExternalPayload) -> Result<Self, TensorError> {
        Ok(Self {
            layout: Layout::compact(&dims)?,
            dtype: DType::External(payload.ty()),
            storage: Storage::External(payload),
            readable: false,
            claim: PhantomData,
        })
    }
}

impl<R: Rk> Tensor<Dyn, R> {
    /// Copies the elements into a `Vec` in column-major order and drops the
    /// tensor.
    ///
    /// The `Vec` is always a new allocation with room for exactly the elements
    /// of the tensor. It never takes over the storage, so pooled storage goes
    /// back to its [`HostPool`] for the next result: at once if this was the
    /// last handle, and otherwise with the last one.
    ///
    /// The copy runs on the calling thread. To read without it, use
    /// [`map`](Self::map).
    ///
    /// # Errors
    /// Returns [`TensorError::DType`] on a dtype mismatch,
    /// [`TensorError::NotHost`] for device memory and external payloads,
    /// [`TensorError::Uninitialised`] when initialisation is unproven, and
    /// [`TensorError::HostAllocation`] when memory is exhausted. The tensor is
    /// dropped in these cases too.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{storage::HostPool, tensor::Tensor};
    /// let pool = HostPool::new(4096);
    /// let a = Tensor::new_in([2], &[1.0, 2.0], &pool)?.into_dyn();
    /// let values = a.into_vec::<f64>()?;
    /// assert_eq!((values.as_slice(), values.capacity()), (&[1.0, 2.0][..], 2));
    /// assert_eq!(pool.stats().idle_blocks, 1);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn into_vec<T: Element>(self) -> Result<Vec<T>, TensorError> {
        self.copy_out()
    }
}

impl<T: Element, R: Rk> Tensor<T, R> {
    /// Copies the elements into a `Vec` in column-major order and drops the
    /// tensor, as the method of the same name does without a dtype claim: the
    /// `Vec` has room for exactly the elements, and pooled storage goes back to
    /// its pool.
    ///
    /// # Errors
    /// Returns [`TensorError::NotHost`] for device memory,
    /// [`TensorError::Uninitialised`] when initialisation is unproven, and
    /// [`TensorError::HostAllocation`] when memory is exhausted. The tensor is
    /// dropped in these cases too.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([2, 2], &[1, 2, 3, 4])?;
    /// assert_eq!(a.t().into_vec()?, [1, 3, 2, 4]);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn into_vec(self) -> Result<Vec<T>, TensorError> {
        self.copy_out()
    }
}

impl<T: Element, const N: usize> Tensor<T, Rank<N>> {
    /// Copies the values into a compact column-major host tensor.
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] on invalid dimensions or index overflow,
    /// and [`TensorError::Length`] when the value count does not match the shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// assert!(Tensor::new([1, 2], &[3, 4]).is_ok());
    /// ```
    pub fn new(dims: [usize; N], values: &[T]) -> Result<Self, TensorError> {
        Self::copy_native(dims, values, None)
    }

    /// Copies values into native host storage using a caller-owned cache.
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] on index overflow,
    /// [`TensorError::Length`] when the value count does not match the shape,
    /// and [`TensorError::HostAllocation`] when memory is exhausted.
    ///
    /// # Examples
    /// ```
    /// use tenferro_core::{storage::HostPool, tensor::Tensor};
    /// let pool = HostPool::new(4096);
    /// let tensor = Tensor::new_in([1], &[3], &pool).unwrap();
    /// assert!(tensor.map().is_ok());
    /// ```
    pub fn new_in(dims: [usize; N], values: &[T], pool: &HostPool) -> Result<Self, TensorError> {
        Self::copy_native(dims, values, Some(pool))
    }

    fn copy_native(
        dims: [usize; N],
        values: &[T],
        pool: Option<&HostPool>,
    ) -> Result<Self, TensorError> {
        let layout = Layout::compact(&dims)?;
        if layout.span().end != values.len() {
            return Err(TensorError::Length);
        }
        Ok(Self {
            storage: Storage::Host(Native::copy(values, pool)?),
            readable: true,
            layout,
            dtype: T::TYPE,
            claim: PhantomData,
        })
    }
}

impl<T: Element> Tensor<T> {
    /// Adopts an exclusively owned writable host buffer without copying.
    ///
    /// # Errors
    /// Returns the buffer unchanged with [`TensorError::Length`] when the
    /// layout span exceeds the allocation.
    ///
    /// # Examples
    /// ```
    /// use tenferro_core::{layout::Layout, tensor::Tensor};
    /// let buffer = hostbuf::Buffer::from(vec![3_i32]);
    /// let tensor = Tensor::from_host_buffer(Layout::compact(&[1]).unwrap(), buffer);
    /// assert!(tensor.is_ok());
    /// ```
    pub fn from_host_buffer(
        layout: Layout,
        owner: hostbuf::Buffer<T>,
    ) -> Result<Self, (TensorError, hostbuf::Buffer<T>)> {
        if layout.span().end > owner.len() {
            return Err((TensorError::Length, owner));
        }
        Ok(Self {
            storage: Storage::Host(HostBlock::adopted(owner)),
            readable: true,
            layout,
            dtype: T::TYPE,
            claim: PhantomData,
        })
    }

    /// Adopts immutable host storage without copying. On error the caller gets
    /// the owner back. A valid layout alone does not establish readability.
    ///
    /// # Errors
    /// Returns the owner unchanged with [`TensorError::Length`] when the layout
    /// span exceeds the allocation.
    ///
    /// # Examples
    /// ```
    /// use tenferro_core::{layout::Layout, storage::ReadOnlyHost, tensor::Tensor};
    /// let ptr = std::ptr::NonNull::<i32>::dangling();
    /// // SAFETY: the empty allocation does not borrow any elements.
    /// let owner = unsafe { ReadOnlyHost::new(ptr, 0, false, || {}) };
    /// let tensor = Tensor::from_read_only_host(Layout::compact(&[0]).unwrap(), owner);
    /// assert!(tensor.is_ok());
    /// ```
    pub fn from_read_only_host(
        layout: Layout,
        owner: ReadOnlyHost<T>,
    ) -> Result<Self, (TensorError, ReadOnlyHost<T>)> {
        let end = layout.span().end;
        if end > owner.len() {
            return Err((TensorError::Length, owner));
        }
        Ok(Self {
            readable: owner.readable_prefix(end),
            storage: Storage::Host(HostBlock::read_only(owner)),
            layout,
            dtype: T::TYPE,
            claim: PhantomData,
        })
    }
}

impl<D: Ty, R: Rk> Tensor<D, R> {
    /// Returns the physical dtype, regardless of claims.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::{DType, Tensor};
    /// assert_eq!(Tensor::new([], &[0_i64]).unwrap().dtype(), DType::I64);
    /// ```
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Borrows the tensor geometry.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// assert_eq!(Tensor::new([1], &[3]).unwrap().layout().dims(), &[1]);
    /// ```
    #[inline]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Shares storage with a tensor whose requested claims have been checked.
    ///
    /// # Errors
    /// Returns [`TensorError::DType`] if the runtime dtype does not satisfy the
    /// claim, or [`TensorError::Rank`] if the runtime rank does not match.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// assert!(Tensor::new([1], &[3_i32]).unwrap().cast::<f32, tenferro_core::tensor::Dyn>().is_err());
    /// ```
    pub fn cast<D2: Ty, R2: Rk>(&self) -> Result<Tensor<D2, R2>, TensorError> {
        if D2::DTYPE.is_some_and(|dtype| dtype != self.dtype) {
            return Err(TensorError::DType);
        }
        if R2::RANK.is_some_and(|rank| rank != self.layout.dims().len()) {
            return Err(TensorError::Rank);
        }
        Ok(self.with_layout(self.layout.clone()))
    }

    /// The same storage seen through another layout or claim. The caller has
    /// checked the claim; `layout` reaches no element outside the enclosing
    /// span of `self`, so `readable` carries over.
    fn with_layout<D2: Ty, R2: Rk>(&self, layout: Layout) -> Tensor<D2, R2> {
        Tensor {
            storage: self.storage.clone(),
            layout,
            dtype: self.dtype,
            readable: self.readable,
            claim: PhantomData,
        }
    }

    /// Borrows this tensor without its claims.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// assert_eq!(Tensor::new([1], &[3])?.view().layout().dims(), &[1]);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    #[inline]
    pub fn view(&self) -> View<'_> {
        View(self.weaken())
    }

    /// Drops the claims of an owned tensor. To borrow without them, coerce.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let mut slot: Tensor = Tensor::new([1], &[3])?.into_dyn();
    /// slot = Tensor::new([], &[true])?.into_dyn();
    /// assert!(slot.layout().dims().is_empty());
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    #[inline]
    pub fn into_dyn(self) -> Tensor {
        Tensor {
            storage: self.storage,
            layout: self.layout,
            dtype: self.dtype,
            readable: self.readable,
            claim: PhantomData,
        }
    }

    /// Shares the storage under another shape with the same elements in the
    /// same order.
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] when the element counts differ or the
    /// elements are not contiguous; there is no hidden copy.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::{Rank, Tensor};
    /// let a = Tensor::new([2, 3], &[1, 2, 3, 4, 5, 6])?;
    /// let b: Tensor<i32, Rank<1>> = a.reshape([6])?;
    /// assert_eq!(b.map()?[[4]], 5);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn reshape<const M: usize>(
        &self,
        dims: [usize; M],
    ) -> Result<Tensor<D, Rank<M>>, TensorError> {
        Ok(self.with_layout(self.layout.reshape(&dims)?))
    }

    /// Shares the storage with the order of the axes reversed: the transpose
    /// of a matrix.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([2, 2], &[1, 2, 3, 4])?;
    /// assert_eq!(a.map()?[[1, 0]], 2);
    /// assert_eq!(a.t().map()?[[0, 1]], 2);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    #[must_use = "`t` returns a new tensor that shares the storage"]
    pub fn t(&self) -> Self {
        self.with_layout(self.layout.reversed())
    }

    /// Shares the storage with axis `k` of the result being axis `perm[k]`.
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] unless `perm` permutes the axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([1, 2, 3], &[0; 6])?;
    /// assert_eq!(a.permute(&[2, 0, 1])?.layout().dims(), &[3, 1, 2]);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn permute(&self, perm: &[usize]) -> Result<Self, TensorError> {
        Ok(self.with_layout(self.layout.transpose(perm)?))
    }

    /// Shares every `step`-th element of `range` on one axis; a negative step
    /// starts at the end of the range. See [`Layout::slice`].
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] for an axis, range or step that does
    /// not fit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([4], &[1, 2, 3, 4])?;
    /// assert_eq!(a.slice(0, 0..4, -2)?.map()?[[1]], 2);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn slice(
        &self,
        axis: usize,
        range: Range<usize>,
        step: isize,
    ) -> Result<Self, TensorError> {
        Ok(self.with_layout(self.layout.slice(axis, range, step)?))
    }

    /// Shares the storage with elements repeated along new or unit axes. Input
    /// axis `i` becomes output axis `axes[i]`.
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] for axes or extents that do not fit.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([2], &[1, 2])?;
    /// assert_eq!(a.broadcast_in_dim([3, 2], &[1])?.map()?[[2, 1]], 2);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn broadcast_in_dim<const M: usize>(
        &self,
        dims: [usize; M],
        axes: &[usize],
    ) -> Result<Tensor<D, Rank<M>>, TensorError> {
        Ok(self.with_layout(self.layout.broadcast_in_dim(&dims, axes)?))
    }

    /// The device memory, if it is a backend's `M`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{storage::DeviceMemory, tensor::Tensor};
    /// fn on_device<M: DeviceMemory>(x: &Tensor) -> bool { x.device::<M>().is_some() }
    /// ```
    #[inline]
    pub fn device<M: DeviceMemory>(&self) -> Option<&M> {
        self.storage.device()
    }

    /// The external payload, if it is a `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{storage::ExternalPayload, tensor::Tensor};
    /// let a = Tensor::from_external([1], ExternalPayload::new(7_u8))?;
    /// assert_eq!(a.external::<u8>(), Some(&7));
    /// assert_eq!(a.external::<i8>(), None);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn external<T: 'static>(&self) -> Option<&T> {
        let Storage::External(payload) = &self.storage else {
            return None;
        };
        payload.get()
    }

    /// Borrows host storage. It never transfers.
    ///
    /// # Errors
    /// Returns [`TensorError::NotHost`] for device memory and external
    /// payloads, and [`TensorError::Uninitialised`] for read-only storage
    /// whose span is not known to be initialised.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([1], &[3]).unwrap();
    /// assert!(a.map().unwrap().host().is_ok());
    /// ```
    #[inline]
    pub fn map(&self) -> Result<HostGuard<'_, D, R>, TensorError> {
        self.host_block()?;
        Ok(HostGuard(self))
    }

    /// The host block, once all elements of the span are known to be
    /// initialised (S6).
    #[inline]
    fn host_block(&self) -> Result<&HostBlock, TensorError> {
        match &self.storage {
            Storage::Host(block) if self.readable => Ok(block),
            Storage::Host(_) => Err(TensorError::Uninitialised),
            _ => Err(TensorError::NotHost),
        }
    }

    /// The elements of the layout's enclosing span (K3 narrowing).
    #[inline]
    pub(crate) fn readable_span<T: Element>(&self) -> Result<&[T], TensorError> {
        let block = self.host_block()?;
        if self.dtype != T::TYPE {
            return Err(TensorError::DType);
        }
        // SAFETY (S6): the span is initialised, and the dtype names the
        // element type of the block.
        unsafe { block.span::<T>(self.layout.span()) }.ok_or(TensorError::Length)
    }

    /// The elements in column-major order, in an allocation of their own size.
    fn copy_out<T: Element>(&self) -> Result<Vec<T>, TensorError> {
        // Checked first, so that an error allocates nothing.
        self.readable_span::<T>()?;
        let len = self.layout.element_count();
        let mut values = Vec::new();
        values
            .try_reserve_exact(len)
            .map_err(|_| TensorError::HostAllocation)?;
        match gather(self.view(), false, &mut values.spare_capacity_mut()[..len]) {
            Ok(()) => {}
            Err(Error::Tensor(error)) => return Err(error),
            // The only other error is a wrong number of slots.
            Err(_) => return Err(TensorError::Length),
        }
        // SAFETY: the capacity is at least `len`, and `gather` has written the
        // first `len` elements.
        unsafe { values.set_len(len) };
        Ok(values)
    }

    /// Borrows host storage for reading and writing (K3b).
    ///
    /// # Errors
    /// As for [`map`](Self::map), and [`TensorError::SharedStorage`] or
    /// [`TensorError::ReadOnly`] unless this tensor alone owns writable
    /// storage. A layout that repeats elements is [`TensorError::Aliased`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let mut a = Tensor::new([2], &[1, 2])?;
    /// let mut guard = a.map_mut()?;
    /// guard.host()?.data_mut()[1] = 7;
    /// guard.commit();
    /// assert_eq!(a.map()?[[1]], 7);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn map_mut(&mut self) -> Result<HostMutGuard<'_, D, R>, TensorError> {
        self.host_block()?.check_writable()?;
        if !self.layout.is_injective() {
            return Err(TensorError::Aliased);
        }
        Ok(HostMutGuard(self))
    }

    // T3: only `view` and the two Deref implementations call this, and all
    // of them drop claims. repr(C) gives identical field layout across instantiations because
    // the sole generic field is PhantomData, always zero-sized and align 1.
    // The shared borrow preserves provenance and cannot replace the tensor.
    #[inline]
    fn weaken<D2: Ty, R2: Rk>(&self) -> &Tensor<D2, R2> {
        // SAFETY: the only callers drop claims and the layout is unchanged.
        unsafe { &*ptr::from_ref(self).cast() }
    }
}

impl<D: Ty, const N: usize> Deref for Tensor<D, Rank<N>> {
    type Target = Tensor<D>;

    fn deref(&self) -> &Self::Target {
        self.weaken()
    }
}

impl<T: Element> Deref for Tensor<T> {
    type Target = Tensor;

    fn deref(&self) -> &Self::Target {
        self.weaken()
    }
}

/// Read-only host mapping; descriptors may not outlive this guard.
///
/// A descriptor borrows only the span that the layout reaches. Its offset is
/// relative to the start of that span, not to the adopted allocation.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::Tensor;
/// let a = Tensor::new([1], &[true]).unwrap();
/// let guard = a.map().unwrap();
/// assert_eq!(guard.host().unwrap().dims(), &[1]);
/// ```
///
/// A typed, fixed-rank guard takes an array of exactly that rank:
///
/// ```
/// use tenferro_core::tensor::Tensor;
/// let a = Tensor::new([2, 2], &[1, 2, 3, 4]).unwrap();
/// assert_eq!(a.map().unwrap()[[0, 1]], 3);
/// ```
///
/// ```compile_fail,E0308
/// use tenferro_core::tensor::Tensor;
/// let a = Tensor::new([2, 2], &[1, 2, 3, 4]).unwrap();
/// let _ = a.map().unwrap()[[0]];
/// ```
pub struct HostGuard<'a, D: Ty = Dyn, R: Rk = Dyn>(&'a Tensor<D, R>);

impl<T: Element, const N: usize> std::ops::Index<[usize; N]> for HostGuard<'_, T, Rank<N>> {
    type Output = T;

    fn index(&self, index: [usize; N]) -> &T {
        let view = match self.host() {
            Ok(view) => view,
            Err(err) => panic!("invalid host descriptor: {err}"),
        };
        let mut offset = view.offset() as i128;
        for ((i, &dim), &stride) in index.into_iter().zip(view.dims()).zip(view.strides()) {
            assert!(i < dim, "host index out of bounds");
            offset += i as i128 * stride as i128;
        }
        &view.data()[offset as usize]
    }
}

impl<D: Ty, R: Rk> HostGuard<'_, D, R> {
    #[inline]
    fn raw<T: Element>(&self) -> Result<RawStridedRef<'_, T>, TensorError> {
        let layout = &self.0.layout;
        Ok(layout.raw_span_ref(self.0.readable_span()?)?)
    }
}

impl<D: Ty, R: Rk> fmt::Debug for HostGuard<'_, D, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("HostGuard").field(self.0).finish()
    }
}

impl<R: Rk> HostGuard<'_, Dyn, R> {
    /// Borrows the host descriptor after checking its element type.
    ///
    /// # Errors
    /// Returns [`TensorError::DType`] on a dtype mismatch,
    /// [`TensorError::Uninitialised`] when initialisation is unproven, or
    /// [`TensorError::Layout`] on index overflow.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::{Dyn, Tensor};
    /// let a: Tensor = Tensor::new([1], &[3_i32]).unwrap().cast::<Dyn, Dyn>().unwrap();
    /// assert!(a.map().unwrap().host::<f32>().is_err());
    /// ```
    #[inline]
    pub fn host<T: Element>(&self) -> Result<RawStridedRef<'_, T>, TensorError> {
        self.raw()
    }
}

impl<T: Element, R: Rk> HostGuard<'_, T, R> {
    /// Borrows the descriptor with the already-checked element type.
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] on index overflow or an invalid host
    /// descriptor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([1], &[3_i32]).unwrap();
    /// let guard = a.map().unwrap();
    /// assert_eq!(guard.host().unwrap().dims(), &[1]);
    /// ```
    #[inline]
    pub fn host(&self) -> Result<RawStridedRef<'_, T>, TensorError> {
        self.raw()
    }
}

/// Exclusive host mapping of one tensor (K3b).
///
/// Writes go straight into the tensor. [`commit`](Self::commit) states that
/// the update is complete; without it the values are initialised but
/// unspecified, as after a failed operation (K5).
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::Tensor;
/// let mut a = Tensor::new([1], &[1.0])?;
/// let alias = a.cast::<f64, tenferro_core::tensor::Dyn>()?;
/// assert!(a.map_mut().is_err());
/// drop(alias);
/// a.map_mut()?.commit();
/// # Ok::<(), tenferro_core::tensor::TensorError>(())
/// ```
#[must_use = "call `commit` when the update is complete"]
pub struct HostMutGuard<'a, D: Ty = Dyn, R: Rk = Dyn>(&'a mut Tensor<D, R>);

impl<D: Ty, R: Rk> HostMutGuard<'_, D, R> {
    #[inline]
    fn raw<T: Element>(&mut self) -> Result<RawStridedMut<'_, T>, TensorError> {
        let tensor = &mut *self.0;
        if tensor.dtype != T::TYPE {
            return Err(TensorError::DType);
        }
        let span = tensor.layout.span();
        let Storage::Host(block) = &mut tensor.storage else {
            return Err(TensorError::NotHost);
        };
        // SAFETY (S6, K3b): `map_mut` checked that the span is initialised,
        // the dtype names the element type, and `&mut [T]` keeps it valid.
        let values = unsafe { &mut *(ptr::from_mut(block.span_mut::<T>(span)?) as *mut [T]) };
        Ok(tensor.layout.raw_span_mut(values)?)
    }

    /// States that the update is complete.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// Tensor::new([1], &[1])?.map_mut()?.commit();
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    pub fn commit(self) {}
}

impl<R: Rk> HostMutGuard<'_, Dyn, R> {
    /// Borrows the mutable descriptor after checking its element type.
    ///
    /// # Errors
    /// Returns [`TensorError::DType`] on a dtype mismatch.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let mut a = Tensor::new([1], &[1.0])?.into_dyn();
    /// assert!(a.map_mut()?.host::<f32>().is_err());
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    #[inline]
    pub fn host<T: Element>(&mut self) -> Result<RawStridedMut<'_, T>, TensorError> {
        self.raw()
    }
}

impl<T: Element, R: Rk> HostMutGuard<'_, T, R> {
    /// Borrows the mutable descriptor with the claimed element type.
    ///
    /// # Errors
    /// Returns [`TensorError::View`] for an invalid host descriptor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// assert_eq!(Tensor::new([1], &[1.0])?.map_mut()?.host()?.dims(), &[1]);
    /// # Ok::<(), tenferro_core::tensor::TensorError>(())
    /// ```
    #[inline]
    pub fn host(&mut self) -> Result<RawStridedMut<'_, T>, TensorError> {
        self.raw()
    }
}

impl<D: Ty, R: Rk> fmt::Debug for HostMutGuard<'_, D, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("HostMutGuard").field(&*self.0).finish()
    }
}
