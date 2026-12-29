//! Tensor dtype and rank claims (T1–T7).

use std::{marker::PhantomData, ops::Deref, sync::Arc};

use num_complex::{Complex32, Complex64};
use strided_view::RawStridedRef;
use thiserror::Error;

use crate::{
    layout::{Layout, LayoutError},
    storage::{HostBlock, ReadOnlyHost},
};

/// An erased dtype or rank claim.
///
/// ```
/// let _: Option<tenferro_core::tensor::Tensor<tenferro_core::tensor::Dyn>> = None;
/// ```
pub struct Dyn;

/// A compile-time rank claim.
///
/// ```
/// let _: Option<tenferro_core::tensor::Rank<9>> = None;
/// ```
pub struct Rank<const N: usize>;

/// Runtime dtype of a native tensor.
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
}

mod sealed {
    pub trait Ty {}
    pub trait Rk {}
}

/// Sealed dtype claim, either a native element or [`Dyn`].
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
/// ```
/// fn accepts<T: tenferro_core::tensor::Element>() {}
/// accepts::<bool>();
/// ```
pub trait Element: Ty + Copy + Send + Sync + 'static {
    /// Runtime dtype corresponding to this Rust type.
    const TYPE: DType;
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
    ($($t:ty => $dtype:ident),* $(,)?) => {$(
        impl sealed::Ty for $t {}
        impl Ty for $t {
            const DTYPE: Option<DType> = Some(DType::$dtype);
        }
        impl Element for $t {
            const TYPE: DType = DType::$dtype;
        }
    )*};
}
elements!(f32 => F32, f64 => F64, i32 => I32, i64 => I64, bool => Bool,
          Complex32 => C32, Complex64 => C64);

/// An invalid tensor layout, claim, or host mapping.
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
    /// Backing length differs from the compact shape's element count.
    #[error("backing length does not match shape")]
    Length,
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
    /// A read-only host allocation cannot be a mutable destination.
    #[error("destination storage is read-only")]
    ReadOnly,
}

/// A tensor with optional dtype and rank claims. Weakening borrows the same tensor.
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
    storage: HostBlock,
    layout: Layout,
    dtype: DType,
    claim: PhantomData<fn() -> (D, R)>,
}

impl Tensor {
    pub(crate) fn from_block(layout: Layout, dtype: DType, storage: HostBlock) -> Self {
        Self {
            layout,
            dtype,
            storage,
            claim: PhantomData,
        }
    }

    pub(crate) fn into_parts(self) -> (HostBlock, Layout, DType) {
        (self.storage, self.layout, self.dtype)
    }
}

impl<T: Element, const N: usize> Tensor<T, Rank<N>> {
    /// Copies the values into a compact column-major host tensor.
    ///
    /// # Errors
    /// Returns [`TensorError::Layout`] on invalid dimensions or index overflow,
    /// and [`TensorError::Length`] when the value count does not match the shape.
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
    /// Rejects invalid geometry, a mismatched value count or failed allocation.
    ///
    /// # Examples
    /// ```
    /// use tenferro_core::{storage::HostPool, tensor::Tensor};
    /// let pool = HostPool::new(4096);
    /// let tensor = Tensor::new_in([1], &[3], &pool).unwrap();
    /// assert!(tensor.map().is_ok());
    /// ```
    pub fn new_in(
        dims: [usize; N],
        values: &[T],
        pool: &crate::storage::HostPool,
    ) -> Result<Self, TensorError> {
        Self::copy_native(dims, values, Some(pool))
    }

    fn copy_native(
        dims: [usize; N],
        values: &[T],
        pool: Option<&crate::storage::HostPool>,
    ) -> Result<Self, TensorError> {
        let layout = Layout::compact(&dims)?;
        if layout.span()?.end != values.len() {
            return Err(TensorError::Length);
        }
        Ok(Self {
            storage: HostBlock::Native(crate::storage::Native::copy(values, pool)?),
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
    /// layout span exceeds the allocation, or [`TensorError::Layout`] on index
    /// overflow.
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
        match layout.span() {
            Ok(span) if span.end <= owner.len() => Ok(Self {
                storage: HostBlock::Adopted {
                    len: owner.len(),
                    owner: Arc::new(owner),
                },
                layout,
                dtype: T::TYPE,
                claim: PhantomData,
            }),
            Ok(_) => Err((TensorError::Length, owner)),
            Err(err) => Err((err.into(), owner)),
        }
    }

    /// Adopts immutable host storage without copying. On error the caller gets
    /// the owner back. A valid layout alone does not establish readability.
    ///
    /// # Errors
    /// Returns the owner unchanged with [`TensorError::Length`] when the layout
    /// span exceeds the allocation, or [`TensorError::Layout`] on index overflow.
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
        match layout.span() {
            Ok(span) if span.end <= owner.len() => Ok(Self {
                storage: HostBlock::ReadOnly {
                    len: owner.len(),
                    readable: owner.readable_prefix(span.end),
                    owner: Arc::new(owner),
                },
                layout,
                dtype: T::TYPE,
                claim: PhantomData,
            }),
            Ok(_) => Err((TensorError::Length, owner)),
            Err(err) => Err((err.into(), owner)),
        }
    }
}

impl<D: Ty, R: Rk> Tensor<D, R> {
    /// Returns the physical dtype, regardless of claims.
    ///
    /// ```
    /// use tenferro_core::tensor::{DType, Tensor};
    /// assert_eq!(Tensor::new([], &[0_i64]).unwrap().dtype(), DType::I64);
    /// ```
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Borrows the tensor geometry.
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// assert_eq!(Tensor::new([1], &[3]).unwrap().layout().dims(), &[1]);
    /// ```
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Shares storage with a tensor whose requested claims have been checked.
    ///
    /// # Errors
    /// Returns [`TensorError::DType`] if the runtime dtype does not satisfy the
    /// claim, or [`TensorError::Rank`] if the runtime rank does not match.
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
        Ok(Tensor {
            storage: self.storage.clone(),
            layout: self.layout.clone(),
            dtype: self.dtype,
            claim: PhantomData,
        })
    }

    /// Borrows host storage without performing any transfer.
    ///
    /// # Errors
    /// Returns [`TensorError::Uninitialised`] for read-only storage whose span
    /// is not known to be initialised. Native host tensors created by
    /// [`Tensor::new`] are always readable.
    ///
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([1], &[3]).unwrap();
    /// assert!(a.map().unwrap().host().is_ok());
    /// ```
    pub fn map(&self) -> Result<HostGuard<'_, D, R>, TensorError> {
        if let HostBlock::ReadOnly {
            readable: false, ..
        } = &self.storage
        {
            return Err(TensorError::Uninitialised);
        }
        Ok(HostGuard(self))
    }

    pub(crate) fn is_native(&self) -> bool {
        self.storage.is_native()
    }

    pub(crate) fn base_address(&self) -> Result<usize, TensorError> {
        self.storage.base_address(self.dtype)
    }

    pub(crate) fn backing_len(&self) -> usize {
        self.storage.backing_len()
    }

    pub(crate) fn is_read_only(&self) -> bool {
        self.storage.is_read_only()
    }

    pub(crate) fn writable_exclusive(&self) -> bool {
        self.storage.writable_exclusive()
    }

    pub(crate) fn writable_slice_mut<T: Element>(&mut self) -> Result<&mut [T], TensorError> {
        if self.dtype != T::TYPE {
            return Err(TensorError::DType);
        }
        if matches!(self.storage, HostBlock::ReadOnly { .. }) {
            return Err(TensorError::ReadOnly);
        }
        self.storage
            .writable_slice_mut::<T>()
            .ok_or(TensorError::SharedStorage)
    }

    // T3: only the two Deref implementations call this, each dropping one
    // claim. repr(C) gives identical field layout across instantiations because
    // the sole generic field is PhantomData, always zero-sized and align 1.
    // The shared borrow preserves provenance and cannot replace the tensor.
    fn weaken<D2: Ty, R2: Rk>(&self) -> &Tensor<D2, R2> {
        // SAFETY: the only callers drop claims and the layout is unchanged.
        unsafe { &*std::ptr::from_ref(self).cast() }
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
    fn raw<T: Element>(&self) -> Result<RawStridedRef<'_, T>, TensorError> {
        let values = match &self.0.storage {
            HostBlock::Native(owner) => owner.as_slice().ok_or(TensorError::DType)?,
            HostBlock::Adopted { owner, .. } => owner
                .downcast_ref::<hostbuf::Buffer<T>>()
                .ok_or(TensorError::DType)?
                .as_slice(),
            HostBlock::ReadOnly { owner, .. } => owner
                .downcast_ref::<ReadOnlyHost<T>>()
                .ok_or(TensorError::DType)?
                .span(0..self.0.layout.span()?.end)
                .ok_or(TensorError::Uninitialised)?,
        };
        Ok(self.0.layout.raw_ref(values)?)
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
    /// ```
    /// use tenferro_core::tensor::{Dyn, Tensor};
    /// let a: Tensor = Tensor::new([1], &[3_i32]).unwrap().cast::<Dyn, Dyn>().unwrap();
    /// assert!(a.map().unwrap().host::<f32>().is_err());
    /// ```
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
    /// ```
    /// use tenferro_core::tensor::Tensor;
    /// let a = Tensor::new([1], &[3_i32]).unwrap();
    /// let guard = a.map().unwrap();
    /// assert_eq!(guard.host().unwrap().dims(), &[1]);
    /// ```
    pub fn host(&self) -> Result<RawStridedRef<'_, T>, TensorError> {
        match self.raw() {
            Err(TensorError::DType) => unreachable!("checked dtype claim"),
            result => result,
        }
    }
}
