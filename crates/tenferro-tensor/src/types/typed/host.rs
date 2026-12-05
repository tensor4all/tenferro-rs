//! Host-resident constructors, accessors and conversions of `TypedTensor`.

use crate::memory::{HostReadGuard, HostWriteGuard};
use crate::types::layout::{tensor_layout_error, try_checked_shape_len};
use crate::types::{
    host_read_guard, host_write_guard, promote_host_group, row_major_reorder, Dynamic,
    DynamicStorage, Gpu, GroupStorage, Host, HostData, HostStorage, Representation, TensorScalar,
    TensorStorageRef, TensorStorageRefMut, TypedTensor, TypedTensorView, TypedTensorViewMut,
};
use tenferro_tensor_core::{Rank, TensorRank, ValidationError};

/// Validate and adopt a column-major host vector as a statically host-owned tensor.
fn typed_host_tensor_from_vec_col_major<T, R: TensorRank>(
    shape: impl tenferro_tensor_core::IntoRankShape<R>,
    data: Vec<T>,
    op: &'static str,
) -> crate::Result<TypedTensor<T, R, Host>> {
    let shape = shape
        .into_rank_shape()
        .map_err(|err| tensor_layout_error(op, err))?;
    let layout = tenferro_tensor_core::col_major_strides(shape.as_ref())
        .map_err(|err| tensor_layout_error(op, err))?;
    try_checked_shape_len(shape.as_ref(), data.len(), op)?;
    Ok(TypedTensor {
        shape,
        placement: <Host as Representation>::default_placement(),
        layout,
        col_major_compact: true,
        storage: HostStorage {
            data: HostData::new(data),
        },
    })
}

impl<T, R: TensorRank> TypedTensor<T, R, Host> {
    /// Adopt a column-major host `Vec<T>` as a statically host-owned tensor.
    ///
    /// The payload is the caller's vector itself; `T` needs no `Copy`,
    /// [`TensorScalar`] or arithmetic bound, and no group, session or device is
    /// involved.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{Host, Rank, TypedTensor};
    /// struct Custom(String);
    /// let tensor = TypedTensor::<Custom, Rank<2>, Host>::from_host_vec_col_major(
    ///     [1, 2], vec![Custom("a".into()), Custom("b".into())],
    /// )?;
    /// assert_eq!(tensor[&[0, 1]].0.as_str(), "b");
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Returns [`crate::Error::Validation`] for a rank mismatch, shape/data
    /// length mismatch or shape/stride arithmetic overflow.
    pub fn from_host_vec_col_major(
        shape: impl tenferro_tensor_core::IntoRankShape<R>,
        data: Vec<T>,
    ) -> crate::Result<Self> {
        typed_host_tensor_from_vec_col_major(shape, data, "from_host_vec_col_major")
    }

    /// Explicitly import row-major host values into column-major storage.
    ///
    /// Clones each input element once.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{Host, Rank, TypedTensor};
    /// let tensor = TypedTensor::<i32, Rank<2>, Host>::from_host_vec_row_major(
    ///     [2, 3], vec![1, 2, 3, 4, 5, 6],
    /// )?;
    /// assert_eq!(tensor[&[1, 0]], 4);
    /// assert_eq!(tensor[&[0, 2]], 3);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Returns [`crate::Error::Validation`] for a rank, shape-length or stride
    /// overflow, or when the shape product disagrees with the input length.
    pub fn from_host_vec_row_major(
        shape: impl tenferro_tensor_core::IntoRankShape<R>,
        data: Vec<T>,
    ) -> crate::Result<Self>
    where
        T: Clone,
    {
        let (shape, data) = row_major_reorder(shape, data, "from_host_vec_row_major")?;
        typed_host_tensor_from_vec_col_major(shape, data, "from_host_vec_row_major")
    }

    /// Borrow the owned host elements.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// assert_eq!(tensor.as_slice(), &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn as_slice(&self) -> &[T] {
        self.storage.data.as_slice()
    }

    /// Alias of [`Self::as_slice`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// assert_eq!(tensor.host_data(), &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn host_data(&self) -> &[T] {
        self.as_slice()
    }

    /// Exclusively borrow the owned host elements.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let mut tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// tensor.host_data_mut()[0] = 5;
    /// assert_eq!(tensor.as_slice(), &[5, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn host_data_mut(&mut self) -> &mut [T] {
        self.storage.data.as_mut_slice()
    }

    /// Borrow one element by checked column-major multi-index.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2, 2], vec![1, 2, 3, 4])?;
    /// assert_eq!(tensor.get(&[1, 1])?, &4);
    /// assert!(tensor.get(&[2, 0]).is_err());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`crate::Error::Validation`] for a wrong rank, an out-of-range
    /// coordinate or offset arithmetic overflow.
    pub fn get(&self, indices: &[usize]) -> crate::Result<&T> {
        let offset = self.linear_offset(indices)?;
        self.as_slice().get(offset).ok_or_else(|| {
            crate::Error::validation("TypedTensor::get", ValidationError::ViewOutOfBounds)
        })
    }

    /// Exclusively borrow one element by checked column-major multi-index.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let mut tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// *tensor.get_mut(&[1])? = 9;
    /// assert_eq!(tensor.as_slice(), &[1, 9]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`crate::Error::Validation`] for a wrong rank, an out-of-range
    /// coordinate or offset arithmetic overflow.
    pub fn get_mut(&mut self, indices: &[usize]) -> crate::Result<&mut T> {
        let offset = self.linear_offset(indices)?;
        self.host_data_mut().get_mut(offset).ok_or_else(|| {
            crate::Error::validation("TypedTensor::get_mut", ValidationError::ViewOutOfBounds)
        })
    }

    /// Consume this tensor and return the original host vector.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// assert_eq!(tensor.into_host_vec(), vec![1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn into_host_vec(self) -> Vec<T> {
        self.storage.data.into_vec()
    }

    /// Consume this tensor and return its shape and column-major host vector.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2, 1], vec![1, 2])?;
    /// let (shape, data) = tensor.into_vec_col_major();
    /// assert_eq!(shape, vec![2, 1]);
    /// assert_eq!(data, vec![1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn into_vec_col_major(self) -> (Vec<usize>, Vec<T>) {
        let shape = self.shape().to_vec();
        (shape, self.into_host_vec())
    }

    /// Make an explicit independent host copy with the same placement.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let tensor = TypedTensor::<String, DynRank, Host>::from_host_vec_col_major(vec![1], vec!["a".into()])?;
    /// let copy = tensor.clone();
    /// assert_eq!(copy[&[0]], "a");
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn duplicate(&self) -> Self
    where
        T: Clone,
    {
        let mut copy = typed_host_tensor_from_vec_col_major::<T, R>(
            self.shape.clone(),
            self.as_slice().to_vec(),
            "TypedTensor::duplicate",
        )
        .unwrap_or_else(|err| unreachable!("a validated host owner re-copies: {err}"));
        copy.placement = self.placement.clone();
        copy
    }

    /// Move this host owner into the runtime union without copying or regrouping.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{Dynamic, DynRank, Host, TypedTensor};
    /// let host = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![1], vec![7])?;
    /// let dynamic: TypedTensor<i32, DynRank, Dynamic> = host.into_dynamic();
    /// assert_eq!(dynamic.host_data()?, &[7]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn into_dynamic(self) -> TypedTensor<T, R, Dynamic> {
        TypedTensor {
            shape: self.shape,
            placement: self.placement,
            layout: self.layout,
            col_major_compact: self.col_major_compact,
            storage: DynamicStorage::Host(self.storage),
        }
    }

    /// Borrow this host owner as a typed view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// let view = tensor.as_view();
    /// assert_eq!(view.shape(), &[2]);
    /// assert_eq!(view.as_host_slice(), &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn as_view(&self) -> TypedTensorView<'_, T, R, Host> {
        TypedTensorView {
            buffer: TensorStorageRef::Host(self.as_slice()),
            root: None,
            layout: self.layout(),
            placement: self.placement.clone(),
            _representation: std::marker::PhantomData,
        }
    }

    /// Exclusively borrow this host owner as a mutable typed view.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let mut tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// tensor.as_view_mut().as_host_slice_mut()[1] = 4;
    /// assert_eq!(tensor.as_slice(), &[1, 4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn as_view_mut(&mut self) -> TypedTensorViewMut<'_, T, R, Host> {
        let layout = self.layout();
        let placement = self.placement.clone();
        TypedTensorViewMut {
            buffer: TensorStorageRefMut::Host(self.storage.data.as_mut_slice()),
            root: None,
            layout,
            placement,
            _representation: std::marker::PhantomData,
        }
    }
}

impl<T: Clone, R: TensorRank> Clone for TypedTensor<T, R, Host> {
    fn clone(&self) -> Self {
        self.duplicate()
    }
}

impl<T, R: TensorRank> std::ops::Index<&[usize]> for TypedTensor<T, R, Host> {
    type Output = T;

    /// # Panics
    ///
    /// Panics when the index has the wrong rank or is out of bounds, like any
    /// other slice indexing. Use [`TypedTensor::get`] for the checked form.
    fn index(&self, indices: &[usize]) -> &T {
        match self.get(indices) {
            Ok(value) => value,
            Err(err) => panic!("TypedTensor host index {indices:?} is invalid: {err}"),
        }
    }
}

impl<T, R: TensorRank> std::ops::IndexMut<&[usize]> for TypedTensor<T, R, Host> {
    /// # Panics
    ///
    /// Panics when the index has the wrong rank or is out of bounds, like any
    /// other slice indexing. Use [`TypedTensor::get_mut`] for the checked form.
    fn index_mut(&mut self, indices: &[usize]) -> &mut T {
        match self.get_mut(indices) {
            Ok(value) => value,
            Err(err) => panic!("TypedTensor host index {indices:?} is invalid: {err}"),
        }
    }
}

impl<T, const N: usize> std::ops::Index<[usize; N]> for TypedTensor<T, Rank<N>, Host> {
    type Output = T;

    /// # Panics
    ///
    /// Panics when an index is out of bounds, like any other slice indexing.
    /// Use [`TypedTensor::get`] for the checked form.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Host, Rank, TypedTensor};
    /// let tensor =
    ///     TypedTensor::<i32, Rank<2>, Host>::from_host_vec_col_major([2, 2], vec![1, 2, 3, 4])?;
    /// assert_eq!(tensor[[0, 1]], 3);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn index(&self, indices: [usize; N]) -> &T {
        match self.get(&indices) {
            Ok(value) => value,
            Err(err) => panic!("TypedTensor host index {indices:?} is invalid: {err}"),
        }
    }
}

impl<T, const N: usize> std::ops::Index<&[usize; N]> for TypedTensor<T, Rank<N>, Host> {
    type Output = T;

    /// The `&[usize; N]` spelling, which keeps a bare `&[i, j]` literal
    /// resolving as an integer index rather than forcing `usize` inference to
    /// choose between the slice and array spellings.
    ///
    /// # Panics
    ///
    /// Panics when an index is out of bounds, like any other slice indexing.
    /// Use [`TypedTensor::get`] for the checked form.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Host, Rank, TypedTensor};
    /// let tensor =
    ///     TypedTensor::<i32, Rank<2>, Host>::from_host_vec_col_major([2, 2], vec![1, 2, 3, 4])?;
    /// assert_eq!(tensor[&[0, 1]], 3);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn index(&self, indices: &[usize; N]) -> &T {
        std::ops::Index::index(self, *indices)
    }
}

impl<T, const N: usize> std::ops::IndexMut<[usize; N]> for TypedTensor<T, Rank<N>, Host> {
    /// # Panics
    ///
    /// Panics when an index is out of bounds, like any other slice indexing.
    /// Use [`TypedTensor::get_mut`] for the checked form.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Host, Rank, TypedTensor};
    /// let mut tensor =
    ///     TypedTensor::<i32, Rank<2>, Host>::from_host_vec_col_major([2, 2], vec![1, 2, 3, 4])?;
    /// tensor[[1, 0]] = 7;
    /// assert_eq!(tensor.as_slice(), &[1, 7, 3, 4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn index_mut(&mut self, indices: [usize; N]) -> &mut T {
        match self.get_mut(&indices) {
            Ok(value) => value,
            Err(err) => panic!("TypedTensor host index {indices:?} is invalid: {err}"),
        }
    }
}

impl<T, const N: usize> std::ops::IndexMut<&[usize; N]> for TypedTensor<T, Rank<N>, Host> {
    /// # Panics
    ///
    /// Panics when an index is out of bounds, like any other slice indexing.
    /// Use [`TypedTensor::get_mut`] for the checked form.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Host, Rank, TypedTensor};
    /// let mut tensor =
    ///     TypedTensor::<i32, Rank<2>, Host>::from_host_vec_col_major([2, 2], vec![1, 2, 3, 4])?;
    /// tensor[&[1, 0]] = 7;
    /// assert_eq!(tensor.as_slice(), &[1, 7, 3, 4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn index_mut(&mut self, indices: &[usize; N]) -> &mut T {
        std::ops::IndexMut::index_mut(self, *indices)
    }
}

impl<T, const N: usize> std::ops::Index<[usize; N]> for TypedTensor<T, Rank<N>> {
    type Output = T;

    /// # Panics
    ///
    /// Panics when an index is out of bounds or when the storage is not
    /// host-accessible, like any other slice indexing. Use
    /// [`TypedTensor::get`] for the checked form.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Rank, TypedTensor};
    /// let tensor = TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?;
    /// assert_eq!(tensor[[0, 1]], 3.);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn index(&self, indices: [usize; N]) -> &T {
        match self.get(&indices) {
            Ok(value) => value,
            Err(err) => panic!("TypedTensor index {indices:?} is invalid: {err}"),
        }
    }
}

impl<T, const N: usize> std::ops::IndexMut<[usize; N]> for TypedTensor<T, Rank<N>> {
    /// # Panics
    ///
    /// Panics when an index is out of bounds or when the storage is not
    /// host-accessible, like any other slice indexing. Use
    /// [`TypedTensor::get_mut`] for the checked form.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use tenferro_tensor::{Rank, TypedTensor};
    /// let mut tensor = TypedTensor::<f64, Rank<2>>::from_vec_col_major([2, 2], vec![1., 2., 3., 4.])?;
    /// tensor[[1, 0]] = 7.;
    /// assert_eq!(tensor.as_slice()?, &[1., 7., 3., 4.]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    fn index_mut(&mut self, indices: [usize; N]) -> &mut T {
        match self.get_mut(&indices) {
            Ok(value) => value,
            Err(err) => panic!("TypedTensor index {indices:?} is invalid: {err}"),
        }
    }
}

impl<T, R: TensorRank> TypedTensor<T, R, Host> {
    /// Borrow the owned host elements through one owning read mapping.
    ///
    /// The guard retains the exclusive borrow of this owner, so no other access
    /// can overlap it while the mapping is alive.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// let guard = tensor.map_read();
    /// assert_eq!(&guard[..], &[1, 2]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn map_read(&self) -> HostReadGuard<'_, T> {
        host_read_guard(self.as_slice())
    }

    /// Exclusively borrow the owned host elements through one owning write mapping.
    ///
    /// Publish data with [`HostWriteGuard::copy_from_slice`]; the mapping is
    /// released when the guard is dropped.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let mut tensor = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1, 2])?;
    /// tensor.map_write().copy_from_slice(&[3, 4]).unwrap();
    /// assert_eq!(tensor.as_slice(), &[3, 4]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn map_write(&mut self) -> HostWriteGuard<'_, T>
    where
        T: Clone,
    {
        host_write_guard(self.host_data_mut())
    }
}

impl<T: TensorScalar, R: TensorRank> TypedTensor<T, R, Host> {
    /// Promote this plain host owner into a group-backed owner.
    ///
    /// The payload is adopted as a provider root: no element is copied and a
    /// pooled return target survives the promotion.
    ///
    /// # Examples
    /// ```
    /// use tenferro_tensor::{DynRank, Host, TypedTensor};
    /// let host = TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![2], vec![1.0, 2.0])?;
    /// let gpu = host.promote()?;
    /// assert_eq!(gpu.host_data()?, &[1.0, 2.0]);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    /// # Errors
    /// Returns [`crate::Error::RuntimeState`] when the new allocation group
    /// rejects the promoted root or its recycler.
    pub fn promote(self) -> crate::Result<TypedTensor<T, R, Gpu>> {
        let TypedTensor {
            shape,
            placement,
            layout,
            col_major_compact,
            storage,
        } = self;
        let group = promote_host_group(shape.clone(), storage.data)?;
        Ok(TypedTensor {
            shape,
            placement,
            layout,
            col_major_compact,
            storage: GroupStorage {
                group: Box::new(group),
            },
        })
    }
}
