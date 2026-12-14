//! Hyperslab (partial) I/O: create a dataset without data, then write and read
//! contiguous boxes of it.
//!
//! Offsets and counts are column-major like every tenferro shape. The HDF5
//! offset and count are the same lists reversed, exactly as the extents are, so
//! a column-major box of the logical tensor is the C-order box of the stored
//! dataspace and its compact buffer goes to HDF5 without a copy.

use core::any::TypeId;
use core::mem::size_of;
use hdf5_rt::{Dataset, Group, H5Type, Hyperslab, Selection, SliceOrIndex};
use tenferro_tensor::{
    DType, DynRank, Host, Representation, Tensor, TensorRank, TensorScalar, TypedTensor,
    TypedTensorView, TypedTensorViewMut,
};

use crate::error::Error;
use crate::read::{load, ReadOptions};
use crate::schema;

/// Storage options for [`create_dataset`].
///
/// The default stores the dataset contiguously, without filters. Only filters
/// built into libhdf5 are offered.
///
/// # Examples
///
/// ```
/// use tenferro_hdf5::CreateOptions;
///
/// let options = CreateOptions::default().chunk(vec![4, 2]).deflate(4).shuffle(true);
/// assert_eq!(options.chunk, Some(vec![4, 2]));
/// assert_eq!(options.deflate, Some(4));
/// assert!(options.shuffle);
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct CreateOptions {
    /// Chunk shape, column-major like the dataset shape (stored reversed, as the
    /// extents are). `None` lets HDF5 choose: contiguous storage without
    /// filters, automatic chunking with them.
    pub chunk: Option<Vec<usize>>,
    /// Deflate (gzip) compression level, 0 to 9.
    pub deflate: Option<u8>,
    /// Apply the shuffle filter before compression.
    pub shuffle: bool,
}

impl CreateOptions {
    /// Store the dataset in chunks of this column-major shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_hdf5::CreateOptions;
    ///
    /// assert_eq!(CreateOptions::default().chunk(vec![8]).chunk, Some(vec![8]));
    /// ```
    #[must_use]
    pub fn chunk(mut self, chunk: Vec<usize>) -> Self {
        self.chunk = Some(chunk);
        self
    }

    /// Compress with deflate at `level` (0 to 9).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_hdf5::CreateOptions;
    ///
    /// assert_eq!(CreateOptions::default().deflate(6).deflate, Some(6));
    /// ```
    #[must_use]
    pub fn deflate(mut self, level: u8) -> Self {
        self.deflate = Some(level);
        self
    }

    /// Enable or disable the shuffle filter.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_hdf5::CreateOptions;
    ///
    /// assert!(CreateOptions::default().shuffle(true).shuffle);
    /// ```
    #[must_use]
    pub fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }
}

/// Create a dataset of logical `shape` and dtype `T` without writing its payload.
///
/// The schema attributes are written at once, so [`read_info`](crate::read_info),
/// [`read_typed`](crate::read_typed) and [`read_tensor`](crate::read_tensor)
/// work on the whole dataset afterwards. Elements that no hyperslab write has
/// reached read as the fill value, zero (`false` for `bool`).
///
/// # Examples
///
/// ```
/// use tenferro_hdf5::{create_dataset, hdf5, read_info, CreateOptions};
/// use tenferro_tensor::DType;
///
/// let dir = tempfile::tempdir().unwrap();
/// let file = hdf5::File::create(dir.path().join("tensor.h5")).unwrap();
/// let group = file.create_group("tensors").unwrap();
///
/// create_dataset::<f64>(&group, "a", &[4, 3], &CreateOptions::default().chunk(vec![2, 3]))?;
/// let info = read_info(&group, "a")?;
/// assert_eq!(info.dtype, DType::F64);
/// assert_eq!(info.shape, vec![4, 3]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns [`Error::InvalidName`] for a name that is not one ordinary link name,
/// [`Error::RankTooLarge`] above rank 32, [`Error::ShapeOverflow`] for an
/// unrepresentable element count, [`Error::UnsupportedDType`] for a dtype
/// without a v1 encoding, [`Error::AlreadyExists`] when the name is taken, and
/// [`Error::Hdf5`] when HDF5 refuses the dataset, for example a chunk shape of
/// another rank, a zero chunk extent or a deflate filter the library lacks. No
/// link is left behind on failure.
pub fn create_dataset<T>(
    group: &Group,
    name: &str,
    shape: &[usize],
    options: &CreateOptions,
) -> Result<Dataset, Error>
where
    T: TensorScalar + H5Type,
{
    const OP: &str = "create_dataset";
    schema::validate_name(name)?;
    let dtype = T::dtype();
    schema::dtype_name(dtype)?;
    let rank = shape.len();
    if rank > schema::MAX_RANK {
        return Err(Error::RankTooLarge { rank });
    }
    schema::checked_len(shape, size_of::<T>())?;
    if group.link_exists(name) {
        return Err(Error::AlreadyExists {
            name: name.to_owned(),
        });
    }
    let mut builder = group.new_dataset::<T>();
    if let Some(chunk) = &options.chunk {
        builder = builder.chunk(chunk.iter().rev().copied().collect::<Vec<usize>>());
    }
    // Filters run in the order they are added: shuffle must precede deflate.
    if options.shuffle {
        builder = builder.shuffle();
    }
    if let Some(level) = options.deflate {
        builder = builder.deflate(level);
    }
    let dataset = builder
        .shape(schema::file_extents(shape))
        .create(name)
        .map_err(schema::hdf5_err(OP))?;
    if let Err(error) = schema::write_attributes(&dataset, dtype, OP) {
        let _ = group.unlink(name);
        return Err(error);
    }
    Ok(dataset)
}

/// Create a dataset of a runtime `dtype` without writing its payload.
///
/// # Examples
///
/// ```
/// use tenferro_hdf5::{create_dataset_dtype, hdf5, read_info, CreateOptions};
/// use tenferro_tensor::DType;
///
/// let dir = tempfile::tempdir().unwrap();
/// let file = hdf5::File::create(dir.path().join("tensor.h5")).unwrap();
/// let group = file.create_group("tensors").unwrap();
///
/// create_dataset_dtype(&group, "a", DType::C64, &[2, 2], &CreateOptions::default())?;
/// assert_eq!(read_info(&group, "a")?.dtype, DType::C64);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// As [`create_dataset`]; [`Error::UnsupportedDType`] for an `External` dtype.
pub fn create_dataset_dtype(
    group: &Group,
    name: &str,
    dtype: DType,
    shape: &[usize],
    options: &CreateOptions,
) -> Result<Dataset, Error> {
    match dtype {
        DType::F32 => create_dataset::<f32>(group, name, shape, options),
        DType::F64 => create_dataset::<f64>(group, name, shape, options),
        DType::I32 => create_dataset::<i32>(group, name, shape, options),
        DType::I64 => create_dataset::<i64>(group, name, shape, options),
        DType::Bool => create_dataset::<bool>(group, name, shape, options),
        DType::C32 => create_dataset::<num_complex::Complex32>(group, name, shape, options),
        DType::C64 => create_dataset::<num_complex::Complex64>(group, name, shape, options),
        DType::External(_) => Err(Error::UnsupportedDType { dtype }),
    }
}

/// Write `view` into the box of dataset `name` that starts at `offset`.
///
/// The box's `count` is the view's shape. The payload goes to HDF5 straight from
/// the view's host buffer. Everything is validated before HDF5 is called, so a
/// rejected call leaves the dataset unchanged; an empty `count` returns after
/// validation without touching the file.
///
/// # Examples
///
/// ```
/// use tenferro_hdf5::{create_dataset, hdf5, read_typed, write_hyperslab, CreateOptions};
/// use tenferro_tensor::{DynRank, Host, TypedTensor};
///
/// let dir = tempfile::tempdir().unwrap();
/// let file = hdf5::File::create(dir.path().join("tensor.h5")).unwrap();
/// let group = file.create_group("tensors").unwrap();
/// create_dataset::<i32>(&group, "a", &[4], &CreateOptions::default())?;
///
/// let part = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![2], vec![7, 8])?;
/// write_hyperslab(&group, "a", &[1], part.as_view())?;
///
/// let whole: TypedTensor<i32, DynRank, Host> = read_typed(&group, "a")?;
/// assert_eq!(whole.as_slice(), &[0, 7, 8, 0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns the metadata and HDF5 errors of [`read_info`](crate::read_info),
/// [`Error::DTypeMismatch`] when the dataset stores another dtype,
/// [`Error::HyperslabRankMismatch`] when `offset` or the view's rank differs
/// from the dataset's, [`Error::HyperslabOutOfBounds`] when the box leaves the
/// dataset (`offset + count` overflowing included), [`Error::NotCompact`] for a
/// non-compact view, [`Error::NotHostResident`] for backend storage, and
/// [`Error::Hdf5`] when the write fails.
pub fn write_hyperslab<T, R, D>(
    group: &Group,
    name: &str,
    offset: &[usize],
    view: TypedTensorView<'_, T, R, D>,
) -> Result<(), Error>
where
    T: TensorScalar + H5Type,
    R: TensorRank,
    D: Representation,
{
    const OP: &str = "write_hyperslab";
    let (dataset, dtype, shape, _) = load(group, name, OP)?;
    check_dtype::<T>(dtype)?;
    let count = view.shape().to_vec();
    check_box(&shape, offset, &count)?;
    let compact = view
        .is_col_major_contiguous()
        .map_err(|source| Error::Tensor { source })?;
    if !compact {
        return Err(Error::NotCompact {
            shape: count,
            strides: view.strides().to_vec(),
        });
    }
    let data = view
        .as_slice()
        .map_err(|source| Error::NotHostResident { op: OP, source })?;
    if data.is_empty() {
        return Ok(());
    }
    dataset
        .as_writer()
        .write_slice_raw(data, selection(offset, &count))
        .map_err(schema::hdf5_err(OP))
}

/// Write a dtype-erased tensor into the box of dataset `name` that starts at `offset`.
///
/// # Examples
///
/// ```
/// use tenferro_hdf5::{create_dataset_dtype, hdf5, read_tensor, write_hyperslab_tensor, CreateOptions};
/// use tenferro_tensor::{DType, Tensor};
///
/// let dir = tempfile::tempdir().unwrap();
/// let file = hdf5::File::create(dir.path().join("tensor.h5")).unwrap();
/// let group = file.create_group("tensors").unwrap();
/// create_dataset_dtype(&group, "a", DType::F32, &[3], &CreateOptions::default())?;
///
/// write_hyperslab_tensor(&group, "a", &[2], &Tensor::from_vec_col_major(vec![1], vec![1.5_f32])?)?;
/// let whole = read_tensor(&group, "a")?;
/// assert_eq!(whole.as_slice::<f32>()?, &[0.0, 0.0, 1.5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// As [`write_hyperslab`]; [`Error::UnsupportedDType`] for an `External` payload.
pub fn write_hyperslab_tensor(
    group: &Group,
    name: &str,
    offset: &[usize],
    tensor: &Tensor,
) -> Result<(), Error> {
    fn typed<T: TensorScalar + H5Type>(
        group: &Group,
        name: &str,
        offset: &[usize],
        tensor: &Tensor,
    ) -> Result<(), Error> {
        let typed = tensor.as_typed::<T>().ok_or(Error::UnsupportedDType {
            dtype: tensor.dtype(),
        })?;
        write_hyperslab(group, name, offset, typed.as_view())
    }
    let dtype = tensor.dtype();
    match dtype {
        DType::F32 => typed::<f32>(group, name, offset, tensor),
        DType::F64 => typed::<f64>(group, name, offset, tensor),
        DType::I32 => typed::<i32>(group, name, offset, tensor),
        DType::I64 => typed::<i64>(group, name, offset, tensor),
        DType::Bool => typed::<bool>(group, name, offset, tensor),
        DType::C32 => typed::<num_complex::Complex32>(group, name, offset, tensor),
        DType::C64 => typed::<num_complex::Complex64>(group, name, offset, tensor),
        DType::External(_) => Err(Error::UnsupportedDType { dtype }),
    }
}

/// Read the box `offset`/`count` of dataset `name` into a new tensor.
///
/// Exactly one payload buffer is allocated, which the returned tensor adopts.
/// [`ReadOptions::max_elements`] applies to the box, not to the dataset.
///
/// # Examples
///
/// ```
/// use tenferro_hdf5::{hdf5, read_hyperslab, write_typed, ReadOptions};
/// use tenferro_tensor::{DynRank, Host, TypedTensor};
///
/// let dir = tempfile::tempdir().unwrap();
/// let file = hdf5::File::create(dir.path().join("tensor.h5")).unwrap();
/// let group = file.create_group("tensors").unwrap();
/// // 3 x 2, column-major: [[0, 3], [1, 4], [2, 5]]
/// let whole =
///     TypedTensor::<f64, DynRank, Host>::from_host_vec_col_major(vec![3, 2], (0..6).map(f64::from).collect())?;
/// write_typed(&group, "a", whole.as_view())?;
///
/// let part: TypedTensor<f64, DynRank, Host> =
///     read_hyperslab(&group, "a", &[1, 0], &[2, 2], &ReadOptions::default())?;
/// assert_eq!(part.shape(), &[2, 2]);
/// assert_eq!(part.as_slice(), &[1.0, 2.0, 4.0, 5.0]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns the metadata and HDF5 errors of [`read_info`](crate::read_info),
/// [`Error::DTypeMismatch`], [`Error::HyperslabRankMismatch`],
/// [`Error::HyperslabOutOfBounds`], [`Error::RankMismatch`] for a statically
/// ranked read of another rank, [`Error::ShapeOverflow`],
/// [`Error::ElementLimit`] when the box exceeds the configured limit, and
/// [`Error::InvalidBool`] when a stored `bool` byte is neither 0 nor 1.
pub fn read_hyperslab<T, R>(
    group: &Group,
    name: &str,
    offset: &[usize],
    count: &[usize],
    options: &ReadOptions,
) -> Result<TypedTensor<T, R, Host>, Error>
where
    T: TensorScalar + H5Type,
    R: TensorRank,
{
    let (dataset, dtype, shape, _) = load(group, name, "read_hyperslab")?;
    read_box::<T, R>(&dataset, dtype, &shape, offset, count, options)
}

/// Read the box `offset`/`count` of dataset `name` into a new dtype-erased tensor.
///
/// # Examples
///
/// ```
/// use tenferro_hdf5::{hdf5, read_hyperslab_tensor, write_tensor, ReadOptions};
/// use tenferro_tensor::{DType, Tensor};
///
/// let dir = tempfile::tempdir().unwrap();
/// let file = hdf5::File::create(dir.path().join("tensor.h5")).unwrap();
/// let group = file.create_group("tensors").unwrap();
/// write_tensor(&group, "a", &Tensor::from_vec_col_major(vec![4], vec![1_i64, 2, 3, 4])?)?;
///
/// let part = read_hyperslab_tensor(&group, "a", &[1], &[2], &ReadOptions::default())?;
/// assert_eq!(part.dtype(), DType::I64);
/// assert_eq!(part.as_slice::<i64>()?, &[2, 3]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// As [`read_hyperslab`]; the dtype is taken from the dataset, so a dtype
/// mismatch cannot occur here.
pub fn read_hyperslab_tensor(
    group: &Group,
    name: &str,
    offset: &[usize],
    count: &[usize],
    options: &ReadOptions,
) -> Result<Tensor, Error> {
    fn erased<T: TensorScalar + H5Type>(
        dataset: &Dataset,
        shape: &[usize],
        offset: &[usize],
        count: &[usize],
        options: &ReadOptions,
    ) -> Result<Tensor, Error> {
        let tensor = read_box::<T, DynRank>(dataset, T::dtype(), shape, offset, count, options)?;
        Ok(Tensor::from_typed(tensor.into_dynamic()))
    }
    let (dataset, dtype, shape, _) = load(group, name, "read_hyperslab_tensor")?;
    match dtype {
        DType::F32 => erased::<f32>(&dataset, &shape, offset, count, options),
        DType::F64 => erased::<f64>(&dataset, &shape, offset, count, options),
        DType::I32 => erased::<i32>(&dataset, &shape, offset, count, options),
        DType::I64 => erased::<i64>(&dataset, &shape, offset, count, options),
        DType::Bool => erased::<bool>(&dataset, &shape, offset, count, options),
        DType::C32 => erased::<num_complex::Complex32>(&dataset, &shape, offset, count, options),
        DType::C64 => erased::<num_complex::Complex64>(&dataset, &shape, offset, count, options),
        DType::External(_) => Err(Error::UnsupportedDType { dtype }),
    }
}

/// Read the box of dataset `name` that starts at `offset` into `destination`.
///
/// The box's `count` is the destination's shape. Nothing is allocated for the
/// payload: HDF5 reads straight into the destination's compact host buffer.
/// For `bool`, every byte is validated; on an invalid byte the destination is
/// set to `false` throughout before [`Error::InvalidBool`] is returned, so no
/// invalid `bool` is ever observable.
///
/// # Examples
///
/// ```
/// use tenferro_hdf5::{hdf5, read_hyperslab_into, write_typed};
/// use tenferro_tensor::{DynRank, Host, TypedTensor};
///
/// let dir = tempfile::tempdir().unwrap();
/// let file = hdf5::File::create(dir.path().join("tensor.h5")).unwrap();
/// let group = file.create_group("tensors").unwrap();
/// let whole = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![5], vec![1, 2, 3, 4, 5])?;
/// write_typed(&group, "a", whole.as_view())?;
///
/// let mut part = TypedTensor::<i32, DynRank, Host>::from_host_vec_col_major(vec![3], vec![0; 3])?;
/// read_hyperslab_into(&group, "a", &[2], &mut part.as_view_mut())?;
/// assert_eq!(part.as_slice(), &[3, 4, 5]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns the metadata and HDF5 errors of [`read_info`](crate::read_info),
/// [`Error::DTypeMismatch`], [`Error::HyperslabRankMismatch`],
/// [`Error::HyperslabOutOfBounds`], [`Error::NotCompact`] for a non-compact
/// destination, [`Error::NotHostResident`] for backend storage, and
/// [`Error::InvalidBool`].
pub fn read_hyperslab_into<T, R, D>(
    group: &Group,
    name: &str,
    offset: &[usize],
    destination: &mut TypedTensorViewMut<'_, T, R, D>,
) -> Result<(), Error>
where
    T: TensorScalar + H5Type,
    R: TensorRank,
    D: Representation,
{
    const OP: &str = "read_hyperslab_into";
    let (dataset, dtype, shape, _) = load(group, name, OP)?;
    check_dtype::<T>(dtype)?;
    let count = destination.shape().to_vec();
    check_box(&shape, offset, &count)?;
    let compact = destination
        .is_col_major_contiguous()
        .map_err(|source| Error::Tensor { source })?;
    let start = usize::try_from(destination.offset()).ok();
    let elements = destination.n_elements();
    let (true, Some(start)) = (compact, start) else {
        return Err(Error::NotCompact {
            shape: count,
            strides: destination.strides().to_vec(),
        });
    };
    let storage = destination
        .host_storage_mut()
        .map_err(|source| Error::NotHostResident { op: OP, source })?;
    if elements == 0 {
        return Ok(());
    }
    let Some(region) = start
        .checked_add(elements)
        .and_then(|end| storage.get_mut(start..end))
    else {
        return Err(Error::NotCompact {
            shape: count,
            strides: destination.strides().to_vec(),
        });
    };
    let selection = selection(offset, &count);
    let reader = dataset.as_reader();
    if TypeId::of::<T>() == TypeId::of::<bool>() {
        // SAFETY: `T` is `bool` (checked above), which has the size and
        // alignment of `i8`. The `i8` view, held by `guard`, is the only access
        // to `region` until every byte has been validated as 0 or 1. On every
        // other exit (an HDF5 error part-way through the read, a rejected byte,
        // or an unwind) the guard resets the whole region to 0 (`false`) when
        // it drops, so no invalid `bool` is ever read.
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(region.as_mut_ptr().cast::<i8>(), region.len())
        };
        let mut guard = ZeroOnDrop(Some(bytes));
        let bytes = guard.bytes();
        reader
            .read_slice_into_raw::<i8, _>(selection, bytes)
            .map_err(schema::hdf5_err(OP))?;
        validate_bools(bytes)?;
        guard.disarm();
        return Ok(());
    }
    reader
        .read_slice_into_raw::<T, _>(selection, region)
        .map_err(schema::hdf5_err(OP))?;
    Ok(())
}

/// Resets bytes read into a caller's `bool` storage to 0 (`false`) when it drops
/// still armed, so an early return or an unwind before validation cannot leave a
/// byte other than 0 or 1 behind.
struct ZeroOnDrop<'a>(Option<&'a mut [i8]>);

impl ZeroOnDrop<'_> {
    /// The guarded bytes; only `None` after `disarm`, which consumes the guard.
    fn bytes(&mut self) -> &mut [i8] {
        self.0.as_deref_mut().unwrap_or_default()
    }

    /// Keep the bytes: every one has been validated as 0 or 1.
    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for ZeroOnDrop<'_> {
    fn drop(&mut self) {
        if let Some(bytes) = self.0.as_deref_mut() {
            bytes.fill(0);
        }
    }
}

/// Checks and payload read shared by the typed and the dtype-erased new-tensor reads.
fn read_box<T, R>(
    dataset: &Dataset,
    dtype: DType,
    shape: &[usize],
    offset: &[usize],
    count: &[usize],
    options: &ReadOptions,
) -> Result<TypedTensor<T, R, Host>, Error>
where
    T: TensorScalar + H5Type,
    R: TensorRank,
{
    const OP: &str = "read_hyperslab";
    check_dtype::<T>(dtype)?;
    check_box(shape, offset, count)?;
    let elements = schema::checked_len(count, size_of::<T>())?;
    if let Some(limit) = options.max_elements {
        if elements > limit {
            return Err(Error::ElementLimit { elements, limit });
        }
    }
    if let Some(expected) = R::RANK {
        if expected != count.len() {
            return Err(Error::RankMismatch {
                expected,
                found: count.len(),
            });
        }
    }
    let data = if elements == 0 {
        Vec::new()
    } else if TypeId::of::<T>() == TypeId::of::<bool>() {
        let mut raw = vec![0_i8; elements];
        dataset
            .as_reader()
            .read_slice_into_raw::<i8, _>(selection(offset, count), &mut raw)
            .map_err(schema::hdf5_err(OP))?;
        validate_bools(&raw)?;
        let mut raw = core::mem::ManuallyDrop::new(raw);
        // SAFETY: `T` is `bool` here (checked above), so `bool` and `i8` share
        // size and alignment, every byte was validated to be 0 or 1 (a valid
        // `bool`), and the allocation is released by the same global allocator
        // with the same layout.
        unsafe { Vec::from_raw_parts(raw.as_mut_ptr().cast::<T>(), raw.len(), raw.capacity()) }
    } else {
        // SAFETY: `check_dtype` matched `T::dtype()` to a stored dtype, which is
        // one of f32, f64, i32, i64, c32 and c64 here (bool is handled above).
        // All-zero bytes are a valid value of each, and HDF5 overwrites every
        // element before the vector is used.
        let zero: T = unsafe { core::mem::zeroed() };
        let mut data = vec![zero; elements];
        dataset
            .as_reader()
            .read_slice_into_raw::<T, _>(selection(offset, count), &mut data)
            .map_err(schema::hdf5_err(OP))?;
        data
    };
    let rank_shape =
        R::shape_from_vec(count.iter().copied().collect()).map_err(|source| Error::Tensor {
            source: tenferro_tensor::Error::validation(OP, source),
        })?;
    TypedTensor::<T, R, Host>::from_host_vec_col_major(rank_shape, data)
        .map_err(|source| Error::Tensor { source })
}

fn check_dtype<T: TensorScalar>(found: DType) -> Result<(), Error> {
    if found != T::dtype() {
        return Err(Error::DTypeMismatch {
            expected: T::dtype(),
            found,
        });
    }
    Ok(())
}

/// Require `offset` and `count` of the dataset's rank, and the box inside it.
fn check_box(shape: &[usize], offset: &[usize], count: &[usize]) -> Result<(), Error> {
    for actual in [offset.len(), count.len()] {
        if actual != shape.len() {
            return Err(Error::HyperslabRankMismatch {
                expected: shape.len(),
                actual,
            });
        }
    }
    let inside = shape
        .iter()
        .zip(offset)
        .zip(count)
        .all(|((&extent, &start), &len)| start.checked_add(len).is_some_and(|end| end <= extent));
    if !inside {
        return Err(Error::HyperslabOutOfBounds {
            offset: offset.to_vec(),
            count: count.to_vec(),
            shape: shape.to_vec(),
        });
    }
    Ok(())
}

/// The HDF5 selection of a column-major box: the same lists, reversed.
fn selection(offset: &[usize], count: &[usize]) -> Selection {
    if offset.is_empty() {
        // A rank-0 dataset has a scalar dataspace, which takes no hyperslab.
        return Selection::All;
    }
    let slices: Vec<SliceOrIndex> = offset
        .iter()
        .rev()
        .zip(count.iter().rev())
        .map(|(&start, &count)| SliceOrIndex::SliceCount {
            start,
            step: 1,
            count,
            block: 1,
        })
        .collect();
    Selection::Hyperslab(Hyperslab::from(slices))
}

fn validate_bools(bytes: &[i8]) -> Result<(), Error> {
    match bytes.iter().position(|&byte| byte != 0 && byte != 1) {
        Some(flat_index) => Err(Error::InvalidBool {
            flat_index,
            byte: bytes[flat_index] as u8,
        }),
        None => Ok(()),
    }
}
