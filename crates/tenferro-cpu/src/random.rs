//! Counter-based random number generation on the CPU (tenferro-rs#2714).
//!
//! This is the reference implementation of the `Rng*` primitives: a sample is
//! a pure function of `(algorithm, key, logical column-major element index)`,
//! computed by the scalar `cbrng` crate. The output is a contiguous, freshly
//! allocated tensor, so element `i` of the buffer is element `i` of the
//! logical tensor and the result cannot depend on the storage layout, the
//! thread count, or how a caller splits the sequence into calls.
//!
//! A key is an `I32` tensor of two elements, read as two `u32` words through
//! whatever strides the read carries; it is never written. `rng_integer` also
//! reads its `lo`/`hi` bounds from one-element tensors of the sample dtype.
//!
//! The device path is not implemented: `tenferro-gpu` declares it through the
//! `TensorRandom` hooks and refuses the family in its capability table, and a
//! CUDA kernel over the same block functions must reproduce these bits.

use cbrng::{
    integer, normal, normal_complex, uniform, uniform_complex, CounterRng, Philox4x32_10,
    RandomFloat, RandomInt, RngAlgorithm, Threefry2x32_20,
};
use num_complex::{Complex32, Complex64};
use tenferro_tensor::{DType, Error, Result, Tensor, TensorRead, TensorStructural, TypedTensor};

/// The error for an `RngAlgorithm` this build does not implement.
///
/// `RngAlgorithm` is non-exhaustive, so every algorithm match ends here rather
/// than silently serving a different stream.
fn unsupported_algorithm(op: &'static str, algorithm: RngAlgorithm) -> Error {
    Error::unsupported(
        op,
        format!("algorithm {algorithm} is not implemented by this build"),
    )
}

/// The two `u32` words of a key, in order.
pub(crate) type Key = [u32; 2];

/// Which transform fills the output.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Transform {
    /// Uniform on `[0, 1)`.
    Uniform,
    /// Standard normal; real dtypes draw Box–Muller pairs.
    Normal,
}

/// Read a random operation's key as two `u32` words.
///
/// The key is one `I32[2]` value of any strides; it is read, never written.
pub(crate) fn read_key<B: TensorStructural + ?Sized>(
    backend: &mut B,
    op: &'static str,
    key: TensorRead<'_>,
) -> Result<Key> {
    let key = read_word_pair(backend, op, "key", key)?;
    Ok([key[0] as u32, key[1] as u32])
}

fn read_word_pair<B: TensorStructural + ?Sized>(
    backend: &mut B,
    op: &'static str,
    name: &'static str,
    tensor: TensorRead<'_>,
) -> Result<[i32; 2]> {
    if tensor.dtype() != DType::I32 {
        return Err(Error::dtype_mismatch(op, DType::I32, tensor.dtype()));
    }
    let elements = tensor.shape().iter().product::<usize>();
    if elements != 2 {
        return Err(Error::invalid_argument(
            op,
            name,
            format!("{name} is an I32[2] value, not {elements} element(s)"),
        ));
    }
    let tensor = backend.to_contiguous_read(tensor)?;
    let words = tensor.as_slice::<i32>()?;
    Ok([words[0], words[1]])
}

/// Read one `lo`/`hi` bound of `dtype` as an `i64` (`rng_integer`).
fn read_bound<B: TensorStructural + ?Sized>(
    backend: &mut B,
    op: &'static str,
    name: &'static str,
    bound: TensorRead<'_>,
    dtype: DType,
) -> Result<i64> {
    if bound.dtype() != dtype {
        return Err(Error::dtype_mismatch(op, dtype, bound.dtype()));
    }
    if bound.shape().iter().product::<usize>() != 1 {
        return Err(Error::invalid_argument(
            op,
            name,
            format!("{name} is a one-element tensor"),
        ));
    }
    let bound = backend.to_contiguous_read(bound)?;
    match dtype {
        DType::I32 => Ok(i64::from(bound.as_slice::<i32>()?[0])),
        DType::I64 => Ok(bound.as_slice::<i64>()?[0]),
        other => Err(Error::unsupported_dtype(
            op,
            other,
            "a random bound is an I32 or I64 scalar",
        )),
    }
}

fn vec_tensor<T: tenferro_tensor::TensorScalar>(
    shape: &[usize],
    data: Vec<T>,
) -> Result<TypedTensor<T>> {
    TypedTensor::<T>::from_vec_col_major(shape.to_vec(), data)
}

/// One chunk of a sample stream: the `n` samples at logical element indices
/// `first .. first + n`, in that order.
///
/// `first` is the same parameter the CUDA templates take, so a sequence may be
/// filled in any number of chunks (and, on a device, by any launch shape) and
/// the concatenation is the single-call stream. The CPU fill is serial today:
/// the per-element work is a few multiplies, so a chunked parallel fill is a
/// later optimization, not a correctness requirement.
pub(crate) fn fill_uniform<R: CounterRng, T: RandomFloat>(
    key: Key,
    first: u64,
    n: usize,
) -> Vec<T> {
    (0..n as u64)
        .map(|i| uniform::<R, T>(key, first + i))
        .collect()
}

pub(crate) fn fill_normal<R: CounterRng, T: RandomFloat>(key: Key, first: u64, n: usize) -> Vec<T> {
    (0..n as u64)
        .map(|i| normal::<R, T>(key, first + i))
        .collect()
}

pub(crate) fn fill_uniform_complex<R: CounterRng, T: RandomFloat>(
    key: Key,
    first: u64,
    n: usize,
) -> Vec<[T; 2]> {
    (0..n as u64)
        .map(|i| uniform_complex::<R, T>(key, first + i))
        .collect()
}

pub(crate) fn fill_normal_complex<R: CounterRng, T: RandomFloat>(
    key: Key,
    first: u64,
    n: usize,
) -> Vec<[T; 2]> {
    (0..n as u64)
        .map(|i| normal_complex::<R, T>(key, first + i))
        .collect()
}

pub(crate) fn fill_integer<R: CounterRng, T: RandomInt>(
    key: Key,
    first: u64,
    n: usize,
    lo: T,
    hi: T,
) -> Vec<T> {
    (0..n as u64)
        .map(|i| integer::<R, T>(key, first + i, lo, hi))
        .collect()
}

/// Fill `shape` with `transform` samples of `dtype` for one algorithm.
fn fill<R: CounterRng>(
    key: Key,
    dtype: DType,
    shape: &[usize],
    transform: Transform,
) -> Result<Tensor> {
    let elements = shape.iter().product::<usize>();
    let tensor = match (transform, dtype) {
        #[cfg(feature = "dtype-f32")]
        (Transform::Uniform, DType::F32) => {
            Tensor::from_typed::<f32>(vec_tensor(shape, fill_uniform::<R, f32>(key, 0, elements))?)
        }
        (Transform::Uniform, DType::F64) => {
            Tensor::from_typed::<f64>(vec_tensor(shape, fill_uniform::<R, f64>(key, 0, elements))?)
        }
        #[cfg(feature = "dtype-c32")]
        (Transform::Uniform, DType::C32) => {
            let data = fill_uniform_complex::<R, f32>(key, 0, elements);
            Tensor::from_typed::<Complex32>(vec_tensor(
                shape,
                data.into_iter()
                    .map(|[re, im]| Complex32::new(re, im))
                    .collect(),
            )?)
        }
        (Transform::Uniform, DType::C64) => {
            let data = fill_uniform_complex::<R, f64>(key, 0, elements);
            Tensor::from_typed::<Complex64>(vec_tensor(
                shape,
                data.into_iter()
                    .map(|[re, im]| Complex64::new(re, im))
                    .collect(),
            )?)
        }
        #[cfg(feature = "dtype-f32")]
        (Transform::Normal, DType::F32) => {
            Tensor::from_typed::<f32>(vec_tensor(shape, fill_normal::<R, f32>(key, 0, elements))?)
        }
        (Transform::Normal, DType::F64) => {
            Tensor::from_typed::<f64>(vec_tensor(shape, fill_normal::<R, f64>(key, 0, elements))?)
        }
        #[cfg(feature = "dtype-c32")]
        (Transform::Normal, DType::C32) => {
            let data = fill_normal_complex::<R, f32>(key, 0, elements);
            Tensor::from_typed::<Complex32>(vec_tensor(
                shape,
                data.into_iter()
                    .map(|[re, im]| Complex32::new(re, im))
                    .collect(),
            )?)
        }
        (Transform::Normal, DType::C64) => {
            let data = fill_normal_complex::<R, f64>(key, 0, elements);
            Tensor::from_typed::<Complex64>(vec_tensor(
                shape,
                data.into_iter()
                    .map(|[re, im]| Complex64::new(re, im))
                    .collect(),
            )?)
        }
        // A compiled-out dtype reaches this arm instead of its own: the transform has no kernel
        // for it in this build (the front door in `uniform_read` already named the feature).
        #[allow(unreachable_patterns)]
        (Transform::Uniform | Transform::Normal, other) => {
            return Err(Error::unsupported_dtype(
                match transform {
                    Transform::Uniform => "rng_uniform",
                    Transform::Normal => "rng_normal",
                },
                other,
                "uniform and normal samples are F32, F64, C32 or C64",
            ));
        }
    };
    Ok(tensor)
}

/// Uniform samples on `[0, 1)` of `dtype` and `shape` (tenferro-rs#2714).
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] for a dtype without a uniform transform
/// and [`Error::InvalidArgument`] for a key that is not an `I32[2]` value.
pub(crate) fn uniform_read<B: TensorStructural + ?Sized>(
    backend: &mut B,
    algorithm: RngAlgorithm,
    key: TensorRead<'_>,
    dtype: DType,
    shape: &[usize],
) -> Result<Tensor> {
    tenferro_cpu_basic::check_dtype_enabled("rng_uniform", dtype)?;
    let key = read_key(backend, "rng_uniform", key)?;
    with_algorithm(algorithm, key, dtype, shape, Transform::Uniform)
}

/// Standard normal samples of `dtype` and `shape` (tenferro-rs#2714).
///
/// # Errors
///
/// Returns [`Error::UnsupportedDType`] for a dtype without a normal transform
/// and [`Error::InvalidArgument`] for a key that is not an `I32[2]` value.
pub(crate) fn normal_read<B: TensorStructural + ?Sized>(
    backend: &mut B,
    algorithm: RngAlgorithm,
    key: TensorRead<'_>,
    dtype: DType,
    shape: &[usize],
) -> Result<Tensor> {
    tenferro_cpu_basic::check_dtype_enabled("rng_normal", dtype)?;
    let key = read_key(backend, "rng_normal", key)?;
    with_algorithm(algorithm, key, dtype, shape, Transform::Normal)
}

/// Integers in `[lo, hi)` of `dtype` and `shape` (tenferro-rs#2714).
///
/// The bounds are one-element tensors of `dtype`; `hi <= lo` is an empty range
/// and is refused, because `cbrng` would silently return `lo` for every element
/// (design §4.2, #2714 step 3).
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] when a bound is not a one-element tensor
/// of `dtype` or `hi <= lo`, and [`Error::UnsupportedDType`] for a non-integer
/// dtype.
pub(crate) fn integer_read<B: TensorStructural + ?Sized>(
    backend: &mut B,
    algorithm: RngAlgorithm,
    key: TensorRead<'_>,
    lo: TensorRead<'_>,
    hi: TensorRead<'_>,
    dtype: DType,
    shape: &[usize],
) -> Result<Tensor> {
    let key = read_key(backend, "rng_integer", key)?;
    let lo = read_bound(backend, "rng_integer", "lo", lo, dtype)?;
    let hi = read_bound(backend, "rng_integer", "hi", hi, dtype)?;
    let elements = shape.iter().product::<usize>();
    if !matches!(dtype, DType::I32 | DType::I64) {
        return Err(Error::unsupported_dtype(
            "rng_integer",
            dtype,
            "integer samples are I32 or I64",
        ));
    }
    if hi <= lo {
        return Err(Error::invalid_argument(
            "rng_integer",
            "hi",
            format!("hi must be greater than lo, not {hi} <= {lo}"),
        ));
    }
    let tensor = match algorithm {
        RngAlgorithm::Philox4x32_10 if dtype == DType::I32 => {
            Tensor::from_typed::<i32>(vec_tensor(
                shape,
                fill_integer::<Philox4x32_10, i32>(key, 0, elements, lo as i32, hi as i32),
            )?)
        }
        RngAlgorithm::Threefry2x32_20 if dtype == DType::I32 => {
            Tensor::from_typed::<i32>(vec_tensor(
                shape,
                fill_integer::<Threefry2x32_20, i32>(key, 0, elements, lo as i32, hi as i32),
            )?)
        }
        RngAlgorithm::Philox4x32_10 => Tensor::from_typed::<i64>(vec_tensor(
            shape,
            fill_integer::<Philox4x32_10, i64>(key, 0, elements, lo, hi),
        )?),
        RngAlgorithm::Threefry2x32_20 => Tensor::from_typed::<i64>(vec_tensor(
            shape,
            fill_integer::<Threefry2x32_20, i64>(key, 0, elements, lo, hi),
        )?),
        other => return Err(unsupported_algorithm("rng_integer", other)),
    };
    Ok(tensor)
}

/// The `n` keys of `shape = [n, 2]` derived from `key`; key `j` is row `j` of
/// the `I32[n, 2]` result (tenferro-rs#2714).
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] for a key that is not an `I32[2]` value
/// or a shape other than `[n, 2]`.
pub(crate) fn split_read<B: TensorStructural + ?Sized>(
    backend: &mut B,
    algorithm: RngAlgorithm,
    key: TensorRead<'_>,
    shape: &[usize],
) -> Result<Tensor> {
    let key = read_key(backend, "rng_split", key)?;
    let [n, 2] = shape else {
        return Err(Error::invalid_argument(
            "rng_split",
            "shape",
            format!("the split output is [n, 2], not {shape:?}"),
        ));
    };
    let n = *n;
    let words = match algorithm {
        RngAlgorithm::Philox4x32_10 => split::<Philox4x32_10>(key, n),
        RngAlgorithm::Threefry2x32_20 => split::<Threefry2x32_20>(key, n),
        other => return Err(unsupported_algorithm("rng_split", other)),
    };
    let data: Vec<i32> = words
        .into_iter()
        .flat_map(|[high, low]| [high as i32, low as i32])
        .collect();
    Ok(Tensor::from_typed::<i32>(vec_tensor(&[n, 2], data)?))
}

/// One key derived from `key` and the 32-bit `data` word, as `I32[2]`
/// (tenferro-rs#2714).
///
/// The word is the tensor's bits, as a key word is, so a negative `I32` mixes
/// its two's-complement pattern rather than being refused.
///
/// # Errors
///
/// Returns [`Error::InvalidArgument`] for a key that is not an `I32[2]` value
/// or `data` that is not a one-element `I32` tensor.
pub(crate) fn fold_in_read<B: TensorStructural + ?Sized>(
    backend: &mut B,
    algorithm: RngAlgorithm,
    key: TensorRead<'_>,
    data: TensorRead<'_>,
) -> Result<Tensor> {
    let key = read_key(backend, "rng_fold_in", key)?;
    let data = read_bound(backend, "rng_fold_in", "data", data, DType::I32)?;
    let data = data as i32 as u32;
    let [high, low] = match algorithm {
        RngAlgorithm::Philox4x32_10 => Philox4x32_10::fold_in(key, data),
        RngAlgorithm::Threefry2x32_20 => Threefry2x32_20::fold_in(key, data),
        other => return Err(unsupported_algorithm("rng_fold_in", other)),
    };
    Ok(Tensor::from_typed::<i32>(vec_tensor(
        &[2],
        vec![high as i32, low as i32],
    )?))
}

fn split<R: CounterRng>(key: Key, n: usize) -> Vec<[u32; 2]> {
    let mut keys = vec![[0u32; 2]; n];
    R::split(key, n, &mut keys);
    keys
}

/// Split the algorithm choice once: `fill` is generic over `CounterRng`, so
/// one call per built-in algorithm covers the trait's closed set.
fn with_algorithm(
    algorithm: RngAlgorithm,
    key: Key,
    dtype: DType,
    shape: &[usize],
    transform: Transform,
) -> Result<Tensor> {
    match algorithm {
        RngAlgorithm::Philox4x32_10 => fill::<Philox4x32_10>(key, dtype, shape, transform),
        RngAlgorithm::Threefry2x32_20 => fill::<Threefry2x32_20>(key, dtype, shape, transform),
        other => Err(unsupported_algorithm("rng", other)),
    }
}
