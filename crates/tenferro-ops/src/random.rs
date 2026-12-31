//! Counter-based random operations for the validated route.
//!
//! A sample is a pure function of `(algorithm, key, logical column-major
//! element index)`, computed by the scalar [`cbrng`] crate. The output is
//! compact and freshly allocated, so the result does not depend on the storage
//! layout of the key, the thread count, or how a caller splits the sequence
//! into calls. The five primitive names match the old core random primitives:
//! `rng_split`, `rng_fold_in`, `rng_uniform`, `rng_normal` and `rng_integer`.

use std::mem::MaybeUninit;

use cbrng::{
    integer, normal, normal_complex, uniform, uniform_complex, CounterRng, Philox4x32_10,
    RandomInt, Threefry2x32_20,
};
use num_complex::{Complex32, Complex64};
use strided_kernel::{col_major_strides, Exec, StridedView, StridedViewMut};

use crate::host::{map_strided, with_host_exec, write_target};
use tenferro_core::{
    engine::Execution,
    op::{Call, Dims, Error, Meta, Metas, Op, Operand, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};

pub use cbrng::RngAlgorithm;

fn checked_product(dims: &[usize]) -> Result<usize, Error> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))
        .ok_or(Error::Shape)
}

fn concrete_count(dims: &Dims) -> Result<usize, Error> {
    let mut count = 1usize;
    for dim in dims.iter() {
        let extent = dim.concrete().ok_or(Error::Shape)?;
        count = count.checked_mul(extent).ok_or(Error::Shape)?;
    }
    Ok(count)
}

fn output_meta(dtype: DType, shape: &[usize]) -> Result<Meta, Error> {
    checked_product(shape)?;
    if shape.iter().any(|&dim| isize::try_from(dim).is_err()) {
        return Err(Error::Shape);
    }
    Ok(Meta::new(dtype, Dims::new(shape)))
}

fn check_key(key: &Meta) -> Result<(), Error> {
    if key.dtype != DType::I32 || concrete_count(&key.dims)? != 2 {
        return Err(Error::Shape);
    }
    Ok(())
}

fn check_bound(bound: &Meta, dtype: DType) -> Result<(), Error> {
    if bound.dtype != dtype || concrete_count(&bound.dims)? != 1 {
        return Err(Error::Shape);
    }
    Ok(())
}

fn read_operand(operand: Operand<'_>) -> Result<View<'_>, Error> {
    match operand {
        Operand::Read { view, .. } => Ok(view),
        Operand::InTarget { .. } => Err(Error::Unsupported),
    }
}

fn read_key(view: View<'_>) -> Result<[u32; 2], Error> {
    if view.dtype() != DType::I32 || checked_product(view.layout().dims())? != 2 {
        return Err(Error::Shape);
    }
    let guard = view.map()?;
    let raw = guard.host::<i32>()?;
    let src = StridedView::<i32>::new(raw.data(), raw.dims(), raw.strides(), raw.offset())
        .map_err(map_strided)?;
    let dims = src.dims().to_vec();
    let mut indices = vec![0usize; dims.len()];
    let mut words = [0u32; 2];
    for word in &mut words {
        *word = src.get(&indices) as u32;
        advance(&mut indices, &dims);
    }
    Ok(words)
}

fn read_bound<T: Element>(view: View<'_>) -> Result<T, Error> {
    if view.dtype() != T::TYPE || checked_product(view.layout().dims())? != 1 {
        return Err(Error::Shape);
    }
    let guard = view.map()?;
    let raw = guard.host::<T>()?;
    let src = StridedView::<T>::new(raw.data(), raw.dims(), raw.strides(), raw.offset())
        .map_err(map_strided)?;
    Ok(src.get(&vec![0usize; raw.dims().len()]))
}

fn advance(indices: &mut [usize], dims: &[usize]) {
    for axis in 0..dims.len() {
        indices[axis] += 1;
        if indices[axis] < dims[axis] {
            return;
        }
        indices[axis] = 0;
    }
}

fn write_samples<T: Element>(
    y: &mut Target<'_>,
    mut generate: impl FnMut(u64) -> T,
) -> Result<(), Error> {
    write_target::<T>(y, |dest, dims, strides| {
        let count = checked_product(dims)?;
        let compact = col_major_strides(dims);
        if strides == &compact[..] {
            for (index, slot) in dest.iter_mut().take(count).enumerate() {
                slot.write(generate(index as u64));
            }
            return Ok(());
        }
        let mut view =
            StridedViewMut::<MaybeUninit<T>>::new(dest, dims, strides, 0).map_err(map_strided)?;
        let mut indices = vec![0usize; dims.len()];
        for index in 0..count {
            view.set(&indices, MaybeUninit::new(generate(index as u64)));
            advance(&mut indices, dims);
        }
        Ok(())
    })
}

fn complex32(re: f32, im: f32) -> Complex32 {
    Complex32::new(re, im)
}

fn complex64(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

#[derive(Clone, Copy)]
enum Transform {
    Uniform,
    Normal,
}

fn fill_transform<R: CounterRng>(
    y: &mut Target<'_>,
    dtype: DType,
    key: [u32; 2],
    transform: Transform,
) -> Result<(), Error> {
    match (transform, dtype) {
        (Transform::Uniform, DType::F32) => write_samples(y, |index| uniform::<R, f32>(key, index)),
        (Transform::Uniform, DType::F64) => write_samples(y, |index| uniform::<R, f64>(key, index)),
        (Transform::Uniform, DType::C32) => write_samples(y, |index| {
            let [re, im] = uniform_complex::<R, f32>(key, index);
            complex32(re, im)
        }),
        (Transform::Uniform, DType::C64) => write_samples(y, |index| {
            let [re, im] = uniform_complex::<R, f64>(key, index);
            complex64(re, im)
        }),
        (Transform::Normal, DType::F32) => write_samples(y, |index| normal::<R, f32>(key, index)),
        (Transform::Normal, DType::F64) => write_samples(y, |index| normal::<R, f64>(key, index)),
        (Transform::Normal, DType::C32) => write_samples(y, |index| {
            let [re, im] = normal_complex::<R, f32>(key, index);
            complex32(re, im)
        }),
        (Transform::Normal, DType::C64) => write_samples(y, |index| {
            let [re, im] = normal_complex::<R, f64>(key, index);
            complex64(re, im)
        }),
        _ => Err(Error::Unsupported),
    }
}

fn fill_typed(
    algorithm: RngAlgorithm,
    y: &mut Target<'_>,
    dtype: DType,
    key: [u32; 2],
    transform: Transform,
) -> Result<(), Error> {
    match algorithm {
        RngAlgorithm::Philox4x32_10 => fill_transform::<Philox4x32_10>(y, dtype, key, transform),
        RngAlgorithm::Threefry2x32_20 => {
            fill_transform::<Threefry2x32_20>(y, dtype, key, transform)
        }
        _ => Err(Error::Unsupported),
    }
}

fn fill_integers<R: CounterRng, T: RandomInt + Element>(
    y: &mut Target<'_>,
    key: [u32; 2],
    lo: T,
    hi: T,
) -> Result<(), Error> {
    write_samples(y, |index| integer::<R, T>(key, index, lo, hi))
}

fn fill_integers_for<R: RandomInt + Element>(
    algorithm: RngAlgorithm,
    y: &mut Target<'_>,
    key: [u32; 2],
    lo: R,
    hi: R,
) -> Result<(), Error> {
    match algorithm {
        RngAlgorithm::Philox4x32_10 => fill_integers::<Philox4x32_10, R>(y, key, lo, hi),
        RngAlgorithm::Threefry2x32_20 => fill_integers::<Threefry2x32_20, R>(y, key, lo, hi),
        _ => Err(Error::Unsupported),
    }
}

fn run_split(
    e: &mut Execution<'_>,
    x: &[Operand<'_>],
    y: &mut [Target<'_>],
    algorithm: RngAlgorithm,
    shape: &[usize],
) -> Result<(), Error> {
    let [key] = x else {
        return Err(Error::Shape);
    };
    let [target] = y else {
        return Err(Error::Shape);
    };
    let key = read_key(read_operand(*key)?)?;
    if shape.len() != 2 || shape[1] != 2 {
        return Err(Error::Shape);
    }
    let n = shape[0];
    let mut keys = vec![[0u32; 2]; n];
    match algorithm {
        RngAlgorithm::Philox4x32_10 => Philox4x32_10::split(key, n, &mut keys),
        RngAlgorithm::Threefry2x32_20 => Threefry2x32_20::split(key, n, &mut keys),
        _ => return Err(Error::Unsupported),
    }
    with_host_exec(e, |_exec: Exec<'_>| {
        write_samples::<i32>(target, |index| {
            let pair = keys[(index / 2) as usize];
            if index.is_multiple_of(2) {
                pair[0] as i32
            } else {
                pair[1] as i32
            }
        })
    })
}

fn run_fold_in(
    e: &mut Execution<'_>,
    x: &[Operand<'_>],
    y: &mut [Target<'_>],
    algorithm: RngAlgorithm,
) -> Result<(), Error> {
    let [key, data] = x else {
        return Err(Error::Shape);
    };
    let [target] = y else {
        return Err(Error::Shape);
    };
    let key = read_key(read_operand(*key)?)?;
    let data = read_bound::<i32>(read_operand(*data)?)? as u32;
    let folded = match algorithm {
        RngAlgorithm::Philox4x32_10 => Philox4x32_10::fold_in(key, data),
        RngAlgorithm::Threefry2x32_20 => Threefry2x32_20::fold_in(key, data),
        _ => return Err(Error::Unsupported),
    };
    with_host_exec(e, |_exec: Exec<'_>| {
        write_samples::<i32>(target, |index| {
            if index == 0 {
                folded[0] as i32
            } else {
                folded[1] as i32
            }
        })
    })
}

fn run_samples(
    e: &mut Execution<'_>,
    x: &[Operand<'_>],
    y: &mut [Target<'_>],
    algorithm: RngAlgorithm,
    dtype: DType,
    transform: Transform,
) -> Result<(), Error> {
    let [key] = x else {
        return Err(Error::Shape);
    };
    let [target] = y else {
        return Err(Error::Shape);
    };
    let key = read_key(read_operand(*key)?)?;
    with_host_exec(e, |_exec: Exec<'_>| {
        fill_typed(algorithm, target, dtype, key, transform)
    })
}

fn run_integer(
    e: &mut Execution<'_>,
    x: &[Operand<'_>],
    y: &mut [Target<'_>],
    algorithm: RngAlgorithm,
    dtype: DType,
) -> Result<(), Error> {
    let [key, lo, hi] = x else {
        return Err(Error::Shape);
    };
    let [target] = y else {
        return Err(Error::Shape);
    };
    let key = read_key(read_operand(*key)?)?;
    let lo = read_operand(*lo)?;
    let hi = read_operand(*hi)?;
    match dtype {
        DType::I32 => {
            let lo = read_bound::<i32>(lo)?;
            let hi = read_bound::<i32>(hi)?;
            if hi <= lo {
                return Err(Error::Shape);
            }
            with_host_exec(e, |_exec: Exec<'_>| {
                fill_integers_for(algorithm, target, key, lo, hi)
            })
        }
        DType::I64 => {
            let lo = read_bound::<i64>(lo)?;
            let hi = read_bound::<i64>(hi)?;
            if hi <= lo {
                return Err(Error::Shape);
            }
            with_host_exec(e, |_exec: Exec<'_>| {
                fill_integers_for(algorithm, target, key, lo, hi)
            })
        }
        _ => Err(Error::Unsupported),
    }
}

/// One of the five old core random primitives.
///
/// # Examples
///
/// ```
/// use tenferro_core::tensor::DType;
/// use tenferro_route_ops::{Random, RandomOp, RngAlgorithm};
/// let op = Random::uniform(RngAlgorithm::Philox4x32_10, DType::F64, [2]);
/// assert!(matches!(op.op(), RandomOp::Uniform { .. }));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RandomOp {
    /// Derive `n` child keys as an `I32[n, 2]` tensor.
    Split {
        /// Counter-based algorithm.
        algorithm: RngAlgorithm,
        /// Output shape, which must be `[n, 2]`.
        shape: Vec<usize>,
    },
    /// Mix one 32-bit counter word into a key.
    FoldIn {
        /// Counter-based algorithm.
        algorithm: RngAlgorithm,
    },
    /// Uniform samples on `[0, 1)`.
    Uniform {
        /// Counter-based algorithm.
        algorithm: RngAlgorithm,
        /// Output dtype: `F32`, `F64`, `C32` or `C64`.
        dtype: DType,
        /// Output shape.
        shape: Vec<usize>,
    },
    /// Standard normal samples.
    Normal {
        /// Counter-based algorithm.
        algorithm: RngAlgorithm,
        /// Output dtype: `F32`, `F64`, `C32` or `C64`.
        dtype: DType,
        /// Output shape.
        shape: Vec<usize>,
    },
    /// Uniform integers in `[lo, hi)`.
    Integer {
        /// Counter-based algorithm.
        algorithm: RngAlgorithm,
        /// Output dtype: `I32` or `I64`.
        dtype: DType,
        /// Output shape.
        shape: Vec<usize>,
    },
}

/// Counter-based random work as one operation.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::{Random, RngAlgorithm};
///
/// let key = Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn();
/// let data = Tensor::new([], &[7_i32]).unwrap().into_dyn();
/// let folded = apply(
///     &Random::fold_in(RngAlgorithm::Philox4x32_10),
///     &mut serial(),
///     [&key, &data],
/// )?;
/// assert_eq!(folded.layout().dims(), &[2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Random {
    op: RandomOp,
}

impl Random {
    /// Derives `n` child keys from one key as an `I32[n, 2]` tensor.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::{Random, RngAlgorithm};
    /// assert!(matches!(
    ///     Random::split(RngAlgorithm::Philox4x32_10, [3, 2]).op(),
    ///     tenferro_route_ops::RandomOp::Split { .. }
    /// ));
    /// ```
    pub fn split(algorithm: RngAlgorithm, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            op: RandomOp::Split {
                algorithm,
                shape: shape.into(),
            },
        }
    }

    /// Mixes one 32-bit counter word into a key, producing an `I32[2]` key.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::{Random, RngAlgorithm};
    /// assert!(matches!(
    ///     Random::fold_in(RngAlgorithm::Philox4x32_10).op(),
    ///     tenferro_route_ops::RandomOp::FoldIn { .. }
    /// ));
    /// ```
    pub const fn fold_in(algorithm: RngAlgorithm) -> Self {
        Self {
            op: RandomOp::FoldIn { algorithm },
        }
    }

    /// Uniform samples on `[0, 1)` of an output dtype and shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::DType;
    /// use tenferro_route_ops::{Random, RngAlgorithm};
    /// assert!(matches!(
    ///     Random::uniform(RngAlgorithm::Philox4x32_10, DType::F32, [2]).op(),
    ///     tenferro_route_ops::RandomOp::Uniform { .. }
    /// ));
    /// ```
    pub fn uniform(algorithm: RngAlgorithm, dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            op: RandomOp::Uniform {
                algorithm,
                dtype,
                shape: shape.into(),
            },
        }
    }

    /// Standard normal samples of an output dtype and shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::DType;
    /// use tenferro_route_ops::{Random, RngAlgorithm};
    /// assert!(matches!(
    ///     Random::normal(RngAlgorithm::Philox4x32_10, DType::F64, [2]).op(),
    ///     tenferro_route_ops::RandomOp::Normal { .. }
    /// ));
    /// ```
    pub fn normal(algorithm: RngAlgorithm, dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            op: RandomOp::Normal {
                algorithm,
                dtype,
                shape: shape.into(),
            },
        }
    }

    /// Uniform integers in `[lo, hi)` of an output dtype and shape.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::DType;
    /// use tenferro_route_ops::{Random, RngAlgorithm};
    /// assert!(matches!(
    ///     Random::integer(RngAlgorithm::Philox4x32_10, DType::I32, [2]).op(),
    ///     tenferro_route_ops::RandomOp::Integer { .. }
    /// ));
    /// ```
    pub fn integer(algorithm: RngAlgorithm, dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            op: RandomOp::Integer {
                algorithm,
                dtype,
                shape: shape.into(),
            },
        }
    }

    /// The operation payload.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::{Random, RandomOp, RngAlgorithm};
    /// let op = Random::fold_in(RngAlgorithm::Philox4x32_10);
    /// assert!(matches!(op.op(), RandomOp::FoldIn { .. }));
    /// ```
    pub fn op(&self) -> &RandomOp {
        &self.op
    }
}

impl Op for Random {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        match &self.op {
            RandomOp::Split { shape, .. } => {
                let [key] = x else {
                    return Err(Error::Shape);
                };
                check_key(key)?;
                if shape.len() != 2 || shape[1] != 2 {
                    return Err(Error::Shape);
                }
                y.push(output_meta(DType::I32, shape)?);
            }
            RandomOp::FoldIn { .. } => {
                let [key, data] = x else {
                    return Err(Error::Shape);
                };
                check_key(key)?;
                check_bound(data, DType::I32)?;
                y.push(Meta::new(DType::I32, Dims::new(&[2])));
            }
            RandomOp::Uniform { dtype, shape, .. } | RandomOp::Normal { dtype, shape, .. } => {
                let [key] = x else {
                    return Err(Error::Shape);
                };
                check_key(key)?;
                if !matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64) {
                    return Err(Error::Unsupported);
                }
                y.push(output_meta(*dtype, shape)?);
            }
            RandomOp::Integer { dtype, shape, .. } => {
                let [key, lo, hi] = x else {
                    return Err(Error::Shape);
                };
                check_key(key)?;
                if !matches!(dtype, DType::I32 | DType::I64) {
                    return Err(Error::Unsupported);
                }
                check_bound(lo, *dtype)?;
                check_bound(hi, *dtype)?;
                y.push(output_meta(*dtype, shape)?);
            }
        }
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        match &self.op {
            RandomOp::Split { algorithm, shape } => run_split(&mut e, x, y, *algorithm, shape),
            RandomOp::FoldIn { algorithm } => run_fold_in(&mut e, x, y, *algorithm),
            RandomOp::Uniform {
                algorithm, dtype, ..
            } => run_samples(&mut e, x, y, *algorithm, *dtype, Transform::Uniform),
            RandomOp::Normal {
                algorithm, dtype, ..
            } => run_samples(&mut e, x, y, *algorithm, *dtype, Transform::Normal),
            RandomOp::Integer {
                algorithm, dtype, ..
            } => run_integer(&mut e, x, y, *algorithm, *dtype),
        }
    }
}
