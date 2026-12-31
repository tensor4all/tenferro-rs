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
        let mut view = StridedViewMut::<MaybeUninit<T>>::new(dest, dims, strides, 0)
            .map_err(map_strided)?;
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
        (Transform::Uniform, DType::F32) => {
            write_samples(y, |index| uniform::<R, f32>(key, index))
        }
        (Transform::Uniform, DType::F64) => {
            write_samples(y, |index| uniform::<R, f64>(key, index))
        }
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

/// Derives `n` child keys from one key as an `I32[n, 2]` tensor.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::{RngAlgorithm, RngSplit};
///
/// let key = Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn();
/// let keys = apply(
///     &RngSplit::new(RngAlgorithm::Philox4x32_10, [2, 2]),
///     &mut serial(),
///     [&key],
/// )?;
/// assert_eq!(keys.layout().dims(), &[2, 2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RngSplit {
    /// Counter-based algorithm.
    pub algorithm: RngAlgorithm,
    /// Output shape, which must be `[n, 2]`.
    pub shape: Vec<usize>,
}

impl RngSplit {
    /// Splits a key into `shape[0]` child keys.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::{RngAlgorithm, RngSplit};
    /// assert_eq!(RngSplit::new(RngAlgorithm::Philox4x32_10, [3, 2]).shape, vec![3, 2]);
    /// ```
    pub fn new(algorithm: RngAlgorithm, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            algorithm,
            shape: shape.into(),
        }
    }
}

impl Op for RngSplit {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [key] = x else {
            return Err(Error::Shape);
        };
        check_key(key)?;
        if self.shape.len() != 2 || self.shape[1] != 2 {
            return Err(Error::Shape);
        }
        y.push(output_meta(DType::I32, &self.shape)?);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [key] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let key = read_key(read_operand(*key)?)?;
        if self.shape.len() != 2 || self.shape[1] != 2 {
            return Err(Error::Shape);
        }
        let n = self.shape[0];
        let mut keys = vec![[0u32; 2]; n];
        match self.algorithm {
            RngAlgorithm::Philox4x32_10 => Philox4x32_10::split(key, n, &mut keys),
            RngAlgorithm::Threefry2x32_20 => Threefry2x32_20::split(key, n, &mut keys),
            _ => return Err(Error::Unsupported),
        }
        with_host_exec(&mut e, |_exec: Exec<'_>| {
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
}

/// Mixes one 32-bit counter word into a key, producing an `I32[2]` key.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::{RngAlgorithm, RngFoldIn};
///
/// let key = Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn();
/// let data = Tensor::new([], &[7_i32]).unwrap().into_dyn();
/// let folded = apply(
///     &RngFoldIn::new(RngAlgorithm::Philox4x32_10),
///     &mut serial(),
///     [&key, &data],
/// )?;
/// assert_eq!(folded.layout().dims(), &[2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RngFoldIn {
    /// Counter-based algorithm.
    pub algorithm: RngAlgorithm,
}

impl RngFoldIn {
    /// A fold-in with the given algorithm.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::{RngAlgorithm, RngFoldIn};
    /// assert_eq!(RngFoldIn::new(RngAlgorithm::Philox4x32_10).algorithm, RngAlgorithm::Philox4x32_10);
    /// ```
    pub const fn new(algorithm: RngAlgorithm) -> Self {
        Self { algorithm }
    }
}

impl Op for RngFoldIn {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [key, data] = x else {
            return Err(Error::Shape);
        };
        check_key(key)?;
        check_bound(data, DType::I32)?;
        y.push(Meta::new(DType::I32, Dims::new(&[2])));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [key, data] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let key = read_key(read_operand(*key)?)?;
        let data = read_bound::<i32>(read_operand(*data)?)? as u32;
        let folded = match self.algorithm {
            RngAlgorithm::Philox4x32_10 => Philox4x32_10::fold_in(key, data),
            RngAlgorithm::Threefry2x32_20 => Threefry2x32_20::fold_in(key, data),
            _ => return Err(Error::Unsupported),
        };
        with_host_exec(&mut e, |_exec: Exec<'_>| {
            write_samples::<i32>(target, |index| {
                if index == 0 {
                    folded[0] as i32
                } else {
                    folded[1] as i32
                }
            })
        })
    }
}

/// Uniform samples on `[0, 1)` of an output dtype and shape.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::{DType, Tensor}};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::{RngAlgorithm, RngUniform};
///
/// let key = Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn();
/// let samples = apply(
///     &RngUniform::new(RngAlgorithm::Philox4x32_10, DType::F64, [4]),
///     &mut serial(),
///     [&key],
/// )?;
/// assert_eq!(samples.dtype(), DType::F64);
/// assert_eq!(samples.layout().dims(), &[4]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RngUniform {
    /// Counter-based algorithm.
    pub algorithm: RngAlgorithm,
    /// Output dtype: `F32`, `F64`, `C32` or `C64`.
    pub dtype: DType,
    /// Output shape.
    pub shape: Vec<usize>,
}

impl RngUniform {
    /// A uniform sample op.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::DType;
    /// use tenferro_route_ops::{RngAlgorithm, RngUniform};
    /// assert_eq!(RngUniform::new(RngAlgorithm::Philox4x32_10, DType::F32, [2]).shape, vec![2]);
    /// ```
    pub fn new(algorithm: RngAlgorithm, dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            algorithm,
            dtype,
            shape: shape.into(),
        }
    }
}

impl Op for RngUniform {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [key] = x else {
            return Err(Error::Shape);
        };
        check_key(key)?;
        if !matches!(
            self.dtype,
            DType::F32 | DType::F64 | DType::C32 | DType::C64
        ) {
            return Err(Error::Unsupported);
        }
        y.push(output_meta(self.dtype, &self.shape)?);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [key] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let key = read_key(read_operand(*key)?)?;
        with_host_exec(&mut e, |_exec: Exec<'_>| {
            fill_typed(self.algorithm, target, self.dtype, key, Transform::Uniform)
        })
    }
}

/// Standard normal samples of an output dtype and shape.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::{DType, Tensor}};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::{RngAlgorithm, RngNormal};
///
/// let key = Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn();
/// let samples = apply(
///     &RngNormal::new(RngAlgorithm::Philox4x32_10, DType::F32, [3]),
///     &mut serial(),
///     [&key],
/// )?;
/// assert_eq!(samples.dtype(), DType::F32);
/// assert_eq!(samples.layout().dims(), &[3]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RngNormal {
    /// Counter-based algorithm.
    pub algorithm: RngAlgorithm,
    /// Output dtype: `F32`, `F64`, `C32` or `C64`.
    pub dtype: DType,
    /// Output shape.
    pub shape: Vec<usize>,
}

impl RngNormal {
    /// A normal sample op.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::DType;
    /// use tenferro_route_ops::{RngAlgorithm, RngNormal};
    /// assert_eq!(RngNormal::new(RngAlgorithm::Philox4x32_10, DType::F64, [2]).shape, vec![2]);
    /// ```
    pub fn new(algorithm: RngAlgorithm, dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            algorithm,
            dtype,
            shape: shape.into(),
        }
    }
}

impl Op for RngNormal {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [key] = x else {
            return Err(Error::Shape);
        };
        check_key(key)?;
        if !matches!(
            self.dtype,
            DType::F32 | DType::F64 | DType::C32 | DType::C64
        ) {
            return Err(Error::Unsupported);
        }
        y.push(output_meta(self.dtype, &self.shape)?);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [key] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let key = read_key(read_operand(*key)?)?;
        with_host_exec(&mut e, |_exec: Exec<'_>| {
            fill_typed(self.algorithm, target, self.dtype, key, Transform::Normal)
        })
    }
}

/// Uniform integers in `[lo, hi)` of an output dtype and shape.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::{DType, Tensor}};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::{RngAlgorithm, RngInteger};
///
/// let key = Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn();
/// let lo = Tensor::new([], &[-5_i32]).unwrap().into_dyn();
/// let hi = Tensor::new([], &[7_i32]).unwrap().into_dyn();
/// let samples = apply(
///     &RngInteger::new(RngAlgorithm::Philox4x32_10, DType::I32, [4]),
///     &mut serial(),
///     [&key, &lo, &hi],
/// )?;
/// assert_eq!(samples.dtype(), DType::I32);
/// assert_eq!(samples.layout().dims(), &[4]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RngInteger {
    /// Counter-based algorithm.
    pub algorithm: RngAlgorithm,
    /// Output dtype: `I32` or `I64`.
    pub dtype: DType,
    /// Output shape.
    pub shape: Vec<usize>,
}

impl RngInteger {
    /// An integer sample op.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::tensor::DType;
    /// use tenferro_route_ops::{RngAlgorithm, RngInteger};
    /// assert_eq!(RngInteger::new(RngAlgorithm::Philox4x32_10, DType::I32, [2]).shape, vec![2]);
    /// ```
    pub fn new(algorithm: RngAlgorithm, dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            algorithm,
            dtype,
            shape: shape.into(),
        }
    }
}

impl Op for RngInteger {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [key, lo, hi] = x else {
            return Err(Error::Shape);
        };
        check_key(key)?;
        if !matches!(self.dtype, DType::I32 | DType::I64) {
            return Err(Error::Unsupported);
        }
        check_bound(lo, self.dtype)?;
        check_bound(hi, self.dtype)?;
        y.push(output_meta(self.dtype, &self.shape)?);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [key, lo, hi] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let key = read_key(read_operand(*key)?)?;
        let lo = read_operand(*lo)?;
        let hi = read_operand(*hi)?;
        match self.dtype {
            DType::I32 => {
                let lo = read_bound::<i32>(lo)?;
                let hi = read_bound::<i32>(hi)?;
                if hi <= lo {
                    return Err(Error::Shape);
                }
                with_host_exec(&mut e, |_exec: Exec<'_>| {
                    fill_integers_for(self.algorithm, target, key, lo, hi)
                })
            }
            DType::I64 => {
                let lo = read_bound::<i64>(lo)?;
                let hi = read_bound::<i64>(hi)?;
                if hi <= lo {
                    return Err(Error::Shape);
                }
                with_host_exec(&mut e, |_exec: Exec<'_>| {
                    fill_integers_for(self.algorithm, target, key, lo, hi)
                })
            }
            _ => Err(Error::Unsupported),
        }
    }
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
