//! Reference arithmetic in `Complex64` for tests of all four dtypes, and one
//! matrix in many layouts.
//!
//! Every test file uses its own part of this module.
#![allow(dead_code)] // INVARIANT: compiled once for each test file.

use num_complex::{Complex32, Complex64};
use tenferro_core::{
    layout::Layout,
    op::{Error, Input},
    tensor::{DType, Element, Tensor},
};
use tenferro_one_route_linalg::LinalgError;

pub type C = Complex64;

pub fn c(re: f64, im: f64) -> C {
    C::new(re, im)
}

/// An element type under test.
pub trait Num: Element {
    const EPS: f64;
    const COMPLEX: bool;
    /// The nearest element; a real type drops the imaginary part.
    fn of(value: C) -> Self;
}

macro_rules! num {
    ($($t:ty, $eps:expr, $complex:expr, |$x:ident| $of:expr;)*) => {$(
        impl Num for $t {
            const EPS: f64 = $eps;
            const COMPLEX: bool = $complex;
            fn of($x: C) -> Self {
                $of
            }
        }
    )*};
}
num! {
    f32, f32::EPSILON as f64, false, |x| x.re as f32;
    f64, f64::EPSILON, false, |x| x.re;
    Complex32, f32::EPSILON as f64, true, |x| Complex32::new(x.re as f32, x.im as f32);
    Complex64, f64::EPSILON, true, |x| x;
}

/// Runs a generic check for every supported dtype.
#[macro_export]
macro_rules! all_dtypes {
    ($check:ident($($argument:expr),*)) => {{
        $check::<f32>($($argument),*);
        $check::<f64>($($argument),*);
        $check::<num_complex::Complex32>($($argument),*);
        $check::<num_complex::Complex64>($($argument),*);
    }};
}

/// All elements in column-major order, of any dtype.
pub fn values(tensor: &Tensor) -> Vec<C> {
    fn read<T: Element>(tensor: &Tensor, wide: impl Fn(T) -> C) -> Vec<C> {
        let guard = tensor.map().unwrap();
        let host = guard.host::<T>().unwrap();
        let (dims, strides) = (host.dims(), host.strides());
        (0..dims.iter().product())
            .map(|mut index: usize| {
                let mut at = host.offset();
                for (&dim, &stride) in dims.iter().zip(strides) {
                    at += (index % dim) as isize * stride;
                    index /= dim;
                }
                wide(host.data()[at as usize])
            })
            .collect()
    }
    match tensor.dtype() {
        DType::F32 => read(tensor, |x: f32| c(x.into(), 0.0)),
        DType::F64 => read(tensor, |x: f64| c(x, 0.0)),
        DType::C32 => read(tensor, |x: Complex32| c(x.re.into(), x.im.into())),
        DType::C64 => read(tensor, |x: Complex64| x),
        DType::I64 => read(tensor, |x: i64| c(x as f64, 0.0)),
        other => panic!("no reader for {other:?}"),
    }
}

/// The bits of all elements, for results that must not differ at all.
pub fn bits(tensor: &Tensor) -> Vec<(u64, u64)> {
    values(tensor)
        .iter()
        .map(|x| (x.re.to_bits(), x.im.to_bits()))
        .collect()
}

pub fn dims(tensor: &Tensor) -> &[usize] {
    tensor.layout().dims()
}

/// One matrix, column-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub m: usize,
    pub n: usize,
    pub v: Vec<C>,
}

impl Mat {
    pub fn from_fn(m: usize, n: usize, f: impl Fn(usize, usize) -> C) -> Self {
        let v = (0..m * n).map(|k| f(k % m, k / m)).collect();
        Self { m, n, v }
    }

    pub fn eye(n: usize) -> Self {
        Self::from_fn(n, n, |i, j| c((i == j) as u8 as f64, 0.0))
    }

    pub fn diag(d: &[C]) -> Self {
        Self::from_fn(
            d.len(),
            d.len(),
            |i, j| if i == j { d[i] } else { c(0.0, 0.0) },
        )
    }

    pub fn at(&self, i: usize, j: usize) -> C {
        self.v[i + j * self.m]
    }

    pub fn t(&self) -> Self {
        Self::from_fn(self.n, self.m, |i, j| self.at(j, i))
    }

    pub fn conj(&self) -> Self {
        Self::from_fn(self.m, self.n, |i, j| self.at(i, j).conj())
    }

    pub fn h(&self) -> Self {
        self.t().conj()
    }

    pub fn columns(&self, columns: std::ops::Range<usize>) -> Self {
        Self::from_fn(self.m, columns.len(), |i, j| self.at(i, columns.start + j))
    }

    /// The product, independent of every kernel under test.
    pub fn dot(&self, other: &Self) -> Self {
        assert_eq!(self.n, other.m);
        // contraction-kernel-ok: reference for tests of the provider's results.
        Self::from_fn(self.m, other.n, |i, j| {
            (0..self.n).map(|k| self.at(i, k) * other.at(k, j)).sum()
        })
    }

    pub fn norm(&self) -> f64 {
        self.v.iter().map(|x| x.norm()).fold(0.0, f64::max)
    }

    /// Largest difference of two elements.
    pub fn distance(&self, other: &Self) -> f64 {
        assert_eq!((self.m, self.n), (other.m, other.n));
        let pairs = self.v.iter().zip(&other.v);
        pairs.map(|(a, b)| (a - b).norm()).fold(0.0, |max, x| {
            // A NaN is a failure, not a small distance.
            if x.is_nan() || x > max {
                x
            } else {
                max
            }
        })
    }

    #[track_caller]
    pub fn near(&self, other: &Self, tolerance: f64) {
        let distance = self.distance(other);
        assert!(distance <= tolerance, "{distance:e} > {tolerance:e}");
    }

    #[track_caller]
    pub fn orthonormal(&self, tolerance: f64) {
        self.h().dot(self).near(&Self::eye(self.n), tolerance);
    }
}

/// The matrices of a batch `[m, n, batch...]`.
pub fn mats(tensor: &Tensor) -> Vec<Mat> {
    let &[m, n, ref batch @ ..] = dims(tensor) else {
        panic!("not a batch of matrices");
    };
    let v = values(tensor);
    (0..batch.iter().product())
        .map(|b: usize| Mat {
            m,
            n,
            v: v[b * m * n..(b + 1) * m * n].to_vec(),
        })
        .collect()
}

/// Reproducible elements in `[-1, 1]`; the imaginary part is zero for a real
/// dtype, so that a test compares with what the tensor holds.
pub fn noise<T: Num>(seed: u64, len: usize) -> Vec<C> {
    let mut state = 0x9E37_79B9_7F4A_7C15 ^ seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // 20 bits, so that every dtype holds the value exactly.
        (state >> 44) as f64 / (1_u64 << 19) as f64 - 1.0
    };
    (0..len)
        .map(|_| {
            let (re, im) = (next(), next());
            c(re, if T::COMPLEX { im } else { 0.0 })
        })
        .collect()
}

pub fn random<T: Num>(seed: u64, m: usize, n: usize) -> Mat {
    let v = noise::<T>(seed, m * n);
    Mat { m, n, v }
}

/// A compact tensor in storage of its own, which an output may take over.
pub fn tensor<T: Num>(dims: &[usize], values: &[C]) -> Tensor {
    let values: Vec<T> = values.iter().map(|&x| T::of(x)).collect();
    match *dims {
        [] => Tensor::new([], &values).unwrap().into_dyn(),
        [m] => Tensor::new([m], &values).unwrap().into_dyn(),
        [m, n] => Tensor::new([m, n], &values).unwrap().into_dyn(),
        [m, n, batch] => Tensor::new([m, n, batch], &values).unwrap().into_dyn(),
        _ => panic!("no test has this rank"),
    }
}

pub fn single<T: Num>(a: &Mat) -> Tensor {
    tensor::<T>(&[a.m, a.n], &a.v)
}

/// `[m, n, batch]` from its matrices.
pub fn stacked<T: Num>(items: &[Mat]) -> Tensor {
    let values: Vec<C> = items.iter().flat_map(|a| a.v.iter().copied()).collect();
    tensor::<T>(&[items[0].m, items[0].n, items.len()], &values)
}

/// A tensor with the given layout. NaN is where the layout has no element.
pub fn strided<T: Num>(layout: Layout, values: &[C]) -> Tensor {
    let mut data = vec![T::of(c(f64::NAN, f64::NAN)); layout.span().end];
    for (index, &value) in values.iter().enumerate() {
        let (mut index, mut at) = (index, layout.offset());
        for (&dim, &stride) in layout.dims().iter().zip(layout.strides()) {
            at += (index % dim) as isize * stride;
            index /= dim;
        }
        data[at as usize] = T::of(value);
    }
    Tensor::from_host_buffer(layout, hostbuf::Buffer::from(data))
        .ok()
        .unwrap()
        .into_dyn()
}

/// The layouts that a view of a batch of matrices may have, by name.
pub fn layouts(dims: &[usize]) -> Vec<(&'static str, Layout)> {
    let compact = Layout::compact(dims).unwrap();
    let mut row_major = compact.strides().to_vec();
    row_major[0] = dims[1] as isize;
    row_major[1] = 1;
    let gap = (dims[0] + 2) as isize;
    let mut padded = vec![1];
    for &dim in &dims[1..] {
        let last: isize = *padded.last().unwrap();
        padded.push(if padded.len() == 1 {
            gap
        } else {
            last * dim as isize
        });
    }
    // The stride of the axis after the columns covers all of them.
    for (axis, stride) in padded.iter_mut().enumerate().skip(1) {
        *stride = gap * dims[1..axis].iter().product::<usize>() as isize;
    }
    let reversed: Vec<isize> = compact.strides().iter().map(|s| -s).collect();
    let start = dims.iter().product::<usize>().saturating_sub(1) as isize;
    let new = |strides: &[isize], offset| Layout::new(dims, strides, offset).unwrap();
    vec![
        ("compact", new(compact.strides(), 0)),
        ("offset", new(compact.strides(), 5)),
        ("row-major", new(&row_major, 0)),
        ("padded", new(&padded, 3)),
        ("reversed", new(&reversed, start)),
    ]
}

/// The same values in every layout, and stored conjugated with the flag set.
pub fn views<T: Num>(dims: &[usize], values: &[C]) -> Vec<(&'static str, Tensor, bool)> {
    let mut views: Vec<_> = layouts(dims)
        .into_iter()
        .map(|(name, layout)| (name, strided::<T>(layout, values), false))
        .collect();
    views[0].1 = tensor::<T>(dims, values);
    let conjugated: Vec<C> = values.iter().map(|x| x.conj()).collect();
    views.push(("conjugated", tensor::<T>(dims, &conjugated), true));
    views
}

pub fn input(tensor: &Tensor, conj: bool) -> Input<'_> {
    let input = Input::from(tensor);
    if conj {
        input.conj()
    } else {
        input
    }
}

/// The failure of a factorisation or a solve.
#[track_caller]
pub fn linalg_error<R>(result: Result<R, Error>) -> LinalgError {
    match result {
        Err(Error::Kernel(error)) => *error.downcast::<LinalgError>().unwrap(),
        Err(other) => panic!("not a numerical failure: {other:?}"),
        Ok(_) => panic!("no failure"),
    }
}
