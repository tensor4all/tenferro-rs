//! The elementwise `Map` operation and its host kernels.

use std::mem::MaybeUninit;

use num_complex::{Complex32, Complex64};
use num_traits::Zero;
use strided_kernel::{KernelStorageElement, StridedError, StridedView, StridedViewMut};

use crate::analytic::{xlogy, AnalyticElem, PowElem, RealAnalyticElem};
use crate::host::{
    map_strided, read, with_host_exec, write_contiguous_target, write_target, Buf, OperandSpec,
};
use tenferro_core::{
    engine::Execution,
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Operand, Shapes},
    target::Target,
    tensor::{DType, Element, TensorError, View},
};

/// Comparison direction for [`BinaryOp::Compare`].
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::CompareDir;
/// assert_ne!(CompareDir::Eq, CompareDir::Lt);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareDir {
    /// Equal.
    Eq,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Ge,
}

/// A unary elementwise or analytic operation.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::UnaryOp;
/// assert_ne!(UnaryOp::Exp, UnaryOp::Neg);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Exponential.
    Exp,
    /// Natural logarithm.
    Log,
    /// `exp(x) - 1`.
    Expm1,
    /// `log(1 + x)`.
    Log1p,
    /// Error function (real floating dtypes).
    Erf,
    /// Complementary error function (real floating dtypes).
    Erfc,
    /// Sine.
    Sin,
    /// Cosine.
    Cos,
    /// Hyperbolic tangent.
    Tanh,
    /// Square root.
    Sqrt,
    /// Reciprocal square root.
    Rsqrt,
    /// Logistic sigmoid (real floating dtypes).
    Sigmoid,
    /// SiLU (real floating dtypes).
    Silu,
    /// Softplus (real floating dtypes).
    Softplus,
    /// Exact GELU (real floating dtypes).
    Gelu,
    /// Tanh-approximate GELU (real floating dtypes).
    GeluTanh,
    /// Negation.
    Neg,
    /// Sign.
    Sign,
    /// Complex conjugate.
    Conj,
    /// Absolute value; complex inputs return their modulus.
    Abs,
}

/// A binary elementwise or analytic operation.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::{BinaryOp, CompareDir};
/// assert_eq!(BinaryOp::Compare(CompareDir::Eq), BinaryOp::Compare(CompareDir::Eq));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
    /// Remainder.
    Rem,
    /// Power.
    Pow,
    /// `x * log(y)`, with `xlogy(0, y) = 0` for non-NaN `y`.
    Xlogy,
    /// NaN-propagating maximum.
    Maximum,
    /// NaN-propagating minimum.
    Minimum,
    /// Comparison returning a `bool` tensor.
    Compare(CompareDir),
}

/// A ternary elementwise operation.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::TernaryOp;
/// assert_ne!(TernaryOp::Clamp, TernaryOp::WhereSelect);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TernaryOp {
    /// Clamp to `[lower, upper]`.
    Clamp,
    /// Select `on_true` where the condition is true, otherwise `on_false`.
    WhereSelect,
}

/// A constant-fill operation.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::FillOp;
/// assert_ne!(FillOp::Zeros, FillOp::Ones);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillOp {
    /// Zero (`false` for `Bool`).
    Zeros,
    /// One (`true` for `Bool`).
    Ones,
}

/// The single node carried by [`Map`].
///
/// Stage 2 executes one primitive elementwise node without fusion; stage 4
/// replaces this payload with the shared expression graph and fuses regions.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::{Map, UnaryOp};
/// let map = Map::unary(UnaryOp::Exp);
/// assert!(format!("{map:?}").contains("Exp"));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub enum MapOp {
    /// Unary elementwise or analytic operation.
    Unary(UnaryOp),
    /// Binary elementwise or analytic operation.
    Binary(BinaryOp),
    /// Ternary elementwise operation.
    Ternary(TernaryOp),
    /// Multiply by a real scalar.
    ScaleReal(f64),
    /// Multiply by a complex scalar.
    ScaleComplex(Complex64),
    /// Constant fill.
    Fill(FillOp),
}

/// Elementwise work as one operation, without fusion in stage 2.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::apply;
/// use tenferro_cpu::one_route::serial;
/// use tenferro_core::tensor::Tensor;
/// use tenferro_route_ops::{Map, UnaryOp};
///
/// let x = Tensor::new([2], &[1.0_f64, 2.0])?;
/// let y = apply(&Map::unary(UnaryOp::Neg), &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[-1.0, -2.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Map {
    op: MapOp,
}

impl Map {
    /// A unary operation.
    pub const fn unary(op: UnaryOp) -> Self {
        Self {
            op: MapOp::Unary(op),
        }
    }

    /// A binary operation.
    pub const fn binary(op: BinaryOp) -> Self {
        Self {
            op: MapOp::Binary(op),
        }
    }

    /// A ternary operation.
    pub const fn ternary(op: TernaryOp) -> Self {
        Self {
            op: MapOp::Ternary(op),
        }
    }

    /// A constant fill.
    pub const fn fill(op: FillOp) -> Self {
        Self {
            op: MapOp::Fill(op),
        }
    }

    /// Multiply by a real scalar.
    pub const fn scale_real(factor: f64) -> Self {
        Self {
            op: MapOp::ScaleReal(factor),
        }
    }

    /// Multiply by a complex scalar.
    pub const fn scale_complex(factor: Complex64) -> Self {
        Self {
            op: MapOp::ScaleComplex(factor),
        }
    }

    /// The operation payload.
    pub fn op(&self) -> &MapOp {
        &self.op
    }

    /// Builds the canonical operation registered under an old core-op name.
    ///
    /// Operations with attributes use canonical values: `compare` uses
    /// [`CompareDir::Eq`], `scale_real` uses `1.0`, and `scale_complex` uses
    /// `1 + 0i`. `where_select` and `select` are the same operation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::{Map, UnaryOp};
    /// assert_eq!(Map::named("exp"), Some(Map::unary(UnaryOp::Exp)));
    /// assert_eq!(Map::named("not_an_op"), None);
    /// ```
    pub fn named(name: &str) -> Option<Self> {
        if let Some(op) = crate::analytic::named_unary(name) {
            return Some(Self::unary(op));
        }
        let map = match name {
            "add" => Self::binary(BinaryOp::Add),
            "sub" => Self::binary(BinaryOp::Sub),
            "mul" => Self::binary(BinaryOp::Mul),
            "div" => Self::binary(BinaryOp::Div),
            "rem" => Self::binary(BinaryOp::Rem),
            "pow" => Self::binary(BinaryOp::Pow),
            "xlogy" => Self::binary(BinaryOp::Xlogy),
            "maximum" => Self::binary(BinaryOp::Maximum),
            "minimum" => Self::binary(BinaryOp::Minimum),
            "compare" => Self::binary(BinaryOp::Compare(CompareDir::Eq)),
            "clamp" => Self::ternary(TernaryOp::Clamp),
            "where_select" | "select" => Self::ternary(TernaryOp::WhereSelect),
            "scale_real" => Self::scale_real(1.0),
            "scale_complex" => Self::scale_complex(Complex64::new(1.0, 0.0)),
            "zeros_like" => Self::fill(FillOp::Zeros),
            "ones_like" => Self::fill(FillOp::Ones),
            _ => return None,
        };
        Some(map)
    }

    /// Every old core-op name this crate registers as a `Map`.
    pub const NAMES: &'static [&'static str] = &[
        "exp",
        "log",
        "expm1",
        "log1p",
        "erf",
        "erfc",
        "sin",
        "cos",
        "tanh",
        "sqrt",
        "rsqrt",
        "sigmoid",
        "silu",
        "softplus",
        "gelu",
        "gelu_tanh",
        "neg",
        "sign",
        "conj",
        "abs",
        "add",
        "sub",
        "mul",
        "div",
        "rem",
        "pow",
        "xlogy",
        "maximum",
        "minimum",
        "compare",
        "clamp",
        "where_select",
        "select",
        "scale_real",
        "scale_complex",
        "zeros_like",
        "ones_like",
    ];
}

fn builtin(dtype: DType) -> bool {
    !matches!(dtype, DType::External(_))
}

fn unary_output_dtype(op: UnaryOp, dtype: DType) -> DType {
    match (op, dtype) {
        (UnaryOp::Abs, DType::C32) => DType::F32,
        (UnaryOp::Abs, DType::C64) => DType::F64,
        _ => dtype,
    }
}

fn binary_supports(op: BinaryOp, dtype: DType) -> bool {
    match op {
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => matches!(
            dtype,
            DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::C32 | DType::C64
        ),
        BinaryOp::Rem | BinaryOp::Maximum | BinaryOp::Minimum => {
            matches!(dtype, DType::F32 | DType::F64 | DType::I32 | DType::I64)
        }
        BinaryOp::Pow => matches!(
            dtype,
            DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::C32 | DType::C64
        ),
        BinaryOp::Xlogy => matches!(dtype, DType::F32 | DType::F64),
        BinaryOp::Compare(dir) => {
            builtin(dtype) && !(matches!(dtype, DType::C32 | DType::C64) && dir != CompareDir::Eq)
        }
    }
}

fn binary_dtype(op: BinaryOp, a: &Meta, b: &Meta) -> Result<DType, Error> {
    if !builtin(a.dtype) || !builtin(b.dtype) {
        return Err(Error::Unsupported);
    }
    if a.dtype == b.dtype {
        return binary_supports(op, a.dtype)
            .then_some(a.dtype)
            .ok_or(Error::Unsupported);
    }
    if matches!(
        op,
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
    ) {
        let pair = |real: &Meta, complex: &Meta| {
            real.dims.is_empty()
                && matches!(
                    (real.dtype, complex.dtype),
                    (DType::F32, DType::C32) | (DType::F64, DType::C64)
                )
        };
        if pair(a, b) {
            return Ok(b.dtype);
        }
        if pair(b, a) {
            return Ok(a.dtype);
        }
    }
    Err(Error::Unsupported)
}

fn broadcast_dim(left: Dim, right: Dim) -> Result<Dim, Error> {
    if left == right {
        return Ok(left);
    }
    if left.concrete() == Some(1) {
        return Ok(right);
    }
    if right.concrete() == Some(1) {
        return Ok(left);
    }
    Err(Error::Shape)
}

fn broadcast_dims(shapes: &[&Dims]) -> Result<Dims, Error> {
    let rank = shapes.iter().map(|dims| dims.len()).max().unwrap_or(0);
    if rank <= 8 {
        let mut out = [Dim::new(0); 8];
        for axis in 0..rank {
            let mut dim = Dim::new(1);
            for shape in shapes {
                let shape_dim = if axis < rank - shape.len() {
                    Dim::new(1)
                } else {
                    shape[axis - (rank - shape.len())]
                };
                dim = broadcast_dim(dim, shape_dim)?;
            }
            out[axis] = dim;
        }
        Ok(Dims::from(&out[..rank]))
    } else {
        let mut out = vec![Dim::new(0); rank];
        for axis in 0..rank {
            let mut dim = Dim::new(1);
            for shape in shapes {
                let shape_dim = if axis < rank - shape.len() {
                    Dim::new(1)
                } else {
                    shape[axis - (rank - shape.len())]
                };
                dim = broadcast_dim(dim, shape_dim)?;
            }
            out[axis] = dim;
        }
        Ok(Dims::from(&out[..]))
    }
}

fn validate_scale_real(dtype: DType, factor: f64) -> Result<(), Error> {
    match dtype {
        DType::F32 | DType::F64 | DType::C32 | DType::C64 => Ok(()),
        DType::I32 => {
            if !factor.is_finite() {
                return Err(Error::Unsupported);
            }
            let rounded = factor.round();
            if rounded < i32::MIN as f64 || rounded > i32::MAX as f64 {
                return Err(Error::Unsupported);
            }
            Ok(())
        }
        DType::I64 => {
            if !factor.is_finite() {
                return Err(Error::Unsupported);
            }
            let rounded = factor.round();
            if rounded < i64::MIN as f64 || rounded >= -(i64::MIN as f64) {
                return Err(Error::Unsupported);
            }
            Ok(())
        }
        _ => Err(Error::Unsupported),
    }
}

impl Op for Map {
    fn infer(&self, _cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let arity = match self.op {
            MapOp::Unary(_) | MapOp::ScaleReal(_) | MapOp::ScaleComplex(_) | MapOp::Fill(_) => 1,
            MapOp::Binary(_) => 2,
            MapOp::Ternary(_) => 3,
        };
        if x.len() != arity {
            return Err(Error::Shape);
        }
        match &self.op {
            MapOp::Unary(op) => {
                if !crate::analytic::unary_dtype(*op, x[0].dtype) {
                    return Err(Error::Unsupported);
                }
                y.push(Meta::new(
                    unary_output_dtype(*op, x[0].dtype),
                    x[0].dims.clone(),
                ));
            }
            MapOp::Binary(op) => {
                let dtype = binary_dtype(*op, &x[0], &x[1])?;
                let dims = broadcast_dims(&[&x[0].dims, &x[1].dims])?;
                let out_dtype = if matches!(op, BinaryOp::Compare(_)) {
                    DType::Bool
                } else {
                    dtype
                };
                y.push(Meta::new(out_dtype, dims));
            }
            MapOp::Ternary(op) => match op {
                TernaryOp::Clamp => {
                    if !matches!(x[0].dtype, DType::F32 | DType::F64)
                        || x[1].dtype != x[0].dtype
                        || x[2].dtype != x[0].dtype
                    {
                        return Err(Error::Unsupported);
                    }
                    let dims = broadcast_dims(&[&x[0].dims, &x[1].dims, &x[2].dims])?;
                    y.push(Meta::new(x[0].dtype, dims));
                }
                TernaryOp::WhereSelect => {
                    if x[0].dtype != DType::Bool {
                        return Err(Error::Unsupported);
                    }
                    if x[1].dtype != x[2].dtype || !builtin(x[1].dtype) {
                        return Err(Error::Unsupported);
                    }
                    let dims = broadcast_dims(&[&x[0].dims, &x[1].dims, &x[2].dims])?;
                    y.push(Meta::new(x[1].dtype, dims));
                }
            },
            MapOp::ScaleReal(factor) => {
                validate_scale_real(x[0].dtype, *factor)?;
                y.push(Meta::new(x[0].dtype, x[0].dims.clone()));
            }
            MapOp::ScaleComplex(_) => {
                if !matches!(x[0].dtype, DType::C32 | DType::C64) {
                    return Err(Error::Unsupported);
                }
                y.push(Meta::new(x[0].dtype, x[0].dims.clone()));
            }
            MapOp::Fill(_) => {
                if !builtin(x[0].dtype) {
                    return Err(Error::Unsupported);
                }
                y.push(Meta::new(x[0].dtype, x[0].dims.clone()));
            }
        }
        Ok(())
    }

    #[inline]
    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        self.run_host(&mut e, x, y)
    }
}

impl Map {
    #[inline]
    fn run_host(
        &self,
        e: &mut Execution<'_>,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
    ) -> Result<(), Error> {
        let [target] = y else {
            return Err(Error::Shape);
        };
        match &self.op {
            MapOp::Unary(op) => {
                let [operand] = x else {
                    return Err(Error::Shape);
                };
                let (view, conj) = read(*operand)?;
                run_unary(*op, e, view, conj, target)
            }
            MapOp::Binary(op) => {
                let [a, b] = x else {
                    return Err(Error::Shape);
                };
                let (a, conj_a) = read(*a)?;
                let (b, conj_b) = read(*b)?;
                run_binary(*op, e, a, conj_a, b, conj_b, target)
            }
            MapOp::Ternary(op) => {
                let [a, b, c] = x else {
                    return Err(Error::Shape);
                };
                let (a, conj_a) = read(*a)?;
                let (b, conj_b) = read(*b)?;
                let (c, conj_c) = read(*c)?;
                run_ternary(*op, e, a, conj_a, b, conj_b, c, conj_c, target)
            }
            MapOp::ScaleReal(factor) => {
                let [operand] = x else {
                    return Err(Error::Shape);
                };
                let (view, conj) = read(*operand)?;
                run_scale_real(*factor, e, view, conj, target)
            }
            MapOp::ScaleComplex(factor) => {
                let [operand] = x else {
                    return Err(Error::Shape);
                };
                let (view, conj) = read(*operand)?;
                run_scale_complex(*factor, e, view, conj, target)
            }
            MapOp::Fill(op) => {
                let [operand] = x else {
                    return Err(Error::Shape);
                };
                let (view, _) = read(*operand)?;
                run_fill(*op, view, target)
            }
        }
    }
}

trait ConjElem: Copy + Send + Sync + 'static {
    const IS_COMPLEX: bool;
    fn conj_elem(self) -> Self;
}

macro_rules! conj_real {
    ($($ty:ty),* $(,)?) => {$(
        impl ConjElem for $ty {
            const IS_COMPLEX: bool = false;
            #[inline]
            fn conj_elem(self) -> Self { self }
        }
    )*};
}
conj_real!(f32, f64, i32, i64, bool);
impl ConjElem for Complex32 {
    const IS_COMPLEX: bool = true;
    #[inline]
    fn conj_elem(self) -> Self {
        self.conj()
    }
}
impl ConjElem for Complex64 {
    const IS_COMPLEX: bool = true;
    #[inline]
    fn conj_elem(self) -> Self {
        self.conj()
    }
}

trait BasicElem: Copy + Send + Sync + 'static {
    fn neg(self) -> Self;
    fn sign(self) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn rem(self, rhs: Self) -> Self;
    fn maximum(self, rhs: Self) -> Self;
    fn minimum(self, rhs: Self) -> Self;
}

macro_rules! basic_real {
    ($($ty:ty),* $(,)?) => {$(
        impl BasicElem for $ty {
            #[inline] fn neg(self) -> Self { -self }
            #[inline] fn sign(self) -> Self {
                if self == 0.0 { 0.0 } else { self.signum() }
            }
            #[inline] fn add(self, rhs: Self) -> Self { self + rhs }
            #[inline] fn sub(self, rhs: Self) -> Self { self - rhs }
            #[inline] fn mul(self, rhs: Self) -> Self { self * rhs }
            #[inline] fn div(self, rhs: Self) -> Self { self / rhs }
            #[inline] fn rem(self, rhs: Self) -> Self { self % rhs }
            #[inline] fn maximum(self, rhs: Self) -> Self {
                strided_basic::nan_propagating_maximum(self, rhs)
            }
            #[inline] fn minimum(self, rhs: Self) -> Self {
                strided_basic::nan_propagating_minimum(self, rhs)
            }
        }
    )*};
}
basic_real!(f32, f64);

macro_rules! basic_int {
    ($($ty:ty),* $(,)?) => {$(
        impl BasicElem for $ty {
            #[inline] fn neg(self) -> Self { self.wrapping_neg() }
            #[inline] fn sign(self) -> Self {
                if self == 0 { 0 } else if self > 0 { 1 } else { -1 }
            }
            #[inline] fn add(self, rhs: Self) -> Self { self.wrapping_add(rhs) }
            #[inline] fn sub(self, rhs: Self) -> Self { self.wrapping_sub(rhs) }
            #[inline] fn mul(self, rhs: Self) -> Self { self.wrapping_mul(rhs) }
            #[inline] fn div(self, rhs: Self) -> Self { self.wrapping_div(rhs) }
            #[inline] fn rem(self, rhs: Self) -> Self { self.wrapping_rem(rhs) }
            #[inline] fn maximum(self, rhs: Self) -> Self { self.max(rhs) }
            #[inline] fn minimum(self, rhs: Self) -> Self { self.min(rhs) }
        }
    )*};
}
basic_int!(i32, i64);

macro_rules! complex_basic_impl {
    ($ty:ty, $div:path) => {
        impl BasicElem for $ty {
            fn neg(self) -> Self {
                -self
            }
            fn sign(self) -> Self {
                if self.re == 0.0 && self.im == 0.0 {
                    Self::new(0.0, 0.0)
                } else {
                    let norm = self.norm();
                    Self::new(self.re / norm, self.im / norm)
                }
            }
            fn add(self, rhs: Self) -> Self {
                self + rhs
            }
            fn sub(self, rhs: Self) -> Self {
                self - rhs
            }
            fn mul(self, rhs: Self) -> Self {
                self * rhs
            }
            fn div(self, rhs: Self) -> Self {
                $div(self, rhs)
            }
            fn rem(self, _rhs: Self) -> Self {
                unreachable!("complex remainder is refused at inference")
            }
            fn maximum(self, _rhs: Self) -> Self {
                let _ = self;
                unreachable!("complex maximum is refused at inference")
            }
            fn minimum(self, _rhs: Self) -> Self {
                let _ = self;
                unreachable!("complex minimum is refused at inference")
            }
        }
    };
}
complex_basic_impl!(Complex32, strided_basic::robust_complex_divide_f32);
complex_basic_impl!(Complex64, strided_basic::robust_complex_divide_f64);

trait AbsElem: Copy + Send + Sync + 'static {
    type Out: Copy + Send + Sync + 'static;
    fn abs_elem(self) -> Self::Out;
}
impl AbsElem for f32 {
    type Out = f32;
    fn abs_elem(self) -> f32 {
        self.abs()
    }
}
impl AbsElem for f64 {
    type Out = f64;
    fn abs_elem(self) -> f64 {
        self.abs()
    }
}
impl AbsElem for i32 {
    type Out = i32;
    fn abs_elem(self) -> i32 {
        self.wrapping_abs()
    }
}
impl AbsElem for i64 {
    type Out = i64;
    fn abs_elem(self) -> i64 {
        self.wrapping_abs()
    }
}
impl AbsElem for Complex32 {
    type Out = f32;
    fn abs_elem(self) -> f32 {
        self.norm()
    }
}
impl AbsElem for Complex64 {
    type Out = f64;
    fn abs_elem(self) -> f64 {
        self.norm()
    }
}

trait ScaleRealElem: Copy + Send + Sync + 'static {
    fn factor(value: f64) -> Self;
    fn scale(self, factor: Self) -> Self;
}
impl ScaleRealElem for f32 {
    fn factor(value: f64) -> Self {
        value as f32
    }
    fn scale(self, factor: Self) -> Self {
        self * factor
    }
}
impl ScaleRealElem for f64 {
    fn factor(value: f64) -> Self {
        value
    }
    fn scale(self, factor: Self) -> Self {
        self * factor
    }
}
impl ScaleRealElem for i32 {
    fn factor(value: f64) -> Self {
        value.round() as i32
    }
    fn scale(self, factor: Self) -> Self {
        self.wrapping_mul(factor)
    }
}
impl ScaleRealElem for i64 {
    fn factor(value: f64) -> Self {
        value.round() as i64
    }
    fn scale(self, factor: Self) -> Self {
        self.wrapping_mul(factor)
    }
}
impl ScaleRealElem for Complex32 {
    fn factor(value: f64) -> Self {
        Complex32::new(value as f32, 0.0)
    }
    fn scale(self, factor: Self) -> Self {
        self * factor
    }
}
impl ScaleRealElem for Complex64 {
    fn factor(value: f64) -> Self {
        Complex64::new(value, 0.0)
    }
    fn scale(self, factor: Self) -> Self {
        self * factor
    }
}

trait ScaleComplexElem: Copy + Send + Sync + 'static {
    fn factor(value: Complex64) -> Self;
    fn scale(self, factor: Self) -> Self;
}
impl ScaleComplexElem for Complex32 {
    fn factor(value: Complex64) -> Self {
        Complex32::new(value.re as f32, value.im as f32)
    }
    fn scale(self, factor: Self) -> Self {
        self * factor
    }
}
impl ScaleComplexElem for Complex64 {
    fn factor(value: Complex64) -> Self {
        value
    }
    fn scale(self, factor: Self) -> Self {
        self * factor
    }
}

fn integer_zero_div(op: &'static str) -> Error {
    Error::Tensor(TensorError::View(StridedError::IntegerDivisionByZero {
        op,
    }))
}

/// Element count up to which contiguous equal-extent `Map` calls run a direct
/// slice loop without building strided views or minting a 200-byte `Exec` token.
/// Measured on Ryzen AI 9 HX 470: direct loop beats `strided_kernel` overhead
/// through `n = 1024`, while larger, strided, broadcast, or threaded calls keep
/// `strided_kernel` for runtime SIMD dispatch and multi-threaded execution.
const DIRECT_LIMIT: usize = 1024;

#[inline]
fn is_direct_target(y: &Target<'_>) -> bool {
    let layout = y.layout();
    layout.is_contiguous() && layout.span().len() <= DIRECT_LIMIT
}

#[inline]
fn is_direct_operand(view: View<'_>, y: &Target<'_>) -> bool {
    let vl = view.layout();
    let yl = y.layout();
    vl.is_contiguous() && vl.dims() == yl.dims()
}

#[inline]
fn run_unary_fn<T, O, F>(
    e: &mut Execution<'_>,
    input: View<'_>,
    y: &mut Target<'_>,
    f: F,
) -> Result<(), Error>
where
    T: Element + KernelStorageElement,
    O: Element + KernelStorageElement,
    F: Fn(T) -> O + Send + Sync,
{
    if is_direct_target(y) && is_direct_operand(input, y) {
        let guard = input.map()?;
        let src = guard.host::<T>()?.data();
        return write_contiguous_target::<O>(y, |dst| {
            // INVARIANT: both `input` and `y` are contiguous with equal dims,
            // so their spans have identical element counts.
            debug_assert_eq!(dst.len(), src.len());
            for (slot, &val) in dst.iter_mut().zip(src) {
                slot.write(f(val));
            }
        });
    }
    run_unary_strided(e, input, y, f)
}

#[inline(never)]
fn run_unary_strided<T, O, F>(
    e: &mut Execution<'_>,
    input: View<'_>,
    y: &mut Target<'_>,
    f: F,
) -> Result<(), Error>
where
    T: Element + KernelStorageElement,
    O: Element + KernelStorageElement,
    F: Fn(T) -> O + Send + Sync,
{
    with_host_exec(e, |exec| {
        let out_dims = Buf::from_slice(y.layout().dims());
        let guard = input.map()?;
        let view = guard.host::<T>()?;
        let spec = OperandSpec::from_view(&view, out_dims.as_slice())?;
        let src = spec.strided_view()?;
        write_target::<O>(y, |dest, dims, strides| {
            let mut dst = StridedViewMut::<MaybeUninit<O>>::new(dest, dims, strides, 0)
                .map_err(map_strided)?;
            strided_kernel::map_into(&mut dst, &src, |v| MaybeUninit::new(f(v)), exec)
                .map_err(map_strided)
        })
    })
}

#[inline]
fn run_unary_conj<T, O, F>(
    e: &mut Execution<'_>,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    f: F,
) -> Result<(), Error>
where
    T: Element + KernelStorageElement + ConjElem,
    O: Element + KernelStorageElement,
    F: Fn(T) -> O + Send + Sync,
{
    if T::IS_COMPLEX && conj {
        run_unary_fn::<T, O, _>(e, input, y, move |v| f(v.conj_elem()))
    } else {
        run_unary_fn::<T, O, _>(e, input, y, f)
    }
}

#[inline]
fn run_binary_fn<A, B, O, F>(
    e: &mut Execution<'_>,
    a: View<'_>,
    b: View<'_>,
    y: &mut Target<'_>,
    f: F,
) -> Result<(), Error>
where
    A: Element + KernelStorageElement,
    B: Element + KernelStorageElement,
    O: Element + KernelStorageElement,
    F: Fn(A, B) -> O + Send + Sync,
{
    if is_direct_target(y) && is_direct_operand(a, y) && is_direct_operand(b, y) {
        let ga = a.map()?;
        let gb = b.map()?;
        let sa = ga.host::<A>()?.data();
        let sb = gb.host::<B>()?.data();
        return write_contiguous_target::<O>(y, |dst| {
            // INVARIANT: `a`, `b`, and `y` are contiguous with equal dims, so
            // all three spans have identical element counts.
            debug_assert_eq!(dst.len(), sa.len());
            debug_assert_eq!(dst.len(), sb.len());
            for (slot, (&l, &r)) in dst.iter_mut().zip(sa.iter().zip(sb)) {
                slot.write(f(l, r));
            }
        });
    }
    run_binary_strided(e, a, b, y, f)
}

#[inline(never)]
fn run_binary_strided<A, B, O, F>(
    e: &mut Execution<'_>,
    a: View<'_>,
    b: View<'_>,
    y: &mut Target<'_>,
    f: F,
) -> Result<(), Error>
where
    A: Element + KernelStorageElement,
    B: Element + KernelStorageElement,
    O: Element + KernelStorageElement,
    F: Fn(A, B) -> O + Send + Sync,
{
    with_host_exec(e, |exec| {
        let out_dims = Buf::from_slice(y.layout().dims());
        let ga = a.map()?;
        let gb = b.map()?;
        let va = ga.host::<A>()?;
        let vb = gb.host::<B>()?;
        let sa = OperandSpec::from_view(&va, out_dims.as_slice())?;
        let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
        let sa = sa.strided_view()?;
        let sb = sb.strided_view()?;
        write_target::<O>(y, |dest, dims, strides| {
            let mut dst = StridedViewMut::<MaybeUninit<O>>::new(dest, dims, strides, 0)
                .map_err(map_strided)?;
            strided_kernel::zip_map2_into(
                &mut dst,
                &sa,
                &sb,
                |l, r| MaybeUninit::new(f(l, r)),
                exec,
            )
            .map_err(map_strided)
        })
    })
}

#[inline]
fn run_binary_conj<T, O, F>(
    e: &mut Execution<'_>,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
    f: F,
) -> Result<(), Error>
where
    T: Element + KernelStorageElement + ConjElem,
    O: Element + KernelStorageElement,
    F: Fn(T, T) -> O + Send + Sync,
{
    if T::IS_COMPLEX {
        match (conj_a, conj_b) {
            (false, false) => run_binary_fn::<T, T, O, _>(e, a, b, y, f),
            (true, false) => {
                run_binary_fn::<T, T, O, _>(e, a, b, y, move |l, r| f(l.conj_elem(), r))
            }
            (false, true) => {
                run_binary_fn::<T, T, O, _>(e, a, b, y, move |l, r| f(l, r.conj_elem()))
            }
            (true, true) => {
                run_binary_fn::<T, T, O, _>(e, a, b, y, move |l, r| f(l.conj_elem(), r.conj_elem()))
            }
        }
    } else {
        run_binary_fn::<T, T, O, _>(e, a, b, y, f)
    }
}

#[inline]
fn run_ternary_fn<A, B, C, O, F>(
    e: &mut Execution<'_>,
    a: View<'_>,
    b: View<'_>,
    c: View<'_>,
    y: &mut Target<'_>,
    f: F,
) -> Result<(), Error>
where
    A: Element + KernelStorageElement,
    B: Element + KernelStorageElement,
    C: Element + KernelStorageElement,
    O: Element + KernelStorageElement,
    F: Fn(A, B, C) -> O + Send + Sync,
{
    if is_direct_target(y)
        && is_direct_operand(a, y)
        && is_direct_operand(b, y)
        && is_direct_operand(c, y)
    {
        let ga = a.map()?;
        let gb = b.map()?;
        let gc = c.map()?;
        let sa = ga.host::<A>()?.data();
        let sb = gb.host::<B>()?.data();
        let sc = gc.host::<C>()?.data();
        return write_contiguous_target::<O>(y, |dst| {
            // INVARIANT: `a`, `b`, `c`, and `y` are contiguous with equal dims,
            // so all four spans have identical element counts.
            debug_assert_eq!(dst.len(), sa.len());
            debug_assert_eq!(dst.len(), sb.len());
            debug_assert_eq!(dst.len(), sc.len());
            for (slot, ((&va, &vb), &vc)) in dst.iter_mut().zip(sa.iter().zip(sb).zip(sc)) {
                slot.write(f(va, vb, vc));
            }
        });
    }
    run_ternary_strided(e, a, b, c, y, f)
}

#[inline(never)]
fn run_ternary_strided<A, B, C, O, F>(
    e: &mut Execution<'_>,
    a: View<'_>,
    b: View<'_>,
    c: View<'_>,
    y: &mut Target<'_>,
    f: F,
) -> Result<(), Error>
where
    A: Element + KernelStorageElement,
    B: Element + KernelStorageElement,
    C: Element + KernelStorageElement,
    O: Element + KernelStorageElement,
    F: Fn(A, B, C) -> O + Send + Sync,
{
    with_host_exec(e, |exec| {
        let out_dims = Buf::from_slice(y.layout().dims());
        let ga = a.map()?;
        let gb = b.map()?;
        let gc = c.map()?;
        let va = ga.host::<A>()?;
        let vb = gb.host::<B>()?;
        let vc = gc.host::<C>()?;
        let sa = OperandSpec::from_view(&va, out_dims.as_slice())?;
        let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
        let sc = OperandSpec::from_view(&vc, out_dims.as_slice())?;
        let sa = sa.strided_view()?;
        let sb = sb.strided_view()?;
        let sc = sc.strided_view()?;
        write_target::<O>(y, |dest, dims, strides| {
            let mut dst = StridedViewMut::<MaybeUninit<O>>::new(dest, dims, strides, 0)
                .map_err(map_strided)?;
            strided_kernel::zip_map3_into(
                &mut dst,
                &sa,
                &sb,
                &sc,
                |va, vb, vc| MaybeUninit::new(f(va, vb, vc)),
                exec,
            )
            .map_err(map_strided)
        })
    })
}

#[inline]
fn run_unary(
    op: UnaryOp,
    e: &mut Execution<'_>,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    match op {
        UnaryOp::Abs => run_abs(e, input, conj, y),
        UnaryOp::Neg | UnaryOp::Sign | UnaryOp::Conj => run_basic_unary(op, e, input, conj, y),
        _ => run_analytic_unary(op, e, input, conj, y),
    }
}

#[inline]
fn run_basic_unary(
    op: UnaryOp,
    e: &mut Execution<'_>,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty) => {
            match op {
                UnaryOp::Neg => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as BasicElem>::neg)
                }
                UnaryOp::Sign => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as BasicElem>::sign)
                }
                UnaryOp::Conj => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as ConjElem>::conj_elem)
                }
                _ => unreachable!(),
            }
        };
    }
    match input.dtype() {
        DType::F32 => arm!(f32),
        DType::F64 => arm!(f64),
        DType::I32 => arm!(i32),
        DType::I64 => arm!(i64),
        DType::C32 => arm!(Complex32),
        DType::C64 => arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

#[inline]
fn run_abs(
    e: &mut Execution<'_>,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty, $out:ty) => {
            run_unary_conj::<$ty, $out, _>(e, input, conj, y, <$ty as AbsElem>::abs_elem)
        };
    }
    match (input.dtype(), y.dtype()) {
        (DType::F32, DType::F32) => arm!(f32, f32),
        (DType::F64, DType::F64) => arm!(f64, f64),
        (DType::I32, DType::I32) => arm!(i32, i32),
        (DType::I64, DType::I64) => arm!(i64, i64),
        (DType::C32, DType::F32) => arm!(Complex32, f32),
        (DType::C64, DType::F64) => arm!(Complex64, f64),
        _ => Err(Error::Unsupported),
    }
}

fn run_real_simd_analytic<T, F>(
    e: &mut Execution<'_>,
    op: UnaryOp,
    input: View<'_>,
    y: &mut Target<'_>,
    scalar: F,
) -> Result<(), Error>
where
    T: Element + KernelStorageElement,
    F: Fn(T) -> T + Send + Sync,
{
    if is_direct_target(y) && is_direct_operand(input, y) {
        let guard = input.map()?;
        let src = guard.host::<T>()?.data();
        return write_contiguous_target::<T>(y, |dst| {
            debug_assert_eq!(dst.len(), src.len());
            if !crate::analytic::simd_unary(op, src, dst) {
                for (slot, &val) in dst.iter_mut().zip(src) {
                    slot.write(scalar(val));
                }
            }
        });
    }
    with_host_exec(e, |exec| {
        let out_dims = Buf::from_slice(y.layout().dims());
        let guard = input.map()?;
        let view = guard.host::<T>()?;
        let spec = OperandSpec::from_view(&view, out_dims.as_slice())?;
        let src = spec.strided_view()?;
        write_target::<T>(y, |dest, dims, strides| {
            let mut dst = StridedViewMut::<MaybeUninit<T>>::new(dest, dims, strides, 0)
                .map_err(map_strided)?;
            strided_kernel::map_into_uninit_with_kernel(
                &mut dst,
                &src,
                |src: &[T], dst: &mut [MaybeUninit<T>]| crate::analytic::simd_unary(op, src, dst),
                &scalar,
                exec,
            )
            .map_err(map_strided)
        })
    })
}

fn run_analytic_unary(
    op: UnaryOp,
    e: &mut Execution<'_>,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    macro_rules! real_arm {
        ($ty:ty) => {
            match op {
                UnaryOp::Sqrt => {
                    run_unary_fn::<$ty, $ty, _>(e, input, y, <$ty as AnalyticElem>::sqrt)
                }
                UnaryOp::Rsqrt => {
                    run_unary_fn::<$ty, $ty, _>(e, input, y, <$ty as AnalyticElem>::rsqrt)
                }
                UnaryOp::Exp => {
                    run_real_simd_analytic::<$ty, _>(e, op, input, y, <$ty as AnalyticElem>::exp)
                }
                UnaryOp::Log => {
                    run_real_simd_analytic::<$ty, _>(e, op, input, y, <$ty as AnalyticElem>::log)
                }
                UnaryOp::Expm1 => {
                    run_real_simd_analytic::<$ty, _>(e, op, input, y, <$ty as AnalyticElem>::expm1)
                }
                UnaryOp::Log1p => {
                    run_real_simd_analytic::<$ty, _>(e, op, input, y, <$ty as AnalyticElem>::log1p)
                }
                UnaryOp::Erf => run_real_simd_analytic::<$ty, _>(
                    e,
                    op,
                    input,
                    y,
                    <$ty as RealAnalyticElem>::erf,
                ),
                UnaryOp::Erfc => run_real_simd_analytic::<$ty, _>(
                    e,
                    op,
                    input,
                    y,
                    <$ty as RealAnalyticElem>::erfc,
                ),
                UnaryOp::Sin => {
                    run_real_simd_analytic::<$ty, _>(e, op, input, y, <$ty as AnalyticElem>::sin)
                }
                UnaryOp::Cos => {
                    run_real_simd_analytic::<$ty, _>(e, op, input, y, <$ty as AnalyticElem>::cos)
                }
                UnaryOp::Tanh => {
                    run_real_simd_analytic::<$ty, _>(e, op, input, y, <$ty as AnalyticElem>::tanh)
                }
                UnaryOp::Sigmoid => run_real_simd_analytic::<$ty, _>(
                    e,
                    op,
                    input,
                    y,
                    <$ty as RealAnalyticElem>::sigmoid,
                ),
                UnaryOp::Silu => run_real_simd_analytic::<$ty, _>(
                    e,
                    op,
                    input,
                    y,
                    <$ty as RealAnalyticElem>::silu,
                ),
                UnaryOp::Softplus => run_real_simd_analytic::<$ty, _>(
                    e,
                    op,
                    input,
                    y,
                    <$ty as RealAnalyticElem>::softplus,
                ),
                UnaryOp::Gelu => run_real_simd_analytic::<$ty, _>(
                    e,
                    op,
                    input,
                    y,
                    <$ty as RealAnalyticElem>::gelu,
                ),
                UnaryOp::GeluTanh => run_real_simd_analytic::<$ty, _>(
                    e,
                    op,
                    input,
                    y,
                    <$ty as RealAnalyticElem>::gelu_tanh,
                ),
                _ => Err(Error::Unsupported),
            }
        };
    }
    macro_rules! complex_arm {
        ($ty:ty) => {
            match op {
                UnaryOp::Exp => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::exp)
                }
                UnaryOp::Log => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::log)
                }
                UnaryOp::Expm1 => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::expm1)
                }
                UnaryOp::Log1p => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::log1p)
                }
                UnaryOp::Sin => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::sin)
                }
                UnaryOp::Cos => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::cos)
                }
                UnaryOp::Tanh => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::tanh)
                }
                UnaryOp::Sqrt => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::sqrt)
                }
                UnaryOp::Rsqrt => {
                    run_unary_conj::<$ty, $ty, _>(e, input, conj, y, <$ty as AnalyticElem>::rsqrt)
                }
                _ => Err(Error::Unsupported),
            }
        };
    }
    match input.dtype() {
        DType::F32 => real_arm!(f32),
        DType::F64 => real_arm!(f64),
        DType::C32 => complex_arm!(Complex32),
        DType::C64 => complex_arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn check_integer_divisor_nonzero<T: Element + KernelStorageElement + Zero + PartialEq>(
    op: BinaryOp,
    e: &mut Execution<'_>,
    b: View<'_>,
    y: &Target<'_>,
) -> Result<(), Error> {
    let name = if matches!(op, BinaryOp::Div) {
        "div"
    } else {
        "rem"
    };
    if b.layout().dims().is_empty() || is_direct_operand(b, y) {
        let gb = b.map()?;
        let data = gb.host::<T>()?.data();
        if data.contains(&T::zero()) {
            return Err(integer_zero_div(name));
        }
        return Ok(());
    }
    let has_zero = with_host_exec(e, |exec| {
        let out_dims = Buf::from_slice(y.layout().dims());
        let gb = b.map()?;
        let vb = gb.host::<T>()?;
        let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
        let sb = sb.strided_view()?;
        let scalar_zero = if vb.dims().is_empty() {
            StridedView::<T>::new(vb.data(), vb.dims(), vb.strides(), vb.offset())
                .map_err(map_strided)?
                .get(&[])
                == T::zero()
        } else {
            false
        };
        if scalar_zero {
            return Ok(true);
        }
        strided_kernel::reduce(
            &sb,
            |value: T| value == T::zero(),
            |left, right| left || right,
            false,
            exec,
        )
        .map_err(map_strided)
    })?;
    if has_zero {
        return Err(integer_zero_div(name));
    }
    Ok(())
}

#[inline]
fn run_binary(
    op: BinaryOp,
    e: &mut Execution<'_>,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    if matches!(op, BinaryOp::Pow | BinaryOp::Xlogy) {
        return run_pow_or_xlogy(op, e, a, conj_a, b, conj_b, y);
    }
    if matches!(op, BinaryOp::Compare(_)) {
        return run_compare(op, e, a, conj_a, b, conj_b, y);
    }
    if a.dtype() != b.dtype() {
        return run_promoted_binary(op, e, a, conj_a, b, conj_b, y);
    }
    macro_rules! real_or_int_arm {
        ($ty:ty, $check_zero:expr) => {{
            if $check_zero && matches!(op, BinaryOp::Div | BinaryOp::Rem) {
                check_integer_divisor_nonzero::<$ty>(op, e, b, y)?;
            }
            match op {
                BinaryOp::Add => {
                    run_binary_fn::<$ty, $ty, $ty, _>(e, a, b, y, <$ty as BasicElem>::add)
                }
                BinaryOp::Sub => {
                    run_binary_fn::<$ty, $ty, $ty, _>(e, a, b, y, <$ty as BasicElem>::sub)
                }
                BinaryOp::Mul => {
                    run_binary_fn::<$ty, $ty, $ty, _>(e, a, b, y, <$ty as BasicElem>::mul)
                }
                BinaryOp::Div => {
                    run_binary_fn::<$ty, $ty, $ty, _>(e, a, b, y, <$ty as BasicElem>::div)
                }
                BinaryOp::Rem => {
                    run_binary_fn::<$ty, $ty, $ty, _>(e, a, b, y, <$ty as BasicElem>::rem)
                }
                BinaryOp::Maximum => {
                    run_binary_fn::<$ty, $ty, $ty, _>(e, a, b, y, <$ty as BasicElem>::maximum)
                }
                BinaryOp::Minimum => {
                    run_binary_fn::<$ty, $ty, $ty, _>(e, a, b, y, <$ty as BasicElem>::minimum)
                }
                _ => unreachable!(),
            }
        }};
    }
    macro_rules! complex_arm {
        ($ty:ty) => {
            match op {
                BinaryOp::Add => run_binary_conj::<$ty, $ty, _>(
                    e,
                    a,
                    conj_a,
                    b,
                    conj_b,
                    y,
                    <$ty as BasicElem>::add,
                ),
                BinaryOp::Sub => run_binary_conj::<$ty, $ty, _>(
                    e,
                    a,
                    conj_a,
                    b,
                    conj_b,
                    y,
                    <$ty as BasicElem>::sub,
                ),
                BinaryOp::Mul => run_binary_conj::<$ty, $ty, _>(
                    e,
                    a,
                    conj_a,
                    b,
                    conj_b,
                    y,
                    <$ty as BasicElem>::mul,
                ),
                BinaryOp::Div => run_binary_conj::<$ty, $ty, _>(
                    e,
                    a,
                    conj_a,
                    b,
                    conj_b,
                    y,
                    <$ty as BasicElem>::div,
                ),
                _ => Err(Error::Unsupported),
            }
        };
    }
    match a.dtype() {
        DType::F32 => real_or_int_arm!(f32, false),
        DType::F64 => real_or_int_arm!(f64, false),
        DType::I32 => real_or_int_arm!(i32, true),
        DType::I64 => real_or_int_arm!(i64, true),
        DType::C32 => complex_arm!(Complex32),
        DType::C64 => complex_arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn run_promoted_binary(
    op: BinaryOp,
    e: &mut Execution<'_>,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    let a_complex = matches!(a.dtype(), DType::C32 | DType::C64);
    if a_complex {
        run_promoted_complex(op, false, e, a, conj_a, b, y)
    } else {
        run_promoted_complex(op, true, e, b, conj_b, a, y)
    }
}

/// `complex` is the complex tensor operand; `real` is the rank-0 real scalar.
/// `real_on_left` says whether the scalar appeared as the left operand.
#[allow(clippy::too_many_arguments)]
fn run_promoted_complex(
    op: BinaryOp,
    real_on_left: bool,
    e: &mut Execution<'_>,
    complex: View<'_>,
    conj_complex: bool,
    real: View<'_>,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($real:ty, $complex:ty) => {{
            let scalar = {
                let gr = real.map()?;
                let vr = gr.host::<$real>()?;
                if !vr.dims().is_empty() {
                    return Err(Error::Unsupported);
                }
                let value =
                    StridedView::<$real>::new(vr.data(), vr.dims(), vr.strides(), vr.offset())
                        .map_err(map_strided)?
                        .get(&[]);
                <$complex>::new(value, 0.0)
            };
            match (op, real_on_left) {
                (BinaryOp::Add, true) => {
                    run_unary_conj::<$complex, $complex, _>(e, complex, conj_complex, y, move |c| {
                        <$complex as BasicElem>::add(scalar, c)
                    })
                }
                (BinaryOp::Add, false) => {
                    run_unary_conj::<$complex, $complex, _>(e, complex, conj_complex, y, move |c| {
                        <$complex as BasicElem>::add(c, scalar)
                    })
                }
                (BinaryOp::Sub, true) => {
                    run_unary_conj::<$complex, $complex, _>(e, complex, conj_complex, y, move |c| {
                        <$complex as BasicElem>::sub(scalar, c)
                    })
                }
                (BinaryOp::Sub, false) => {
                    run_unary_conj::<$complex, $complex, _>(e, complex, conj_complex, y, move |c| {
                        <$complex as BasicElem>::sub(c, scalar)
                    })
                }
                (BinaryOp::Mul, true) => {
                    run_unary_conj::<$complex, $complex, _>(e, complex, conj_complex, y, move |c| {
                        <$complex as BasicElem>::mul(scalar, c)
                    })
                }
                (BinaryOp::Mul, false) => {
                    run_unary_conj::<$complex, $complex, _>(e, complex, conj_complex, y, move |c| {
                        <$complex as BasicElem>::mul(c, scalar)
                    })
                }
                (BinaryOp::Div, true) => {
                    run_unary_conj::<$complex, $complex, _>(e, complex, conj_complex, y, move |c| {
                        <$complex as BasicElem>::div(scalar, c)
                    })
                }
                (BinaryOp::Div, false) => {
                    run_unary_conj::<$complex, $complex, _>(e, complex, conj_complex, y, move |c| {
                        <$complex as BasicElem>::div(c, scalar)
                    })
                }
                _ => Err(Error::Unsupported),
            }
        }};
    }
    match (real.dtype(), complex.dtype()) {
        (DType::F32, DType::C32) => arm!(f32, Complex32),
        (DType::F64, DType::C64) => arm!(f64, Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn run_compare(
    op: BinaryOp,
    e: &mut Execution<'_>,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    let BinaryOp::Compare(dir) = op else {
        unreachable!()
    };
    macro_rules! ordered_arm {
        ($ty:ty) => {
            match dir {
                CompareDir::Eq => run_binary_fn::<$ty, $ty, bool, _>(e, a, b, y, |l, r| l == r),
                CompareDir::Lt => run_binary_fn::<$ty, $ty, bool, _>(e, a, b, y, |l, r| l < r),
                CompareDir::Le => run_binary_fn::<$ty, $ty, bool, _>(e, a, b, y, |l, r| l <= r),
                CompareDir::Gt => run_binary_fn::<$ty, $ty, bool, _>(e, a, b, y, |l, r| l > r),
                CompareDir::Ge => run_binary_fn::<$ty, $ty, bool, _>(e, a, b, y, |l, r| l >= r),
            }
        };
    }
    macro_rules! complex_arm {
        ($ty:ty) => {
            match dir {
                CompareDir::Eq => {
                    run_binary_conj::<$ty, bool, _>(e, a, conj_a, b, conj_b, y, |l, r| l == r)
                }
                _ => Err(Error::Unsupported),
            }
        };
    }
    match a.dtype() {
        DType::F32 => ordered_arm!(f32),
        DType::F64 => ordered_arm!(f64),
        DType::I32 => ordered_arm!(i32),
        DType::I64 => ordered_arm!(i64),
        DType::Bool => ordered_arm!(bool),
        DType::C32 => complex_arm!(Complex32),
        DType::C64 => complex_arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn check_integer_exponent_nonnegative<T: Element + KernelStorageElement + PowElem>(
    e: &mut Execution<'_>,
    b: View<'_>,
    y: &Target<'_>,
) -> Result<(), Error> {
    if b.layout().dims().is_empty() || is_direct_operand(b, y) {
        let gb = b.map()?;
        let data = gb.host::<T>()?.data();
        if data.iter().any(|&v| PowElem::is_negative_exponent(v)) {
            return Err(Error::Unsupported);
        }
        return Ok(());
    }
    let has_negative = with_host_exec(e, |exec| {
        let out_dims = Buf::from_slice(y.layout().dims());
        let gb = b.map()?;
        let vb = gb.host::<T>()?;
        let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
        let sb = sb.strided_view()?;
        let scalar_negative = if vb.dims().is_empty() {
            PowElem::is_negative_exponent(
                StridedView::<T>::new(vb.data(), vb.dims(), vb.strides(), vb.offset())
                    .map_err(map_strided)?
                    .get(&[]),
            )
        } else {
            false
        };
        if scalar_negative {
            return Ok(true);
        }
        strided_kernel::reduce(
            &sb,
            |value: T| PowElem::is_negative_exponent(value),
            |left, right| left || right,
            false,
            exec,
        )
        .map_err(map_strided)
    })?;
    if has_negative {
        return Err(Error::Unsupported);
    }
    Ok(())
}

fn run_pow_or_xlogy(
    op: BinaryOp,
    e: &mut Execution<'_>,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    if matches!(op, BinaryOp::Xlogy) {
        return match a.dtype() {
            DType::F32 => run_binary_fn::<f32, f32, f32, _>(e, a, b, y, xlogy),
            DType::F64 => run_binary_fn::<f64, f64, f64, _>(e, a, b, y, xlogy),
            _ => Err(Error::Unsupported),
        };
    }
    macro_rules! pow_arm {
        ($ty:ty, $check_negative:expr) => {{
            if $check_negative {
                check_integer_exponent_nonnegative::<$ty>(e, b, y)?;
            }
            run_binary_conj::<$ty, $ty, _>(e, a, conj_a, b, conj_b, y, PowElem::pow_elem)
        }};
    }
    match a.dtype() {
        DType::F32 => pow_arm!(f32, false),
        DType::F64 => pow_arm!(f64, false),
        DType::I32 => pow_arm!(i32, true),
        DType::I64 => pow_arm!(i64, true),
        DType::C32 => pow_arm!(Complex32, false),
        DType::C64 => pow_arm!(Complex64, false),
        _ => Err(Error::Unsupported),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ternary(
    op: TernaryOp,
    e: &mut Execution<'_>,
    a: View<'_>,
    _conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    c: View<'_>,
    conj_c: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    match op {
        TernaryOp::WhereSelect => {
            if a.dtype() != DType::Bool {
                return Err(Error::Unsupported);
            }
            macro_rules! arm {
                ($ty:ty) => {
                    if <$ty as ConjElem>::IS_COMPLEX {
                        match (conj_b, conj_c) {
                            (false, false) => run_ternary_fn::<bool, $ty, $ty, $ty, _>(
                                e,
                                a,
                                b,
                                c,
                                y,
                                |cond, t, f| if cond { t } else { f },
                            ),
                            (true, false) => run_ternary_fn::<bool, $ty, $ty, $ty, _>(
                                e,
                                a,
                                b,
                                c,
                                y,
                                |cond, t, f| if cond { t.conj_elem() } else { f },
                            ),
                            (false, true) => run_ternary_fn::<bool, $ty, $ty, $ty, _>(
                                e,
                                a,
                                b,
                                c,
                                y,
                                |cond, t, f| if cond { t } else { f.conj_elem() },
                            ),
                            (true, true) => run_ternary_fn::<bool, $ty, $ty, $ty, _>(
                                e,
                                a,
                                b,
                                c,
                                y,
                                |cond, t, f| {
                                    if cond {
                                        t.conj_elem()
                                    } else {
                                        f.conj_elem()
                                    }
                                },
                            ),
                        }
                    } else {
                        run_ternary_fn::<bool, $ty, $ty, $ty, _>(e, a, b, c, y, |cond, t, f| {
                            if cond {
                                t
                            } else {
                                f
                            }
                        })
                    }
                };
            }
            match b.dtype() {
                DType::F32 => arm!(f32),
                DType::F64 => arm!(f64),
                DType::I32 => arm!(i32),
                DType::I64 => arm!(i64),
                DType::Bool => arm!(bool),
                DType::C32 => arm!(Complex32),
                DType::C64 => arm!(Complex64),
                _ => Err(Error::Unsupported),
            }
        }
        TernaryOp::Clamp => {
            macro_rules! arm {
                ($ty:ty) => {
                    run_ternary_fn::<$ty, $ty, $ty, $ty, _>(e, a, b, c, y, |x, lo, hi| {
                        let raised = <$ty as BasicElem>::maximum(lo, x);
                        <$ty as BasicElem>::minimum(hi, raised)
                    })
                };
            }
            match a.dtype() {
                DType::F32 => arm!(f32),
                DType::F64 => arm!(f64),
                _ => Err(Error::Unsupported),
            }
        }
    }
}

fn run_scale_real(
    factor: f64,
    e: &mut Execution<'_>,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty) => {{
            let scalar = <$ty as ScaleRealElem>::factor(factor);
            run_unary_conj::<$ty, $ty, _>(e, input, conj, y, move |value| {
                <$ty as ScaleRealElem>::scale(value, scalar)
            })
        }};
    }
    match input.dtype() {
        DType::F32 => arm!(f32),
        DType::F64 => arm!(f64),
        DType::I32 => arm!(i32),
        DType::I64 => arm!(i64),
        DType::C32 => arm!(Complex32),
        DType::C64 => arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn run_scale_complex(
    factor: Complex64,
    e: &mut Execution<'_>,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty) => {{
            let scalar = <$ty as ScaleComplexElem>::factor(factor);
            run_unary_conj::<$ty, $ty, _>(e, input, conj, y, move |value| {
                <$ty as ScaleComplexElem>::scale(value, scalar)
            })
        }};
    }
    match input.dtype() {
        DType::C32 => arm!(Complex32),
        DType::C64 => arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

const ZERO_C32: Complex32 = Complex32::new(0.0, 0.0);
const ONE_C32: Complex32 = Complex32::new(1.0, 0.0);
const ZERO_C64: Complex64 = Complex64::new(0.0, 0.0);
const ONE_C64: Complex64 = Complex64::new(1.0, 0.0);

fn run_fill(op: FillOp, input: View<'_>, y: &mut Target<'_>) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty, $zero:expr, $one:expr) => {{
            let value = match op {
                FillOp::Zeros => $zero,
                FillOp::Ones => $one,
            };
            if y.is_fresh() {
                y.acquire_fresh::<$ty>()?.fill(value)
            } else {
                y.acquire_mut::<$ty>()?.fill(value);
                Ok(())
            }
        }};
    }
    let _ = input;
    match y.dtype() {
        DType::F32 => arm!(f32, 0.0, 1.0),
        DType::F64 => arm!(f64, 0.0, 1.0),
        DType::I32 => arm!(i32, 0, 1),
        DType::I64 => arm!(i64, 0, 1),
        DType::Bool => arm!(bool, false, true),
        DType::C32 => arm!(Complex32, ZERO_C32, ONE_C32),
        DType::C64 => arm!(Complex64, ZERO_C64, ONE_C64),
        _ => Err(Error::Unsupported),
    }
}
