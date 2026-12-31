//! The elementwise `Map` operation and its host kernels.

use std::mem::MaybeUninit;

use num_complex::{Complex32, Complex64};
use num_traits::Zero;
use strided_kernel::{Exec, StridedError, StridedView, StridedViewMut};

use crate::analytic::{xlogy, AnalyticElem, PowElem};
use crate::host::{map_strided, with_host_exec, write_target, Buf, OperandSpec};
use tenferro_core::{
    engine::EngineTarget,
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Operand, Shapes, Support},
    target::{Target, TargetMeta},
    tensor::{DType, TensorError, View},
};

/// Comparison direction for [`BinaryOp::Compare`].
///
/// # Examples
///
/// ```
/// use tenferro_ops::CompareDir;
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
/// use tenferro_ops::UnaryOp;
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
/// use tenferro_ops::{BinaryOp, CompareDir};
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
/// use tenferro_ops::TernaryOp;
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
/// use tenferro_ops::FillOp;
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
/// use tenferro_ops::{Map, UnaryOp};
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
/// use tenferro_ops::{Map, UnaryOp};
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
    /// use tenferro_ops::{Map, UnaryOp};
    /// assert_eq!(Map::named("exp"), Some(Map::unary(UnaryOp::Exp)));
    /// assert_eq!(Map::named("not_an_op"), None);
    /// ```
    pub fn named(name: &str) -> Option<Self> {
        let map = match name {
            "exp" => Self::unary(UnaryOp::Exp),
            "log" => Self::unary(UnaryOp::Log),
            "expm1" => Self::unary(UnaryOp::Expm1),
            "log1p" => Self::unary(UnaryOp::Log1p),
            "erf" => Self::unary(UnaryOp::Erf),
            "erfc" => Self::unary(UnaryOp::Erfc),
            "sin" => Self::unary(UnaryOp::Sin),
            "cos" => Self::unary(UnaryOp::Cos),
            "tanh" => Self::unary(UnaryOp::Tanh),
            "sqrt" => Self::unary(UnaryOp::Sqrt),
            "rsqrt" => Self::unary(UnaryOp::Rsqrt),
            "sigmoid" => Self::unary(UnaryOp::Sigmoid),
            "silu" => Self::unary(UnaryOp::Silu),
            "softplus" => Self::unary(UnaryOp::Softplus),
            "gelu" => Self::unary(UnaryOp::Gelu),
            "gelu_tanh" => Self::unary(UnaryOp::GeluTanh),
            "neg" => Self::unary(UnaryOp::Neg),
            "sign" => Self::unary(UnaryOp::Sign),
            "conj" => Self::unary(UnaryOp::Conj),
            "abs" => Self::unary(UnaryOp::Abs),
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
        "exp", "log", "expm1", "log1p", "erf", "erfc", "sin", "cos", "tanh", "sqrt",
        "rsqrt", "sigmoid", "silu", "softplus", "gelu", "gelu_tanh", "neg", "sign",
        "conj", "abs", "add", "sub", "mul", "div", "rem", "pow", "xlogy", "maximum",
        "minimum", "compare", "clamp", "where_select", "select", "scale_real",
        "scale_complex", "zeros_like", "ones_like",
    ];
}

fn builtin(dtype: DType) -> bool {
    !matches!(dtype, DType::External(_))
}

fn unary_dtype(op: UnaryOp, dtype: DType) -> bool {
    match op {
        UnaryOp::Exp
        | UnaryOp::Log
        | UnaryOp::Expm1
        | UnaryOp::Log1p
        | UnaryOp::Sin
        | UnaryOp::Cos
        | UnaryOp::Tanh
        | UnaryOp::Sqrt
        | UnaryOp::Rsqrt => matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64),
        UnaryOp::Erf
        | UnaryOp::Erfc
        | UnaryOp::Sigmoid
        | UnaryOp::Silu
        | UnaryOp::Softplus
        | UnaryOp::Gelu
        | UnaryOp::GeluTanh => matches!(dtype, DType::F32 | DType::F64),
        UnaryOp::Neg | UnaryOp::Sign | UnaryOp::Abs => matches!(
            dtype,
            DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::C32 | DType::C64
        ),
        UnaryOp::Conj => matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64),
    }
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
            builtin(dtype)
                && !(matches!(dtype, DType::C32 | DType::C64) && dir != CompareDir::Eq)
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
                if !unary_dtype(*op, x[0].dtype) {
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

    fn support(&self, target: &EngineTarget, _: &[Meta], y: &[TargetMeta<'_>]) -> Support {
        if !target.is_host() {
            return Support::Unsupported;
        }
        if y.iter().all(TargetMeta::is_compact_overwrite) {
            Support::Native
        } else {
            Support::WithTemporary
        }
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        with_host_exec(&mut e, |exec| self.run_host(x, y, exec))
    }
}

fn read<'a>(operand: Operand<'a>) -> Result<(View<'a>, bool), Error> {
    match operand {
        Operand::Read { view, conj } => Ok((view, conj)),
        Operand::InTarget { .. } => Err(Error::Unsupported),
    }
}

impl Map {
    fn run_host(
        &self,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
        exec: Exec<'_>,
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
                run_unary(*op, view, conj, target, exec)
            }
            MapOp::Binary(op) => {
                let [a, b] = x else {
                    return Err(Error::Shape);
                };
                let (a, conj_a) = read(*a)?;
                let (b, conj_b) = read(*b)?;
                run_binary(*op, a, conj_a, b, conj_b, target, exec)
            }
            MapOp::Ternary(op) => {
                let [a, b, c] = x else {
                    return Err(Error::Shape);
                };
                let (a, conj_a) = read(*a)?;
                let (b, conj_b) = read(*b)?;
                let (c, conj_c) = read(*c)?;
                run_ternary(*op, a, conj_a, b, conj_b, c, conj_c, target, exec)
            }
            MapOp::ScaleReal(factor) => {
                let [operand] = x else {
                    return Err(Error::Shape);
                };
                let (view, conj) = read(*operand)?;
                run_scale_real(*factor, view, conj, target, exec)
            }
            MapOp::ScaleComplex(factor) => {
                let [operand] = x else {
                    return Err(Error::Shape);
                };
                let (view, conj) = read(*operand)?;
                run_scale_complex(*factor, view, conj, target, exec)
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
    fn conj_elem(self) -> Self;
}

macro_rules! conj_real {
    ($($ty:ty),* $(,)?) => {$(
        impl ConjElem for $ty {
            #[inline]
            fn conj_elem(self) -> Self { self }
        }
    )*};
}
conj_real!(f32, f64, i32, i64, bool);
impl ConjElem for Complex32 {
    #[inline]
    fn conj_elem(self) -> Self {
        self.conj()
    }
}
impl ConjElem for Complex64 {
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

impl BasicElem for Complex32 {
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
        strided_basic::robust_complex_divide_f32(self, rhs)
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

impl BasicElem for Complex64 {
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
        strided_basic::robust_complex_divide_f64(self, rhs)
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

trait CompareElem: Copy + Send + Sync + 'static {
    fn compare(self, rhs: Self, dir: CompareDir) -> bool;
}
macro_rules! compare_ordered {
    ($($ty:ty),* $(,)?) => {$(
        impl CompareElem for $ty {
            #[inline]
            fn compare(self, rhs: Self, dir: CompareDir) -> bool {
                match dir {
                    CompareDir::Eq => self == rhs,
                    CompareDir::Lt => self < rhs,
                    CompareDir::Le => self <= rhs,
                    CompareDir::Gt => self > rhs,
                    CompareDir::Ge => self >= rhs,
                }
            }
        }
    )*};
}
compare_ordered!(f32, f64, i32, i64, bool);
impl CompareElem for Complex32 {
    fn compare(self, rhs: Self, dir: CompareDir) -> bool {
        match dir {
            CompareDir::Eq => self == rhs,
            _ => unreachable!("complex ordering is refused at inference"),
        }
    }
}
impl CompareElem for Complex64 {
    fn compare(self, rhs: Self, dir: CompareDir) -> bool {
        match dir {
            CompareDir::Eq => self == rhs,
            _ => unreachable!("complex ordering is refused at inference"),
        }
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

fn run_unary(
    op: UnaryOp,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    match op {
        UnaryOp::Abs => run_abs(input, conj, y, exec),
        UnaryOp::Neg | UnaryOp::Sign | UnaryOp::Conj => {
            run_basic_unary(op, input, conj, y, exec)
        }
        _ => run_analytic_unary(op, input, conj, y, exec),
    }
}

fn run_basic_unary(
    op: UnaryOp,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty) => {{
            let out_dims = Buf::from_slice(y.layout().dims());
            let guard = input.map()?;
            let view = guard.host::<$ty>()?;
            let spec = OperandSpec::from_view(&view, out_dims.as_slice())?;
            let src = spec.strided_view()?;
            let f = move |value: $ty| {
                let value = if conj {
                    <$ty as ConjElem>::conj_elem(value)
                } else {
                    value
                };
                match op {
                    UnaryOp::Neg => <$ty as BasicElem>::neg(value),
                    UnaryOp::Sign => <$ty as BasicElem>::sign(value),
                    UnaryOp::Conj => <$ty as ConjElem>::conj_elem(value),
                    _ => unreachable!(),
                }
            };
            write_target::<$ty>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
                    .map_err(map_strided)?;
                strided_kernel::map_into(&mut dst, &src, |v| MaybeUninit::new(f(v)), exec)
                    .map_err(map_strided)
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

fn run_abs(
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty, $out:ty) => {{
            let out_dims = Buf::from_slice(y.layout().dims());
            let guard = input.map()?;
            let view = guard.host::<$ty>()?;
            let spec = OperandSpec::from_view(&view, out_dims.as_slice())?;
            let src = spec.strided_view()?;
            let f = move |value: $ty| {
                let value = if conj {
                    <$ty as ConjElem>::conj_elem(value)
                } else {
                    value
                };
                <$ty as AbsElem>::abs_elem(value)
            };
            write_target::<$out>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<$out>>::new(dest, dims, strides, 0)
                    .map_err(map_strided)?;
                strided_kernel::map_into(&mut dst, &src, |v| MaybeUninit::new(f(v)), exec)
                    .map_err(map_strided)
            })
        }};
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

fn run_analytic_unary(
    op: UnaryOp,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty) => {{
            let out_dims = Buf::from_slice(y.layout().dims());
            let guard = input.map()?;
            let view = guard.host::<$ty>()?;
            let spec = OperandSpec::from_view(&view, out_dims.as_slice())?;
            let src = spec.strided_view()?;
            write_target::<$ty>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
                    .map_err(map_strided)?;
                let scalar = move |value: $ty| {
                    let value = if conj {
                        <$ty as ConjElem>::conj_elem(value)
                    } else {
                        value
                    };
                    <$ty as AnalyticElem>::apply_unary(op, value)
                };
                strided_kernel::map_into_uninit_with_kernel(
                    &mut dst,
                    &src,
                    |src: &[$ty], dst: &mut [MaybeUninit<$ty>]| {
                        if conj {
                            false
                        } else {
                            crate::analytic::simd_unary(op, src, dst)
                        }
                    },
                    scalar,
                    exec,
                )
                .map_err(map_strided)
            })
        }};
    }
    match input.dtype() {
        DType::F32 => arm!(f32),
        DType::F64 => arm!(f64),
        DType::C32 => arm!(Complex32),
        DType::C64 => arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn run_binary(
    op: BinaryOp,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
    mut exec: Exec<'_>,
) -> Result<(), Error> {
    if matches!(op, BinaryOp::Pow | BinaryOp::Xlogy) {
        return run_pow_or_xlogy(op, a, conj_a, b, conj_b, y, exec);
    }
    if matches!(op, BinaryOp::Compare(_)) {
        return run_compare(op, a, conj_a, b, conj_b, y, exec);
    }
    if a.dtype() != b.dtype() {
        return run_promoted_binary(op, a, conj_a, b, conj_b, y, exec);
    }
    let check_zero = matches!(op, BinaryOp::Div | BinaryOp::Rem)
        && matches!(a.dtype(), DType::I32 | DType::I64);
    macro_rules! arm {
        ($ty:ty) => {{
            let out_dims = Buf::from_slice(y.layout().dims());
            let ga = a.map()?;
            let gb = b.map()?;
            let va = ga.host::<$ty>()?;
            let vb = gb.host::<$ty>()?;
            let sa = OperandSpec::from_view(&va, out_dims.as_slice())?;
            let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
            let sa = sa.strided_view()?;
            let sb = sb.strided_view()?;
            if check_zero {
                let scalar_zero = if vb.dims().is_empty() {
                    StridedView::<$ty>::new(vb.data(), vb.dims(), vb.strides(), vb.offset())
                        .map_err(map_strided)?
                        .get(&[])
                        == <$ty as Zero>::zero()
                } else {
                    false
                };
                let has_zero = if scalar_zero {
                    true
                } else {
                    strided_kernel::reduce(
                        &sb,
                        |value: $ty| value == <$ty as Zero>::zero(),
                        |left, right| left || right,
                        false,
                        exec.reborrow(),
                    )
                    .map_err(map_strided)?
                };
                if has_zero {
                    return Err(integer_zero_div(if matches!(op, BinaryOp::Div) {
                        "div"
                    } else {
                        "rem"
                    }));
                }
            }
            let f = move |left: $ty, right: $ty| -> $ty {
                let left = if conj_a {
                    <$ty as ConjElem>::conj_elem(left)
                } else {
                    left
                };
                let right = if conj_b {
                    <$ty as ConjElem>::conj_elem(right)
                } else {
                    right
                };
                match op {
                    BinaryOp::Add => <$ty as BasicElem>::add(left, right),
                    BinaryOp::Sub => <$ty as BasicElem>::sub(left, right),
                    BinaryOp::Mul => <$ty as BasicElem>::mul(left, right),
                    BinaryOp::Div => <$ty as BasicElem>::div(left, right),
                    BinaryOp::Rem => <$ty as BasicElem>::rem(left, right),
                    BinaryOp::Maximum => <$ty as BasicElem>::maximum(left, right),
                    BinaryOp::Minimum => <$ty as BasicElem>::minimum(left, right),
                    _ => unreachable!(),
                }
            };
            write_target::<$ty>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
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
        }};
    }
    match a.dtype() {
        DType::F32 => arm!(f32),
        DType::F64 => arm!(f64),
        DType::I32 => arm!(i32),
        DType::I64 => arm!(i64),
        DType::C32 => arm!(Complex32),
        DType::C64 => arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn run_promoted_binary(
    op: BinaryOp,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let a_complex = matches!(a.dtype(), DType::C32 | DType::C64);
    if a_complex {
        run_promoted_complex(op, false, a, conj_a, b, conj_b, y, exec)
    } else {
        run_promoted_complex(op, true, b, conj_b, a, conj_a, y, exec)
    }
}

/// `complex` is the complex tensor operand; `real` is the rank-0 real scalar.
/// `real_on_left` says whether the scalar appeared as the left operand.
fn run_promoted_complex(
    op: BinaryOp,
    real_on_left: bool,
    complex: View<'_>,
    conj_complex: bool,
    real: View<'_>,
    conj_real: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let out_dims = Buf::from_slice(y.layout().dims());
    macro_rules! arm {
        ($real:ty, $complex:ty) => {{
            let gr = real.map()?;
            let gc = complex.map()?;
            let vr = gr.host::<$real>()?;
            let vc = gc.host::<$complex>()?;
            let sr = OperandSpec::from_view(&vr, out_dims.as_slice())?;
            let sc = OperandSpec::from_view(&vc, out_dims.as_slice())?;
            let sr = sr.strided_view()?;
            let sc = sc.strided_view()?;
            let f = move |real: $real, complex: $complex| -> $complex {
                let real = if conj_real {
                    <$real as ConjElem>::conj_elem(real)
                } else {
                    real
                };
                let real = <$complex>::new(real as _, 0.0);
                let complex = if conj_complex {
                    <$complex as ConjElem>::conj_elem(complex)
                } else {
                    complex
                };
                let (left, right) = if real_on_left {
                    (real, complex)
                } else {
                    (complex, real)
                };
                match op {
                    BinaryOp::Add => <$complex as BasicElem>::add(left, right),
                    BinaryOp::Sub => <$complex as BasicElem>::sub(left, right),
                    BinaryOp::Mul => <$complex as BasicElem>::mul(left, right),
                    BinaryOp::Div => <$complex as BasicElem>::div(left, right),
                    _ => unreachable!(),
                }
            };
            write_target::<$complex>(y, |dest, dims, strides| {
                let mut dst =
                    StridedViewMut::<MaybeUninit<$complex>>::new(dest, dims, strides, 0)
                        .map_err(map_strided)?;
                strided_kernel::zip_map2_into(
                    &mut dst,
                    &sr,
                    &sc,
                    |r, c| MaybeUninit::new(f(r, c)),
                    exec,
                )
                .map_err(map_strided)
            })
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
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let BinaryOp::Compare(dir) = op else {
        unreachable!()
    };
    let out_dims = Buf::from_slice(y.layout().dims());
    macro_rules! arm {
        ($ty:ty) => {{
            let ga = a.map()?;
            let gb = b.map()?;
            let va = ga.host::<$ty>()?;
            let vb = gb.host::<$ty>()?;
            let sa = OperandSpec::from_view(&va, out_dims.as_slice())?;
            let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
            let sa = sa.strided_view()?;
            let sb = sb.strided_view()?;
            let f = move |left: $ty, right: $ty| {
                let left = if conj_a {
                    <$ty as ConjElem>::conj_elem(left)
                } else {
                    left
                };
                let right = if conj_b {
                    <$ty as ConjElem>::conj_elem(right)
                } else {
                    right
                };
                <$ty as CompareElem>::compare(left, right, dir)
            };
            write_target::<bool>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<bool>>::new(dest, dims, strides, 0)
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
        }};
    }
    match a.dtype() {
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

fn run_pow_or_xlogy(
    op: BinaryOp,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    y: &mut Target<'_>,
    mut exec: Exec<'_>,
) -> Result<(), Error> {
    if matches!(op, BinaryOp::Xlogy) {
        macro_rules! xlogy_arm {
            ($ty:ty) => {{
                let out_dims = Buf::from_slice(y.layout().dims());
                let ga = a.map()?;
                let gb = b.map()?;
                let va = ga.host::<$ty>()?;
                let vb = gb.host::<$ty>()?;
                let sa = OperandSpec::from_view(&va, out_dims.as_slice())?;
                let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
                let sa = sa.strided_view()?;
                let sb = sb.strided_view()?;
                let f = move |left: $ty, right: $ty| -> $ty {
                    let left = if conj_a {
                        <$ty as ConjElem>::conj_elem(left)
                    } else {
                        left
                    };
                    let right = if conj_b {
                        <$ty as ConjElem>::conj_elem(right)
                    } else {
                        right
                    };
                    xlogy(left, right)
                };
                write_target::<$ty>(y, |dest, dims, strides| {
                    let mut dst = StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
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
            }};
        }
        return match a.dtype() {
            DType::F32 => xlogy_arm!(f32),
            DType::F64 => xlogy_arm!(f64),
            _ => Err(Error::Unsupported),
        };
    }
    let check_negative = matches!(a.dtype(), DType::I32 | DType::I64);
    macro_rules! pow_arm {
        ($ty:ty) => {{
            let out_dims = Buf::from_slice(y.layout().dims());
            let ga = a.map()?;
            let gb = b.map()?;
            let va = ga.host::<$ty>()?;
            let vb = gb.host::<$ty>()?;
            let sa = OperandSpec::from_view(&va, out_dims.as_slice())?;
            let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
            let sa = sa.strided_view()?;
            let sb = sb.strided_view()?;
            if check_negative
                && strided_kernel::reduce(
                    &sb,
                    |value: $ty| PowElem::is_negative_exponent(value),
                    |left, right| left || right,
                    false,
                    exec.reborrow(),
                )
                .map_err(map_strided)?
            {
                return Err(Error::Unsupported);
            }
            let f = move |left: $ty, right: $ty| -> $ty {
                let left = if conj_a {
                    <$ty as ConjElem>::conj_elem(left)
                } else {
                    left
                };
                let right = if conj_b {
                    <$ty as ConjElem>::conj_elem(right)
                } else {
                    right
                };
                PowElem::pow_elem(left, right)
            };
            write_target::<$ty>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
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
        }};
    }
    match a.dtype() {
        DType::F32 => pow_arm!(f32),
        DType::F64 => pow_arm!(f64),
        DType::I32 => pow_arm!(i32),
        DType::I64 => pow_arm!(i64),
        DType::C32 => pow_arm!(Complex32),
        DType::C64 => pow_arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

fn run_ternary(
    op: TernaryOp,
    a: View<'_>,
    conj_a: bool,
    b: View<'_>,
    conj_b: bool,
    c: View<'_>,
    conj_c: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let out_dims = Buf::from_slice(y.layout().dims());
    match op {
        TernaryOp::WhereSelect => {
            if a.dtype() != DType::Bool {
                return Err(Error::Unsupported);
            }
            let _ = conj_a;
            macro_rules! arm {
                ($ty:ty) => {{
                    let ga = a.map()?;
                    let gb = b.map()?;
                    let gc = c.map()?;
                    let va = ga.host::<bool>()?;
                    let vb = gb.host::<$ty>()?;
                    let vc = gc.host::<$ty>()?;
                    let sa = OperandSpec::from_view(&va, out_dims.as_slice())?;
                    let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
                    let sc = OperandSpec::from_view(&vc, out_dims.as_slice())?;
                    let sa = sa.strided_view()?;
                    let sb = sb.strided_view()?;
                    let sc = sc.strided_view()?;
                    write_target::<$ty>(y, |dest, dims, strides| {
                        let mut dst =
                            StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
                                .map_err(map_strided)?;
                        strided_kernel::zip_map3_into(
                            &mut dst,
                            &sa,
                            &sb,
                            &sc,
                            |cond, t, f| {
                                let t = if conj_b {
                                    <$ty as ConjElem>::conj_elem(t)
                                } else {
                                    t
                                };
                                let f = if conj_c {
                                    <$ty as ConjElem>::conj_elem(f)
                                } else {
                                    f
                                };
                                MaybeUninit::new(if cond { t } else { f })
                            },
                            exec,
                        )
                        .map_err(map_strided)
                    })
                }};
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
                ($ty:ty) => {{
                    let ga = a.map()?;
                    let gb = b.map()?;
                    let gc = c.map()?;
                    let va = ga.host::<$ty>()?;
                    let vb = gb.host::<$ty>()?;
                    let vc = gc.host::<$ty>()?;
                    let sa = OperandSpec::from_view(&va, out_dims.as_slice())?;
                    let sb = OperandSpec::from_view(&vb, out_dims.as_slice())?;
                    let sc = OperandSpec::from_view(&vc, out_dims.as_slice())?;
                    let sa = sa.strided_view()?;
                    let sb = sb.strided_view()?;
                    let sc = sc.strided_view()?;
                    write_target::<$ty>(y, |dest, dims, strides| {
                        let mut dst =
                            StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
                                .map_err(map_strided)?;
                        strided_kernel::zip_map3_into(
                            &mut dst,
                            &sa,
                            &sb,
                            &sc,
                            |x, lo, hi| {
                                let x = if conj_a {
                                    <$ty as ConjElem>::conj_elem(x)
                                } else {
                                    x
                                };
                                let lo = if conj_b {
                                    <$ty as ConjElem>::conj_elem(lo)
                                } else {
                                    lo
                                };
                                let hi = if conj_c {
                                    <$ty as ConjElem>::conj_elem(hi)
                                } else {
                                    hi
                                };
                                let raised = <$ty as BasicElem>::maximum(lo, x);
                                let clamped = <$ty as BasicElem>::minimum(hi, raised);
                                MaybeUninit::new(clamped)
                            },
                            exec,
                        )
                        .map_err(map_strided)
                    })
                }};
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
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty) => {{
            let out_dims = Buf::from_slice(y.layout().dims());
            let guard = input.map()?;
            let view = guard.host::<$ty>()?;
            let spec = OperandSpec::from_view(&view, out_dims.as_slice())?;
            let src = spec.strided_view()?;
            let scalar = <$ty as ScaleRealElem>::factor(factor);
            write_target::<$ty>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
                    .map_err(map_strided)?;
                strided_kernel::map_into(
                    &mut dst,
                    &src,
                    |value| {
                        let value = if conj {
                            <$ty as ConjElem>::conj_elem(value)
                        } else {
                            value
                        };
                        MaybeUninit::new(<$ty as ScaleRealElem>::scale(value, scalar))
                    },
                    exec,
                )
                .map_err(map_strided)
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
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    macro_rules! arm {
        ($ty:ty) => {{
            let out_dims = Buf::from_slice(y.layout().dims());
            let guard = input.map()?;
            let view = guard.host::<$ty>()?;
            let spec = OperandSpec::from_view(&view, out_dims.as_slice())?;
            let src = spec.strided_view()?;
            let scalar = <$ty as ScaleComplexElem>::factor(factor);
            write_target::<$ty>(y, |dest, dims, strides| {
                let mut dst = StridedViewMut::<MaybeUninit<$ty>>::new(dest, dims, strides, 0)
                    .map_err(map_strided)?;
                strided_kernel::map_into(
                    &mut dst,
                    &src,
                    |value| {
                        let value = if conj {
                            <$ty as ConjElem>::conj_elem(value)
                        } else {
                            value
                        };
                        MaybeUninit::new(<$ty as ScaleComplexElem>::scale(value, scalar))
                    },
                    exec,
                )
                .map_err(map_strided)
            })
        }};
    }
    match input.dtype() {
        DType::C32 => arm!(Complex32),
        DType::C64 => arm!(Complex64),
        _ => Err(Error::Unsupported),
    }
}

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
        DType::C32 => arm!(Complex32, Complex32::new(0.0, 0.0), Complex32::new(1.0, 0.0)),
        DType::C64 => arm!(Complex64, Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)),
        _ => Err(Error::Unsupported),
    }
}
