//! Scalar definitions and SIMD slice kernels for the analytic and activation
//! operations.

use std::any::TypeId;
use std::mem::MaybeUninit;

use num_complex::{Complex32, Complex64};

use tenferro_core::{op::Error, tensor::DType};

use crate::map::UnaryOp;

/// Scalar analytic and activation formulas for one element type.
///
/// Each operation is its own method so `Map` resolves the `UnaryOp` enum once
/// per call instead of matching per element inside the traversal closure.
pub(crate) trait AnalyticElem: Copy + Send + Sync + 'static {
    fn exp(self) -> Self;
    fn log(self) -> Self;
    fn expm1(self) -> Self;
    fn log1p(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tanh(self) -> Self;
    fn sqrt(self) -> Self;
    fn rsqrt(self) -> Self;
}

/// Real-only analytic and activation formulas for `f32` and `f64`.
pub(crate) trait RealAnalyticElem: AnalyticElem {
    fn erf(self) -> Self;
    fn erfc(self) -> Self;
    fn sigmoid(self) -> Self;
    fn silu(self) -> Self;
    fn softplus(self) -> Self;
    fn gelu(self) -> Self;
    fn gelu_tanh(self) -> Self;
}

macro_rules! real_analytic_impl {
    ($ty:ty, $erf:path, $erfc:path, $sqrt2:expr, $pi:expr) => {
        impl AnalyticElem for $ty {
            #[inline]
            fn exp(self) -> Self {
                self.exp()
            }
            #[inline]
            fn log(self) -> Self {
                self.ln()
            }
            #[inline]
            fn expm1(self) -> Self {
                self.exp_m1()
            }
            #[inline]
            fn log1p(self) -> Self {
                self.ln_1p()
            }
            #[inline]
            fn sin(self) -> Self {
                self.sin()
            }
            #[inline]
            fn cos(self) -> Self {
                self.cos()
            }
            #[inline]
            fn tanh(self) -> Self {
                self.tanh()
            }
            #[inline]
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            #[inline]
            fn rsqrt(self) -> Self {
                1.0 / self.sqrt()
            }
        }

        impl RealAnalyticElem for $ty {
            #[inline]
            fn erf(self) -> Self {
                $erf(self)
            }
            #[inline]
            fn erfc(self) -> Self {
                $erfc(self)
            }
            #[inline]
            fn sigmoid(self) -> Self {
                1.0 / (1.0 + (-self).exp())
            }
            #[inline]
            fn silu(self) -> Self {
                self / (1.0 + (-self).exp())
            }
            #[inline]
            fn softplus(self) -> Self {
                self.max(0.0) + (-self.abs()).exp().ln_1p()
            }
            #[inline]
            fn gelu(self) -> Self {
                0.5 * self * (1.0 + $erf(self * $sqrt2))
            }
            #[inline]
            fn gelu_tanh(self) -> Self {
                let inner = $pi * (self + 0.044_715 * self * self * self);
                0.5 * self * (1.0 + inner.tanh())
            }
        }
    };
}

real_analytic_impl!(
    f64,
    libm::erf,
    libm::erfc,
    std::f64::consts::FRAC_1_SQRT_2,
    (2.0_f64 / std::f64::consts::PI).sqrt()
);
real_analytic_impl!(
    f32,
    libm::erff,
    libm::erfcf,
    std::f32::consts::FRAC_1_SQRT_2,
    (2.0_f32 / std::f32::consts::PI).sqrt()
);

macro_rules! complex_analytic_impl {
    ($ty:ty, $one:expr) => {
        impl AnalyticElem for $ty {
            #[inline]
            fn exp(self) -> Self {
                self.exp()
            }
            #[inline]
            fn log(self) -> Self {
                self.ln()
            }
            #[inline]
            fn expm1(self) -> Self {
                let (x, y) = (self.re, self.im);
                let exp_x_m1 = x.exp_m1();
                let sin_half_y = (0.5 * y).sin();
                Self::new(
                    exp_x_m1 * y.cos() - 2.0 * sin_half_y * sin_half_y,
                    (exp_x_m1 + 1.0) * y.sin(),
                )
            }
            #[inline]
            fn log1p(self) -> Self {
                let (x, y) = (self.re, self.im);
                let w_re = 1.0 + x;
                let abs_w = w_re.hypot(y);
                let re = if abs_w < 1.5 {
                    ((x * (x + 2.0) + y * y) / (abs_w + 1.0)).ln_1p()
                } else {
                    abs_w.ln()
                };
                Self::new(re, y.atan2(w_re))
            }
            #[inline]
            fn sin(self) -> Self {
                self.sin()
            }
            #[inline]
            fn cos(self) -> Self {
                self.cos()
            }
            #[inline]
            fn tanh(self) -> Self {
                self.tanh()
            }
            #[inline]
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            #[inline]
            fn rsqrt(self) -> Self {
                $one / self.sqrt()
            }
        }
    };
}

complex_analytic_impl!(Complex64, Complex64::new(1.0, 0.0));
complex_analytic_impl!(Complex32, Complex32::new(1.0, 0.0));

/// `xlogy(x, y)` for the real floating types.
#[inline]
pub(crate) fn xlogy<T: Xlogy>(x: T, y: T) -> T {
    x.xlogy(y)
}

pub(crate) trait Xlogy: Copy {
    fn xlogy(self, y: Self) -> Self;
}

macro_rules! xlogy_impl {
    ($($ty:ty),* $(,)?) => {$(
        impl Xlogy for $ty {
            #[inline]
            fn xlogy(self, y: Self) -> Self {
                if self != 0.0 || y.is_nan() {
                    self * y.ln()
                } else {
                    0.0
                }
            }
        }
    )*};
}
xlogy_impl!(f64, f32);

/// `pow` for the supported scalar types.
pub(crate) trait PowElem: Copy {
    fn pow_elem(self, exponent: Self) -> Self;
    fn is_negative_exponent(self) -> bool {
        false
    }
}

impl PowElem for f64 {
    #[inline]
    fn pow_elem(self, exponent: Self) -> Self {
        self.powf(exponent)
    }
}

impl PowElem for f32 {
    #[inline]
    fn pow_elem(self, exponent: Self) -> Self {
        self.powf(exponent)
    }
}

impl PowElem for Complex64 {
    #[inline]
    fn pow_elem(self, exponent: Self) -> Self {
        self.powc(exponent)
    }
}

impl PowElem for Complex32 {
    #[inline]
    fn pow_elem(self, exponent: Self) -> Self {
        self.powc(exponent)
    }
}

macro_rules! integer_pow {
    ($($ty:ty),* $(,)?) => {$(
        impl PowElem for $ty {
            #[inline]
            fn pow_elem(self, exponent: Self) -> Self {
                // Split the nonnegative 64-bit exponent at 2^32 so the standard
                // `wrapping_pow` covers each half:
                // a^e = a^(e mod 2^32) * (a^(2^32))^(e >> 32).
                let exp = exponent as u64;
                let low = exp as u32;
                let high = (exp >> 32) as u32;
                if high == 0 {
                    return self.wrapping_pow(low);
                }
                let mut base_hi = self;
                for _ in 0..32 {
                    base_hi = base_hi.wrapping_mul(base_hi);
                }
                self.wrapping_pow(low)
                    .wrapping_mul(base_hi.wrapping_pow(high))
            }
            #[inline]
            fn is_negative_exponent(self) -> bool {
                self < 0
            }
        }
    )*};
}
integer_pow!(i32, i64);

/// Calls the `elem-simd-math` slice kernel for `op` when `T` is `f32` or
/// `f64`; returns `false` for every other type or operation.
pub(crate) fn simd_unary<T: Copy + Send + Sync + 'static>(
    op: UnaryOp,
    src: &[T],
    dst: &mut [MaybeUninit<T>],
) -> bool {
    if src.is_empty() || src.len() != dst.len() {
        return false;
    }
    if TypeId::of::<T>() == TypeId::of::<f64>() {
        // SAFETY: the TypeId check proves the element type is `f64`; both slices
        // have the same length, and the destination is a full-overwrite buffer.
        let src = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f64>(), src.len()) };
        // SAFETY: as above, `dst` is a full-overwrite buffer of `f64`.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f64>>(), dst.len())
        };
        use elem_simd_math::f64 as k;
        match op {
            UnaryOp::Exp => k::exp(src, dst).is_ok(),
            UnaryOp::Log => k::log(src, dst).is_ok(),
            UnaryOp::Expm1 => k::expm1(src, dst).is_ok(),
            UnaryOp::Log1p => k::log1p(src, dst).is_ok(),
            UnaryOp::Erf => k::erf(src, dst).is_ok(),
            UnaryOp::Erfc => k::erfc(src, dst).is_ok(),
            UnaryOp::Sin => k::sin(src, dst).is_ok(),
            UnaryOp::Cos => k::cos(src, dst).is_ok(),
            UnaryOp::Tanh => k::tanh(src, dst).is_ok(),
            UnaryOp::Sigmoid => k::sigmoid(src, dst).is_ok(),
            UnaryOp::Silu => k::silu(src, dst).is_ok(),
            UnaryOp::Softplus => k::softplus(src, dst).is_ok(),
            UnaryOp::Gelu => k::gelu(src, dst).is_ok(),
            UnaryOp::GeluTanh => k::gelu_tanh(src, dst).is_ok(),
            _ => false,
        }
    } else if TypeId::of::<T>() == TypeId::of::<f32>() {
        // SAFETY: the TypeId check proves the element type is `f32`; both slices
        // have the same length, and the destination is a full-overwrite buffer.
        let src = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), src.len()) };
        // SAFETY: as above, `dst` is a full-overwrite buffer of `f32`.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<f32>>(), dst.len())
        };
        use elem_simd_math::f32 as k;
        match op {
            UnaryOp::Exp => k::exp(src, dst).is_ok(),
            UnaryOp::Log => k::log(src, dst).is_ok(),
            UnaryOp::Expm1 => k::expm1(src, dst).is_ok(),
            UnaryOp::Log1p => k::log1p(src, dst).is_ok(),
            UnaryOp::Erf => k::erf(src, dst).is_ok(),
            UnaryOp::Erfc => k::erfc(src, dst).is_ok(),
            UnaryOp::Sin => k::sin(src, dst).is_ok(),
            UnaryOp::Cos => k::cos(src, dst).is_ok(),
            UnaryOp::Tanh => k::tanh(src, dst).is_ok(),
            UnaryOp::Sigmoid => k::sigmoid(src, dst).is_ok(),
            UnaryOp::Silu => k::silu(src, dst).is_ok(),
            UnaryOp::Softplus => k::softplus(src, dst).is_ok(),
            UnaryOp::Gelu => k::gelu(src, dst).is_ok(),
            UnaryOp::GeluTanh => k::gelu_tanh(src, dst).is_ok(),
            _ => false,
        }
    } else {
        false
    }
}

/// Dispatches real analytic and activation operations onto a caller-supplied
/// monomorphized runner so `UnaryOp` is resolved once per call outside the
/// per-element loop.
pub(crate) trait RealUnaryRunner<T: RealAnalyticElem> {
    fn run_scalar<F: Fn(T) -> T + Send + Sync>(self, f: F) -> Result<(), Error>;
    fn run_simd<F: Fn(T) -> T + Send + Sync>(self, op: UnaryOp, f: F) -> Result<(), Error>;
}

/// Dispatches complex analytic operations onto a caller-supplied monomorphized
/// runner so `UnaryOp` is resolved once per call outside the per-element loop.
pub(crate) trait ComplexUnaryRunner<T: AnalyticElem> {
    fn run_scalar<F: Fn(T) -> T + Send + Sync>(self, f: F) -> Result<(), Error>;
}

/// Resolves a real analytic or activation [`UnaryOp`] to its scalar and SIMD
/// entry points once per call.
#[inline]
pub(crate) fn dispatch_real_unary<T: RealAnalyticElem, R: RealUnaryRunner<T>>(
    op: UnaryOp,
    runner: R,
) -> Result<(), Error> {
    match op {
        UnaryOp::Sqrt => runner.run_scalar(T::sqrt),
        UnaryOp::Rsqrt => runner.run_scalar(T::rsqrt),
        UnaryOp::Exp => runner.run_simd(op, T::exp),
        UnaryOp::Log => runner.run_simd(op, T::log),
        UnaryOp::Expm1 => runner.run_simd(op, T::expm1),
        UnaryOp::Log1p => runner.run_simd(op, T::log1p),
        UnaryOp::Erf => runner.run_simd(op, T::erf),
        UnaryOp::Erfc => runner.run_simd(op, T::erfc),
        UnaryOp::Sin => runner.run_simd(op, T::sin),
        UnaryOp::Cos => runner.run_simd(op, T::cos),
        UnaryOp::Tanh => runner.run_simd(op, T::tanh),
        UnaryOp::Sigmoid => runner.run_simd(op, T::sigmoid),
        UnaryOp::Silu => runner.run_simd(op, T::silu),
        UnaryOp::Softplus => runner.run_simd(op, T::softplus),
        UnaryOp::Gelu => runner.run_simd(op, T::gelu),
        UnaryOp::GeluTanh => runner.run_simd(op, T::gelu_tanh),
        _ => Err(Error::Unsupported),
    }
}

/// Resolves a complex analytic [`UnaryOp`] to its scalar entry point once per
/// call.
#[inline]
pub(crate) fn dispatch_complex_unary<T: AnalyticElem, R: ComplexUnaryRunner<T>>(
    op: UnaryOp,
    runner: R,
) -> Result<(), Error> {
    match op {
        UnaryOp::Exp => runner.run_scalar(T::exp),
        UnaryOp::Log => runner.run_scalar(T::log),
        UnaryOp::Expm1 => runner.run_scalar(T::expm1),
        UnaryOp::Log1p => runner.run_scalar(T::log1p),
        UnaryOp::Sin => runner.run_scalar(T::sin),
        UnaryOp::Cos => runner.run_scalar(T::cos),
        UnaryOp::Tanh => runner.run_scalar(T::tanh),
        UnaryOp::Sqrt => runner.run_scalar(T::sqrt),
        UnaryOp::Rsqrt => runner.run_scalar(T::rsqrt),
        _ => Err(Error::Unsupported),
    }
}

/// Canonical old core-op name to unary operation.
pub(crate) fn named_unary(name: &str) -> Option<UnaryOp> {
    Some(match name {
        "exp" => UnaryOp::Exp,
        "log" => UnaryOp::Log,
        "expm1" => UnaryOp::Expm1,
        "log1p" => UnaryOp::Log1p,
        "erf" => UnaryOp::Erf,
        "erfc" => UnaryOp::Erfc,
        "sin" => UnaryOp::Sin,
        "cos" => UnaryOp::Cos,
        "tanh" => UnaryOp::Tanh,
        "sqrt" => UnaryOp::Sqrt,
        "rsqrt" => UnaryOp::Rsqrt,
        "sigmoid" => UnaryOp::Sigmoid,
        "silu" => UnaryOp::Silu,
        "softplus" => UnaryOp::Softplus,
        "gelu" => UnaryOp::Gelu,
        "gelu_tanh" => UnaryOp::GeluTanh,
        "neg" => UnaryOp::Neg,
        "sign" => UnaryOp::Sign,
        "conj" => UnaryOp::Conj,
        "abs" => UnaryOp::Abs,
        _ => return None,
    })
}

/// Whether `op` accepts `dtype`.
pub(crate) fn unary_dtype(op: UnaryOp, dtype: DType) -> bool {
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
