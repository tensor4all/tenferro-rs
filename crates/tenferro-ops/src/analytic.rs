//! Scalar definitions and SIMD slice kernels for the analytic and activation
//! operations.

use std::any::TypeId;
use std::mem::MaybeUninit;

use num_complex::{Complex32, Complex64};

use crate::map::UnaryOp;

/// Scalar analytic and activation formulas for one element type.
pub(crate) trait AnalyticElem: Copy + Send + Sync + 'static {
    fn apply_unary(op: UnaryOp, value: Self) -> Self;
}

impl AnalyticElem for f64 {
    #[inline]
    fn apply_unary(op: UnaryOp, x: Self) -> Self {
        match op {
            UnaryOp::Exp => x.exp(),
            UnaryOp::Log => x.ln(),
            UnaryOp::Expm1 => x.exp_m1(),
            UnaryOp::Log1p => x.ln_1p(),
            UnaryOp::Erf => libm::erf(x),
            UnaryOp::Erfc => libm::erfc(x),
            UnaryOp::Sin => x.sin(),
            UnaryOp::Cos => x.cos(),
            UnaryOp::Tanh => x.tanh(),
            UnaryOp::Sqrt => x.sqrt(),
            UnaryOp::Rsqrt => 1.0 / x.sqrt(),
            UnaryOp::Sigmoid => sigmoid64(x),
            UnaryOp::Silu => x * sigmoid64(x),
            UnaryOp::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
            UnaryOp::Gelu => {
                0.5 * x * (1.0 + libm::erf(x * std::f64::consts::FRAC_1_SQRT_2))
            }
            UnaryOp::GeluTanh => {
                let inner =
                    (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            }
            _ => unreachable!("not an analytic or activation operation"),
        }
    }
}

impl AnalyticElem for f32 {
    #[inline]
    fn apply_unary(op: UnaryOp, x: Self) -> Self {
        match op {
            UnaryOp::Exp => x.exp(),
            UnaryOp::Log => x.ln(),
            UnaryOp::Expm1 => x.exp_m1(),
            UnaryOp::Log1p => x.ln_1p(),
            UnaryOp::Erf => libm::erff(x),
            UnaryOp::Erfc => libm::erfcf(x),
            UnaryOp::Sin => x.sin(),
            UnaryOp::Cos => x.cos(),
            UnaryOp::Tanh => x.tanh(),
            UnaryOp::Sqrt => x.sqrt(),
            UnaryOp::Rsqrt => 1.0 / x.sqrt(),
            UnaryOp::Sigmoid => sigmoid32(x),
            UnaryOp::Silu => x * sigmoid32(x),
            UnaryOp::Softplus => x.max(0.0) + (-x.abs()).exp().ln_1p(),
            UnaryOp::Gelu => {
                0.5 * x * (1.0 + libm::erff(x * std::f32::consts::FRAC_1_SQRT_2))
            }
            UnaryOp::GeluTanh => {
                let inner =
                    (2.0 / std::f32::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
                0.5 * x * (1.0 + inner.tanh())
            }
            _ => unreachable!("not an analytic or activation operation"),
        }
    }
}

#[inline]
fn sigmoid64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl AnalyticElem for Complex64 {
    #[inline]
    fn apply_unary(op: UnaryOp, z: Self) -> Self {
        match op {
            UnaryOp::Exp => z.exp(),
            UnaryOp::Log => z.ln(),
            UnaryOp::Expm1 => {
                let (x, y) = (z.re, z.im);
                let exp_x_m1 = x.exp_m1();
                let sin_half_y = (0.5 * y).sin();
                Self::new(
                    exp_x_m1 * y.cos() - 2.0 * sin_half_y * sin_half_y,
                    (exp_x_m1 + 1.0) * y.sin(),
                )
            }
            UnaryOp::Log1p => {
                let (x, y) = (z.re, z.im);
                let w_re = 1.0 + x;
                let abs_w = w_re.hypot(y);
                let re = if abs_w < 1.5 {
                    ((x * (x + 2.0) + y * y) / (abs_w + 1.0)).ln_1p()
                } else {
                    abs_w.ln()
                };
                Self::new(re, y.atan2(w_re))
            }
            UnaryOp::Sin => z.sin(),
            UnaryOp::Cos => z.cos(),
            UnaryOp::Tanh => z.tanh(),
            UnaryOp::Sqrt => z.sqrt(),
            UnaryOp::Rsqrt => Complex64::new(1.0, 0.0) / z.sqrt(),
            _ => unreachable!("not a complex analytic operation"),
        }
    }
}

impl AnalyticElem for Complex32 {
    #[inline]
    fn apply_unary(op: UnaryOp, z: Self) -> Self {
        match op {
            UnaryOp::Exp => z.exp(),
            UnaryOp::Log => z.ln(),
            UnaryOp::Expm1 => {
                let (x, y) = (z.re, z.im);
                let exp_x_m1 = x.exp_m1();
                let sin_half_y = (0.5 * y).sin();
                Self::new(
                    exp_x_m1 * y.cos() - 2.0 * sin_half_y * sin_half_y,
                    (exp_x_m1 + 1.0) * y.sin(),
                )
            }
            UnaryOp::Log1p => {
                let (x, y) = (z.re, z.im);
                let w_re = 1.0 + x;
                let abs_w = w_re.hypot(y);
                let re = if abs_w < 1.5 {
                    ((x * (x + 2.0) + y * y) / (abs_w + 1.0)).ln_1p()
                } else {
                    abs_w.ln()
                };
                Self::new(re, y.atan2(w_re))
            }
            UnaryOp::Sin => z.sin(),
            UnaryOp::Cos => z.cos(),
            UnaryOp::Tanh => z.tanh(),
            UnaryOp::Sqrt => z.sqrt(),
            UnaryOp::Rsqrt => Complex32::new(1.0, 0.0) / z.sqrt(),
            _ => unreachable!("not a complex analytic operation"),
        }
    }
}

/// `xlogy(x, y)` for the real floating types.
#[inline]
pub(crate) fn xlogy<T: Xlogy>(x: T, y: T) -> T {
    x.xlogy(y)
}

pub(crate) trait Xlogy: Copy {
    fn xlogy(self, y: Self) -> Self;
}

impl Xlogy for f64 {
    #[inline]
    fn xlogy(self, y: Self) -> Self {
        if self == 0.0 && !y.is_nan() {
            0.0
        } else {
            self * y.ln()
        }
    }
}

impl Xlogy for f32 {
    #[inline]
    fn xlogy(self, y: Self) -> Self {
        if self == 0.0 && !y.is_nan() {
            0.0
        } else {
            self * y.ln()
        }
    }
}

/// `pow` for the supported scalar types.
pub(crate) trait PowElem: Copy {
    fn pow_elem(self, exponent: Self) -> Self;
    fn is_negative_exponent(self) -> bool {
        false
    }
    fn wrapping_pow_nonnegative(self, exponent: Self) -> Self {
        self.pow_elem(exponent)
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
                self.wrapping_pow_nonnegative(exponent)
            }
            #[inline]
            fn is_negative_exponent(self) -> bool {
                self < 0
            }
            #[inline]
            fn wrapping_pow_nonnegative(self, exponent: Self) -> Self {
                let mut base = self;
                let mut exp = exponent as u64;
                let mut acc: Self = 1;
                while exp != 0 {
                    if exp & 1 == 1 {
                        acc = acc.wrapping_mul(base);
                    }
                    exp >>= 1;
                    if exp != 0 {
                        base = base.wrapping_mul(base);
                    }
                }
                acc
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
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<f64>>(),
                dst.len(),
            )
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
            std::slice::from_raw_parts_mut(
                dst.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                dst.len(),
            )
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
