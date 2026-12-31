//! Products of many elements, beyond the range and the precision of their type.

use num_traits::Float;

use crate::kernel::Scalar;

/// A real number `unit * significand * 2^exponent`.
///
/// `unit` is 1 or -1 for a finite number that is not zero. Otherwise it is the
/// value itself, a signed zero, an infinity or a NaN, and the other fields have
/// no meaning. So a product of units is right in every case.
///
/// The highest bit of `significand` is set. Its lowest bit is also set if bits
/// below it were lost, so a rounded number is never mistaken for one that lies
/// exactly between two elements.
#[derive(Clone, Copy)]
struct Wide {
    unit: f64,
    significand: u128,
    exponent: i64,
}

impl Wide {
    fn new(x: impl Float) -> Self {
        let (significand, exponent, _) = x.integer_decode();
        let magnitude = if x.is_nan() {
            f64::NAN
        } else if x.is_infinite() {
            f64::INFINITY
        } else if x.is_zero() {
            0.0
        } else {
            1.0
        };
        let unit = magnitude.copysign(if x.is_sign_negative() { -1.0 } else { 1.0 });
        Self::normal(unit, significand.into(), exponent.into())
    }

    /// Shifts the highest bit of `significand` to its place.
    fn normal(unit: f64, significand: u128, exponent: i64) -> Self {
        let shift = significand.leading_zeros();
        Self {
            unit,
            significand: significand.checked_shl(shift).unwrap_or(0),
            exponent: exponent - i64::from(shift),
        }
    }

    fn is_number(self) -> bool {
        self.unit.abs() == 1.0
    }

    /// The product with an element `x`, whose significand has at most 64 bits.
    fn times(self, x: Self) -> Self {
        let unit = self.unit * x.unit;
        if unit.abs() != 1.0 {
            return Self { unit, ..self };
        }
        // 192 bits: 128 in `high` and 64 in `low`.
        let factor = x.significand >> 64;
        let low = (self.significand & u128::from(u64::MAX)) * factor;
        let high = (self.significand >> 64) * factor + (low >> 64);
        let low = low as u64;
        // `high` has at most one leading zero.
        let shift = high.leading_zeros();
        let next = if shift == 0 { 0 } else { low >> 63 };
        let lost = (low << shift) != 0;
        Self {
            unit,
            significand: (high << shift) | u128::from(next) | u128::from(lost),
            // `factor` is in units of `2^64` of `x.significand`, and `high` in
            // units of `2^64` of the product.
            exponent: self.exponent + x.exponent + 128 - i64::from(shift),
        }
    }

    fn plus(self, x: Self) -> Self {
        match (self.is_number(), x.is_number()) {
            (true, true) => {}
            (true, false) if x.unit == 0.0 => return self,
            (false, true) if self.unit == 0.0 => return x,
            // The rules for signed zeros, infinities and NaN are those of `f64`.
            _ => {
                let unit = self.unit + x.unit;
                return Self { unit, ..self };
            }
        }
        let key = |x: &Self| (x.exponent, x.significand);
        let (large, small) = if key(&self) >= key(&x) {
            (self, x)
        } else {
            (x, self)
        };
        let shift = u32::try_from(large.exponent - small.exponent).unwrap_or(u32::MAX);
        let shifted = small.significand.checked_shr(shift).unwrap_or(0);
        let lost = shifted.checked_shl(shift) != Some(small.significand);
        let shifted = shifted | u128::from(lost);
        if large.unit != small.unit {
            let rest = large.significand - shifted;
            let unit = if rest == 0 { 0.0 } else { large.unit };
            return Self::normal(unit, rest, large.exponent);
        }
        let (sum, carry) = large.significand.overflowing_add(shifted);
        if !carry {
            return Self {
                significand: sum,
                ..large
            };
        }
        Self {
            significand: (1 << 127) | (sum >> 1) | (sum & 1),
            exponent: large.exponent + 1,
            ..large
        }
    }

    /// The nearest number of the real type `R`, with ties to even.
    fn round<R: Float>(self) -> f64 {
        if !self.is_number() {
            return self.unit;
        }
        // `R` has numbers of `digits` bits, and all are multiples of `2^least`.
        let digits = 1 - exponent(R::epsilon());
        let least = exponent(R::min_positive_value()) + 1 - digits;
        // Below `2^(least - 1)` even the first bit is less than half of a unit.
        let bits = (self.exponent + 128 - least).min(digits);
        let Ok(bits) = u32::try_from(bits) else {
            return 0.0_f64.copysign(self.unit);
        };
        let dropped = 128 - bits;
        let kept = self.significand.checked_shr(dropped).unwrap_or(0);
        let rest = self.significand & (u128::MAX >> bits);
        let half = 1 << (dropped - 1);
        let up = rest > half || (rest == half && kept & 1 == 1);
        // Exact: `kept` has at most 53 bits, and `f64` has every number of `R`.
        // A number too large for `f64` is infinite here, one too large for `R`
        // after the conversion.
        let unit = power_of_two(self.exponent + i64::from(dropped));
        self.unit * (kept as u64 + u64::from(up)) as f64 * unit
    }
}

/// `2^k` for `k` of at least -1074. Beyond `2^1023` it is `2^1023`, which makes
/// the result of [`Wide::round`] infinite as well.
fn power_of_two(k: i64) -> f64 {
    let k = k.min(1023);
    f64::from_bits(if k < -1022 {
        1 << (k + 1074)
    } else {
        ((k + 1023) as u64) << 52
    })
}

/// The exponent of a power of two.
fn exponent(x: impl Float) -> i64 {
    let (significand, exponent, _) = x.integer_decode();
    i64::from(exponent) + i64::from(significand.trailing_zeros())
}

/// A product of elements.
///
/// Every component has an exponent and 128 bits of its own. So neither the
/// range of the type nor the size of the other component matters before
/// [`finish`](Self::finish), and each step has an error of at most `2^-124` times
/// the magnitude of the product.
pub(crate) struct Product {
    re: Wide,
    /// `None` for a real type.
    im: Option<Wide>,
}

impl Product {
    pub(crate) fn new<T: Scalar>(x: T) -> Self {
        Self {
            re: Wide::new(x.real()),
            im: x.imaginary().map(Wide::new),
        }
    }

    pub(crate) fn times<T: Scalar>(self, x: T) -> Self {
        let x = Self::new(x);
        let (Some(a), Some(b)) = (self.im, x.im) else {
            let re = self.re.times(x.re);
            return Self { re, im: None };
        };
        let minus = |x: Wide| Wide { unit: -x.unit, ..x };
        Self {
            re: self.re.times(x.re).plus(minus(a.times(b))),
            im: Some(self.re.times(b).plus(a.times(x.re))),
        }
    }

    /// The nearest element, by components. As in the published route, a zero
    /// beside a finite component that overflows is NaN.
    pub(crate) fn finish<T: Scalar>(self) -> T {
        let nearest = |x: Wide| T::nearest(x.round::<T::RealElement>());
        let re = nearest(self.re);
        let Some(wide) = self.im else {
            return T::of_parts(re, re);
        };
        let im = nearest(wide);
        let beside = |x: Wide, y: Wide, value: T::RealElement, other: T::RealElement| {
            if x.unit == 0.0 && y.is_number() && other.is_infinite() {
                T::RealElement::nan()
            } else {
                value
            }
        };
        T::of_parts(beside(self.re, wide, re, im), beside(wide, self.re, im, re))
    }
}
