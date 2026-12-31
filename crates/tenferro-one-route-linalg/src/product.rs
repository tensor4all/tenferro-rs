//! Products of many elements, exact until they are rounded once.

use num_traits::Float;

use crate::kernel::Scalar;

/// A real element `unit * significand * 2^exponent`.
///
/// `unit` is 1 or -1 for a finite number that is not zero. Otherwise it is the
/// value itself, a signed zero, an infinity or a NaN, and the other fields have
/// no meaning. So a product of units has the sign, the zero, the infinity or the
/// NaN of the product of the elements.
struct Factor {
    unit: f64,
    /// Odd, so that a product has no bits that say nothing.
    significand: u64,
    exponent: i64,
}

impl Factor {
    const ZERO: Self = Self {
        unit: 0.0,
        significand: 0,
        exponent: 0,
    };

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
        let zeros = significand.trailing_zeros();
        Self {
            unit: magnitude.copysign(if x.is_sign_negative() { -1.0 } else { 1.0 }),
            significand: significand.checked_shr(zeros).unwrap_or(0),
            exponent: i64::from(exponent) + i64::from(zeros),
        }
    }
}

/// The finite numbers of a real type: those of `digits` bits that are multiples
/// of `2^least` and less than `2^end`.
struct Format {
    digits: i64,
    least: i64,
    end: i64,
}

impl Format {
    fn of<R: Float>() -> Self {
        let power = |x: R| Factor::new(x).exponent;
        let digits = 1 - power(R::epsilon());
        Self {
            digits,
            least: power(R::min_positive_value()) + 1 - digits,
            end: power(R::max_value()) + digits,
        }
    }
}

/// The exact product of a sign and of elements.
///
/// The parts of the product are integers in units of one power of two, so the
/// steps neither round nor leave a range, and parts that cancel are exactly zero.
/// [`finish`](Self::finish) rounds each part once.
///
/// INVARIANT: a step visits all limbs, so a product of `n` elements takes `n^2`
/// steps on limbs. The caller has an LU of `n^3` operations before it.
pub(crate) struct Product<'w> {
    /// The real and the imaginary part as [`Factor::unit`] has them. The second
    /// is zero for a real type.
    unit: [f64; 2],
    /// Both parts in two's complement, with the lowest limb first. If a unit is
    /// not finite, they have no meaning any more.
    parts: [&'w mut [u64]; 2],
    /// Where the next step writes.
    next: [&'w mut [u64]; 2],
    /// The magnitude of each part is at most `2^bits`, and the first
    /// `bits / 64 + 1` limbs hold it.
    bits: usize,
    exponent: i64,
}

impl<'w> Product<'w> {
    /// The limbs that a product of `n` elements needs.
    pub(crate) fn limbs<T: Scalar>(n: usize) -> usize {
        let format = Format::of::<T::RealElement>();
        // The parts of a complex element share one unit, which can be the least
        // number while the other part is the largest.
        let width = match T::ONE.imaginary() {
            None => format.digits,
            Some(_) => format.end - format.least,
        };
        // As `times` counts, from the one bit of the sign.
        let bits = n.saturating_mul(width as usize + 1).saturating_add(1);
        4 * (bits / 64 + 1)
    }

    /// The product of no element, times `sign`, which is 1 or -1. It is computed
    /// in `limbs`, of the size that [`limbs`](Self::limbs) gives.
    pub(crate) fn new<T: Scalar>(sign: T, limbs: &'w mut [u64]) -> Self {
        let (parts, next) = limbs.split_at_mut(limbs.len() / 2);
        let halves = |x: &'w mut [u64]| {
            let (re, im) = x.split_at_mut(x.len() / 2);
            [re, im]
        };
        let (parts, next) = (halves(parts), halves(next));
        let unit = Factor::new(sign.real()).unit;
        parts[0][0] = if unit < 0.0 { u64::MAX } else { 1 };
        parts[1][0] = 0;
        Self {
            unit: [unit, 0.0],
            parts,
            next,
            bits: 1,
            exponent: 0,
        }
    }

    pub(crate) fn times<T: Scalar>(&mut self, x: T) {
        let (c, d) = (Factor::new(x.real()), x.imaginary().map(Factor::new));
        let [a, b] = self.unit;
        // Finite and not zero where two numbers are added: the limbs decide then.
        self.unit = match &d {
            None => [a * c.unit, 0.0],
            Some(d) => [a * c.unit - b * d.unit, a * d.unit + b * c.unit],
        };
        if !self.unit.iter().all(|unit| unit.is_finite()) {
            // No later factor makes a part finite again.
            return;
        }
        let d = d.unwrap_or(Factor::ZERO);
        let numbers = || [&c, &d].into_iter().filter(|x| x.unit != 0.0);
        let exponent = numbers().map(|x| x.exponent).min().unwrap_or(0);
        let shift = |x: &Factor| (x.exponent - exponent) as usize;
        let size = |x: &Factor| shift(x) + x.significand.ilog2() as usize + 1;
        // One bit more for the sum of two products.
        let bits = self.bits + numbers().map(size).max().unwrap_or(0) + 1;
        let len = bits / 64 + 1;
        for part in &mut self.next {
            part[..len].fill(0);
        }
        let old = self.bits / 64 + 1;
        for (to, from, unit, x, sign) in [
            (0, 0, a, &c, 1.0),
            (0, 1, b, &d, -1.0),
            (1, 0, a, &d, 1.0),
            (1, 1, b, &c, 1.0),
        ] {
            if unit != 0.0 && x.unit != 0.0 {
                let (y, part) = (&mut self.next[to][..len], &self.parts[from][..old]);
                add_product(y, part, x.significand, shift(x), sign * x.unit < 0.0);
            }
        }
        std::mem::swap(&mut self.parts, &mut self.next);
        self.exponent += exponent;
        self.bits = 0;
        for (part, unit) in self.parts.iter().zip(&mut self.unit) {
            let part = &part[..len];
            let above = extension(part);
            let bits = bits_beside(part, above);
            if above != 0 {
                *unit = -1.0;
            } else if bits != 0 {
                *unit = 1.0;
            }
            self.bits = self.bits.max(bits);
        }
    }

    /// The nearest element, by parts, with ties to even. As in the published
    /// route, a zero beside a finite part that overflows is NaN.
    pub(crate) fn finish<T: Scalar>(self) -> T {
        let len = self.bits / 64 + 1;
        let is_number = self.unit.map(|unit| unit.abs() == 1.0);
        let mut values = self.unit;
        for ((value, part), is_number) in values.iter_mut().zip(self.parts).zip(is_number) {
            if is_number {
                let part = &mut part[..len];
                if *value < 0.0 {
                    negate(part);
                }
                *value *= round::<T::RealElement>(part, self.exponent);
            }
        }
        let [re, im] = values.map(T::nearest);
        let beside = |k: usize, value: T::RealElement, other: T::RealElement| {
            if self.unit[k] == 0.0 && is_number[1 - k] && other.is_infinite() {
                T::RealElement::nan()
            } else {
                value
            }
        };
        T::of_parts(beside(0, re, im), beside(1, im, re))
    }
}

/// The limb that continues `x` in two's complement.
fn extension(x: &[u64]) -> u64 {
    match x.last() {
        Some(top) if top >> 63 == 1 => u64::MAX,
        _ => 0,
    }
}

/// The number of bits below those that only repeat `above`.
fn bits_beside(x: &[u64], above: u64) -> usize {
    let top = x.iter().rposition(|&limb| limb != above);
    top.map_or(0, |k| 64 * k + (x[k] ^ above).ilog2() as usize + 1)
}

/// Adds `x * factor * 2^shift` to `y`, or subtracts it, in two's complement with
/// the length of `y`.
fn add_product(y: &mut [u64], x: &[u64], factor: u64, shift: usize, subtract: bool) {
    let factor = u128::from(factor) << (shift % 64);
    // `y - p` is `!(!y + p)`.
    let flip = if subtract { u64::MAX } else { 0 };
    let above = extension(x);
    for (k, digit) in [factor as u64, (factor >> 64) as u64]
        .into_iter()
        .enumerate()
        .filter(|&(_, digit)| digit != 0)
    {
        let mut carry = 0;
        let mut add = |y: &mut u64, x: u64| {
            // At most `(2^64 - 1)^2 + 2 (2^64 - 1) = 2^128 - 1`.
            let sum = u128::from(x) * u128::from(digit) + u128::from(*y ^ flip) + carry;
            *y = sum as u64 ^ flip;
            carry = sum >> 64;
        };
        let y = &mut y[shift / 64 + k..];
        let (low, high) = y.split_at_mut(x.len().min(y.len()));
        low.iter_mut().zip(x).for_each(|(y, &x)| add(y, x));
        high.iter_mut().for_each(|y| add(y, above));
    }
}

fn negate(x: &mut [u64]) {
    let mut carry = true;
    for limb in x {
        (*limb, carry) = (!*limb).overflowing_add(carry.into());
    }
}

/// The number of the real type `R` that is nearest to `x * 2^exponent`, with ties
/// to even. `x` has no sign.
fn round<R: Float>(x: &[u64], exponent: i64) -> f64 {
    let format = Format::of::<R>();
    let bits = bits_beside(x, 0) as i64;
    // The bits below the last one that the result can have.
    let dropped = (bits - format.digits).max(format.least - exponent);
    let unit = power_of_two(exponent + dropped);
    let limb = |k: usize| x.get(k).copied().unwrap_or(0);
    let Ok(dropped) = usize::try_from(dropped) else {
        // Fewer bits than the result has: exact.
        return (limb(0) << -dropped) as f64 * unit;
    };
    let from = |bit: usize| {
        let (k, shift) = (bit / 64, bit % 64);
        let pair = u128::from(limb(k)) | u128::from(limb(k + 1)) << 64;
        (pair >> shift) as u64
    };
    let kept = from(dropped);
    let up = dropped.checked_sub(1).is_some_and(|half| {
        let (k, shift) = (half / 64, half % 64);
        let rest = limb(k) & ((1 << shift) - 1) != 0 || x.iter().take(k).any(|&limb| limb != 0);
        from(half) & 1 == 1 && (rest || kept & 1 == 1)
    });
    // Exact: `kept` has at most 53 bits, and `f64` has every number of `R`. A
    // number too large for `f64` is infinite here, one too large for `R` after
    // the conversion.
    (kept + u64::from(up)) as f64 * unit
}

/// `2^k` for `k` of at least -1074. Beyond `2^1023` it is `2^1023`, which makes
/// the result of [`round`] infinite as well.
fn power_of_two(k: i64) -> f64 {
    let k = k.min(1023);
    f64::from_bits(if k < -1022 {
        1 << (k + 1074)
    } else {
        ((k + 1023) as u64) << 52
    })
}
