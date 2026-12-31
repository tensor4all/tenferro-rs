//! The determinant of a diagonal matrix is the exact product of its elements,
//! rounded once. The reference has its own integers and rounds in binary digits.

mod common;

use common::{c, tensor, values, Num, C};
use num_complex::Complex32;
use tenferro_core::op::apply;
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::Det;

/// Determinants of the diagonal matrices with the elements `items`, all of order
/// `n`.
fn dets<T: Num>(n: usize, items: &[Vec<C>]) -> Vec<C> {
    let mut data = vec![c(0.0, 0.0); n * n * items.len()];
    for (matrix, d) in data.chunks_exact_mut(n * n).zip(items) {
        for (k, &x) in d.iter().enumerate() {
            matrix[k * (n + 1)] = x;
        }
    }
    let a = tensor::<T>(&[n, n, items.len()], &data);
    values(&apply(&Det, &mut serial(), [&a]).unwrap())
}

/// An integer: whether it is negative, and its digits to the base `2^32` from the
/// lowest, without leading zeros.
#[derive(Clone, Debug, Default, PartialEq)]
struct Int(bool, Vec<u32>);

impl Int {
    fn new(negative: bool, digits: Vec<u32>) -> Self {
        let mut digits = digits;
        while digits.last() == Some(&0) {
            digits.pop();
        }
        Self(negative && !digits.is_empty(), digits)
    }

    fn times(&self, other: &Self) -> Self {
        let mut product = vec![0_u32; self.1.len() + other.1.len()];
        for (i, &x) in self.1.iter().enumerate() {
            let mut carry = 0_u64;
            for (j, &y) in other.1.iter().chain([&0]).enumerate() {
                if let Some(slot) = product.get_mut(i + j) {
                    let sum = u64::from(x) * u64::from(y) + u64::from(*slot) + carry;
                    *slot = sum as u32;
                    carry = sum >> 32;
                }
            }
            assert_eq!(carry, 0);
        }
        Self::new(self.0 != other.0, product)
    }

    fn minus(&self, other: &Self) -> Self {
        self.plus(&Self(!other.0, other.1.clone()))
    }

    fn plus(&self, other: &Self) -> Self {
        let size = |x: &Self| (x.1.len(), x.1.iter().rev().copied().collect::<Vec<_>>());
        let (large, small) = if size(self) >= size(other) {
            (self, other)
        } else {
            (other, self)
        };
        let sign = if large.0 == small.0 { 1 } else { -1 };
        let mut carry = 0_i64;
        let mut digits = Vec::new();
        for k in 0..=large.1.len() {
            let digit = |x: &Self| i64::from(x.1.get(k).copied().unwrap_or(0));
            let sum = digit(large) + sign * digit(small) + carry;
            digits.push(sum as u32);
            carry = sum >> 32;
        }
        assert_eq!(carry, 0);
        Self::new(large.0, digits)
    }

    /// `x / 2^least`, for an element that is a multiple of `2^least`.
    fn of(x: f64, least: i32) -> Self {
        if x == 0.0 {
            return Self::default();
        }
        let bits = x.abs().to_bits();
        let (exponent, fraction) = ((bits >> 52) as i32, bits & ((1 << 52) - 1));
        let (significand, power) = match exponent {
            0 => (fraction, -1074),
            _ => (fraction | 1 << 52, exponent - 1075),
        };
        let low = significand.trailing_zeros();
        let zeros = usize::try_from(power + low as i32 - least).unwrap();
        let wide = u128::from(significand >> low) << (zeros % 32);
        let mut digits = vec![0; zeros / 32];
        digits.extend((0..4).map(|k| (wide >> (32 * k)) as u32));
        Self::new(x < 0.0, digits)
    }

    /// The nearest number of `digits` bits that is a multiple of `2^least`, for
    /// this integer in units of `2^unit`. It may be too large for the type.
    fn nearest(&self, unit: i64, digits: usize, least: i64) -> f64 {
        let binary: String = self.1.iter().rev().map(|x| format!("{x:032b}")).collect();
        let binary = binary.trim_start_matches('0');
        let below = usize::try_from(least - unit).unwrap();
        let keep = binary.len().saturating_sub(below).min(digits);
        let (kept, rest) = binary.split_at(keep);
        // The last place of the result, or a zero that rounds as one.
        let place = unit + rest.len().max(below) as i64;
        let half = rest.len() >= below.max(1) && rest.starts_with('1');
        let more = rest.len() > 1 && rest[1..].contains('1');
        let value = u64::from_str_radix(&format!("0{kept}"), 2).unwrap();
        let up = half && (more || value % 2 == 1);
        let mut value = (value + u64::from(up)) as f64;
        for _ in 0..place.unsigned_abs().min(3000) {
            // Exact, or beyond the range of the type.
            value *= if place > 0 { 2.0 } else { 0.5 };
        }
        if self.0 {
            -value
        } else {
            value
        }
    }
}

/// The product of the elements `d`, by its definition.
fn reference<T: Num>(d: &[C]) -> C {
    let (digits, least) = if T::EPS == f64::EPSILON {
        (53, -1074)
    } else {
        (24, -149)
    };
    let mut product = [Int::of(1.0, 0), Int::default()];
    for x in d {
        let [a, b] = &product;
        let (re, im) = (Int::of(x.re, least), Int::of(x.im, least));
        product = [
            a.times(&re).minus(&b.times(&im)),
            a.times(&im).plus(&b.times(&re)),
        ];
    }
    let unit = i64::from(least) * d.len() as i64;
    let [re, im] = product.map(|x| {
        let value = x.nearest(unit, digits, least.into());
        let too_large = digits == 24 && value.abs() > f32::MAX.into();
        let limit = f64::INFINITY.copysign(value);
        (x.1.is_empty(), if too_large { limit } else { value })
    });
    let beside = |x: (bool, f64), other: f64| match x.0 && other.is_infinite() {
        true if T::COMPLEX => f64::NAN,
        _ => x.1,
    };
    c(beside(re, im.1), beside(im, re.1))
}

/// Equal numbers with NaN equal to NaN. The sign of an exact zero is not compared.
#[track_caller]
fn same(d: &[C], det: C, expected: C) {
    let same = |x: f64, y: f64| {
        x.to_bits() == y.to_bits() || (x == 0.0 && y.to_bits() == 0) || (x.is_nan() && y.is_nan())
    };
    let equal = same(det.re, expected.re) && same(det.im, expected.im);
    assert!(equal, "{d:?}: {det:e} instead of {expected:e}");
}

#[track_caller]
fn check<T: Num>(d: &[C], expected: C) {
    same(d, dets::<T>(d.len(), &[d.to_vec()])[0], expected);
    same(d, reference::<T>(d), expected);
}

fn two(k: i32) -> f64 {
    2.0_f64.powi(k)
}

/// The product is `(1 + 3 2^-53) (1 - 2^-156)`, which is less than the midpoint
/// `1 + 3 2^-53` by less than 128 bits show.
#[test]
fn a_product_next_to_a_midpoint_is_rounded_to_its_side() {
    let a = two(-26);
    let d = [
        5.0,
        1_801_439_850_948_199.0 * two(-53),
        1.0 + a,
        1.0 - a,
        1.0 - a + a * a,
        1.0 + a + a * a,
    ];
    let real = |d: &[f64]| d.iter().map(|&x| c(x, 0.0)).collect::<Vec<_>>();
    let below = 1.0 + two(-52);
    for order in 0..d.len() {
        let mut d = d;
        d.rotate_left(order);
        check::<f64>(&real(&d), c(below, 0.0));
        check::<C>(&real(&d), c(below, 0.0));
        d[2] = -d[2];
        check::<f64>(&real(&d), c(-below, 0.0));
        // In the imaginary part.
        let mut d = real(&d);
        d[3] *= c(0.0, 1.0);
        check::<C>(&d, c(0.0, -below));
    }
    // The midpoint itself is a tie, which goes to the even number.
    check::<f64>(&real(&d[..2]), c(1.0 + two(-51), 0.0));
}

/// `(1 + i t)(1 + i)(1 - i t)(1 - i) = 2 (1 + t^2)` is real, although `t` is far
/// below the other parts.
#[test]
fn parts_that_cancel_after_several_pivots_are_exactly_zero() {
    let t = two(-200);
    let d = [c(1.0, t), c(1.0, 1.0), c(1.0, -t), c(1.0, -1.0)];
    check::<C>(&d, c(2.0, 0.0));
    let and = |last: C| [&d[..], &[last]].concat();
    check::<C>(&and(c(two(1000), 0.0)), c(two(1001), 0.0));
    // The rule for a zero beside a part that overflows.
    check::<C>(&and(c(two(1023), 0.0)), c(f64::INFINITY, f64::NAN));
    check::<C>(&and(c(0.0, two(1023))), c(f64::NAN, f64::INFINITY));
    // A part that does not cancel keeps its value beside one that overflows.
    let d = [c(1.0, t), c(two(1023), 0.0), c(2.0, 0.0)];
    check::<C>(&d, c(f64::INFINITY, two(824)));
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// An element with up to `bits` bits and an exponent within `range` of `centre`.
    fn number(&mut self, bits: u32, centre: i32, range: i32) -> f64 {
        let significand = (self.next() >> (64 - bits)) | 1 << (bits - 1);
        let exponent = self.below(2 * range as usize + 1) as i32 - range + centre;
        let sign = if self.next() & 1 == 0 { 1.0 } else { -1.0 };
        sign * significand as f64 * two(1 - bits as i32) * two(exponent)
    }
}

/// How often the interesting cases came up.
#[derive(Debug, Default)]
struct Seen {
    subnormal: usize,
    infinite: usize,
    zero: usize,
    normal: usize,
}

fn random_products<T: Num>(n: usize, count: usize, seen: &mut Seen) {
    let (digits, end) = if T::EPS == f64::EPSILON {
        (53, 1022)
    } else {
        (24, 126)
    };
    let mut random = Random(n as u64);
    let mut items = Vec::new();
    for k in 0..count {
        // Few bits give ties and parts that cancel, many bits long products; a
        // wide range leaves the range of the type and has parts far apart.
        let bits = [2, digits / n.min(8) as u32 + 1, digits][k % 3].min(digits);
        // The last kind has products about the least normal number.
        let subnormal = -(end + digits as i32 / 2) / n as i32;
        let wide = (end / n as i32 + 2).min(end);
        let (centre, range) = [(0, 0), (0, 3), (0, wide), (0, end), (subnormal, 2)][k / 3 % 5];
        let mut d: Vec<C> = (0..n)
            .map(|_| {
                let (re, im) = (
                    random.number(bits, centre, range),
                    random.number(bits, centre, range),
                );
                match random.below(4) {
                    _ if !T::COMPLEX => c(re, 0.0),
                    0 => c(re, 0.0),
                    1 => c(0.0, im),
                    _ => c(re, im),
                }
            })
            .collect();
        if k % 4 == 0 {
            // Conjugates make the product real or imaginary.
            for k in 0..n / 2 {
                d[n - 1 - k] = d[k].conj();
            }
        }
        items.push(d);
    }
    for (d, det) in items.iter().zip(dets::<T>(n, &items)) {
        same(d, det, reference::<T>(d));
        for x in [det.re, det.im]
            .into_iter()
            .take(1 + usize::from(T::COMPLEX))
        {
            let least = if digits == 53 { two(-1022) } else { two(-126) };
            match x.abs() {
                x if x == 0.0 => seen.zero += 1,
                x if x < least => seen.subnormal += 1,
                f64::INFINITY => seen.infinite += 1,
                _ => seen.normal += 1,
            }
        }
    }
}

fn products_of_every_order<T: Num>() {
    let mut seen = Seen::default();
    for (n, count) in [(2, 1200), (3, 1200), (7, 600), (20, 240)] {
        random_products::<T>(n, count, &mut seen);
    }
    let Seen {
        subnormal,
        infinite,
        zero,
        normal,
    } = seen;
    let all = subnormal > 300 && infinite > 100 && zero > 20 && normal > 1000;
    assert!(all, "{:?}: {seen:?}", T::TYPE);
}

// One test for each dtype, so that they run side by side.

#[test]
fn a_product_of_random_f32_pivots_is_the_nearest_number() {
    products_of_every_order::<f32>();
}

#[test]
fn a_product_of_random_f64_pivots_is_the_nearest_number() {
    products_of_every_order::<f64>();
}

#[test]
fn a_product_of_random_complex32_pivots_is_the_nearest_number() {
    products_of_every_order::<Complex32>();
}

#[test]
fn a_product_of_random_complex64_pivots_is_the_nearest_number() {
    products_of_every_order::<C>();
}

/// The scratch is large enough for the longest products there are.
#[test]
fn products_as_long_as_the_type_allows_are_exact() {
    fn longest<T: Num>(max: f64, least: f64) {
        for n in 2..12 {
            let far = |k: usize| match k % 4 {
                0 => c(max, least),
                1 => c(least, max),
                2 => c(-max, least),
                _ => c(least, -least),
            };
            let d: Vec<C> = (0..n).map(far).collect();
            let expected = reference::<T>(&d);
            same(&d, dets::<T>(n, std::slice::from_ref(&d))[0], expected);
            let d = vec![c(max, max); n];
            let expected = reference::<T>(&d);
            same(&d, dets::<T>(n, std::slice::from_ref(&d))[0], expected);
        }
    }
    longest::<Complex32>(f32::MAX.into(), f32::from_bits(1).into());
    longest::<C>(f64::MAX, f64::from_bits(1));
}
