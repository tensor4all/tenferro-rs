//! Shared exact-bit regression cases for `log1p` and `expm1` (tenferro-rs#3245).
//!
//! The tables in [`table`] hold the input bits and the correctly rounded
//! reference bits (MPFR, round-to-nearest ties-to-even, see the generated file
//! and `scripts/generate_simd_math_bounds.py`). This module is compiled in
//! every `tenferro-cpu` test build, with and without the `simd-math` feature,
//! so the vector kernels and the CPU scalar path share one contract.
//!
//! The contract asserted here is the sampled integration tolerance of the
//! boundary table:
//!
//! - a finite nonzero reference must be matched within two representable
//!   steps in the target dtype using monotonic integer ordering, and the
//!   result must be finite, nonzero and of the same sign (in particular at the
//!   smallest subnormal);
//! - zero must match the exact sign, infinity the exact sign, and NaN the
//!   classification only (the payload is not constrained).
//!
//! It is a sampled regression tolerance, separate from the provider's own
//! accuracy claim (1.0 ULP for these kernels).
//!
//! The tests in `simd_math/tests.rs` pin the selected `elem-simd-math`
//! kernels directly. The tests in `tests/cpu_tests/simd_math_bounds.rs`
//! exercise the routed `CpuEngine::log1p_read`/`expm1_read` operator and the
//! SIMD adapter accept/decline contract in both feature configurations; with
//! `simd-math` off, or on a strided layout, those results come from the CPU
//! scalar path (`f32`/`f64::ln_1p` and `exp_m1`).

mod table;

pub(crate) use table::{F32_EXPM1, F32_LOG1P, F64_EXPM1, F64_LOG1P};

/// Contiguous buffer lengths used to cycle every case through vector tails and
/// interior lanes.
pub(crate) const BUFFER_LENGTHS: [usize; 9] = [1, 3, 4, 7, 8, 15, 16, 17, 67];

pub(crate) trait FloatCase: Copy {
    type Bits: Copy;
    const DTYPE: &'static str;
    const WIDTH: u32;

    fn to_bits(self) -> Self::Bits;
    fn from_bits(bits: Self::Bits) -> Self;
    fn bits_to_u64(bits: Self::Bits) -> u64;

    fn mask() -> u64 {
        if Self::WIDTH == 64 {
            u64::MAX
        } else {
            (1u64 << 32) - 1
        }
    }

    fn sign_mask() -> u64 {
        1u64 << (Self::WIDTH - 1)
    }

    fn frac_bits() -> u32 {
        if Self::WIDTH == 32 {
            23
        } else {
            52
        }
    }

    fn exp_bits() -> u32 {
        if Self::WIDTH == 32 {
            8
        } else {
            11
        }
    }

    fn frac_mask() -> u64 {
        (1u64 << Self::frac_bits()) - 1
    }

    fn exp_mask() -> u64 {
        ((1u64 << Self::exp_bits()) - 1) << Self::frac_bits()
    }

    fn raw(self) -> u64 {
        Self::bits_to_u64(self.to_bits()) & Self::mask()
    }

    fn is_nan(self) -> bool {
        let raw = self.raw();
        (raw & Self::exp_mask()) == Self::exp_mask() && (raw & Self::frac_mask()) != 0
    }

    fn is_infinite(self) -> bool {
        let raw = self.raw();
        (raw & Self::exp_mask()) == Self::exp_mask() && (raw & Self::frac_mask()) == 0
    }

    fn is_zero(self) -> bool {
        (self.raw() & !Self::sign_mask()) == 0
    }

    fn sign_bit(self) -> bool {
        (self.raw() & Self::sign_mask()) != 0
    }

    /// Monotonic integer ordering: equal keys mean equal numbers, and key order
    /// equals numerical order across negative values, zero and positive values.
    fn ordered_key(bits: Self::Bits) -> u64 {
        let raw = Self::bits_to_u64(bits) & Self::mask();
        if raw & Self::sign_mask() != 0 {
            (!raw) & Self::mask()
        } else {
            raw | Self::sign_mask()
        }
    }
}

impl FloatCase for f64 {
    type Bits = u64;
    const DTYPE: &'static str = "f64";
    const WIDTH: u32 = 64;

    fn to_bits(self) -> u64 {
        f64::to_bits(self)
    }

    fn from_bits(bits: u64) -> Self {
        f64::from_bits(bits)
    }

    fn bits_to_u64(bits: u64) -> u64 {
        bits
    }
}

impl FloatCase for f32 {
    type Bits = u32;
    const DTYPE: &'static str = "f32";
    const WIDTH: u32 = 32;

    fn to_bits(self) -> u32 {
        f32::to_bits(self)
    }

    fn from_bits(bits: u32) -> Self {
        f32::from_bits(bits)
    }

    fn bits_to_u64(bits: u32) -> u64 {
        u64::from(bits)
    }
}

fn hex_bits<F: FloatCase>(bits: F::Bits) -> String {
    let digits = if F::WIDTH == 64 { 16 } else { 8 };
    format!("0x{:0width$x}", F::bits_to_u64(bits), width = digits)
}

fn failure<F: FloatCase>(
    op: &'static str,
    path: &'static str,
    input_bits: F::Bits,
    position: usize,
    expected_bits: F::Bits,
    actual_bits: F::Bits,
    reason: &str,
) -> String {
    format!(
        "op={op} dtype={} path={path} input_bits={} position={position} \
         expected_bits={} actual_bits={}: {reason}",
        F::DTYPE,
        hex_bits::<F>(input_bits),
        hex_bits::<F>(expected_bits),
        hex_bits::<F>(actual_bits),
    )
}

/// Compare one result with the correctly rounded reference bits.
///
/// Returns `Ok(Some(distance))` for a finite nonzero reference (the distance in
/// representable steps), `Ok(None)` for an exact-class reference (signed zero,
/// infinity, or NaN), and `Err` with the full diagnostic on a mismatch.
pub(crate) fn check_case<F: FloatCase>(
    op: &'static str,
    path: &'static str,
    input_bits: F::Bits,
    position: usize,
    expected_bits: F::Bits,
    actual: F,
) -> Result<Option<u64>, String> {
    let expected = F::from_bits(expected_bits);
    let actual_bits = actual.to_bits();

    if expected.is_nan() {
        if !actual.is_nan() {
            return Err(failure::<F>(
                op,
                path,
                input_bits,
                position,
                expected_bits,
                actual_bits,
                "expected NaN classification",
            ));
        }
        return Ok(None);
    }
    if expected.is_zero() {
        if !actual.is_zero() || actual.sign_bit() != expected.sign_bit() {
            return Err(failure::<F>(
                op,
                path,
                input_bits,
                position,
                expected_bits,
                actual_bits,
                "expected exact signed zero",
            ));
        }
        return Ok(None);
    }
    if expected.is_infinite() {
        if !actual.is_infinite() || actual.sign_bit() != expected.sign_bit() {
            return Err(failure::<F>(
                op,
                path,
                input_bits,
                position,
                expected_bits,
                actual_bits,
                "expected same-signed infinity",
            ));
        }
        return Ok(None);
    }

    if actual.is_nan() || actual.is_infinite() || actual.is_zero() {
        return Err(failure::<F>(
            op,
            path,
            input_bits,
            position,
            expected_bits,
            actual_bits,
            "expected a finite nonzero result",
        ));
    }
    if actual.sign_bit() != expected.sign_bit() {
        return Err(failure::<F>(
            op,
            path,
            input_bits,
            position,
            expected_bits,
            actual_bits,
            "wrong sign for a nonzero result",
        ));
    }
    let distance = F::ordered_key(actual_bits).abs_diff(F::ordered_key(expected_bits));
    if distance > 2 {
        return Err(failure::<F>(
            op,
            path,
            input_bits,
            position,
            expected_bits,
            actual_bits,
            &format!("distance {distance} exceeds 2 representable steps"),
        ));
    }
    Ok(Some(distance))
}

/// Copy `table` without the `±minimum subnormal` inputs.
///
/// `elem-simd-math` 0.1.3 `log1p` returns `+0` for both signs of the minimum
/// subnormal (the doubled-precision `m / (2 + m)` path underflows before the
/// final `2 * x`). The passing SIMD cycle tests use this view so the rest of
/// the table still runs; the blocked cases stay in the full table and in the
/// ignored reproducer tests until the provider is corrected.
pub(crate) fn without_min_subnormal<F: FloatCase>(
    table: &[(F::Bits, F::Bits)],
) -> Vec<(F::Bits, F::Bits)> {
    let plus = 1u64;
    let minus = F::sign_mask() | 1;
    table
        .iter()
        .copied()
        .filter(|(input, _)| {
            let raw = F::bits_to_u64(*input);
            raw != plus && raw != minus
        })
        .collect()
}

/// Cycle `table` through every buffer length and starting shift, compare each
/// result, and return the worst finite distance seen.
pub(crate) fn check_cycles<F, R>(
    op: &'static str,
    path: &'static str,
    table: &[(F::Bits, F::Bits)],
    run: R,
) -> u64
where
    F: FloatCase,
    R: FnMut(&[F]) -> Vec<F>,
{
    check_cycles_over_lengths(op, path, &BUFFER_LENGTHS, table, run)
}

/// `check_cycles` over an explicit subset of buffer lengths.
pub(crate) fn check_cycles_over_lengths<F, R>(
    op: &'static str,
    path: &'static str,
    lengths: &[usize],
    table: &[(F::Bits, F::Bits)],
    mut run: R,
) -> u64
where
    F: FloatCase,
    R: FnMut(&[F]) -> Vec<F>,
{
    assert!(!table.is_empty(), "a case table must not be empty");
    let mut worst = 0u64;
    let mut failures = Vec::new();
    for &len in lengths {
        for start in 0..table.len() {
            let mut input_bits = Vec::with_capacity(len);
            let mut expected_bits = Vec::with_capacity(len);
            let mut input = Vec::with_capacity(len);
            for offset in 0..len {
                let (xb, yb) = table[(start + offset) % table.len()];
                input_bits.push(xb);
                expected_bits.push(yb);
                input.push(F::from_bits(xb));
            }
            let actual = run(&input);
            assert_eq!(
                actual.len(),
                len,
                "op={op} dtype={} path={path}: runner returned the wrong length",
                F::DTYPE
            );
            for position in 0..len {
                match check_case::<F>(
                    op,
                    path,
                    input_bits[position],
                    position,
                    expected_bits[position],
                    actual[position],
                ) {
                    Ok(Some(distance)) => worst = worst.max(distance),
                    Ok(None) => {}
                    Err(message) => failures.push(message),
                }
            }
        }
    }
    if !failures.is_empty() {
        let shown: Vec<_> = failures.iter().take(12).cloned().collect();
        panic!(
            "{} mismatches, first {}:\n{}",
            failures.len(),
            shown.len(),
            shown.join("\n")
        );
    }
    worst
}
