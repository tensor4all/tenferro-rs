use super::*;
use crate::tests::simd_math_cases as cases;

/// Every kernel the module offers, so that each `match` arm in `apply` is exercised.
const KERNELS: [VectorKernel; 9] = [
    VectorKernel::Exp,
    VectorKernel::Log,
    VectorKernel::Sin,
    VectorKernel::Cos,
    VectorKernel::Tanh,
    VectorKernel::Expm1,
    VectorKernel::Log1p,
    VectorKernel::Erf,
    VectorKernel::Erfc,
];

/// `src` is positive, so `log` and `log1p` are defined over all of it.
fn samples<T: Copy>(lift: fn(f64) -> T) -> Vec<T> {
    (0..64).map(|i| lift(0.125 + i as f64 * 0.03125)).collect()
}

/// Compares a kernel result with a scalar one within a few ULP of the element type.
#[track_caller]
fn check<T: Copy>(kernel: VectorKernel, got: T, want: f64, eps: f64, widen: fn(T) -> f64) {
    let got = widen(got);
    let tolerance = 4.0 * eps * want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tolerance,
        "{kernel:?}: got {got}, want {want}"
    );
}

#[test]
fn f64_kernels_match_the_scalar_definition_over_a_compact_buffer() {
    let src: Vec<f64> = samples(|x| x);
    let scalar: [fn(f64) -> f64; 9] = [
        f64::exp,
        f64::ln,
        f64::sin,
        f64::cos,
        f64::tanh,
        f64::exp_m1,
        f64::ln_1p,
        libm::erf,
        libm::erfc,
    ];
    for (&kernel, &f) in KERNELS.iter().zip(scalar.iter()) {
        let mut dst = vec![MaybeUninit::<f64>::uninit(); src.len()];
        assert!(apply(kernel, &src, &mut dst));
        for (i, &x) in src.iter().enumerate() {
            // SAFETY: `apply` returned `true`, so every element was written.
            let got = unsafe { dst[i].assume_init() };
            check(kernel, got, f(x), f64::EPSILON, |v| v);
        }
    }
}

#[test]
fn f32_kernels_match_the_scalar_definition_over_a_compact_buffer() {
    let src: Vec<f32> = samples(|x| x as f32);
    let scalar: [fn(f32) -> f32; 9] = [
        f32::exp,
        f32::ln,
        f32::sin,
        f32::cos,
        f32::tanh,
        f32::exp_m1,
        f32::ln_1p,
        libm::erff,
        libm::erfcf,
    ];
    for (&kernel, &f) in KERNELS.iter().zip(scalar.iter()) {
        let mut dst = vec![MaybeUninit::<f32>::uninit(); src.len()];
        assert!(apply(kernel, &src, &mut dst));
        for (i, &x) in src.iter().enumerate() {
            // SAFETY: as above.
            let got = unsafe { dst[i].assume_init() };
            check(kernel, got, f(x) as f64, f32::EPSILON as f64, |v| v as f64);
        }
    }
}

#[test]
fn apply_declines_unsupported_kernels_and_length_mismatches() {
    let src = vec![1.0f64, 2.0];
    let mut dst = vec![MaybeUninit::<f64>::uninit(); 2];
    assert!(!apply(VectorKernel::None, &src, &mut dst));
    let mut short = vec![MaybeUninit::<f64>::uninit(); 1];
    assert!(!apply(VectorKernel::Exp, &src, &mut short));
    let mut empty = Vec::<MaybeUninit<f64>>::new();
    assert!(!apply(VectorKernel::Exp, &[], &mut empty));
    // A dtype without a kernel leaves the destination untouched.
    let isrc = vec![1i32, 2];
    let mut idst = vec![MaybeUninit::<i32>::uninit(); 2];
    assert!(!apply(VectorKernel::Exp, &isrc, &mut idst));
}

#[test]
fn xlogy_simd_matches_scalar_and_declines_invalid_inputs() {
    let lhs64: Vec<f64> = samples(|x| x - 0.5);
    let rhs64: Vec<f64> = samples(|x| x);
    let mut dst64 = vec![MaybeUninit::<f64>::uninit(); lhs64.len()];
    assert!(apply_xlogy(&lhs64, &rhs64, &mut dst64));
    for ((&x, &y), slot) in lhs64.iter().zip(&rhs64).zip(&dst64) {
        // SAFETY: `apply_xlogy` returned `true`.
        let got = unsafe { slot.assume_init() };
        let want = if x == 0.0 && !y.is_nan() {
            0.0
        } else {
            x * y.ln()
        };
        assert!((got - want).abs() <= 4.0 * f64::EPSILON * want.abs().max(1.0));
    }

    let lhs32: Vec<f32> = samples(|x| (x - 0.5) as f32);
    let rhs32: Vec<f32> = samples(|x| x as f32);
    let mut dst32 = vec![MaybeUninit::<f32>::uninit(); lhs32.len()];
    assert!(apply_xlogy(&lhs32, &rhs32, &mut dst32));
    for ((&x, &y), slot) in lhs32.iter().zip(&rhs32).zip(&dst32) {
        // SAFETY: `apply_xlogy` returned `true`.
        let got = unsafe { slot.assume_init() };
        let want = if x == 0.0 && !y.is_nan() {
            0.0
        } else {
            x * y.ln()
        };
        assert!((got - want).abs() <= 4.0 * f32::EPSILON * want.abs().max(1.0));
    }

    let mut short = vec![MaybeUninit::<f64>::uninit(); 1];
    assert!(!apply_xlogy(&lhs64, &rhs64, &mut short));
    assert!(!apply_xlogy(&lhs64[..1], &rhs64, &mut dst64));
    let mut empty = Vec::<MaybeUninit<f64>>::new();
    assert!(!apply_xlogy(&[], &[], &mut empty));
    let isrc = vec![1i32, 2];
    let mut idst = vec![MaybeUninit::<i32>::uninit(); 2];
    assert!(!apply_xlogy(&isrc, &isrc, &mut idst));
}

#[test]
fn f64_log1p_matches_the_mpfr_boundary_table_on_the_simd_path() {
    // The +/- min-subnormal rows are blocked on elem-simd-math 0.1.3 and live
    // in the ignored reproducer below.
    let table = cases::without_min_subnormal::<f64>(cases::F64_LOG1P);
    let worst = cases::check_cycles::<f64, _>("log1p", "simd-math::apply(Log1p)", &table, |src| {
        let mut dst = vec![MaybeUninit::<f64>::uninit(); src.len()];
        assert!(apply(VectorKernel::Log1p, src, &mut dst));
        // SAFETY: `apply` returned `true`, so every element was written.
        dst.into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect()
    });
    println!("log1p f64 simd-math::apply worst finite distance = {worst}");
    assert!(worst <= 2);
}

#[test]
fn f32_log1p_matches_the_mpfr_boundary_table_on_the_simd_path() {
    // The +/- min-subnormal rows are blocked on elem-simd-math 0.1.3 and live
    // in the ignored reproducer below.
    let table = cases::without_min_subnormal::<f32>(cases::F32_LOG1P);
    let worst = cases::check_cycles::<f32, _>("log1p", "simd-math::apply(Log1p)", &table, |src| {
        let mut dst = vec![MaybeUninit::<f32>::uninit(); src.len()];
        assert!(apply(VectorKernel::Log1p, src, &mut dst));
        // SAFETY: `apply` returned `true`, so every element was written.
        dst.into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect()
    });
    println!("log1p f32 simd-math::apply worst finite distance = {worst}");
    assert!(worst <= 2);
}

#[test]
fn f64_expm1_matches_the_mpfr_boundary_table_on_the_simd_path() {
    let worst = cases::check_cycles::<f64, _>(
        "expm1",
        "simd-math::apply(Expm1)",
        cases::F64_EXPM1,
        |src| {
            let mut dst = vec![MaybeUninit::<f64>::uninit(); src.len()];
            assert!(apply(VectorKernel::Expm1, src, &mut dst));
            // SAFETY: `apply` returned `true`, so every element was written.
            dst.into_iter()
                .map(|slot| unsafe { slot.assume_init() })
                .collect()
        },
    );
    println!("expm1 f64 simd-math::apply worst finite distance = {worst}");
    assert!(worst <= 2);
}

#[test]
fn f32_expm1_matches_the_mpfr_boundary_table_on_the_simd_path() {
    let worst = cases::check_cycles::<f32, _>(
        "expm1",
        "simd-math::apply(Expm1)",
        cases::F32_EXPM1,
        |src| {
            let mut dst = vec![MaybeUninit::<f32>::uninit(); src.len()];
            assert!(apply(VectorKernel::Expm1, src, &mut dst));
            // SAFETY: `apply` returned `true`, so every element was written.
            dst.into_iter()
                .map(|slot| unsafe { slot.assume_init() })
                .collect()
        },
    );
    println!("expm1 f32 simd-math::apply worst finite distance = {worst}");
    assert!(worst <= 2);
}

/// Reproducer for the provider mismatch found by the #3245 table:
/// `elem-simd-math` 0.1.3 `log1p(±minimum_subnormal)` returns `+0` instead of
/// the nonzero subnormal with its input sign.
#[test]
#[ignore = "blocked on elem-simd-math 0.1.3: log1p(±min_subnormal) returns +0; separate correction"]
fn f64_log1p_min_subnormal_simd_provider_reproducer() {
    let worst = cases::check_cycles::<f64, _>(
        "log1p",
        "simd-math::apply(Log1p)",
        cases::F64_LOG1P,
        |src| {
            let mut dst = vec![MaybeUninit::<f64>::uninit(); src.len()];
            assert!(apply(VectorKernel::Log1p, src, &mut dst));
            // SAFETY: `apply` returned `true`, so every element was written.
            dst.into_iter()
                .map(|slot| unsafe { slot.assume_init() })
                .collect()
        },
    );
    assert!(worst <= 2);
}

#[test]
#[ignore = "blocked on elem-simd-math 0.1.3: log1p(±min_subnormal) returns +0; separate correction"]
fn f32_log1p_min_subnormal_simd_provider_reproducer() {
    let worst = cases::check_cycles::<f32, _>(
        "log1p",
        "simd-math::apply(Log1p)",
        cases::F32_LOG1P,
        |src| {
            let mut dst = vec![MaybeUninit::<f32>::uninit(); src.len()];
            assert!(apply(VectorKernel::Log1p, src, &mut dst));
            // SAFETY: `apply` returned `true`, so every element was written.
            dst.into_iter()
                .map(|slot| unsafe { slot.assume_init() })
                .collect()
        },
    );
    assert!(worst <= 2);
}
