use super::*;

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

/// Runs the SIMD `log1p` over `src` and returns the widened results.
fn simd_log1p<T: Copy + 'static>(src: &[T], widen: fn(T) -> f64) -> Vec<f64> {
    let mut dst = vec![MaybeUninit::<T>::uninit(); src.len()];
    assert!(apply(VectorKernel::Log1p, src, &mut dst));
    // SAFETY: `apply` returned `true`, so every element was written.
    dst.iter()
        .map(|d| widen(unsafe { d.assume_init() }))
        .collect()
}

/// Checks the edges of `log1p`'s domain at every lane position of a buffer longer than one vector.
fn check_log1p_boundary(got: &[f64], inputs: &[f64]) {
    for (i, (&g, &x)) in got.iter().zip(inputs).enumerate() {
        if x == -1.0 {
            assert!(g == f64::NEG_INFINITY, "[{i}] log1p(-1) = {g}");
        } else if x < -1.0 || x.is_nan() {
            assert!(g.is_nan(), "[{i}] log1p({x}) = {g}");
        } else if x == f64::INFINITY {
            assert!(g == f64::INFINITY, "[{i}] log1p(inf) = {g}");
        } else if x == 0.0 {
            assert!(
                g == 0.0 && g.is_sign_negative() == x.is_sign_negative(),
                "[{i}] log1p({x}) = {g}"
            );
        }
    }
}

#[test]
fn f64_log1p_boundary_values_run_the_simd_path() {
    let edges = [
        -1.0,
        -1.0 - f64::EPSILON,
        -2.0,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::INFINITY,
        0.0,
        -0.0,
        -1.0 + f64::EPSILON / 2.0,
    ];
    // Rotate the edge values through every lane position, with a length that leaves a tail.
    let src: Vec<f64> = (0..67).map(|i| edges[i % edges.len()]).collect();
    let got = simd_log1p(&src, |v| v);
    check_log1p_boundary(&got, &src);
    let near = got[8];
    assert!(
        near.is_finite() && near < -30.0,
        "log1p(-1 + eps/2) = {near}"
    );
}

#[test]
fn f32_log1p_boundary_values_run_the_simd_path() {
    let edges = [
        -1.0f32,
        -1.0 - f32::EPSILON,
        -2.0,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::INFINITY,
        0.0,
        -0.0,
        -1.0 + f32::EPSILON / 2.0,
    ];
    let src: Vec<f32> = (0..67).map(|i| edges[i % edges.len()]).collect();
    let got = simd_log1p(&src, |v| v as f64);
    let wide: Vec<f64> = src.iter().map(|&v| v as f64).collect();
    check_log1p_boundary(&got, &wide);
    let near = got[8];
    assert!(
        near.is_finite() && near < -15.0,
        "log1p(-1 + eps/2) = {near}"
    );
}

#[test]
fn f64_log1p_of_max_is_finite_on_the_simd_path() {
    // Rotate MAX through every lane position, with a length that leaves a tail.
    let edges = [f64::MAX, 1.0, f64::MAX / 2.0, 0.5];
    let src: Vec<f64> = (0..67).map(|i| edges[i % edges.len()]).collect();
    let got = simd_log1p(&src, |v| v);
    for (i, (&g, &x)) in got.iter().zip(&src).enumerate() {
        if x == f64::MAX {
            assert!(
                g.is_finite() && (g - 709.78).abs() < 0.01,
                "[{i}] log1p(f64::MAX) = {g}"
            );
        }
    }
}

#[test]
fn f32_log1p_of_max_is_finite_on_the_simd_path() {
    let edges = [f32::MAX, 1.0, f32::MAX / 2.0, 0.5];
    let src: Vec<f32> = (0..67).map(|i| edges[i % edges.len()]).collect();
    let got = simd_log1p(&src, |v| v as f64);
    for (i, (&g, &x)) in got.iter().zip(&src).enumerate() {
        if x == f32::MAX {
            assert!(
                g.is_finite() && (g - 88.72).abs() < 0.01,
                "[{i}] log1p(f32::MAX) = {g}"
            );
        }
    }
}
