use super::*;

/// Every kernel the module offers, so that each `match` arm in `apply` is exercised.
const KERNELS: [VectorKernel; 8] = [
    VectorKernel::Exp,
    VectorKernel::Log,
    VectorKernel::Sin,
    VectorKernel::Cos,
    VectorKernel::Tanh,
    VectorKernel::Expm1,
    VectorKernel::Log1p,
    VectorKernel::Erf,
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
    let scalar: [fn(f64) -> f64; 8] = [
        f64::exp,
        f64::ln,
        f64::sin,
        f64::cos,
        f64::tanh,
        f64::exp_m1,
        f64::ln_1p,
        libm::erf,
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
    let scalar: [fn(f32) -> f32; 8] = [
        f32::exp,
        f32::ln,
        f32::sin,
        f32::cos,
        f32::tanh,
        f32::exp_m1,
        f32::ln_1p,
        libm::erff,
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
