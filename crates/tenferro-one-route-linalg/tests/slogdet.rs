//! Sign and logarithm of determinants.

mod common;

use common::{
    bits, c, dims, input, noise, random, single, stacked, tensor, values, views, Mat, Num, C,
};
use num_complex::Complex32;
use tenferro_core::{
    op::{apply, apply_outputs, Error},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{Det, Slogdet};

/// The signs and the logarithms of a batch.
fn slogdet(a: &Tensor) -> (Vec<C>, Vec<f64>) {
    let y = apply_outputs(&Slogdet, &mut serial(), [a]).unwrap();
    let log = values(&y[1]).iter().map(|x| x.re).collect();
    (values(&y[0]), log)
}

fn of_diagonal<T: Num>(d: &[C]) -> (C, f64) {
    let (sign, log) = slogdet(&single::<T>(&Mat::diag(d)));
    (sign[0], log[0])
}

fn real(d: &[f64]) -> Vec<C> {
    d.iter().map(|&x| c(x, 0.0)).collect()
}

#[test]
fn determinants_beyond_the_range_have_a_sign_and_a_logarithm() {
    let ten = 10.0_f64.ln();
    let balanced = [vec![1e200; 8], vec![1e-200; 8]].concat();
    for (d, sign, log) in [
        (vec![2.0, 3.0], 1.0, 6.0_f64.ln()),
        (vec![1e200, 1e200, 1e-200, 1e-200], 1.0, 0.0),
        (balanced, 1.0, 0.0),
        (vec![-1e-200, 1e-200], -1.0, -400.0 * ten),
        (vec![1e200, 1e200], 1.0, 400.0 * ten),
        (vec![-1e200, -1e200, -1.0], -1.0, 400.0 * ten),
        (vec![1.0, 0.0], 0.0, f64::NEG_INFINITY),
    ] {
        let (s, l) = of_diagonal::<f64>(&real(&d));
        assert_eq!(s, c(sign, 0.0), "{d:?}");
        let near = (l - log).abs() <= 1e-12 * log.abs().max(1.0);
        assert!(l == log || near, "{d:?}: {l} {log}");
        // The same determinant as that of `Det`.
        let det =
            values(&apply(&Det, &mut serial(), [&single::<f64>(&Mat::diag(&real(&d)))]).unwrap());
        let product = s.re * l.exp();
        let near = (product - det[0].re).abs() <= 1e-12 * det[0].re.abs();
        assert!(product == det[0].re || near, "{d:?}: {product} {det:?}");
    }
}

#[test]
fn every_matrix_of_a_batch_has_the_parity_of_its_own_pivots() {
    let data = real(&[0.0, 1e-200, 1e-200, 0.0, 2.0, 0.0, 0.0, 3.0]);
    let (sign, log) = slogdet(&tensor::<f64>(&[2, 2, 2], &data));
    assert_eq!(sign, real(&[-1.0, 1.0]));
    assert!((log[0] - 2.0 * 1e-200_f64.ln()).abs() < 1e-12);
    assert!((log[1] - 6.0_f64.ln()).abs() < 1e-12);
    // diag(i, 2) and diag(-3, 1 + i).
    let items = [
        Mat::diag(&[c(0.0, 1.0), c(2.0, 0.0)]),
        Mat::diag(&[c(-3.0, 0.0), c(1.0, 1.0)]),
    ];
    let (sign, log) = slogdet(&stacked::<C>(&items));
    let half = 0.5_f64.sqrt();
    for (sign, expected) in sign.iter().zip([c(0.0, 1.0), c(-half, -half)]) {
        assert!((sign - expected).norm() < 1e-15, "{sign}");
    }
    assert!((log[0] - 2.0_f64.ln()).abs() < 1e-15);
    assert!((log[1] - 18.0_f64.ln() / 2.0).abs() < 1e-15);
}

fn singular<T: Num>() {
    let rank_one = tensor::<T>(&[2, 2], &real(&[1.0, 2.0, 2.0, 4.0]));
    let zeros = tensor::<T>(&[2, 2], &real(&[0.0; 4]));
    for a in [rank_one, zeros] {
        assert_eq!(slogdet(&a), (real(&[0.0]), vec![f64::NEG_INFINITY]));
    }
}

#[test]
fn a_singular_matrix_has_the_sign_zero() {
    all_dtypes!(singular());
    let d = [c(1.0, 1.0), c(0.0, 0.0)];
    assert_eq!(of_diagonal::<C>(&d), (c(0.0, 0.0), f64::NEG_INFINITY));
}

/// The modulus of a pivot overflows, or the pivot is subnormal.
fn pivots_at_the_limits<T: Num>(max: f64, least: f64) {
    let tolerance = 4.0 * T::EPS;
    let half = 0.5_f64.sqrt();
    for x in [max, least] {
        for (z, phase) in [
            (c(x, x), c(half, half)),
            (c(x, -x), c(half, -half)),
            (c(0.0, x), c(0.0, 1.0)),
            (c(-x, 0.0), c(-1.0, 0.0)),
        ] {
            let modulus = if z.re == 0.0 || z.im == 0.0 {
                0.0
            } else {
                2.0_f64.ln() / 2.0
            };
            let expected = x.ln() + modulus;
            for d in [vec![z], vec![z, c(1.0, 0.0)]] {
                let (sign, log) = of_diagonal::<T>(&d);
                assert!((sign - phase).norm() <= tolerance, "{z}: {sign}");
                assert!(
                    (log - expected).abs() <= tolerance * expected.abs(),
                    "{z}: {log}"
                );
            }
        }
    }
}

#[test]
fn a_complex_pivot_at_the_limits_of_the_range_keeps_its_phase() {
    pivots_at_the_limits::<Complex32>(f32::MAX.into(), f32::from_bits(1).into());
    pivots_at_the_limits::<C>(f64::MAX, f64::from_bits(1));
}

#[test]
fn a_tiny_phase_is_not_lost() {
    let d = [c(1e-200, 0.0), c(0.0, 1e-200)];
    let (sign, log) = of_diagonal::<C>(&d);
    assert_eq!(sign, c(0.0, 1.0));
    assert!((log + 400.0 * 10.0_f64.ln()).abs() < 1e-12);
}

#[test]
fn infinite_pivots_and_nans_reach_the_results_of_their_matrix_only() {
    let inf = f64::INFINITY;
    assert_eq!(of_diagonal::<f64>(&real(&[-inf, 2.0])), (c(-1.0, 0.0), inf));
    assert_eq!(of_diagonal::<f32>(&real(&[inf])), (c(1.0, 0.0), inf));
    // An infinite complex number has no phase.
    let (sign, log) = of_diagonal::<C>(&[c(inf, 1.0)]);
    assert!(sign.re.is_nan());
    assert_eq!(log, inf);
    let mut bad = random::<f64>(1, 3, 3);
    bad.v[4] = c(f64::NAN, 0.0);
    let (sign, log) = slogdet(&stacked::<f64>(&[bad, Mat::eye(3)]));
    assert!(sign[0].re.is_nan() && log[0].is_nan());
    assert_eq!((sign[1], log[1]), (c(1.0, 0.0), 0.0));
}

fn random_matrices<T: Num>() {
    let real_dtype = if T::EPS > 1e-10 {
        DType::F32
    } else {
        DType::F64
    };
    for n in [1, 2, 3] {
        let items: Vec<Mat> = (0..3).map(|b| random::<T>(b + 5, n, n)).collect();
        // Leibniz, independent of any factorisation.
        let expected: Vec<C> = items
            .iter()
            .map(|a| {
                let minor = |j: usize, k: usize| a.at(1, j) * a.at(2, k) - a.at(1, k) * a.at(2, j);
                match n {
                    1 => a.at(0, 0),
                    2 => a.at(0, 0) * a.at(1, 1) - a.at(0, 1) * a.at(1, 0),
                    _ => {
                        a.at(0, 0) * minor(1, 2) - a.at(0, 1) * minor(0, 2)
                            + a.at(0, 2) * minor(0, 1)
                    }
                }
            })
            .collect();
        let all: Vec<C> = items.iter().flat_map(|a| a.v.clone()).collect();
        for (name, a, conj) in views::<T>(&[n, n, 3], &all) {
            let y = apply_outputs(&Slogdet, &mut serial(), [input(&a, conj)]).unwrap();
            assert_eq!((y[0].dtype(), y[1].dtype()), (T::TYPE, real_dtype));
            assert_eq!((dims(&y[0]), dims(&y[1])), (&[3][..], &[3][..]));
            let results = values(&y[0]).into_iter().zip(values(&y[1]));
            for ((sign, log), expected) in results.zip(&expected) {
                assert!((sign.norm() - 1.0).abs() <= 4.0 * T::EPS, "{name}: {sign}");
                let error = (sign * log.re.exp() - expected).norm();
                assert!(error <= 50.0 * T::EPS, "{name}: {error:e}");
            }
        }
    }
}

#[test]
fn sign_and_logarithm_give_the_determinant_in_every_layout() {
    all_dtypes!(random_matrices());
}

/// `f32` holds neither this determinant nor the products on the way.
#[test]
fn a_larger_matrix_has_the_same_logarithm_in_both_precisions() {
    let noise = random::<f32>(9, 40, 40);
    let a = Mat::from_fn(40, 40, |i, j| {
        noise.at(i, j) + if i == j { 1000.0 } else { 0.0 }
    });
    let (narrow, wide) = (slogdet(&single::<f32>(&a)), slogdet(&single::<f64>(&a)));
    assert_eq!((narrow.0[0], wide.0[0]), (c(1.0, 0.0), c(1.0, 0.0)));
    assert!(wide.1[0] > f64::from(f32::MAX).ln());
    assert!((narrow.1[0] - wide.1[0]).abs() <= 1e-6 * wide.1[0]);
    // Exchanging two rows changes the sign only.
    let swapped = Mat::from_fn(40, 40, |i, j| a.at([1, 0].get(i).copied().unwrap_or(i), j));
    let (sign, log) = slogdet(&single::<f64>(&swapped));
    assert_eq!(sign[0], c(-1.0, 0.0));
    assert!((log[0] - wide.1[0]).abs() <= 1e-12 * wide.1[0]);
}

fn empty<T: Num>() {
    let y = |shape: &[usize]| {
        apply_outputs(&Slogdet, &mut serial(), [&tensor::<T>(shape, &[])]).unwrap()
    };
    let one = y(&[0, 0]);
    assert_eq!((dims(&one[0]), dims(&one[1])), (&[][..], &[][..]));
    assert_eq!(
        (values(&one[0]), values(&one[1])),
        (real(&[1.0]), real(&[0.0]))
    );
    let batch = y(&[0, 0, 3]);
    assert_eq!(values(&batch[0]), real(&[1.0; 3]));
    assert_eq!(values(&batch[1]), real(&[0.0; 3]));
    assert_ne!(batch[1].dtype(), DType::C32);
    assert_ne!(batch[1].dtype(), DType::C64);
    let none = y(&[2, 2, 0]);
    assert_eq!((dims(&none[0]), dims(&none[1])), (&[0][..], &[0][..]));
}

#[test]
fn a_matrix_without_elements_has_the_sign_one_and_the_logarithm_zero() {
    all_dtypes!(empty());
}

#[test]
fn wrong_operands_are_refused() {
    let run = |x: &[&Tensor]| apply_outputs(&Slogdet, &mut serial(), x.iter().copied());
    for dims in [
        &[2, 3][..],
        &[3, 2],
        &[0, 3],
        &[3, 0],
        &[2, 3, 0],
        &[2],
        &[],
    ] {
        let a = tensor::<f64>(dims, &noise::<f64>(0, dims.iter().product()));
        assert!(matches!(run(&[&a]), Err(Error::Shape)), "{dims:?}");
    }
    let a = tensor::<f64>(&[2, 2], &noise::<f64>(0, 4));
    assert!(matches!(run(&[&a, &a]), Err(Error::Shape)));
    let integers = Tensor::new([1, 1], &[1_i64]).unwrap().into_dyn();
    assert!(matches!(run(&[&integers]), Err(Error::Unsupported)));
    let empty = Tensor::new([0, 0], &[] as &[i32]).unwrap().into_dyn();
    assert!(matches!(run(&[&empty]), Err(Error::Unsupported)));
}

/// The factorisation of `Det` is shared, so its pivots give both results.
#[test]
fn the_sign_of_a_real_determinant_is_that_of_det() {
    let items: Vec<Mat> = (0..32).map(|b| random::<f64>(b, 5, 5)).collect();
    let a = stacked::<f64>(&items);
    let det = values(&apply(&Det, &mut serial(), [&a]).unwrap());
    let (sign, log) = slogdet(&a);
    assert!(sign.iter().any(|x| x.re == 1.0) && sign.iter().any(|x| x.re == -1.0));
    for ((sign, log), det) in sign.iter().zip(&log).zip(&det) {
        assert_eq!(sign.re, det.re.signum());
        assert!((log - det.re.abs().ln()).abs() <= 1e-13);
    }
    let again = apply_outputs(&Slogdet, &mut serial(), [&a]).unwrap();
    assert_eq!(
        bits(&again[0]),
        sign.iter().map(|x| (x.re.to_bits(), 0)).collect::<Vec<_>>()
    );
}
