//! Determinants, inverses, least squares and outer products: the values, the
//! boundary cases, and the arguments that are refused.

mod common;

use common::{
    bits, c, dims, input, linalg_error, mats, noise, random, single, stacked, strided, tensor,
    values, views, Mat, Num, C,
};
use tenferro_core::{
    layout::Layout,
    op::{apply, apply_outputs, run_into_with_modes, Error, Op},
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{Det, Inv, LinalgError, Lstsq, Outer, Pinv};

fn run(op: &impl Op, inputs: &[&Tensor]) -> Result<Tensor, Error> {
    apply(op, &mut serial(), inputs.iter().copied())
}

fn real(dims: &[usize], data: &[f64]) -> Tensor {
    let data: Vec<C> = data.iter().map(|&x| c(x, 0.0)).collect();
    tensor::<f64>(dims, &data)
}

fn diagonal(d: &[f64]) -> Mat {
    Mat::diag(&d.iter().map(|&x| c(x, 0.0)).collect::<Vec<_>>())
}

// ------------------------------------------------------------- determinant

#[test]
fn extreme_determinants_keep_their_value_and_sign() {
    let large = [vec![1e200; 8], vec![1e-200; 8]].concat();
    for (d, expected) in [
        (vec![2.0, 3.0], 6.0),
        // The product of the first pivots alone overflows.
        (vec![1e200, 1e200, 1e-200, 1e-200], 1.0),
        (large, 1.0),
        // Underflow keeps the sign.
        (vec![-1e-200, 1e-200], -0.0),
        (vec![1e200, 1e200], f64::INFINITY),
        (vec![-1e200, 1e200], f64::NEG_INFINITY),
        (vec![1.0, 0.0], 0.0),
    ] {
        let det = values(&run(&Det, &[&single::<f64>(&diagonal(&d))]).unwrap())[0].re;
        let near = (det - expected).abs() <= 1e-12 * expected.abs();
        assert!(det == expected || near, "{d:?}: {det}");
        assert_eq!(det.is_sign_negative(), expected.is_sign_negative(), "{d:?}");
    }
    // f32 has a smaller range.
    let d = diagonal(&[1e30, 1e30, 1e-30, 1e-30]);
    let det = values(&run(&Det, &[&single::<f32>(&d)]).unwrap())[0].re;
    assert!((det - 1.0).abs() < 1e-4, "{det}");
}

/// The determinant of a diagonal matrix, compared with NaN equal to NaN and with
/// the sign of zero.
#[track_caller]
fn det_of_diagonal<T: Num>(d: &[C], expected: C) {
    let det = values(&run(&Det, &[&single::<T>(&Mat::diag(d))]).unwrap())[0];
    let same = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
    let equal = same(det.re, expected.re) && same(det.im, expected.im);
    assert!(equal, "{d:?}: {det} {expected}");
}

fn determinants_of_order_one<T: Num>(max: f64, least: f64) {
    for x in [max, -max, least, -least, 0.0, -0.0, f64::INFINITY] {
        det_of_diagonal::<T>(&[c(x, 0.0)], c(x, 0.0));
    }
    det_of_diagonal::<T>(&[c(f64::NEG_INFINITY, 0.0)], c(f64::NEG_INFINITY, 0.0));
    det_of_diagonal::<T>(&[c(f64::NAN, 0.0)], c(f64::NAN, 0.0));
    if T::COMPLEX {
        // The modulus overflows, and the parts are far apart.
        det_of_diagonal::<T>(&[c(max, -max)], c(max, -max));
        det_of_diagonal::<T>(&[c(max, least)], c(max, least));
    }
    det_of_diagonal::<T>(&[], c(1.0, 0.0));
}

#[test]
fn a_determinant_of_order_one_is_the_element_itself() {
    let (max, least) = (f32::MAX.into(), f32::from_bits(1).into());
    determinants_of_order_one::<f32>(max, least);
    determinants_of_order_one::<num_complex::Complex32>(max, least);
    determinants_of_order_one::<f64>(f64::MAX, f64::from_bits(1));
    determinants_of_order_one::<C>(f64::MAX, f64::from_bits(1));
    // Every matrix of a batch, and conjugated.
    let x = [c(1.0, 2.0), c(3.0, -4.0)];
    let a = tensor::<C>(&[1, 1, 2], &x);
    let det = apply(&Det, &mut serial(), [input(&a, true)]).unwrap();
    assert_eq!(values(&det), x.map(|x| x.conj()));
}

fn real_pivots_at_the_limits<T: Num>(max: f64, least: f64) {
    let inf = f64::INFINITY;
    for (d, expected) in [
        ([inf, 1.0], inf),
        ([-inf, 1.0], -inf),
        ([1.0, -inf], -inf),
        ([-inf, -2.0], inf),
        ([inf, 0.0], f64::NAN),
        ([1.0, -0.0], -0.0),
        ([max, 1.0], max),
        ([max, -0.5], -max / 2.0),
        ([max, 2.0], inf),
        ([least, 1.0], least),
        // Half of the least number and more, and less than half of it.
        ([least, 0.75], least),
        ([least, 0.5 - T::EPS / 4.0], 0.0),
        ([-least, least], -0.0),
    ] {
        det_of_diagonal::<T>(&d.map(|x| c(x, 0.0)), c(expected, 0.0));
    }
}

#[test]
fn real_pivots_at_the_limits_keep_their_product_and_sign() {
    real_pivots_at_the_limits::<f32>(f32::MAX.into(), f32::from_bits(1).into());
    real_pivots_at_the_limits::<f64>(f64::MAX, f64::from_bits(1));
    // An overflow on the way to zero.
    let d = [1e200, 1e200, 0.0].map(|x| c(x, 0.0));
    det_of_diagonal::<f64>(&d, c(0.0, 0.0));
}

/// The product is a little more than half of the least number. In the precision
/// of the elements it is exactly half, which rounds to zero.
#[test]
fn a_product_of_pivots_is_rounded_once() {
    fn check<T: Num>(least: f64) {
        let halves = [1.0 + T::EPS, 0.5 - T::EPS / 4.0];
        for sign in [1.0, -1.0] {
            let d = [sign * least, halves[0], halves[1]];
            for order in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
                let d = order.map(|i| c(d[i], 0.0));
                det_of_diagonal::<T>(&d, c(sign * least, 0.0));
            }
        }
        // Exactly half is a tie, which goes to the even number.
        det_of_diagonal::<T>(&[c(least, 0.0), c(0.5, 0.0)], c(0.0, 0.0));
        det_of_diagonal::<T>(&[c(3.0 * least, 0.0), c(0.5, 0.0)], c(2.0 * least, 0.0));
    }
    assert_eq!(0.5 - f64::from(f32::EPSILON) / 4.0, 0.49999997_f32.into());
    check::<f32>(f32::from_bits(1).into());
    check::<f64>(f64::from_bits(1));
}

/// `f64` holds a product of two `f32` exactly, so its conversion is the nearest
/// `f32`, for results that are subnormal, normal or too large.
#[test]
fn a_product_of_two_pivots_is_the_nearest_number() {
    let mut state = 1_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        f32::from_bits((state >> 32) as u32)
    };
    let (mut pivots, mut expected) = (Vec::new(), Vec::new());
    let (mut subnormal, mut normal, mut infinite) = (0, 0, 0);
    while expected.len() < 20_000 {
        let (x, y) = (next(), next());
        if !x.is_normal() || !y.is_normal() {
            continue;
        }
        let product = (f64::from(x) * f64::from(y)) as f32;
        subnormal += usize::from(product.is_subnormal());
        normal += usize::from(product.is_normal());
        infinite += usize::from(product.is_infinite());
        pivots.extend([x, 0.0, 0.0, y].map(|x| c(x.into(), 0.0)));
        expected.push(product);
    }
    assert!(subnormal > 500 && normal > 5000 && infinite > 500);
    let a = tensor::<f32>(&[2, 2, expected.len()], &pivots);
    let det = values(&run(&Det, &[&a]).unwrap());
    for ((x, det), d) in expected.iter().zip(det).zip(pivots.as_chunks::<4>().0) {
        assert_eq!(f64::from(*x).to_bits(), det.re.to_bits(), "{d:?}");
    }
}

/// The parts of a determinant have magnitudes of their own.
#[test]
fn a_complex_determinant_keeps_its_smaller_component() {
    let two = |k: i32| 2.0_f64.powi(k);
    // `z w` for the pivots, whose parts are powers of two.
    let d = |z: C, w: C, expected: C| {
        det_of_diagonal::<C>(&[z, w], expected);
        det_of_diagonal::<C>(&[w, z], expected);
    };
    let (large, small) = (two(600), two(-600));
    d(c(large, small), c(two(400), 0.0), c(two(1000), two(-200)));
    d(c(small, large), c(two(400), 0.0), c(two(-200), two(1000)));
    d(c(large, -small), c(0.0, two(400)), c(two(-200), two(1000)));
    // The smaller component is subnormal, or the larger one overflows.
    d(
        c(large, small),
        c(two(-474), 0.0),
        c(two(126), f64::from_bits(1)),
    );
    d(c(large, small), c(large, 0.0), c(f64::INFINITY, 1.0));
    // Each pivot moves the range by a part of the way.
    let far = [c(large, small), c(two(-900), 0.0), c(two(900), 0.0)];
    det_of_diagonal::<C>(&far, c(large, small));
    let far = [c(two(60), two(-60)), c(two(40), 0.0)];
    det_of_diagonal::<num_complex::Complex32>(&far, c(two(100), two(-20)));
}

/// `(1 + e i)(1 - e i)(1 + e)` with `e = 2^-52`: the parts cancel exactly, and
/// the square of `e` does not reach the real part.
#[test]
fn components_that_cancel_are_exactly_zero() {
    let e = f64::EPSILON;
    let d = [c(1.0, e), c(1.0, -e), c(1.0 + e, 0.0)];
    det_of_diagonal::<C>(&d, c(1.0 + e, 0.0));
    // `(1 + (1 + e) i)^2` has the real part `-2 e - e^2`.
    let d = [c(1.0, 1.0 + e); 2];
    det_of_diagonal::<C>(&d, c(-2.0 * e - e * e, 2.0 + 2.0 * e));
}

fn a_complex_pivot_beyond_the_range<T: Num>(large: f64, small: f64) {
    let d = [c(large, large), c(small, 0.0)];
    let det = values(&run(&Det, &[&single::<T>(&Mat::diag(&d))]).unwrap())[0];
    let expected = c(large * small, large * small);
    let error = (det - expected).norm();
    assert!(error <= 10.0 * T::EPS * expected.norm(), "{det} {expected}");
}

#[test]
fn a_complex_pivot_whose_modulus_overflows_keeps_its_phase() {
    a_complex_pivot_beyond_the_range::<num_complex::Complex32>(3e38, 1e-38);
    a_complex_pivot_beyond_the_range::<C>(1.5e308, 1e-308);
}

#[test]
fn every_matrix_of_a_batch_has_the_parity_of_its_own_pivots() {
    let a = real(&[2, 2, 2], &[0.0, 1e-200, 1e-200, 0.0, 2.0, 0.0, 0.0, 3.0]);
    let det = run(&Det, &[&a]).unwrap();
    assert_eq!(dims(&det), [2]);
    let det = values(&det);
    assert_eq!(det[0].re, 0.0);
    assert!(det[0].re.is_sign_negative());
    assert!((det[1].re - 6.0).abs() < 1e-12);
}

#[test]
fn a_complex_determinant_that_underflows_or_is_singular_is_zero() {
    for last in [c(0.0, 1e-200), c(0.0, 0.0)] {
        let a = single::<C>(&Mat::diag(&[c(1e-200, 0.0), last]));
        assert_eq!(values(&run(&Det, &[&a]).unwrap()), [c(0.0, 0.0)]);
    }
}

/// The published route has the same values: the phase times the magnitude, by
/// components, where zero times infinity is NaN.
#[test]
fn a_complex_determinant_that_overflows_is_infinite_in_its_phase() {
    let a = single::<C>(&diagonal(&[1e200, 1e200]));
    let det = values(&run(&Det, &[&a]).unwrap())[0];
    assert_eq!(det.re, f64::INFINITY);
    assert!(det.im.is_nan());
}

#[test]
fn a_nan_in_a_matrix_reaches_its_determinant_only() {
    let mut bad = random::<f64>(1, 3, 3);
    bad.v[4] = c(f64::NAN, 0.0);
    let a = stacked::<f64>(&[bad, Mat::eye(3)]);
    let det = values(&run(&Det, &[&a]).unwrap());
    assert!(det[0].re.is_nan());
    assert_eq!(det[1], c(1.0, 0.0));
}

fn determinants_from_cofactors<T: Num>() {
    let items: Vec<Mat> = (0..3).map(|b| random::<T>(b, 3, 3)).collect();
    let expected: Vec<C> = items
        .iter()
        .map(|a| {
            let minor = |j: usize, k: usize| a.at(1, j) * a.at(2, k) - a.at(1, k) * a.at(2, j);
            a.at(0, 0) * minor(1, 2) - a.at(0, 1) * minor(0, 2) + a.at(0, 2) * minor(0, 1)
        })
        .collect();
    let all: Vec<C> = items.iter().flat_map(|a| a.v.clone()).collect();
    for (name, a, conj) in views::<T>(&[3, 3, 3], &all) {
        let det = apply(&Det, &mut serial(), [input(&a, conj)]).unwrap();
        assert_eq!(det.dtype(), T::TYPE);
        for (x, y) in values(&det).iter().zip(&expected) {
            assert!((x - y).norm() <= 50.0 * T::EPS, "{name}: {x} {y}");
        }
    }
}

#[test]
fn a_determinant_is_that_of_the_cofactors_in_every_layout() {
    all_dtypes!(determinants_from_cofactors());
}

#[test]
fn matrices_without_elements_have_results_of_their_own() {
    let empty = |dims: &[usize]| real(dims, &[]);
    assert_eq!(
        values(&run(&Det, &[&empty(&[0, 0])]).unwrap()),
        [c(1.0, 0.0)]
    );
    let det = run(&Det, &[&empty(&[0, 0, 3])]).unwrap();
    assert_eq!(values(&det), [c(1.0, 0.0); 3]);
    assert_eq!(dims(&run(&Det, &[&empty(&[2, 2, 0])]).unwrap()), [0]);
    assert_eq!(dims(&run(&Inv, &[&empty(&[0, 0, 3])]).unwrap()), [0, 0, 3]);
    let pinv = |dims: &[usize]| run(&Pinv::default(), &[&empty(dims)]).unwrap();
    assert_eq!(dims(&pinv(&[0, 3])), [3, 0]);
    assert_eq!(dims(&pinv(&[3, 0, 2])), [0, 3, 2]);
    assert_eq!(dims(&pinv(&[3, 2, 0])), [2, 3, 0]);
    // No unknowns, no right-hand sides, no systems.
    for (a, b, x) in [
        ([3, 0, 1], [3, 2, 1], [0, 2, 1]),
        ([0, 0, 1], [0, 2, 1], [0, 2, 1]),
        ([3, 2, 1], [3, 0, 1], [2, 0, 1]),
        ([3, 2, 0], [3, 1, 0], [2, 1, 0]),
    ] {
        let zeros = |dims: [usize; 3]| real(&dims, &vec![0.0; dims.iter().product()]);
        let y = run(&Lstsq, &[&zeros(a), &zeros(b)]).unwrap();
        assert_eq!(dims(&y), x);
    }
}

// ---------------------------------------------------------------- inverses

fn inverse_of_every_layout<T: Num>() {
    let items: Vec<Mat> = (0..2).map(|b| random::<T>(b + 3, 4, 4)).collect();
    let all: Vec<C> = items.iter().flat_map(|a| a.v.clone()).collect();
    for (_, a, conj) in views::<T>(&[4, 4, 2], &all) {
        let y = apply(&Inv, &mut serial(), [input(&a, conj)]).unwrap();
        for (a, y) in items.iter().zip(mats(&y)) {
            let tolerance = 100.0 * T::EPS * a.norm() * y.norm();
            a.dot(&y).near(&Mat::eye(4), tolerance);
            y.dot(a).near(&Mat::eye(4), tolerance);
        }
    }
}

#[test]
fn a_product_with_the_inverse_is_the_identity_in_every_layout() {
    all_dtypes!(inverse_of_every_layout());
    let y = run(&Inv, &[&single::<f64>(&diagonal(&[2.0, 4.0]))]).unwrap();
    assert_eq!(values(&y), diagonal(&[0.5, 0.25]).v);
}

#[test]
fn one_singular_matrix_fails_the_inverse_of_the_batch() {
    let singular = Mat::from_fn(2, 2, |i, j| c(((i + 1) * (j + 1)) as f64, 0.0));
    let a = stacked::<f64>(&[Mat::eye(2), singular]);
    let error = linalg_error(run(&Inv, &[&a]));
    assert!(matches!(error, LinalgError::Singular { op: "inv" }));
}

/// The four conditions of Moore and Penrose.
#[track_caller]
fn moore_penrose(a: &Mat, p: &Mat, tolerance: f64) {
    let (ap, pa) = (a.dot(p), p.dot(a));
    ap.dot(a).near(a, tolerance);
    pa.dot(p).near(p, tolerance);
    ap.h().near(&ap, tolerance);
    pa.h().near(&pa, tolerance);
}

fn pseudoinverses<T: Num>() {
    for (m, n) in [(5, 3), (3, 5), (4, 4)] {
        let full = random::<T>(1, m, n);
        // Of rank two.
        let low = random::<T>(2, m, 2).dot(&random::<T>(3, 2, n));
        let all = [full.v.clone(), low.v.clone()].concat();
        for (_, a, conj) in views::<T>(&[m, n, 2], &all) {
            let y = apply(&Pinv::default(), &mut serial(), [input(&a, conj)]).unwrap();
            assert_eq!(dims(&y), [n, m, 2]);
            for (a, p) in [&full, &low].into_iter().zip(mats(&y)) {
                let scale = (1.0 + p.norm()).powi(2) * (1.0 + a.norm()).powi(2);
                moore_penrose(a, &p, 200.0 * T::EPS * scale);
            }
        }
    }
}

#[test]
fn a_pseudoinverse_satisfies_the_conditions_that_define_it() {
    all_dtypes!(pseudoinverses());
}

#[test]
fn a_complex_pseudoinverse_conjugates_the_phase() {
    let a = single::<C>(&Mat::diag(&[c(2.0, 0.0), c(4.0, 1.0)]));
    let expected = Mat::diag(&[c(0.5, 0.0), c(4.0 / 17.0, -1.0 / 17.0)]);
    for rtol in [None, Some(1e-12)] {
        mats(&run(&Pinv { rtol }, &[&a]).unwrap())[0].near(&expected, 1e-12);
    }
}

#[test]
fn the_cutoff_of_a_pseudoinverse_is_relative_to_the_largest_singular_value() {
    let a = single::<f64>(&diagonal(&[2.0, 0.5]));
    let with = |rtol| mats(&run(&Pinv { rtol }, &[&a]).unwrap()).remove(0);
    with(Some(0.5)).near(&diagonal(&[0.5, 0.0]), 0.0);
    // A value at the cutoff goes as well.
    with(Some(0.25)).near(&diagonal(&[0.5, 0.0]), 0.0);
    with(Some(0.2)).near(&diagonal(&[0.5, 2.0]), 0.0);
    with(Some(-1.0)).near(&diagonal(&[0.5, 2.0]), 0.0);
    with(None).near(&diagonal(&[0.5, 2.0]), 0.0);
    // A matrix of zeros has the pseudoinverse zero, also without a cutoff.
    let zeros = real(&[3, 2], &[0.0; 6]);
    for rtol in [None, Some(0.0)] {
        assert_eq!(
            values(&run(&Pinv { rtol }, &[&zeros]).unwrap()),
            [c(0.0, 0.0); 6]
        );
    }
    // Every matrix of a batch has its own largest value.
    let batch = stacked::<f64>(&[diagonal(&[1e20, 1.0]), diagonal(&[1.0, 1.0])]);
    let y = mats(&run(&Pinv::default(), &[&batch]).unwrap());
    y[0].near(&diagonal(&[1e-20, 0.0]), 1e-30);
    y[1].near(&Mat::eye(2), 1e-15);
}

#[test]
fn a_cutoff_that_is_not_finite_is_refused() {
    for rtol in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let op = Pinv { rtol: Some(rtol) };
        let error = linalg_error(run(&op, &[&real(&[1, 1], &[1.0])]));
        let expected = matches!(
            error,
            LinalgError::InvalidArgument {
                op: "pinv",
                argument: "rtol",
                ..
            }
        );
        assert!(expected, "{error}");
    }
}

// ----------------------------------------------------------- least squares

fn least_squares<T: Num>() {
    for (m, n) in [(6, 3), (4, 4), (5, 1)] {
        let a: Vec<Mat> = (0..2).map(|b| random::<T>(b + 20, m, n)).collect();
        let b: Vec<Mat> = (0..2).map(|k| random::<T>(k + 30, m, 2)).collect();
        let all = |x: &[Mat]| -> Vec<C> { x.iter().flat_map(|x| x.v.clone()).collect() };
        let a_views = views::<T>(&[m, n, 2], &all(&a));
        let b_views = views::<T>(&[m, 2, 2], &all(&b));
        for ((_, at, a_conj), (_, bt, b_conj)) in a_views.iter().zip(&b_views) {
            let inputs = [input(at, *a_conj), input(bt, *b_conj)];
            let x = apply(&Lstsq, &mut serial(), inputs).unwrap();
            assert_eq!(dims(&x), [n, 2, 2]);
            for ((a, b), x) in a.iter().zip(&b).zip(mats(&x)) {
                // The normal equations: the residual is orthogonal to `a`.
                let tolerance = 200.0 * T::EPS * (1.0 + x.norm()) * a.norm().powi(2);
                a.h().dot(&a.dot(&x)).near(&a.h().dot(b), tolerance);
            }
        }
    }
}

#[test]
fn least_squares_solutions_satisfy_the_normal_equations() {
    all_dtypes!(least_squares());
}

#[test]
fn a_consistent_system_gives_back_its_solution() {
    let a = real(&[3, 2], &[1.0, 1.0, 1.0, 0.0, 1.0, 2.0]);
    let b = real(&[3, 1], &[2.0, 1.0, 0.0]);
    mats(&run(&Lstsq, &[&a, &b]).unwrap())[0]
        .near(&Mat::from_fn(2, 1, |i, _| c([2.0, -1.0][i], 0.0)), 1e-12);
    let a = Mat {
        m: 3,
        n: 2,
        v: vec![
            c(1., 0.),
            c(0., 1.),
            c(2., 1.),
            c(1., -1.),
            c(0., 2.),
            c(3., 0.),
        ],
    };
    let x = Mat::from_fn(2, 1, |i, _| [c(1.0, -2.0), c(-1.0, 1.0)][i]);
    let y = run(&Lstsq, &[&single::<C>(&a), &single::<C>(&a.dot(&x))]).unwrap();
    mats(&y)[0].near(&x, 1e-12);
}

#[test]
fn a_matrix_without_full_column_rank_is_refused() {
    let singular = |a: &Tensor, b: &Tensor| {
        let error = linalg_error(run(&Lstsq, &[a, b]));
        assert!(matches!(error, LinalgError::Singular { op: "lstsq" }));
    };
    // A column twice, so that the last pivot is zero or nearly so.
    let a = real(&[4, 2], &[1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
    singular(&a, &real(&[4, 1], &[1.0, 0.0, 0.0, 1.0]));
    // A combination of two others, which rounding leaves near zero.
    let (x, y) = ([1.0, 2.0, 3.0, 4.0, 5.0], [0.1, 0.7, 0.3, 0.9, 0.2]);
    let z: Vec<f64> = x.iter().zip(y).map(|(x, y)| 0.5 * x + 0.25 * y).collect();
    let a = real(&[5, 3], &[&x[..], &y[..], &z[..]].concat());
    singular(&a, &real(&[5, 1], &[1.0, -1.0, 2.0, 0.5, 3.0]));
    let column = [c(1.0, 1.0), c(2.0, -1.0), c(0.5, 0.0)];
    let a = tensor::<C>(&[3, 2], &[column, column].concat());
    singular(&a, &tensor::<C>(&[3, 1], &[c(1.0, 0.0); 3]));
    // One of a batch.
    let a = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0];
    let b = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
    singular(&real(&[3, 2, 2], &a), &real(&[3, 1, 2], &b));
    singular(&real(&[2, 2], &[0.0; 4]), &real(&[2, 1], &[0.0; 2]));
}

#[test]
fn an_ill_conditioned_matrix_is_solved_and_a_nan_reaches_the_solution() {
    let a = real(&[4, 2], &[1.0, 1.0, 1.0, 1.0, 0.0, 1e-8, 2e-8, 3e-8]);
    let expected = [2.0, -3.0e8];
    let b: Vec<f64> = (0..4)
        .map(|i| expected[0] + expected[1] * 1e-8 * i as f64)
        .collect();
    let x = values(&run(&Lstsq, &[&a, &real(&[4, 1], &b)]).unwrap());
    assert!((x[0].re - expected[0]).abs() < 1e-6, "{x:?}");
    assert!((x[1].re / expected[1] - 1.0).abs() < 1e-6, "{x:?}");

    let a = real(&[2, 2], &[f64::NAN; 4]);
    let x = values(&run(&Lstsq, &[&a, &real(&[2, 1], &[1.0; 2])]).unwrap());
    assert!(x.iter().all(|x| x.re.is_nan()), "{x:?}");
}

// ----------------------------------------------------------- outer product

fn outer_products<T: Num>() {
    let (a, b) = (noise::<T>(1, 5), noise::<T>(2, 3));
    let expected = Mat::from_fn(5, 3, |i, j| a[i] * b[j]);
    let vectors = |x: &[C]| {
        let n = x.len();
        let layout = |stride, offset| Layout::new(&[n], &[stride], offset).unwrap();
        let conjugated: Vec<C> = x.iter().map(|x| x.conj()).collect();
        [
            (tensor::<T>(&[n], x), false),
            (strided::<T>(layout(3, 1), x), false),
            (strided::<T>(layout(-1, n as isize - 1), x), false),
            (tensor::<T>(&[n], &conjugated), true),
        ]
    };
    for (a, a_conj) in &vectors(&a) {
        for (b, b_conj) in &vectors(&b) {
            let inputs = [input(a, *a_conj), input(b, *b_conj)];
            let y = apply(&Outer, &mut serial(), inputs).unwrap();
            assert_eq!(y.dtype(), T::TYPE);
            mats(&y)[0].near(&expected, 4.0 * T::EPS);
        }
    }
}

#[test]
fn an_outer_product_conjugates_nothing_of_its_own() {
    all_dtypes!(outer_products());
    let a = tensor::<C>(&[2], &[c(1.0, 1.0), c(2.0, -1.0)]);
    let b = tensor::<C>(&[2], &[c(3.0, 2.0), c(0.0, -1.0)]);
    let expected = [c(1.0, 5.0), c(8.0, 1.0), c(1.0, -1.0), c(-1.0, -2.0)];
    assert_eq!(values(&run(&Outer, &[&a, &b]).unwrap()), expected);
}

#[test]
fn an_outer_product_with_an_empty_vector_is_empty() {
    for (m, n) in [(0, 3), (2, 0), (0, 0)] {
        let zeros = |n: usize| real(&[n], &vec![0.0; n]);
        let y = run(&Outer, &[&zeros(m), &zeros(n)]).unwrap();
        assert_eq!(dims(&y), [m, n]);
    }
}

/// Its contract has the combine modes, which the factorisations do not have.
#[test]
fn an_outer_product_updates_a_destination_with_or_without_gaps() {
    let (a, b) = (noise::<C>(1, 4), noise::<C>(2, 3));
    let old = random::<C>(3, 4, 3);
    let inputs = [&tensor::<C>(&[4], &a), &tensor::<C>(&[3], &b)];
    let (alpha, beta) = (c(2.0, -1.0), c(0.5, 3.0));
    let combine = |alpha: C, beta: C| TargetMode::Combine {
        alpha: Coeff {
            re: alpha.re,
            im: alpha.im,
        },
        beta: Coeff {
            re: beta.re,
            im: beta.im,
        },
    };
    for strides in [[1, 4], [1, 6], [3, 1]] {
        for (mode, alpha, beta) in [
            (TargetMode::Overwrite, c(1.0, 0.0), c(0.0, 0.0)),
            (combine(c(1.0, 0.0), c(1.0, 0.0)), c(1.0, 0.0), c(1.0, 0.0)),
            (combine(alpha, beta), alpha, beta),
        ] {
            let layout = Layout::new(&[4, 3], &strides, 0).unwrap();
            let mut y = [strided::<C>(layout, &old.v)];
            let engine = &mut serial();
            run_into_with_modes(&Outer, engine, inputs, &mut y, &[mode]).unwrap();
            let expected = Mat::from_fn(4, 3, |i, j| alpha * a[i] * b[j] + beta * old.at(i, j));
            mats(&y[0])[0].near(&expected, 1e-14);
        }
    }
}

// -------------------------------------------------------- shapes and dtypes

#[test]
fn shapes_that_do_not_fit_are_refused() {
    fn refused(op: &impl Op, shapes: &[&[usize]]) {
        let inputs: Vec<Tensor> = shapes
            .iter()
            .map(|dims| real(dims, &vec![1.0; dims.iter().product()]))
            .collect();
        let result = run(op, &inputs.iter().collect::<Vec<_>>());
        assert!(
            matches!(result, Err(Error::Shape)),
            "{op:?} {shapes:?}: {result:?}"
        );
    }
    // A matrix without elements must be square, too.
    for dims in [
        &[2, 3][..],
        &[3, 2],
        &[0, 3],
        &[3, 0],
        &[2, 3, 0],
        &[2],
        &[],
    ] {
        refused(&Det, &[dims]);
        refused(&Inv, &[dims]);
    }
    refused(&Pinv::default(), &[&[2]]);
    // Wide, vectors, other rows, other batches.
    for (a, b) in [
        (&[2, 3][..], &[2, 1][..]),
        (&[2], &[2, 1]),
        (&[2, 2], &[2]),
        (&[3, 2], &[2, 1]),
        (&[3, 2, 2], &[3, 1]),
        (&[3, 2, 2], &[3, 1, 3]),
    ] {
        refused(&Lstsq, &[a, b]);
    }
    for dims in [&[][..], &[2, 2], &[1, 2, 1]] {
        refused(&Outer, &[dims, &[2]]);
        refused(&Outer, &[&[2], dims]);
    }
    refused(&Lstsq, &[&[2, 2]]);
}

#[test]
fn other_dtypes_and_mixed_ones_are_refused() {
    let unsupported = |result: Result<Tensor, Error>| {
        assert!(matches!(result, Err(Error::Unsupported)), "{result:?}");
    };
    let integers = Tensor::new([1, 1], &[1_i64]).unwrap().into_dyn();
    unsupported(run(&Det, &[&integers]));
    unsupported(run(&Inv, &[&integers]));
    unsupported(run(&Pinv::default(), &[&integers]));
    unsupported(run(&Lstsq, &[&integers, &integers]));
    let empty = Tensor::new([0, 0], &[] as &[i32]).unwrap().into_dyn();
    unsupported(run(&Det, &[&empty]));
    let vector = Tensor::new([1], &[1_i64]).unwrap().into_dyn();
    unsupported(run(&Outer, &[&vector, &vector]));
    let (single, double) = (
        tensor::<f32>(&[1, 1], &[c(1.0, 0.0)]),
        real(&[1, 1], &[1.0]),
    );
    unsupported(run(&Lstsq, &[&single, &double]));
    let (single, double) = (tensor::<f32>(&[1], &[c(1.0, 0.0)]), real(&[1], &[1.0]));
    unsupported(run(&Outer, &[&single, &double]));
    assert_eq!(single.dtype(), DType::F32);
}

/// Each step needs a workspace of its own size. An engine that starts without
/// any scratch grows it until all fit, and the results do not depend on that.
#[test]
fn a_cold_engine_finds_the_workspace_of_every_step() {
    for (m, n, nrhs) in [(2, 1, 40), (40, 40, 1), (65, 3, 70), (70, 60, 2)] {
        let a = single::<f64>(&random::<f64>(1, m, n));
        let b = single::<f64>(&random::<f64>(2, m, nrhs));
        let mut warm = serial();
        let big = single::<f64>(&random::<f64>(3, 100, 100));
        drop(apply(&Pinv::default(), &mut warm, [&big]).unwrap());
        let expected = apply_outputs(&Lstsq, &mut warm, [&a, &b]).unwrap();
        let x = apply_outputs(&Lstsq, &mut serial(), [&a, &b]).unwrap();
        assert_eq!(bits(&x[0]), bits(&expected[0]), "{m} {n} {nrhs}");
    }
}
