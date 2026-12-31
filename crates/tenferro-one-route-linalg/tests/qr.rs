//! QR, and QR with column pivoting.

mod common;

use common::{
    c, dims, input, linalg_error, mats, noise, random, single, stacked, tensor, values, views, Mat,
    Num, C,
};
use num_complex::Complex32;
use tenferro_core::{
    op::{apply_outputs, Error},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{LinalgError, Qr, QrGauge, RankRevealingQr};

const POSITIVE: Qr = Qr {
    gauge: QrGauge::PositiveDiagonal,
};

fn check<T: Num>(gauge: QrGauge, a: &Mat, q: &Mat, r: &Mat) {
    let tolerance = 40.0 * T::EPS;
    q.orthonormal(tolerance);
    q.dot(r).near(a, tolerance * a.norm().max(1.0));
    for j in 0..r.n {
        assert!((j + 1..r.m).all(|i| r.at(i, j) == c(0.0, 0.0)));
    }
    if gauge == QrGauge::PositiveDiagonal {
        // Exactly real, and never negative.
        assert!((0..r.m).all(|i| r.at(i, i).im == 0.0 && r.at(i, i).re >= 0.0));
    }
}

fn every_shape_and_layout<T: Num>() {
    let mut engine = serial();
    for (m, n) in [(1, 1), (4, 4), (5, 2), (2, 5)] {
        let a: Vec<Mat> = (0..3).map(|b| random::<T>(b, m, n)).collect();
        let all: Vec<C> = a.iter().flat_map(|a| a.v.clone()).collect();
        for (_, x, conj) in views::<T>(&[m, n, 3], &all) {
            for gauge in [QrGauge::Raw, QrGauge::PositiveDiagonal] {
                let y = apply_outputs(&Qr { gauge }, &mut engine, [input(&x, conj)]).unwrap();
                let (q, r) = (mats(&y[0]), mats(&y[1]));
                for (b, a) in a.iter().enumerate() {
                    check::<T>(gauge, a, &q[b], &r[b]);
                }
                let op = RankRevealingQr {
                    gauge,
                    ..Default::default()
                };
                let y = apply_outputs(&op, &mut engine, [input(&x, conj)]).unwrap();
                let (q, r, p) = (mats(&y[0]), mats(&y[1]), values(&y[2]));
                assert_eq!(values(&y[3]), [c(m.min(n) as f64, 0.0); 3]);
                for (b, a) in a.iter().enumerate() {
                    let pivoted = Mat::from_fn(m, n, |i, j| a.at(i, p[b * n + j].re as usize));
                    check::<T>(gauge, &pivoted, &q[b], &r[b]);
                    // Pivoting puts the diagonal in order.
                    let d: Vec<f64> = (0..m.min(n)).map(|i| r[b].at(i, i).norm()).collect();
                    let sorted = d.windows(2).all(|d| d[1] <= d[0] * (1.0 + 100.0 * T::EPS));
                    assert!(sorted, "{d:?}");
                }
            }
        }
    }
}

#[test]
fn qr_reconstructs_every_matrix_in_every_layout() {
    all_dtypes!(every_shape_and_layout());
}

/// `q` and `r` of a matrix with one row, whose `r` is the row up to a phase.
fn one_row<T: Num>(row: &[C]) -> (C, Vec<C>) {
    let a = tensor::<T>(&[1, row.len()], row);
    let y = apply_outputs(&POSITIVE, &mut serial(), [&a]).unwrap();
    (values(&y[0])[0], values(&y[1]))
}

/// The edge rows of the rule that the owner chose (#3453): a finite entry is
/// never lost, and a phase is never zero. CUDA follows later
/// (t4a-cuda-kernels#92); until then only the host has these values.
fn edges_of_the_positive_gauge<T: Num>(max: f64, subnormal: f64) {
    let inf = f64::INFINITY;
    for (entry, q, r) in [
        (0.0, 1.0, 0.0),
        (-0.0, 1.0, 0.0),
        (-3.0, -1.0, 3.0),
        (-max, -1.0, max),
        (subnormal, 1.0, subnormal),
        (-subnormal, -1.0, subnormal),
        (inf, 1.0, inf),
        (-inf, -1.0, inf),
    ] {
        let (phase, row) = one_row::<T>(&[c(entry, 0.0), c(2.0, 0.0)]);
        assert_eq!((phase, row[0]), (c(q, 0.0), c(r, 0.0)), "{entry:e}");
        // No negative zero, and the finite rest of the row stays finite.
        assert!(row[0].re.is_sign_positive(), "{entry:e}");
        assert_eq!(row[1], c(2.0 * q, 0.0), "{entry:e}");
    }
    let (phase, row) = one_row::<T>(&[c(f64::NAN, 0.0), c(2.0, 0.0)]);
    assert_eq!((phase, row[1]), (c(1.0, 0.0), c(2.0, 0.0)));
    assert!(row[0].re.is_nan());
}

#[test]
fn the_positive_gauge_has_its_edge_values() {
    let (max, small) = (f32::MAX as f64, f32::from_bits(1) as f64);
    edges_of_the_positive_gauge::<f32>(max, small);
    edges_of_the_positive_gauge::<Complex32>(max, small);
    edges_of_the_positive_gauge::<f64>(f64::MAX, f64::from_bits(1));
    edges_of_the_positive_gauge::<C>(f64::MAX, f64::from_bits(1));
}

fn complex_edges_of_the_positive_gauge<T: Num>(max: f64) {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    // The magnitude overflows, but the entry is finite: the phase is right.
    let (phase, row) = one_row::<T>(&[c(max, max), c(2.0, 0.0)]);
    assert!((phase - c(half, half)).norm() <= 4.0 * T::EPS, "{phase}");
    assert_eq!(row[0], c(f64::INFINITY, 0.0));
    let expected = c(2.0 * half, -2.0 * half);
    assert!((row[1] - expected).norm() <= 8.0 * T::EPS, "{}", row[1]);
    // An entry off the real axis that is not finite has phase one.
    for entry in [c(f64::INFINITY, 1.0), c(1.0, f64::NAN)] {
        let (phase, row) = one_row::<T>(&[entry, c(2.0, 0.0)]);
        assert_eq!((phase, row[1]), (c(1.0, 0.0), c(2.0, 0.0)));
        assert!(!row[0].re.is_finite() || !row[0].im.is_finite());
    }
    let (phase, row) = one_row::<T>(&[c(3.0, 4.0)]);
    assert!((phase - c(0.6, 0.8)).norm() <= 4.0 * T::EPS);
    assert!((row[0] - c(5.0, 0.0)).norm() <= 20.0 * T::EPS && row[0].im == 0.0);
}

#[test]
fn the_positive_gauge_keeps_the_phase_of_a_magnitude_that_overflows() {
    complex_edges_of_the_positive_gauge::<Complex32>(f32::MAX as f64);
    complex_edges_of_the_positive_gauge::<C>(f64::MAX);
}

fn ranks<T: Num>() {
    let mut engine = serial();
    let two = random::<T>(1, 5, 2).dot(&random::<T>(2, 2, 4));
    let items = [
        two,
        random::<T>(3, 5, 4),
        Mat::from_fn(5, 4, |_, _| c(0.0, 0.0)),
    ];
    let a = stacked::<T>(&items);
    let rank = |engine: &mut _, rtol, atol| -> Vec<f64> {
        let op = RankRevealingQr {
            rtol,
            atol,
            ..Default::default()
        };
        let y = apply_outputs(&op, engine, [&a]).unwrap();
        assert_eq!((dims(&y[2]), dims(&y[3])), (&[4, 3][..], &[3][..]));
        values(&y[3]).iter().map(|x| x.re).collect()
    };
    assert_eq!(rank(&mut engine, 100.0 * T::EPS, 0.0), [2.0, 4.0, 0.0]);
    // Nothing exceeds the absolute threshold, or the first entry itself.
    assert_eq!(rank(&mut engine, 0.0, 1e6), [0.0; 3]);
    assert_eq!(rank(&mut engine, 1.0, 0.0), [0.0; 3]);
}

#[test]
fn the_rank_follows_both_tolerances() {
    all_dtypes!(ranks());
}

#[test]
fn the_rank_of_huge_and_tiny_matrices_does_not_overflow() {
    for scale in [1e-300, 1e300] {
        let a = Mat::from_fn(2, 2, |i, j| c([[1.0, 2.0], [2.0, 4.0]][i][j] * scale, 0.0));
        let op = RankRevealingQr {
            rtol: 1e-12,
            ..Default::default()
        };
        let y = apply_outputs(&op, &mut serial(), [&single::<f64>(&a)]).unwrap();
        assert_eq!(values(&y[3]), [c(1.0, 0.0)], "{scale:e}");
    }
}

fn empty<T: Num>() {
    let mut engine = serial();
    for shape in [[3, 0, 2], [0, 3, 2], [0, 0, 2], [3, 2, 0]] {
        let [m, n, batch] = shape;
        let k = m.min(n);
        let a = tensor::<T>(&shape, &[]);
        let y = apply_outputs(&POSITIVE, &mut engine, [&a]).unwrap();
        assert_eq!(
            (dims(&y[0]), dims(&y[1])),
            (&[m, k, batch][..], &[k, n, batch][..])
        );
        let y = apply_outputs(&RankRevealingQr::default(), &mut engine, [&a]).unwrap();
        let identity: Vec<C> = (0..n * batch).map(|i| c((i % n) as f64, 0.0)).collect();
        assert_eq!(values(&y[2]), identity);
        assert_eq!(values(&y[3]), vec![c(0.0, 0.0); batch]);
    }
}

#[test]
fn matrices_without_elements_have_rank_zero() {
    all_dtypes!(empty());
}

fn not_finite<T: Num>() {
    let mut engine = serial();
    let mut bad = random::<T>(5, 3, 3);
    bad.v[4] = c(f64::INFINITY, 0.0);
    let batch = stacked::<T>(&[random::<T>(4, 3, 3), bad]);
    let op = RankRevealingQr::default();
    let failure = linalg_error(apply_outputs(&op, &mut engine, [&batch]));
    let expected = matches!(failure, LinalgError::NonFinite { role: "input", .. });
    assert!(expected, "{failure:?}");
    let good = single::<T>(&random::<T>(4, 3, 3));
    assert!(apply_outputs(&op, &mut engine, [&good]).is_ok());
}

#[test]
fn an_element_that_is_not_finite_has_no_rank() {
    all_dtypes!(not_finite());
}

#[test]
fn wrong_operands_are_refused_before_anything_runs() {
    let mut engine = serial();
    let integers = Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap();
    let vector = Tensor::new([2], &[1.0, 2.0]).unwrap();
    let pivoted = RankRevealingQr::default();
    let results = [
        apply_outputs(&POSITIVE, &mut engine, [&integers]),
        apply_outputs(&pivoted, &mut engine, [&integers]),
    ];
    assert!(results.iter().all(|y| matches!(y, Err(Error::Unsupported))));
    let a = tensor::<f64>(&[2, 2], &noise::<f64>(0, 4));
    let results = [
        apply_outputs(&POSITIVE, &mut engine, [&vector]),
        apply_outputs(&pivoted, &mut engine, [&vector]),
    ];
    assert!(results.iter().all(|y| matches!(y, Err(Error::Shape))));
    let results = [
        apply_outputs(&POSITIVE, &mut engine, [&a, &a]),
        apply_outputs(&pivoted, &mut engine, [&a, &a]),
    ];
    assert!(results.iter().all(|y| matches!(y, Err(Error::Shape))));
    for (rtol, atol) in [(-1.0, 0.0), (0.0, f64::NAN), (f64::INFINITY, 0.0)] {
        let op = RankRevealingQr {
            rtol,
            atol,
            ..Default::default()
        };
        let failure = linalg_error(apply_outputs(&op, &mut engine, [&a]));
        assert!(matches!(failure, LinalgError::InvalidArgument { .. }));
    }
}
