//! SVD and the eigendecomposition of Hermitian matrices.

mod common;

use common::{
    bits, c, dims, input, linalg_error, mats, noise, random, single, stacked, tensor, values,
    views, Mat, Num, C,
};
use tenferro_core::{
    op::{apply, apply_outputs, Error},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{
    Eigh, Eigvalsh, LinalgError, Svd, SvdShape, Svdvals, Uplo, VectorGauge,
};

const FULL: Svd = Svd {
    shape: SvdShape::Full,
    gauge: VectorGauge::Raw,
};

/// Checks the factors of every matrix, and that the singular values are sorted.
fn check_svd<T: Num>(op: Svd, a: &[Mat], y: &[Tensor], context: &str) {
    let tolerance = 40.0 * T::EPS;
    let (us, ss, vhs) = (mats(&y[0]), values(&y[1]), mats(&y[2]));
    for (b, a) in a.iter().enumerate() {
        let k = a.m.min(a.n);
        let (u, vh, s) = (&us[b], &vhs[b], &ss[b * k..(b + 1) * k]);
        assert!(s.iter().all(|x| x.re >= 0.0 && x.im == 0.0), "{context}");
        assert!(s.windows(2).all(|s| s[0].re >= s[1].re), "{context}");
        u.orthonormal(tolerance);
        vh.h().orthonormal(tolerance);
        if op.shape == SvdShape::Full {
            assert_eq!((u.n, vh.m), (a.m, a.n), "{context}");
        }
        let product = u.columns(0..k).dot(&Mat::diag(s));
        let vh = vh.t().columns(0..k).t();
        product.dot(&vh).near(a, tolerance * a.norm().max(1.0));
        if op.gauge == VectorGauge::CanonicalPivot {
            assert_pivots(u, tolerance);
        }
    }
}

/// The first entry of largest magnitude in every column is real and positive.
fn assert_pivots(vectors: &Mat, tolerance: f64) {
    for j in 0..vectors.n {
        let column = &vectors.v[j * vectors.m..(j + 1) * vectors.m];
        let largest = column.iter().map(|x| x.norm()).fold(0.0, f64::max);
        // Rounding may exchange two entries of the same magnitude.
        let pivot = column
            .iter()
            .any(|x| x.norm() >= largest - tolerance && x.re > 0.0 && x.im.abs() <= tolerance);
        assert!(pivot, "column {j}: {column:?}");
    }
}

fn svd_of_every_shape_and_layout<T: Num>() {
    let mut engine = serial();
    let canonical = Svd {
        gauge: VectorGauge::CanonicalPivot,
        ..Default::default()
    };
    for (m, n) in [(1, 1), (3, 3), (5, 2), (2, 5)] {
        let a: Vec<Mat> = (0..3).map(|b| random::<T>(b, m, n)).collect();
        let all: Vec<C> = a.iter().flat_map(|a| a.v.clone()).collect();
        for (name, x, conj) in views::<T>(&[m, n, 3], &all) {
            let context = format!("{:?} {m}x{n} {name}", T::TYPE);
            for op in [Svd::default(), canonical, FULL] {
                let y = apply_outputs(&op, &mut engine, [input(&x, conj)]).unwrap();
                check_svd::<T>(op, &a, &y, &context);
            }
            let y = apply_outputs(&Svd::default(), &mut engine, [input(&x, conj)]).unwrap();
            let s = apply(&Svdvals, &mut engine, [input(&x, conj)]).unwrap();
            assert_eq!((s.dtype(), dims(&s)), (y[1].dtype(), dims(&y[1])));
            for (a, b) in values(&s).iter().zip(values(&y[1])) {
                assert!((a - b).norm() <= 40.0 * T::EPS, "{context}");
            }
        }
    }
}

#[test]
fn svd_reconstructs_every_matrix_in_every_layout() {
    all_dtypes!(svd_of_every_shape_and_layout());
}

/// Hermitian matrices with a diagonal that is exactly real.
fn hermitian<T: Num>(seed: u64, n: usize) -> Mat {
    let a = random::<T>(seed, n, n);
    let h = a.h();
    Mat::from_fn(n, n, |i, j| (a.at(i, j) + h.at(i, j)) * 0.5)
}

/// The matrix with NaN in the triangle that must not be read.
fn one_triangle(a: &Mat, uplo: Uplo) -> Mat {
    Mat::from_fn(a.m, a.n, |i, j| {
        let other = match uplo {
            Uplo::Lower => i < j,
            Uplo::Upper => i > j,
        };
        if other {
            c(f64::NAN, f64::NAN)
        } else {
            a.at(i, j)
        }
    })
}

fn eigh_of_every_layout<T: Num>() {
    let mut engine = serial();
    let tolerance = 60.0 * T::EPS;
    for n in [1, 2, 5] {
        let a: Vec<Mat> = (0..3).map(|b| hermitian::<T>(b, n)).collect();
        for uplo in [Uplo::Lower, Uplo::Upper] {
            let all: Vec<C> = a.iter().flat_map(|a| one_triangle(a, uplo).v).collect();
            for (name, x, conj) in views::<T>(&[n, n, 3], &all) {
                for gauge in [VectorGauge::Raw, VectorGauge::CanonicalPivot] {
                    let op = Eigh { uplo, gauge };
                    let y = apply_outputs(&op, &mut engine, [input(&x, conj)]).unwrap();
                    let op = Eigvalsh { uplo };
                    let only = apply(&op, &mut engine, [input(&x, conj)]).unwrap();
                    let (w, only) = (values(&y[0]), values(&only));
                    for (b, v) in mats(&y[1]).iter().enumerate() {
                        let (w, only) = (&w[b * n..(b + 1) * n], &only[b * n..(b + 1) * n]);
                        assert!(w.windows(2).all(|w| w[0].re <= w[1].re), "{name}");
                        v.orthonormal(tolerance);
                        v.dot(&Mat::diag(w)).dot(&v.h()).near(&a[b], tolerance);
                        Mat::diag(only).near(&Mat::diag(w), tolerance);
                        if gauge == VectorGauge::CanonicalPivot {
                            assert_pivots(v, tolerance);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn eigh_reads_one_triangle_in_every_layout() {
    all_dtypes!(eigh_of_every_layout());
}

fn known_values<T: Num>() {
    let mut engine = serial();
    let near = |x: &Tensor, expected: &[f64]| {
        let x = values(x);
        assert_eq!(x.len(), expected.len());
        for (x, y) in x.iter().zip(expected) {
            assert!((x - y).norm() <= 20.0 * T::EPS, "{x} {y}");
        }
    };
    let real = |v: &[f64]| -> Vec<C> { v.iter().map(|&x| c(x, 0.0)).collect() };
    // A rank of one, and a matrix of zeros in the same batch.
    let a = tensor::<T>(&[2, 2, 2], &real(&[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]));
    let y = apply_outputs(&Svd::default(), &mut engine, [&a]).unwrap();
    near(&y[1], &[2.0, 0.0, 0.0, 0.0]);
    let y = apply_outputs(&Eigh::default(), &mut engine, [&a]).unwrap();
    near(&y[0], &[0.0, 2.0, 0.0, 0.0]);
    let expected = if T::EPS > 1e-10 {
        DType::F32
    } else {
        DType::F64
    };
    assert_eq!((y[0].dtype(), y[1].dtype()), (expected, T::TYPE));
}

#[test]
fn a_singular_matrix_has_its_known_values_in_the_real_dtype() {
    all_dtypes!(known_values());
}

#[test]
fn the_canonical_gauge_does_not_depend_on_the_phase_of_the_input_vectors() {
    // `d a d^H` has the singular vectors of `a` with other phases, and the same
    // gauge of the left ones up to `d`.
    let mut engine = serial();
    let op = Svd {
        gauge: VectorGauge::CanonicalPivot,
        ..Default::default()
    };
    let a = random::<C>(3, 4, 3);
    let turned = Mat::from_fn(4, 3, |i, j| -a.at(i, j));
    let first = apply_outputs(&op, &mut engine, [&single::<C>(&a)]).unwrap();
    let second = apply_outputs(&op, &mut engine, [&single::<C>(&turned)]).unwrap();
    mats(&first[0])[0].near(&mats(&second[0])[0], 1e-12);
}

fn empty<T: Num>() {
    let mut engine = serial();
    for shape in [[3, 0, 2], [0, 3, 2], [0, 0, 2], [3, 2, 0]] {
        let [m, n, batch] = shape;
        let k = m.min(n);
        let a = tensor::<T>(&shape, &[]);
        let thin = apply_outputs(&Svd::default(), &mut engine, [&a]).unwrap();
        assert_eq!(dims(&thin[0]), [m, k, batch]);
        assert_eq!(dims(&thin[1]), [k, batch]);
        assert_eq!(dims(&thin[2]), [k, n, batch]);
        let full = apply_outputs(&FULL, &mut engine, [&a]).unwrap();
        assert_eq!(mats(&full[0]), vec![Mat::eye(m); batch]);
        assert_eq!(mats(&full[2]), vec![Mat::eye(n); batch]);
        let s = apply(&Svdvals, &mut engine, [&a]).unwrap();
        assert_eq!(dims(&s), [k, batch]);
    }
    for shape in [[0, 0, 2], [2, 2, 0]] {
        let a = tensor::<T>(&shape, &[]);
        let y = apply_outputs(&Eigh::default(), &mut engine, [&a]).unwrap();
        assert_eq!((dims(&y[0]), dims(&y[1])), (&shape[1..], &shape[..]));
        let w = apply(&Eigvalsh::default(), &mut engine, [&a]).unwrap();
        assert_eq!(dims(&w), &shape[1..]);
    }
}

#[test]
fn matrices_without_elements_have_factors() {
    all_dtypes!(empty());
}

fn not_finite<T: Num>() {
    let mut engine = serial();
    let good = hermitian::<T>(1, 3);
    let mut bad = good.clone();
    bad.v[1] = c(f64::NAN, 0.0);
    bad.v[3] = c(f64::NAN, 0.0);
    // One bad matrix of a batch fails the call.
    let batch = stacked::<T>(&[good.clone(), bad]);
    let failures = [
        linalg_error(apply_outputs(&Svd::default(), &mut engine, [&batch])),
        linalg_error(apply(&Svdvals, &mut engine, [&batch])),
        linalg_error(apply_outputs(&Eigh::default(), &mut engine, [&batch])),
        linalg_error(apply(&Eigvalsh::default(), &mut engine, [&batch])),
    ];
    for failure in failures {
        let numerical = matches!(
            failure,
            LinalgError::NonConvergence { .. } | LinalgError::NonFinite { .. }
        );
        assert!(numerical, "{failure:?}");
    }
    // The engine is as good as before (E5).
    let x = single::<T>(&good);
    let after = apply_outputs(&Svd::default(), &mut engine, [&x]).unwrap();
    let fresh = apply_outputs(&Svd::default(), &mut serial(), [&x]).unwrap();
    assert_eq!(bits(&after[1]), bits(&fresh[1]));
}

#[test]
fn a_matrix_that_is_not_finite_fails_and_leaves_the_engine_usable() {
    all_dtypes!(not_finite());
}

#[test]
fn wrong_operands_are_refused_before_anything_runs() {
    let mut engine = serial();
    let integers = Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap();
    let vector = Tensor::new([2], &[1.0, 2.0]).unwrap();
    let wide = tensor::<f64>(&[2, 3], &noise::<f64>(0, 6));
    macro_rules! refuses {
        ($op:expr, $x:expr, $error:pat) => {
            assert!(matches!(apply_outputs($op, &mut engine, [$x]), Err($error)));
        };
    }
    refuses!(&Svd::default(), &integers, Error::Unsupported);
    refuses!(&Svdvals, &integers, Error::Unsupported);
    refuses!(&Eigh::default(), &integers, Error::Unsupported);
    refuses!(&Eigvalsh::default(), &integers, Error::Unsupported);
    refuses!(&Svd::default(), &vector, Error::Shape);
    refuses!(&Eigh::default(), &wide, Error::Shape);
    refuses!(&Eigvalsh::default(), &wide, Error::Shape);
    // The full factors have no canonical gauge.
    let op = Svd {
        gauge: VectorGauge::CanonicalPivot,
        ..FULL
    };
    refuses!(&op, &wide, Error::Unsupported);
    let two = apply_outputs(&Svd::default(), &mut engine, [&wide, &wide]);
    assert!(matches!(two, Err(Error::Shape)));
}
