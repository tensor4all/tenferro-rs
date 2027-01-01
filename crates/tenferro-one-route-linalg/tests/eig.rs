//! Eigenvalues and eigenvectors of general matrices.

mod common;

use common::{
    bits, c, dims, input, linalg_error, mats, noise, random, single, stacked, tensor, values,
    views, Mat, Num, C,
};
use num_complex::Complex32;
use tenferro_core::{
    op::{apply, apply_outputs, run_into, Error, Op},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::{engine, serial};
use tenferro_one_route_linalg::{Eig, Eigvals, LinalgError};

fn complex<T: Num>() -> DType {
    if T::EPS > 1e-10 {
        DType::C32
    } else {
        DType::C64
    }
}

/// Every column has the norm one.
#[track_caller]
fn assert_unit(v: &Mat, tolerance: f64) {
    for j in 0..v.n {
        let norm = v
            .columns(j..j + 1)
            .v
            .iter()
            .map(|x| x.norm_sqr())
            .sum::<f64>();
        assert!((norm.sqrt() - 1.0).abs() <= tolerance, "column {j}: {norm}");
    }
}

/// `a v = v diag(w)` with columns of norm one.
#[track_caller]
fn assert_pairs(a: &Mat, w: &[C], v: &Mat, tolerance: f64) {
    assert_eq!((w.len(), v.m, v.n), (a.n, a.n, a.n));
    assert_unit(v, tolerance);
    a.dot(v)
        .near(&v.dot(&Mat::diag(w)), tolerance * a.norm().max(1.0));
}

/// The same numbers in any order: that of the provider is not a contract.
#[track_caller]
fn assert_same_spectrum(actual: &[C], expected: &[C], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    let mut left = expected.to_vec();
    for x in actual {
        let found = left.iter().position(|y| (x - y).norm() <= tolerance);
        let at = found.unwrap_or_else(|| panic!("{x} is not in {expected:?}"));
        left.swap_remove(at);
    }
}

fn eig(a: &Tensor) -> (Vec<C>, Vec<Mat>) {
    let y = apply_outputs(&Eig, &mut serial(), [a]).unwrap();
    (values(&y[0]), mats(&y[1]))
}

fn eig_of_every_layout<T: Num>() {
    let mut engine = serial();
    let tolerance = 80.0 * T::EPS;
    for n in [1, 2, 4, 7] {
        let a: Vec<Mat> = (0..3).map(|b| random::<T>(b + 11, n, n)).collect();
        let all: Vec<C> = a.iter().flat_map(|a| a.v.clone()).collect();
        for (name, x, conj) in views::<T>(&[n, n, 3], &all) {
            let before = bits(&x);
            let y = apply_outputs(&Eig, &mut engine, [input(&x, conj)]).unwrap();
            let only = apply(&Eigvals, &mut engine, [input(&x, conj)]).unwrap();
            for y in [&y[0], &y[1], &only] {
                assert_eq!(y.dtype(), complex::<T>(), "{name}");
            }
            assert_eq!((dims(&y[0]), dims(&y[1])), (&[n, 3][..], &[n, n, 3][..]));
            assert_eq!(dims(&only), [n, 3]);
            let (w, only) = (values(&y[0]), values(&only));
            for (b, v) in mats(&y[1]).iter().enumerate() {
                let (w, only) = (&w[b * n..(b + 1) * n], &only[b * n..(b + 1) * n]);
                assert_pairs(&a[b], w, v, tolerance);
                // An eigenvalue is less well determined than the residual.
                assert_same_spectrum(only, w, 10.0 * tolerance);
                let trace: C = (0..n).map(|i| a[b].at(i, i)).sum();
                let sum: C = w.iter().sum();
                assert!((trace - sum).norm() <= tolerance, "{name}: {trace} {sum}");
            }
            assert_eq!(bits(&x), before, "{name}: the operand changed");
        }
    }
}

#[test]
fn eigenpairs_satisfy_their_equation_in_every_layout() {
    all_dtypes!(eig_of_every_layout());
}

/// A rotation by 90 degrees.
#[test]
fn a_rotation_has_the_eigenvalues_plus_and_minus_i() {
    fn check<T: Num>(tolerance: f64) {
        let data = [0.0, 1.0, -1.0, 0.0];
        let v = data.iter().map(|&x| c(x, 0.0)).collect();
        let a = Mat { m: 2, n: 2, v };
        let (w, v) = eig(&single::<T>(&a));
        assert_pairs(&a, &w, &v[0], tolerance);
        assert_same_spectrum(&w, &[c(0.0, 1.0), c(0.0, -1.0)], tolerance);
    }
    check::<f32>(1e-6);
    check::<f64>(1e-14);
}

/// `1 + 2i`, `1 - 2i` from a real block, next to the eigenvalue 3.
fn conjugate_pairs<T: Num>() {
    let real = |d: &[f64]| d.iter().map(|&x| c(x, 0.0)).collect::<Vec<_>>();
    let a = Mat {
        m: 3,
        n: 3,
        v: real(&[1.0, 2.0, 0.0, -2.0, 1.0, 0.0, 0.0, 0.0, 3.0]),
    };
    let x = single::<T>(&a);
    let tolerance = 45.0 * T::EPS;
    let (w, v) = eig(&x);
    assert_pairs(&a, &w, &v[0], tolerance);
    let expected = [c(1.0, 2.0), c(1.0, -2.0), c(3.0, 0.0)];
    assert_same_spectrum(&w, &expected, tolerance);
    let only = values(&apply(&Eigvals, &mut serial(), [&x]).unwrap());
    assert_same_spectrum(&only, &expected, tolerance);
    if T::COMPLEX {
        return;
    }
    for w in [&w, &only] {
        // The pair is next to each other and exactly conjugate, and the real
        // eigenvalue exactly real.
        let first = w.iter().position(|w| w.im > 0.0).unwrap();
        assert_eq!(w[first + 1], w[first].conj());
        assert_eq!(w.iter().filter(|w| w.im == 0.0).count(), 1);
    }
    let first = w.iter().position(|w| w.im > 0.0).unwrap();
    let (x, y) = (
        v[0].columns(first..first + 1),
        v[0].columns(first + 1..first + 2),
    );
    assert_eq!(x.conj(), y);
}

#[test]
fn a_real_matrix_has_conjugate_pairs_side_by_side() {
    all_dtypes!(conjugate_pairs());
}

fn diagonal<T: Num>() {
    let a = single::<T>(&Mat::diag(&[c(1.0, 0.0), c(3.0, 0.0)]));
    for w in [
        eig(&a).0,
        values(&apply(&Eigvals, &mut serial(), [&a]).unwrap()),
    ] {
        assert_same_spectrum(&w, &[c(1.0, 0.0), c(3.0, 0.0)], 0.0);
    }
}

#[test]
fn the_eigenvalues_of_a_diagonal_matrix_are_its_elements() {
    all_dtypes!(diagonal());
}

/// A rotation by a tiny angle still has a pair that is not real, and a nilpotent
/// matrix the eigenvalue zero.
#[test]
fn tiny_imaginary_parts_and_nilpotent_matrices_keep_their_eigenvalues() {
    fn check<T: Num>(a: [f64; 4], expected: [C; 2], tolerance: f64) {
        let a = Mat {
            m: 2,
            n: 2,
            v: a.map(|x| c(x, 0.0)).to_vec(),
        };
        let x = single::<T>(&a);
        let (w, v) = eig(&x);
        assert_pairs(&a, &w, &v[0], 80.0 * T::EPS);
        let only = values(&apply(&Eigvals, &mut serial(), [&x]).unwrap());
        assert_same_spectrum(&w, &expected, tolerance);
        assert_same_spectrum(&only, &expected, tolerance);
    }
    let pair = |re: f64, im: f64| [c(re, im), c(re, -im)];
    check::<f32>([0.0, -1e-7, 1e-7, 0.0], pair(0.0, 1e-7), 1e-12);
    let im = 6.0_f64.sqrt();
    let scaled = |s: f64| [s, -3.0 * s, 2.0 * s, s];
    check::<f32>(scaled(1e-8), pair(1e-8, im * 1e-8), 1e-13);
    check::<f64>(scaled(1e-17), pair(1e-17, im * 1e-17), 1e-30);
    // An error `e` of the elements moves a double eigenvalue by `sqrt(e)`.
    check::<f64>([-1.0, -1.0, 1.0, 1.0], pair(0.0, 0.0), 1e-7);
}

/// A matrix that cannot be diagonalised gives unit columns or a typed failure,
/// but never a NaN.
#[test]
fn a_defective_matrix_has_unit_columns_or_a_typed_failure() {
    let a = tensor::<f64>(&[2, 2], &[1.0, 1.0, 0.0, 1.0].map(|x| c(x, 0.0)));
    match apply_outputs(&Eig, &mut serial(), [&a]) {
        Ok(y) => assert_unit(&mats(&y[1])[0], 1e-12),
        Err(error) => assert!(matches!(
            linalg_error::<()>(Err(error)),
            LinalgError::NonFinite { op: "eig", .. }
        )),
    }
}

/// The components of one eigenvector are far apart, and their squares leave the
/// range of the type.
fn far_apart<T: Num>(large: f64) {
    let a = Mat {
        m: 2,
        n: 2,
        v: vec![c(1.0, 0.0), c(0.0, 0.0), c(large, 0.0), c(2.0, 0.0)],
    };
    let (w, v) = eig(&single::<T>(&a));
    assert_same_spectrum(&w, &[c(1.0, 0.0), c(2.0, 0.0)], 10.0 * T::EPS);
    assert!(v[0].v.iter().all(|x| x.re.is_finite() && x.im.is_finite()));
    assert_unit(&v[0], 10.0 * T::EPS);
}

#[test]
fn eigenvectors_with_huge_and_tiny_components_are_normalised() {
    far_apart::<f32>(1e30);
    far_apart::<Complex32>(1e30);
    far_apart::<f64>(1e200);
    far_apart::<C>(1e200);
}

/// The eigensolver has unit columns up to rounding already. That is not in its
/// contract, so the op normalises them, which changes the last bits only.
#[test]
fn eigenvectors_have_the_gauge_of_the_provider() {
    use tcontract_exec::Exec;
    use tlinalg::{eig::eig, gauge::normalize_eig_vectors, Op::Eig as Provider};

    let mut changed = false;
    for seed in 0..8 {
        let a = random::<f64>(seed, 6, 6);
        let data: Vec<f64> = a.v.iter().map(|x| x.re).collect();
        let raw = strided_view::RawStridedRef::new(&data, &[6, 6], &[1, 6], 0).unwrap();
        let (mut w, mut v, exec) = (Vec::new(), Vec::<C>::new(), &mut Exec::serial());
        eig(Provider, raw, &mut w, &mut v, exec).unwrap();
        let before = v.clone();
        normalize_eig_vectors(Provider, &mut v, 6, 1, exec).unwrap();
        changed |= v != before;
        let y = apply_outputs(&Eig, &mut serial(), [&single::<f64>(&a)]).unwrap();
        assert_eq!((values(&y[0]), values(&y[1])), (w, v));
    }
    assert!(changed, "no matrix here shows the normalisation");
}

fn empty<T: Num>() {
    for shape in [[0, 0, 2], [2, 2, 0]] {
        let a = tensor::<T>(&shape, &[]);
        let y = apply_outputs(&Eig, &mut serial(), [&a]).unwrap();
        assert_eq!((dims(&y[0]), dims(&y[1])), (&shape[1..], &shape[..]));
        let w = apply(&Eigvals, &mut serial(), [&a]).unwrap();
        assert_eq!(dims(&w), &shape[1..]);
        for y in [&y[0], &y[1], &w] {
            assert_eq!(y.dtype(), complex::<T>());
        }
    }
    let y = apply_outputs(&Eig, &mut serial(), [&tensor::<T>(&[0, 0], &[])]).unwrap();
    assert_eq!((dims(&y[0]), dims(&y[1])), (&[0][..], &[0, 0][..]));
}

#[test]
fn matrices_without_elements_have_empty_complex_outputs() {
    all_dtypes!(empty());
}

fn not_finite<T: Num>() {
    let mut engine = serial();
    let good = Mat::diag(&[c(1.0, 0.0), c(2.0, 0.0)]);
    let bad = Mat::from_fn(2, 2, |_, _| c(f64::NAN, 0.0));
    let one = Mat::from_fn(2, 2, |i, j| match (i, j) {
        (0, 0) => c(f64::NAN, 0.0),
        _ => good.at(i, j) * 0.5,
    });
    // One bad matrix of a batch fails the call, also the last one.
    for a in [
        stacked::<T>(&[good.clone(), bad.clone()]),
        single::<T>(&bad),
        single::<T>(&one),
    ] {
        for (failure, op) in [
            (linalg_error(apply_outputs(&Eig, &mut engine, [&a])), "eig"),
            (
                linalg_error(apply(&Eigvals, &mut engine, [&a])),
                "eig_values",
            ),
        ] {
            let (LinalgError::NonConvergence { op: name }
            | LinalgError::NonFinite { op: name, .. }) = failure
            else {
                panic!("{failure:?}");
            };
            assert_eq!(name, op);
        }
    }
    // The engine is as good as before (E5).
    let x = single::<T>(&random::<T>(1, 3, 3));
    let after = apply_outputs(&Eig, &mut engine, [&x]).unwrap();
    let fresh = apply_outputs(&Eig, &mut serial(), [&x]).unwrap();
    for (after, fresh) in after.iter().zip(&fresh) {
        assert_eq!(bits(after), bits(fresh));
    }
}

#[test]
fn a_matrix_that_is_not_finite_fails_and_leaves_the_engine_usable() {
    all_dtypes!(not_finite());
}

#[test]
fn wrong_operands_are_refused_before_anything_runs() {
    fn check(op: &impl Op) {
        let run = |x: &[&Tensor]| apply_outputs(op, &mut serial(), x.iter().copied());
        for dims in [&[2, 3][..], &[3, 2], &[0, 3], &[2, 3, 0], &[2], &[]] {
            let a = tensor::<f64>(dims, &noise::<f64>(0, dims.iter().product()));
            assert!(matches!(run(&[&a]), Err(Error::Shape)), "{op:?} {dims:?}");
        }
        let a = tensor::<f64>(&[2, 2], &noise::<f64>(0, 4));
        assert!(matches!(run(&[&a, &a]), Err(Error::Shape)));
        let integers = Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap().into_dyn();
        assert!(matches!(run(&[&integers]), Err(Error::Unsupported)));
        let empty = Tensor::new([0, 0], &[] as &[i32]).unwrap().into_dyn();
        assert!(matches!(run(&[&empty]), Err(Error::Unsupported)));
    }
    check(&Eig);
    check(&Eigvals);
}

/// The results of a real matrix do not fit a real destination, and a call that is
/// refused for its last output changes no other one.
#[test]
fn a_real_destination_is_refused_before_any_write() {
    let a = tensor::<f64>(&[2, 2], &[1.0, 2.0, -2.0, 1.0].map(|x| c(x, 0.0)));
    let before = [c(7.5, -2.25); 4];
    for last in [
        tensor::<f64>(&[2, 2], &before),
        tensor::<Complex32>(&[2, 2], &before),
        tensor::<C>(&[2, 1], &before[..2]),
    ] {
        let mut y = [tensor::<C>(&[2], &before[..2]), last];
        let last = bits(&y[1]);
        assert!(run_into(&Eig, &mut serial(), [&a], &mut y).is_err());
        assert_eq!(values(&y[0]), before[..2]);
        assert_eq!(bits(&y[1]), last);
    }
    let mut y = [tensor::<f64>(&[2], &before[..2])];
    assert!(run_into(&Eigvals, &mut serial(), [&a], &mut y).is_err());
    assert_eq!(values(&y[0]), [c(7.5, 0.0); 2]);
}

/// Large enough that the threads work inside one matrix, on an engine that has
/// to grow its scratch first.
#[test]
fn one_larger_matrix_is_decomposed_with_threads() {
    let pool = threadteam::Pool::builder().threads(4).build().unwrap();
    let mut threaded = engine(pool);
    let a = random::<f64>(1, 96, 96);
    let x = single::<f64>(&a);
    let y = apply_outputs(&Eig, &mut threaded, [&x]).unwrap();
    assert_pairs(&a, &values(&y[0]), &mats(&y[1])[0], 1e-11);
    let only = values(&apply(&Eigvals, &mut threaded, [&x]).unwrap());
    assert_same_spectrum(&only, &values(&y[0]), 1e-9);
}
