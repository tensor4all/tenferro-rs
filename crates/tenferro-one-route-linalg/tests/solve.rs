//! Cholesky, the general solve and the triangular solve.

mod common;

use common::{
    bits, c, dims, input, linalg_error, mats, noise, random, single, stacked, tensor, values,
    views, Mat, Num, C,
};
use tenferro_core::{
    op::{apply, Error, Input},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{
    Cholesky, Diag, LinalgError, MatOp, Side, Solve, TriangularSolve, Uplo,
};

const ZERO: C = C::new(0.0, 0.0);

fn positive_definite<T: Num>(seed: u64, n: usize) -> Mat {
    let a = random::<T>(seed, n, n);
    let mut product = a.dot(&a.h());
    for i in 0..n {
        product.v[i * (n + 1)] = c(product.at(i, i).re + 1.0, 0.0);
    }
    // What the dtype holds of it.
    let held = single::<T>(&product);
    mats(&held).remove(0)
}

fn cholesky_of_every_layout<T: Num>() {
    let mut engine = serial();
    for n in [1, 2, 5] {
        let a: Vec<Mat> = (0..3).map(|b| positive_definite::<T>(b, n)).collect();
        let all: Vec<C> = a.iter().flat_map(|a| a.v.clone()).collect();
        for (_, x, conj) in views::<T>(&[n, n, 3], &all) {
            for uplo in [Uplo::Lower, Uplo::Upper] {
                let y = apply(&Cholesky { uplo }, &mut engine, [input(&x, conj)]).unwrap();
                for (a, f) in a.iter().zip(mats(&y)) {
                    let l = if uplo == Uplo::Lower { f } else { f.h() };
                    for j in 0..n {
                        assert!((0..j).all(|i| l.at(i, j) == ZERO));
                        assert!(l.at(j, j).re > 0.0);
                    }
                    l.dot(&l.h()).near(a, 20.0 * T::EPS * a.norm());
                }
            }
        }
    }
}

#[test]
fn cholesky_reconstructs_every_matrix_in_every_layout() {
    all_dtypes!(cholesky_of_every_layout());
}

fn not_positive_definite<T: Num>() {
    let mut engine = serial();
    let good = positive_definite::<T>(1, 2);
    let indefinite = Mat::from_fn(2, 2, |i, j| c(if i == j { 1.0 } else { 2.0 }, 0.0));
    let batch = stacked::<T>(&[good.clone(), indefinite]);
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let op = Cholesky { uplo };
        let before = apply(&op, &mut engine, [&single::<T>(&good)]).unwrap();
        // The failure is a value of this crate, and the engine works after it.
        let _: LinalgError = linalg_error(apply(&op, &mut engine, [&batch]));
        let after = apply(&op, &mut engine, [&single::<T>(&good)]).unwrap();
        assert_eq!(bits(&before), bits(&after));
    }
}

#[test]
fn a_matrix_that_is_not_positive_definite_fails() {
    all_dtypes!(not_positive_definite());
}

fn general_solve<T: Num>() {
    let mut engine = serial();
    let n = 4;
    // A zero in the corner, so that a solve without pivoting fails.
    let mut a: Vec<Mat> = (0..3).map(|b| random::<T>(b + 40, n, n)).collect();
    for a in &mut a {
        a.v[0] = ZERO;
    }
    let all_a: Vec<C> = a.iter().flat_map(|a| a.v.clone()).collect();
    let a_views = views::<T>(&[n, n, 3], &all_a);
    let check = |a: &Mat, transpose: bool, x: &Mat, b: &Mat| {
        let a = if transpose { a.t() } else { a.clone() };
        let error = a.dot(x).distance(b);
        assert!(error <= 200.0 * T::EPS * (1.0 + x.norm()), "{error:e}");
    };
    for transpose in [false, true] {
        let op = Solve { transpose };
        let all_b = noise::<T>(9, n * 2 * 3);
        let b = Mat {
            m: n,
            n: 6,
            v: all_b.clone(),
        };
        let mut first = None;
        for ((name, a_view, a_conj), (_, b_view, b_conj)) in
            a_views.iter().zip(views::<T>(&[n, 2, 3], &all_b))
        {
            let operands = [input(a_view, *a_conj), input(&b_view, b_conj)];
            let x = apply(&op, &mut engine, operands).unwrap();
            for (i, (a, x)) in a.iter().zip(mats(&x)).enumerate() {
                check(a, transpose, &x, &b.columns(2 * i..2 * i + 2));
            }
            // A consumed right-hand side gives the same solution.
            let owned = Input::from(b_view);
            let owned = if b_conj { owned.conj() } else { owned };
            let consumed = apply(&op, &mut engine, [input(a_view, *a_conj), owned]).unwrap();
            assert_eq!(bits(&consumed), bits(&x), "{name}");
            first.get_or_insert(x);
        }
        let vectors = tensor::<T>(&[n, 3], &all_b[..n * 3]);
        let x = apply(&op, &mut engine, [&a_views[0].1, &vectors]).unwrap();
        assert_eq!(dims(&x), [n, 3]);
        for (i, a) in a.iter().enumerate() {
            check(
                a,
                transpose,
                &mats(&x)[0].columns(i..i + 1),
                &b.columns(i..i + 1),
            );
        }
        let (one, vector) = (single::<T>(&a[0]), tensor::<T>(&[n], &all_b[..n]));
        let x = apply(&op, &mut engine, [&one, &vector]).unwrap();
        assert_eq!(dims(&x), [n]);
        let x = Mat {
            m: n,
            n: 1,
            v: values(&x),
        };
        check(&a[0], transpose, &x, &b.columns(0..1));
    }
}

#[test]
fn solve_has_a_small_residual_for_matrices_and_vectors_in_every_layout() {
    all_dtypes!(general_solve());
}

#[test]
fn a_consumed_right_hand_side_becomes_the_solution_in_place() {
    let mut engine = serial();
    let a = single::<f64>(&positive_definite::<f64>(1, 4));
    let b = tensor::<f64>(&[4, 2], &noise::<f64>(2, 8));
    let address = |x: &Tensor| x.map().unwrap().host::<f64>().unwrap().ptr();
    let before = address(&b);
    let x = apply(
        &Solve::default(),
        &mut engine,
        [Input::from(&a), Input::from(b)],
    )
    .unwrap();
    assert_eq!(address(&x), before);
    assert_eq!((engine.usage().packed, engine.usage().staged), (0, 0));
}

fn tiny_pivots<T: Num>(scale: f64) {
    // The scale of the system is a unit, not a sign of a rank.
    let unit = if T::COMPLEX {
        c(0.0, scale)
    } else {
        c(scale, 0.0)
    };
    let a = single::<T>(&Mat::diag(&[unit, unit * 2.0]));
    let b = tensor::<T>(&[2, 1], &[unit * 3.0, unit * 10.0]);
    let x = values(&apply(&Solve::default(), &mut serial(), [&a, &b]).unwrap());
    let near = |x: C, y: f64| (x - y).norm() <= 20.0 * T::EPS;
    assert!(near(x[0], 3.0) && near(x[1], 5.0), "{x:?}");
}

#[test]
fn solve_accepts_tiny_pivots() {
    tiny_pivots::<f32>(2.0_f64.powi(-80));
    tiny_pivots::<num_complex::Complex32>(2.0_f64.powi(-80));
    tiny_pivots::<f64>(2.0_f64.powi(-600));
    tiny_pivots::<C>(2.0_f64.powi(-600));
}

fn singular<T: Num>() {
    let mut engine = serial();
    let good = positive_definite::<T>(1, 3);
    let mut zero_column = good.clone();
    zero_column.v[..3].fill(ZERO);
    let a = stacked::<T>(&[good.clone(), zero_column]);
    let b = tensor::<T>(&[3, 2], &noise::<T>(3, 6));
    let failure = linalg_error(apply(&Solve::default(), &mut engine, [&a, &b]));
    assert!(
        matches!(failure, LinalgError::Singular { .. }),
        "{failure:?}"
    );
    // A consumed operand is lost, and the engine is not.
    let operands = [Input::from(&a), Input::from(b)];
    let failure = linalg_error(apply(&Solve::default(), &mut engine, operands));
    assert!(
        matches!(failure, LinalgError::Singular { .. }),
        "{failure:?}"
    );
    let b = tensor::<T>(&[3], &noise::<T>(3, 3));
    assert!(apply(&Solve::default(), &mut engine, [&single::<T>(&good), &b]).is_ok());
}

#[test]
fn one_singular_matrix_of_a_batch_fails_the_solve() {
    all_dtypes!(singular());
}

/// All combinations of the options, with NaN where nothing may be read.
fn triangular_solve<T: Num>() {
    let mut engine = serial();
    let n = 3;
    let a: Vec<Mat> = (0..2)
        .map(|b| {
            let mut a = random::<T>(b + 60, n, n);
            (0..n).for_each(|i| a.v[i * (n + 1)] += c(3.0, 0.0));
            a
        })
        .collect();
    for (side, uplo) in [
        (Side::Left, Uplo::Lower),
        (Side::Left, Uplo::Upper),
        (Side::Right, Uplo::Lower),
        (Side::Right, Uplo::Upper),
    ] {
        for op in [MatOp::None, MatOp::Transpose, MatOp::Adjoint] {
            for diag in [Diag::NonUnit, Diag::Unit] {
                let part = |a: &Mat, other: C| {
                    Mat::from_fn(n, n, |i, j| {
                        let outside = if uplo == Uplo::Lower { i < j } else { i > j };
                        match (outside, i == j && diag == Diag::Unit) {
                            (true, _) => other,
                            (_, true) if other == ZERO => c(1.0, 0.0),
                            (_, true) => other,
                            _ => a.at(i, j),
                        }
                    })
                };
                let nan = c(f64::NAN, f64::NAN);
                let stored: Vec<C> = a.iter().flat_map(|a| part(a, nan).v).collect();
                let shape = if side == Side::Left {
                    [n, 2, 2]
                } else {
                    [2, n, 2]
                };
                let all_b = noise::<T>(5, 2 * n * 2);
                let b = mats(&tensor::<T>(&shape, &all_b));
                let solve = TriangularSolve {
                    side,
                    uplo,
                    op,
                    diag,
                };
                for ((name, a_view, a_conj), (_, b_view, b_conj)) in views::<T>(&[n, n, 2], &stored)
                    .iter()
                    .zip(views::<T>(&shape, &all_b))
                {
                    let operands = [input(a_view, *a_conj), input(&b_view, b_conj)];
                    let x = apply(&solve, &mut engine, operands).unwrap();
                    for (i, x) in mats(&x).iter().enumerate() {
                        let a = part(&a[i], ZERO);
                        let a = match op {
                            MatOp::None => a,
                            MatOp::Transpose => a.t(),
                            MatOp::Adjoint => a.h(),
                        };
                        let product = match side {
                            Side::Left => a.dot(x),
                            Side::Right => x.dot(&a),
                        };
                        let error = product.distance(&b[i]);
                        assert!(error <= 100.0 * T::EPS, "{solve:?} {name}: {error:e}");
                    }
                }
            }
        }
    }
}

#[test]
fn triangular_solve_has_all_combinations_of_its_options() {
    all_dtypes!(triangular_solve());
}

fn empty<T: Num>() {
    let mut engine = serial();
    for (a, b) in [
        ([0, 0, 2], [0, 3, 2]),
        ([2, 2, 0], [2, 3, 0]),
        ([2, 2, 2], [2, 0, 2]),
    ] {
        let (a, b) = (
            // Zeros: a solve without a right-hand side does not look at them.
            tensor::<T>(&a, &vec![ZERO; a.iter().product()]),
            tensor::<T>(&b, &[]),
        );
        let x = apply(&Solve::default(), &mut engine, [&a, &b]).unwrap();
        assert_eq!(dims(&x), dims(&b));
        let x = apply(&TriangularSolve::default(), &mut engine, [&a, &b]).unwrap();
        assert_eq!(dims(&x), dims(&b));
    }
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let a = tensor::<T>(&[0, 0, 2], &[]);
        let y = apply(&Cholesky { uplo }, &mut engine, [&a]).unwrap();
        assert_eq!(dims(&y), [0, 0, 2]);
    }
}

#[test]
fn systems_without_elements_have_solutions() {
    all_dtypes!(empty());
}

#[test]
fn wrong_operands_are_refused_before_anything_runs() {
    let mut engine = serial();
    let of = |dims: &[usize]| tensor::<f64>(dims, &vec![c(1.0, 0.0); dims.iter().product()]);
    let integers = Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap().into_dyn();
    let single = tensor::<f32>(&[2, 2], &[c(1.0, 0.0); 4]);
    let triangular = TriangularSolve::default();
    macro_rules! refuses {
        ($a:expr, $b:expr, $error:pat) => {
            let general = apply(&Solve::default(), &mut engine, [$a, $b]);
            assert!(matches!(general, Err($error)), "{general:?}");
            let triangular = apply(&triangular, &mut engine, [$a, $b]);
            assert!(matches!(triangular, Err($error)), "{triangular:?}");
        };
    }
    refuses!(&of(&[2, 2]), &single, Error::Unsupported);
    refuses!(&integers, &integers, Error::Unsupported);
    refuses!(&of(&[2, 2]), &of(&[3, 1]), Error::Shape);
    refuses!(&of(&[2, 3]), &of(&[2, 1]), Error::Shape);
    refuses!(&of(&[2]), &of(&[2]), Error::Shape);
    refuses!(&of(&[2, 2, 3]), &of(&[2, 1, 2]), Error::Shape);
    refuses!(&of(&[2, 2]), &of(&[2, 1, 1]), Error::Shape);
    refuses!(&of(&[2, 2, 3]), &of(&[]), Error::Shape);
    let square = |a: &Tensor| apply(&Cholesky::default(), &mut serial(), [a]);
    assert!(matches!(square(&of(&[2, 3])), Err(Error::Shape)));
    assert!(matches!(square(&integers), Err(Error::Unsupported)));
}
