//! LU with partial and with full pivoting, and the solve through the latter.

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
use tenferro_one_route_linalg::{FullPivLu, FullPivLuSolve, FullPivLuTruncated, LinalgError, Lu};

const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);

/// The sign of a permutation matrix, which this checks to be one.
fn sign(p: &Mat) -> f64 {
    let mut column: Vec<usize> = (0..p.m)
        .map(|i| {
            let ones: Vec<usize> = (0..p.n).filter(|&j| p.at(i, j) == ONE).collect();
            let zeros = (0..p.n).filter(|&j| p.at(i, j) == ZERO).count();
            assert_eq!((ones.len(), zeros), (1, p.n - 1));
            ones[0]
        })
        .collect();
    let mut sign = 1.0;
    for i in 0..column.len() {
        while column[i] != i {
            let j = column[i];
            assert_ne!(column[j], j, "a column is used twice");
            column.swap(i, j);
            sign = -sign;
        }
    }
    sign
}

fn assert_triangles(l: &Mat, u: &Mat) {
    for j in 0..l.n {
        assert!((0..j.min(l.m)).all(|i| l.at(i, j) == ZERO));
        assert_eq!(l.at(j, j), ONE);
    }
    for j in 0..u.n {
        assert!((j + 1..u.m).all(|i| u.at(i, j) == ZERO));
    }
}

fn every_shape_and_layout<T: Num>() {
    let mut engine = serial();
    let real = if T::EPS > 1e-10 {
        DType::F32
    } else {
        DType::F64
    };
    for (m, n) in [(1, 1), (4, 4), (5, 3), (3, 5)] {
        let tolerance = 20.0 * T::EPS * m.max(n) as f64;
        let a: Vec<Mat> = (0..3).map(|b| random::<T>(b, m, n)).collect();
        let all: Vec<C> = a.iter().flat_map(|a| a.v.clone()).collect();
        let mut compact = None;
        for (name, x, conj) in views::<T>(&[m, n, 3], &all) {
            let y = apply_outputs(&Lu, &mut engine, [input(&x, conj)]).unwrap();
            assert_eq!((y[3].dtype(), dims(&y[3])), (real, &[3][..]));
            let (p, l, u, parity) = (mats(&y[0]), mats(&y[1]), mats(&y[2]), values(&y[3]));
            for (b, a) in a.iter().enumerate() {
                assert_triangles(&l[b], &u[b]);
                // Partial pivoting bounds the multipliers.
                assert!(T::COMPLEX || l[b].norm() <= 1.0);
                p[b].dot(a).near(&l[b].dot(&u[b]), tolerance);
                assert_eq!(parity[b], c(sign(&p[b]), 0.0), "{name}");
            }

            let y = apply_outputs(&FullPivLu, &mut engine, [input(&x, conj)]).unwrap();
            assert_eq!((y[4].dtype(), dims(&y[4])), (real, &[3][..]));
            let (p, l, u, q) = (mats(&y[0]), mats(&y[1]), mats(&y[2]), mats(&y[3]));
            let parity = values(&y[4]);
            for (b, a) in a.iter().enumerate() {
                assert_triangles(&l[b], &u[b]);
                let permuted = p[b].dot(a).dot(&q[b].t());
                permuted.near(&l[b].dot(&u[b]), tolerance);
                assert_eq!(parity[b], c(sign(&p[b]) * sign(&q[b]), 0.0), "{name}");
            }

            // Without options the truncated one is the same factorisation, and
            // the layout does not change a bit of it.
            let op = FullPivLuTruncated::default();
            let truncated = apply_outputs(&op, &mut engine, [input(&x, conj)]).unwrap();
            assert_eq!(values(&truncated[5]), [c(m.min(n) as f64, 0.0); 3]);
            let all: Vec<_> = y.iter().map(bits).collect();
            assert!(
                all.iter().zip(&truncated).all(|(y, t)| *y == bits(t)),
                "{name}"
            );
            assert_eq!(compact.get_or_insert_with(|| all.clone()), &all, "{name}");
        }
    }
}

#[test]
fn lu_reconstructs_every_matrix_in_every_layout() {
    all_dtypes!(every_shape_and_layout());
}

fn diagonal(d: &[f64]) -> Tensor {
    let d: Vec<C> = d.iter().map(|&x| c(x, 0.0)).collect();
    single::<f64>(&Mat::diag(&d))
}

#[test]
fn full_pivoting_takes_the_first_of_equal_entries_in_column_major_order() {
    let mut engine = serial();
    let identity = Mat::eye(3);
    let y = apply_outputs(&FullPivLu, &mut engine, [&single::<f64>(&identity)]).unwrap();
    assert_eq!((&mats(&y[0])[0], &mats(&y[3])[0]), (&identity, &identity));
    for n in [8, 16] {
        // The entries 2 at (1, 0) and (0, 1) tie, and all others are smaller.
        let mut a = Mat::from_fn(n, n, |i, j| {
            let small = 1e-5 * (((i + j * n) * 7919 + 13) % 997 + 1) as f64;
            c((i == j) as u8 as f64 + small, 0.0)
        });
        a.v[1] = c(2.0, 0.0);
        a.v[n] = c(2.0, 0.0);
        let y = apply_outputs(&FullPivLu, &mut engine, [&single::<f64>(&a)]).unwrap();
        assert_eq!(
            (mats(&y[0])[0].at(0, 1), mats(&y[3])[0].at(0, 0)),
            (ONE, ONE)
        );
    }
}

#[test]
fn a_singular_matrix_has_factors_and_a_small_pivot_stays_as_it_is() {
    let mut engine = serial();
    let tiny = diagonal(&[1.0, 1e-17]);
    let y = apply_outputs(&FullPivLu, &mut engine, [&tiny]).unwrap();
    assert_eq!(bits(&y[2]), bits(&tiny));
    let zero = diagonal(&[0.0, 0.0]);
    let y = apply_outputs(&FullPivLu, &mut engine, [&zero]).unwrap();
    assert_eq!(bits(&y[2]), bits(&zero));
    let y = apply_outputs(&Lu, &mut engine, [&zero]).unwrap();
    assert_eq!(mats(&y[1])[0].dot(&mats(&y[2])[0]), mats(&zero)[0]);
}

#[test]
fn full_pivoting_has_no_growth_where_partial_pivoting_has() {
    // Wilkinson's matrix: partial pivoting doubles the last column in each step.
    let n = 64;
    let a = Mat::from_fn(n, n, |i, j| {
        let value = match i.cmp(&j) {
            _ if j == n - 1 => 1.0,
            std::cmp::Ordering::Equal => 1.0,
            std::cmp::Ordering::Greater => -1.0,
            std::cmp::Ordering::Less => 0.0,
        };
        c(value, 0.0)
    });
    let x = single::<f64>(&a);
    let mut engine = serial();
    let y = apply_outputs(&FullPivLu, &mut engine, [&x]).unwrap();
    let (p, l, u, q) = (
        &mats(&y[0])[0],
        &mats(&y[1])[0],
        &mats(&y[2])[0],
        &mats(&y[3])[0],
    );
    let error = p.dot(&a).dot(&q.t()).distance(&l.dot(u));
    assert!(error <= 8.0 * n as f64 * f64::EPSILON, "{error:e}");
    let y = apply_outputs(&Lu, &mut engine, [&x]).unwrap();
    assert!(mats(&y[2])[0].norm() > 1e18);
}

#[test]
fn a_truncated_factorisation_stops_at_each_rule() {
    let mut engine = serial();
    let a = diagonal(&[8.0, 1e-3, 1e-9]);
    let mut rank = |max_rank, abs_tol, rel_tol| {
        let op = FullPivLuTruncated {
            max_rank,
            abs_tol,
            rel_tol,
        };
        let y = apply_outputs(&op, &mut engine, [&a]).unwrap();
        let k = max_rank.unwrap_or(3).min(3);
        assert_eq!((dims(&y[1]), dims(&y[2])), (&[3, k][..], &[k, 3][..]));
        // Nothing is left of a pivot that was not accepted.
        let rank = values(&y[5])[0].re as usize;
        let (l, u) = (&mats(&y[1])[0], &mats(&y[2])[0]);
        assert!((rank..k).all(|r| (0..3).all(|i| l.at(i, r) == ZERO && u.at(r, i) == ZERO)));
        rank
    };
    assert_eq!(rank(None, None, None), 3);
    assert_eq!(rank(None, Some(1e-6), None), 2);
    assert_eq!(rank(None, None, Some(1e-5)), 2);
    assert_eq!(rank(None, Some(1e-2), None), 1);
    assert_eq!(rank(Some(0), Some(1e-2), None), 0);
    assert_eq!(rank(Some(2), None, None), 2);
    assert_eq!(rank(Some(usize::MAX), None, None), 3);
}

fn ranks_of_a_batch<T: Num>() {
    let one = Mat::from_fn(6, 6, |i, j| c(((i + 1) * (j + 1)) as f64, 0.0));
    let items = [random::<T>(3, 6, 6), one, Mat::from_fn(6, 6, |_, _| ZERO)];
    let op = FullPivLuTruncated {
        rel_tol: Some(100.0 * T::EPS),
        ..Default::default()
    };
    let y = apply_outputs(&op, &mut serial(), [&stacked::<T>(&items)]).unwrap();
    assert_eq!(values(&y[5]), [c(6.0, 0.0), ONE, ZERO]);
    for (b, a) in items.iter().enumerate() {
        let permuted = mats(&y[0])[b].dot(a).dot(&mats(&y[3])[b].t());
        let product = mats(&y[1])[b].dot(&mats(&y[2])[b]);
        permuted.near(&product, 200.0 * T::EPS * a.norm());
    }
}

#[test]
fn every_matrix_of_a_batch_stops_at_its_own_rank() {
    all_dtypes!(ranks_of_a_batch());
}

#[test]
fn a_given_rank_drops_only_the_remainder() {
    let mut engine = serial();
    let a = random::<f64>(77, 9, 6);
    let x = single::<f64>(&a);
    let op = FullPivLuTruncated {
        max_rank: Some(4),
        ..Default::default()
    };
    let y = apply_outputs(&op, &mut engine, [&x]).unwrap();
    let full = apply_outputs(&FullPivLu, &mut engine, [&x]).unwrap();
    let (u, all) = (&mats(&y[2])[0], &mats(&full[2])[0]);
    assert!((0..4).all(|i| (0..4).all(|j| u.at(i, j) == all.at(i, j))));
    let permuted = mats(&y[0])[0].dot(&a).dot(&mats(&y[3])[0].t());
    let product = mats(&y[1])[0].dot(u);
    for j in 0..6 {
        for i in 0..9 {
            let kept = i < 4 || j < 4;
            let error = (permuted.at(i, j) - product.at(i, j)).norm();
            assert!(
                !kept || error <= 72.0 * f64::EPSILON,
                "({i}, {j}): {error:e}"
            );
        }
    }
}

fn solves<T: Num>() {
    let mut engine = serial();
    let n = 4;
    let a: Vec<Mat> = (0..3).map(|b| random::<T>(b + 20, n, n)).collect();
    let all_a: Vec<C> = a.iter().flat_map(|a| a.v.clone()).collect();
    let a_views = views::<T>(&[n, n, 3], &all_a);
    for transpose in [false, true] {
        let op = FullPivLuSolve { transpose };
        let b = noise::<T>(9, n * 2 * 3);
        for ((_, a_view, a_conj), (_, b_view, b_conj)) in
            a_views.iter().zip(views::<T>(&[n, 2, 3], &b))
        {
            let x = [input(a_view, *a_conj), input(&b_view, b_conj)];
            let x = apply(&op, &mut engine, x).unwrap();
            let b = Mat {
                m: n,
                n: 6,
                v: b.clone(),
            };
            for (i, (a, x)) in a.iter().zip(mats(&x)).enumerate() {
                let a = if transpose { a.t() } else { a.clone() };
                let error = a.dot(&x).distance(&b.columns(2 * i..2 * i + 2));
                assert!(error <= 200.0 * T::EPS * (1.0 + x.norm()), "{error:e}");
            }
        }
        // Vectors, one for each matrix.
        let b = tensor::<T>(&[n, 3], &b[..n * 3]);
        let x = apply(&op, &mut engine, [&a_views[0].1, &b]).unwrap();
        assert_eq!(dims(&x), [n, 3]);
        let (x, b) = (&mats(&x)[0], &mats(&b)[0]);
        for (i, a) in a.iter().enumerate() {
            let a = if transpose { a.t() } else { a.clone() };
            let x = x.columns(i..i + 1);
            let error = a.dot(&x).distance(&b.columns(i..i + 1));
            assert!(error <= 200.0 * T::EPS * (1.0 + x.norm()), "{error:e}");
        }
    }
}

#[test]
fn full_pivoting_solves_matrices_and_vectors_in_every_layout() {
    all_dtypes!(solves());
}

#[test]
fn a_solve_decides_by_the_rank_and_not_by_the_scale() {
    let mut engine = serial();
    let op = FullPivLuSolve::default();
    for scale in [1e-20, 1.0, 1e20] {
        let (a, b) = (diagonal(&[3.0 * scale, 2.0 * scale]), [6.0, 4.0]);
        let b = Tensor::new([2], &b.map(|x| x * scale)).unwrap().into_dyn();
        let x = values(&apply(&op, &mut engine, [&a, &b]).unwrap());
        assert!(x.iter().all(|x| (x - 2.0).norm() < 1e-14), "{x:?}");
    }
    let b = tensor::<f64>(&[2, 1], &[c(2.0, 0.0), c(3e-12, 0.0)]);
    let x = apply(&op, &mut engine, [&diagonal(&[1.0, 1e-12]), &b]).unwrap();
    assert!((values(&x)[1] - 3.0).norm() < 1e-12);
    let dependent = Tensor::new([2, 2], &[1.0, 2.0, 2.0, 4.0]).unwrap();
    for a in [diagonal(&[1.0, 1e-17]), dependent.into_dyn()] {
        let failure = linalg_error(apply(&op, &mut engine, [&a, &b]));
        assert!(
            matches!(failure, LinalgError::Singular { .. }),
            "{failure:?}"
        );
    }
}

fn empty<T: Num>() {
    let mut engine = serial();
    for shape in [[3, 0, 2], [0, 3, 2], [0, 0, 2], [3, 2, 0]] {
        let [m, n, batch] = shape;
        let k = m.min(n);
        let a = tensor::<T>(&shape, &[]);
        let y = apply_outputs(&Lu, &mut engine, [&a]).unwrap();
        assert_eq!(mats(&y[0]), vec![Mat::eye(m); batch]);
        assert_eq!(
            (dims(&y[1]), dims(&y[2])),
            (&[m, k, batch][..], &[k, n, batch][..])
        );
        assert_eq!(values(&y[3]), vec![ONE; batch]);
        let op = FullPivLuTruncated::default();
        let y = apply_outputs(&op, &mut engine, [&a]).unwrap();
        assert_eq!(mats(&y[0]), vec![Mat::eye(m); batch]);
        assert_eq!(mats(&y[3]), vec![Mat::eye(n); batch]);
        assert_eq!(
            (values(&y[4]), values(&y[5])),
            (vec![ONE; batch], vec![ZERO; batch])
        );
    }
    for (a, b) in [([0, 0, 2], [0, 3, 2]), ([2, 2, 0], [2, 3, 0])] {
        let (a, b) = (tensor::<T>(&a, &[]), tensor::<T>(&b, &[]));
        let x = apply(&FullPivLuSolve::default(), &mut engine, [&a, &b]).unwrap();
        assert_eq!(dims(&x), dims(&b));
    }
}

#[test]
fn matrices_without_elements_have_factors() {
    all_dtypes!(empty());
}

#[test]
fn wrong_operands_are_refused_before_anything_runs() {
    let mut engine = serial();
    let integers = Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap();
    let vector = Tensor::new([2], &[1.0, 2.0]).unwrap();
    let truncated = FullPivLuTruncated::default();
    macro_rules! refuses {
        ($x:expr, $error:pat) => {
            assert!(matches!(apply_outputs(&Lu, &mut engine, $x), Err($error)));
            assert!(matches!(
                apply_outputs(&FullPivLu, &mut engine, $x),
                Err($error)
            ));
            assert!(matches!(
                apply_outputs(&truncated, &mut engine, $x),
                Err($error)
            ));
        };
    }
    refuses!([&integers], Error::Unsupported);
    refuses!([&vector], Error::Shape);
    refuses!([&vector, &vector], Error::Shape);
    let a = tensor::<f64>(&[2, 2], &noise::<f64>(0, 4));
    for tolerance in [-1.0, f64::NAN, f64::INFINITY] {
        for op in [
            FullPivLuTruncated {
                abs_tol: Some(tolerance),
                ..truncated
            },
            FullPivLuTruncated {
                rel_tol: Some(tolerance),
                ..truncated
            },
        ] {
            let failure = linalg_error(apply_outputs(&op, &mut engine, [&a]));
            assert!(matches!(failure, LinalgError::InvalidArgument { .. }));
        }
    }
}
