//! The state of a Householder QR.

mod common;

use common::{
    bits, c, dims, input, linalg_error, mats, noise, random, single, stacked, tensor, views, Mat,
    Num, C,
};
use tenferro_core::{
    engine::Engine,
    op::{apply_outputs, Error, Input},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{HouseholderQr, LinalgError, QrGauge, Svd};

const GAUGES: [QrGauge; 2] = [QrGauge::Raw, QrGauge::PositiveDiagonal];

/// Checks `q r`, the full `q`, and `q` applied without being formed.
fn check<T: Num>(engine: &mut Engine, qr: &HouseholderQr, a: &[Mat]) {
    let (m, n, tolerance) = (a[0].m, a[0].n, 60.0 * T::EPS);
    let k = m.min(n);
    for gauge in GAUGES {
        let r = qr.r(engine, gauge).unwrap();
        let q = qr.q_columns(engine, 0..m, gauge).unwrap();
        let product = qr.apply_q(engine, &r, gauge).unwrap();
        assert_eq!(
            (dims(&r), dims(&q)),
            (&[k, n, a.len()][..], &[m, m, a.len()][..])
        );
        for (b, a) in a.iter().enumerate() {
            let (r, q) = (&mats(&r)[b], &mats(&q)[b]);
            let scale = tolerance * a.norm().max(1.0);
            q.orthonormal(tolerance);
            q.columns(0..k).dot(r).near(a, scale);
            mats(&product)[b].near(a, scale);
            for j in 0..n {
                assert!((j + 1..k).all(|i| r.at(i, j) == c(0.0, 0.0)));
            }
            if gauge == QrGauge::PositiveDiagonal {
                let positive = |x: C| x.re >= 0.0 && x.im.abs() <= scale;
                assert!((0..k).all(|i| positive(r.at(i, i))));
            }
        }
        // Any columns are those of the whole factor.
        let some = qr.q_columns(engine, m / 2..m, gauge).unwrap();
        for (some, q) in mats(&some).iter().zip(mats(&q)) {
            some.near(&q.columns(m / 2..m), tolerance);
        }
    }
}

fn factor_and_append<T: Num>() {
    let mut engine = serial();
    // Tall, square, wide, and from tall to wide.
    for (m, n, more) in [(5, 2, 2), (3, 3, 1), (2, 4, 1), (4, 2, 4), (4, 0, 2)] {
        let whole: Vec<Mat> = (0..2).map(|b| random::<T>(b, m, n + more)).collect();
        let part = |columns: std::ops::Range<usize>| -> Vec<C> {
            let parts = whole.iter().map(|a| a.columns(columns.clone()).v);
            parts.flatten().collect()
        };
        let firsts = views::<T>(&[m, n, 2], &part(0..n));
        let blocks = views::<T>(&[m, more, 2], &part(n..n + more));
        for ((_, first, conj), (_, block, block_conj)) in firsts.into_iter().zip(blocks) {
            let qr = HouseholderQr::factor(&mut engine, input(&first, conj)).unwrap();
            let a: Vec<Mat> = whole.iter().map(|a| a.columns(0..n)).collect();
            check::<T>(&mut engine, &qr, &a);
            // A consumed operand gives the same state.
            let owned = Input::from(first);
            let owned = if conj { owned.conj() } else { owned };
            let consumed = HouseholderQr::factor(&mut engine, owned).unwrap();
            let r = |qr: &HouseholderQr| bits(&qr.r(&mut serial(), QrGauge::Raw).unwrap());
            assert_eq!(r(&qr), r(&consumed));
            let block = input(&block, block_conj);
            let grown = qr.append(&mut engine, block).unwrap();
            check::<T>(&mut engine, &grown, &whole);
        }
    }
}

#[test]
fn a_state_reconstructs_its_matrix_before_and_after_an_append() {
    all_dtypes!(factor_and_append());
}

#[test]
fn a_state_shows_its_shape_and_not_its_elements() {
    let a = single::<f64>(&random::<f64>(1, 4, 3));
    let qr = HouseholderQr::factor(&mut serial(), &a).unwrap();
    assert_eq!(
        format!("{qr:?}"),
        "HouseholderQr { dtype: F64, dims: [4, 3], .. }"
    );
}

#[test]
fn dependent_columns_and_an_append_of_nothing_are_no_special_case() {
    let mut engine = serial();
    let real = |v: &[f64]| -> Vec<C> { v.iter().map(|&x| c(x, 0.0)).collect() };
    let first = tensor::<f64>(&[3, 2], &real(&[1.0, 2.0, 3.0, 2.0, 4.0, 6.0]));
    let last = tensor::<f64>(&[3, 2], &real(&[0.0, 1.0, -1.0, 2.0, 0.5, 3.0]));
    let qr = HouseholderQr::factor(&mut engine, &first)
        .and_then(|qr| qr.append(&mut engine, &tensor::<f64>(&[3, 0], &[])))
        .and_then(|qr| qr.append(&mut engine, &last))
        .unwrap();
    let r = qr.r(&mut engine, QrGauge::Raw).unwrap();
    let a = qr.apply_q(&mut engine, &r, QrGauge::Raw).unwrap();
    let expected: Vec<C> = [mats(&first)[0].v.clone(), mats(&last)[0].v.clone()].concat();
    let expected = Mat {
        m: 3,
        n: 4,
        v: expected,
    };
    mats(&a)[0].near(&expected, 1e-13);
}

fn from_factors<T: Num>() {
    let mut engine = serial();
    // Columns that are not orthonormal, and fewer of them than `r` has.
    for (m, l, n) in [(4, 2, 2), (5, 2, 3), (3, 3, 3)] {
        let q: Vec<Mat> = (0..2).map(|b| random::<T>(b, m, l)).collect();
        let r: Vec<Mat> = (0..2)
            .map(|b| {
                let r = random::<T>(b + 9, l, n);
                Mat::from_fn(l, n, |i, j| if i > j { c(0.0, 0.0) } else { r.at(i, j) })
            })
            .collect();
        let a: Vec<Mat> = q.iter().zip(&r).map(|(q, r)| q.dot(r)).collect();
        let (q, r) = (stacked::<T>(&q), stacked::<T>(&r));
        let qr = HouseholderQr::from_factors(&mut engine, &q, &r).unwrap();
        check::<T>(&mut engine, &qr, &a);
    }
}

#[test]
fn a_state_from_factors_is_that_of_their_product() {
    all_dtypes!(from_factors());
}

#[test]
fn a_factor_that_is_not_trapezoidal_is_refused() {
    let mut engine = serial();
    let q = single::<f64>(&random::<f64>(1, 4, 2));
    let r = tensor::<f64>(&[2, 2], &[2.0, 1.0, 3.0, 4.0].map(|x| c(x, 0.0)));
    let failure = linalg_error(HouseholderQr::from_factors(&mut engine, &q, &r));
    let invalid = matches!(failure, LinalgError::InvalidArgument { .. });
    assert!(invalid, "{failure:?}");
}

#[test]
fn the_gauge_changes_only_the_columns_of_the_thin_factor() {
    let mut engine = serial();
    let a = single::<C>(&random::<C>(2, 4, 2));
    let qr = HouseholderQr::factor(&mut engine, &a).unwrap();
    let complement = |gauge| bits(&qr.q_columns(&mut serial(), 2..4, gauge).unwrap());
    assert_eq!(
        complement(QrGauge::Raw),
        complement(QrGauge::PositiveDiagonal)
    );
}

fn empty<T: Num>() {
    let mut engine = serial();
    for shape in [[3, 0, 2], [0, 3, 2], [0, 0, 2], [3, 2, 0]] {
        let [m, n, batch] = shape;
        let k = m.min(n);
        let a = tensor::<T>(&shape, &[]);
        let qr = HouseholderQr::factor(&mut engine, &a).unwrap();
        for gauge in GAUGES {
            assert_eq!(dims(&qr.r(&mut engine, gauge).unwrap()), [k, n, batch]);
            let q = qr.q_columns(&mut engine, 0..m, gauge).unwrap();
            assert_eq!(dims(&q), [m, m, batch]);
            // Nothing was reflected.
            assert!(n > 0 || mats(&q) == vec![Mat::eye(m); batch]);
            assert_eq!(
                dims(&qr.q_columns(&mut engine, 0..0, gauge).unwrap()),
                [m, 0, batch]
            );
            let block = tensor::<T>(&[k, 0, batch], &[]);
            let y = qr.apply_q(&mut engine, &block, gauge).unwrap();
            assert_eq!(dims(&y), [m, 0, batch]);
        }
    }
    // A product with nothing in the middle is zero.
    let qr = HouseholderQr::factor(&mut engine, &tensor::<T>(&[3, 0], &[])).unwrap();
    let y = qr.apply_q(&mut engine, &tensor::<T>(&[0, 2], &[]), QrGauge::Raw);
    assert_eq!(mats(&y.unwrap())[0], Mat::from_fn(3, 2, |_, _| c(0.0, 0.0)));
}

#[test]
fn a_state_without_elements_has_factors() {
    all_dtypes!(empty());
}

#[test]
fn the_leading_singular_vectors_come_from_the_small_factor() {
    // The use of `apply_q`: an SVD of `r`, of which only some vectors are kept.
    let mut engine = serial();
    let a = random::<f64>(6, 16, 4);
    let x = single::<f64>(&a);
    let qr = HouseholderQr::factor(&mut engine, &x).unwrap();
    let r = qr.r(&mut engine, QrGauge::Raw).unwrap();
    let small = apply_outputs(&Svd::default(), &mut engine, [&r]).unwrap();
    let kept = single::<f64>(&mats(&small[0])[0].columns(0..2));
    let u = qr.apply_q(&mut engine, &kept, QrGauge::Raw).unwrap();
    let thin = apply_outputs(&Svd::default(), &mut engine, [&x]).unwrap();
    // The same vectors up to their signs.
    let overlap = mats(&u)[0].h().dot(&mats(&thin[0])[0].columns(0..2));
    let magnitudes = Mat::from_fn(2, 2, |i, j| c(overlap.at(i, j).norm(), 0.0));
    magnitudes.near(&Mat::eye(2), 1e-12);
}

#[test]
fn wrong_operands_are_refused_before_anything_runs() {
    let mut engine = serial();
    let e = &mut engine;
    let of = |dims: &[usize]| tensor::<f64>(dims, &noise::<f64>(0, dims.iter().product()));
    let qr = HouseholderQr::factor(e, &of(&[4, 2])).unwrap();
    // A range beyond the full factor, and a reversed one.
    for columns in [0..5, std::ops::Range { start: 3, end: 1 }] {
        let q = qr.q_columns(e, columns, QrGauge::Raw);
        assert!(matches!(q, Err(Error::Shape)));
    }
    let single = tensor::<f32>(&[2, 1], &noise::<f32>(0, 2));
    let apply_q = |e: &mut Engine, block: &Tensor| qr.apply_q(e, block, QrGauge::Raw);
    assert!(matches!(apply_q(e, &of(&[3, 1])), Err(Error::Shape)));
    assert!(matches!(apply_q(e, &of(&[2])), Err(Error::Shape)));
    assert!(matches!(apply_q(e, &of(&[2, 1, 1])), Err(Error::Shape)));
    assert!(matches!(apply_q(e, &single), Err(Error::Unsupported)));
    assert!(matches!(qr.append(e, &of(&[3, 1])), Err(Error::Shape)));
    assert!(matches!(qr.append(e, &single), Err(Error::Unsupported)));
    let integers = Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap();
    let refused = HouseholderQr::factor(e, &integers);
    assert!(matches!(refused, Err(Error::Unsupported)));
    assert!(matches!(
        HouseholderQr::factor(e, &of(&[2])),
        Err(Error::Shape)
    ));
    // More columns of `q` than the product can have.
    let wide = HouseholderQr::from_factors(e, &of(&[2, 3]), &of(&[3, 3]));
    assert!(matches!(wide, Err(Error::Shape)));
}
