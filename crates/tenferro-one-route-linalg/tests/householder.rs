//! The state of a Householder QR.

mod common;

use common::{
    bits, c, dims, input, linalg_error, mats, noise, random, single, stacked, tensor, values,
    views, Mat, Num, C,
};
use num_complex::Complex32;
use tenferro_core::{
    engine::Engine,
    op::{apply_outputs, Error, Input},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{HouseholderQr, LinalgError, Qr, QrGauge, Svd};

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
fn a_borrowed_matrix_is_gathered_only_if_it_has_gaps_or_another_order() {
    let a = random::<f64>(3, 7, 3);
    for (name, x, _) in views::<f64>(&[7, 3], &a.v) {
        let mut engine = serial();
        let before = bits(&x);
        let qr = HouseholderQr::factor(&mut engine, &x).unwrap();
        let used = engine.usage();
        // The copy into the state itself is not counted.
        let contiguous = ["compact", "offset", "conjugated"].contains(&name);
        let gathered = if contiguous { 0 } else { 21 };
        assert_eq!((used.packed, used.staged), (gathered, 0), "{name}");
        assert!(bits(&x) == before, "{name}");
        let r = qr.r(&mut engine, QrGauge::Raw).unwrap();
        let product = qr.apply_q(&mut engine, &r, QrGauge::Raw).unwrap();
        mats(&product)[0].near(&a, 1e-13);
    }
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
        .and_then(|qr| qr.append(&mut engine, tensor::<f64>(&[3, 0], &[])))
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

fn any_layout<T: Num>() {
    let mut engine = serial();
    for (m, l, n) in [(5, 3, 3), (3, 2, 5), (4, 4, 4)] {
        let k = m.min(n);
        let q: Vec<Mat> = (0..2).map(|b| random::<T>(b + 20, m, l)).collect();
        let r: Vec<Mat> = (0..2)
            .map(|b| {
                let r = random::<T>(b + 30, l, n);
                Mat::from_fn(l, n, |i, j| if i > j { c(0.0, 0.0) } else { r.at(i, j) })
            })
            .collect();
        let a: Vec<Mat> = q.iter().zip(&r).map(|(q, r)| q.dot(r)).collect();
        // Not a factor of the state, so its lower part counts as well.
        let block: Vec<Mat> = (0..2).map(|b| random::<T>(b + 40, k, 3)).collect();
        let flat = |x: &[Mat]| -> Vec<C> { x.iter().flat_map(|x| x.v.clone()).collect() };
        let qs = views::<T>(&[m, l, 2], &flat(&q));
        let rs = views::<T>(&[l, n, 2], &flat(&r));
        let blocks = views::<T>(&[k, 3, 2], &flat(&block));
        for (((name, q, q_conj), (_, r, r_conj)), (_, x, x_conj)) in qs.iter().zip(&rs).zip(&blocks)
        {
            let sources = [bits(q), bits(r), bits(x)];
            let factors = (input(q, *q_conj), input(r, *r_conj));
            let qr = HouseholderQr::from_factors(&mut engine, factors.0, factors.1).unwrap();
            check::<T>(&mut engine, &qr, &a);
            for gauge in GAUGES {
                let thin = qr.q_columns(&mut engine, 0..k, gauge).unwrap();
                let product = qr.apply_q(&mut engine, input(x, *x_conj), gauge).unwrap();
                assert_eq!(dims(&product), [m, 3, 2], "{name}");
                for ((product, thin), x) in mats(&product).iter().zip(mats(&thin)).zip(&block) {
                    product.near(&thin.dot(x), 60.0 * T::EPS);
                }
            }
            assert!(sources == [bits(q), bits(r), bits(x)], "{name}");
        }
    }
}

#[test]
fn factors_and_blocks_of_any_layout_give_the_explicit_product() {
    all_dtypes!(any_layout());
}

fn import_and_grow<T: Num>() {
    let mut engine = serial();
    let one = |a: &Mat| stacked::<T>(std::slice::from_ref(a));
    // The second append makes the matrix wide.
    let (q, r) = (
        random::<T>(50, 4, 2),
        Mat::diag(&[c(2.0, 0.0), c(-3.0, 0.0)]),
    );
    let blocks = [random::<T>(51, 4, 1), random::<T>(52, 4, 3)];
    let mut a = q.dot(&r);
    let mut qr = HouseholderQr::from_factors(&mut engine, one(&q), one(&r)).unwrap();
    for block in &blocks {
        qr = qr.append(&mut engine, one(block)).unwrap();
        a.n += block.n;
        a.v.extend(&block.v);
        check::<T>(&mut engine, &qr, std::slice::from_ref(&a));
    }
}

#[test]
fn a_state_from_factors_grows_more_than_once() {
    all_dtypes!(import_and_grow());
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
    let qr = HouseholderQr::factor(&mut engine, tensor::<T>(&[3, 0], &[])).unwrap();
    let y = qr.apply_q(&mut engine, tensor::<T>(&[0, 2], &[]), QrGauge::Raw);
    assert_eq!(mats(&y.unwrap())[0], Mat::from_fn(3, 2, |_, _| c(0.0, 0.0)));
}

#[test]
fn a_state_without_elements_has_factors() {
    all_dtypes!(empty());
}

#[test]
fn a_truncated_svd_comes_from_the_small_factor() {
    // The use of `apply_q`: an SVD of `r`, of which only some vectors are kept.
    let mut engine = serial();
    let svd = |engine: &mut Engine, x: &Tensor| -> [Mat; 3] {
        let y = apply_outputs(&Svd::default(), engine, [x]).unwrap();
        let s = Mat::diag(&common::values(&y[1]));
        [mats(&y[0]).remove(0), s, mats(&y[2]).remove(0)]
    };
    // The leading part of `u s vh`.
    let leading = |u: &Mat, s: &Mat, vh: &Mat, kept: usize| {
        let vh = vh.t().columns(0..kept).t();
        let s = Mat::from_fn(kept, kept, |i, j| s.at(i, j));
        u.columns(0..kept).dot(&s).dot(&vh)
    };
    for ratio in [2, 4, 8] {
        let tall = random::<f64>(6, 4 * ratio, 4);
        // A wide matrix goes the same way through its adjoint.
        let adjoint = random::<f64>(7, 4, 4 * ratio).h();
        for a in [tall, adjoint] {
            let x = single::<f64>(&a);
            let qr = HouseholderQr::factor(&mut engine, &x).unwrap();
            let r = qr.r(&mut engine, QrGauge::Raw).unwrap();
            let [small, s, vh] = svd(&mut engine, &r);
            let [thin, thin_s, thin_vh] = svd(&mut engine, &x);
            s.near(&thin_s, 1e-12);
            for kept in [1, 2, 4] {
                let block = single::<f64>(&small.columns(0..kept));
                let u = qr.apply_q(&mut engine, &block, QrGauge::Raw).unwrap();
                let u = mats(&u).remove(0);
                u.orthonormal(1e-12);
                leading(&u, &s, &vh, kept).near(&leading(&thin, &thin_s, &thin_vh, kept), 1e-12);
            }
        }
    }
}

#[test]
fn wrong_operands_are_refused_before_anything_runs() {
    let mut engine = serial();
    let e = &mut engine;
    let of = |dims: &[usize]| tensor::<f64>(dims, &noise::<f64>(0, dims.iter().product()));
    let qr = HouseholderQr::factor(e, of(&[4, 2])).unwrap();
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
    assert!(matches!(qr.append(e, of(&[3, 1])), Err(Error::Shape)));
    assert!(matches!(qr.append(e, &single), Err(Error::Unsupported)));
    let integers = Tensor::new([2, 2], &[1_i64, 2, 3, 4]).unwrap();
    let refused = HouseholderQr::factor(e, &integers);
    assert!(matches!(refused, Err(Error::Unsupported)));
    assert!(matches!(
        HouseholderQr::factor(e, of(&[2])),
        Err(Error::Shape)
    ));
    // More columns of `q` than the product can have.
    let wide = HouseholderQr::from_factors(e, of(&[2, 3]), of(&[3, 3]));
    assert!(matches!(wide, Err(Error::Shape)));
}

fn complex_state_edge<T: Num>(diagonal: C, overflows: bool) {
    let mut engine = serial();
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let a = tensor::<T>(&[1, 2], &[diagonal, c(2.0, 0.0)]);
    let qr = HouseholderQr::factor(&mut engine, &a).unwrap();

    // Ungauged: the finite diagonal is preserved with its exact bits (not cleared).
    let raw_q = values(&qr.q_columns(&mut engine, 0..1, QrGauge::Raw).unwrap());
    let raw_r = values(&qr.r(&mut engine, QrGauge::Raw).unwrap());
    assert_eq!(raw_q, [c(1.0, 0.0)]);
    assert_eq!(
        bits(&qr.r(&mut engine, QrGauge::Raw).unwrap())[0],
        bits(&a)[0]
    );
    assert_eq!(raw_r[1], c(2.0, 0.0));

    // Positive gauge: finite unit phase even when `|diagonal|` overflows or is subnormal.
    // Before tlinalg 0.17.2 (`3c516ca`), an overflowing complex diagonal produced `q = [0]`,
    // `r = [0, 0]`, and `apply_q([1]) = [0]`.
    let q = values(
        &qr.q_columns(&mut engine, 0..1, QrGauge::PositiveDiagonal)
            .unwrap(),
    )[0];
    let r = values(&qr.r(&mut engine, QrGauge::PositiveDiagonal).unwrap());
    let one = tensor::<T>(&[1, 1], &[c(1.0, 0.0)]);
    let applied = values(
        &qr.apply_q(&mut engine, &one, QrGauge::PositiveDiagonal)
            .unwrap(),
    )[0];
    let expected_phase = c(half, half);
    let expected_right = c(2.0 * half, -2.0 * half);
    assert!(q.re.is_finite() && q.im.is_finite(), "{q}");
    assert!((q - expected_phase).norm() <= 4.0 * T::EPS, "{q}");
    assert!((applied - q).norm() <= 4.0 * T::EPS, "{applied} vs {q}");
    if overflows {
        assert_eq!(r[0], c(f64::INFINITY, 0.0));
    } else {
        assert!(
            r[0].re.is_finite() && r[0].re > 0.0 && r[0].im == 0.0,
            "{}",
            r[0]
        );
    }
    assert!(r[1].re.is_finite() && r[1].im.is_finite(), "{}", r[1]);
    assert!((r[1] - expected_right).norm() <= 8.0 * T::EPS, "{}", r[1]);

    if overflows {
        // The Householder state agrees with dense `Qr` under `PositiveDiagonal`.
        let dense = apply_outputs(
            &Qr {
                gauge: QrGauge::PositiveDiagonal,
            },
            &mut engine,
            [&a],
        )
        .unwrap();
        let dense_q = values(&dense[0])[0];
        let dense_r = values(&dense[1]);
        assert!((q - dense_q).norm() <= 4.0 * T::EPS, "{q} vs {dense_q}");
        assert_eq!(r[0], dense_r[0]);
        assert!(
            (r[1] - dense_r[1]).norm() <= 8.0 * T::EPS,
            "{} vs {}",
            r[1],
            dense_r[1]
        );
    }
}

fn subnormal_and_tiny_columns<T: Num>(tiny: C, min_positive: f64) {
    let mut engine = serial();

    // A `2 x 1` column whose head and tail are subnormal keeps a nonzero diagonal and unit `q`.
    let subnormal_col = tensor::<T>(&[2, 1], &[tiny, tiny]);
    let qr = HouseholderQr::factor(&mut engine, &subnormal_col).unwrap();
    let raw_r = values(&qr.r(&mut engine, QrGauge::Raw).unwrap());
    assert!(raw_r[0].norm() > 0.0, "{}", raw_r[0]);
    let r = values(&qr.r(&mut engine, QrGauge::PositiveDiagonal).unwrap())[0];
    let q = values(
        &qr.q_columns(&mut engine, 0..1, QrGauge::PositiveDiagonal)
            .unwrap(),
    );
    assert!(r.re.is_finite() && r.re > 0.0 && r.im == 0.0, "{r}");
    assert!(
        q.iter().all(|v| v.re.is_finite() && v.im.is_finite()),
        "{q:?}"
    );
    let norm_sqr: f64 = q.iter().map(|v| v.norm_sqr()).sum();
    assert!((norm_sqr - 1.0).abs() <= 8.0 * T::EPS, "{norm_sqr}");

    // A tiny-normal head below `safmin = MIN_POSITIVE / EPSILON` with a subnormal tail keeps
    // the tail's contribution instead of falling back to the identity reflector (`q = [1, 0]`).
    let head = c(min_positive, 0.0);
    let tail = c(0.75 * min_positive, 0.0);
    let expected_r = 1.25 * min_positive;
    let tiny_normal_col = tensor::<T>(&[2, 1], &[head, tail]);
    let qr = HouseholderQr::factor(&mut engine, &tiny_normal_col).unwrap();
    let r = values(&qr.r(&mut engine, QrGauge::PositiveDiagonal).unwrap())[0];
    let q = values(
        &qr.q_columns(&mut engine, 0..1, QrGauge::PositiveDiagonal)
            .unwrap(),
    );
    assert!(r.re.is_finite() && r.re > 0.0 && r.im == 0.0, "{r}");
    assert!(
        (r.re - expected_r).abs() <= 8.0 * T::EPS * expected_r,
        "{r} vs {expected_r:e}"
    );
    assert!((q[0] - c(0.8, 0.0)).norm() <= 8.0 * T::EPS, "{}", q[0]);
    assert!((q[1] - c(0.6, 0.0)).norm() <= 8.0 * T::EPS, "{}", q[1]);
}

#[test]
fn the_positive_gauge_keeps_finite_unit_phases_at_overflow_and_subnormal_scales() {
    let mut engine = serial();

    // Real `1 x 2` subnormal head: preserved with exact bits (0.17.1 / `3c516ca` cleared to 0).
    let tiny_f64 = f64::from_bits(1);
    let a_f64 = tensor::<f64>(&[1, 2], &[c(tiny_f64, 0.0), c(2.0, 0.0)]);
    let qr_f64 = HouseholderQr::factor(&mut engine, &a_f64).unwrap();
    for gauge in GAUGES {
        assert_eq!(
            values(&qr_f64.r(&mut engine, gauge).unwrap()),
            [c(tiny_f64, 0.0), c(2.0, 0.0)]
        );
        assert_eq!(
            values(&qr_f64.q_columns(&mut engine, 0..1, gauge).unwrap()),
            [c(1.0, 0.0)]
        );
    }
    let tiny_f32 = f32::from_bits(1) as f64;
    let a_f32 = tensor::<f32>(&[1, 2], &[c(tiny_f32, 0.0), c(2.0, 0.0)]);
    let qr_f32 = HouseholderQr::factor(&mut engine, &a_f32).unwrap();
    for gauge in GAUGES {
        assert_eq!(
            values(&qr_f32.r(&mut engine, gauge).unwrap()),
            [c(tiny_f32, 0.0), c(2.0, 0.0)]
        );
        assert_eq!(
            values(&qr_f32.q_columns(&mut engine, 0..1, gauge).unwrap()),
            [c(1.0, 0.0)]
        );
    }

    // Complex `1 x 2` overflowing and subnormal diagonals.
    complex_state_edge::<C>(c(1.5e308, 1.5e308), true);
    complex_state_edge::<C>(c(tiny_f64, tiny_f64), false);
    complex_state_edge::<Complex32>(c(3.0e38, 3.0e38), true);
    complex_state_edge::<Complex32>(c(tiny_f32, tiny_f32), false);

    // `2 x 1` subnormal and tiny-normal-head/subnormal-tail columns (safmin lift).
    subnormal_and_tiny_columns::<f64>(c(tiny_f64, 0.0), f64::MIN_POSITIVE);
    subnormal_and_tiny_columns::<f32>(c(tiny_f32, 0.0), f32::MIN_POSITIVE as f64);
    subnormal_and_tiny_columns::<C>(c(tiny_f64, tiny_f64), f64::MIN_POSITIVE);
    subnormal_and_tiny_columns::<Complex32>(c(tiny_f32, tiny_f32), f32::MIN_POSITIVE as f64);
}
