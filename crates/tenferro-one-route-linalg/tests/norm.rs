//! Norms over every choice of axes, against a direct evaluation of their
//! definitions, and their boundary cases.

mod common;

use common::{c, dims, input, linalg_error, noise, tensor, values, views, Num, C};
use tenferro_core::{
    op::{apply, Error},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_linalg::{LinalgError, Norm, NormOrd, Svdvals};

const ORDS: [NormOrd; 10] = [
    NormOrd::Frobenius,
    NormOrd::Zero,
    NormOrd::Inf,
    NormOrd::NegInf,
    NormOrd::P(1.0),
    NormOrd::P(-1.0),
    NormOrd::P(2.0),
    NormOrd::P(-2.0),
    NormOrd::P(3.0),
    NormOrd::P(0.5),
];

fn run(op: &Norm, x: &Tensor) -> Result<Tensor, Error> {
    apply(op, &mut serial(), [x])
}

fn numbers(op: &Norm, x: &Tensor) -> Vec<f64> {
    values(&run(op, x).unwrap()).iter().map(|x| x.re).collect()
}

fn real(dims: &[usize], data: &[f64]) -> Tensor {
    let data: Vec<C> = data.iter().map(|&x| c(x, 0.0)).collect();
    tensor::<f64>(dims, &data)
}

fn max(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(f64::NEG_INFINITY, f64::max)
}

fn min(x: impl Iterator<Item = f64>) -> f64 {
    x.fold(f64::INFINITY, f64::min)
}

/// The norm of the elements `x` as one vector.
fn vector_norm(ord: NormOrd, x: &[C]) -> f64 {
    let modulus = || x.iter().map(|x| x.norm());
    match ord {
        NormOrd::Frobenius => modulus().map(|x| x * x).sum::<f64>().sqrt(),
        NormOrd::Zero => modulus().filter(|&x| x != 0.0).count() as f64,
        NormOrd::Inf => max(modulus()),
        NormOrd::NegInf => min(modulus()),
        NormOrd::P(p) => modulus().map(|x| x.powf(p)).sum::<f64>().powf(1.0 / p),
    }
}

/// The norm of a column-major `m x n` matrix.
fn matrix_norm(ord: NormOrd, m: usize, x: &[C]) -> f64 {
    let n = x.len() / m;
    let columns = || x.chunks_exact(m).map(|x| x.iter().map(|x| x.norm()).sum());
    let rows = || (0..m).map(|i| x[i..].iter().step_by(m).map(|x| x.norm()).sum());
    let singular = || {
        let s = apply(&Svdvals, &mut serial(), [&tensor::<C>(&[m, n], x)]).unwrap();
        values(&s).into_iter().map(|x| x.re)
    };
    match ord {
        NormOrd::Inf => max(rows()),
        NormOrd::NegInf => min(rows()),
        NormOrd::P(1.0) => max(columns()),
        NormOrd::P(-1.0) => min(columns()),
        NormOrd::P(2.0) => max(singular()),
        NormOrd::P(-2.0) => min(singular()),
        _ => vector_norm(ord, x),
    }
}

/// The reference for a column-major tensor `[d0, d1, d2]`.
fn reference(ord: NormOrd, extents: [usize; 3], axes: &[usize], x: &[C]) -> Vec<f64> {
    let kept: Vec<usize> = (0..3).filter(|axis| !axes.contains(axis)).collect();
    // The positions of a mixed-radix counter over `list`, the first fastest.
    let positions = |list: &[usize]| -> Vec<usize> {
        let stride = |axis: usize| extents[..axis].iter().product::<usize>();
        list.iter().fold(vec![0], |all, &axis| {
            (0..extents[axis])
                .flat_map(|i| all.iter().map(move |at| at + i * stride(axis)))
                .collect()
        })
    };
    let reduced = positions(axes);
    positions(&kept)
        .into_iter()
        .map(|start| {
            let x: Vec<C> = reduced.iter().map(|at| x[start + at]).collect();
            match axes {
                [] => x[0].norm(),
                [rows, _] => matrix_norm(ord, extents[*rows], &x),
                _ => vector_norm(ord, &x),
            }
        })
        .collect()
}

fn every_order_and_axis<T: Num>() {
    let extents = [2, 3, 4];
    let mut x = noise::<T>(1, 24);
    x[7] = c(0.0, 0.0);
    let views = views::<T>(&extents, &x);
    for axes in [
        &[][..],
        &[0],
        &[1],
        &[2],
        &[0, 1],
        &[1, 0],
        &[0, 2],
        &[2, 0],
        &[2, 1],
        &[0, 1, 2],
        &[2, 0, 1],
    ] {
        let signed: Vec<isize> = axes.iter().map(|&axis| axis as isize).collect();
        let negative = signed.iter().map(|axis| axis - 3);
        for ord in ORDS {
            let expected = reference(ord, extents, axes, &x);
            let shape = |keep: bool| -> Vec<usize> {
                let all = extents.iter().enumerate();
                all.filter(|(axis, _)| keep || !axes.contains(axis))
                    .map(|(axis, &dim)| if axes.contains(&axis) { 1 } else { dim })
                    .collect()
            };
            for (name, x, conj) in &views {
                for (keep, op) in [
                    (false, Norm::new(ord).axes(signed.clone())),
                    (true, Norm::new(ord).axes(negative.clone()).keep_dims(true)),
                ] {
                    let y = apply(&op, &mut serial(), [input(x, *conj)]).unwrap();
                    assert_eq!(dims(&y), shape(keep), "{op:?}");
                    let wide = matches!(T::TYPE, DType::F64 | DType::C64);
                    assert_eq!(y.dtype(), if wide { DType::F64 } else { DType::F32 });
                    for (y, expected) in values(&y).iter().zip(&expected) {
                        let error = (y.re - expected).abs();
                        let tolerance = 100.0 * T::EPS * expected.abs().max(1.0);
                        let same = y.re == *expected || error <= tolerance;
                        assert!(same, "{op:?} {name}: {} {expected}", y.re);
                    }
                }
            }
        }
    }
}

#[test]
fn every_order_over_every_choice_of_axes_follows_its_definition() {
    all_dtypes!(every_order_and_axis());
}

#[test]
fn more_reduced_axes_than_two_leave_the_others_in_place() {
    let x: Vec<f64> = (0..36).map(|i| f64::from(i) - 17.0).collect();
    let x = Tensor::new([2, 3, 1, 3, 2], &x).unwrap().into_dyn();
    let y = numbers(&Norm::new(NormOrd::P(1.0)).axes([4, 0, 2, 1]), &x);
    // The moduli at the three positions of the axis that stays.
    let kept = |k: i32| {
        let at = move |i: i32, l: i32| (f64::from(i + 6 * k + 18 * l) - 17.0).abs();
        (0..6).flat_map(move |i| (0..2).map(move |l| at(i, l)))
    };
    let sums: Vec<f64> = (0..3).map(|k| kept(k).sum()).collect();
    assert_eq!(y, sums);
    let y = numbers(&Norm::new(NormOrd::Inf).axes([4, 0, 2, 1]), &x);
    let largest: Vec<f64> = (0..3).map(|k| max(kept(k))).collect();
    assert_eq!(y, largest);
}

#[test]
fn a_default_norm_reduces_all_axes() {
    let x = real(&[2, 2], &[2.0, 0.0, 0.0, 4.0]);
    let y = run(&Norm::default(), &x).unwrap();
    assert!(dims(&y).is_empty());
    assert!((values(&y)[0].re - 20.0_f64.sqrt()).abs() < 1e-12);
    // A scalar has no axis, so its norm is its modulus for every order.
    for ord in ORDS {
        assert_eq!(numbers(&Norm::new(ord), &real(&[], &[-3.0])), [3.0]);
    }
}

#[test]
fn matrix_norms_know_rows_from_columns() {
    let x = real(&[2, 2, 2], &[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]);
    // The rows are along the last axis here.
    let y = |ord| numbers(&Norm::new(ord).axes([2, 0]), &x);
    assert_eq!(y(NormOrd::P(1.0)), [8.0, 12.0]);
    assert_eq!(y(NormOrd::P(-1.0)), [6.0, 10.0]);
    assert_eq!(y(NormOrd::Inf), [11.0, 15.0]);
    assert_eq!(y(NormOrd::NegInf), [3.0, 7.0]);
}

#[test]
fn spectral_norms_of_known_spectra() {
    let root = 2.0_f64.sqrt();
    let signed = real(&[2, 2], &[1.0, 1.0, 1.0, -1.0]);
    let i = c(0.0, 1.0);
    let complex = tensor::<C>(&[2, 2], &[i, i, i, -i]);
    for p in [2.0, -2.0] {
        for x in [&signed, &complex] {
            assert!((numbers(&Norm::new(NormOrd::P(p)), x)[0] - root).abs() < 1e-12);
        }
    }
    let lacking = real(&[2, 3], &[3.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let repeated = real(&[2, 3], &[3.0, 0.0, 0.0, 3.0, 0.0, 0.0]);
    let y = |p, x| numbers(&Norm::new(NormOrd::P(p)), x)[0];
    assert!((y(2.0, &lacking) - 3.0).abs() < 1e-12);
    assert!((y(2.0, &repeated) - 3.0).abs() < 1e-12);
    assert!(y(-2.0, &lacking).abs() < 1e-12);
}

#[test]
fn the_count_of_nonzeros_has_nan_and_no_signed_zero() {
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    let op = Norm::new(NormOrd::Zero);
    for (x, expected) in [
        (vec![nan, 0.0, 2.0], 2.0),
        (vec![nan, 1.0], 2.0),
        (vec![-0.0, 0.0, -0.0], 0.0),
        (vec![inf, -inf, 0.0], 2.0),
        (vec![inf, 0.0], 1.0),
    ] {
        assert_eq!(numbers(&op, &real(&[x.len()], &x)), [expected], "{x:?}");
    }
    for (x, expected) in [
        (vec![c(nan, 0.0), c(0.0, 0.0), c(0.0, 1.0)], 2.0),
        (vec![c(0.0, nan), c(0.0, 0.0)], 1.0),
        (vec![c(-0.0, -0.0), c(0.0, 0.0)], 0.0),
        (vec![c(inf, 0.0), c(-inf, -inf), c(0.0, 0.0)], 2.0),
    ] {
        assert_eq!(numbers(&op, &tensor::<C>(&[x.len()], &x)), [expected]);
    }
    assert_eq!(numbers(&op, &real(&[2, 2], &[nan, 0.0, 3.0, 0.0])), [2.0]);
}

#[test]
fn a_nan_reaches_every_norm_but_the_count() {
    // Not first and not last, where a comparison could lose it.
    let mut x = vec![1.0; 24];
    x[13] = f64::NAN;
    let x = real(&[4, 6], &x);
    for ord in ORDS {
        if ord == NormOrd::Zero {
            continue;
        }
        if let NormOrd::P(2.0 | -2.0) = ord {
            // The provider has no singular values of such a matrix.
            linalg_error(run(&Norm::new(ord), &x));
            continue;
        }
        assert!(numbers(&Norm::new(ord), &x)[0].is_nan(), "{ord:?}");
        let y = numbers(&Norm::new(ord).axes([0]), &x);
        let is_nan: Vec<bool> = y.iter().map(|y| y.is_nan()).collect();
        assert_eq!(is_nan, [false, false, false, true, false, false], "{ord:?}");
    }
}

#[test]
fn a_sum_over_nothing_is_a_real_zero_and_an_extreme_is_refused() {
    let empty = |dims: &[usize]| tensor::<C>(dims, &[]);
    for ord in [
        NormOrd::Frobenius,
        NormOrd::Zero,
        NormOrd::P(1.0),
        NormOrd::P(3.0),
    ] {
        let y = run(&Norm::new(ord).axes([0]), &empty(&[0, 2])).unwrap();
        assert_eq!(y.dtype(), DType::F64);
        assert_eq!(values(&y), [c(0.0, 0.0); 2]);
    }
    let shape = |op: Norm, dims: &[usize]| {
        let result = run(&op, &empty(dims));
        assert!(matches!(result, Err(Error::Shape)), "{op:?} {result:?}");
    };
    for ord in [NormOrd::Inf, NormOrd::NegInf] {
        shape(Norm::new(ord), &[0]);
        shape(Norm::new(ord).axes([0]), &[0, 2]);
        shape(Norm::new(ord), &[2, 0, 2]);
        // No row; but a row without elements has the sum zero.
        shape(Norm::new(ord), &[0, 2]);
        assert_eq!(numbers(&Norm::new(ord), &empty(&[2, 0])), [0.0]);
    }
    for p in [1.0, -1.0] {
        shape(Norm::new(NormOrd::P(p)), &[2, 0]);
        assert_eq!(numbers(&Norm::new(NormOrd::P(p)), &empty(&[0, 2])), [0.0]);
    }
    for p in [2.0, -2.0] {
        shape(Norm::new(NormOrd::P(p)), &[2, 0]);
        shape(Norm::new(NormOrd::P(p)), &[0, 2]);
    }
    // Nothing is computed when there is no result.
    for ord in ORDS {
        let y = run(&Norm::new(ord).axes([0, 1]), &empty(&[2, 2, 0])).unwrap();
        assert_eq!(dims(&y), [0]);
        let y = run(&Norm::new(ord).axes([]), &empty(&[2, 0])).unwrap();
        assert_eq!(dims(&y), [2, 0]);
    }
}

/// The extreme is over the rows or the columns that the order of `axes` names,
/// not over the axis that comes first in the tensor.
#[test]
fn axes_in_any_order_know_which_extreme_is_over_nothing() {
    let x = tensor::<f64>(&[3, 4, 0], &[]);
    let (row_sums, column_sums) = (
        [NormOrd::Inf, NormOrd::NegInf],
        [NormOrd::P(1.0), NormOrd::P(-1.0)],
    );
    // Three rows without elements, or no row; and the same for the columns.
    for (axes, zero, refused) in [
        ([0, 2], row_sums, column_sums),
        ([2, 0], column_sums, row_sums),
    ] {
        for ord in zero {
            assert_eq!(numbers(&Norm::new(ord).axes(axes), &x), [0.0; 4], "{ord:?}");
        }
        for ord in refused {
            let result = run(&Norm::new(ord).axes(axes), &x);
            assert!(matches!(result, Err(Error::Shape)), "{ord:?} {axes:?}");
        }
        for ord in [NormOrd::Frobenius, NormOrd::Zero, NormOrd::P(3.0)] {
            assert_eq!(numbers(&Norm::new(ord).axes(axes), &x), [0.0; 4], "{ord:?}");
        }
    }
    // More than two axes, in any order: a sum is zero and an extreme refused.
    let reduced = |ord| run(&Norm::new(ord).axes([2, 0, 1]), &x);
    assert_eq!(values(&reduced(NormOrd::P(1.0)).unwrap()), [c(0.0, 0.0)]);
    assert!(matches!(reduced(NormOrd::Inf), Err(Error::Shape)));
}

#[test]
fn axes_and_orders_that_do_not_exist_are_refused() {
    let x = real(&[2, 2], &[1.0; 4]);
    let empty = real(&[0, 2], &[]);
    for axes in [
        &[2][..],
        &[-3],
        &[0, 0],
        &[0, -2],
        &[isize::MIN],
        &[isize::MAX],
    ] {
        for x in [&x, &empty] {
            let result = run(&Norm::default().axes(axes.iter().copied()), x);
            assert!(matches!(result, Err(Error::Shape)), "{axes:?}");
        }
    }
    for p in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = linalg_error(run(&Norm::new(NormOrd::P(p)), &x));
        let expected = matches!(
            error,
            LinalgError::InvalidArgument {
                op: "norm",
                argument: "ord",
                ..
            }
        );
        assert!(expected, "{error}");
    }
    // An order that the real dtype cannot hold, or whose inverse it cannot.
    let refused = |p: f64, x: &Tensor| {
        let error = linalg_error(run(&Norm::new(NormOrd::P(p)), x));
        assert!(matches!(error, LinalgError::InvalidArgument { .. }), "{p}");
    };
    let two = [c(2.0, 0.0)];
    for p in [1e-50, -1e-50, 1e-39, -1e-39, 1e39, 1e300] {
        refused(p, &tensor::<f32>(&[1], &two));
        refused(p, &tensor::<num_complex::Complex32>(&[1], &two));
    }
    for p in [1e-309, -1e-309, f64::from_bits(1)] {
        refused(p, &tensor::<f64>(&[1], &two));
        refused(p, &tensor::<C>(&[1], &two));
    }
    for p in [0.01, -0.01, 64.0] {
        let y = numbers(&Norm::new(NormOrd::P(p)), &tensor::<f32>(&[1], &two));
        assert!((y[0] - 2.0).abs() < 1e-4, "{p}: {y:?}");
    }
    let integers = Tensor::new([2], &[1_i64, 2]).unwrap().into_dyn();
    let result = run(&Norm::default(), &integers);
    assert!(matches!(result, Err(Error::Unsupported)));
    assert!(matches!(
        apply(&Norm::default(), &mut serial(), [&x, &x]),
        Err(Error::Shape)
    ));
}

/// Both powers of one are exact for every order, so a small or a large order is
/// no reason to refuse the norm.
#[test]
fn an_order_whose_exponents_the_dtype_holds_is_computed() {
    fn check<T: Num>(orders: &[f64]) {
        let one = tensor::<T>(&[1], &[c(1.0, 0.0)]);
        for p in orders.iter().flat_map(|&p| [p, -p]) {
            assert_eq!(numbers(&Norm::new(NormOrd::P(p)), &one), [1.0], "{p:e}");
        }
    }
    let single = [1e-38, 1e-16, 1e-8, 1e38];
    check::<f32>(&single);
    check::<num_complex::Complex32>(&single);
    let double = [1e-308, 1e-50, 1e-16, 1e300, f64::MAX];
    check::<f64>(&double);
    check::<C>(&double);
}

/// As in the published route: the squares are summed as they are.
#[test]
fn a_sum_of_squares_beyond_the_range_is_infinite() {
    let x = real(&[2], &[1e200, 1e200]);
    assert_eq!(numbers(&Norm::default(), &x), [f64::INFINITY]);
    assert_eq!(numbers(&Norm::new(NormOrd::Inf), &x), [1e200]);
}
