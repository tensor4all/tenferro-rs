//! The shared update `y = alpha * x + beta * y` (K4), compared with direct
//! arithmetic on every element.

use std::{fmt::Debug, slice::from_mut};

use num_complex::{Complex32, Complex64};
use tenferro_core::{
    engine::{Device, Engine},
    layout::Layout,
    op::{apply, run_into, run_into_with_modes, Combine, Error, Input},
    target::{Coeff, TargetMode},
    tensor::{Element, Tensor},
};

struct Host;
impl Device for Host {}

/// Elements in column-major order.
fn logical<T: Element>(tensor: &Tensor) -> Vec<T> {
    let guard = tensor.map().unwrap();
    let view = guard.host::<T>().unwrap();
    let mut offsets = vec![view.offset()];
    for (&dim, &stride) in view.dims().iter().zip(view.strides()) {
        offsets = (0..dim as isize)
            .flat_map(|i| offsets.iter().map(move |offset| offset + i * stride))
            .collect();
    }
    offsets.iter().map(|&i| view.data()[i as usize]).collect()
}

/// A 2 x 3 tensor with a gap after each column; the gaps hold `gap`.
fn padded<T: Element>(values: &[T; 6], gap: T) -> Tensor {
    let [a, b, c, d, e, f] = *values;
    let layout = Layout::new(&[2, 3], &[1, 3], 0).unwrap();
    Tensor::from_host_buffer(layout, vec![a, b, gap, c, d, gap, e, f].into())
        .ok()
        .unwrap()
        .into_dyn()
}

/// Operands with the elements of `values` in three layouts.
fn operands<T: Element>(values: &[T; 6]) -> [Tensor; 3] {
    let [a, b, c, d, e, f] = *values;
    let compact = Tensor::new([2, 3], values).unwrap().into_dyn();
    let permuted = Tensor::new([3, 2], &[a, c, e, b, d, f]).unwrap().t();
    let layout = Layout::new(&[2, 3], &[-1, -2], 5).unwrap();
    let reversed = Tensor::from_host_buffer(layout, vec![f, e, d, c, b, a].into())
        .ok()
        .unwrap();
    [compact, permuted.into_dyn(), reversed.into_dyn()]
}

/// `convert` makes an element, or a coefficient, from its two components.
fn check<T: Element + PartialEq + Debug>(
    convert: impl Fn(f64, f64) -> T,
    update: impl Fn(T, T, T, T) -> T,
    nan: T,
) {
    // Small integers and halves: the arithmetic is exact in every dtype.
    let x = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0].map(|v| convert(v, v + 1.0));
    let old = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0].map(|v| convert(v, -v));
    let complex = convert(0.0, 1.0) != convert(0.0, 0.0);
    let im = if complex { 0.5 } else { 0.0 };
    let (alpha, beta) = (Coeff::complex(2.0, im), Coeff::complex(-0.5, im));
    let gap = convert(77.0, 0.0);
    let zero = convert(0.0, 0.0);
    let mut engine = Engine::new(Host);

    for operand in &operands(&x) {
        for conj in [false, true] {
            let input = || match conj {
                true => Input::from(operand).conj(),
                false => Input::from(operand),
            };
            let x = x.map(|v| if conj { v.conjugate() } else { v });
            let scaled = |beta: Coeff, old: &[T; 6]| -> Vec<T> {
                let (a, b) = (convert(alpha.re, alpha.im), convert(beta.re, beta.im));
                x.iter()
                    .zip(old)
                    .map(|(&x, &y)| update(a, x, b, y))
                    .collect()
            };

            let fresh = apply(&Combine, &mut engine, [input()]).unwrap();
            assert_eq!(logical::<T>(&fresh), x);

            let mut y = padded(&old, gap);
            run_into(&Combine, &mut engine, [input()], from_mut(&mut y)).unwrap();
            assert_eq!(logical::<T>(&y), x);

            let mut y = padded(&old, gap);
            let mode = [TargetMode::Combine { alpha, beta }];
            run_into_with_modes(&Combine, &mut engine, [input()], from_mut(&mut y), &mode).unwrap();
            assert_eq!(logical::<T>(&y), scaled(beta, &old));
            let guard = y.map().unwrap();
            let data = guard.host::<T>().unwrap().data();
            assert_eq!([data[2], data[5]], [gap; 2], "padding changed");

            // With beta == 0 the old NaN is never read.
            let mut y = padded(&[nan; 6], gap);
            let beta = Coeff::real(0.0);
            let mode = [TargetMode::Combine { alpha, beta }];
            run_into_with_modes(&Combine, &mut engine, [input()], from_mut(&mut y), &mode).unwrap();
            assert_eq!(logical::<T>(&y), scaled(beta, &[zero; 6]));
        }
    }
}

#[test]
fn every_arithmetic_dtype_and_layout_matches_direct_arithmetic() {
    check(|re, _| re as f32, |a, x, b, y| a * x + b * y, f32::NAN);
    check(|re, _| re, |a, x, b, y| a * x + b * y, f64::NAN);
    check(
        |re, im| Complex32::new(re as f32, im as f32),
        |a, x, b, y| a * x + b * y,
        Complex32::new(f32::NAN, f32::NAN),
    );
    check(
        Complex64::new,
        |a, x, b, y| a * x + b * y,
        Complex64::new(f64::NAN, f64::NAN),
    );
}

/// Every destination layout of `operands`, with each operand: equal strides,
/// both contiguous, and different orders.
#[test]
fn dense_destinations_in_any_order_match_direct_arithmetic() {
    let c = |re: f64, im: f64| Complex64::new(re, im);
    let x = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0].map(|v| c(v, v + 1.0));
    let old = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0].map(|v| c(v, -v));
    let mut engine = Engine::new(Host);
    for (alpha, beta) in [
        (c(1.0, 0.0), c(0.0, 0.0)),
        (c(2.0, 0.5), c(0.0, 0.0)),
        (c(1.0, 0.0), c(1.0, 0.0)),
        (c(2.0, 0.5), c(-0.5, 0.5)),
    ] {
        let mode = [TargetMode::Combine {
            alpha: Coeff::complex(alpha.re, alpha.im),
            beta: Coeff::complex(beta.re, beta.im),
        }];
        for operand in &operands(&x) {
            for mut y in operands(&old) {
                let want: Vec<_> = (0..6).map(|i| alpha * x[i] + beta * old[i]).collect();
                run_into_with_modes(&Combine, &mut engine, [operand], from_mut(&mut y), &mode)
                    .unwrap();
                assert_eq!(logical::<Complex64>(&y), want);

                let input = Input::from(operand).conj();
                run_into(&Combine, &mut engine, [input], from_mut(&mut y)).unwrap();
                assert_eq!(logical::<Complex64>(&y), x.map(|x| x.conj()));
            }
        }
    }
}

/// `1 * (inf + 0i)` is `inf + NaN i`; a copy must not multiply.
#[test]
fn a_copy_keeps_values_that_are_not_finite() {
    let mut engine = Engine::new(Host);
    let x = Tensor::new([1], &[Complex64::new(f64::INFINITY, 0.0)]).unwrap();
    let mut y = Tensor::new([1], &[Complex64::new(1.0, 1.0)])
        .unwrap()
        .into_dyn();
    let mode = [TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(0.0),
    }];
    let x = x.into_dyn();
    run_into_with_modes(&Combine, &mut engine, [&x], from_mut(&mut y), &mode).unwrap();
    assert_eq!(logical::<Complex64>(&y), logical::<Complex64>(&x));
}

#[test]
fn beta_zero_does_not_read_a_nan_destination() {
    let mut engine = Engine::new(Host);
    let x = Tensor::new(
        [2, 2],
        &[
            Complex64::new(1.0, 2.0),
            Complex64::new(-3.0, 0.5),
            Complex64::new(0.0, -1.0),
            Complex64::new(4.0, 0.0),
        ],
    )
    .unwrap()
    .into_dyn();
    let nan = Complex64::new(f64::NAN, f64::NAN);
    let gap = Complex64::new(7.0, 0.0);
    let layout = Layout::new(&[2, 2], &[1, 3], 0).unwrap();
    let mut y = Tensor::from_host_buffer(layout, vec![nan, nan, gap, nan, nan, nan].into())
        .ok()
        .unwrap()
        .into_dyn();
    let mode = [TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(0.0),
    }];
    run_into_with_modes(&Combine, &mut engine, [&x], from_mut(&mut y), &mode).unwrap();
    assert_eq!(
        logical::<Complex64>(&y),
        [
            Complex64::new(1.0, 2.0),
            Complex64::new(-3.0, 0.5),
            Complex64::new(0.0, -1.0),
            Complex64::new(4.0, 0.0),
        ]
    );
    let guard = y.map().unwrap();
    assert_eq!(guard.host::<Complex64>().unwrap().data()[2], gap);
}

#[test]
fn elements_without_arithmetic_are_copied_but_not_combined() {
    let mut engine = Engine::new(Host);
    let x = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    let mut y = Tensor::new([2], &[false, false]).unwrap().into_dyn();
    let mode = [TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(1.0),
    }];
    assert!(run_into_with_modes(&Combine, &mut engine, [&x], from_mut(&mut y), &mode).is_err());
    assert_eq!(logical::<bool>(&y), [false, false]);
    run_into(&Combine, &mut engine, [&x], from_mut(&mut y)).unwrap();
    assert_eq!(logical::<bool>(&y), [true, false]);

    let x = Tensor::new([2], &[3_i64, 4]).unwrap().into_dyn();
    let y = apply(&Combine, &mut engine, [&x]).unwrap();
    assert_eq!(logical::<i64>(&y), [3, 4]);
}

#[test]
fn combine_takes_exactly_one_operand() {
    let mut engine = Engine::new(Host);
    let x = Tensor::new([1], &[1.0]).unwrap().into_dyn();
    let result = apply(&Combine, &mut engine, [&x, &x]);
    assert!(matches!(result, Err(Error::Shape)));
}
