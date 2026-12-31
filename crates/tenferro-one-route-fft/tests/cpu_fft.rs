use num_complex::{Complex32, Complex64};
use tenferro_core::{
    layout::Layout,
    op::{
        apply, run_into, run_into_with_modes, Dim, Dims, Input, Meta, Metas, Op, Shapes, Support,
    },
    target::{Coeff, TargetMeta, TargetMode},
    tensor::{DType, Rank, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_fft::{C2c, Direction, Normalisation};

const INPUT: [Complex64; 4] = [
    Complex64::new(1.0, 1.0),
    Complex64::new(2.0, 0.0),
    Complex64::new(3.0, -1.0),
    Complex64::new(5.0, 2.0),
];
const EXPECTED: [Complex64; 4] = [
    Complex64::new(4.0, 0.0),
    Complex64::new(7.0, 2.0),
    Complex64::new(-2.0, 2.0),
    Complex64::new(-3.0, -2.0),
];

fn op() -> C2c {
    C2c {
        axis: -1,
        direction: Direction::Forward,
        normalisation: Normalisation::Backward,
    }
}

fn input() -> Tensor<Complex64, Rank<2>> {
    Tensor::new([2, 2], &INPUT).unwrap()
}

#[test]
fn c2c_through_validated_cpu_entry() {
    let input = input();
    let mut engine = serial();
    let output: Tensor<Complex64, Rank<2>> =
        apply(&op(), &mut engine, [&input]).unwrap().cast().unwrap();
    assert_eq!(output.layout().dims(), &[2, 2]);
    assert_eq!(output.map().unwrap().host().unwrap().data(), &EXPECTED);
}

#[test]
fn a_transform_takes_scratch_only_if_its_plan_or_its_axis_needs_it() {
    let mut engine = serial();
    // The columns are contiguous and the plan of two elements needs nothing.
    let columns = C2c { axis: 0, ..op() };
    let y = apply(&columns, &mut engine, [&input()]).unwrap();
    let c = Complex64::new;
    let sums = [c(3.0, 1.0), c(-1.0, 1.0), c(8.0, 1.0), c(-2.0, -3.0)];
    assert_eq!(y.map().unwrap().host::<Complex64>().unwrap().data(), &sums);
    assert_eq!(engine.usage().scratch_bytes, 0);
    // A row lies with gaps, so it goes through one lane of two elements.
    let y = apply(&op(), &mut engine, [&input()]).unwrap();
    let y = y.map().unwrap();
    assert_eq!(y.host::<Complex64>().unwrap().data(), &EXPECTED);
    assert_eq!(engine.usage().scratch_bytes, 2 * size_of::<Complex64>());
}

#[test]
fn c2c_conjugates_borrowed_and_donated_operands() {
    let mut engine = serial();
    let input = input();
    let reference = Tensor::new([2, 2], &INPUT.map(|x| x.conj())).unwrap();
    let expected = apply(&op(), &mut engine, [&reference]).unwrap();
    let expected_guard = expected.map().unwrap();
    let expected = expected_guard.host::<Complex64>().unwrap();
    let borrowed = apply(&op(), &mut engine, [Input::from(&input).conj()]).unwrap();
    assert_eq!(
        borrowed.map().unwrap().host::<Complex64>().unwrap().data(),
        expected.data()
    );
    assert_eq!(input.map().unwrap().host().unwrap().data(), &INPUT);
    let ptr = input.map().unwrap().host().unwrap().ptr();
    let owned = input.into_dyn();
    let donated = apply(&op(), &mut engine, [Input::from(owned).conj()]).unwrap();
    let guard = donated.map().unwrap();
    let result = guard.host::<Complex64>().unwrap();
    assert_eq!(result.ptr(), ptr);
    assert_eq!(result.data(), expected.data());
}

#[test]
fn c2c_support_reports_native_and_temporary_destinations() {
    let mut engine = serial();
    let op = op();
    let meta = Meta::new(DType::C64, Dims::new(&[2, 2]));
    let compact = Layout::compact(&[2, 2]).unwrap();
    let padded = Layout::new(&[2, 2], &[1, 3], 0).unwrap();
    let combine = TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(1.0),
    };
    for (layout, mode, expected) in [
        (&compact, TargetMode::Overwrite, Support::Native),
        (&padded, TargetMode::Overwrite, Support::WithTemporary),
        (&compact, combine, Support::WithTemporary),
    ] {
        let request = [TargetMeta::host(&meta, layout, mode)];
        let support = op.support(engine.target(), std::slice::from_ref(&meta), &request);
        assert_eq!(support, expected);
    }
    let output = apply(&op, &mut engine, [&input()]).unwrap();
    assert_eq!(
        output.map().unwrap().host::<Complex64>().unwrap().data(),
        &EXPECTED
    );
}

#[test]
fn c2c_overwrite_padded_combine_and_donation() {
    let mut engine = serial();
    let x = input();

    let mut dest: Tensor = Tensor::new([2, 2], &[Complex64::new(f64::NAN, 0.0); 4])
        .unwrap()
        .into_dyn();
    run_into(&op(), &mut engine, [&x], std::slice::from_mut(&mut dest)).unwrap();
    assert_eq!(
        dest.map().unwrap().host::<Complex64>().unwrap().data(),
        &EXPECTED
    );

    let padding = Complex64::new(99.0, -7.0);
    let buffer = hostbuf::Buffer::from(vec![
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        padding,
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
    ]);
    let mut padded: Tensor =
        Tensor::from_host_buffer(Layout::new(&[2, 2], &[1, 3], 0).unwrap(), buffer)
            .ok()
            .unwrap()
            .into_dyn();
    run_into(&op(), &mut engine, [&x], std::slice::from_mut(&mut padded)).unwrap();
    {
        let guard = padded.map().unwrap();
        let data = guard.host::<Complex64>().unwrap().data();
        assert_eq!(data[0], EXPECTED[0]);
        assert_eq!(data[1], EXPECTED[1]);
        assert_eq!(data[2], padding);
        assert_eq!(data[3], EXPECTED[2]);
        assert_eq!(data[4], EXPECTED[3]);
    }

    let old = Complex64::new(1.0, -2.0);
    let mut combined: Tensor = Tensor::new([2, 2], &[old; 4]).unwrap().into_dyn();
    let alpha = Complex64::new(2.0, 1.0);
    let beta = Complex64::new(3.0, -1.0);
    run_into_with_modes(
        &op(),
        &mut engine,
        [&x],
        std::slice::from_mut(&mut combined),
        &[TargetMode::Combine {
            alpha: Coeff::complex(alpha.re, alpha.im),
            beta: Coeff::complex(beta.re, beta.im),
        }],
    )
    .unwrap();
    let got = combined
        .map()
        .unwrap()
        .host::<Complex64>()
        .unwrap()
        .data()
        .to_vec();
    for (got, expected) in got.iter().zip(EXPECTED) {
        assert_eq!(*got, alpha * expected + beta * old);
    }

    let owned: Tensor = input().into_dyn();
    let original = owned.map().unwrap().host::<Complex64>().unwrap().ptr();
    let donated = apply(&op(), &mut engine, [owned]).unwrap();
    assert_eq!(
        donated.map().unwrap().host::<Complex64>().unwrap().ptr(),
        original
    );
    assert_eq!(
        donated.map().unwrap().host::<Complex64>().unwrap().data(),
        &EXPECTED
    );
}

/// From 256 elements on, a caller destination is computed from the operand
/// itself. The lengths cover both sides of that limit, a prime, and a product
/// of primes; the operands are those it applies to and those it does not.
#[test]
fn a_long_transform_into_a_caller_destination_agrees_with_a_fresh_output() {
    let mut engine = serial();
    for n in [255_usize, 256, 257, 1009, 1024, 1155] {
        for batch in [0_usize, 1, 3] {
            let count = n * batch;
            let source: Vec<_> = (0..2 * count + 5)
                .map(|i| Complex64::new((i % 13) as f64 - 6.0, (i % 7) as f64))
                .collect();
            let operand = |strides: &[isize; 2], offset| -> Tensor {
                let layout = Layout::new(&[n, batch], strides, offset).unwrap();
                let buffer = hostbuf::Buffer::from(source.clone());
                let x = Tensor::from_host_buffer(layout, buffer).ok().unwrap();
                x.into_dyn()
            };
            let lanes = n as isize;
            let contiguous = operand(&[1, lanes], 5);
            let strided = operand(&[2, 2 * lanes], 0);
            for (direction, normalisation) in [
                (Direction::Forward, Normalisation::Backward),
                (Direction::Forward, Normalisation::Ortho),
                (Direction::Inverse, Normalisation::Backward),
            ] {
                let op = C2c {
                    axis: 0,
                    direction,
                    normalisation,
                };
                for (x, conj) in [(&contiguous, false), (&contiguous, true), (&strided, false)] {
                    let input = || {
                        let input = Input::from(x);
                        if conj {
                            input.conj()
                        } else {
                            input
                        }
                    };
                    let expected = apply(&op, &mut engine, [input()]).unwrap();
                    let old = vec![Complex64::new(f64::NAN, f64::NAN); count];
                    let mut y = [Tensor::new([n, batch], &old).unwrap().into_dyn()];
                    run_into(&op, &mut engine, [input()], &mut y).unwrap();
                    let (y, expected) = (y[0].map().unwrap(), expected.map().unwrap());
                    let y = y.host::<Complex64>().unwrap();
                    let expected = expected.host::<Complex64>().unwrap();
                    let scale = expected.data().iter().fold(1.0, |m, v| v.norm().max(m));
                    let error = y.data().iter().zip(expected.data());
                    let error = error.fold(0.0, |m, (a, b)| {
                        let error = (a - b).norm();
                        assert!(!error.is_nan(), "n = {n}, batch = {batch}, {op:?}");
                        error.max(m)
                    });
                    assert!(
                        error <= 1e-13 * scale,
                        "n = {n}, batch = {batch}, {op:?}, conj = {conj}: {error:e} of {scale:e}"
                    );
                }
            }
            // The operand is only read.
            let guard = contiguous.map().unwrap();
            let x = guard.host::<Complex64>().unwrap();
            assert_eq!(x.data(), &source[5..5 + count]);
        }
    }
}

#[test]
fn a_long_single_precision_transform_reaches_a_caller_destination() {
    let n = 512;
    let values: Vec<_> = (0..n)
        .map(|i| Complex32::new((i % 5) as f32, 1.0))
        .collect();
    let x = Tensor::new([n], &values).unwrap();
    let mut y = [Tensor::new([n], &vec![Complex32::new(f32::NAN, 0.0); n])
        .unwrap()
        .into_dyn()];
    run_into(&op(), &mut serial(), [&x], &mut y).unwrap();
    let mut expected = values;
    rustfft::FftPlanner::new()
        .plan_fft_forward(n)
        .process(&mut expected);
    let y = y[0].map().unwrap();
    let y = y.host::<Complex32>().unwrap();
    for (a, b) in y.data().iter().zip(&expected) {
        assert!((a - b).norm() <= 1e-3, "{a} and {b}");
    }
}

#[test]
fn symbolic_and_concrete_inference_agree() {
    let infer = |cx: &mut Shapes, dims: &[Dim]| {
        let mut y = Metas::new();
        op().infer(cx, &[Meta::new(DType::C64, Dims::from(dims))], &mut y)
            .map(|()| y[0].dims.clone())
    };
    let mut cx = Shapes::new();
    let dims = [cx.symbolic().unwrap(), cx.symbolic().unwrap()];
    let symbolic = infer(&mut cx, &dims).unwrap();
    // The transform needs a nonempty axis; the batch may be empty.
    for inputs in [[2, 3], [0, 3], [2, 0], [0, 0]] {
        let concrete = infer(&mut Shapes::new(), &inputs.map(Dim::new));
        match cx.bind(&inputs) {
            Ok(bound) => {
                let extents: Vec<_> = symbolic.iter().map(|&d| bound.extent(d).unwrap()).collect();
                assert!(concrete.unwrap().is(&extents));
            }
            Err(_) => assert!(inputs[1] == 0 && concrete.is_err()),
        }
    }
}
