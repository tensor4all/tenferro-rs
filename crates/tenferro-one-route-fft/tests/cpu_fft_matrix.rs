use num_complex::{Complex32, Complex64};
use rustfft::{FftDirection, FftPlanner};
use tenferro_core::{
    layout::Layout,
    op::{apply, Error},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_one_route_fft::{C2c, Direction, Normalisation};

const NORMS: [Normalisation; 3] = [
    Normalisation::Forward,
    Normalisation::Backward,
    Normalisation::Ortho,
];

fn op(axis: isize, direction: Direction, normalisation: Normalisation) -> C2c {
    C2c {
        axis,
        direction,
        normalisation,
    }
}

fn scale_for(n: usize, direction: Direction, normalisation: Normalisation) -> f64 {
    match normalisation {
        Normalisation::Forward if direction == Direction::Forward => 1.0 / n as f64,
        Normalisation::Backward if direction == Direction::Inverse => 1.0 / n as f64,
        Normalisation::Ortho => 1.0 / (n as f64).sqrt(),
        _ => 1.0,
    }
}

fn dft(
    values: &[Complex64],
    dims: &[usize],
    axis: usize,
    direction: Direction,
    normalisation: Normalisation,
) -> Vec<Complex64> {
    let n = dims[axis];
    let inner: usize = dims[..axis].iter().product();
    let outer: usize = dims[axis + 1..].iter().product();
    let sign = if direction == Direction::Inverse {
        1.0
    } else {
        -1.0
    };
    let scale = scale_for(n, direction, normalisation);
    let mut out = vec![Complex64::new(0.0, 0.0); values.len()];
    for o in 0..outer {
        for start in 0..inner {
            let base = o * n * inner + start;
            for k in 0..n {
                let mut sum = Complex64::new(0.0, 0.0);
                for j in 0..n {
                    let angle = sign * std::f64::consts::TAU * (k * j) as f64 / n as f64;
                    let twiddle = Complex64::new(angle.cos(), angle.sin());
                    sum += values[base + j * inner] * twiddle;
                }
                out[base + k * inner] = sum * scale;
            }
        }
    }
    out
}

fn close(a: Complex64, b: Complex64, tol: f64) -> bool {
    let re = (a.re - b.re).abs();
    let im = (a.im - b.im).abs();
    (re <= tol || re <= tol * b.re.abs()) && (im <= tol || im <= tol * b.im.abs())
}

fn assert_close(got: &[Complex64], expected: &[Complex64], tol: f64) {
    assert_eq!(got.len(), expected.len());
    for (index, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!(
            close(*g, *e, tol),
            "index {index}: got {g:?}, expected {e:?}, tolerance {tol}"
        );
    }
}

fn logical_c64(tensor: &Tensor) -> Vec<Complex64> {
    let guard = tensor.map().unwrap();
    let view = guard.host::<Complex64>().unwrap();
    let count: usize = view.dims().iter().product();
    let mut values = Vec::with_capacity(count);
    for linear in 0..count {
        let mut rest = linear;
        let mut offset = view.offset() as i128;
        for (&dim, &stride) in view.dims().iter().zip(view.strides()) {
            offset += (rest % dim) as i128 * stride as i128;
            rest /= dim;
        }
        values.push(view.data()[offset as usize]);
    }
    values
}

fn tensor_with_layout(
    dims: &[usize],
    strides: &[isize],
    offset: isize,
    backing: Vec<Complex64>,
) -> Tensor {
    let buffer = hostbuf::Buffer::from(backing);
    Tensor::from_host_buffer(Layout::new(dims, strides, offset).unwrap(), buffer)
        .ok()
        .unwrap()
        .into_dyn()
}

fn deterministic(len: usize) -> Vec<Complex64> {
    (0..len)
        .map(|i| {
            Complex64::new(
                (i as f64 * 0.31 + 1.0).sin() + 0.5,
                (i as f64 * 0.17).cos() - 0.25,
            )
        })
        .collect()
}

#[test]
fn c2c_matches_direct_dft_for_lengths_one_to_sixty_four() {
    let mut engine = serial();
    for n in 1..=64 {
        let values = deterministic(n);
        let input64 = Tensor::new([n], &values).unwrap();
        let values32: Vec<Complex32> = values
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let input32 = Tensor::new([n], &values32).unwrap();
        for direction in [Direction::Forward, Direction::Inverse] {
            for normalisation in NORMS {
                let expected = dft(&values, &[n], 0, direction, normalisation);
                let out64: Tensor =
                    apply(&op(-1, direction, normalisation), &mut engine, [&input64])
                        .unwrap()
                        .into_dyn();
                assert_close(&logical_c64(&out64), &expected, 1e-11);

                let values32_f64: Vec<Complex64> = values32
                    .iter()
                    .map(|z| Complex64::new(z.re as f64, z.im as f64))
                    .collect();
                let expected32 = dft(&values32_f64, &[n], 0, direction, normalisation);
                let out32: Tensor =
                    apply(&op(-1, direction, normalisation), &mut engine, [&input32])
                        .unwrap()
                        .into_dyn();
                let guard = out32.map().unwrap();
                let got32 = guard.host::<Complex32>().unwrap();
                let count: usize = got32.dims().iter().product();
                let got: Vec<Complex64> = (0..count)
                    .map(|i| {
                        let z = got32.data()[i];
                        Complex64::new(z.re as f64, z.im as f64)
                    })
                    .collect();
                assert_close(&got, &expected32, 1e-5);
            }
        }
    }
}

#[test]
fn c2c_matches_rustfft_for_large_lengths() {
    let mut engine = serial();
    for n in [127, 256, 1024] {
        let values = deterministic(n);
        let input = Tensor::new([n], &values).unwrap();
        for direction in [Direction::Forward, Direction::Inverse] {
            let sign = if direction == Direction::Inverse {
                FftDirection::Inverse
            } else {
                FftDirection::Forward
            };
            let plan = FftPlanner::<f64>::new().plan_fft(n, sign);
            let mut reference = values.clone();
            plan.process(&mut reference);
            for normalisation in NORMS {
                let scale = scale_for(n, direction, normalisation);
                let expected: Vec<Complex64> = reference.iter().map(|z| *z * scale).collect();
                let out: Tensor = apply(&op(-1, direction, normalisation), &mut engine, [&input])
                    .unwrap()
                    .into_dyn();
                assert_close(&logical_c64(&out), &expected, 1e-11);
            }
        }
        let values32: Vec<Complex32> = values
            .iter()
            .map(|z| Complex32::new(z.re as f32, z.im as f32))
            .collect();
        let input32 = Tensor::new([n], &values32).unwrap();
        let plan32 = FftPlanner::<f32>::new().plan_fft(n, FftDirection::Forward);
        let mut reference32 = values32.clone();
        plan32.process(&mut reference32);
        let out32: Tensor = apply(
            &op(-1, Direction::Forward, Normalisation::Backward),
            &mut engine,
            [&input32],
        )
        .unwrap()
        .into_dyn();
        let guard = out32.map().unwrap();
        let raw = guard.host::<Complex32>().unwrap();
        let got: Vec<Complex64> = raw
            .data()
            .iter()
            .map(|z| Complex64::new(z.re as f64, z.im as f64))
            .collect();
        let expected: Vec<Complex64> = reference32
            .iter()
            .map(|z| Complex64::new(z.re as f64, z.im as f64))
            .collect();
        assert_close(&got, &expected, 1e-5);
    }
}

#[test]
fn c2c_covers_every_axis_of_ranks_one_to_eight() {
    let mut engine = serial();
    for rank in 1..=8 {
        for axis in 0..rank {
            let dims: Vec<usize> = (0..rank)
                .map(|i| {
                    if i == axis {
                        4
                    } else if i % 2 == 0 {
                        1
                    } else {
                        2
                    }
                })
                .collect();
            let count: usize = dims.iter().product();
            let values = deterministic(count);
            let buffer = hostbuf::Buffer::from(values.clone());
            let input: Tensor = Tensor::from_host_buffer(Layout::compact(&dims).unwrap(), buffer)
                .ok()
                .unwrap()
                .into_dyn();
            for direction in [Direction::Forward, Direction::Inverse] {
                let out: Tensor = apply(
                    &op(axis as isize, direction, Normalisation::Backward),
                    &mut engine,
                    [&input],
                )
                .unwrap()
                .into_dyn();
                assert_eq!(out.layout().dims(), dims.as_slice());
                let expected = dft(&values, &dims, axis, direction, Normalisation::Backward);
                assert_close(&logical_c64(&out), &expected, 1e-11);
            }
        }
    }
}

#[test]
fn c2c_handles_transposed_offset_negative_and_broadcast_inputs() {
    let mut engine = serial();
    let backing = deterministic(6);
    let cases = [
        (vec![3, 2], vec![2, 1], 0, 1usize),
        (vec![3, 2], vec![2, 1], 0, 0usize),
        (vec![3], vec![1], 2, 0usize),
        (vec![3], vec![-1], 2, 0usize),
    ];
    for (dims, strides, offset, axis) in cases {
        let backing = if dims == [3] && strides == [1] {
            deterministic(5)
        } else if dims == [3] && strides == [-1] {
            deterministic(3)
        } else {
            backing.clone()
        };
        let input = tensor_with_layout(&dims, &strides, offset, backing);
        let logical = logical_c64(&input);
        let out: Tensor = apply(
            &op(axis as isize, Direction::Forward, Normalisation::Ortho),
            &mut engine,
            [&input],
        )
        .unwrap()
        .into_dyn();
        let expected = dft(
            &logical,
            &dims,
            axis,
            Direction::Forward,
            Normalisation::Ortho,
        );
        assert_close(&logical_c64(&out), &expected, 1e-11);
    }

    let broadcast = tensor_with_layout(&[3, 2], &[1, 0], 0, deterministic(3));
    let logical = logical_c64(&broadcast);
    let out: Tensor = apply(
        &op(0, Direction::Forward, Normalisation::Backward),
        &mut engine,
        [&broadcast],
    )
    .unwrap()
    .into_dyn();
    let expected = dft(
        &logical,
        &[3, 2],
        0,
        Direction::Forward,
        Normalisation::Backward,
    );
    assert_close(&logical_c64(&out), &expected, 1e-11);
}

#[test]
fn c2c_validates_axes_transform_length_and_empty_batches() {
    let mut engine = serial();
    let input = Tensor::new([2, 4], &deterministic(8)).unwrap();
    for axis in [2isize, -3] {
        assert!(matches!(
            apply(
                &op(axis, Direction::Forward, Normalisation::Backward),
                &mut engine,
                [&input]
            ),
            Err(Error::Shape)
        ));
    }
    // The rank is not limited; a transform of length one is the identity.
    let rank9 = Tensor::new([1; 9], &[Complex64::new(1.0, 2.0)]).unwrap();
    let out = apply(
        &op(-9, Direction::Forward, Normalisation::Backward),
        &mut engine,
        [&rank9],
    )
    .unwrap();
    assert_eq!(logical_c64(&out), [Complex64::new(1.0, 2.0)]);

    let zero_transform = Tensor::new([2, 0], &[] as &[Complex64]).unwrap();
    assert!(matches!(
        apply(
            &op(1, Direction::Forward, Normalisation::Backward),
            &mut engine,
            [&zero_transform]
        ),
        Err(Error::Shape)
    ));
    let empty_both = Tensor::new([0, 0], &[] as &[Complex64]).unwrap();
    assert!(matches!(
        apply(
            &op(1, Direction::Forward, Normalisation::Backward),
            &mut engine,
            [&empty_both]
        ),
        Err(Error::Shape)
    ));

    let empty_batch = Tensor::new([0, 4], &[] as &[Complex64]).unwrap();
    let out: Tensor = apply(
        &op(1, Direction::Forward, Normalisation::Backward),
        &mut engine,
        [&empty_batch],
    )
    .unwrap()
    .into_dyn();
    assert_eq!(out.layout().dims(), &[0, 4]);
    assert_eq!(out.dtype(), DType::C64);
    assert!(out
        .map()
        .unwrap()
        .host::<Complex64>()
        .unwrap()
        .data()
        .is_empty());
}
