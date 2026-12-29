use num_complex::Complex64;
use t4a_cuda_kernels as catalogue;
use tenferro_core::{
    engine::{Device, Engine},
    layout::Layout,
    op::{run_into_with_modes, Combine, Error},
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};

use super::{encode, Plan, Step};

struct Host;
impl Device for Host {}

fn values(len: usize, seed: f64) -> Vec<Complex64> {
    (0..len)
        .map(|index| Complex64::new(seed + index as f64, 0.5 * index as f64 - seed))
        .collect()
}

/// The addresses in the order in which the catalogue visits them.
fn visit(layout: &catalogue::Layout) -> Vec<usize> {
    let count = layout.element_count().unwrap();
    (0..count)
        .map(|mut flat| {
            let mut address = layout.offset();
            for (extent, stride) in layout.extents().iter().zip(layout.strides()) {
                address += flat % extent * stride;
                flat /= extent;
            }
            address as usize
        })
        .collect()
}

/// Does on the host what the launches of a plan do on the device.
fn simulate(plan: &Plan, x: &[Complex64], y: &mut [Complex64]) {
    let coefficient = |index: usize| {
        let part = |at: usize| {
            let bytes = &plan.coefficients.unwrap()[8 * at..8 * at + 8];
            f64::from_ne_bytes(bytes.try_into().unwrap())
        };
        Complex64::new(part(2 * index), part(2 * index + 1))
    };
    for (step, _) in &plan.launches {
        for (from, to) in visit(&plan.x).into_iter().zip(visit(&plan.y)) {
            y[to] = match step {
                Step::Copy => x[from],
                Step::Conjugate => x[from].conj(),
                Step::Scale => coefficient(0) * x[from],
                Step::Accumulate => coefficient(0) * x[from] + coefficient(1) * y[to],
                Step::Flip => y[to].conj(),
            };
        }
    }
}

fn tensor(layout: &Layout, values: &[Complex64]) -> Tensor {
    let buffer = hostbuf::Buffer::from(values.to_vec());
    let made = Tensor::from_host_buffer(layout.clone(), buffer);
    made.ok().unwrap().into_dyn()
}

fn combine(alpha: Coeff, beta: Coeff) -> TargetMode {
    TargetMode::Combine { alpha, beta }
}

fn plan(x: &Layout, conj: bool, y: &Layout, mode: TargetMode) -> Result<Plan, Error> {
    Plan::new(DType::C64, (x, 64 * 16), conj, (y, 64 * 16), mode)
}

#[test]
fn every_update_agrees_with_the_host_on_every_layout() {
    let layout = |dims: &[usize], strides: &[isize], offset| {
        let made = Layout::new(dims, strides, offset);
        made.unwrap()
    };
    let compact = |dims: &[usize]| Layout::compact(dims).unwrap();
    let mut many = vec![1_usize; 40];
    many[7] = 3;
    many[30] = 4;
    // Pairs of an operand and a target, with the axes that remain.
    let cases = [
        (compact(&[3, 4]), compact(&[3, 4]), 1),
        (layout(&[3, 4], &[1, 5], 2), compact(&[3, 4]), 2),
        (layout(&[3, 4], &[4, 1], 0), compact(&[3, 4]), 2),
        (layout(&[3, 4], &[-1, 3], 2), layout(&[3, 4], &[2, 7], 1), 2),
        (
            layout(&[3, 4], &[0, 1], 5),
            layout(&[3, 4], &[1, -4], 20),
            2,
        ),
        (layout(&[2, 3, 4], &[1, 2, 7], 0), compact(&[2, 3, 4]), 2),
        (compact(&many), compact(&many), 1),
        (compact(&[1, 1]), layout(&[1, 1], &[5, 9], 7), 0),
        (compact(&[]), compact(&[]), 0),
    ];
    let (one, zero) = (Coeff::real(1.0), Coeff::real(0.0));
    let modes = [
        TargetMode::Overwrite,
        combine(Coeff::complex(0.5, -2.0), zero),
        combine(one, one),
        combine(Coeff::complex(2.0, 0.25), Coeff::complex(-1.0, 3.0)),
    ];
    for (x_layout, y_layout, rank) in &cases {
        for (mode, conj) in modes.iter().flat_map(|mode| [(mode, false), (mode, true)]) {
            let (x, old) = (values(64, 0.75), values(64, 100.0));
            let plan = plan(x_layout, conj, y_layout, *mode).unwrap();
            assert_eq!(plan.y.rank(), *rank, "{x_layout:?} to {y_layout:?}");
            let mut got = old.clone();
            simulate(&plan, &x, &mut got);

            let mut y = tensor(y_layout, &old);
            let x = if conj {
                x.iter().map(|x| x.conj()).collect()
            } else {
                x
            };
            let x = tensor(x_layout, &x);
            let outputs = std::slice::from_mut(&mut y);
            run_into_with_modes(&Combine, &mut Engine::new(Host), [&x], outputs, &[*mode]).unwrap();
            let y = y.map().unwrap();
            let y = y.host::<Complex64>().unwrap();
            // The gaps keep their old values.
            let mut expected = old;
            for to in visit(&plan.y) {
                expected[to] = y.data()[to - y_layout.span().start];
            }
            assert_eq!(
                got, expected,
                "{mode:?} {conj} {x_layout:?} to {y_layout:?}"
            );
        }
    }
}

#[test]
fn only_a_beta_that_is_not_zero_reads_the_old_values() {
    let layout = Layout::compact(&[8]).unwrap();
    let alpha = Coeff::real(2.0);
    for conj in [false, true] {
        for mode in [TargetMode::Overwrite, combine(alpha, Coeff::real(-0.0))] {
            let plan = plan(&layout, conj, &layout, mode).unwrap();
            let steps: Vec<Step> = plan.launches.iter().map(|(step, _)| *step).collect();
            assert!(!steps.contains(&Step::Accumulate), "{steps:?}");
            assert_ne!(steps[0], Step::Flip);
            let mut y = vec![Complex64::new(f64::NAN, f64::NAN); 64];
            simulate(&plan, &values(64, 1.0), &mut y);
            assert!(y[..8].iter().all(|y| !y.is_nan()));
        }
    }
}

#[test]
fn an_update_without_elements_launches_nothing() {
    let layout = Layout::compact(&[3, 0]).unwrap();
    let mode = combine(Coeff::real(1.0), Coeff::real(1.0));
    let plan = Plan::new(DType::F32, (&layout, 0), false, (&layout, 0), mode);
    assert!(plan.unwrap().launches.is_empty());
}

#[test]
fn an_update_that_the_catalogue_cannot_do_is_refused_before_it_starts() {
    let compact = |dims: &[usize]| Layout::compact(dims).unwrap();
    let (x, y) = (compact(&[8, 9]), compact(&[8, 9]));
    let overwrite = TargetMode::Overwrite;
    // Element 71 is outside 64 elements.
    let outside = plan(&x, false, &y, overwrite);
    assert!(matches!(outside, Err(Error::Layout)));
    let shapes = plan(&compact(&[2, 3]), false, &compact(&[3, 2]), overwrite);
    assert!(matches!(shapes, Err(Error::Shape)));
    let repeated = Layout::new(&[4], &[0], 0).unwrap();
    let repeated = plan(&compact(&[4]), false, &repeated, overwrite);
    assert!(matches!(repeated, Err(Error::Layout)));

    let x = compact(&[4]);
    let mode = combine(Coeff::real(1.0), Coeff::real(0.0));
    for dtype in [DType::I32, DType::I64, DType::Bool] {
        let copy = Plan::new(dtype, (&x, 64), false, (&x, 64), overwrite);
        assert_eq!(copy.unwrap().launches.len(), 1);
        let scaled = Plan::new(dtype, (&x, 64), false, (&x, 64), mode);
        assert!(matches!(scaled, Err(Error::Unsupported)));
    }

    // Twenty-six axes in the opposite order cannot be merged.
    let dims = [2_usize; 26];
    let y = compact(&dims);
    let x = y.reversed();
    let bytes = 1 << 30;
    let wide = Plan::new(DType::C64, (&x, bytes), false, (&y, bytes), overwrite);
    assert!(matches!(wide, Err(Error::Unsupported)));
}

#[test]
fn coefficients_have_the_layout_of_two_elements() {
    let values = [Coeff::complex(1.5, -2.0), Coeff::complex(0.25, 8.0)];
    let bytes = encode(DType::C32, values).unwrap();
    let floats: Vec<f32> = bytes
        .chunks(4)
        .map(|part| f32::from_ne_bytes(part.try_into().unwrap()))
        .collect();
    assert_eq!(floats, [1.5, -2.0, 0.25, 8.0, 0.0, 0.0, 0.0, 0.0]);
    let bytes = encode(DType::F64, values).unwrap();
    assert_eq!(bytes[..8], 1.5_f64.to_ne_bytes());
    assert_eq!(bytes[8..16], 0.25_f64.to_ne_bytes());
    assert_eq!(bytes[16..], [0; 16]);
}
