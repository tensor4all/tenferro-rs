//! K3 narrowing: a buffer longer than its layout stays outside the kernel.

use num_complex::Complex64;
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into},
    tensor::Tensor,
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
    Complex64::new(11.0, 2.0),
    Complex64::new(-4.0, 5.0),
    Complex64::new(-3.0, -2.0),
    Complex64::new(0.0, -1.0),
];
const OUTSIDE: Complex64 = Complex64::new(7.0, 7.0);

fn op() -> C2c {
    C2c {
        axis: 0,
        direction: Direction::Forward,
        normalisation: Normalisation::Backward,
    }
}

fn adopted(layout: Layout, values: Vec<Complex64>) -> Tensor {
    Tensor::from_host_buffer(layout, hostbuf::Buffer::from(values))
        .ok()
        .unwrap()
        .cast()
        .unwrap()
}

/// Transforms into `[4]` over eight elements and returns the whole buffer.
fn into_long_destination(input: &Tensor) -> Vec<Complex64> {
    let mut backing = vec![OUTSIDE; 8];
    // SAFETY: `backing` outlives the tensor and is not touched before its drop.
    let buffer = unsafe { hostbuf::Buffer::from_foreign(backing.as_mut_ptr(), 8, || {}) }
        .ok()
        .unwrap();
    let mut dest: Tensor = Tensor::from_host_buffer(Layout::compact(&[4]).unwrap(), buffer)
        .ok()
        .unwrap()
        .cast()
        .unwrap();
    run_into(
        &op(),
        &mut serial(),
        &[input],
        std::slice::from_mut(&mut dest),
    )
    .unwrap();
    drop(dest);
    backing
}

#[test]
fn strided_input_leaves_a_long_destination_unchanged_outside_its_layout() {
    let mut values = vec![OUTSIDE; 7];
    for (i, value) in INPUT.into_iter().enumerate() {
        values[2 * i] = value;
    }
    let input = adopted(Layout::new(&[4], &[2], 0).unwrap(), values);
    let backing = into_long_destination(&input);
    assert_eq!(backing[..4], EXPECTED);
    assert_eq!(backing[4..], [OUTSIDE; 4]);
}

#[test]
fn compact_input_leaves_a_long_destination_unchanged_outside_its_layout() {
    let input = Tensor::new([4], &INPUT).unwrap();
    let backing = into_long_destination(&input);
    assert_eq!(backing[..4], EXPECTED);
    assert_eq!(backing[4..], [OUTSIDE; 4]);
}

#[test]
fn a_long_compact_input_is_accepted() {
    let mut values = INPUT.to_vec();
    values.extend([OUTSIDE; 4]);
    let input = adopted(Layout::compact(&[4]).unwrap(), values);
    let output = apply(&op(), &mut serial(), &[&input]).unwrap();
    let guard = output.map().unwrap();
    assert_eq!(guard.host::<Complex64>().unwrap().data(), EXPECTED);
}
