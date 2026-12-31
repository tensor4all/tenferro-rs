mod common;

use common::{destination, logical};
use std::slice::from_mut;
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into, Error},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::{DynamicTruncate, PadToMatch};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

#[test]
fn dynamic_truncate_covers_axes_sizes_dtypes_and_clamps() {
    let mut e = engine();
    let x = Tensor::new([5], &[1.0_f64, 2.0, 3.0, 4.0, 5.0])
        .unwrap()
        .into_dyn();
    let out = apply(
        &DynamicTruncate { axis: 0 },
        &mut e,
        [&x, &Tensor::new([], &[3.0_f64]).unwrap().into_dyn()],
    )
    .unwrap();
    assert_eq!(out.layout().dims(), &[3]);
    assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0]);

    let matrix = Tensor::new([2, 4], &[1.0_f64, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0])
        .unwrap()
        .into_dyn();
    let out = apply(
        &DynamicTruncate { axis: 1 },
        &mut e,
        [&matrix, &Tensor::new([], &[2.0_f64]).unwrap().into_dyn()],
    )
    .unwrap();
    assert_eq!(out.layout().dims(), &[2, 2]);
    assert_eq!(logical::<f64>(&out), [1.0, 5.0, 2.0, 6.0]);

    for size in [10.0_f64, -3.0, 2.6] {
        let expected = if size > 5.0 {
            5
        } else if size < 0.0 {
            0
        } else {
            3
        };
        let out = apply(
            &DynamicTruncate { axis: 0 },
            &mut e,
            [&x, &Tensor::new([], &[size]).unwrap().into_dyn()],
        )
        .unwrap();
        assert_eq!(out.layout().dims(), &[expected]);
    }
    let out = apply(
        &DynamicTruncate { axis: 0 },
        &mut e,
        [&x, &Tensor::new([], &[2_i64]).unwrap().into_dyn()],
    )
    .unwrap();
    assert_eq!(logical::<f64>(&out), [1.0, 2.0]);

    let f32_input = Tensor::new([4], &[1.0_f32, 2.0, 3.0, 4.0])
        .unwrap()
        .into_dyn();
    let out = apply(
        &DynamicTruncate { axis: 0 },
        &mut e,
        [&f32_input, &Tensor::new([], &[2.0_f64]).unwrap().into_dyn()],
    )
    .unwrap();
    assert_eq!(out.dtype(), DType::F32);
    assert_eq!(logical::<f32>(&out), [1.0, 2.0]);

    for bad_size in [
        Tensor::new([], &[f64::NAN]).unwrap().into_dyn(),
        Tensor::new([], &[f64::INFINITY]).unwrap().into_dyn(),
        Tensor::new([1], &[2.0_f64]).unwrap().into_dyn(),
        Tensor::new([], &[true]).unwrap().into_dyn(),
    ] {
        assert!(apply(&DynamicTruncate { axis: 0 }, &mut e, [&x, &bad_size]).is_err());
    }
    assert!(apply(
        &DynamicTruncate { axis: 1 },
        &mut e,
        [&x, &Tensor::new([], &[2_i64]).unwrap().into_dyn()]
    )
    .is_err());

    // A deferred output can also fill a caller destination.
    let mut dest = Tensor::new([2], &[9.0_f64, 9.0]).unwrap().into_dyn();
    run_into(
        &DynamicTruncate { axis: 0 },
        &mut e,
        [&x, &Tensor::new([], &[2_i64]).unwrap().into_dyn()],
        from_mut(&mut dest),
    )
    .unwrap();
    assert_eq!(logical::<f64>(&dest), [1.0, 2.0]);

    let matrix = Tensor::new([3, 2], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let transposed = matrix.t();
    let out = apply(
        &DynamicTruncate { axis: 0 },
        &mut e,
        [&transposed, &Tensor::new([], &[1_i64]).unwrap().into_dyn()],
    )
    .unwrap();
    assert_eq!(out.layout().dims(), &[1, 3]);
    assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0]);
}

#[test]
fn pad_to_match_pads_axis_to_reference_extent() {
    let mut e = engine();
    let x = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    let reference = Tensor::new([5], &[0.0_f64; 5]).unwrap().into_dyn();
    let out = apply(&PadToMatch { axis: 0 }, &mut e, [&x, &reference]).unwrap();
    assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0, 0.0, 0.0]);

    let same = Tensor::new([3], &[0.0_f64; 3]).unwrap().into_dyn();
    let out = apply(&PadToMatch { axis: 0 }, &mut e, [&x, &same]).unwrap();
    assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0]);
    let smaller = Tensor::new([2], &[0.0_f64; 2]).unwrap().into_dyn();
    let out = apply(&PadToMatch { axis: 0 }, &mut e, [&x, &smaller]).unwrap();
    assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0]);

    let f32_input = Tensor::new([3, 2], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let reference = Tensor::new([5, 7], &[0.0_f64; 35]).unwrap().into_dyn();
    let out = apply(&PadToMatch { axis: 0 }, &mut e, [&f32_input, &reference]).unwrap();
    assert_eq!(out.dtype(), DType::F32);
    assert_eq!(out.layout().dims(), &[5, 2]);
    assert_eq!(
        logical::<f32>(&out),
        [1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 0.0]
    );

    let base = Tensor::new([3, 1], &[1.0_f64, 2.0, 3.0])
        .unwrap()
        .into_dyn();
    let strided = base.t();
    let reference = Tensor::new([2, 5], &[0.0_f64; 10]).unwrap().into_dyn();
    let out = apply(&PadToMatch { axis: 1 }, &mut e, [&strided, &reference]).unwrap();
    assert_eq!(out.layout().dims(), &[1, 5]);
    assert_eq!(logical::<f64>(&out), [1.0, 2.0, 3.0, 0.0, 0.0]);

    assert!(apply(&PadToMatch { axis: 1 }, &mut e, [&x, &reference]).is_err());
    let short = Tensor::new([5], &[0.0_f64; 5]).unwrap().into_dyn();
    assert!(apply(&PadToMatch { axis: 1 }, &mut e, [&x, &short]).is_err());
}

#[test]
fn dynamic_ops_preserve_errors_for_external_and_bad_arity() {
    let mut e = engine();
    let x = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    assert!(matches!(
        apply(&PadToMatch { axis: 0 }, &mut e, [&x]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(&DynamicTruncate { axis: 0 }, &mut e, [&x]),
        Err(Error::Shape)
    ));
}

#[test]
fn pad_to_match_aligns_negative_axis_with_operand_rank() {
    let mut e = engine();
    let cube = Tensor::new([2, 3, 4], &(0..24).map(|v| v as f64).collect::<Vec<_>>())
        .unwrap()
        .into_dyn();
    let short = Tensor::new([5, 6], &[0.0_f64; 30]).unwrap().into_dyn();
    assert!(matches!(
        apply(&PadToMatch { axis: -1 }, &mut e, [&cube, &short]),
        Err(Error::Shape)
    ));

    let matrix = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let reference = Tensor::new([4, 5, 6], &[0.0_f64; 120]).unwrap().into_dyn();
    let out = apply(&PadToMatch { axis: -1 }, &mut e, [&matrix, &reference]).unwrap();
    assert_eq!(out.layout().dims(), &[2, 5]);
    assert_eq!(
        logical::<f64>(&out),
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn dynamic_truncate_writes_noncanonical_compact_destination() {
    let mut e = engine();
    let layout = Layout::new(&[2, 1, 3], &[1, 7, 2], 0).unwrap();
    let mut dest = destination(layout, vec![0.0; 6]);
    let x = Tensor::new([2, 1, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let size = Tensor::new([], &[2_i64]).unwrap().into_dyn();
    run_into(
        &DynamicTruncate { axis: 0 },
        &mut e,
        [&x, &size],
        from_mut(&mut dest),
    )
    .unwrap();
    assert_eq!(logical::<f64>(&dest), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}
