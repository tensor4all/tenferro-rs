mod common;

use common::{logical, padded};
use num_complex::{Complex32, Complex64};
use std::slice::from_mut;
use tenferro_core::{
    op::{apply, run_into, Error, Input},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::cast::can_convert_dtype;
use tenferro_route_ops::{Cast, Convert};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

fn sample(dtype: DType) -> Tensor {
    match dtype {
        DType::F32 => Tensor::new([2], &[1.5_f32, -2.0]).unwrap().into_dyn(),
        DType::F64 => Tensor::new([2], &[1.5_f64, -2.0]).unwrap().into_dyn(),
        DType::I32 => Tensor::new([2], &[1_i32, -2]).unwrap().into_dyn(),
        DType::I64 => Tensor::new([2], &[1_i64, -2]).unwrap().into_dyn(),
        DType::Bool => Tensor::new([2], &[true, false]).unwrap().into_dyn(),
        DType::C32 => Tensor::new([2], &[Complex32::new(1.0, 0.5), Complex32::new(-2.0, 0.0)])
            .unwrap()
            .into_dyn(),
        DType::C64 => Tensor::new([2], &[Complex64::new(1.0, 0.5), Complex64::new(-2.0, 0.0)])
            .unwrap()
            .into_dyn(),
        _ => unreachable!(),
    }
}

#[test]
fn cast_matrix_covers_every_preset_pair() {
    let mut e = engine();
    let dtypes = [
        DType::F32,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::Bool,
        DType::C32,
        DType::C64,
    ];
    for from in dtypes {
        let input = sample(from);
        for to in dtypes {
            let out = apply(&Cast { to }, &mut e, [&input]).unwrap();
            assert_eq!(out.dtype(), to);
            assert_eq!(out.layout().dims(), &[2]);
        }
    }
}

#[test]
fn checked_cast_semantics_match_the_shared_table() {
    let mut e = engine();
    // Float -> int refuses non-finite and out-of-range before writing.
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.0e30, -1.0e30] {
        let input = Tensor::new([1], &[value]).unwrap().into_dyn();
        let mut out = Tensor::new([1], &[9_i32]).unwrap().into_dyn();
        assert!(run_into(
            &Cast { to: DType::I32 },
            &mut e,
            [&input],
            from_mut(&mut out)
        )
        .is_err());
        assert_eq!(logical::<i32>(&out), [9]);
    }
    // i64 -> i32 wraps.
    let input = Tensor::new([3], &[i64::MAX, i64::MIN, 1_i64 << 32])
        .unwrap()
        .into_dyn();
    let out = apply(&Cast { to: DType::I32 }, &mut e, [&input]).unwrap();
    assert_eq!(logical::<i32>(&out), [-1, 0, 0]);
    // Complex -> real drops the imaginary part.
    let input = Tensor::new(
        [2],
        &[Complex64::new(1.5, -7.0), Complex64::new(-2.25, 9.0)],
    )
    .unwrap()
    .into_dyn();
    let out = apply(&Cast { to: DType::F64 }, &mut e, [&input]).unwrap();
    assert_eq!(logical::<f64>(&out), [1.5, -2.25]);
    // f64 -> f32 may overflow to infinity.
    let input = Tensor::new([1], &[1.0e300_f64]).unwrap().into_dyn();
    let out = apply(&Cast { to: DType::F32 }, &mut e, [&input]).unwrap();
    assert_eq!(logical::<f32>(&out), [f32::INFINITY]);
    // Complex -> integer checks only the real part and drops the imaginary part.
    let input = Tensor::new(
        [2],
        &[Complex64::new(3.0, f64::NAN), Complex64::new(-4.0, 5.0)],
    )
    .unwrap()
    .into_dyn();
    let out = apply(&Cast { to: DType::I32 }, &mut e, [&input]).unwrap();
    assert_eq!(logical::<i32>(&out), [3, -4]);
    // Bool conversions.
    let input = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    let out = apply(&Cast { to: DType::F64 }, &mut e, [&input]).unwrap();
    assert_eq!(logical::<f64>(&out), [1.0, 0.0]);
    let input = Tensor::new([2], &[0.0_f64, -2.0]).unwrap().into_dyn();
    let out = apply(&Cast { to: DType::Bool }, &mut e, [&input]).unwrap();
    assert_eq!(logical::<bool>(&out), [false, true]);
}

#[test]
fn cast_reads_strided_views_and_ignores_values_outside_the_view() {
    let mut e = engine();
    // Column-major [2, 3]: columns (1, 2), (3, 4), (5, 6).
    let base = Tensor::new([2, 3], &[1.5_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let transposed = base.t();
    let out = apply(&Cast { to: DType::I32 }, &mut e, [&transposed]).unwrap();
    assert_eq!(out.layout().dims(), &[3, 2]);
    assert_eq!(logical::<i32>(&out), [1, 3, 5, 2, 4, 6]);

    let sliced = base.slice(0, 1..2, 1).unwrap();
    let out = apply(&Cast { to: DType::F32 }, &mut e, [&sliced]).unwrap();
    assert_eq!(out.layout().dims(), &[1, 3]);
    assert_eq!(logical::<f32>(&out), [2.0, 4.0, 6.0]);

    let reversed = base.slice(0, 0..2, -1).unwrap();
    let out = apply(&Cast { to: DType::F64 }, &mut e, [&reversed]).unwrap();
    assert_eq!(logical::<f64>(&out), [2.0, 1.5, 4.0, 3.0, 6.0, 5.0]);

    // A NaN outside the sliced view does not refuse the cast.
    let source = Tensor::new([3], &[f64::NAN, 1.0, 2.0]).unwrap().into_dyn();
    let view = source.slice(0, 1..3, 1).unwrap();
    let out = apply(&Cast { to: DType::I32 }, &mut e, [&view]).unwrap();
    assert_eq!(logical::<i32>(&out), [1, 2]);
    assert!(apply(&Cast { to: DType::I32 }, &mut e, [&source]).is_err());
}

#[test]
fn convert_follows_the_promotion_lattice() {
    let mut e = engine();
    let dtypes = [
        DType::F32,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::Bool,
        DType::C32,
        DType::C64,
    ];
    for from in dtypes {
        let input = sample(from);
        for to in dtypes {
            let result = apply(&Convert { to }, &mut e, [&input]);
            if can_convert_dtype(from, to) {
                let out = result.unwrap();
                assert_eq!(out.dtype(), to);
            } else {
                assert!(
                    matches!(result, Err(Error::Unsupported)),
                    "{from:?}->{to:?}"
                );
            }
        }
    }
    assert!(can_convert_dtype(DType::I32, DType::F64));
    assert!(!can_convert_dtype(DType::I32, DType::F32));
    assert!(can_convert_dtype(DType::F32, DType::C32));
    assert!(!can_convert_dtype(DType::F64, DType::C32));
    assert!(can_convert_dtype(DType::C32, DType::C64));
    assert!(!can_convert_dtype(DType::C64, DType::F64));

    let input = Tensor::new([2], &[1.0_f64, 2.0]).unwrap().into_dyn();
    let out = apply(&Convert { to: DType::C64 }, &mut e, [&input]).unwrap();
    assert_eq!(
        logical::<Complex64>(&out),
        [Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)]
    );
}

#[test]
fn conversion_destinations_overwrite_and_stage() {
    let mut e = engine();
    let input = Tensor::new([2, 3], &[1.5_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let mut out = Tensor::new([2, 3], &[0_i32; 6]).unwrap().into_dyn();
    run_into(
        &Cast { to: DType::I32 },
        &mut e,
        [&input],
        from_mut(&mut out),
    )
    .unwrap();
    assert_eq!(logical::<i32>(&out), [1, 2, 3, 4, 5, 6]);

    let gap = 99_i32;
    let mut out = padded(&[0_i32; 6], gap);
    run_into(
        &Cast { to: DType::I32 },
        &mut e,
        [&input],
        from_mut(&mut out),
    )
    .unwrap();
    assert_eq!(logical::<i32>(&out), [1, 2, 3, 4, 5, 6]);
    assert_eq!(out.map().unwrap().host::<i32>().unwrap().data()[2], gap);
}

#[test]
fn same_dtype_cast_is_fresh_compact_storage() {
    let mut e = engine();
    let buffer = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let source = Tensor::new([2, 3], &buffer).unwrap().into_dyn();
    let transposed = source.t();
    let out = apply(&Cast { to: DType::F64 }, &mut e, [&transposed]).unwrap();
    assert_eq!(out.layout().dims(), &[3, 2]);
    assert_eq!(logical::<f64>(&out), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
    let guard = out.map().unwrap();
    assert!(!std::ptr::eq(
        guard.host::<f64>().unwrap().data().as_ptr(),
        buffer.as_ptr()
    ));
}

#[test]
fn conversion_honors_operand_conjugation() {
    let mut e = engine();
    let z32 = Tensor::new([2], &[Complex32::new(1.0, 2.0), Complex32::new(-3.0, 4.5)])
        .unwrap()
        .into_dyn();
    let expected64 = [Complex64::new(1.0, -2.0), Complex64::new(-3.0, -4.5)];
    let out = apply(
        &Convert { to: DType::C64 },
        &mut e,
        [Input::from(&z32).conj()],
    )
    .unwrap();
    assert_eq!(logical::<Complex64>(&out), expected64);
    let out = apply(&Cast { to: DType::C64 }, &mut e, [Input::from(&z32).conj()]).unwrap();
    assert_eq!(logical::<Complex64>(&out), expected64);

    let z64 = Tensor::new([2], &[Complex64::new(1.0, 2.0), Complex64::new(-3.0, 4.5)])
        .unwrap()
        .into_dyn();
    let expected64 = [Complex64::new(1.0, -2.0), Complex64::new(-3.0, -4.5)];
    let out = apply(&Cast { to: DType::C64 }, &mut e, [Input::from(&z64).conj()]).unwrap();
    assert_eq!(logical::<Complex64>(&out), expected64);
    let out = apply(&Cast { to: DType::C32 }, &mut e, [Input::from(&z64).conj()]).unwrap();
    assert_eq!(
        logical::<Complex32>(&out),
        [Complex32::new(1.0, -2.0), Complex32::new(-3.0, -4.5)]
    );
    let out = apply(&Cast { to: DType::F64 }, &mut e, [Input::from(&z64).conj()]).unwrap();
    assert_eq!(logical::<f64>(&out), [1.0, -3.0]);
    let out = apply(&Cast { to: DType::I32 }, &mut e, [Input::from(&z64).conj()]).unwrap();
    assert_eq!(logical::<i32>(&out), [1, -3]);
    let out = apply(
        &Cast { to: DType::Bool },
        &mut e,
        [Input::from(&z64).conj()],
    )
    .unwrap();
    assert_eq!(logical::<bool>(&out), [true, true]);
}
