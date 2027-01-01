mod common;

use common::{logical, padded};
use tenferro_core::{
    op::{
        apply, run_into, run_into_with_modes, Dim, Dims, Error, GuardKind, Input, Meta, Metas, Op,
        Shapes,
    },
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_route_ops::Softmax;

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

/// Scalar f64 reference for arbitrary `[inner, axis_len, outer]` forward with
/// optional full-shape boolean mask and `log` flag.
fn ref_forward_nd(
    shape: &[usize],
    axis: usize,
    x: &[f64],
    mask: Option<&[bool]>,
    log: bool,
) -> Vec<f64> {
    let inner: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let outer: usize = shape[axis + 1..].iter().product();
    let mut out = vec![0.0; x.len()];
    for o in 0..outer {
        for i in 0..inner {
            let idx = |j: usize| i + inner * (j + axis_len * o);
            let mut max = f64::NEG_INFINITY;
            for j in 0..axis_len {
                let v = if mask.is_none_or(|m| m[idx(j)]) {
                    x[idx(j)]
                } else {
                    f64::NEG_INFINITY
                };
                max = if max.is_nan() || v.is_nan() {
                    f64::NAN
                } else if max >= v {
                    max
                } else {
                    v
                };
            }
            let safe_max = if max.is_nan() { max } else { max.max(f64::MIN) };
            let mut sum = 0.0;
            for j in 0..axis_len {
                let v = if mask.is_none_or(|m| m[idx(j)]) {
                    x[idx(j)]
                } else {
                    f64::NEG_INFINITY
                };
                sum += (v - safe_max).exp();
            }
            let safe_sum = if sum.is_nan() {
                sum
            } else {
                sum.max(f64::MIN_POSITIVE)
            };
            for j in 0..axis_len {
                let v = if mask.is_none_or(|m| m[idx(j)]) {
                    x[idx(j)]
                } else {
                    f64::NEG_INFINITY
                };
                let shifted = v - safe_max;
                out[idx(j)] = if log {
                    shifted - safe_sum.ln()
                } else {
                    shifted.exp() / safe_sum
                };
            }
        }
    }
    out
}

/// Expand a right-aligned broadcast mask to full `x_shape` for the scalar oracle.
fn expand_mask(x_shape: &[usize], m_shape: &[usize], m_data: &[bool]) -> Vec<bool> {
    let total: usize = x_shape.iter().product();
    let rank = x_shape.len();
    let shift = rank - m_shape.len();
    let mut m_strides = vec![0usize; rank];
    let mut acc = 1usize;
    for d in 0..m_shape.len() {
        m_strides[shift + d] = if m_shape[d] <= 1 { 0 } else { acc };
        acc *= m_shape[d];
    }
    let mut out = Vec::with_capacity(total);
    for mut flat in 0..total {
        let mut off = 0usize;
        for (&ext, &st) in x_shape.iter().zip(&m_strides) {
            let coord = flat % ext;
            flat /= ext;
            off += coord * st;
        }
        out.push(m_data[off]);
    }
    out
}

#[test]
fn softmax_exact_small_inputs_and_variants() {
    let mut e = engine();
    let equal = Tensor::new([2], &[0.0_f64, 0.0]).unwrap().into_dyn();
    let sm = apply(&Softmax::plain(0), &mut e, [&equal]).unwrap();
    assert_eq!(logical::<f64>(&sm), [0.5, 0.5]);
    let lsm = apply(&Softmax::log(0), &mut e, [&equal]).unwrap();
    assert_eq!(
        logical::<f64>(&lsm),
        [-std::f64::consts::LN_2, -std::f64::consts::LN_2]
    );

    let one_hot = Tensor::new([2], &[0.0_f64, f64::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let y = apply(&Softmax::plain(0), &mut e, [&one_hot]).unwrap();
    assert_eq!(logical::<f64>(&y), [1.0, 0.0]);
    let ly = apply(&Softmax::log(0), &mut e, [&one_hot]).unwrap();
    assert_eq!(logical::<f64>(&ly), [0.0, f64::NEG_INFINITY]);

    let neg_inf = Tensor::new([2], &[f64::NEG_INFINITY, f64::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let y_ni = apply(&Softmax::plain(0), &mut e, [&neg_inf]).unwrap();
    assert_eq!(logical::<f64>(&y_ni), [0.0, 0.0]);
    let ly_ni = apply(&Softmax::log(0), &mut e, [&neg_inf]).unwrap();
    assert_eq!(
        logical::<f64>(&ly_ni),
        [f64::NEG_INFINITY, f64::NEG_INFINITY]
    );

    let mx = Tensor::new([3], &[1.0_f64, 1.0, f64::NAN])
        .unwrap()
        .into_dyn();
    let mask = Tensor::new([3], &[true, true, false]).unwrap().into_dyn();
    let my = apply(&Softmax::masked(0), &mut e, [&mx, &mask]).unwrap();
    assert_eq!(logical::<f64>(&my), [0.5, 0.5, 0.0]);
    let mly = apply(&Softmax::masked_log(0), &mut e, [&mx, &mask]).unwrap();
    assert_eq!(
        logical::<f64>(&mly),
        [
            -std::f64::consts::LN_2,
            -std::f64::consts::LN_2,
            f64::NEG_INFINITY
        ]
    );

    let mat = Tensor::new([2, 2], &[1.0_f64, 0.0, 1.0, f64::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let mat_y = apply(&Softmax::plain(1), &mut e, [&mat]).unwrap();
    assert_eq!(logical::<f64>(&mat_y), [0.5, 1.0, 0.5, 0.0]);
    let mat_ly = apply(&Softmax::log(1), &mut e, [&mat]).unwrap();
    assert_eq!(
        logical::<f64>(&mat_ly),
        [
            -std::f64::consts::LN_2,
            0.0,
            -std::f64::consts::LN_2,
            f64::NEG_INFINITY
        ]
    );

    let values = [f64::NAN, 1.0, 2.0, 1.0, 2.0, 3.0];
    let input = Tensor::new([3, 2], &values).unwrap().into_dyn();
    let out = apply(&Softmax::plain(0), &mut e, [&input]).unwrap();
    let got = logical::<f64>(&out);
    assert!(got[..3].iter().all(|v| v.is_nan()));
    let sum: f64 = got[3..].iter().sum();
    assert!((sum - 1.0).abs() < 1e-12);
}

#[test]
fn softmax_any_axis_all_variants_and_broadcast_masks_match_oracle() {
    let mut e = engine();
    let shape = [2_usize, 3, 4, 2];
    let n: usize = shape.iter().product();
    let x_f64: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 3.0).collect();
    let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
    let mask_cases: Vec<(Vec<usize>, Vec<bool>)> = vec![
        (shape.to_vec(), (0..n).map(|i| i % 5 != 0).collect()),
        (
            vec![2, 1, 4, 1],
            vec![true, false, true, true, false, true, true, false],
        ),
        (vec![1, 2], vec![true, false]),
    ];
    let xt64 = Tensor::new(shape, &x_f64).unwrap().into_dyn();
    let xt32 = Tensor::new(shape, &x_f32).unwrap().into_dyn();
    for axis in 0..shape.len() {
        for log in [false, true] {
            let ref_y = ref_forward_nd(&shape, axis, &x_f64, None, log);
            let op = Softmax::new(axis, log, false);
            let got_y64 = apply(&op, &mut e, [&xt64]).unwrap();
            for (g, w) in logical::<f64>(&got_y64).iter().zip(&ref_y) {
                assert!(
                    (g - w).abs() < 1e-13,
                    "f64 axis={axis} log={log}: {g} vs {w}"
                );
            }
            let got_y32 = apply(&op, &mut e, [&xt32]).unwrap();
            for (g, w) in logical::<f32>(&got_y32).iter().zip(&ref_y) {
                assert!(
                    (f64::from(*g) - w).abs() < 2e-5,
                    "f32 axis={axis} log={log}: {g} vs {w}"
                );
            }

            let masked_op = Softmax::new(axis, log, true);
            for (m_shape, m_data) in &mask_cases {
                let full_mask = expand_mask(&shape, m_shape, m_data);
                let ref_my = ref_forward_nd(&shape, axis, &x_f64, Some(&full_mask), log);
                let mt = Tensor::from_host_buffer(
                    tenferro_core::layout::Layout::compact(m_shape).unwrap(),
                    m_data.clone().into(),
                )
                .ok()
                .unwrap()
                .into_dyn();
                let got_my = apply(&masked_op, &mut e, [&xt64, &mt]).unwrap();
                for (g, w) in logical::<f64>(&got_my).iter().zip(&ref_my) {
                    if w.is_infinite() {
                        assert_eq!(*g, *w);
                    } else {
                        assert!(
                            (g - w).abs() < 1e-13,
                            "masked f64 axis={axis} log={log} m={m_shape:?}: {g} vs {w}"
                        );
                    }
                }
                let got_my32 = apply(&masked_op, &mut e, [&xt32, &mt]).unwrap();
                for (g, w) in logical::<f32>(&got_my32).iter().zip(&ref_my) {
                    if w.is_infinite() {
                        assert_eq!(f64::from(*g), *w);
                    } else {
                        assert!(
                            (f64::from(*g) - w).abs() < 2e-5,
                            "masked f32 axis={axis} log={log} m={m_shape:?}: {g} vs {w}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_reads_non_contiguous_inputs_and_masks() {
    let mut e = engine();
    let values = [1.0_f64, -2.0, 3.0, 0.5, -1.0, 2.0];
    let mask_values = [true, false, true, true, false, true];
    let compact = Tensor::new([2, 3], &values).unwrap().into_dyn();
    let compact_mask = Tensor::new([2, 3], &mask_values).unwrap().into_dyn();
    let gap_x = padded(&values, 99.0);
    let gap_mask = padded(&mask_values, true);
    for axis in [0, 1] {
        for log in [false, true] {
            for masked in [false, true] {
                let op = Softmax::new(axis, log, masked);
                let want = if masked {
                    apply(&op, &mut e, [&compact, &compact_mask]).unwrap()
                } else {
                    apply(&op, &mut e, [&compact]).unwrap()
                };
                let got = if masked {
                    apply(&op, &mut e, [&gap_x, &gap_mask]).unwrap()
                } else {
                    apply(&op, &mut e, [&gap_x]).unwrap()
                };
                assert_eq!(logical::<f64>(&got), logical::<f64>(&want));
            }
        }
    }

    // Transposed input and broadcast mask.
    let base = Tensor::new([3, 2], &[1.0_f64, 3.0, 5.0, 2.0, 4.0, 6.0])
        .unwrap()
        .into_dyn();
    let transposed = base.t().into_dyn();
    let compact_t = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let mask = Tensor::new([2, 1], &[true, false]).unwrap().into_dyn();
    for axis in [0, 1] {
        let op = Softmax::new(axis, true, true);
        let want = apply(&op, &mut e, [&compact_t, &mask]).unwrap();
        let got = apply(&op, &mut e, [&transposed, &mask]).unwrap();
        assert_eq!(logical::<f64>(&got), logical::<f64>(&want));
    }
}

#[test]
fn softmax_empty_axis_and_validation() {
    let mut e = engine();
    let empty = Tensor::from_host_buffer(
        tenferro_core::layout::Layout::new(&[0, 2], &[2, 1], 0).unwrap(),
        Vec::<f64>::new().into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let out = apply(&Softmax::plain(0), &mut e, [&empty]).unwrap();
    assert_eq!(out.layout().dims(), &[0, 2]);
    assert!(logical::<f64>(&out).is_empty());

    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let ints = Tensor::new([2, 3], &[1_i32, 2, 3, 4, 5, 6])
        .unwrap()
        .into_dyn();
    assert!(matches!(
        apply(&Softmax::plain(0), &mut e, [&ints]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&Softmax::plain(2), &mut e, [&x]),
        Err(Error::Shape)
    ));
    let not_bool = Tensor::new([3], &[1_i32, 0, 1]).unwrap().into_dyn();
    assert!(matches!(
        apply(&Softmax::masked(0), &mut e, [&x, &not_bool]),
        Err(Error::Unsupported)
    ));
    let bad_mask = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    assert!(matches!(
        apply(&Softmax::masked(0), &mut e, [&x, &bad_mask]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(&Softmax::masked(0), &mut e, [&x]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(&Softmax::plain(0), &mut e, [&x, &bad_mask]),
        Err(Error::Shape)
    ));

    // A mask on a conjugated operand keeps the real-float softmax unchanged.
    let plain = apply(&Softmax::plain(1), &mut e, [&x]).unwrap();
    let conj = apply(&Softmax::plain(1), &mut e, [Input::from(&x).conj()]).unwrap();
    assert_eq!(logical::<f64>(&conj), logical::<f64>(&plain));
    assert_eq!(x.dtype(), DType::F64);
}

#[test]
fn symbolic_mask_broadcast_records_equality() {
    let mut cx = Shapes::new();
    let n = cx.symbolic().unwrap();
    let x = Meta::new(DType::F32, Dims::from(&[n, Dim::new(3)][..]));
    let mask = Meta::new(DType::Bool, Dims::from(&[Dim::new(2), Dim::new(1)][..]));
    let mut y = Metas::default();
    Softmax::masked(1)
        .infer(&mut cx, &[x, mask], &mut y)
        .unwrap();
    assert_eq!(y[0].dims[0], n);
    assert_eq!(cx.guards().len(), 1);
    assert_eq!(cx.guards()[0].kind, GuardKind::Same);
    assert!(cx.bind(&[2]).is_ok());
    assert!(matches!(cx.bind(&[3]), Err(Error::Shape)));
}

#[test]
fn softmax_stages_and_combines_without_writing_on_error() {
    let mut e = engine();
    // A unit-axis stride need not be canonical for the data to be compact.
    let layout = tenferro_core::layout::Layout::new(&[6, 1], &[1, 42], 0).unwrap();
    let values = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::from_host_buffer(layout, values.to_vec().into())
        .ok()
        .unwrap()
        .into_dyn();
    let compact = Tensor::new([6, 1], &values).unwrap().into_dyn();
    let op = Softmax::plain(0);
    let expected = logical::<f64>(&apply(&op, &mut e, [&compact]).unwrap());
    let layout = tenferro_core::layout::Layout::new(&[6, 1], &[2, 42], 0).unwrap();
    let mut dest = Tensor::from_host_buffer(layout, vec![10.0_f64; 12].into())
        .ok()
        .unwrap()
        .into_dyn();
    run_into(&op, &mut e, [&x], std::slice::from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), expected);
    run_into_with_modes(
        &op,
        &mut e,
        [&x],
        std::slice::from_mut(&mut dest),
        &[TargetMode::Combine {
            alpha: Coeff::real(1.0),
            beta: Coeff::real(1.0),
        }],
    )
    .unwrap();
    let combined: Vec<_> = expected.iter().map(|v| 2.0 * v).collect();
    assert_eq!(logical::<f64>(&dest), combined);
    assert!(matches!(
        run_into(
            &Softmax::plain(2),
            &mut e,
            [&x],
            std::slice::from_mut(&mut dest)
        ),
        Err(Error::Shape)
    ));
    assert_eq!(logical::<f64>(&dest), combined);
}

#[test]
fn softmax_direct_path_matches_fallback_bit_for_bit() {
    let mut e = engine();
    let custom_nan = f64::from_bits(0x7ff8_0000_0000_0123);
    let cases_1d: &[(&str, &[f64])] = &[
        ("empty", &[]),
        ("len1_zero", &[0.0]),
        ("len1_neg_zero", &[-0.0]),
        ("len1_nan", &[custom_nan]),
        ("signed_zeros", &[-0.0, 0.0, -0.0, 0.0]),
        ("nan_mixed", &[1.0, custom_nan, -2.0, 0.5]),
        ("neg_inf_mix", &[0.0, f64::NEG_INFINITY, -0.0, 1.0]),
        ("subnormals", &[f64::MIN_POSITIVE / 2.0, -0.0, 0.0, 1e-300]),
    ];

    for &(name, vals) in cases_1d {
        let compact = Tensor::new([vals.len()], vals).unwrap().into_dyn();
        let mut buf = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            buf.push(v);
            buf.push(999.0);
        }
        let strided = Tensor::from_host_buffer(
            tenferro_core::layout::Layout::new(&[vals.len()], &[2], 0).unwrap(),
            buf.into(),
        )
        .ok()
        .unwrap()
        .into_dyn();
        for log in [false, true] {
            let op = Softmax::new(0, log, false);
            let got = logical::<f64>(&apply(&op, &mut e, [&compact]).unwrap());
            let want = logical::<f64>(&apply(&op, &mut e, [&strided]).unwrap());
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{name} log={log}[{i}]: {g} vs {w}"
                );
            }
        }
    }

    // f32 bit-identity + nonzero-offset contiguous sliced input + run_into + multi-threaded.
    let vals32 = [-0.0_f32, 0.0, 1.0, f32::NAN, -3.5, 2.25];
    let x32 = Tensor::new([6], &vals32).unwrap().into_dyn();
    let mut buf32 = Vec::with_capacity(12);
    for &v in &vals32 {
        buf32.push(v);
        buf32.push(99.0);
    }
    let s32 = Tensor::from_host_buffer(
        tenferro_core::layout::Layout::new(&[6], &[2], 0).unwrap(),
        buf32.into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    for log in [false, true] {
        let op = Softmax::new(0, log, false);
        let g = logical::<f32>(&apply(&op, &mut e, [&x32]).unwrap());
        let w = logical::<f32>(&apply(&op, &mut e, [&s32]).unwrap());
        for (i, (&gv, &wv)) in g.iter().zip(&w).enumerate() {
            assert_eq!(gv.to_bits(), wv.to_bits(), "f32 log={log}[{i}]");
        }
    }

    let base = Tensor::new([6], &[99.0_f64, -0.0, 0.5, -1.5, 2.0, 88.0])
        .unwrap()
        .into_dyn();
    let sliced = base.slice(0, 1..5, 1).unwrap();
    let expected = logical::<f64>(
        &apply(
            &Softmax::plain(0),
            &mut e,
            [&Tensor::new([4], &[-0.0_f64, 0.5, -1.5, 2.0])
                .unwrap()
                .into_dyn()],
        )
        .unwrap(),
    );
    let mut dst = Tensor::new([4], &[0.0_f64; 4]).unwrap().into_dyn();
    run_into(
        &Softmax::plain(0),
        &mut e,
        [&sliced],
        std::slice::from_mut(&mut dst),
    )
    .unwrap();
    for (i, (&g, &w)) in logical::<f64>(&dst).iter().zip(&expected).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "softmax sliced run_into[{i}]");
    }

    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);
    let large_vals: Vec<f64> = (0..2048).map(|i| (i as f64 * 0.13).sin()).collect();
    let large = Tensor::new([2048], &large_vals).unwrap().into_dyn();
    let out_par = logical::<f64>(&apply(&Softmax::plain(0), &mut par, [&large]).unwrap());
    let sum: f64 = out_par.iter().sum();
    assert!((sum - 1.0).abs() < 1e-12);
}

#[test]
fn softmax_nonzero_offset_contiguous_views() {
    let mut e = engine();
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);

    // 1D nonzero-offset contiguous view (direct serial/parallel + masked fallback with offset mask).
    let base = Tensor::new([8], &[50.0_f64, -50.0, 0.25, -1.5, 2.0, 0.75, 40.0, -40.0])
        .unwrap()
        .into_dyn();
    let view = base.slice(0, 2..6, 1).unwrap();
    assert!(view.layout().is_contiguous());
    assert_eq!(view.layout().offset(), 2);
    let compact = Tensor::new([4], &[0.25_f64, -1.5, 2.0, 0.75])
        .unwrap()
        .into_dyn();

    let mask_base = Tensor::new([8], &[false, false, true, false, true, true, false, false])
        .unwrap()
        .into_dyn();
    let mask_view = mask_base.slice(0, 2..6, 1).unwrap();
    assert!(mask_view.layout().is_contiguous());
    assert_eq!(mask_view.layout().offset(), 2);
    let mask_compact = Tensor::new([4], &[true, false, true, true])
        .unwrap()
        .into_dyn();

    for log in [false, true] {
        let op = Softmax::new(0, log, false);
        let want = logical::<f64>(&apply(&op, &mut e, [&compact]).unwrap());
        let got = logical::<f64>(&apply(&op, &mut e, [&view]).unwrap());
        let got_par = logical::<f64>(&apply(&op, &mut par, [&view]).unwrap());
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "offset 1d log={log}[{i}]");
        }
        for (i, (&g, &w)) in got_par.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "offset 1d par log={log}[{i}]");
        }

        let masked = Softmax::new(0, log, true);
        let want_m = logical::<f64>(&apply(&masked, &mut e, [&compact, &mask_compact]).unwrap());
        let got_m = logical::<f64>(&apply(&masked, &mut e, [&view, &mask_view]).unwrap());
        for (i, (&g, &w)) in got_m.iter().zip(&want_m).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "offset masked log={log}[{i}]");
        }
    }

    // 2D nonzero-offset contiguous view on both axes.
    let base2d = Tensor::new(
        [2, 5],
        &[10.0_f64, 20.0, 0.5, -1.0, 2.0, 1.5, -0.5, 3.0, 30.0, 40.0],
    )
    .unwrap()
    .into_dyn();
    let view2d = base2d.slice(1, 1..4, 1).unwrap();
    assert!(view2d.layout().is_contiguous());
    assert_eq!(view2d.layout().offset(), 2);
    let compact2d = Tensor::new([2, 3], &[0.5_f64, -1.0, 2.0, 1.5, -0.5, 3.0])
        .unwrap()
        .into_dyn();
    for axis in [0, 1] {
        for log in [false, true] {
            let op = Softmax::new(axis, log, false);
            let want = logical::<f64>(&apply(&op, &mut e, [&compact2d]).unwrap());
            let got = logical::<f64>(&apply(&op, &mut e, [&view2d]).unwrap());
            let got_par = logical::<f64>(&apply(&op, &mut par, [&view2d]).unwrap());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "offset 2d axis={axis} log={log}[{i}]"
                );
            }
            for (i, (&g, &w)) in got_par.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "offset 2d par axis={axis} log={log}[{i}]"
                );
            }
        }
    }
}

#[test]
fn softmax_direct_scratch_is_per_engine_under_shared_plan_cache() {
    let plans = tenferro_core::engine::PlanCache::new(8);
    let mut serial_e = serial().with_plan_cache(plans.clone());
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut parallel_e = tenferro_cpu::one_route::engine(pool).with_plan_cache(plans);
    let values: Vec<f64> = (0..32).map(|i| (i as f64 * 0.17).sin()).collect();
    let x = Tensor::new([2, 8, 2], &values).unwrap().into_dyn();
    let op = Softmax::new(1, false, false);
    let serial_out = logical::<f64>(&apply(&op, &mut serial_e, [&x]).unwrap());
    let parallel_out = logical::<f64>(&apply(&op, &mut parallel_e, [&x]).unwrap());
    for (i, (&s, &p)) in serial_out.iter().zip(&parallel_out).enumerate() {
        assert_eq!(s.to_bits(), p.to_bits(), "shared cache[{i}]");
    }
    assert_eq!(serial_e.plan_cache().stats().cached, 0);
    assert_eq!(parallel_e.plan_cache().stats().cached, 0);
    assert_eq!(serial_e.lease_stats().cached, 1);
    assert_eq!(parallel_e.lease_stats().cached, 1);
}
