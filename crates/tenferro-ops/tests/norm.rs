mod common;

use std::mem::size_of;

use common::{logical, padded};
use strided_nn::row::{norm_row_scratch_len, AxisShape, NormEntry, NormRow};
use tenferro_core::{
    layout::Layout,
    op::{apply, run_into, run_into_with_modes, Error},
    target::{Coeff, TargetMode},
    tensor::Tensor,
};
use tenferro_cpu::one_route::{serial, CpuEngineExt};
use tenferro_route_ops::Norm;

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

/// Scalar f64 reference forward over `[inner, axis_len, outer]`.
fn ref_forward(
    shape: &[usize],
    axis: usize,
    x: &[f64],
    w: Option<&[f64]>,
    b: Option<&[f64]>,
    eps: f64,
    center: bool,
) -> Vec<f64> {
    let inner: usize = shape[..axis].iter().product();
    let n = shape[axis];
    let outer: usize = shape[axis + 1..].iter().product();
    let mut y = vec![0.0; x.len()];
    for o in 0..outer {
        for i in 0..inner {
            let idx = |j: usize| i + inner * (j + n * o);
            let mean = if center {
                (0..n).map(|j| x[idx(j)]).sum::<f64>() / n as f64
            } else {
                0.0
            };
            let var = (0..n).map(|j| (x[idx(j)] - mean).powi(2)).sum::<f64>() / n as f64;
            let inv = 1.0 / (var + eps).sqrt();
            for j in 0..n {
                let mut v = (x[idx(j)] - mean) * inv;
                if let Some(w) = w {
                    v *= w[j];
                }
                if let Some(b) = b {
                    v += b[j];
                }
                y[idx(j)] = v;
            }
        }
    }
    y
}

fn data(len: usize, seed: f64) -> Vec<f64> {
    (0..len)
        .map(|k| ((k as f64 * 0.37 + seed).sin() * 2.0) + 0.1 * k as f64 / len as f64)
        .collect()
}

fn assert_close(got: &[f64], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}[{k}]: got {g}, want {w}"
        );
    }
}

fn apply_norm(
    e: &mut tenferro_core::engine::Engine,
    norm: Norm,
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
) -> Tensor {
    match (w, b) {
        (Some(w), Some(b)) => apply(&norm.with_affine(true, true), e, [x, w, b]).unwrap(),
        (Some(w), None) => apply(&norm.with_affine(true, false), e, [x, w]).unwrap(),
        (None, Some(b)) => apply(&norm.with_affine(false, true), e, [x, b]).unwrap(),
        (None, None) => apply(&norm, e, [x]).unwrap(),
    }
}

const SHAPES: &[(&[usize], usize)] = &[
    (&[7, 5], 0),
    (&[7, 5], 1),
    (&[3, 9, 4], 1),
    (&[3, 4, 2], 0),
    (&[33, 2, 3], 2),
    (&[1, 6], 1),
];

#[test]
fn norm_forward_matches_reference_on_every_axis_and_affine_combination() {
    let mut e = engine();
    for &(shape, axis) in SHAPES {
        let len: usize = shape.iter().product();
        let n = shape[axis];
        let xv = data(len, 0.3);
        let wv = data(n, 1.7);
        let bv = data(n, -0.4);
        let x = Tensor::from_host_buffer(Layout::compact(shape).unwrap(), xv.clone().into())
            .ok()
            .unwrap()
            .into_dyn();
        let w = Tensor::new([n], &wv).unwrap().into_dyn();
        let b = Tensor::new([n], &bv).unwrap().into_dyn();
        for center in [true, false] {
            let base = if center {
                Norm::layer(axis, 1e-5)
            } else {
                Norm::rms(axis, 1e-5)
            };
            for (wo, bo) in [
                (None, None),
                (Some(&w), None),
                (None, Some(&b)),
                (Some(&w), Some(&b)),
            ] {
                let out = apply_norm(&mut e, base, &x, wo, bo);
                let want = ref_forward(
                    shape,
                    axis,
                    &xv,
                    wo.map(|_| wv.as_slice()),
                    bo.map(|_| bv.as_slice()),
                    1e-5,
                    center,
                );
                let what = format!("{shape:?} axis {axis} center {center}");
                assert_eq!(out.layout().dims(), shape);
                assert_close(&logical::<f64>(&out), &want, 1e-12, &what);
            }
        }
    }
}

#[test]
fn norm_f32_matches_f64_reference() {
    let mut e = engine();
    for &(shape, axis) in SHAPES {
        let len: usize = shape.iter().product();
        let x64 = data(len, 0.9);
        let x32: Vec<f32> = x64.iter().map(|&v| v as f32).collect();
        let rounded: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
        let x = Tensor::from_host_buffer(Layout::compact(shape).unwrap(), x32.clone().into())
            .ok()
            .unwrap()
            .into_dyn();
        for center in [true, false] {
            let norm = if center {
                Norm::layer(axis, 1e-5)
            } else {
                Norm::rms(axis, 1e-5)
            };
            let out = apply(&norm, &mut e, [&x]).unwrap();
            let want = ref_forward(shape, axis, &rounded, None, None, 1e-5, center);
            let got: Vec<f64> = logical::<f32>(&out).into_iter().map(f64::from).collect();
            assert_close(&got, &want, 1e-5, "f32 forward");
        }
    }
}

#[test]
fn norm_reads_non_contiguous_views_and_affine_parameters() {
    let mut e = engine();
    let xv = [1.0_f64, -2.0, 3.0, 0.5, -1.0, 2.0];
    let compact = Tensor::new([2, 3], &xv).unwrap().into_dyn();
    let gap_x = padded(&xv, 99.0);
    for axis in [0, 1] {
        let n = if axis == 0 { 2 } else { 3 };
        let wv: Vec<f64> = (0..n).map(|j| 1.5 - j as f64 * 0.75).collect();
        let bv: Vec<f64> = (0..n).map(|j| 0.25 + j as f64 * 0.5).collect();
        let w = Tensor::from_host_buffer(Layout::compact(&[n]).unwrap(), wv.clone().into())
            .ok()
            .unwrap()
            .into_dyn();
        let b = Tensor::from_host_buffer(Layout::compact(&[n]).unwrap(), bv.clone().into())
            .ok()
            .unwrap()
            .into_dyn();
        let w_rev = Tensor::from_host_buffer(
            Layout::new(&[n], &[-1], (n - 1) as isize).unwrap(),
            wv.iter().rev().copied().collect::<Vec<_>>().into(),
        )
        .ok()
        .unwrap()
        .into_dyn();
        let b_rev = Tensor::from_host_buffer(
            Layout::new(&[n], &[-1], (n - 1) as isize).unwrap(),
            bv.iter().rev().copied().collect::<Vec<_>>().into(),
        )
        .ok()
        .unwrap()
        .into_dyn();
        for center in [true, false] {
            let norm = if center {
                Norm::layer(axis, 1e-5)
            } else {
                Norm::rms(axis, 1e-5)
            };
            let want = apply_norm(&mut e, norm, &compact, Some(&w), Some(&b));
            let got = apply_norm(&mut e, norm, &gap_x, Some(&w_rev), Some(&b_rev));
            assert_eq!(logical::<f64>(&got), logical::<f64>(&want));
        }
    }

    let base = Tensor::new([3, 2], &[1.0_f64, 3.0, 5.0, 2.0, 4.0, 6.0])
        .unwrap()
        .into_dyn();
    let transposed = base.t().into_dyn();
    let compact_t = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    for axis in [0, 1] {
        for center in [true, false] {
            let norm = if center {
                Norm::layer(axis, 1e-5)
            } else {
                Norm::rms(axis, 1e-5)
            };
            let want = apply(&norm, &mut e, [&compact_t]).unwrap();
            let got = apply(&norm, &mut e, [&transposed]).unwrap();
            assert_eq!(logical::<f64>(&got), logical::<f64>(&want));
        }
    }
}

#[test]
fn norm_long_axes_and_empty_axes() {
    let mut e = engine();
    for (shape, axis) in [(vec![2_usize, 5_000], 0), (vec![2, 5_000], 1)] {
        let len: usize = shape.iter().product();
        let xv = data(len, 0.4);
        let x = Tensor::from_host_buffer(Layout::compact(&shape).unwrap(), xv.clone().into())
            .ok()
            .unwrap()
            .into_dyn();
        for center in [true, false] {
            let norm = if center {
                Norm::layer(axis, 1e-5)
            } else {
                Norm::rms(axis, 1e-5)
            };
            let out = apply(&norm, &mut e, [&x]).unwrap();
            let want = ref_forward(&shape, axis, &xv, None, None, 1e-5, center);
            assert_close(&logical::<f64>(&out), &want, 1e-11, "long norm");
        }
    }

    let empty = Tensor::from_host_buffer(
        Layout::new(&[0, 3], &[3, 1], 0).unwrap(),
        Vec::<f64>::new().into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let out = apply(&Norm::layer(0, 1e-5), &mut e, [&empty]).unwrap();
    assert_eq!(out.layout().dims(), &[0, 3]);
    assert!(logical::<f64>(&out).is_empty());

    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    assert!(matches!(
        apply(&Norm::layer(0, -1.0), &mut e, [&x]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&Norm::layer(0, f64::NAN), &mut e, [&x]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&Norm::layer(2, 1e-5), &mut e, [&x]),
        Err(Error::Shape)
    ));
    let ints = Tensor::new([2, 3], &[1_i32, 2, 3, 4, 5, 6])
        .unwrap()
        .into_dyn();
    assert!(matches!(
        apply(&Norm::layer(0, 1e-5), &mut e, [&ints]),
        Err(Error::Unsupported)
    ));
    let short = Tensor::new([3], &[1.0_f64, 2.0, 3.0]).unwrap().into_dyn();
    let wrong_affine = Norm::layer(0, 1e-5).with_affine(true, false);
    assert!(matches!(
        apply(&wrong_affine, &mut e, [&x, &short]),
        Err(Error::Shape)
    ));
    let wrong_dtype = Tensor::new([2], &[1_i32, 2]).unwrap().into_dyn();
    assert!(matches!(
        apply(&wrong_affine, &mut e, [&x, &wrong_dtype]),
        Err(Error::Unsupported)
    ));
    assert!(matches!(
        apply(&wrong_affine, &mut e, [&x]),
        Err(Error::Shape)
    ));
}

#[test]
fn norm_stages_and_combines_without_writing_on_error() {
    let mut e = engine();
    // A unit-axis stride need not be canonical for the data to be compact.
    let layout = tenferro_core::layout::Layout::new(&[6, 1], &[1, 42], 0).unwrap();
    let values = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let x = Tensor::from_host_buffer(layout, values.to_vec().into())
        .ok()
        .unwrap()
        .into_dyn();
    let compact = Tensor::new([6, 1], &values).unwrap().into_dyn();
    let op = Norm::layer(0, 1e-5);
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
            &Norm::layer(2, 1e-5),
            &mut e,
            [&x],
            std::slice::from_mut(&mut dest)
        ),
        Err(Error::Shape)
    ));
    assert_eq!(logical::<f64>(&dest), combined);
}

#[test]
fn norm_direct_path_matches_fallback_bit_for_bit() {
    let mut e = engine();
    let custom_nan = f64::from_bits(0x7ff8_0000_0000_0123);
    let cases_1d: &[(&str, &[f64])] = &[
        ("empty", &[]),
        ("len1_zero", &[0.0]),
        ("len1_neg_zero", &[-0.0]),
        ("len1_val", &[2.5]),
        ("len1_nan", &[custom_nan]),
        ("signed_zeros", &[-0.0, 0.0, -0.0, 0.0]),
        ("nan_mixed", &[1.0, custom_nan, -2.0, 0.5]),
        ("subnormals", &[f64::MIN_POSITIVE / 2.0, -0.0, 0.0, 1e-150]),
    ];

    for &(name, vals) in cases_1d {
        let compact = Tensor::new([vals.len()], vals).unwrap().into_dyn();
        let mut buf = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            buf.push(v);
            buf.push(999.0);
        }
        let strided =
            Tensor::from_host_buffer(Layout::new(&[vals.len()], &[2], 0).unwrap(), buf.into())
                .ok()
                .unwrap()
                .into_dyn();
        for center in [true, false] {
            let op = if center {
                Norm::layer(0, 1e-5)
            } else {
                Norm::rms(0, 1e-5)
            };
            let got = logical::<f64>(&apply(&op, &mut e, [&compact]).unwrap());
            let want = logical::<f64>(&apply(&op, &mut e, [&strided]).unwrap());
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "{name} center={center}[{i}]: {g} vs {w}"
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
    let s32 = Tensor::from_host_buffer(Layout::new(&[6], &[2], 0).unwrap(), buf32.into())
        .ok()
        .unwrap()
        .into_dyn();
    for center in [true, false] {
        let op = if center {
            Norm::layer(0, 1e-5)
        } else {
            Norm::rms(0, 1e-5)
        };
        let g = logical::<f32>(&apply(&op, &mut e, [&x32]).unwrap());
        let w = logical::<f32>(&apply(&op, &mut e, [&s32]).unwrap());
        for (i, (&gv, &wv)) in g.iter().zip(&w).enumerate() {
            assert_eq!(gv.to_bits(), wv.to_bits(), "f32 center={center}[{i}]");
        }
    }

    let base = Tensor::new([6], &[99.0_f64, -0.0, 0.5, -1.5, 2.0, 88.0])
        .unwrap()
        .into_dyn();
    let sliced = base.slice(0, 1..5, 1).unwrap();
    let expected = logical::<f64>(
        &apply(
            &Norm::layer(0, 1e-5),
            &mut e,
            [&Tensor::new([4], &[-0.0_f64, 0.5, -1.5, 2.0])
                .unwrap()
                .into_dyn()],
        )
        .unwrap(),
    );
    let mut dst = Tensor::new([4], &[0.0_f64; 4]).unwrap().into_dyn();
    run_into(
        &Norm::layer(0, 1e-5),
        &mut e,
        [&sliced],
        std::slice::from_mut(&mut dst),
    )
    .unwrap();
    for (i, (&g, &w)) in logical::<f64>(&dst).iter().zip(&expected).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "norm sliced run_into[{i}]");
    }

    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);
    let large_vals: Vec<f64> = (0..2048).map(|i| (i as f64 * 0.13).sin() + 1.0).collect();
    let large = Tensor::new([2048], &large_vals).unwrap().into_dyn();
    let out_par = logical::<f64>(&apply(&Norm::layer(0, 1e-5), &mut par, [&large]).unwrap());
    let mean: f64 = out_par.iter().sum::<f64>() / out_par.len() as f64;
    assert!(mean.abs() < 1e-11);
}

#[test]
fn norm_nonzero_offset_contiguous_views() {
    let mut e = engine();
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut par = tenferro_cpu::one_route::engine(pool);

    // 1D nonzero-offset contiguous view (direct serial/parallel + affine fallback with offset weight/bias).
    let base = Tensor::new([8], &[50.0_f64, -50.0, 1.0, -2.0, 3.0, 4.0, 60.0, -60.0])
        .unwrap()
        .into_dyn();
    let view = base.slice(0, 2..6, 1).unwrap();
    assert!(view.layout().is_contiguous());
    assert_eq!(view.layout().offset(), 2);
    let compact = Tensor::new([4], &[1.0_f64, -2.0, 3.0, 4.0])
        .unwrap()
        .into_dyn();

    let w_base = Tensor::new([7], &[99.0_f64, 0.5, 1.5, -0.75, 2.0, 88.0, 77.0])
        .unwrap()
        .into_dyn();
    let w_view = w_base.slice(0, 1..5, 1).unwrap();
    assert!(w_view.layout().is_contiguous());
    assert_eq!(w_view.layout().offset(), 1);
    let w_compact = Tensor::new([4], &[0.5_f64, 1.5, -0.75, 2.0])
        .unwrap()
        .into_dyn();

    let b_base = Tensor::new([7], &[-99.0_f64, -88.0, 0.25, -0.5, 1.0, 0.125, 77.0])
        .unwrap()
        .into_dyn();
    let b_view = b_base.slice(0, 2..6, 1).unwrap();
    assert!(b_view.layout().is_contiguous());
    assert_eq!(b_view.layout().offset(), 2);
    let b_compact = Tensor::new([4], &[0.25_f64, -0.5, 1.0, 0.125])
        .unwrap()
        .into_dyn();

    for center in [true, false] {
        let op = if center {
            Norm::layer(0, 1e-5)
        } else {
            Norm::rms(0, 1e-5)
        };
        let want = logical::<f64>(&apply(&op, &mut e, [&compact]).unwrap());
        let got = logical::<f64>(&apply(&op, &mut e, [&view]).unwrap());
        let got_par = logical::<f64>(&apply(&op, &mut par, [&view]).unwrap());
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "offset 1d center={center}[{i}]");
        }
        for (i, (&g, &w)) in got_par.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "offset 1d par center={center}[{i}]"
            );
        }

        let want_aff = logical::<f64>(&apply_norm(
            &mut e,
            op,
            &compact,
            Some(&w_compact),
            Some(&b_compact),
        ));
        let got_aff = logical::<f64>(&apply_norm(&mut e, op, &view, Some(&w_view), Some(&b_view)));
        for (i, (&g, &w)) in got_aff.iter().zip(&want_aff).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "offset affine center={center}[{i}]"
            );
        }
    }

    // 2D nonzero-offset contiguous view on both axes.
    let base2d = Tensor::new(
        [2, 5],
        &[10.0_f64, 20.0, 1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 30.0, 40.0],
    )
    .unwrap()
    .into_dyn();
    let view2d = base2d.slice(1, 1..4, 1).unwrap();
    assert!(view2d.layout().is_contiguous());
    assert_eq!(view2d.layout().offset(), 2);
    let compact2d = Tensor::new([2, 3], &[1.0_f64, -2.0, 3.0, 0.5, -1.0, 2.0])
        .unwrap()
        .into_dyn();
    for axis in [0, 1] {
        for center in [true, false] {
            let op = if center {
                Norm::layer(axis, 1e-5)
            } else {
                Norm::rms(axis, 1e-5)
            };
            let want = logical::<f64>(&apply(&op, &mut e, [&compact2d]).unwrap());
            let got = logical::<f64>(&apply(&op, &mut e, [&view2d]).unwrap());
            let got_par = logical::<f64>(&apply(&op, &mut par, [&view2d]).unwrap());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "offset 2d axis={axis} center={center}[{i}]"
                );
            }
            for (i, (&g, &w)) in got_par.iter().zip(&want).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    w.to_bits(),
                    "offset 2d par axis={axis} center={center}[{i}]"
                );
            }
        }
    }
}

#[test]
fn norm_direct_parallel_long_contiguous_row_allocates_split_scratch() {
    let n = 262_144;
    let values: Vec<f64> = (0..n).map(|i| (i as f64 * 0.013).sin() + 0.25).collect();
    let x = Tensor::new([n], &values).unwrap().into_dyn();
    assert!(x.layout().is_contiguous());
    assert_eq!(x.layout().dims(), &[n]);
    let mut serial_e = serial();
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut parallel_e = tenferro_cpu::one_route::engine(pool);
    assert!(parallel_e.threads() > 1, "expected the multi-thread engine");
    let op = Norm::layer(0, 1e-5);
    let serial_out = logical::<f64>(&apply(&op, &mut serial_e, [&x]).unwrap());
    let parallel_out = logical::<f64>(&apply(&op, &mut parallel_e, [&x]).unwrap());
    for (i, (&s, &p)) in serial_out.iter().zip(&parallel_out).enumerate() {
        assert_eq!(s.to_bits(), p.to_bits(), "long contiguous row[{i}]");
    }
    let expected_scratch_bytes = norm_row_scratch_len::<f64>(
        NormRow { center: true },
        AxisShape {
            inner: 1,
            axis_len: n,
            outer: 1,
        },
        NormEntry::Forward,
        parallel_e.threads(),
    ) * size_of::<f64>();
    assert_eq!(
        parallel_e.usage().scratch_bytes,
        expected_scratch_bytes,
        "long contiguous row split scratch bytes"
    );
}

#[test]
fn norm_direct_scratch_is_per_engine_under_shared_plan_cache() {
    let plans = tenferro_core::engine::PlanCache::new(8);
    let mut serial_e = serial().with_plan_cache(plans.clone());
    let pool = tenferro_cpu::Pool::builder().threads(2).build().unwrap();
    let mut parallel_e = tenferro_cpu::one_route::engine(pool).with_plan_cache(plans);
    let values: Vec<f64> = (0..32).map(|i| (i as f64 * 0.17).sin()).collect();
    let x = Tensor::new([2, 8, 2], &values).unwrap().into_dyn();
    let op = Norm::layer(1, 1e-5);
    let serial_out = logical::<f64>(&apply(&op, &mut serial_e, [&x]).unwrap());
    let parallel_out = logical::<f64>(&apply(&op, &mut parallel_e, [&x]).unwrap());
    for (i, (&s, &p)) in serial_out.iter().zip(&parallel_out).enumerate() {
        assert_eq!(s.to_bits(), p.to_bits(), "shared cache[{i}]");
    }
    assert_eq!(serial_e.plan_cache().stats().cached, 0);
    assert_eq!(parallel_e.plan_cache().stats().cached, 0);
}
