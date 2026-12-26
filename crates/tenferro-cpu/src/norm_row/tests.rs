use tenferro_tensor::backend::{NormRowForward, NormRowParamGrads, NormRowParams, NormRowStats};
use tenferro_tensor::{Engine, Tensor, TensorRead, TensorStructural, TensorView};

use crate::test_support::cpu_engine;
use crate::CpuEngine;

/// Scalar f64 reference forward over `[inner, axis_len, outer]`.
fn ref_forward(
    shape: &[usize],
    axis: usize,
    x: &[f64],
    w: Option<&[f64]>,
    b: Option<&[f64]>,
    eps: f64,
    center: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let inner: usize = shape[..axis].iter().product();
    let n = shape[axis];
    let outer: usize = shape[axis + 1..].iter().product();
    let mut y = vec![0.0; x.len()];
    let mut means = vec![0.0; inner * outer];
    let mut invs = vec![0.0; inner * outer];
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
            means[i + inner * o] = mean;
            invs[i + inner * o] = inv;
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
    (y, means, invs)
}

/// Central-difference gradient of `sum(dy * f(v))` with respect to every entry of `v`.
fn numeric_grad(v: &[f64], dy: &[f64], f: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
    let h = 1e-6;
    (0..v.len())
        .map(|k| {
            let mut p = v.to_vec();
            let mut m = v.to_vec();
            p[k] += h;
            m[k] -= h;
            let (fp, fm) = (f(&p), f(&m));
            fp.iter()
                .zip(&fm)
                .zip(dy)
                .map(|((a, b), g)| g * (a - b))
                .sum::<f64>()
                / (2.0 * h)
        })
        .collect()
}

fn data(len: usize, seed: f64) -> Vec<f64> {
    (0..len)
        .map(|k| ((k as f64 * 0.37 + seed).sin() * 2.0) + 0.1 * k as f64 / len as f64)
        .collect()
}

fn tensor(shape: &[usize], values: Vec<f64>) -> Tensor {
    Tensor::from_vec_col_major(shape.to_vec(), values).unwrap()
}

fn read(t: &Tensor) -> TensorRead<'_> {
    TensorRead::from_tensor(t)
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

fn forward(
    engine: &mut CpuEngine,
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    axis: usize,
    eps: f64,
    center: bool,
) -> NormRowForward {
    engine
        .norm_row_read(
            read(x),
            w.map(read),
            b.map(read),
            NormRowParams {
                axis,
                eps,
                center,
                emit_stats: true,
            },
        )
        .unwrap()
        .expect("NormRow accepts real floats")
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
fn norm_row_forward_matches_the_reference_on_every_axis_and_affine_combination() {
    let mut engine = cpu_engine(2).unwrap();
    for &(shape, axis) in SHAPES {
        let len: usize = shape.iter().product();
        let n = shape[axis];
        let x = tensor(shape, data(len, 0.3));
        let w = tensor(&[n], data(n, 1.7));
        let b = tensor(&[n], data(n, -0.4));
        for center in [true, false] {
            for (wo, bo) in [
                (None, None),
                (Some(&w), None),
                (None, Some(&b)),
                (Some(&w), Some(&b)),
            ] {
                let out = forward(&mut engine, &x, wo, bo, axis, 1e-5, center);
                let (y, mean, inv) = ref_forward(
                    shape,
                    axis,
                    x.as_slice::<f64>().unwrap(),
                    wo.map(|t| t.as_slice::<f64>().unwrap()),
                    bo.map(|t| t.as_slice::<f64>().unwrap()),
                    1e-5,
                    center,
                );
                let what = format!("{shape:?} axis {axis} center {center}");
                assert_eq!(out.output.shape(), shape);
                assert_close(out.output.as_slice::<f64>().unwrap(), &y, 1e-12, &what);
                let inv_t = out.inv.as_ref().unwrap();
                let mut stats_shape = shape.to_vec();
                stats_shape.remove(axis);
                assert_eq!(inv_t.shape(), stats_shape.as_slice());
                assert_close(inv_t.as_slice::<f64>().unwrap(), &inv, 1e-12, &what);
                assert_eq!(out.mean.is_some(), center);
                if let Some(m) = &out.mean {
                    assert_close(m.as_slice::<f64>().unwrap(), &mean, 1e-12, &what);
                }
            }
        }
    }
}

#[test]
fn norm_row_forward_f32_matches_the_f64_reference() {
    let mut engine = cpu_engine(1).unwrap();
    for &(shape, axis) in SHAPES {
        let len: usize = shape.iter().product();
        let x64 = data(len, 0.9);
        let x = Tensor::from_vec_col_major(
            shape.to_vec(),
            x64.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        )
        .unwrap();
        let rounded: Vec<f64> = x64.iter().map(|&v| f64::from(v as f32)).collect();
        for center in [true, false] {
            let out = forward(&mut engine, &x, None, None, axis, 1e-5, center);
            let (y, _, _) = ref_forward(shape, axis, &rounded, None, None, 1e-5, center);
            let got: Vec<f64> = out
                .output
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            assert_close(&got, &y, 1e-5, "f32 forward");
        }
    }
}

#[test]
fn norm_row_vjp_rejects_same_count_wrong_statistic_shape() {
    let mut cpu = CpuEngine::serial();
    let x = tensor(&[2, 3], vec![1., 2., 3., 4., 5., 6.]);
    let dy = tensor(&[2, 3], vec![1.; 6]);
    let inv = tensor(&[1, 3], vec![1.; 3]);
    let stats = || NormRowStats {
        mean: None,
        inv: read(&inv),
    };
    let fused = cpu
        .norm_row_vjp_input_read(read(&x), stats(), None, read(&dy), 0)
        .unwrap_err();
    // A borrowed CPU lane declines the fused hook, forcing runtime validation.
    let fallback = cpu
        .with_lanes(&[1], &mut [crate::BufferPool::new()], |_, lane| {
            assert!(lane
                .norm_row_vjp_input_read(read(&x), stats(), None, read(&dy), 0)
                .unwrap()
                .is_none());
            tenferro_runtime::composite::norm_row_vjp_input_read(
                lane,
                read(&x),
                stats(),
                None,
                read(&dy),
                0,
            )
            .unwrap_err()
        })
        .unwrap();
    let expected =
        tenferro_tensor::Error::shape_mismatch("norm_row_vjp_input", vec![3], vec![1, 3]);
    for err in [&fused, &fallback[0]] {
        assert_eq!(err.kind(), expected.kind());
        assert_eq!(err.to_string(), expected.to_string());
    }
}

#[test]
fn norm_row_vjps_match_central_differences() {
    let mut engine = cpu_engine(2).unwrap();
    for &(shape, axis) in SHAPES {
        let len: usize = shape.iter().product();
        let n = shape[axis];
        let xv = data(len, 0.5);
        let wv = data(n, 2.1);
        let bv = data(n, 0.8);
        let dyv = data(len, -1.3);
        let (x, w, b, dy) = (
            tensor(shape, xv.clone()),
            tensor(&[n], wv.clone()),
            tensor(&[n], bv.clone()),
            tensor(shape, dyv.clone()),
        );
        for center in [true, false] {
            let eps = 1e-3;
            let out = forward(&mut engine, &x, Some(&w), Some(&b), axis, eps, center);
            let stats = || NormRowStats {
                mean: out.mean.as_ref().map(read),
                inv: read(out.inv.as_ref().unwrap()),
            };
            let dx = engine
                .norm_row_vjp_input_read(read(&x), stats(), Some(read(&w)), read(&dy), axis)
                .unwrap()
                .unwrap();
            let want_dx = numeric_grad(&xv, &dyv, |v| {
                ref_forward(shape, axis, v, Some(&wv), Some(&bv), eps, center).0
            });
            let what = format!("{shape:?} axis {axis} center {center}");
            assert_close(
                dx.as_slice::<f64>().unwrap(),
                &want_dx,
                1e-6,
                &format!("dx {what}"),
            );

            let NormRowParamGrads { dweight, dbias } = engine
                .norm_row_vjp_params_read(read(&x), stats(), read(&dy), axis, true, true)
                .unwrap()
                .unwrap();
            let want_dw = numeric_grad(&wv, &dyv, |v| {
                ref_forward(shape, axis, &xv, Some(v), Some(&bv), eps, center).0
            });
            let want_db = numeric_grad(&bv, &dyv, |v| {
                ref_forward(shape, axis, &xv, Some(&wv), Some(v), eps, center).0
            });
            assert_close(
                dweight.unwrap().as_slice::<f64>().unwrap(),
                &want_dw,
                1e-6,
                &format!("dweight {what}"),
            );
            assert_close(
                dbias.unwrap().as_slice::<f64>().unwrap(),
                &want_db,
                1e-6,
                &format!("dbias {what}"),
            );

            // Without weight, `g = dy`.
            let dx_plain = engine
                .norm_row_vjp_input_read(read(&x), stats(), None, read(&dy), axis)
                .unwrap()
                .unwrap();
            let want_plain = numeric_grad(&xv, &dyv, |v| {
                ref_forward(shape, axis, v, None, None, eps, center).0
            });
            assert_close(
                dx_plain.as_slice::<f64>().unwrap(),
                &want_plain,
                1e-6,
                &format!("dx (no weight) {what}"),
            );
        }
    }
}

#[test]
fn norm_row_is_bitwise_invariant_across_thread_counts() {
    let mut serial = cpu_engine(1).unwrap();
    let mut pooled = cpu_engine(4).unwrap();
    let bits = |tensor: &Tensor| {
        tensor
            .as_slice::<f64>()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    for (shape, axis) in [
        (vec![4096, 64], 0),
        (vec![256, 300], 1),
        (vec![32, 64, 40], 1),
        // Long contiguous rows: cut across tasks, whole per task, and with a short last chunk.
        (vec![262_144, 1], 0),
        (vec![40_001, 5], 0),
        (vec![5_000, 40], 0),
        // Strided axes in fixed chunks: cut across tasks, and whole slabs per task.
        (vec![1_000, 300], 1),
        (vec![100, 2_000, 24], 1),
        // Parameter cells: one long `inner` cut into pieces, and a long strided axis.
        (vec![70_000, 3], 1),
        (vec![3, 9_000, 7], 1),
    ] {
        let len: usize = shape.iter().product();
        let n = shape[axis];
        let x = tensor(&shape, data(len, 0.2));
        let dy = tensor(&shape, data(len, 1.1));
        let w = tensor(&[n], data(n, 0.6));
        for center in [true, false] {
            let a = forward(&mut serial, &x, Some(&w), None, axis, 1e-5, center);
            let b = forward(&mut pooled, &x, Some(&w), None, axis, 1e-5, center);
            assert_eq!(bits(&a.output), bits(&b.output));
            let stats =
                |f: &NormRowForward| (f.mean.as_ref().map(bits), bits(f.inv.as_ref().unwrap()));
            assert_eq!(stats(&a), stats(&b));
            fn reads(f: &NormRowForward) -> NormRowStats<'_> {
                NormRowStats {
                    mean: f.mean.as_ref().map(read),
                    inv: read(f.inv.as_ref().unwrap()),
                }
            }
            let dx_a = serial
                .norm_row_vjp_input_read(read(&x), reads(&a), Some(read(&w)), read(&dy), axis)
                .unwrap()
                .unwrap();
            let dx_b = pooled
                .norm_row_vjp_input_read(read(&x), reads(&b), Some(read(&w)), read(&dy), axis)
                .unwrap()
                .unwrap();
            assert_eq!(bits(&dx_a), bits(&dx_b));
            let pa = serial
                .norm_row_vjp_params_read(read(&x), reads(&a), read(&dy), axis, true, true)
                .unwrap()
                .unwrap();
            let pb = pooled
                .norm_row_vjp_params_read(read(&x), reads(&b), read(&dy), axis, true, true)
                .unwrap()
                .unwrap();
            for (ga, gb) in [(pa.dweight, pb.dweight), (pa.dbias, pb.dbias)] {
                assert_eq!(bits(&ga.unwrap()), bits(&gb.unwrap()));
            }
        }
    }
}

/// Long rows and split parameter cells against the closed-form scalar gradients.
#[test]
fn norm_row_long_axes_match_the_reference_forward_and_backward() {
    let mut engine = cpu_engine(4).unwrap();
    for (shape, axis) in [
        (vec![40_001, 3], 0),
        (vec![5_000, 40], 0),
        (vec![40_000, 5], 1),
        (vec![2, 9_000, 6], 1),
        (vec![700, 11, 30], 1),
        (vec![1_000, 300], 1),
    ] {
        let len: usize = shape.iter().product();
        let n = shape[axis];
        let inner: usize = shape[..axis].iter().product();
        let (xv, dyv, wv) = (data(len, 0.2), data(len, 1.1), data(n, 0.6));
        let (x, dy) = (tensor(&shape, xv.clone()), tensor(&shape, dyv.clone()));
        let w = tensor(&[n], wv.clone());
        for center in [true, false] {
            let what = format!("{shape:?} axis {axis} center {center}");
            let out = forward(&mut engine, &x, Some(&w), None, axis, 1e-5, center);
            let (y, means, invs) = ref_forward(&shape, axis, &xv, Some(&wv), None, 1e-5, center);
            assert_close(out.output.as_slice::<f64>().unwrap(), &y, 1e-11, &what);
            assert_close(
                out.inv.as_ref().unwrap().as_slice::<f64>().unwrap(),
                &invs,
                1e-11,
                &what,
            );

            let rows = means.len();
            let row = |k: usize| k % inner + inner * (k / (inner * n));
            let entry = |k: usize| k / inner % n;
            let xhat = |k: usize| (xv[k] - means[row(k)]) * invs[row(k)];
            let (mut s1, mut s2, mut s3) = (vec![0.0; rows], vec![0.0; rows], vec![0.0; rows]);
            let (mut dw, mut db) = (vec![0.0; n], vec![0.0; n]);
            for k in 0..len {
                let g = dyv[k] * wv[entry(k)];
                let h = xhat(k);
                s1[row(k)] += g / n as f64;
                s2[row(k)] += g * h / n as f64;
                s3[row(k)] += h / n as f64;
                dw[entry(k)] += dyv[k] * h;
                db[entry(k)] += dyv[k];
            }
            let dx: Vec<f64> = (0..len)
                .map(|k| {
                    let r = row(k);
                    let corrected = dyv[k] * wv[entry(k)] - xhat(k) * s2[r];
                    let shift = if center { s1[r] - s3[r] * s2[r] } else { 0.0 };
                    invs[r] * (corrected - shift)
                })
                .collect();
            let stats = || NormRowStats {
                mean: out.mean.as_ref().map(read),
                inv: read(out.inv.as_ref().unwrap()),
            };
            let got = engine
                .norm_row_vjp_input_read(read(&x), stats(), Some(read(&w)), read(&dy), axis)
                .unwrap()
                .unwrap();
            assert_close(got.as_slice::<f64>().unwrap(), &dx, 1e-11, &what);
            for want in [(true, true), (true, false), (false, true)] {
                let grads = engine
                    .norm_row_vjp_params_read(read(&x), stats(), read(&dy), axis, want.0, want.1)
                    .unwrap()
                    .unwrap();
                for (got, wanted, reference) in
                    [(grads.dweight, want.0, &dw), (grads.dbias, want.1, &db)]
                {
                    assert_eq!(got.is_some(), wanted);
                    if let Some(got) = got {
                        assert_close(got.as_slice::<f64>().unwrap(), reference, 1e-9, &what);
                    }
                }
            }
        }
    }
}

/// `emit_stats` only adds outputs; it changes no bit of `y`.
#[test]
fn norm_row_output_does_not_depend_on_emitting_statistics() {
    let mut engine = cpu_engine(4).unwrap();
    for (shape, axis) in [(vec![40_001, 3], 0), (vec![64, 9], 0), (vec![64, 90], 1)] {
        let x = tensor(&shape, data(shape.iter().product(), 0.4));
        for center in [true, false] {
            let with = forward(&mut engine, &x, None, None, axis, 1e-5, center);
            let params = NormRowParams {
                axis,
                eps: 1e-5,
                center,
                emit_stats: false,
            };
            let without = engine
                .norm_row_read(read(&x), None, None, params)
                .unwrap()
                .unwrap();
            assert!(without.mean.is_none() && without.inv.is_none());
            assert_eq!(
                with.output.as_slice::<f64>().unwrap(),
                without.output.as_slice::<f64>().unwrap()
            );
        }
    }
}

#[test]
fn norm_row_reads_non_contiguous_views() {
    let mut engine = cpu_engine(2).unwrap();
    let base = tensor(&[4, 6], data(24, 0.7));
    let TensorView::F64(typed) = read(&base).tensor_view().unwrap() else {
        panic!("expected f64 view");
    };
    let view = TensorRead::from_view(TensorView::F64(typed.transpose_view([1, 0]).unwrap()));
    assert!(
        view.as_slice::<f64>().is_err(),
        "transposed view is not compact"
    );
    let compact = engine.transpose_read(read(&base), &[1, 0]).unwrap();
    for axis in [0, 1] {
        for center in [true, false] {
            let params = NormRowParams {
                axis,
                eps: 1e-5,
                center,
                emit_stats: false,
            };
            let got = engine
                .norm_row_read(view.clone(), None, None, params)
                .unwrap()
                .unwrap();
            let want = engine
                .norm_row_read(read(&compact), None, None, params)
                .unwrap()
                .unwrap();
            assert_eq!(
                got.output.as_slice::<f64>().unwrap(),
                want.output.as_slice::<f64>().unwrap()
            );
            assert!(got.mean.is_none() && got.inv.is_none());
        }
    }
}

#[test]
fn norm_row_declines_what_the_composite_must_reject_and_handles_empty_axes() {
    let mut engine = cpu_engine(1).unwrap();
    let params = |axis, eps| NormRowParams {
        axis,
        eps,
        center: true,
        emit_stats: true,
    };
    let x = tensor(&[3, 2], data(6, 0.0));
    let ints = Tensor::from_vec_col_major(vec![2], vec![1_i64, 2]).unwrap();
    let short = tensor(&[2], vec![1.0, 2.0]);
    let declined = [
        engine.norm_row_read(read(&ints), None, None, params(0, 0.0)),
        engine.norm_row_read(read(&x), None, None, params(2, 0.0)),
        engine.norm_row_read(read(&x), None, None, params(0, -1.0)),
        engine.norm_row_read(read(&x), None, None, params(0, f64::NAN)),
        engine.norm_row_read(read(&x), Some(read(&short)), None, params(0, 0.0)),
        engine.norm_row_read(read(&x), None, Some(read(&ints)), params(1, 0.0)),
    ];
    for result in declined {
        assert!(result.unwrap().is_none());
    }

    let before = crate::cpu_norm_row_kernel_count();
    let empty = tensor(&[0, 3], Vec::new());
    let out = engine
        .norm_row_read(read(&empty), None, None, params(0, 1e-5))
        .unwrap()
        .unwrap();
    assert_eq!(out.output.shape(), &[0, 3]);
    assert_eq!(out.mean.unwrap().as_slice::<f64>().unwrap(), &[0.0; 3]);
    assert_eq!(out.inv.unwrap().shape(), &[3]);
    assert_eq!(crate::cpu_norm_row_kernel_count(), before + 1);

    // VJP validation errors.
    let inv = tensor(&[2], vec![1.0, 1.0]);
    let stats = || NormRowStats {
        mean: None,
        inv: read(&inv),
    };
    let dy = tensor(&[3, 2], data(6, 0.4));
    assert!(engine
        .norm_row_vjp_input_read(read(&x), stats(), None, read(&dy), 3)
        .is_err());
    assert!(engine
        .norm_row_vjp_input_read(read(&x), stats(), None, read(&short), 0)
        .is_err());
    assert!(engine
        .norm_row_vjp_input_read(read(&x), stats(), Some(read(&x)), read(&dy), 0)
        .is_err());
    // `inv` must have one entry per row: 2 rows for axis 0, 3 for axis 1.
    assert!(engine
        .norm_row_vjp_params_read(read(&x), stats(), read(&dy), 1, true, false)
        .is_err());
    let grads = engine
        .norm_row_vjp_params_read(read(&x), stats(), read(&dy), 0, false, true)
        .unwrap()
        .unwrap();
    assert!(grads.dweight.is_none());
    assert_eq!(grads.dbias.unwrap().shape(), &[3]);
    assert!(engine
        .norm_row_vjp_input_read(read(&ints), stats(), None, read(&ints), 0)
        .unwrap()
        .is_none());
}
