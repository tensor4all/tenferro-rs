mod common;

use common::{logical, padded};
use tenferro_core::{
    engine::{EngineTarget, Placement},
    layout::Layout,
    op::{
        apply, run_into, run_into_with_modes, Dim, Dims, Error, Input, Meta, Metas, Op, Shapes,
        Support,
    },
    storage::Domain,
    target::{Coeff, TargetMeta, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_cpu::{
    one_route::{engine as pool_engine, serial},
    threadteam::Pool,
};
use tenferro_route_ops::{Map, NegSoftmaxTanh, Softmax, UnaryOp};

fn engine() -> tenferro_core::engine::Engine {
    serial()
}

fn threaded_engine(threads: usize) -> tenferro_core::engine::Engine {
    if threads <= 1 {
        return serial();
    }
    let pool = Pool::builder().threads(threads).build().expect("pool");
    pool_engine(pool)
}

/// Composite reference on the new route: `neg(softmax(tanh(x), axis))`.
fn composite_ref(e: &mut tenferro_core::engine::Engine, x: &Tensor, axis: usize) -> Tensor {
    let t = apply(&Map::unary(UnaryOp::Tanh), e, [x]).expect("tanh");
    let s = apply(&Softmax::plain(axis), e, [&t]).expect("softmax");
    apply(&Map::unary(UnaryOp::Neg), e, [&s]).expect("neg")
}

/// Scalar f64 oracle for `y = -softmax(tanh(x), axis)` on arbitrary
/// column-major `[inner, axis_len, outer]` tensors.
fn scalar_oracle_nd(shape: &[usize], axis: usize, x: &[f64]) -> Vec<f64> {
    let inner: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let outer: usize = shape[axis + 1..].iter().product();
    let mut out = vec![0.0; x.len()];
    for o in 0..outer {
        for i in 0..inner {
            let idx = |j: usize| i + inner * (j + axis_len * o);
            let mut max = f64::NEG_INFINITY;
            for j in 0..axis_len {
                let t = x[idx(j)].tanh();
                max = if max.is_nan() || t.is_nan() {
                    f64::NAN
                } else if max >= t {
                    max
                } else {
                    t
                };
            }
            let safe_max = if max.is_nan() { max } else { max.max(f64::MIN) };
            let mut sum = 0.0;
            for j in 0..axis_len {
                let t = x[idx(j)].tanh();
                sum += (t - safe_max).exp();
            }
            let safe_sum = if sum.is_nan() {
                sum
            } else {
                sum.max(f64::MIN_POSITIVE)
            };
            for j in 0..axis_len {
                let t = x[idx(j)].tanh();
                out[idx(j)] = -((t - safe_max).exp() / safe_sum);
            }
        }
    }
    out
}

#[test]
fn neg_softmax_tanh_exact_special_values() {
    let mut e = engine();

    // Constant zero row -> tanh(0) = 0 -> -softmax([0, 0]) = [-0.5, -0.5] (f64 and f32).
    let zeros64 = Tensor::new([2], &[0.0_f64, 0.0]).unwrap().into_dyn();
    let y64 = apply(&NegSoftmaxTanh::new(0), &mut e, [&zeros64]).unwrap();
    assert_eq!(logical::<f64>(&y64), [-0.5, -0.5]);

    let zeros32 = Tensor::new([2], &[0.0_f32, 0.0]).unwrap().into_dyn();
    let y32 = apply(&NegSoftmaxTanh::new(0), &mut e, [&zeros32]).unwrap();
    assert_eq!(logical::<f32>(&y32), [-0.5, -0.5]);

    // Single-element axis -> always -1.0 for finite or infinite inputs (f64 and f32).
    let single64 = Tensor::new([1, 3], &[0.0_f64, 500.0, f64::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let ys64 = apply(&NegSoftmaxTanh::new(0), &mut e, [&single64]).unwrap();
    assert_eq!(logical::<f64>(&ys64), [-1.0, -1.0, -1.0]);

    let single32 = Tensor::new([1, 3], &[0.0_f32, 500.0, f32::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let ys32 = apply(&NegSoftmaxTanh::new(0), &mut e, [&single32]).unwrap();
    assert_eq!(logical::<f32>(&ys32), [-1.0, -1.0, -1.0]);

    // +/-inf map through tanh to +/-1.0 (finite, no NaN) for f64 and f32.
    let infs64 = Tensor::new([2], &[f64::INFINITY, f64::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let y_inf64 = apply(&NegSoftmaxTanh::new(0), &mut e, [&infs64]).unwrap();
    let want_inf64 = composite_ref(&mut e, &infs64, 0);
    for (g, w) in logical::<f64>(&y_inf64)
        .iter()
        .zip(logical::<f64>(&want_inf64))
    {
        assert!((g - w).abs() < 1e-15, "f64 infs: {g} vs {w}");
    }

    let infs32 = Tensor::new([2], &[f32::INFINITY, f32::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let y_inf32 = apply(&NegSoftmaxTanh::new(0), &mut e, [&infs32]).unwrap();
    let want_inf32 = composite_ref(&mut e, &infs32, 0);
    for (g, w) in logical::<f32>(&y_inf32)
        .iter()
        .zip(logical::<f32>(&want_inf32))
    {
        assert!((g - w).abs() < 1e-6, "f32 infs: {g} vs {w}");
    }

    // Participating NaN at index 0 poisons only its own row (contiguous and tiled, f64 and f32).
    let vals64 = [f64::NAN, 1.0, -2.0, 0.5, -0.5, 2.0];
    let x64 = Tensor::new([3, 2], &vals64).unwrap().into_dyn();
    let out0 = apply(&NegSoftmaxTanh::new(0), &mut e, [&x64]).unwrap();
    let got0 = logical::<f64>(&out0);
    assert!(got0[..3].iter().all(|v| v.is_nan()));
    let sum0: f64 = got0[3..].iter().sum();
    assert!((sum0 + 1.0).abs() < 1e-14);

    let out1 = apply(&NegSoftmaxTanh::new(1), &mut e, [&x64]).unwrap();
    let got1 = logical::<f64>(&out1);
    assert!(got1[0].is_nan() && got1[3].is_nan());
    assert!(!got1[1].is_nan() && !got1[4].is_nan());
    assert!((got1[1] + got1[4] + 1.0).abs() < 1e-14);
    assert!((got1[2] + got1[5] + 1.0).abs() < 1e-14);

    let vals32 = [f32::NAN, 1.0, -2.0, 0.5, -0.5, 2.0];
    let x32 = Tensor::new([3, 2], &vals32).unwrap().into_dyn();
    let out0_32 = apply(&NegSoftmaxTanh::new(0), &mut e, [&x32]).unwrap();
    let got0_32 = logical::<f32>(&out0_32);
    assert!(got0_32[..3].iter().all(|v| v.is_nan()));
    let sum0_32: f32 = got0_32[3..].iter().sum();
    assert!((sum0_32 + 1.0).abs() < 1e-6);

    let out1_32 = apply(&NegSoftmaxTanh::new(1), &mut e, [&x32]).unwrap();
    let got1_32 = logical::<f32>(&out1_32);
    assert!(got1_32[0].is_nan() && got1_32[3].is_nan());
    assert!(!got1_32[1].is_nan() && !got1_32[4].is_nan());
    assert!((got1_32[1] + got1_32[4] + 1.0).abs() < 1e-6);
    assert!((got1_32[2] + got1_32[5] + 1.0).abs() < 1e-6);
}

#[test]
fn neg_softmax_tanh_nan_at_nonzero_index_poisons_whole_row_contiguous_and_tiled() {
    for threads in [1usize, 4] {
        let mut e = threaded_engine(threads);

        // 1D contiguous short with NaN at non-zero index: [1.0, NaN, 2.0].
        let v64 = Tensor::new([3], &[1.0_f64, f64::NAN, 2.0])
            .unwrap()
            .into_dyn();
        let y64 = apply(&NegSoftmaxTanh::new(0), &mut e, [&v64]).unwrap();
        assert!(
            logical::<f64>(&y64).iter().all(|v| v.is_nan()),
            "f64 contiguous short [1.0, NaN, 2.0] (threads={threads})"
        );

        let v32 = Tensor::new([3], &[1.0_f32, f32::NAN, 2.0])
            .unwrap()
            .into_dyn();
        let y32 = apply(&NegSoftmaxTanh::new(0), &mut e, [&v32]).unwrap();
        assert!(
            logical::<f32>(&y32).iter().all(|v| v.is_nan()),
            "f32 contiguous short [1.0, NaN, 2.0] (threads={threads})"
        );

        // 2D contiguous short and tiled with NaN at non-zero index (row 0 index 1; col 1 index 2).
        // Shape [3, 4] column-major: index i + 3 * j. Put NaN at (i=1, j=2) -> flat 7.
        let mut m64 = vec![0.25_f64; 12];
        for (k, slot) in m64.iter_mut().enumerate() {
            *slot = (k as f64) * 0.2 - 1.0;
        }
        m64[1 + 3 * 2] = f64::NAN;
        let tm64 = Tensor::new([3, 4], &m64).unwrap().into_dyn();

        // axis=0 (contiguous): column j=2 (flat 6..9) is all NaN; other columns clean.
        let g0 = logical::<f64>(&apply(&NegSoftmaxTanh::new(0), &mut e, [&tm64]).unwrap());
        for j in 0..4 {
            let col = &g0[j * 3..(j + 1) * 3];
            if j == 2 {
                assert!(col.iter().all(|v| v.is_nan()), "col 2 must be all NaN");
            } else {
                assert!(col.iter().all(|v| v.is_finite()));
                assert!((col.iter().sum::<f64>() + 1.0).abs() < 1e-14);
            }
        }

        // axis=1 (tiled): row i=1 (flat 1, 4, 7, 10) is all NaN; other rows clean.
        let g1 = logical::<f64>(&apply(&NegSoftmaxTanh::new(1), &mut e, [&tm64]).unwrap());
        for i in 0..3 {
            let row: Vec<f64> = (0..4).map(|j| g1[i + 3 * j]).collect();
            if i == 1 {
                assert!(row.iter().all(|v| v.is_nan()), "row 1 must be all NaN");
            } else {
                assert!(row.iter().all(|v| v.is_finite()));
                assert!((row.iter().sum::<f64>() + 1.0).abs() < 1e-14);
            }
        }

        // Same 2D check in f32.
        let m32: Vec<f32> = m64.iter().map(|&v| v as f32).collect();
        let tm32 = Tensor::new([3, 4], &m32).unwrap().into_dyn();
        let g0_32 = logical::<f32>(&apply(&NegSoftmaxTanh::new(0), &mut e, [&tm32]).unwrap());
        assert!(g0_32[6..9].iter().all(|v| v.is_nan()));
        assert!(g0_32[0..6].iter().all(|v| v.is_finite()));
        assert!(g0_32[9..12].iter().all(|v| v.is_finite()));
        let g1_32 = logical::<f32>(&apply(&NegSoftmaxTanh::new(1), &mut e, [&tm32]).unwrap());
        for j in 0..4 {
            assert!(g1_32[1 + 3 * j].is_nan());
            assert!(g1_32[3 * j].is_finite());
            assert!(g1_32[2 + 3 * j].is_finite());
        }

        // Contiguous long row ([20_005, 2], axis=0): NaN in second chunk of row 0 (j=17_000).
        let n = 20_005usize;
        let mut long64: Vec<f64> = (0..2 * n).map(|i| ((i % 19) as f64 - 9.0) * 0.1).collect();
        long64[17_000] = f64::NAN;
        let tlong64 = Tensor::from_host_buffer(Layout::compact(&[n, 2]).unwrap(), long64.into())
            .ok()
            .unwrap()
            .into_dyn();
        let gl64 = logical::<f64>(&apply(&NegSoftmaxTanh::new(0), &mut e, [&tlong64]).unwrap());
        assert!(
            gl64[..n].iter().all(|v| v.is_nan()),
            "f64 long row 0 with NaN at 17_000 must be all NaN (threads={threads})"
        );
        assert!(gl64[n..].iter().all(|v| v.is_finite()));
        assert!((gl64[n..].iter().sum::<f64>() + 1.0).abs() < 1e-12);

        let mut long32: Vec<f32> = (0..2 * n).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        long32[17_000] = f32::NAN;
        let tlong32 = Tensor::from_host_buffer(Layout::compact(&[n, 2]).unwrap(), long32.into())
            .ok()
            .unwrap()
            .into_dyn();
        let gl32 = logical::<f32>(&apply(&NegSoftmaxTanh::new(0), &mut e, [&tlong32]).unwrap());
        assert!(
            gl32[..n].iter().all(|v| v.is_nan()),
            "f32 long row 0 with NaN at 17_000 must be all NaN (threads={threads})"
        );
        assert!(gl32[n..].iter().all(|v| v.is_finite()));

        // Tiled long row ([5, 5_003], axis=1): NaN at (i=2, j=3_000).
        let t_n = 5_003usize;
        let mut tlong_data: Vec<f64> = (0..5 * t_n)
            .map(|i| ((i % 23) as f64 - 11.0) * 0.08)
            .collect();
        tlong_data[2 + 5 * 3_000] = f64::NAN;
        let ttlong =
            Tensor::from_host_buffer(Layout::compact(&[5, t_n]).unwrap(), tlong_data.into())
                .ok()
                .unwrap()
                .into_dyn();
        let gtl = logical::<f64>(&apply(&NegSoftmaxTanh::new(1), &mut e, [&ttlong]).unwrap());
        for i in 0..5 {
            let mut sum = 0.0_f64;
            for j in 0..t_n {
                let v = gtl[i + 5 * j];
                if i == 2 {
                    assert!(v.is_nan(), "tiled long row 2 at j={j} must be NaN");
                } else {
                    assert!(v.is_finite(), "tiled long row {i} at j={j} must be finite");
                    sum += v;
                }
            }
            if i != 2 {
                assert!((sum + 1.0).abs() < 1e-12);
            }
        }

        // Tiled long row in f32 ([33, 9_003], axis=1): exceeds SHORT_ROW_BYTES
        // (9_003 * 4 > 32 KiB) and splits across multiple tiled column blocks at 4T.
        // Put NaN at non-zero row and non-zero axis index (i=17, j=6_000).
        let t_rows32 = 33usize;
        let t_n32 = 9_003usize;
        let mut tlong_data32: Vec<f32> = (0..t_rows32 * t_n32)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
            .collect();
        tlong_data32[17 + t_rows32 * 6_000] = f32::NAN;
        let ttlong32 = Tensor::from_host_buffer(
            Layout::compact(&[t_rows32, t_n32]).unwrap(),
            tlong_data32.into(),
        )
        .ok()
        .unwrap()
        .into_dyn();
        let gtl32 = logical::<f32>(&apply(&NegSoftmaxTanh::new(1), &mut e, [&ttlong32]).unwrap());
        for i in 0..t_rows32 {
            let mut sum = 0.0_f64;
            for j in 0..t_n32 {
                let v = gtl32[i + t_rows32 * j];
                if i == 17 {
                    assert!(
                        v.is_nan(),
                        "f32 tiled long row 17 at j={j} must be NaN (threads={threads})"
                    );
                } else {
                    assert!(
                        v.is_finite(),
                        "f32 tiled long row {i} at j={j} must be finite (threads={threads})"
                    );
                    sum += f64::from(v);
                }
            }
            if i != 17 {
                assert!(
                    (sum + 1.0).abs() < 1e-5,
                    "f32 tiled long row {i} sum={sum} (threads={threads})"
                );
            }
        }
    }
}

#[test]
fn neg_softmax_tanh_odd_shapes_any_axis_f32_and_f64_match_composite_and_oracle() {
    let mut e = engine();
    let shapes: &[&[usize]] = &[
        &[1],
        &[3],
        &[7],
        &[13, 17],
        &[5, 7, 3],
        &[2, 3, 5, 7],
        &[33, 19],
    ];
    for &shape in shapes {
        let n: usize = shape.iter().product();
        let x_f64: Vec<f64> = (0..n)
            .map(|i| ((i as f64 * 0.37).sin() * 2.5) + ((i % 7) as f64 - 3.0) * 0.4)
            .collect();
        let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
        let xt64 = Tensor::from_host_buffer(Layout::compact(shape).unwrap(), x_f64.clone().into())
            .ok()
            .unwrap()
            .into_dyn();
        let xt32 = Tensor::from_host_buffer(Layout::compact(shape).unwrap(), x_f32.clone().into())
            .ok()
            .unwrap()
            .into_dyn();

        for axis in 0..shape.len() {
            let op = NegSoftmaxTanh::new(axis);

            let got64 = apply(&op, &mut e, [&xt64]).unwrap();
            let comp64 = composite_ref(&mut e, &xt64, axis);
            let oracle64 = scalar_oracle_nd(shape, axis, &x_f64);
            let g64 = logical::<f64>(&got64);
            let c64 = logical::<f64>(&comp64);
            // Contiguous short and tiled paths use the same tanh, exp, and
            // f64 sum as the composite chain, so results match closely (and
            // bitwise on contiguous short rows).
            for (idx, ((&g, &c), &o)) in g64.iter().zip(&c64).zip(&oracle64).enumerate() {
                assert!(
                    (g - c).abs() <= 1e-15,
                    "f64 composite mismatch shape={shape:?} axis={axis} idx={idx}: {g} vs {c}"
                );
                assert!(
                    (g - o).abs() <= 1e-14,
                    "f64 oracle mismatch shape={shape:?} axis={axis} idx={idx}: {g} vs {o}"
                );
            }

            let got32 = apply(&op, &mut e, [&xt32]).unwrap();
            let comp32 = composite_ref(&mut e, &xt32, axis);
            let g32 = logical::<f32>(&got32);
            let c32 = logical::<f32>(&comp32);
            for (idx, ((&g, &c), &o)) in g32.iter().zip(&c32).zip(&oracle64).enumerate() {
                assert!(
                    (g - c).abs() <= 1e-6,
                    "f32 composite mismatch shape={shape:?} axis={axis} idx={idx}: {g} vs {c}"
                );
                assert!(
                    (f64::from(g) - o).abs() <= 2e-6,
                    "f32 oracle mismatch shape={shape:?} axis={axis} idx={idx}: {g} vs {o}"
                );
            }
        }
    }
}

#[test]
fn neg_softmax_tanh_long_rows_contiguous_and_tiled_match_composite() {
    let mut e = engine();

    // Contiguous long rows exceeding SHORT_ROW_BYTES (32 KiB) and
    // LONG_ROW_CHUNK_ELEMS (16_384):
    // - [5_003] f64 (40 KiB, 1 long chunk)
    // - [20_005] f64 (160 KiB, 2 chunks, single long row)
    // - [20_005, 3] f64 (multiple long rows)
    // - [35_003] f32 (140 KiB, 3 chunks, single long row)
    // Tiled long rows:
    // - [19, 20_003] f64 axis=1 (inner=19, axis_len=20_003 -> ~3.04 MiB > TILED_BLOCK_BYTES)
    // - [33, 5_003, 2] f32 axis=1
    let f64_cases: &[(&[usize], usize)] = &[
        (&[5_003], 0),
        (&[20_005], 0),
        (&[20_005, 3], 0),
        (&[19, 20_003], 1),
    ];
    for &(shape, axis) in f64_cases {
        let n: usize = shape.iter().product();
        let data: Vec<f64> = (0..n)
            .map(|i| ((i as f64 * 0.13).sin() * 2.0) - ((i % 11) as f64) * 0.15)
            .collect();
        let x = Tensor::from_host_buffer(Layout::compact(shape).unwrap(), data.into())
            .ok()
            .unwrap()
            .into_dyn();
        let got = apply(&NegSoftmaxTanh::new(axis), &mut e, [&x]).unwrap();
        let want = composite_ref(&mut e, &x, axis);
        let g = logical::<f64>(&got);
        let w = logical::<f64>(&want);
        for (idx, (&gv, &wv)) in g.iter().zip(&w).enumerate() {
            assert!(
                (gv - wv).abs() <= 1e-14,
                "long f64 shape={shape:?} axis={axis} idx={idx}: {gv} vs {wv}"
            );
        }
    }

    let f32_cases: &[(&[usize], usize)] = &[(&[35_003], 0), (&[33, 5_003, 2], 1)];
    for &(shape, axis) in f32_cases {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.17).cos() * 2.0) + ((i % 9) as f32 - 4.0) * 0.2)
            .collect();
        let x = Tensor::from_host_buffer(Layout::compact(shape).unwrap(), data.into())
            .ok()
            .unwrap()
            .into_dyn();
        let got = apply(&NegSoftmaxTanh::new(axis), &mut e, [&x]).unwrap();
        let want = composite_ref(&mut e, &x, axis);
        let g = logical::<f32>(&got);
        let w = logical::<f32>(&want);
        for (idx, (&gv, &wv)) in g.iter().zip(&w).enumerate() {
            assert!(
                (gv - wv).abs() <= 2e-6,
                "long f32 shape={shape:?} axis={axis} idx={idx}: {gv} vs {wv}"
            );
        }
    }
}

#[test]
fn neg_softmax_tanh_bitwise_equal_across_thread_counts() {
    let cases: &[(&[usize], usize)] = &[
        // Contiguous short rows (grouped)
        (&[127, 65], 0),
        // Contiguous single long row (ContiguousLongRows at 1T vs ContiguousLongChunks at >1T)
        (&[40_003], 0),
        // Contiguous few long rows (switches between ContiguousLongRows and ContiguousLongChunks)
        (&[20_005, 3], 0),
        // Tiled short/medium rows
        (&[129, 37, 5], 1),
        // Tiled long rows
        (&[67, 5_003], 1),
    ];

    let mut engines: Vec<(usize, tenferro_core::engine::Engine)> = [1, 2, 4, 8]
        .into_iter()
        .map(|t| (t, threaded_engine(t)))
        .collect();

    for &(shape, axis) in cases {
        let n: usize = shape.iter().product();
        let data64: Vec<f64> = (0..n)
            .map(|i| ((i as f64 * 0.29).sin() * 3.0) + ((i % 13) as f64 - 6.0) * 0.2)
            .collect();
        let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();
        let x64 = Tensor::from_host_buffer(Layout::compact(shape).unwrap(), data64.into())
            .ok()
            .unwrap()
            .into_dyn();
        let x32 = Tensor::from_host_buffer(Layout::compact(shape).unwrap(), data32.into())
            .ok()
            .unwrap()
            .into_dyn();
        let op = NegSoftmaxTanh::new(axis);

        let ref64_bits: Vec<u64> = logical::<f64>(&apply(&op, &mut engines[0].1, [&x64]).unwrap())
            .into_iter()
            .map(f64::to_bits)
            .collect();
        let ref32_bits: Vec<u32> = logical::<f32>(&apply(&op, &mut engines[0].1, [&x32]).unwrap())
            .into_iter()
            .map(f32::to_bits)
            .collect();

        for (threads, eng) in &mut engines[1..] {
            let got64_bits: Vec<u64> = logical::<f64>(&apply(&op, eng, [&x64]).unwrap())
                .into_iter()
                .map(f64::to_bits)
                .collect();
            assert_eq!(
                got64_bits, ref64_bits,
                "f64 bitwise mismatch at threads={threads} for shape={shape:?} axis={axis}"
            );

            let got32_bits: Vec<u32> = logical::<f32>(&apply(&op, eng, [&x32]).unwrap())
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(
                got32_bits, ref32_bits,
                "f32 bitwise mismatch at threads={threads} for shape={shape:?} axis={axis}"
            );
        }
    }
}

#[test]
fn neg_softmax_tanh_non_contiguous_inputs_and_staged_combine() {
    let mut e = engine();
    let values64 = [1.0_f64, -2.0, 3.0, 0.5, -1.0, 2.0];
    let values32: [f32; 6] = values64.map(|v| v as f32);

    // Padded, transposed, reversed, and broadcast inputs (f64 and f32).
    let compact64 = Tensor::new([2, 3], &values64).unwrap().into_dyn();
    let gap64 = padded(&values64, 99.0);
    let reversed64 = Tensor::from_host_buffer(
        Layout::new(&[2, 3], &[-1, -2], 5).unwrap(),
        values64.iter().rev().copied().collect::<Vec<_>>().into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let compact32 = Tensor::new([2, 3], &values32).unwrap().into_dyn();
    let gap32 = padded(&values32, 99.0);
    let reversed32 = Tensor::from_host_buffer(
        Layout::new(&[2, 3], &[-1, -2], 5).unwrap(),
        values32.iter().rev().copied().collect::<Vec<_>>().into(),
    )
    .ok()
    .unwrap()
    .into_dyn();

    for axis in [0, 1] {
        let op = NegSoftmaxTanh::new(axis);
        let want64 = logical::<f64>(&apply(&op, &mut e, [&compact64]).unwrap());
        assert_eq!(
            logical::<f64>(&apply(&op, &mut e, [&gap64]).unwrap()),
            want64
        );
        assert_eq!(
            logical::<f64>(&apply(&op, &mut e, [&reversed64]).unwrap()),
            want64
        );

        let want32 = logical::<f32>(&apply(&op, &mut e, [&compact32]).unwrap());
        assert_eq!(
            logical::<f32>(&apply(&op, &mut e, [&gap32]).unwrap()),
            want32
        );
        assert_eq!(
            logical::<f32>(&apply(&op, &mut e, [&reversed32]).unwrap()),
            want32
        );
    }

    // Transposed input (f64 and f32).
    let base64 = Tensor::new([3, 2], &[1.0_f64, 3.0, 5.0, 2.0, 4.0, 6.0])
        .unwrap()
        .into_dyn();
    let transposed64 = base64.t().into_dyn();
    let compact_t64 = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let base32 = Tensor::new([3, 2], &[1.0_f32, 3.0, 5.0, 2.0, 4.0, 6.0])
        .unwrap()
        .into_dyn();
    let transposed32 = base32.t().into_dyn();
    let compact_t32 = Tensor::new([2, 3], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    for axis in [0, 1] {
        let op = NegSoftmaxTanh::new(axis);
        assert_eq!(
            logical::<f64>(&apply(&op, &mut e, [&transposed64]).unwrap()),
            logical::<f64>(&apply(&op, &mut e, [&compact_t64]).unwrap())
        );
        assert_eq!(
            logical::<f32>(&apply(&op, &mut e, [&transposed32]).unwrap()),
            logical::<f32>(&apply(&op, &mut e, [&compact_t32]).unwrap())
        );
    }

    // Broadcast (stride-0) input along axis=0 and axis=1.
    let bcast_buf = vec![0.5_f64, -1.25];
    let bcast =
        Tensor::from_host_buffer(Layout::new(&[2, 3], &[1, 0], 0).unwrap(), bcast_buf.into())
            .ok()
            .unwrap()
            .into_dyn();
    let bcast_compact = Tensor::new([2, 3], &[0.5_f64, -1.25, 0.5, -1.25, 0.5, -1.25])
        .unwrap()
        .into_dyn();
    for axis in [0, 1] {
        let op = NegSoftmaxTanh::new(axis);
        assert_eq!(
            logical::<f64>(&apply(&op, &mut e, [&bcast]).unwrap()),
            logical::<f64>(&apply(&op, &mut e, [&bcast_compact]).unwrap())
        );
    }

    // Non-compact destination + Combine mode + error leaves destination untouched.
    let layout = Layout::new(&[6, 1], &[1, 42], 0).unwrap();
    let x = Tensor::from_host_buffer(layout, values64.to_vec().into())
        .ok()
        .unwrap()
        .into_dyn();
    let op = NegSoftmaxTanh::new(0);
    let expected = logical::<f64>(&apply(&op, &mut e, [&x]).unwrap());
    let dest_layout = Layout::new(&[6, 1], &[2, 42], 0).unwrap();
    let mut dest = Tensor::from_host_buffer(dest_layout, vec![10.0_f64; 12].into())
        .ok()
        .unwrap()
        .into_dyn();
    run_into(&op, &mut e, [&x], std::slice::from_mut(&mut dest)).unwrap();
    assert_eq!(logical::<f64>(&dest), expected);
    {
        let g = dest.map().unwrap();
        let raw = g.host::<f64>().unwrap().data();
        assert_eq!(raw.len(), 11);
        for idx in [1, 3, 5, 7, 9] {
            assert_eq!(raw[idx], 10.0, "padding slot {idx} was modified");
        }
    }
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
            &NegSoftmaxTanh::new(2),
            &mut e,
            [&x],
            std::slice::from_mut(&mut dest)
        ),
        Err(Error::Shape)
    ));
    assert_eq!(logical::<f64>(&dest), combined);
}

#[test]
fn neg_softmax_tanh_transposed_and_padded_destinations() {
    let mut e = engine();

    // 1. Transposed destination [4, 2] (strides [2, 1], buffer len 8 == logical len).
    let x_vals64 = [0.5_f64, -1.0, 2.0, 0.25, -0.75, 1.5, -2.0, 0.1];
    let x64 = Tensor::new([4, 2], &x_vals64).unwrap().into_dyn();
    let x_vals32: [f32; 8] = x_vals64.map(|v| v as f32);
    let x32 = Tensor::new([4, 2], &x_vals32).unwrap().into_dyn();

    for axis in [0, 1] {
        let op = NegSoftmaxTanh::new(axis);

        let want64 = logical::<f64>(&apply(&op, &mut e, [&x64]).unwrap());
        let mut dest_t64 = Tensor::new([2, 4], &[99.0_f64; 8]).unwrap().t().into_dyn();
        run_into(&op, &mut e, [&x64], std::slice::from_mut(&mut dest_t64)).unwrap();
        assert_eq!(logical::<f64>(&dest_t64), want64);
        // Verify physical slots hold the transposed order (i*2 + j), not compact order.
        let raw64: Vec<f64> = dest_t64
            .map()
            .unwrap()
            .host::<f64>()
            .unwrap()
            .data()
            .to_vec();
        for i in 0..4 {
            for j in 0..2 {
                assert_eq!(
                    raw64[i * 2 + j],
                    want64[i + j * 4],
                    "transposed f64 slot mismatch at ({i}, {j}) axis={axis}"
                );
            }
        }

        let want32 = logical::<f32>(&apply(&op, &mut e, [&x32]).unwrap());
        let mut dest_t32 = Tensor::new([2, 4], &[99.0_f32; 8]).unwrap().t().into_dyn();
        run_into(&op, &mut e, [&x32], std::slice::from_mut(&mut dest_t32)).unwrap();
        assert_eq!(logical::<f32>(&dest_t32), want32);
        let raw32: Vec<f32> = dest_t32
            .map()
            .unwrap()
            .host::<f32>()
            .unwrap()
            .data()
            .to_vec();
        for i in 0..4 {
            for j in 0..2 {
                assert_eq!(
                    raw32[i * 2 + j],
                    want32[i + j * 4],
                    "transposed f32 slot mismatch at ({i}, {j}) axis={axis}"
                );
            }
        }

        // Invalid op against transposed destination returns error and leaves buffer untouched.
        let before = raw64.clone();
        assert!(matches!(
            run_into(
                &NegSoftmaxTanh::new(2),
                &mut e,
                [&x64],
                std::slice::from_mut(&mut dest_t64)
            ),
            Err(Error::Shape)
        ));
        assert_eq!(
            dest_t64.map().unwrap().host::<f64>().unwrap().data(),
            before.as_slice()
        );
    }

    // 2. Padded 2D destination [2, 3] strides [1, 4], buffer len 12 (span 0..10, gaps at 2,3,6,7).
    let vals6 = [1.0_f64, -2.0, 0.5, 1.5, -0.5, 2.0];
    let x23 = Tensor::new([2, 3], &vals6).unwrap().into_dyn();
    let sentinel = -777.0_f64;
    for axis in [0, 1] {
        let op = NegSoftmaxTanh::new(axis);
        let want = logical::<f64>(&apply(&op, &mut e, [&x23]).unwrap());
        let mut dest_pad = Tensor::from_host_buffer(
            Layout::new(&[2, 3], &[1, 4], 0).unwrap(),
            vec![sentinel; 12].into(),
        )
        .ok()
        .unwrap()
        .into_dyn();
        run_into(&op, &mut e, [&x23], std::slice::from_mut(&mut dest_pad)).unwrap();
        assert_eq!(logical::<f64>(&dest_pad), want);
        let raw = dest_pad
            .map()
            .unwrap()
            .host::<f64>()
            .unwrap()
            .data()
            .to_vec();
        assert_eq!(raw.len(), 10);
        for idx in [2, 3, 6, 7] {
            assert_eq!(raw[idx], sentinel, "padded gap slot {idx} modified");
        }
    }

    // 3. Compact destination with trailing buffer padding ([6, 1], strides [1, 42], buffer len 12).
    let x61 = Tensor::new([6, 1], &vals6).unwrap().into_dyn();
    let op0 = NegSoftmaxTanh::new(0);
    let want61 = logical::<f64>(&apply(&op0, &mut e, [&x61]).unwrap());
    let mut dest_trail = Tensor::from_host_buffer(
        Layout::new(&[6, 1], &[1, 42], 0).unwrap(),
        vec![sentinel; 12].into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    run_into(&op0, &mut e, [&x61], std::slice::from_mut(&mut dest_trail)).unwrap();
    assert_eq!(logical::<f64>(&dest_trail), want61);
    {
        let g = dest_trail.map().unwrap();
        let raw = g.host::<f64>().unwrap().data();
        assert_eq!(raw, want61.as_slice());
    }

    // 4. Non-zero offset slice destination ([2, 3], strides [1, 2], offset 3, buffer len 12).
    let op1 = NegSoftmaxTanh::new(1);
    let want23 = logical::<f64>(&apply(&op1, &mut e, [&x23]).unwrap());
    let mut dest_off = Tensor::from_host_buffer(
        Layout::new(&[2, 3], &[1, 2], 3).unwrap(),
        vec![sentinel; 12].into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    run_into(&op1, &mut e, [&x23], std::slice::from_mut(&mut dest_off)).unwrap();
    assert_eq!(logical::<f64>(&dest_off), want23);
    {
        let g = dest_off.map().unwrap();
        let view = g.host::<f64>().unwrap();
        assert_eq!(view.data().len(), 6);
        assert_eq!(view.data(), want23.as_slice());
    }
}

#[test]
fn neg_softmax_tanh_large_transposed_uses_bounded_scratch_and_is_bitwise_across_threads() {
    // 1. Large 2D transposed [512, 512] f64 (2 MiB) & f32 (1 MiB) on axis 0 and axis 1.
    let n2 = 512usize;
    let data64: Vec<f64> = (0..n2 * n2)
        .map(|i| ((i as f64 * 0.17).sin() * 2.0) - ((i % 13) as f64 - 6.0) * 0.1)
        .collect();
    let data32: Vec<f32> = data64.iter().map(|&v| v as f32).collect();
    let base64 = Tensor::from_host_buffer(Layout::compact(&[n2, n2]).unwrap(), data64.into())
        .ok()
        .unwrap()
        .into_dyn();
    let x_t64 = base64.t().into_dyn();
    let x_c64 = Tensor::from_host_buffer(
        Layout::compact(&[n2, n2]).unwrap(),
        logical::<f64>(&x_t64).into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let base32 = Tensor::from_host_buffer(Layout::compact(&[n2, n2]).unwrap(), data32.into())
        .ok()
        .unwrap()
        .into_dyn();
    let x_t32 = base32.t().into_dyn();
    let x_c32 = Tensor::from_host_buffer(
        Layout::compact(&[n2, n2]).unwrap(),
        logical::<f32>(&x_t32).into(),
    )
    .ok()
    .unwrap()
    .into_dyn();

    let input_bytes64 = n2 * n2 * size_of::<f64>();
    let input_bytes32 = n2 * n2 * size_of::<f32>();

    for axis in [0, 1] {
        let op = NegSoftmaxTanh::new(axis);

        let mut e1 = serial();
        let ref64 = logical::<f64>(&apply(&op, &mut e1, [&x_t64]).unwrap());
        let scratch64 = e1.usage().scratch_bytes;
        assert!(
            scratch64 < input_bytes64 / 4,
            "transposed [512,512] f64 axis={axis}: scratch {scratch64} >= input/4 ({})",
            input_bytes64 / 4
        );
        let compact_ref64 = logical::<f64>(&apply(&op, &mut e1, [&x_c64]).unwrap());
        assert_eq!(
            ref64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            compact_ref64
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "transposed vs compact f64 mismatch axis={axis}"
        );

        let mut e4 = threaded_engine(4);
        let got4_64 = logical::<f64>(&apply(&op, &mut e4, [&x_t64]).unwrap());
        assert!(
            e4.usage().scratch_bytes < input_bytes64 / 2,
            "4T transposed [512,512] f64 axis={axis}: scratch {} too large",
            e4.usage().scratch_bytes
        );
        assert_eq!(
            got4_64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "4T vs 1T transposed f64 mismatch axis={axis}"
        );

        let mut e1_32 = serial();
        let ref32 = logical::<f32>(&apply(&op, &mut e1_32, [&x_t32]).unwrap());
        assert!(
            e1_32.usage().scratch_bytes < input_bytes32 / 4,
            "transposed [512,512] f32 axis={axis}: scratch {} too large",
            e1_32.usage().scratch_bytes
        );
        let compact_ref32 = logical::<f32>(&apply(&op, &mut e1_32, [&x_c32]).unwrap());
        assert_eq!(
            ref32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            compact_ref32
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "transposed vs compact f32 mismatch axis={axis}"
        );
    }

    // 2. Large transposed contiguous long row: [20_005, 8] f64 (~1.28 MiB), axis=0.
    let long_n = 20_005usize;
    let long_outer = 8usize;
    let long_data: Vec<f64> = (0..long_n * long_outer)
        .map(|i| ((i as f64 * 0.11).cos() * 1.8) + ((i % 7) as f64 - 3.0) * 0.15)
        .collect();
    let long_base = Tensor::from_host_buffer(
        Layout::compact(&[long_outer, long_n]).unwrap(),
        long_data.into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let long_t = long_base.t().into_dyn();
    let long_c = Tensor::from_host_buffer(
        Layout::compact(&[long_n, long_outer]).unwrap(),
        logical::<f64>(&long_t).into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let long_bytes = long_n * long_outer * size_of::<f64>();
    {
        let op = NegSoftmaxTanh::new(0);
        let mut e1 = serial();
        let ref1 = logical::<f64>(&apply(&op, &mut e1, [&long_t]).unwrap());
        assert!(
            e1.usage().scratch_bytes < long_bytes / 4,
            "transposed long row scratch {} >= input/4 ({})",
            e1.usage().scratch_bytes,
            long_bytes / 4
        );
        let cref = logical::<f64>(&apply(&op, &mut e1, [&long_c]).unwrap());
        assert_eq!(
            ref1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            cref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let mut e4 = threaded_engine(4);
        let got4 = logical::<f64>(&apply(&op, &mut e4, [&long_t]).unwrap());
        assert!(
            e4.usage().scratch_bytes < long_bytes,
            "4T transposed long row scratch {} >= input ({})",
            e4.usage().scratch_bytes,
            long_bytes
        );
        assert_eq!(
            got4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    // 3. 3D non-linear inner transpose: [32, 32, 64] f64 (512 KiB), perm [1, 0, 2], axis=2.
    let d3 = [32usize, 32, 64];
    let n3: usize = d3.iter().product();
    let data3d: Vec<f64> = (0..n3)
        .map(|i| ((i as f64 * 0.23).sin() * 2.2) - ((i % 9) as f64 - 4.0) * 0.1)
        .collect();
    let base3d = Tensor::from_host_buffer(Layout::compact(&d3).unwrap(), data3d.into())
        .ok()
        .unwrap()
        .into_dyn();
    let perm3d = base3d.permute(&[1, 0, 2]).unwrap().into_dyn();
    let compact3d = Tensor::from_host_buffer(
        Layout::compact(&d3).unwrap(),
        logical::<f64>(&perm3d).into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let bytes3d = n3 * size_of::<f64>();
    {
        let op = NegSoftmaxTanh::new(2);
        let mut e1 = serial();
        let ref1 = logical::<f64>(&apply(&op, &mut e1, [&perm3d]).unwrap());
        assert!(
            e1.usage().scratch_bytes < bytes3d / 4,
            "3D non-linear inner scratch {} >= input/4 ({})",
            e1.usage().scratch_bytes,
            bytes3d / 4
        );
        let cref = logical::<f64>(&apply(&op, &mut e1, [&compact3d]).unwrap());
        assert_eq!(
            ref1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            cref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let mut e4 = threaded_engine(4);
        let got4 = logical::<f64>(&apply(&op, &mut e4, [&perm3d]).unwrap());
        assert!(
            e4.usage().scratch_bytes < bytes3d / 2,
            "4T 3D non-linear inner scratch {} >= input/2 ({})",
            e4.usage().scratch_bytes,
            bytes3d / 2
        );
        assert_eq!(
            got4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

#[test]
fn neg_softmax_tanh_validation_empty_c64_and_symbolic_infer() {
    let mut e = engine();

    // Empty axis returns empty tensor.
    let empty = Tensor::from_host_buffer(
        Layout::new(&[0, 3], &[3, 1], 0).unwrap(),
        Vec::<f64>::new().into(),
    )
    .ok()
    .unwrap()
    .into_dyn();
    let out = apply(&NegSoftmaxTanh::new(0), &mut e, [&empty]).unwrap();
    assert_eq!(out.layout().dims(), &[0, 3]);
    assert!(logical::<f64>(&out).is_empty());

    // Unsupported dtypes: c64, c32, i32, bool.
    let c64 = Tensor::new(
        [2, 2],
        &[
            num_complex::Complex64::new(1.0, 0.5),
            num_complex::Complex64::new(-1.0, 0.25),
            num_complex::Complex64::new(0.0, 1.0),
            num_complex::Complex64::new(2.0, -0.5),
        ],
    )
    .unwrap()
    .into_dyn();
    assert!(matches!(
        apply(&NegSoftmaxTanh::new(0), &mut e, [&c64]),
        Err(Error::Unsupported)
    ));
    let c32 = Tensor::new(
        [2],
        &[
            num_complex::Complex32::new(1.0, 0.0),
            num_complex::Complex32::new(0.0, 1.0),
        ],
    )
    .unwrap()
    .into_dyn();
    assert!(matches!(
        apply(&NegSoftmaxTanh::new(0), &mut e, [&c32]),
        Err(Error::Unsupported)
    ));
    let ints = Tensor::new([2, 2], &[1_i32, 2, 3, 4]).unwrap().into_dyn();
    assert!(matches!(
        apply(&NegSoftmaxTanh::new(0), &mut e, [&ints]),
        Err(Error::Unsupported)
    ));
    let bools = Tensor::new([2], &[true, false]).unwrap().into_dyn();
    assert!(matches!(
        apply(&NegSoftmaxTanh::new(0), &mut e, [&bools]),
        Err(Error::Unsupported)
    ));

    // Axis out of bounds and wrong arity.
    let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    assert!(matches!(
        apply(&NegSoftmaxTanh::new(2), &mut e, [&x]),
        Err(Error::Shape)
    ));
    assert!(matches!(
        apply(&NegSoftmaxTanh::new(0), &mut e, [&x, &x]),
        Err(Error::Shape)
    ));

    // Conjugated real operands (f64 and f32) match plain (`tenferro-core` clears
    // `conj` for real dtypes); conjugated complex operands are still unsupported.
    let plain = apply(&NegSoftmaxTanh::new(1), &mut e, [&x]).unwrap();
    let conj = apply(&NegSoftmaxTanh::new(1), &mut e, [Input::from(&x).conj()]).unwrap();
    assert_eq!(logical::<f64>(&conj), logical::<f64>(&plain));
    let x32 = Tensor::new([2, 3], &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    let plain32 = apply(&NegSoftmaxTanh::new(1), &mut e, [&x32]).unwrap();
    let conj32 = apply(&NegSoftmaxTanh::new(1), &mut e, [Input::from(&x32).conj()]).unwrap();
    assert_eq!(logical::<f32>(&conj32), logical::<f32>(&plain32));
    assert!(matches!(
        apply(&NegSoftmaxTanh::new(0), &mut e, [Input::from(&c64).conj()]),
        Err(Error::Unsupported)
    ));

    // Symbolic shape inference (used by trace / stage 4 programs).
    let mut cx = Shapes::new();
    let m = cx.symbolic().unwrap();
    let n = cx.symbolic().unwrap();
    let meta = Meta::new(DType::F64, Dims::from(&[m, n, Dim::new(4)][..]));
    let mut out_metas = Metas::default();
    let op = NegSoftmaxTanh::new(1);
    assert_eq!(op.axis(), 1);
    op.infer(&mut cx, std::slice::from_ref(&meta), &mut out_metas)
        .unwrap();
    assert_eq!(out_metas.len(), 1);
    assert_eq!(out_metas[0], meta);

    // Support query on host compact / staged / combine and device.
    let concrete = Meta::new(DType::F64, Dims::new(&[4, 8]));
    let compact_layout = Layout::compact(&[4, 8]).unwrap();
    let staged_layout = Layout::new(&[4, 8], &[2, 8], 0).unwrap();
    let host = EngineTarget::host();
    let device = EngineTarget::device(Domain::new());
    let combine = TargetMode::Combine {
        alpha: Coeff::real(1.0),
        beta: Coeff::real(1.0),
    };
    assert_eq!(
        op.support(
            &host,
            std::slice::from_ref(&concrete),
            &[TargetMeta {
                meta: &concrete,
                layout: Some(&compact_layout),
                mode: TargetMode::Overwrite,
                placement: Placement::Host,
            }],
        ),
        Support::Native
    );
    assert_eq!(
        op.support(
            &host,
            std::slice::from_ref(&concrete),
            &[TargetMeta {
                meta: &concrete,
                layout: Some(&staged_layout),
                mode: TargetMode::Overwrite,
                placement: Placement::Host,
            }],
        ),
        Support::WithTemporary
    );
    assert_eq!(
        op.support(
            &host,
            std::slice::from_ref(&concrete),
            &[TargetMeta {
                meta: &concrete,
                layout: Some(&compact_layout),
                mode: combine,
                placement: Placement::Host,
            }],
        ),
        Support::WithTemporary
    );
    assert_eq!(
        op.support(
            &device,
            std::slice::from_ref(&concrete),
            &[TargetMeta {
                meta: &concrete,
                layout: Some(&compact_layout),
                mode: TargetMode::Overwrite,
                placement: Placement::Device,
            }],
        ),
        Support::Unsupported
    );
}
