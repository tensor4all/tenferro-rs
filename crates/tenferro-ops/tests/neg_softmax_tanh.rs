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

    // Constant zero row -> tanh(0) = 0 -> -softmax([0, 0]) = [-0.5, -0.5].
    let zeros = Tensor::new([2], &[0.0_f64, 0.0]).unwrap().into_dyn();
    let y = apply(&NegSoftmaxTanh::new(0), &mut e, [&zeros]).unwrap();
    assert_eq!(logical::<f64>(&y), [-0.5, -0.5]);

    // Single-element axis -> always -1.0 for finite or infinite inputs.
    let single = Tensor::new([1, 3], &[0.0_f64, 500.0, f64::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let ys = apply(&NegSoftmaxTanh::new(0), &mut e, [&single]).unwrap();
    assert_eq!(logical::<f64>(&ys), [-1.0, -1.0, -1.0]);

    // +/-inf map through tanh to +/-1.0 (finite, no NaN).
    let infs = Tensor::new([2], &[f64::INFINITY, f64::NEG_INFINITY])
        .unwrap()
        .into_dyn();
    let y_inf = apply(&NegSoftmaxTanh::new(0), &mut e, [&infs]).unwrap();
    let want_inf = composite_ref(&mut e, &infs, 0);
    for (g, w) in logical::<f64>(&y_inf).iter().zip(logical::<f64>(&want_inf)) {
        assert!((g - w).abs() < 1e-15, "infs: {g} vs {w}");
    }

    // Participating NaN poisons only its own row (contiguous and tiled).
    let vals = [f64::NAN, 1.0, -2.0, 0.5, -0.5, 2.0];
    let x = Tensor::new([3, 2], &vals).unwrap().into_dyn();
    let out0 = apply(&NegSoftmaxTanh::new(0), &mut e, [&x]).unwrap();
    let got0 = logical::<f64>(&out0);
    assert!(got0[..3].iter().all(|v| v.is_nan()));
    let sum0: f64 = got0[3..].iter().sum();
    assert!((sum0 + 1.0).abs() < 1e-14);

    let out1 = apply(&NegSoftmaxTanh::new(1), &mut e, [&x]).unwrap();
    let got1 = logical::<f64>(&out1);
    // Row i=0 has [NaN, 0.5] -> both NaN; rows i=1,2 are clean.
    assert!(got1[0].is_nan() && got1[3].is_nan());
    assert!(!got1[1].is_nan() && !got1[4].is_nan());
    assert!((got1[1] + got1[4] + 1.0).abs() < 1e-14);
    assert!((got1[2] + got1[5] + 1.0).abs() < 1e-14);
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
    let values = [1.0_f64, -2.0, 3.0, 0.5, -1.0, 2.0];
    let compact = Tensor::new([2, 3], &values).unwrap().into_dyn();
    let gap = padded(&values, 99.0);
    for axis in [0, 1] {
        let op = NegSoftmaxTanh::new(axis);
        let want = apply(&op, &mut e, [&compact]).unwrap();
        let got = apply(&op, &mut e, [&gap]).unwrap();
        assert_eq!(logical::<f64>(&got), logical::<f64>(&want));
    }

    // Transposed input.
    let base = Tensor::new([3, 2], &[1.0_f64, 3.0, 5.0, 2.0, 4.0, 6.0])
        .unwrap()
        .into_dyn();
    let transposed = base.t().into_dyn();
    let compact_t = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
        .unwrap()
        .into_dyn();
    for axis in [0, 1] {
        let op = NegSoftmaxTanh::new(axis);
        let want = apply(&op, &mut e, [&compact_t]).unwrap();
        let got = apply(&op, &mut e, [&transposed]).unwrap();
        assert_eq!(logical::<f64>(&got), logical::<f64>(&want));
    }

    // Non-compact destination + Combine mode + error leaves destination untouched.
    let layout = Layout::new(&[6, 1], &[1, 42], 0).unwrap();
    let x = Tensor::from_host_buffer(layout, values.to_vec().into())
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

    // Conjugated real operand matches plain.
    let plain = apply(&NegSoftmaxTanh::new(1), &mut e, [&x]).unwrap();
    let conj = apply(&NegSoftmaxTanh::new(1), &mut e, [Input::from(&x).conj()]).unwrap();
    assert_eq!(logical::<f64>(&conj), logical::<f64>(&plain));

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
