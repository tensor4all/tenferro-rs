use tenferro_tensor::{
    Engine, Error, StridedSliceSpec, Tensor, TensorRead, TensorStructural, TensorView,
};

use super::{
    is_long_contiguous_row, uses_f32_short_axis_forward, PooledScratch, SoftmaxFloat,
    LONG_ROW_CHUNK_ELEMS, SHORT_ROW_BYTES,
};
use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::test_support::cpu_engine;
use strided_nn::{AxisShape, SoftmaxError};
use threadteam::Exec;

/// Scalar f64 reference for one column-major `[axis_len, columns]` array.
fn reference(input: &[f64], axis_len: usize) -> Vec<f64> {
    let mut out = input.to_vec();
    for column in out.chunks_mut(axis_len) {
        let max = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0;
        for value in column.iter_mut() {
            *value = (*value - max).exp();
            sum += *value;
        }
        for value in column.iter_mut() {
            *value /= sum;
        }
    }
    out
}

/// Scalar f64 reference for arbitrary `[inner, axis_len, outer]` forward with optional
/// full-shape boolean mask and `log` flag.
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

/// Scalar f64 reference for arbitrary `[inner, axis_len, outer]` VJP.
fn ref_vjp_nd(
    shape: &[usize],
    axis: usize,
    y: &[f64],
    dy: &[f64],
    mask: Option<&[bool]>,
    log: bool,
) -> Vec<f64> {
    let inner: usize = shape[..axis].iter().product();
    let axis_len = shape[axis];
    let outer: usize = shape[axis + 1..].iter().product();
    let mut dx = vec![0.0; y.len()];
    for o in 0..outer {
        for i in 0..inner {
            let idx = |j: usize| i + inner * (j + axis_len * o);
            let mut stat = 0.0;
            for j in 0..axis_len {
                if mask.is_none_or(|m| m[idx(j)]) {
                    stat += if log {
                        dy[idx(j)]
                    } else {
                        y[idx(j)] * dy[idx(j)]
                    };
                }
            }
            for j in 0..axis_len {
                let p = idx(j);
                dx[p] = if mask.is_none_or(|m| m[p]) {
                    if log {
                        dy[p] - y[p].exp() * stat
                    } else {
                        y[p] * (dy[p] - stat)
                    }
                } else {
                    0.0
                };
            }
        }
    }
    dx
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
fn softmax_covers_the_f32_and_f64_paths() {
    let values = vec![1.0f64, 2.0, 3.0, -1.0, 0.0, 1.0, 0.5, -0.5, 4.0];
    let want = reference(&values, 3);
    let mut engine = cpu_engine(1).unwrap();
    let input = Tensor::from_vec_col_major(vec![3, 3], values.clone()).unwrap();
    let output = engine
        .softmax_row_read(TensorRead::from_tensor(&input), None, 0, false)
        .unwrap()
        .unwrap();
    for (got, &want) in output.as_slice::<f64>().unwrap().iter().zip(&want) {
        assert!((got - want).abs() < 1e-12, "f64: {got} vs {want}");
    }

    let values32: Vec<f32> = values.iter().map(|&value| value as f32).collect();
    let input = Tensor::from_vec_col_major(vec![3, 3], values32).unwrap();
    let output = engine
        .softmax_row_read(TensorRead::from_tensor(&input), None, 0, false)
        .unwrap()
        .unwrap();
    for (got, &want) in output.as_slice::<f32>().unwrap().iter().zip(&want) {
        assert!(
            (f64::from(*got) - want).abs() < 1e-6,
            "f32: {got} vs {want}"
        );
    }
}

#[test]
fn a_pooled_engine_matches_the_serial_result_on_a_ragged_tensor() {
    // Enough columns for several tasks and a ragged tail.
    let axis_len = 17;
    let columns = 4_000;
    let values: Vec<f64> = (0..axis_len * columns)
        .map(|i| f64::from((i % axis_len) as u32) * 0.25 - 1.0)
        .collect();
    let input = Tensor::from_vec_col_major(vec![axis_len, columns], values.clone()).unwrap();
    let mut serial = cpu_engine(1).unwrap();
    let mut pooled = cpu_engine(4).unwrap();
    let a = serial
        .softmax_row_read(TensorRead::from_tensor(&input), None, 0, false)
        .unwrap()
        .unwrap();
    let b = pooled
        .softmax_row_read(TensorRead::from_tensor(&input), None, 0, false)
        .unwrap()
        .unwrap();
    assert_eq!(a.as_slice::<f64>().unwrap(), b.as_slice::<f64>().unwrap());
    for (got, &want) in a
        .as_slice::<f64>()
        .unwrap()
        .iter()
        .zip(reference(&values, axis_len).iter())
    {
        assert!((got - want).abs() < 1e-12, "f64: {got} vs {want}");
    }
}

#[test]
fn a_nan_column_stays_nan_and_leaves_the_others_alone() {
    let values = vec![f64::NAN, 1.0, 2.0, 1.0, 2.0, 3.0];
    let input = Tensor::from_vec_col_major(vec![3, 2], values).unwrap();
    let mut engine = cpu_engine(1).unwrap();
    let output = engine
        .softmax_row_read(TensorRead::from_tensor(&input), None, 0, false)
        .unwrap()
        .unwrap();
    let got = output.as_slice::<f64>().unwrap();
    assert!(got[..3].iter().all(|value| value.is_nan()));
    let sum: f64 = got[3..].iter().sum();
    assert!((sum - 1.0).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// SoftmaxRow forward & VJP tests (fixed exact inputs, any axis, log, masked,
// non-contiguous, long-row policy, validation)
// ---------------------------------------------------------------------------

#[test]
fn softmax_row_exact_small_inputs_forward_and_backward() {
    let mut engine = cpu_engine(1).unwrap();

    // Equal inputs: [0.0, 0.0] -> softmax [0.5, 0.5], log_softmax [-ln 2, -ln 2].
    let equal = Tensor::from_vec_col_major(vec![2], vec![0.0_f64, 0.0]).unwrap();
    let sm = engine
        .softmax_row_read(TensorRead::from_tensor(&equal), None, 0, false)
        .unwrap()
        .unwrap();
    assert_eq!(sm.as_slice::<f64>().unwrap(), &[0.5, 0.5]);

    let lsm = engine
        .softmax_row_read(TensorRead::from_tensor(&equal), None, 0, true)
        .unwrap()
        .unwrap();
    assert_eq!(
        lsm.as_slice::<f64>().unwrap(),
        &[-std::f64::consts::LN_2, -std::f64::consts::LN_2]
    );

    // Exact softmax VJP: y = [0.5, 0.5], dy = [2.0, 4.0] => dot = 3.0, dx = [-0.5, 0.5].
    let dy = Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 4.0]).unwrap();
    let dx = engine
        .softmax_row_vjp_read(
            TensorRead::from_tensor(&sm),
            TensorRead::from_tensor(&dy),
            None,
            0,
            false,
        )
        .unwrap()
        .unwrap();
    assert_eq!(dx.as_slice::<f64>().unwrap(), &[-0.5, 0.5]);

    // Log-softmax VJP: y = [-ln 2, -ln 2], dy = [2.0, 4.0] => dx = [2 - 3, 4 - 3] = [-1.0, 1.0].
    let ldx = engine
        .softmax_row_vjp_read(
            TensorRead::from_tensor(&lsm),
            TensorRead::from_tensor(&dy),
            None,
            0,
            true,
        )
        .unwrap()
        .unwrap();
    let ldx_slice = ldx.as_slice::<f64>().unwrap();
    assert!((ldx_slice[0] - (-1.0)).abs() < 1e-14, "{ldx_slice:?}");
    assert!((ldx_slice[1] - 1.0).abs() < 1e-14, "{ldx_slice:?}");

    // [0.0, -inf] -> softmax [1.0, 0.0], log_softmax [0.0, -inf].
    let one_hot = Tensor::from_vec_col_major(vec![2], vec![0.0_f64, f64::NEG_INFINITY]).unwrap();
    let y = engine
        .softmax_row_read(TensorRead::from_tensor(&one_hot), None, 0, false)
        .unwrap()
        .unwrap();
    assert_eq!(y.as_slice::<f64>().unwrap(), &[1.0, 0.0]);
    let ly = engine
        .softmax_row_read(TensorRead::from_tensor(&one_hot), None, 0, true)
        .unwrap()
        .unwrap();
    assert_eq!(ly.as_slice::<f64>().unwrap(), &[0.0, f64::NEG_INFINITY]);

    // All -inf unmasked: softmax [0.0, 0.0], log_softmax [-inf, -inf], softmax VJP [0.0, 0.0] even for huge dy.
    let neg_inf =
        Tensor::from_vec_col_major(vec![2], vec![f64::NEG_INFINITY, f64::NEG_INFINITY]).unwrap();
    let y_ni = engine
        .softmax_row_read(TensorRead::from_tensor(&neg_inf), None, 0, false)
        .unwrap()
        .unwrap();
    assert_eq!(y_ni.as_slice::<f64>().unwrap(), &[0.0, 0.0]);
    let ly_ni = engine
        .softmax_row_read(TensorRead::from_tensor(&neg_inf), None, 0, true)
        .unwrap()
        .unwrap();
    assert_eq!(
        ly_ni.as_slice::<f64>().unwrap(),
        &[f64::NEG_INFINITY, f64::NEG_INFINITY]
    );
    let huge_dy = Tensor::from_vec_col_major(vec![2], vec![1e300_f64, -1e300]).unwrap();
    let dx_ni = engine
        .softmax_row_vjp_read(
            TensorRead::from_tensor(&y_ni),
            TensorRead::from_tensor(&huge_dy),
            None,
            0,
            false,
        )
        .unwrap()
        .unwrap();
    assert_eq!(dx_ni.as_slice::<f64>().unwrap(), &[0.0, 0.0]);

    // Masked [1.0, 1.0, NaN] with [T, T, F] -> [0.5, 0.5, 0.0] and [-ln 2, -ln 2, -inf].
    let mx = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 1.0, f64::NAN]).unwrap();
    let mask = Tensor::from_vec_col_major(vec![3], vec![true, true, false]).unwrap();
    let my = engine
        .softmax_row_read(
            TensorRead::from_tensor(&mx),
            Some(TensorRead::from_tensor(&mask)),
            0,
            false,
        )
        .unwrap()
        .unwrap();
    assert_eq!(my.as_slice::<f64>().unwrap(), &[0.5, 0.5, 0.0]);
    let mly = engine
        .softmax_row_read(
            TensorRead::from_tensor(&mx),
            Some(TensorRead::from_tensor(&mask)),
            0,
            true,
        )
        .unwrap()
        .unwrap();
    assert_eq!(
        mly.as_slice::<f64>().unwrap(),
        &[
            -std::f64::consts::LN_2,
            -std::f64::consts::LN_2,
            f64::NEG_INFINITY
        ]
    );

    // Masked backward ignores NaN/+inf cotangent at masked entry and returns exact 0.0 there.
    let mdy = Tensor::from_vec_col_major(vec![3], vec![2.0_f64, 4.0, f64::NAN]).unwrap();
    let mdx = engine
        .softmax_row_vjp_read(
            TensorRead::from_tensor(&my),
            TensorRead::from_tensor(&mdy),
            Some(TensorRead::from_tensor(&mask)),
            0,
            false,
        )
        .unwrap()
        .unwrap();
    assert_eq!(mdx.as_slice::<f64>().unwrap(), &[-0.5, 0.5, 0.0]);

    let mdy_inf = Tensor::from_vec_col_major(vec![3], vec![2.0_f64, 4.0, f64::INFINITY]).unwrap();
    let mldx = engine
        .softmax_row_vjp_read(
            TensorRead::from_tensor(&mly),
            TensorRead::from_tensor(&mdy_inf),
            Some(TensorRead::from_tensor(&mask)),
            0,
            true,
        )
        .unwrap()
        .unwrap();
    let mldx_slice = mldx.as_slice::<f64>().unwrap();
    assert!((mldx_slice[0] - (-1.0)).abs() < 1e-14, "{mldx_slice:?}");
    assert!((mldx_slice[1] - 1.0).abs() < 1e-14, "{mldx_slice:?}");
    assert_eq!(mldx_slice[2], 0.0);

    // Trailing axis (axis = 1) on 2x2 col-major [[1.0, 1.0], [0.0, -inf]]:
    // col-major storage: [(0,0)=1.0, (1,0)=0.0, (0,1)=1.0, (1,1)=-inf]
    // row 0 = [1.0, 1.0] -> [0.5, 0.5]; row 1 = [0.0, -inf] -> [1.0, 0.0]
    let mat =
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 1.0, f64::NEG_INFINITY]).unwrap();
    let mat_y = engine
        .softmax_row_read(TensorRead::from_tensor(&mat), None, 1, false)
        .unwrap()
        .unwrap();
    assert_eq!(mat_y.as_slice::<f64>().unwrap(), &[0.5, 1.0, 0.5, 0.0]);
    let mat_ly = engine
        .softmax_row_read(TensorRead::from_tensor(&mat), None, 1, true)
        .unwrap()
        .unwrap();
    assert_eq!(
        mat_ly.as_slice::<f64>().unwrap(),
        &[
            -std::f64::consts::LN_2,
            0.0,
            -std::f64::consts::LN_2,
            f64::NEG_INFINITY
        ]
    );
}

#[test]
fn softmax_row_any_axis_all_variants_and_broadcast_masks_match_oracle() {
    let mut engine = cpu_engine(2).unwrap();
    let shape = [2_usize, 3, 4, 2];
    let n: usize = shape.iter().product();
    let x_f64: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin() * 3.0).collect();
    let dy_f64: Vec<f64> = (0..n).map(|i| (i as f64 * 0.71).cos() * 2.0).collect();
    let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
    let dy_f32: Vec<f32> = dy_f64.iter().map(|&v| v as f32).collect();

    // Mixed broadcast mask [2, 1, 4, 1] exercises `MaskMap::Table` on inner/outer groups.
    let mask_cases: Vec<(Vec<usize>, Vec<bool>)> = vec![
        (shape.to_vec(), (0..n).map(|i| i % 5 != 0).collect()),
        (
            vec![2, 1, 4, 1],
            vec![true, false, true, true, false, true, true, false],
        ),
        (vec![1, 2], vec![true, false]),
    ];

    let xt64 = Tensor::from_vec_col_major(shape.to_vec(), x_f64.clone()).unwrap();
    let dyt64 = Tensor::from_vec_col_major(shape.to_vec(), dy_f64.clone()).unwrap();
    let xt32 = Tensor::from_vec_col_major(shape.to_vec(), x_f32.clone()).unwrap();
    let dyt32 = Tensor::from_vec_col_major(shape.to_vec(), dy_f32.clone()).unwrap();

    for axis in 0..shape.len() {
        for log in [false, true] {
            // Unmasked f64 & f32
            let ref_y = ref_forward_nd(&shape, axis, &x_f64, None, log);
            let ref_dx = ref_vjp_nd(&shape, axis, &ref_y, &dy_f64, None, log);

            let got_y64 = engine
                .softmax_row_read(TensorRead::from_tensor(&xt64), None, axis, log)
                .unwrap()
                .unwrap();
            for (g, w) in got_y64.as_slice::<f64>().unwrap().iter().zip(&ref_y) {
                assert!(
                    (g - w).abs() < 1e-13,
                    "f64 axis={axis} log={log}: {g} vs {w}"
                );
            }
            let got_dx64 = engine
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&got_y64),
                    TensorRead::from_tensor(&dyt64),
                    None,
                    axis,
                    log,
                )
                .unwrap()
                .unwrap();
            for (g, w) in got_dx64.as_slice::<f64>().unwrap().iter().zip(&ref_dx) {
                assert!(
                    (g - w).abs() < 1e-12,
                    "f64 vjp axis={axis} log={log}: {g} vs {w}"
                );
            }

            let got_y32 = engine
                .softmax_row_read(TensorRead::from_tensor(&xt32), None, axis, log)
                .unwrap()
                .unwrap();
            for (g, w) in got_y32.as_slice::<f32>().unwrap().iter().zip(&ref_y) {
                assert!(
                    (f64::from(*g) - w).abs() < 2e-5,
                    "f32 axis={axis} log={log}: {g} vs {w}"
                );
            }
            let got_dx32 = engine
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&got_y32),
                    TensorRead::from_tensor(&dyt32),
                    None,
                    axis,
                    log,
                )
                .unwrap()
                .unwrap();
            for (g, w) in got_dx32.as_slice::<f32>().unwrap().iter().zip(&ref_dx) {
                assert!(
                    (f64::from(*g) - w).abs() < 2e-5,
                    "f32 vjp axis={axis} log={log}: {g} vs {w}"
                );
            }

            // Masked cases
            for (m_shape, m_data) in &mask_cases {
                let full_mask = expand_mask(&shape, m_shape, m_data);
                let ref_my = ref_forward_nd(&shape, axis, &x_f64, Some(&full_mask), log);
                let ref_mdx = ref_vjp_nd(&shape, axis, &ref_my, &dy_f64, Some(&full_mask), log);
                let mt = Tensor::from_vec_col_major(m_shape.clone(), m_data.clone()).unwrap();

                let got_my = engine
                    .softmax_row_read(
                        TensorRead::from_tensor(&xt64),
                        Some(TensorRead::from_tensor(&mt)),
                        axis,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                for (g, w) in got_my.as_slice::<f64>().unwrap().iter().zip(&ref_my) {
                    if w.is_infinite() {
                        assert_eq!(*g, *w);
                    } else {
                        assert!(
                            (g - w).abs() < 1e-13,
                            "masked f64 axis={axis} log={log} m={m_shape:?}: {g} vs {w}"
                        );
                    }
                }
                let got_mdx = engine
                    .softmax_row_vjp_read(
                        TensorRead::from_tensor(&got_my),
                        TensorRead::from_tensor(&dyt64),
                        Some(TensorRead::from_tensor(&mt)),
                        axis,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                for ((g, w), &kept) in got_mdx
                    .as_slice::<f64>()
                    .unwrap()
                    .iter()
                    .zip(&ref_mdx)
                    .zip(&full_mask)
                {
                    if !kept {
                        assert_eq!(*g, 0.0, "masked entry must be exact 0");
                    } else {
                        assert!(
                            (g - w).abs() < 1e-12,
                            "masked vjp f64 axis={axis} log={log} m={m_shape:?}: {g} vs {w}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_row_handles_non_contiguous_inputs_and_masks() {
    let mut engine = cpu_engine(2).unwrap();
    // Base [4, 5] tensor -> transposed [5, 4] and strided slice [2, 3].
    let base_data: Vec<f64> = (0..20).map(|i| i as f64 * 0.3 - 2.5).collect();
    let base = Tensor::from_vec_col_major(vec![4, 5], base_data).unwrap();
    let mask_base =
        Tensor::from_vec_col_major(vec![4, 5], (0..20).map(|i| i % 3 != 0).collect()).unwrap();
    let dy_base = Tensor::from_vec_col_major(
        vec![4, 5],
        (0..20).map(|i| (i as f64) * 0.1 - 1.0).collect(),
    )
    .unwrap();

    // 1. Transposed view (non-compact strides [4, 1]).
    let TensorView::F64(typed_base) = TensorRead::from_tensor(&base).tensor_view().unwrap() else {
        panic!("expected f64 view");
    };
    let x_t = TensorView::F64(typed_base.transpose_view([1, 0]).unwrap());
    assert!(
        TensorRead::from_view(x_t.clone())
            .as_slice::<f64>()
            .is_err(),
        "transposed view is non-contiguous"
    );
    let TensorView::Bool(typed_mask) = TensorRead::from_tensor(&mask_base).tensor_view().unwrap()
    else {
        panic!("expected bool view");
    };
    let m_t = TensorView::Bool(typed_mask.transpose_view([1, 0]).unwrap());
    let TensorView::F64(typed_dy) = TensorRead::from_tensor(&dy_base).tensor_view().unwrap() else {
        panic!("expected f64 view");
    };
    let dy_t = TensorView::F64(typed_dy.transpose_view([1, 0]).unwrap());

    let x_t_compact = engine
        .transpose_read(TensorRead::from_tensor(&base), &[1, 0])
        .unwrap();
    let m_t_compact = engine
        .transpose_read(TensorRead::from_tensor(&mask_base), &[1, 0])
        .unwrap();
    let dy_t_compact = engine
        .transpose_read(TensorRead::from_tensor(&dy_base), &[1, 0])
        .unwrap();

    for axis in [0, 1] {
        for log in [false, true] {
            let y_view = engine
                .softmax_row_read(
                    TensorRead::from_view(x_t.clone()),
                    Some(TensorRead::from_view(m_t.clone())),
                    axis,
                    log,
                )
                .unwrap()
                .unwrap();
            let y_ref = engine
                .softmax_row_read(
                    TensorRead::from_tensor(&x_t_compact),
                    Some(TensorRead::from_tensor(&m_t_compact)),
                    axis,
                    log,
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                y_view.as_slice::<f64>().unwrap(),
                y_ref.as_slice::<f64>().unwrap()
            );

            let dx_view = engine
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&y_view),
                    TensorRead::from_view(dy_t.clone()),
                    Some(TensorRead::from_view(m_t.clone())),
                    axis,
                    log,
                )
                .unwrap()
                .unwrap();
            let dx_ref = engine
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&y_ref),
                    TensorRead::from_tensor(&dy_t_compact),
                    Some(TensorRead::from_tensor(&m_t_compact)),
                    axis,
                    log,
                )
                .unwrap()
                .unwrap();
            assert_eq!(
                dx_view.as_slice::<f64>().unwrap(),
                dx_ref.as_slice::<f64>().unwrap()
            );
        }
    }

    // 2. Strided slice with step 2 and non-zero offset.
    let typed_sliced = typed_base
        .slice_view(&[
            StridedSliceSpec::new(1, Some(4), 2),
            StridedSliceSpec::new(0, Some(5), 2),
        ])
        .unwrap();
    let sliced = TensorView::F64(typed_sliced.clone());
    assert!(TensorRead::from_view(sliced.clone())
        .as_slice::<f64>()
        .is_err());
    let mut sliced_vec = Vec::new();
    for col in 0..3 {
        for row in 0..2 {
            sliced_vec.push(typed_sliced.get(&[row, col]).copied().unwrap());
        }
    }
    let sliced_compact = Tensor::from_vec_col_major(vec![2, 3], sliced_vec).unwrap();
    let y_s = engine
        .softmax_row_read(TensorRead::from_view(sliced), None, 1, true)
        .unwrap()
        .unwrap();
    let y_sc = engine
        .softmax_row_read(TensorRead::from_tensor(&sliced_compact), None, 1, true)
        .unwrap()
        .unwrap();
    assert_eq!(
        y_s.as_slice::<f64>().unwrap(),
        y_sc.as_slice::<f64>().unwrap()
    );
}

#[test]
fn softmax_row_long_row_policy_is_accurate_and_thread_count_invariant() {
    // Verify the contiguous and tiled routing threshold predicates directly.
    assert!(!is_long_contiguous_row::<f64>(SHORT_ROW_BYTES / 8));
    assert!(is_long_contiguous_row::<f64>(SHORT_ROW_BYTES / 8 + 1));
    assert!(!is_long_contiguous_row::<f32>(SHORT_ROW_BYTES / 4));
    assert!(is_long_contiguous_row::<f32>(SHORT_ROW_BYTES / 4 + 1));
    let contiguous_short = AxisShape {
        inner: 1,
        axis_len: SHORT_ROW_BYTES / 4,
        outer: 1,
    };
    let contiguous_long = AxisShape {
        inner: 1,
        axis_len: SHORT_ROW_BYTES / 4 + 1,
        outer: 1,
    };
    let tiled_short = AxisShape {
        inner: 2,
        axis_len: LONG_ROW_CHUNK_ELEMS,
        outer: 1,
    };
    let tiled_long = AxisShape {
        inner: 2,
        axis_len: LONG_ROW_CHUNK_ELEMS + 1,
        outer: 1,
    };
    assert!(uses_f32_short_axis_forward(contiguous_short, false, false));
    assert!(!uses_f32_short_axis_forward(contiguous_long, false, false));
    assert!(uses_f32_short_axis_forward(tiled_short, false, false));
    assert!(!uses_f32_short_axis_forward(tiled_long, false, false));
    for shape in [contiguous_short, tiled_short] {
        assert!(!uses_f32_short_axis_forward(shape, true, false));
        assert!(!uses_f32_short_axis_forward(shape, false, true));
        assert!(!uses_f32_short_axis_forward(shape, true, true));
    }

    let mut serial = cpu_engine(1).unwrap();
    let mut pooled = cpu_engine(4).unwrap();

    // Contiguous long rows above `ROW_SPLIT_MIN_BYTES` (128 KiB) for both f64 and f32
    // (`40_000 * 4 = 160 KiB > 128 KiB`) with `outer < 4` so `strided_nn::row` exercises its
    // split-row path across threads, for both single-row (`outer == 1`) and multi-row (`outer == 2`).
    let long_len = 40_000;
    for outer in [1_usize, 2_usize] {
        let shape_c = [long_len, outer];
        let n_c = long_len * outer;
        let x_f64: Vec<f64> = (0..n_c).map(|i| ((i % 97) as f64) * 0.05 - 2.0).collect();
        let dy_f64: Vec<f64> = (0..n_c).map(|i| ((i % 41) as f64) * 0.03 - 0.5).collect();
        let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
        let dy_f32: Vec<f32> = dy_f64.iter().map(|&v| v as f32).collect();
        let x_f32_as_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();
        let dy_f32_as_f64: Vec<f64> = dy_f32.iter().map(|&v| f64::from(v)).collect();
        let m_c: Vec<bool> = (0..n_c).map(|i| i % 7 != 0).collect();

        let xt64 = Tensor::from_vec_col_major(shape_c.to_vec(), x_f64.clone()).unwrap();
        let dyt64 = Tensor::from_vec_col_major(shape_c.to_vec(), dy_f64.clone()).unwrap();
        let xt32 = Tensor::from_vec_col_major(shape_c.to_vec(), x_f32).unwrap();
        let dyt32 = Tensor::from_vec_col_major(shape_c.to_vec(), dy_f32).unwrap();
        let mt_c = Tensor::from_vec_col_major(shape_c.to_vec(), m_c.clone()).unwrap();

        for log in [false, true] {
            for masked in [false, true] {
                let m_read = masked.then(|| TensorRead::from_tensor(&mt_c));

                // f64 forward & VJP
                let y1 = serial
                    .softmax_row_read(TensorRead::from_tensor(&xt64), m_read.clone(), 0, log)
                    .unwrap()
                    .unwrap();
                let y4 = pooled
                    .softmax_row_read(TensorRead::from_tensor(&xt64), m_read.clone(), 0, log)
                    .unwrap()
                    .unwrap();
                for (idx, (&a, &b)) in y1
                    .as_slice::<f64>()
                    .unwrap()
                    .iter()
                    .zip(y4.as_slice::<f64>().unwrap())
                    .enumerate()
                {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "long contiguous f64 fwd outer={outer} log={log} masked={masked} idx={idx}"
                    );
                }

                let ref_y = ref_forward_nd(&shape_c, 0, &x_f64, masked.then_some(&m_c[..]), log);
                for (g, w) in y1.as_slice::<f64>().unwrap().iter().zip(&ref_y) {
                    if w.is_infinite() || *w == 0.0 {
                        assert_eq!(g.to_bits(), w.to_bits());
                    } else {
                        assert!(
                            (g - w).abs() < 1e-12,
                            "long contiguous f64 fwd outer={outer} log={log} masked={masked}: {g} vs {w}"
                        );
                    }
                }

                let dx1 = serial
                    .softmax_row_vjp_read(
                        TensorRead::from_tensor(&y1),
                        TensorRead::from_tensor(&dyt64),
                        m_read.clone(),
                        0,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                let dx4 = pooled
                    .softmax_row_vjp_read(
                        TensorRead::from_tensor(&y1),
                        TensorRead::from_tensor(&dyt64),
                        m_read.clone(),
                        0,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                for (idx, (&a, &b)) in dx1
                    .as_slice::<f64>()
                    .unwrap()
                    .iter()
                    .zip(dx4.as_slice::<f64>().unwrap())
                    .enumerate()
                {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "long contiguous f64 vjp outer={outer} log={log} masked={masked} idx={idx}"
                    );
                }

                let ref_dx = ref_vjp_nd(
                    &shape_c,
                    0,
                    &ref_y,
                    &dy_f64,
                    masked.then_some(&m_c[..]),
                    log,
                );
                for (g, w) in dx1.as_slice::<f64>().unwrap().iter().zip(&ref_dx) {
                    assert!(
                        (g - w).abs() < 1e-11,
                        "long contiguous f64 vjp outer={outer} log={log} masked={masked}: {g} vs {w}"
                    );
                }

                // f32 forward & VJP
                let y1_32 = serial
                    .softmax_row_read(TensorRead::from_tensor(&xt32), m_read.clone(), 0, log)
                    .unwrap()
                    .unwrap();
                let y4_32 = pooled
                    .softmax_row_read(TensorRead::from_tensor(&xt32), m_read.clone(), 0, log)
                    .unwrap()
                    .unwrap();
                for (idx, (&a, &b)) in y1_32
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .zip(y4_32.as_slice::<f32>().unwrap())
                    .enumerate()
                {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "long contiguous f32 fwd outer={outer} log={log} masked={masked} idx={idx}"
                    );
                }

                let ref_y32 =
                    ref_forward_nd(&shape_c, 0, &x_f32_as_f64, masked.then_some(&m_c[..]), log);
                for (idx, (&g, &w)) in y1_32
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .zip(&ref_y32)
                    .enumerate()
                {
                    if masked && !m_c[idx] {
                        let expected_masked = if log { f32::NEG_INFINITY } else { 0.0_f32 };
                        assert_eq!(g.to_bits(), expected_masked.to_bits());
                    } else {
                        assert!(
                            (f64::from(g) - w).abs() < 2e-5,
                            "long contiguous f32 fwd outer={outer} log={log} masked={masked}: {g} vs {w}"
                        );
                    }
                }

                let dx1_32 = serial
                    .softmax_row_vjp_read(
                        TensorRead::from_tensor(&y1_32),
                        TensorRead::from_tensor(&dyt32),
                        m_read.clone(),
                        0,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                let dx4_32 = pooled
                    .softmax_row_vjp_read(
                        TensorRead::from_tensor(&y1_32),
                        TensorRead::from_tensor(&dyt32),
                        m_read,
                        0,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                for (idx, (&a, &b)) in dx1_32
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .zip(dx4_32.as_slice::<f32>().unwrap())
                    .enumerate()
                {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "long contiguous f32 vjp outer={outer} log={log} masked={masked} idx={idx}"
                    );
                }

                let ref_dx32 = ref_vjp_nd(
                    &shape_c,
                    0,
                    &ref_y32,
                    &dy_f32_as_f64,
                    masked.then_some(&m_c[..]),
                    log,
                );
                for (idx, (&g, &w)) in dx1_32
                    .as_slice::<f32>()
                    .unwrap()
                    .iter()
                    .zip(&ref_dx32)
                    .enumerate()
                {
                    if masked && !m_c[idx] {
                        assert_eq!(g.to_bits(), 0.0_f32.to_bits());
                    } else {
                        assert!(
                            (f64::from(g) - w).abs() < 2e-4,
                            "long contiguous f32 vjp outer={outer} log={log} masked={masked}: {g} vs {w}"
                        );
                    }
                }
            }
        }
    }

    // Tiled long row (narrow `inner = 4`): shape [4, 40_000], axis = 1, f64 & f32, all four forms,
    // forward and VJP, exercising `strided_nn::row`'s split-tiled path at 4 threads.
    let shape_t = [4, long_len];
    let n_t = 4 * long_len;
    let x_t64: Vec<f64> = (0..n_t).map(|i| ((i % 89) as f64) * 0.04 - 1.5).collect();
    let dy_t64: Vec<f64> = (0..n_t).map(|i| ((i % 37) as f64) * 0.03 - 0.5).collect();
    let x_t32: Vec<f32> = x_t64.iter().map(|&v| v as f32).collect();
    let dy_t32: Vec<f32> = dy_t64.iter().map(|&v| v as f32).collect();
    let x_t32_as_f64: Vec<f64> = x_t32.iter().map(|&v| f64::from(v)).collect();
    let dy_t32_as_f64: Vec<f64> = dy_t32.iter().map(|&v| f64::from(v)).collect();
    let m_t: Vec<bool> = (0..n_t).map(|i| i % 5 != 0).collect();

    let xt_t64 = Tensor::from_vec_col_major(shape_t.to_vec(), x_t64.clone()).unwrap();
    let dyt_t64 = Tensor::from_vec_col_major(shape_t.to_vec(), dy_t64.clone()).unwrap();
    let xt_t32 = Tensor::from_vec_col_major(shape_t.to_vec(), x_t32).unwrap();
    let dyt_t32 = Tensor::from_vec_col_major(shape_t.to_vec(), dy_t32).unwrap();
    let mt_t = Tensor::from_vec_col_major(shape_t.to_vec(), m_t.clone()).unwrap();

    for log in [false, true] {
        for masked in [false, true] {
            let m_read = masked.then(|| TensorRead::from_tensor(&mt_t));

            // f64 tiled long forward & VJP
            let yt1 = serial
                .softmax_row_read(TensorRead::from_tensor(&xt_t64), m_read.clone(), 1, log)
                .unwrap()
                .unwrap();
            let yt4 = pooled
                .softmax_row_read(TensorRead::from_tensor(&xt_t64), m_read.clone(), 1, log)
                .unwrap()
                .unwrap();
            for (idx, (&a, &b)) in yt1
                .as_slice::<f64>()
                .unwrap()
                .iter()
                .zip(yt4.as_slice::<f64>().unwrap())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "long tiled f64 fwd log={log} masked={masked} idx={idx}"
                );
            }
            let ref_yt = ref_forward_nd(&shape_t, 1, &x_t64, masked.then_some(&m_t[..]), log);
            for (g, w) in yt1.as_slice::<f64>().unwrap().iter().zip(&ref_yt) {
                if w.is_infinite() || *w == 0.0 {
                    assert_eq!(g.to_bits(), w.to_bits());
                } else {
                    assert!(
                        (g - w).abs() < 1e-12,
                        "long tiled f64 fwd log={log} masked={masked}: {g} vs {w}"
                    );
                }
            }
            let dxt1 = serial
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&yt1),
                    TensorRead::from_tensor(&dyt_t64),
                    m_read.clone(),
                    1,
                    log,
                )
                .unwrap()
                .unwrap();
            let dxt4 = pooled
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&yt1),
                    TensorRead::from_tensor(&dyt_t64),
                    m_read.clone(),
                    1,
                    log,
                )
                .unwrap()
                .unwrap();
            for (idx, (&a, &b)) in dxt1
                .as_slice::<f64>()
                .unwrap()
                .iter()
                .zip(dxt4.as_slice::<f64>().unwrap())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "long tiled f64 vjp log={log} masked={masked} idx={idx}"
                );
            }
            let ref_dxt = ref_vjp_nd(
                &shape_t,
                1,
                &ref_yt,
                &dy_t64,
                masked.then_some(&m_t[..]),
                log,
            );
            for (g, w) in dxt1.as_slice::<f64>().unwrap().iter().zip(&ref_dxt) {
                assert!(
                    (g - w).abs() < 1e-11,
                    "long tiled f64 vjp log={log} masked={masked}: {g} vs {w}"
                );
            }

            // f32 tiled long forward & VJP
            let yt1_32 = serial
                .softmax_row_read(TensorRead::from_tensor(&xt_t32), m_read.clone(), 1, log)
                .unwrap()
                .unwrap();
            let yt4_32 = pooled
                .softmax_row_read(TensorRead::from_tensor(&xt_t32), m_read.clone(), 1, log)
                .unwrap()
                .unwrap();
            for (idx, (&a, &b)) in yt1_32
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(yt4_32.as_slice::<f32>().unwrap())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "long tiled f32 fwd log={log} masked={masked} idx={idx}"
                );
            }
            let ref_yt32 =
                ref_forward_nd(&shape_t, 1, &x_t32_as_f64, masked.then_some(&m_t[..]), log);
            for (idx, (&g, &w)) in yt1_32
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(&ref_yt32)
                .enumerate()
            {
                if masked && !m_t[idx] {
                    let expected_masked = if log { f32::NEG_INFINITY } else { 0.0_f32 };
                    assert_eq!(g.to_bits(), expected_masked.to_bits());
                } else {
                    assert!(
                        (f64::from(g) - w).abs() < 2e-5,
                        "long tiled f32 fwd log={log} masked={masked}: {g} vs {w}"
                    );
                }
            }
            let dxt1_32 = serial
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&yt1_32),
                    TensorRead::from_tensor(&dyt_t32),
                    m_read.clone(),
                    1,
                    log,
                )
                .unwrap()
                .unwrap();
            let dxt4_32 = pooled
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&yt1_32),
                    TensorRead::from_tensor(&dyt_t32),
                    m_read,
                    1,
                    log,
                )
                .unwrap()
                .unwrap();
            for (idx, (&a, &b)) in dxt1_32
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(dxt4_32.as_slice::<f32>().unwrap())
                .enumerate()
            {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "long tiled f32 vjp log={log} masked={masked} idx={idx}"
                );
            }
            let ref_dxt32 = ref_vjp_nd(
                &shape_t,
                1,
                &ref_yt32,
                &dy_t32_as_f64,
                masked.then_some(&m_t[..]),
                log,
            );
            for (idx, (&g, &w)) in dxt1_32
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(&ref_dxt32)
                .enumerate()
            {
                if masked && !m_t[idx] {
                    assert_eq!(g.to_bits(), 0.0_f32.to_bits());
                } else {
                    assert!(
                        (f64::from(g) - w).abs() < 2e-4,
                        "long tiled f32 vjp log={log} masked={masked}: {g} vs {w}"
                    );
                }
            }
        }
    }
}

#[test]
fn softmax_row_short_f64_forward_is_accurate_and_thread_count_invariant() {
    // Both short-row schedules delegated to `strided-nn`: contiguous (axis 0) and tiled (axis 1),
    // in every form, with a full mask and with masks broadcast along either axis.
    let shape = [300, 129];
    let n = 300 * 129;
    let x: Vec<f64> = (0..n).map(|i| (f64::from(i) * 0.37).sin() * 30.0).collect();
    let xt = Tensor::from_vec_col_major(shape.to_vec(), x.clone()).unwrap();
    let masks = [vec![300, 129], vec![300, 1], vec![1, 129]].map(|m_shape| {
        let kept: Vec<bool> = (0..m_shape.iter().product::<usize>())
            .map(|i| i % 5 != 0)
            .collect();
        let full = expand_mask(&shape, &m_shape, &kept);
        (Tensor::from_vec_col_major(m_shape, kept).unwrap(), full)
    });
    let mut serial = cpu_engine(1).unwrap();
    let mut pooled = cpu_engine(4).unwrap();
    assert_eq!(serial.num_threads(), 1);
    assert_eq!(pooled.num_threads(), 4);
    for axis in [0, 1] {
        assert!(!is_long_contiguous_row::<f64>(shape[axis]) && shape[axis] <= LONG_ROW_CHUNK_ELEMS);
        for log in [false, true] {
            for mask in std::iter::once(None).chain(masks.iter().map(Some)) {
                let case = format!(
                    "axis={axis} log={log} mask={:?}",
                    mask.map(|(t, _)| t.shape())
                );
                let run = |engine: &mut crate::CpuEngine| {
                    let mask = mask.map(|(t, _)| TensorRead::from_tensor(t));
                    engine
                        .softmax_row_read(TensorRead::from_tensor(&xt), mask, axis, log)
                        .unwrap()
                        .unwrap()
                };
                let (y1, y4) = (run(&mut serial), run(&mut pooled));
                let y1 = y1.as_slice::<f64>().unwrap();
                assert_eq!(y1, y4.as_slice::<f64>().unwrap(), "{case}");
                let want = ref_forward_nd(&shape, axis, &x, mask.map(|(_, m)| &m[..]), log);
                let mut worst = 0.0_f64;
                for (&g, &w) in y1.iter().zip(&want) {
                    if w == 0.0 || w.is_infinite() {
                        assert_eq!(g.to_bits(), w.to_bits(), "masked entry, {case}");
                    } else {
                        // A log value near 0 keeps the absolute error of `log(sum)`.
                        let scale = if log { w.abs().max(1.0) } else { w };
                        worst = worst.max(((g - w) / scale).abs());
                    }
                }
                assert!(worst < 1e-14, "{case}: relative error {worst:e}");
            }
        }
    }
}

#[test]
fn softmax_row_masked_f64_nan_rows_keep_masked_entries_and_other_rows() {
    // `[2, 1, 4, 1]` gives a table map over the inner or outer group of every axis.
    let shape = [2_usize, 3, 4, 2];
    let n: usize = shape.iter().product();
    let masks: [(Vec<usize>, Vec<bool>); 2] = [
        (shape.to_vec(), (0..n).map(|i| i % 3 != 0).collect()),
        (
            vec![2, 1, 4, 1],
            vec![true, false, true, true, false, true, true, false],
        ),
    ];
    let mut engine = cpu_engine(1).unwrap();
    for (m_shape, m_data) in &masks {
        let full = expand_mask(&shape, m_shape, m_data);
        // One kept `NaN` and one kept `+inf`: the rows through them are `NaN`, the rest are not.
        let mut x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let kept: Vec<usize> = (0..n).filter(|&i| full[i]).collect();
        x[kept[1]] = f64::NAN;
        x[kept[kept.len() - 2]] = f64::INFINITY;
        let xt = Tensor::from_vec_col_major(shape.to_vec(), x.clone()).unwrap();
        let mt = Tensor::from_vec_col_major(m_shape.clone(), m_data.clone()).unwrap();
        for axis in 0..shape.len() {
            for log in [false, true] {
                let y = engine
                    .softmax_row_read(
                        TensorRead::from_tensor(&xt),
                        Some(TensorRead::from_tensor(&mt)),
                        axis,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                let want = ref_forward_nd(&shape, axis, &x, Some(&full), log);
                let masked_out = if log { f64::NEG_INFINITY } else { 0.0 };
                assert!(want.iter().any(|w| w.is_nan()) && want.iter().any(|w| w.is_finite()));
                for (i, (&g, &w)) in y.as_slice::<f64>().unwrap().iter().zip(&want).enumerate() {
                    let case = format!("m={m_shape:?} axis={axis} log={log} i={i}: {g} vs {w}");
                    if !full[i] {
                        assert_eq!(g.to_bits(), masked_out.to_bits(), "{case}");
                    } else if w.is_nan() {
                        assert!(g.is_nan(), "{case}");
                    } else {
                        assert!((g - w).abs() < 1e-14, "{case}");
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_row_masked_f64_nan_row_restores_j0_and_other_masked_entries() {
    // `restore_masked_in_nan_rows` walks `j` from high to low so `j = 0` (the NaN marker of the
    // row) is still `NaN` when the other masked entries are tested. A row with both `j = 0`
    // masked and a masked `j > 0` must restore both to exact `0` / `-inf`.
    let mut engine = cpu_engine(1).unwrap();
    for (shape, axis) in [([4_usize, 2], 0_usize), ([2_usize, 4], 1_usize)] {
        let inner: usize = shape[..axis].iter().product();
        let axis_len = shape[axis];
        let outer: usize = shape[axis + 1..].iter().product();
        let n: usize = shape.iter().product();
        let idx = |i: usize, j: usize, o: usize| i + inner * (j + axis_len * o);
        let mut mask = vec![true; n];
        mask[idx(0, 0, 0)] = false;
        mask[idx(0, 2, 0)] = false;
        let mut x = vec![0.5_f64; n];
        x[idx(0, 1, 0)] = f64::NAN;
        let xt = Tensor::from_vec_col_major(shape.to_vec(), x).unwrap();
        let mt = Tensor::from_vec_col_major(shape.to_vec(), mask).unwrap();
        for log in [false, true] {
            let y = engine
                .softmax_row_read(
                    TensorRead::from_tensor(&xt),
                    Some(TensorRead::from_tensor(&mt)),
                    axis,
                    log,
                )
                .unwrap()
                .unwrap();
            let y = y.as_slice::<f64>().unwrap();
            let masked_out = if log { f64::NEG_INFINITY } else { 0.0 };
            let case = format!("shape={shape:?} axis={axis} log={log}");
            for j in [0, 2] {
                assert_eq!(
                    y[idx(0, j, 0)].to_bits(),
                    masked_out.to_bits(),
                    "{case} masked j={j}"
                );
            }
            for j in [1, 3] {
                assert!(y[idx(0, j, 0)].is_nan(), "{case} kept j={j}");
            }
            for o in 0..outer {
                for i in 0..inner {
                    if i == 0 && o == 0 {
                        continue;
                    }
                    for j in 0..axis_len {
                        assert!(
                            y[idx(i, j, o)].is_finite(),
                            "{case} other row i={i} o={o} j={j}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_row_short_f32_forward_is_accurate_and_thread_count_invariant() {
    // Both short-row schedules delegated to `strided-nn` for `f32`: contiguous (axis 0) and
    // tiled (axis 1), in every form, with a full mask and with masks broadcast along either axis.
    let shape = [300, 129];
    let n = 300 * 129;
    let x_f64: Vec<f64> = (0..n)
        .map(|i| ((i as f64 * 0.37).sin() * 30.0) as f32 as f64)
        .collect();
    let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
    let xt = Tensor::from_vec_col_major(shape.to_vec(), x_f32).unwrap();
    let masks = [vec![300, 129], vec![300, 1], vec![1, 129]].map(|m_shape| {
        let kept: Vec<bool> = (0..m_shape.iter().product::<usize>())
            .map(|i| i % 5 != 0)
            .collect();
        let full = expand_mask(&shape, &m_shape, &kept);
        (Tensor::from_vec_col_major(m_shape, kept).unwrap(), full)
    });
    let mut serial = cpu_engine(1).unwrap();
    let mut pooled = cpu_engine(4).unwrap();
    assert_eq!(serial.num_threads(), 1);
    assert_eq!(pooled.num_threads(), 4);
    for axis in [0, 1] {
        assert!(!is_long_contiguous_row::<f32>(shape[axis]) && shape[axis] <= LONG_ROW_CHUNK_ELEMS);
        for log in [false, true] {
            for mask in std::iter::once(None).chain(masks.iter().map(Some)) {
                let case = format!(
                    "f32 axis={axis} log={log} mask={:?}",
                    mask.map(|(t, _)| t.shape())
                );
                let run = |engine: &mut crate::CpuEngine| {
                    let mask = mask.map(|(t, _)| TensorRead::from_tensor(t));
                    engine
                        .softmax_row_read(TensorRead::from_tensor(&xt), mask, axis, log)
                        .unwrap()
                        .unwrap()
                };
                let (y1, y4) = (run(&mut serial), run(&mut pooled));
                let y1 = y1.as_slice::<f32>().unwrap();
                let y4 = y4.as_slice::<f32>().unwrap();
                assert_eq!(y1.len(), y4.len(), "{case}");
                for (idx, (&a, &b)) in y1.iter().zip(y4).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{case} idx={idx}");
                }
                let want = ref_forward_nd(&shape, axis, &x_f64, mask.map(|(_, m)| &m[..]), log);
                let mut worst = 0.0_f64;
                for (idx, (&g, &w)) in y1.iter().zip(&want).enumerate() {
                    if mask.is_some_and(|(_, m)| !m[idx]) {
                        let expected_masked = if log { f32::NEG_INFINITY } else { 0.0_f32 };
                        assert_eq!(
                            g.to_bits(),
                            expected_masked.to_bits(),
                            "masked entry, {case}"
                        );
                    } else if w == 0.0 || w.is_infinite() {
                        assert_eq!(g.to_bits(), (w as f32).to_bits(), "edge entry, {case}");
                    } else {
                        let scale = if log { w.abs().max(1.0) } else { w.max(1e-6) };
                        worst = worst.max(((f64::from(g) - w) / scale).abs());
                    }
                }
                assert!(worst < 2e-5, "{case}: relative error {worst:e}");
            }
        }
    }
}

#[test]
fn softmax_row_masked_f32_nan_rows_keep_masked_entries_and_other_rows() {
    // `[2, 1, 4, 1]` gives a table map over the inner or outer group of every axis.
    let shape = [2_usize, 3, 4, 2];
    let n: usize = shape.iter().product();
    let masks: [(Vec<usize>, Vec<bool>); 2] = [
        (shape.to_vec(), (0..n).map(|i| i % 3 != 0).collect()),
        (
            vec![2, 1, 4, 1],
            vec![true, false, true, true, false, true, true, false],
        ),
    ];
    let mut engine = cpu_engine(1).unwrap();
    for (m_shape, m_data) in &masks {
        let full = expand_mask(&shape, m_shape, m_data);
        // One kept `NaN` and one kept `+inf`: the rows through them are `NaN`, the rest are not.
        let mut x: Vec<f32> = (0..n).map(|i| (i as f64 * 0.37).sin() as f32).collect();
        let kept: Vec<usize> = (0..n).filter(|&i| full[i]).collect();
        x[kept[1]] = f32::NAN;
        x[kept[kept.len() - 2]] = f32::INFINITY;
        let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let xt = Tensor::from_vec_col_major(shape.to_vec(), x).unwrap();
        let mt = Tensor::from_vec_col_major(m_shape.clone(), m_data.clone()).unwrap();
        for axis in 0..shape.len() {
            for log in [false, true] {
                let y = engine
                    .softmax_row_read(
                        TensorRead::from_tensor(&xt),
                        Some(TensorRead::from_tensor(&mt)),
                        axis,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                let want = ref_forward_nd(&shape, axis, &x_f64, Some(&full), log);
                let masked_out = if log { f32::NEG_INFINITY } else { 0.0_f32 };
                assert!(want.iter().any(|w| w.is_nan()) && want.iter().any(|w| w.is_finite()));
                for (i, (&g, &w)) in y.as_slice::<f32>().unwrap().iter().zip(&want).enumerate() {
                    let case = format!("f32 m={m_shape:?} axis={axis} log={log} i={i}: {g} vs {w}");
                    if !full[i] {
                        assert_eq!(g.to_bits(), masked_out.to_bits(), "{case}");
                    } else if w.is_nan() {
                        assert!(g.is_nan(), "{case}");
                    } else {
                        assert!((f64::from(g) - w).abs() < 1e-5, "{case}");
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_row_masked_f32_nan_row_restores_j0_and_other_masked_entries() {
    // Same backward-sweep invariant as the `f64` test, for both kept `NaN` and kept `+inf`.
    let mut engine = cpu_engine(1).unwrap();
    for (shape, axis) in [([4_usize, 2], 0_usize), ([2_usize, 4], 1_usize)] {
        let inner: usize = shape[..axis].iter().product();
        let axis_len = shape[axis];
        let outer: usize = shape[axis + 1..].iter().product();
        let n: usize = shape.iter().product();
        let idx = |i: usize, j: usize, o: usize| i + inner * (j + axis_len * o);
        let mut mask = vec![true; n];
        mask[idx(0, 0, 0)] = false;
        mask[idx(0, 2, 0)] = false;
        let mt = Tensor::from_vec_col_major(shape.to_vec(), mask).unwrap();
        for nonfinite in [f32::NAN, f32::INFINITY] {
            let mut x = vec![0.5_f32; n];
            x[idx(0, 1, 0)] = nonfinite;
            let xt = Tensor::from_vec_col_major(shape.to_vec(), x).unwrap();
            for log in [false, true] {
                let y = engine
                    .softmax_row_read(
                        TensorRead::from_tensor(&xt),
                        Some(TensorRead::from_tensor(&mt)),
                        axis,
                        log,
                    )
                    .unwrap()
                    .unwrap();
                let y = y.as_slice::<f32>().unwrap();
                let masked_out = if log { f32::NEG_INFINITY } else { 0.0_f32 };
                let case =
                    format!("f32 shape={shape:?} axis={axis} log={log} nonfinite={nonfinite}");
                for j in [0, 2] {
                    assert_eq!(
                        y[idx(0, j, 0)].to_bits(),
                        masked_out.to_bits(),
                        "{case} masked j={j}"
                    );
                }
                for j in [1, 3] {
                    assert!(y[idx(0, j, 0)].is_nan(), "{case} kept j={j}");
                }
                for o in 0..outer {
                    for i in 0..inner {
                        if i == 0 && o == 0 {
                            continue;
                        }
                        for j in 0..axis_len {
                            assert!(
                                y[idx(i, j, o)].is_finite(),
                                "{case} other row i={i} o={o} j={j}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_row_short_f32_preserves_small_terms() {
    // Issue #3474: short contiguous (8192 <= 32 KiB) and short tiled (16384 <= LONG_ROW_CHUNK_ELEMS)
    // `f32` forwards must accumulate the row sum in `f64` so individually small terms (-17) are
    // not rounded away against the leading 0.0 entry.
    let mut engine = cpu_engine(1).unwrap();
    for (shape, axis) in [(vec![8_192, 1], 0_usize), (vec![2, 16_384], 1_usize)] {
        assert!(if axis == 0 {
            !is_long_contiguous_row::<f32>(shape[axis])
        } else {
            shape[axis] <= LONG_ROW_CHUNK_ELEMS
        });
        let inner: usize = shape[..axis].iter().product();
        let n: usize = shape.iter().product();
        let mut values = vec![-17.0_f64; n];
        values[..inner].fill(0.0);
        let x =
            Tensor::from_vec_col_major(shape.clone(), values.iter().map(|&v| v as f32).collect())
                .unwrap();
        let mask = Tensor::from_vec_col_major(shape.clone(), vec![true; n]).unwrap();
        for (log, masked) in [(true, false), (false, true), (true, true)] {
            let expected = ref_forward_nd(&shape, axis, &values, None, log);
            let m_read = masked.then(|| TensorRead::from_tensor(&mask));
            let y = engine
                .softmax_row_read(TensorRead::from_tensor(&x), m_read, axis, log)
                .unwrap()
                .unwrap();
            let got = y.as_slice::<f32>().unwrap();
            // Check the leading `0.0` entries specifically: narrowing the `f64` sum (~1.0) to `f32`
            // before `ln`/`1/sum` has ~0.5 ULP (~6e-8) error, whereas summing in `f32` loses 4.2e-5
            // (contiguous 8192) or rounds completely to 0 (6.8e-4 error, tiled 16384).
            for i in 0..inner {
                let reference = expected[i];
                let tolerance = 5e-7;
                assert!(
                    (f64::from(got[i]) - reference).abs() <= tolerance,
                    "shape={shape:?} axis={axis} log={log} masked={masked} i={i}: {} != {reference}",
                    got[i]
                );
            }
        }
    }
}

#[test]
fn softmax_row_short_row_forward_propagates_error_and_uses_uninit_pool_scratch() {
    // `PooledScratch::acquire_with_capacity` reuses a pooled allocation with `len == 0`
    // without zero-filling, and returns it to the pool on drop.
    let mut pool = BufferPool::new();
    let seeded = vec![42.0_f64; 16];
    let seeded_ptr = seeded.as_ptr();
    <f64 as PoolScalar>::pool_release(&mut pool, seeded);
    assert_eq!(pool.len(), 1);
    {
        let scratch = PooledScratch::<f64>::acquire_with_capacity(&mut pool, 16);
        assert!(scratch.buf.is_empty());
        assert!(scratch.buf.capacity() >= 16);
        assert_eq!(scratch.buf.as_ptr(), seeded_ptr);
    }
    assert_eq!(pool.len(), 1);

    // Provider errors on both `f64` and `f32` propagate with their `SoftmaxError` source
    // before the pooled output is marked initialized, returning both buffers to the pool.
    let shape = [4, 2];
    let axis_shape = AxisShape {
        inner: 1,
        axis_len: 4,
        outer: 2,
    };

    let err_f64 = <f64 as SoftmaxFloat>::forward(
        &mut pool,
        &shape,
        axis_shape,
        &[1.0; 3],
        None,
        false,
        Exec::serial(),
    )
    .expect_err("mismatched f64 input length must return a provider error");
    match err_f64 {
        Error::BackendSource { op, source } => {
            assert_eq!(op, "softmax");
            assert_eq!(
                source.downcast_ref::<SoftmaxError>(),
                Some(&SoftmaxError::ShapeMismatch {
                    expected: 8,
                    got: 3,
                })
            );
        }
        other => panic!("expected Error::BackendSource, got {other:?}"),
    }
    assert!(pool.len() >= 2);

    for log in [false, true] {
        let err_f32 = <f32 as SoftmaxFloat>::forward(
            &mut pool,
            &shape,
            axis_shape,
            &[1.0; 3],
            None,
            log,
            Exec::serial(),
        )
        .expect_err("mismatched f32 input length must return a provider error");
        match err_f32 {
            Error::BackendSource { op, source } => {
                assert_eq!(op, "softmax");
                assert_eq!(
                    source.downcast_ref::<SoftmaxError>(),
                    Some(&SoftmaxError::ShapeMismatch {
                        expected: 8,
                        got: 3,
                    })
                );
            }
            other => panic!("expected Error::BackendSource, got {other:?}"),
        }
    }
}

#[test]
fn softmax_row_masked_outputs_stay_exact_when_a_retained_value_is_nonfinite() {
    let mut serial = cpu_engine(1).unwrap();
    let mut pooled = cpu_engine(4).unwrap();
    for (shape, axis) in [
        (vec![3], 0),
        (vec![40_000], 0),
        (vec![2, 3], 1),
        (vec![2, 40_000], 1),
    ] {
        let inner: usize = shape[..axis].iter().product();
        let len: usize = shape.iter().product();
        for nonfinite in [f64::NAN, f64::INFINITY] {
            let mut values = vec![1.0_f64; len];
            values[0] = nonfinite;
            values[inner] = f64::NEG_INFINITY;
            let mut kept = vec![true; len];
            kept[inner] = false;
            let x64 = Tensor::from_vec_col_major(shape.clone(), values.clone()).unwrap();
            let x32 = Tensor::from_vec_col_major(
                shape.clone(),
                values.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            )
            .unwrap();
            let mask = Tensor::from_vec_col_major(shape.clone(), kept).unwrap();
            for log in [false, true] {
                for engine in [&mut serial, &mut pooled] {
                    let y64 = engine
                        .softmax_row_read(
                            TensorRead::from_tensor(&x64),
                            Some(TensorRead::from_tensor(&mask)),
                            axis,
                            log,
                        )
                        .unwrap()
                        .unwrap();
                    let y64 = y64.as_slice::<f64>().unwrap();
                    assert!(y64[0].is_nan());
                    let sentinel64 = if log { f64::NEG_INFINITY } else { 0.0 };
                    assert_eq!(y64[inner].to_bits(), sentinel64.to_bits());

                    let y32 = engine
                        .softmax_row_read(
                            TensorRead::from_tensor(&x32),
                            Some(TensorRead::from_tensor(&mask)),
                            axis,
                            log,
                        )
                        .unwrap()
                        .unwrap();
                    let y32 = y32.as_slice::<f32>().unwrap();
                    assert!(y32[0].is_nan());
                    let sentinel32 = if log { f32::NEG_INFINITY } else { 0.0 };
                    assert_eq!(y32[inner].to_bits(), sentinel32.to_bits());
                }
            }
        }
    }
}

#[test]
fn softmax_row_f32_short_axis_routing_boundary() {
    // Pin which kernel runs across the contiguous (8192 / 8193) and tiled (16384 / 16385)
    // boundaries of `uses_f32_short_axis_forward` (`softmax_axis_f32` vs `softmax_row_forward`).
    let mut engine = cpu_engine(1).unwrap();
    for (axis, boundary) in [
        (0_usize, SHORT_ROW_BYTES / 4),
        (1_usize, LONG_ROW_CHUNK_ELEMS),
    ] {
        for (axis_len, expect_short_axis) in [(boundary, true), (boundary + 1, false)] {
            let shape = if axis == 0 {
                vec![axis_len, 1]
            } else {
                vec![2, axis_len]
            };
            let axis_shape = AxisShape {
                inner: if axis == 0 { 1 } else { 2 },
                axis_len,
                outer: 1,
            };
            assert_eq!(
                uses_f32_short_axis_forward(axis_shape, false, false),
                expect_short_axis
            );
            assert!(!uses_f32_short_axis_forward(axis_shape, true, false));
            assert!(!uses_f32_short_axis_forward(axis_shape, false, true));

            let n: usize = shape.iter().product();
            let input: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.05 - 2.0).collect();
            let x = Tensor::from_vec_col_major(shape.clone(), input.clone()).unwrap();
            let actual = engine
                .softmax_row_read(TensorRead::from_tensor(&x), None, axis, false)
                .unwrap()
                .unwrap();
            let actual = actual.as_slice::<f32>().unwrap();

            let mut expected_axis = vec![std::mem::MaybeUninit::<f32>::uninit(); n];
            let axis_scratch_len = strided_nn::softmax_axis_scratch_len::<f32>(axis_shape, 1);
            let mut axis_scratch = vec![0.0_f32; axis_scratch_len];
            strided_nn::softmax_axis_f32(
                axis_shape,
                &input,
                &mut expected_axis,
                &mut axis_scratch,
                Exec::serial(),
            )
            .unwrap();

            let mut expected_row = vec![std::mem::MaybeUninit::<f32>::uninit(); n];
            let spec = strided_nn::row::SoftmaxRow { log: false };
            let row_scratch_len = strided_nn::row::softmax_row_scratch_len::<f32>(
                spec,
                axis_shape,
                strided_nn::row::SoftmaxEntry::Forward,
                1,
            );
            let mut row_scratch = vec![std::mem::MaybeUninit::<f32>::uninit(); row_scratch_len];
            strided_nn::row::softmax_row_forward(
                spec,
                axis_shape,
                &input,
                None,
                &mut expected_row,
                &mut row_scratch,
                Exec::serial(),
            )
            .unwrap();

            let mut kernels_differ = false;
            for (i, ((&got, a), r)) in actual
                .iter()
                .zip(&expected_axis)
                .zip(&expected_row)
                .enumerate()
            {
                // SAFETY: both `strided_nn` calls succeeded and initialized every output element.
                let a = unsafe { a.assume_init() };
                let r = unsafe { r.assume_init() };
                if a.to_bits() != r.to_bits() {
                    kernels_differ = true;
                }
                let want = if expect_short_axis { a } else { r };
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "axis={axis} axis_len={axis_len} expect_short_axis={expect_short_axis} idx={i}"
                );
            }
            assert!(
                kernels_differ,
                "expected softmax_axis_f32 and softmax_row_forward to be distinguishable at axis={axis} axis_len={axis_len}"
            );
        }
    }
}

#[test]
fn softmax_row_long_f32_preserves_small_terms() {
    let mut serial = cpu_engine(1).unwrap();
    let mut pooled = cpu_engine(4).unwrap();
    // Provisional absolute limit for the leading (maximum) `log = true` entry in long `f32`
    // rows: `strided_nn 0.19.7` accumulates the row sum in `f64` but narrows that sum to `f32`
    // before `ln`, losing up to ~0.5 ULP around `sum ~= 1.0`. Observed worst absolute errors on
    // `[100_001, 1]` (axis 0) and `[2, 100_001]` (axis 1), both unmasked and masked:
    // - `low = -17.0`: `actual = -4.1313544e-3`, exact = `-4.1313918e-3`, worst abs err = `3.737e-8`.
    // - `low = -30.0`: `actual = 0.0` (the `f64` sum narrows to `1.0_f32` before `ln`, so
    //   `ln(1.0_f32) = 0.0`), exact = `-9.348078e-9`, worst abs err = `9.348e-9`.
    // Provisional pending the owner's decision on whether `strided-rs` computes `ln` of the
    // `f64` sum directly. Every `log = false` entry and every non-leading `log = true` entry
    // keeps the original `2e-7 * max(|ref|, 1e-6)` limit.
    const PROVISIONAL_LOG_LEADING_ABS_LIMIT: f64 = 5e-8;

    for low in [-17.0_f64, -30.0_f64] {
        for (shape, axis) in [(vec![100_001, 1], 0_usize), (vec![2, 100_001], 1_usize)] {
            let inner: usize = shape[..axis].iter().product();
            let len: usize = shape.iter().product();
            let mut values = vec![low; len];
            values[..inner].fill(0.0);
            let x = Tensor::from_vec_col_major(
                shape.clone(),
                values.iter().map(|&v| v as f32).collect(),
            )
            .unwrap();
            let mask = Tensor::from_vec_col_major(shape.clone(), vec![true; len]).unwrap();
            for log in [false, true] {
                for masked in [false, true] {
                    let expected = ref_forward_nd(&shape, axis, &values, None, log);
                    let m_read = masked.then(|| TensorRead::from_tensor(&mask));
                    let y1 = serial
                        .softmax_row_read(TensorRead::from_tensor(&x), m_read.clone(), axis, log)
                        .unwrap()
                        .unwrap();
                    let y4 = pooled
                        .softmax_row_read(TensorRead::from_tensor(&x), m_read, axis, log)
                        .unwrap()
                        .unwrap();
                    let got1 = y1.as_slice::<f32>().unwrap();
                    let got4 = y4.as_slice::<f32>().unwrap();
                    for (i, (&a, &b)) in got1.iter().zip(got4).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "low={low} shape={shape:?} axis={axis} log={log} masked={masked} idx={i}"
                        );
                    }
                    for (i, (&actual, reference)) in got1.iter().zip(expected).enumerate() {
                        let abs_err = (f64::from(actual) - reference).abs();
                        if log && i < inner {
                            assert!(
                                abs_err <= PROVISIONAL_LOG_LEADING_ABS_LIMIT,
                                "low={low} shape={shape:?} axis={axis} log={log} masked={masked} \
                                 leading index {i}: actual={actual:e} ref={reference:e} abs_err={abs_err:e}"
                            );
                        } else {
                            if !log {
                                assert!(
                                    actual > 0.0,
                                    "low={low} shape={shape:?} axis={axis} masked={masked} \
                                     index {i}: expected non-zero softmax output, got {actual:e} (ref={reference:e})"
                                );
                            }
                            let tolerance = 2e-7 * reference.abs().max(1e-6);
                            assert!(
                                abs_err <= tolerance,
                                "low={low} shape={shape:?} axis={axis} log={log} masked={masked} \
                                 index {i}: actual={actual:e} ref={reference:e} abs_err={abs_err:e} tol={tolerance:e}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn softmax_row_tiled_f32_vjp_widens_cancelling_sums() {
    // Column-major [2, 4] gives each tiled axis-1 row a stride of two.
    // At 2^24 the f32 spacing is 2, so ties-to-even rounds 2^24 + 1 back
    // to 2^24. Subtracting 2^24 leaves 0 in f32 but exactly 1 in f64.
    let shape = vec![2, 4];
    let big = 16_777_216.0_f32;
    let dy = vec![big, big, 1.0, 1.0, -big, -big, 0.0, 0.0];
    for i in 0..shape[0] {
        let row = dy[i..].iter().step_by(shape[0]).copied();
        assert_eq!(row.clone().fold(0.0_f32, |s, v| s + v), 0.0);
        assert_eq!(row.map(f64::from).sum::<f64>(), 1.0);
    }
    let dy_t = Tensor::from_vec_col_major(shape.clone(), dy.clone()).unwrap();
    let mask = Tensor::from_vec_col_major(shape.clone(), vec![true; 8]).unwrap();
    let mut engine = cpu_engine(1).unwrap();

    for log in [false, true] {
        let y_row = if log { 0.25_f32.ln() } else { 0.25_f32 };
        let y: Vec<f32> = vec![y_row, y_row, y_row, y_row, y_row, y_row, y_row, y_row];
        let y_t = Tensor::from_vec_col_major(shape.clone(), y.clone()).unwrap();
        for masked in [false, true] {
            let m_read = masked.then(|| TensorRead::from_tensor(&mask));
            let dx = engine
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&y_t),
                    TensorRead::from_tensor(&dy_t),
                    m_read,
                    1,
                    log,
                )
                .unwrap()
                .unwrap();
            let expected = ref_vjp_nd(
                &shape,
                1,
                &y.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                &dy.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                None,
                log,
            );
            let actual = dx.as_slice::<f32>().unwrap();
            // The large gradients (e.g. 2^22 - 1/16) cannot be represented in f32.
            // Require exact rounding, and check the small gradients against f64 directly.
            for (i, (&g, &w)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    g, w as f32,
                    "tiled f32 vjp log={log} masked={masked} index {i}"
                );
                if dy[i].abs() <= 1.0 {
                    assert!(
                        (f64::from(g) - w).abs() < 1e-7,
                        "tiled f32 vjp log={log} masked={masked} index {i}: {g} vs {w}"
                    );
                }
            }
        }
    }
}

#[test]
fn softmax_row_log_vjp_f32_narrows_only_after_subtraction() {
    // The row sum 2^24 + 1 would round down in f32, erasing the 1/4
    // correction from every gradient. Exercise both delegated layouts.
    let mut pool = BufferPool::new();
    for inner in [1, 2] {
        let shape = [inner, 4];
        let y = vec![0.25_f32.ln(); 4 * inner];
        let mut dy = vec![4_194_304.0_f32; 4 * inner];
        dy[..inner].fill(4_194_305.0);
        let dx =
            super::softmax_row_vjp_typed(&mut pool, &shape, 1, &y, &dy, None, true, Exec::serial())
                .unwrap();
        let dx = dx.as_slice::<f32>().unwrap();
        assert_eq!(&dx[..inner], &[0.75; 2][..inner]);
        assert_eq!(&dx[inner..], &[-0.25; 6][..3 * inner]);
    }
}

#[test]
fn softmax_row_vjp_preserves_provider_error_and_recycles_buffers() {
    let mut pool = BufferPool::new();
    let err = super::softmax_row_vjp_typed(
        &mut pool,
        &[2, 4],
        1,
        &[0.25_f64; 8],
        &[1.0; 7],
        None,
        false,
        Exec::serial(),
    )
    .expect_err("short cotangent must reach the tiled VJP length check");
    let Error::BackendSource { op, source } = err else {
        panic!("expected a VJP backend source, got {err:?}");
    };
    assert_eq!(op, "softmax_row_vjp");
    assert_eq!(
        source.downcast_ref::<SoftmaxError>(),
        Some(&SoftmaxError::ShapeMismatch {
            expected: 8,
            got: 7
        })
    );
    assert_eq!(
        pool.len(),
        2,
        "scratch and uninitialized output must return to the pool"
    );
}

#[test]
fn softmax_row_contiguous_short_f32_vjp_widens_cancelling_sums() {
    // Axis 0 with shape [4, 2] routes to the contiguous short-row VJP. Cotangents cancel
    // when summed sequentially in f32 (2^24 + 1 - 2^24 loses the 1); the f64 reduction keeps it.
    let shape = vec![4, 2];
    let row_dy = [16_777_216.0_f32, 1.0, -16_777_216.0, 0.0];
    let dy: Vec<f32> = row_dy.iter().copied().chain(row_dy).collect();
    let dy_t = Tensor::from_vec_col_major(shape.clone(), dy).unwrap();
    let mask = Tensor::from_vec_col_major(shape.clone(), vec![true; 8]).unwrap();
    let mut engine = cpu_engine(1).unwrap();

    for log in [false, true] {
        let y_row = if log { 0.25_f32.ln() } else { 0.25_f32 };
        let y_t = Tensor::from_vec_col_major(shape.clone(), vec![y_row; 8]).unwrap();
        let expected_last = if log { -0.25_f32 } else { -0.0625_f32 };
        for masked in [false, true] {
            let m_read = masked.then(|| TensorRead::from_tensor(&mask));
            let dx = engine
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&y_t),
                    TensorRead::from_tensor(&dy_t),
                    m_read,
                    0,
                    log,
                )
                .unwrap()
                .unwrap();
            let actual = dx.as_slice::<f32>().unwrap();
            assert_eq!(actual[3], expected_last, "log={log} masked={masked}");
            assert_eq!(actual[7], expected_last, "log={log} masked={masked}");
        }
    }
}

#[test]
fn softmax_row_contiguous_long_f32_vjp_widens_cancelling_sums() {
    // Contiguous long row (`40_000 * 4 = 160 KiB > 128 KiB = ROW_SPLIT_MIN_BYTES`) with
    // cancelling terms across separate 32 KiB chunks (`2^24` in chunk 0, `1.0` in chunk 0,
    // `-2^24` in chunk 2) so both single-thread and split-row multi-thread VJP must widen
    // chunk sums and cross-chunk merges to `f64`.
    let axis_len = 40_000;
    let shape = vec![axis_len, 2];
    let mut dy = vec![0.0_f32; axis_len * 2];
    for o in 0..2 {
        let base = o * axis_len;
        dy[base] = 16_777_216.0_f32;
        dy[base + 1] = 1.0_f32;
        dy[base + 20_000] = -16_777_216.0_f32;
    }
    let dy_t = Tensor::from_vec_col_major(shape.clone(), dy).unwrap();
    let mask = Tensor::from_vec_col_major(shape.clone(), vec![true; axis_len * 2]).unwrap();
    let mut serial = cpu_engine(1).unwrap();
    let mut pooled = cpu_engine(4).unwrap();

    for log in [false, true] {
        let y_row = if log { 0.25_f32.ln() } else { 0.25_f32 };
        let y_t = Tensor::from_vec_col_major(shape.clone(), vec![y_row; axis_len * 2]).unwrap();
        let expected_zero_dy = if log { -0.25_f32 } else { -0.0625_f32 };
        for masked in [false, true] {
            let m_read = masked.then(|| TensorRead::from_tensor(&mask));
            let dx1 = serial
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&y_t),
                    TensorRead::from_tensor(&dy_t),
                    m_read.clone(),
                    0,
                    log,
                )
                .unwrap()
                .unwrap();
            let dx4 = pooled
                .softmax_row_vjp_read(
                    TensorRead::from_tensor(&y_t),
                    TensorRead::from_tensor(&dy_t),
                    m_read,
                    0,
                    log,
                )
                .unwrap()
                .unwrap();
            let a1 = dx1.as_slice::<f32>().unwrap();
            let a4 = dx4.as_slice::<f32>().unwrap();
            for (idx, (&u, &v)) in a1.iter().zip(a4).enumerate() {
                assert_eq!(
                    u.to_bits(),
                    v.to_bits(),
                    "log={log} masked={masked} idx={idx}"
                );
            }
            assert_eq!(a1[3], expected_zero_dy, "log={log} masked={masked}");
            assert_eq!(
                a1[axis_len + 3],
                expected_zero_dy,
                "log={log} masked={masked}"
            );
        }
    }
}

#[test]
fn softmax_row_empty_axes_and_validation_errors() {
    let mut engine = cpu_engine(1).unwrap();

    // Empty axes return empty tensors cleanly.
    for (shape, axis) in [(vec![0, 3], 0), (vec![3, 0], 1), (vec![2, 0, 3], 1)] {
        let empty = Tensor::from_vec_col_major(shape.clone(), Vec::<f64>::new()).unwrap();
        let y = engine
            .softmax_row_read(TensorRead::from_tensor(&empty), None, axis, false)
            .unwrap()
            .unwrap();
        assert_eq!(y.shape(), shape.as_slice());
        let dx = engine
            .softmax_row_vjp_read(
                TensorRead::from_tensor(&empty),
                TensorRead::from_tensor(&empty),
                None,
                axis,
                true,
            )
            .unwrap()
            .unwrap();
        assert_eq!(dx.shape(), shape.as_slice());
    }

    // Non-real dtype declines with Ok(None).
    let ints = Tensor::from_vec_col_major(vec![3], vec![1_i64, 2, 3]).unwrap();
    assert!(engine
        .softmax_row_read(TensorRead::from_tensor(&ints), None, 0, false)
        .unwrap()
        .is_none());

    // Invalid axis, non-Bool mask, non-broadcastable mask, and VJP shape/dtype mismatch.
    let x = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    assert!(matches!(
        engine.softmax_row_read(TensorRead::from_tensor(&x), None, 2, false),
        Err(Error::Validation { .. })
    ));
    let float_mask = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    assert!(matches!(
        engine.softmax_row_read(
            TensorRead::from_tensor(&x),
            Some(TensorRead::from_tensor(&float_mask)),
            0,
            false
        ),
        Err(Error::Validation { .. })
    ));
    let bad_mask = Tensor::from_vec_col_major(vec![4, 3], vec![true; 12]).unwrap();
    assert!(matches!(
        engine.softmax_row_read(
            TensorRead::from_tensor(&x),
            Some(TensorRead::from_tensor(&bad_mask)),
            0,
            false
        ),
        Err(Error::Validation { .. })
    ));
    let wrong_dy = Tensor::from_vec_col_major(vec![3, 2], vec![1.0_f64; 6]).unwrap();
    assert!(matches!(
        engine.softmax_row_vjp_read(
            TensorRead::from_tensor(&x),
            TensorRead::from_tensor(&wrong_dy),
            None,
            0,
            false
        ),
        Err(Error::Validation { .. })
    ));
}
