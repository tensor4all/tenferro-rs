//! `SessionComposite` driven directly on a `CpuEngine`: the composites the fused CPU
//! kernels answer (sigmoid, softplus, gelu) never reach these routes through the
//! public tensor API, so each route is pinned here with fixed inputs.

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{CompareDir, DType, Tensor, TensorRead};

use super::{run_session_composite, SessionValue};
use crate::composite::{CompositeBinary, CompositeOps, CompositePointwiseOps, CompositeUnary};

fn vector(values: &[f64]) -> Tensor {
    Tensor::from_vec_col_major(vec![values.len()], values.to_vec()).unwrap()
}

fn values(tensor: &Tensor) -> Vec<f64> {
    tensor.as_slice::<f64>().unwrap().to_vec()
}

#[test]
fn unary_primitives_match_their_closed_forms() {
    let x = vector(&[0.0, 1.0]);
    let cases = [
        (CompositeUnary::Neg, [0.0, -1.0]),
        (CompositeUnary::Log1p, [0.0, 2f64.ln()]),
        (CompositeUnary::Tanh, [0.0, 0.761_594_155_955_764_9]),
        (CompositeUnary::Erf, [0.0, 0.842_700_792_949_714_9]),
    ];
    for (op, expected) in cases {
        let mut engine = CpuEngine::serial();
        let out = run_session_composite(&mut engine, |ops| {
            let input = SessionValue::borrowed(TensorRead::from_tensor(&x));
            ops.unary(op, &input)
        })
        .unwrap();
        for (got, want) in values(&out).iter().zip(expected) {
            assert!((got - want).abs() < 1e-12, "{op:?}: {got} vs {want}");
        }
    }
}

#[test]
fn a_constant_on_the_left_is_a_host_scalar_operand_and_reports_its_metadata() {
    let x = vector(&[-1.0, 0.0, 1.0, 2.0]);
    let mut engine = CpuEngine::serial();

    let out = run_session_composite(&mut engine, |ops| {
        let two = ops.scalar(DType::F64, 2.0)?;
        assert_eq!(ops.dtype(&two), DType::F64);
        assert_eq!(ops.shape(&two)?, Vec::<usize>::new());
        let input = SessionValue::borrowed(TensorRead::from_tensor(&x));
        ops.binary(CompositeBinary::Sub, &two, &input)
    })
    .unwrap();
    assert_eq!(values(&out), vec![3.0, 2.0, 1.0, 0.0]);

    let out = run_session_composite(&mut engine, |ops| {
        let ten = ops.scalar(DType::F64, 10.0)?;
        let input = SessionValue::borrowed(TensorRead::from_tensor(&x));
        let zero = ops.scalar(DType::F64, 0.0)?;
        let positive = ops.compare(&input, &zero, CompareDir::Gt)?;
        ops.select(&positive, &ten, &input)
    })
    .unwrap();
    assert_eq!(values(&out), vec![-1.0, 0.0, 10.0, 10.0]);
}

#[test]
fn select_and_maximum_of_two_tensors_take_the_general_route() {
    let x = vector(&[-1.0, 0.0, 1.0, 2.0]);
    let y = vector(&[0.0, 1.0, 0.0, 5.0]);
    let mut engine = CpuEngine::serial();

    let out = run_session_composite(&mut engine, |ops| {
        let (x, y) = (
            SessionValue::borrowed(TensorRead::from_tensor(&x)),
            SessionValue::borrowed(TensorRead::from_tensor(&y)),
        );
        let x_wins = ops.compare(&x, &y, CompareDir::Gt)?;
        ops.select(&x_wins, &x, &y)
    })
    .unwrap();
    assert_eq!(values(&out), vec![0.0, 1.0, 1.0, 5.0]);

    let out = run_session_composite(&mut engine, |ops| {
        let (x, y) = (
            SessionValue::borrowed(TensorRead::from_tensor(&x)),
            SessionValue::borrowed(TensorRead::from_tensor(&y)),
        );
        ops.binary(CompositeBinary::Maximum, &x, &y)
    })
    .unwrap();
    assert_eq!(values(&out), vec![0.0, 1.0, 1.0, 5.0]);
}

#[test]
fn a_constant_broadcast_that_does_not_fit_is_a_shape_error() {
    let mut engine = CpuEngine::serial();
    let result = run_session_composite(&mut engine, |ops| {
        let two = ops.scalar(DType::F64, 2.0)?;
        // A rank-0 constant has no axis to map onto output axis 0.
        ops.broadcast_in_dim(&two, &[3], &[0])
    });
    assert!(result.is_err());
}

#[test]
fn results_that_are_inputs_or_views_are_returned_as_contiguous_tensors() {
    let x = vector(&[1.0, 2.0, 3.0, 4.0]);
    let mut engine = CpuEngine::serial();

    let borrowed = run_session_composite(&mut engine, |_| {
        Ok(SessionValue::borrowed(TensorRead::from_tensor(&x)))
    })
    .unwrap();
    assert_eq!(values(&borrowed), vec![1.0, 2.0, 3.0, 4.0]);

    // An owned result broadcast twice stays a view until it is finished.
    let viewed = run_session_composite(&mut engine, |ops| {
        let input = SessionValue::borrowed(TensorRead::from_tensor(&x));
        let doubled = ops.binary(CompositeBinary::Add, &input, &input)?;
        let once = ops.broadcast_in_dim_owned(doubled, &[4], &[0])?;
        ops.broadcast_in_dim_owned(once, &[4], &[0])
    })
    .unwrap();
    assert_eq!(values(&viewed), vec![2.0, 4.0, 6.0, 8.0]);
}

// The observer's enable flag is process-wide, even though the routes are thread-local.
struct BroadcastObservation {
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl BroadcastObservation {
    fn start() -> Self {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let lock = LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        super::set_broadcast_route_observation(true);
        Self { _lock: lock }
    }
}

impl Drop for BroadcastObservation {
    fn drop(&mut self) {
        super::set_broadcast_route_observation(false);
    }
}

#[test]
fn softmax_composite_fallback_broadcasts_as_a_view() {
    use super::{take_broadcast_routes, BroadcastRoute};

    let x = Tensor::from_vec_col_major(
        vec![2, 4, 2],
        (0..16).map(|index| index as f32 * 0.5 - 3.0).collect(),
    )
    .unwrap();
    let mask = Tensor::from_vec_col_major(vec![1, 2], vec![true, false]).unwrap();
    let mut engine = CpuEngine::serial();

    let observation = BroadcastObservation::start();
    let y = run_session_composite(&mut engine, |ops| {
        let input = SessionValue::borrowed(TensorRead::from_tensor(&x));
        crate::composite::softmax(ops, &input, 1)
    })
    .unwrap();
    let softmax_routes = take_broadcast_routes();
    let masked = run_session_composite(&mut engine, |ops| {
        let input = SessionValue::borrowed(TensorRead::from_tensor(&x));
        let mask_v = SessionValue::borrowed(TensorRead::from_tensor(&mask));
        crate::composite::masked_softmax(ops, &input, &mask_v, 1)
    })
    .unwrap();
    let masked_routes = take_broadcast_routes();
    drop(observation);

    assert_eq!(y.shape(), &[2, 4, 2]);
    assert_eq!(masked.shape(), &[2, 4, 2]);
    assert_eq!(softmax_routes, [BroadcastRoute::View; 2]);
    assert_eq!(
        masked_routes,
        [
            BroadcastRoute::Materializing,
            BroadcastRoute::View,
            BroadcastRoute::View
        ],
    );
}

/// The VJP a backend without a row kernel runs agrees with the CPU row kernel,
/// including a broadcast mask, non-finite masked cotangents and an empty axis.
#[test]
fn softmax_vjp_fallback_matches_the_row_kernel() {
    use tenferro_tensor::Engine;

    let shape = vec![3, 4];
    let x = Tensor::from_vec_col_major(
        shape.clone(),
        (0..12).map(|i| (f64::from(i) * 0.37).sin()).collect(),
    )
    .unwrap();
    let mut dy: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.25 - 1.0).collect();
    let mask = Tensor::from_vec_col_major(vec![3, 1], vec![true, false, true]).unwrap();
    fn read(tensor: &Tensor) -> TensorRead<'_> {
        TensorRead::from_tensor(tensor)
    }
    let mut engine = CpuEngine::serial();
    for masked in [false, true] {
        if masked {
            dy[1] = f64::INFINITY;
            dy[4] = f64::NAN;
        }
        let dy = Tensor::from_vec_col_major(shape.clone(), dy.clone()).unwrap();
        for (axis, log) in [(0, false), (0, true), (1, false), (1, true)] {
            let mask_read = || masked.then(|| read(&mask));
            let y = engine
                .softmax_row_read(read(&x), mask_read(), axis, log)
                .unwrap()
                .unwrap();
            let kernel = engine
                .softmax_row_vjp_read(read(&y), read(&dy), mask_read(), axis, log)
                .unwrap()
                .unwrap();
            let fallback = run_session_composite(&mut engine, |ops| {
                let mask = mask_read().map(SessionValue::borrowed);
                crate::composite::softmax_vjp(
                    ops,
                    &SessionValue::borrowed(read(&y)),
                    &SessionValue::borrowed(read(&dy)),
                    mask.as_ref(),
                    axis,
                    log,
                )
            })
            .unwrap();
            for (index, (got, want)) in values(&fallback).iter().zip(values(&kernel)).enumerate() {
                assert!(
                    (got - want).abs() < 1e-14,
                    "axis={axis} log={log} masked={masked} [{index}]: {got} vs {want}"
                );
            }
        }
    }

    let empty = Tensor::from_vec_col_major(vec![2, 0], Vec::<f64>::new()).unwrap();
    let out = run_session_composite(&mut engine, |ops| {
        let value = SessionValue::borrowed(read(&empty));
        crate::composite::softmax_vjp(ops, &value, &value, None, 1, false)
    })
    .unwrap();
    assert_eq!(out.shape(), &[2, 0]);

    let short = vector(&[1.0, 2.0]);
    let ints = Tensor::from_vec_col_major(shape, vec![1_i32; 12]).unwrap();
    for bad in [&short, &ints] {
        run_session_composite(&mut engine, |ops| {
            crate::composite::softmax_vjp(
                ops,
                &SessionValue::borrowed(read(&x)),
                &SessionValue::borrowed(read(bad)),
                None,
                0,
                false,
            )
        })
        .unwrap_err();
    }
}

/// The norm family a backend without a row kernel runs agrees with the CPU row
/// kernels: outputs, statistics and every VJP, on each axis and on an empty one.
#[test]
fn norm_row_fallback_matches_the_row_kernel() {
    use crate::composite::{norm_impl, norm_vjp_bias, norm_vjp_input, norm_vjp_weight};
    use crate::composite::{NormAffine, NormResiduals};
    use tenferro_tensor::backend::{NormRowParams, NormRowStats};
    use tenferro_tensor::Engine;

    fn read(tensor: &Tensor) -> TensorRead<'_> {
        TensorRead::from_tensor(tensor)
    }
    fn wave(shape: &[usize], step: f64) -> Tensor {
        let len = shape.iter().product::<usize>();
        let data = (0..len).map(|i| (i as f64 * step + 0.2).sin()).collect();
        Tensor::from_vec_col_major(shape.to_vec(), data).unwrap()
    }
    let assert_same = |got: &Tensor, want: &Tensor, what: &str| {
        assert_eq!(got.shape(), want.shape(), "{what}");
        for (got, want) in values(got).iter().zip(values(want)) {
            assert!((got - want).abs() < 1e-13, "{what}: {got} vs {want}");
        }
    };
    let mismatched = Tensor::from_vec_col_major(vec![1, 1], vec![1.0]).unwrap();
    let mut engine = CpuEngine::serial();
    let shapes: [(&[usize], usize); 5] = [
        (&[3, 4], 0),
        (&[3, 4], 1),
        (&[2, 3, 2], 1),
        (&[5], 0),
        (&[0, 3], 0),
    ];
    for (shape, axis) in shapes {
        let n = shape[axis];
        let (x, dy) = (wave(shape, 0.37), wave(shape, 0.71));
        let (weight, bias) = (wave(&[n], 0.53), wave(&[n], 0.91));
        for center in [true, false] {
            let what = format!("{shape:?} axis={axis} center={center}");
            let params = NormRowParams {
                axis,
                eps: 1e-5,
                center,
                emit_stats: true,
            };
            let kernel = engine
                .norm_row_read(read(&x), Some(read(&weight)), Some(read(&bias)), params)
                .unwrap()
                .unwrap();
            let mut ops = super::SessionComposite::new(&mut engine);
            let (w, b) = (
                SessionValue::borrowed(read(&weight)),
                SessionValue::borrowed(read(&bias)),
            );
            let affine = NormAffine {
                weight: Some(&w),
                bias: Some(&b),
            };
            let input = SessionValue::borrowed(read(&x));
            let parts =
                norm_impl(&mut ops, "norm", &input, axis, affine, 1e-5, center, true).unwrap();
            let output = ops.finish(parts.output).unwrap();
            let inv = ops.finish(parts.inv.unwrap()).unwrap();
            let mean = parts.mean.map(|mean| ops.finish(mean).unwrap());
            assert_same(&output, &kernel.output, &what);
            assert_same(&inv, kernel.inv.as_ref().unwrap(), &what);
            assert_eq!(mean.is_some(), center);
            if let Some(mean) = &mean {
                assert_same(mean, kernel.mean.as_ref().unwrap(), &what);
            }

            let cotangent = SessionValue::borrowed(read(&dy));
            let mean_value = mean.as_ref().map(|mean| SessionValue::borrowed(read(mean)));
            let inv_value = SessionValue::borrowed(read(&inv));
            let saved = NormResiduals {
                input: &input,
                mean: mean_value.as_ref(),
                inv: &inv_value,
                cotangent: &cotangent,
            };
            let dx = norm_vjp_input(&mut ops, &saved, Some(&w), axis).unwrap();
            let dx = ops.finish(dx).unwrap();
            let dw = norm_vjp_weight(&mut ops, &saved, axis).unwrap();
            let dw = ops.finish(dw).unwrap();
            let db = norm_vjp_bias(&mut ops, &saved, axis).unwrap();
            let db = ops.finish(db).unwrap();
            // A cotangent or a statistic of the wrong shape is refused before any arithmetic.
            if n > 0 {
                let short = SessionValue::borrowed(read(&mismatched));
                let bad_cotangent = NormResiduals {
                    cotangent: &short,
                    ..saved
                };
                assert!(norm_vjp_input(&mut ops, &bad_cotangent, None, axis).is_err());
                let bad_inv = NormResiduals {
                    inv: &short,
                    ..saved
                };
                assert!(norm_vjp_weight(&mut ops, &bad_inv, axis).is_err());
            }

            let stats = || NormRowStats {
                mean: mean.as_ref().map(read),
                inv: read(&inv),
            };
            let want = engine
                .norm_row_vjp_input_read(read(&x), stats(), Some(read(&weight)), read(&dy), axis)
                .unwrap()
                .unwrap();
            assert_same(&dx, &want, &what);
            let want = engine
                .norm_row_vjp_params_read(read(&x), stats(), read(&dy), axis, true, true)
                .unwrap()
                .unwrap();
            assert_same(&dw, want.dweight.as_ref().unwrap(), &what);
            assert_same(&db, want.dbias.as_ref().unwrap(), &what);
        }
    }
}

/// The fallback composite centers the corrected cotangent, like the primitive
/// backward pass, even when a large offset makes the rounded centered row sum
/// nonzero.
#[test]
fn norm_row_fallback_centers_the_corrected_cotangent_on_large_offset_rows() {
    use crate::composite::{norm_impl, norm_vjp_input};
    use crate::composite::{NormAffine, NormResiduals};

    fn read(tensor: &Tensor) -> TensorRead<'_> {
        TensorRead::from_tensor(tensor)
    }
    let base = (1_u64 << 52) as f64;
    let x = Tensor::from_vec_col_major(vec![2], vec![base, base + 1.0]).unwrap();
    let dy = Tensor::from_vec_col_major(vec![2], vec![0.0, 1.0]).unwrap();
    let eps = 1e-5;

    // The primitive backward pass of the same row: mean, centered, variance,
    // rsqrt and multiply, differentiated in scalar f64.
    let mean = (base + (base + 1.0)) / 2.0;
    let centered = [base - mean, base + 1.0 - mean];
    let variance = (centered[0] * centered[0] + centered[1] * centered[1]) / 2.0;
    let inv = 1.0 / (variance + eps).sqrt();
    let mut bar_centered = [0.0 * inv, 1.0 * inv];
    let bar_inv = 0.0 * centered[0] + 1.0 * centered[1];
    let bar_variance = bar_inv * (-0.5 * inv * inv * inv);
    for i in 0..2 {
        bar_centered[i] += bar_variance * centered[i];
    }
    let bar_mean = -(bar_centered[0] + bar_centered[1]);
    let want = [
        bar_centered[0] + bar_mean / 2.0,
        bar_centered[1] + bar_mean / 2.0,
    ];
    assert!(want[0] < 0.0 && want[1] > 0.0, "{want:?}");

    let mut engine = CpuEngine::serial();
    let mut ops = super::SessionComposite::new(&mut engine);
    let input = SessionValue::borrowed(read(&x));
    let parts = norm_impl(
        &mut ops,
        "layer_norm",
        &input,
        0,
        NormAffine {
            weight: None,
            bias: None,
        },
        eps,
        true,
        true,
    )
    .unwrap();
    let _output = ops.finish(parts.output).unwrap();
    let mean_t = ops.finish(parts.mean.unwrap()).unwrap();
    let inv_t = ops.finish(parts.inv.unwrap()).unwrap();
    let cotangent = SessionValue::borrowed(read(&dy));
    let mean_value = SessionValue::borrowed(read(&mean_t));
    let inv_value = SessionValue::borrowed(read(&inv_t));
    let saved = NormResiduals {
        input: &input,
        mean: Some(&mean_value),
        inv: &inv_value,
        cotangent: &cotangent,
    };
    let dx = norm_vjp_input(&mut ops, &saved, None, 0).unwrap();
    let got = values(&ops.finish(dx).unwrap());
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-10 * w.abs(),
            "composite large-offset dx[{i}]: {g} vs primitive {w}"
        );
    }
}

/// The untracked norm composite launches no broadcast kernel: the statistics and
/// the borrowed `weight` and `bias` are all read as views.
#[test]
fn norm_composite_reads_every_broadcast_as_a_view() {
    use super::{take_broadcast_routes, BroadcastRoute};
    use crate::composite::{norm_impl, NormAffine};

    let x = Tensor::from_vec_col_major(vec![2, 3], vec![0.5, -1.0, 2.0, 0.1, 3.0, -0.7]).unwrap();
    let (weight, bias) = (vector(&[2.0, 0.5]), vector(&[1.0, -1.0]));
    let mut engine = CpuEngine::serial();
    for (center, broadcasts) in [(true, 4), (false, 3)] {
        let observation = BroadcastObservation::start();
        run_session_composite(&mut engine, |ops| {
            let input = SessionValue::borrowed(TensorRead::from_tensor(&x));
            let weight = SessionValue::borrowed(TensorRead::from_tensor(&weight));
            let bias = SessionValue::borrowed(TensorRead::from_tensor(&bias));
            let affine = NormAffine {
                weight: Some(&weight),
                bias: Some(&bias),
            };
            Ok(norm_impl(ops, "norm", &input, 0, affine, 1e-5, center, false)?.output)
        })
        .unwrap();
        let routes = take_broadcast_routes();
        drop(observation);
        assert_eq!(
            routes,
            vec![BroadcastRoute::View; broadcasts],
            "center={center}"
        );
    }
}
