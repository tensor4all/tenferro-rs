//! `SessionComposite` driven directly on a `CpuEngine`: the composites the fused CPU
//! kernels answer (sigmoid, softplus, gelu) never reach these routes through the
//! public tensor API, so each route is pinned here with fixed inputs.

use tenferro_cpu::CpuEngine;
use tenferro_tensor::{CompareDir, DType, Tensor, TensorRead};

use super::{run_session_composite, SessionValue};
use crate::composite::{CompositeBinary, CompositeOps, CompositeUnary};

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

#[test]
fn softmax_composite_fallback_broadcasts_as_a_view() {
    use super::{set_broadcast_route_observation, take_broadcast_routes, BroadcastRoute};

    let x = Tensor::from_vec_col_major(
        vec![2, 4, 2],
        (0..16).map(|index| index as f32 * 0.5 - 3.0).collect(),
    )
    .unwrap();
    let mask = Tensor::from_vec_col_major(vec![1, 2], vec![true, false]).unwrap();
    let mut engine = CpuEngine::serial();

    set_broadcast_route_observation(true);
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
    set_broadcast_route_observation(false);

    assert_eq!(y.shape(), &[2, 4, 2]);
    assert_eq!(masked.shape(), &[2, 4, 2]);
    assert!(
        !softmax_routes.is_empty(),
        "the softmax composite broadcasts the reduced maximum and ratio back"
    );
    assert!(
        softmax_routes
            .iter()
            .all(|route| *route == BroadcastRoute::View),
        "every softmax composite broadcast must be a metadata view, got {softmax_routes:?}"
    );
    assert_eq!(
        masked_routes
            .iter()
            .filter(|route| **route == BroadcastRoute::Materializing)
            .count(),
        1,
        "the mask broadcast is the one materializing route, got {masked_routes:?}"
    );
    assert!(
        masked_routes.contains(&BroadcastRoute::View),
        "the masked form still takes the view route for its reduced operands"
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
