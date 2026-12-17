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
