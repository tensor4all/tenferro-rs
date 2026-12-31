#![cfg(feature = "autodiff")]

use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use tenferro_linalg::{
    Eig, Eigh, FullPivLu, Lu, NormOptions, NormOrd, Qr, Svd, TriangularSolveOptions,
};
use tenferro_tensor::AxisVec;

use tenferro_ad::AdContext;
use tenferro_linalg::TracedLinalgOps;
use tenferro_runtime::{
    DType, Error, GraphCompiler, StdTensorOp, Tensor, TraceContext, TracedTensor,
};
use tenferro_tensor::{Error as TensorError, TypedTensor};

use super::support;

fn f64_tensor(shape: Vec<usize>, data: Vec<f64>) -> Tensor {
    Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn c64_tensor(shape: Vec<usize>, data: Vec<num_complex::Complex64>) -> Tensor {
    Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(shape, data).unwrap(),
    )
}

fn get_f64_data(tensor: &Tensor) -> &[f64] {
    tensor.as_slice::<f64>().unwrap()
}

fn get_c64_data(tensor: &Tensor) -> &[num_complex::Complex64] {
    tensor.as_slice::<num_complex::Complex64>().unwrap()
}

fn eval(output: &TracedTensor) -> Tensor {
    eval_many(&[output]).remove(0)
}

fn eval_many(outputs: &[&TracedTensor]) -> Vec<Tensor> {
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(outputs, &[]).unwrap();
    support::run_all(&program, &[]).unwrap()
}

fn reduce_all(tensor: &TracedTensor) -> TracedTensor {
    let axes: Vec<usize> = (0..tensor.rank()).collect();
    tensor
        .reduce_sum(Some(&axes.iter().map(|&a| a as isize).collect::<Vec<_>>()))
        .unwrap()
}

/// Operations of the output's frozen program, in semantic order.
fn frozen_ops(tensor: &TracedTensor) -> Vec<StdTensorOp> {
    tensor
        .context()
        .frozen_snapshot(&[tensor.trace_value()])
        .expect("snapshot the traced output")
        .program
        .operations()
        .map(|operation| match operation.op() {
            tenferro_runtime::program::SemanticOpRef::Core(op) => StdTensorOp::from(op),
            tenferro_runtime::program::SemanticOpRef::Extension(op) => {
                StdTensorOp::Extension(op.clone_arc())
            }
            _ => StdTensorOp::Neg,
        })
        .collect()
}

fn graph_op_debugs(tensor: &TracedTensor) -> Vec<String> {
    frozen_ops(tensor)
        .iter()
        .map(|operation| format!("{operation:?}"))
        .collect()
}

fn weighted_square_sum(
    tensor: &TracedTensor,
    shape: Vec<usize>,
    weights: Vec<f64>,
) -> TracedTensor {
    let weights = tensor
        .context()
        .from_tensor_concrete_shape(f64_tensor(shape, weights))
        .unwrap();
    let squared = (tensor * tensor).unwrap();
    reduce_all(&(&squared * &weights).unwrap())
}

fn assert_finite_tensor(tensor: &Tensor) {
    if let Ok(values) = tensor.as_slice::<f64>() {
        assert!(values.iter().all(|value| value.is_finite()), "{values:?}");
        return;
    }
    if let Ok(values) = tensor.as_slice::<num_complex::Complex64>() {
        assert!(
            values
                .iter()
                .all(|value| value.re.is_finite() && value.im.is_finite()),
            "{values:?}"
        );
        return;
    }
    panic!("expected floating tensor, got {:?}", tensor.dtype());
}

fn assert_close_slice(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "idx {idx}: expected {expected}, got {actual}, diff {diff}"
        );
    }
}

fn assert_close_scalar(name: &str, actual: f64, expected: f64, tol: f64) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{name}: expected {expected}, got {actual}, diff {diff}"
    );
}

fn assert_close_complex_scalar(
    name: &str,
    actual: num_complex::Complex64,
    expected: num_complex::Complex64,
    tol: f64,
) {
    let diff = (actual - expected).norm();
    assert!(
        diff <= tol,
        "{name}: expected {expected}, got {actual}, diff {diff}"
    );
}

fn ad_context() -> AdContext {
    AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap()
}

fn assert_invalid_ad_graph_build(
    result: std::thread::Result<tenferro_runtime::Result<TracedTensor>>,
    transform: &'static str,
    linalg_op: &str,
    detail: &str,
) {
    let err = result
        .unwrap_or_else(|_| panic!("{linalg_op} {transform} should return Err, not panic"))
        .unwrap_err();
    match err {
        Error::Validation {
            op,
            phase: tenferro_runtime::ErrorPhase::GraphBuild,
            source: tenferro_tensor::ValidationError::InvalidArgument { message, .. },
        } => {
            assert_eq!(op, transform);
            assert!(
                message.contains(linalg_op),
                "expected {linalg_op} in message, got: {message}"
            );
            assert!(
                message.contains(detail),
                "expected {detail:?} in message, got: {message}"
            );
        }
        other => panic!("expected graph-build validation, got {other:?}"),
    }
}

fn assert_traced_op_rank_mismatch<T>(
    result: std::thread::Result<tenferro_runtime::Result<T>>,
    linalg_op: &'static str,
    actual: usize,
) {
    let err = match result.unwrap_or_else(|_| panic!("{linalg_op} should return Err, not panic")) {
        Ok(_) => panic!("{linalg_op} should reject rank < 2 inputs"),
        Err(err) => err,
    };
    match err {
        Error::TensorRuntime(TensorError::Validation {
            op,
            source:
                tenferro_tensor::ValidationError::RankMismatch {
                    expected: 2,
                    actual: got,
                },
        }) => {
            assert_eq!(op, linalg_op);
            assert_eq!(got, actual);
        }
        other => panic!("expected RankMismatch for {linalg_op}, got {other:?}"),
    }
}

#[test]
fn svd_singular_value_sum_jvp_uses_extension_ad_rule() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], vec![9.0, 0.0, 0.0, 0.0, 4.0, 0.0]))
        .unwrap();
    let da = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0]))
        .unwrap();

    let Svd { u: _u, s, vh: _vt } = a.svd().unwrap();
    let y = s.reduce_sum(Some(&[0])).unwrap();
    let dy = ad.jvp(&y, &a, &da).unwrap();
    let out = eval(&dy);

    assert_eq!(out.shape(), &[] as &[usize]);
    assert_eq!(get_f64_data(&out), &[3.0]);
}

#[test]
fn full_piv_lu_solve_grad_uses_extension_ad_rule() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![0.0, 2.0, 1.0, 3.0]))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], vec![-1.0, 5.0]))
        .unwrap();

    let x = a.full_piv_lu_solve(&b).unwrap();
    let loss = x.reduce_sum(Some(&[0, 1])).unwrap();
    let grad_b = ad.grad(&loss, &b).unwrap();
    let out = eval(&grad_b);

    assert_eq!(out.shape(), &[2, 1]);
}

#[test]
fn full_piv_lu_solve_grad_rejects_rank1_operands_without_panic() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2], vec![2.0, 3.0]))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2], vec![4.0, 9.0]))
        .unwrap();

    let result = catch_unwind(AssertUnwindSafe(|| a.full_piv_lu_solve(&b)));

    assert_traced_op_rank_mismatch(result, "tenferro-linalg.full_piv_lu_solve", 1);
}

#[test]
fn triangular_solve_grad_rejects_rank1_operands_without_panic() {
    let trace = tenferro_runtime::TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2], vec![2.0, 3.0]))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2], vec![4.0, 9.0]))
        .unwrap();

    let result = catch_unwind(AssertUnwindSafe(|| {
        a.triangular_solve_with(&b, &TriangularSolveOptions::default())
    }));

    assert_traced_op_rank_mismatch(result, "tenferro-linalg.triangular_solve", 1);
}

#[test]
fn full_piv_lu_solve_jvp_rejects_non_square_lhs_without_panic() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 3], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], vec![4.0, 9.0]))
        .unwrap();
    let da = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 3], vec![0.1, 0.0, 0.0, 0.0, 0.1, 0.0]))
        .unwrap();
    let x = a.full_piv_lu_solve(&b).unwrap();
    let loss = reduce_all(&x);

    let result = catch_unwind(AssertUnwindSafe(|| ad.jvp(&loss, &a, &da)));

    assert_invalid_ad_graph_build(result, "jvp", "tenferro-linalg.full_piv_lu_solve", "square");
}

/// `sum(W_L ∘ L) + sum(W_U ∘ U)` with fixed position weights, so every entry of both factors
/// contributes with a different coefficient.
fn weighted_full_piv_lu_loss(a: &TracedTensor, m: usize, n: usize) -> TracedTensor {
    let k = m.min(n);
    let weights = |rows: usize, cols: usize, offset: f64| {
        let data = (0..rows * cols)
            .map(|i| offset + 0.37 * i as f64 - 0.11 * (i * i) as f64)
            .collect();
        a.context()
            .from_tensor_concrete_shape(f64_tensor(vec![rows, cols], data))
            .unwrap()
    };
    let FullPivLu { l, u, .. } = a.full_piv_lu().unwrap();
    let l_term = reduce_all(&(&l * &weights(m, k, 0.5)).unwrap());
    let u_term = reduce_all(&(&u * &weights(k, n, -0.25)).unwrap());
    (&l_term + &u_term).unwrap()
}

#[test]
fn full_piv_lu_ad_matches_finite_differences_on_rectangular_inputs() {
    // Distinct entry magnitudes keep both permutations fixed under the finite-difference step.
    let cases: [(usize, usize, Vec<f64>, Vec<f64>); 2] = [
        (
            4,
            3,
            vec![
                1.0, 2.5, -1.25, 0.5, 3.0, -0.75, 2.0, 1.5, -2.0, 4.0, 0.25, 7.0,
            ],
            vec![
                0.3, -0.1, 0.2, 0.05, -0.4, 0.1, 0.15, -0.2, 0.25, 0.1, -0.3, 0.2,
            ],
        ),
        (
            2,
            4,
            vec![1.0, 2.5, -3.0, 0.5, 4.0, -1.25, 0.75, 9.0],
            vec![0.2, -0.3, 0.1, 0.4, -0.15, 0.25, -0.05, 0.3],
        ),
    ];
    let ad = ad_context();
    for (m, n, data, tangent) in cases {
        let trace = TraceContext::new();
        let a = trace
            .from_tensor_concrete_shape(f64_tensor(vec![m, n], data.clone()))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(f64_tensor(vec![m, n], tangent.clone()))
            .unwrap();
        let loss = weighted_full_piv_lu_loss(&a, m, n);
        let jvp = ad.jvp(&loss, &a, &da).unwrap();
        let grad = ad.grad(&loss, &a).unwrap();
        let results = eval_many(&[&jvp, &grad]);

        let expected = finite_diff_directional_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![m, n], xs.to_vec()))
                    .unwrap();
                get_f64_data(&eval(&weighted_full_piv_lu_loss(&input, m, n)))[0]
            },
            &data,
            &tangent,
            1.0e-6,
        );
        let name = format!("{m} x {n}");
        assert_close_scalar(
            &format!("{name} full_piv_lu JVP"),
            get_f64_data(&results[0])[0],
            expected,
            1.0e-5,
        );
        // The reverse rule is the transpose of the same linear map: <grad, dA> = JVP.
        assert_eq!(results[1].shape(), &[m, n]);
        let grad_dot: f64 = get_f64_data(&results[1])
            .iter()
            .zip(&tangent)
            .map(|(g, t)| g * t)
            .sum();
        assert_close_scalar(
            &format!("{name} full_piv_lu grad"),
            grad_dot,
            expected,
            1.0e-5,
        );
    }
}

#[test]
fn triangular_solve_jvp_rejects_non_square_lhs_without_panic() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 3], vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], vec![4.0, 9.0]))
        .unwrap();
    let da = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 3], vec![0.1, 0.0, 0.0, 0.0, 0.1, 0.0]))
        .unwrap();
    let x = a
        .triangular_solve_with(&b, &TriangularSolveOptions::default())
        .unwrap();
    let loss = reduce_all(&x);

    let result = catch_unwind(AssertUnwindSafe(|| ad.jvp(&loss, &a, &da)));

    assert_invalid_ad_graph_build(result, "jvp", "tenferro-linalg.triangular_solve", "square");
}

#[test]
fn square_lu_jvp_does_not_materialize_solve_input_augmentations() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.5, 0.25, 3.0]))
        .unwrap();
    let tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![0.2, 0.1, -0.1, 0.4]))
        .unwrap();
    let Lu {
        p: _p,
        l,
        u,
        parity: _parity,
    } = matrix.lu().unwrap();
    let loss = (&reduce_all(&l) + &reduce_all(&u)).unwrap();
    let jvp = ad.jvp(&loss, &matrix, &tangent).unwrap();

    let op_debugs = graph_op_debugs(&jvp);
    assert!(
        !op_debugs.iter().any(|op| op.contains("EmbedDiag")),
        "square LU JVP should not build a dense identity for triangular solve inputs: {op_debugs:#?}"
    );
    assert!(
        !op_debugs.iter().any(|op| op.contains("BroadcastInDim")),
        "square LU JVP should not broadcast identity diagonals: {op_debugs:#?}"
    );
    assert_eq!(
        op_debugs
            .iter()
            .filter(|op| op.contains("Tril { k: -1 }"))
            .count(),
        1,
        "square LU JVP should keep only the output-forming strict-lower mask: {op_debugs:#?}"
    );
    assert_eq!(
        op_debugs
            .iter()
            .filter(|op| op.contains("Triu { k: 0 }"))
            .count(),
        1,
        "square LU JVP should keep only the output-forming upper mask: {op_debugs:#?}"
    );
}

#[test]
fn svd_values_grad_matches_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let data = vec![3.0, 0.1, 0.2, 0.3, 2.0, 0.4];
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], data.clone()))
        .unwrap();

    let Svd { u: _u, s, vh: _vt } = a.svd().unwrap();
    let loss = s.reduce_sum(Some(&[0])).unwrap();
    let grad = ad.grad(&loss, &a).unwrap();
    let out = eval(&grad);

    let actual = get_f64_data(&out);
    assert_eq!(actual.len(), data.len());
    for (idx, actual_value) in actual.iter().enumerate().take(data.len()) {
        let expected = finite_diff_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![3, 2], xs.to_vec()))
                    .unwrap();
                let Svd { u: _u, s, vh: _vt } = input.svd().unwrap();
                get_f64_data(&eval(&s.reduce_sum(Some(&[0])).unwrap()))[0]
            },
            &data,
            idx,
            1.0e-6,
        );
        let diff = (*actual_value - expected).abs();
        assert!(
            diff <= 1.0e-4,
            "idx {idx}: expected {expected}, got {}, diff {diff}",
            actual_value
        );
    }
}

#[test]
fn complex_svd_values_grad_executes_with_complex_input_dtype() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(c64_tensor(
            vec![2, 2],
            vec![
                num_complex::Complex64::new(3.0, 0.0),
                num_complex::Complex64::new(0.2, -0.4),
                num_complex::Complex64::new(0.2, 0.4),
                num_complex::Complex64::new(2.0, 0.0),
            ],
        ))
        .unwrap();
    let Svd {
        u: _u,
        s: values,
        vh: _vt,
    } = a.svd().unwrap();
    let loss = values.reduce_sum(Some(&[0])).unwrap();

    let grad = ad.grad(&loss, &a).unwrap();
    let out = eval(&grad);

    assert_eq!(out.dtype(), DType::C64);
    assert_eq!(out.shape(), &[2, 2]);
    assert_finite_tensor(&out);
}

#[test]
fn frobenius_norm_jvp_matches_finite_diff_through_fused_sum_squares() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let data = vec![3.0, 0.1, 0.2, 0.3, 2.0, 0.4];
    let tangent_data = vec![0.04, -0.03, 0.05, 0.02, -0.06, 0.01];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], data.clone()))
        .unwrap();
    let tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], tangent_data.clone()))
        .unwrap();

    let norm = matrix
        .norm_with(&NormOptions::default().axes(Some([0, 1].into_iter().collect::<AxisVec>())))
        .unwrap();
    assert!(
        graph_op_debugs(&norm)
            .iter()
            .any(|op| op.contains("ReduceSumSquares")),
        "Frobenius norm should retain the fused semantic primitive"
    );
    let jvp = ad.jvp(&norm, &matrix, &tangent).unwrap();

    assert_close_scalar(
        "Frobenius norm directional JVP",
        get_f64_data(&eval(&jvp))[0],
        finite_diff_directional_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![3, 2], xs.to_vec()))
                    .unwrap();
                get_f64_data(&eval(
                    &input
                        .norm_with(
                            &NormOptions::default()
                                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                        )
                        .unwrap(),
                ))[0]
            },
            &data,
            &tangent_data,
            1.0e-6,
        ),
        1.0e-6,
    );
}

#[test]
fn frobenius_norm_grad_matches_finite_diff_through_fused_sum_squares() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let data = vec![3.0, 0.1, 0.2, 0.3, 2.0, 0.4];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], data.clone()))
        .unwrap();
    let norm = matrix
        .norm_with(&NormOptions::default().axes(Some([0, 1].into_iter().collect::<AxisVec>())))
        .unwrap();
    let actual = eval(&ad.grad(&norm, &matrix).unwrap());

    for (index, &value) in get_f64_data(&actual).iter().enumerate() {
        let expected = finite_diff_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![3, 2], xs.to_vec()))
                    .unwrap();
                get_f64_data(&eval(
                    &input
                        .norm_with(
                            &NormOptions::default()
                                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                        )
                        .unwrap(),
                ))[0]
            },
            &data,
            index,
            1.0e-6,
        );
        assert_close_scalar("Frobenius norm gradient", value, expected, 1.0e-6);
    }
}

#[test]
fn spectral_norm_jvp_matches_finite_diff_through_values_only_svd() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let data = vec![3.0, 0.1, 0.2, 0.3, 2.0, 0.4];
    let tangent_data = vec![0.04, -0.03, 0.05, 0.02, -0.06, 0.01];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], data.clone()))
        .unwrap();
    let tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], tangent_data.clone()))
        .unwrap();

    let norm = matrix
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::P(2.0))
                .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
        )
        .unwrap();
    // A traced value is a typed op layer over its context, so the snapshot AD
    // reads is already pruned to the values-only SVD; the full-factor residuals
    // live in the AD context rather than in the primal graph.
    let primal_op_debugs = graph_op_debugs(&norm);
    assert!(
        primal_op_debugs.iter().any(|op| op.contains("SvdVals")),
        "spectral norm primal graph should read the values-only SVD: {primal_op_debugs:#?}"
    );
    assert!(
        !primal_op_debugs.iter().any(|op| op.contains("Svd {")),
        "spectral norm primal graph should not retain the full SVD factors: {primal_op_debugs:#?}"
    );
    let jvp = ad.jvp(&norm, &matrix, &tangent).unwrap();
    let actual = eval(&jvp);

    assert_close_scalar(
        "spectral norm directional JVP",
        get_f64_data(&actual)[0],
        finite_diff_directional_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![3, 2], xs.to_vec()))
                    .unwrap();
                let norm = input
                    .norm_with(
                        &NormOptions::default()
                            .ord(NormOrd::P(2.0))
                            .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                    )
                    .unwrap();
                get_f64_data(&eval(&norm))[0]
            },
            &data,
            &tangent_data,
            1.0e-6,
        ),
        1.0e-4,
    );
}

#[test]
fn remaining_linalg_ops_jvp_match_finite_diff_except_full_piv_lu() {
    let ad = ad_context();
    let trace = TraceContext::new();

    let spd_data = vec![3.0, 0.2, 0.2, 4.0];
    let dspd_data = vec![0.3, 0.1, 0.1, -0.2];
    let spd = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], spd_data.clone()))
        .unwrap();
    let dspd = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], dspd_data.clone()))
        .unwrap();

    let general_data = vec![2.0, 0.5, 0.25, 3.0];
    let dgeneral_data = vec![0.2, 0.1, -0.1, 0.4];
    let general = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], general_data.clone()))
        .unwrap();
    let dgeneral = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], dgeneral_data.clone()))
        .unwrap();

    let rhs_data = vec![1.0, 2.0];
    let drhs_data = vec![0.4, -0.3];
    let rhs = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], rhs_data.clone()))
        .unwrap();
    let drhs = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], drhs_data.clone()))
        .unwrap();

    let chol_loss = reduce_all(&spd.cholesky().unwrap());
    let chol_tangent = ad.jvp(&chol_loss, &spd, &dspd).unwrap();

    let Qr { q, r } = general.qr().unwrap();
    let qr_loss = (&reduce_all(&q) + &reduce_all(&r)).unwrap();
    let qr_tangent = ad.jvp(&qr_loss, &general, &dgeneral).unwrap();

    let Eigh {
        values: eigh_values,
        vectors: _eigh_vectors,
    } = spd.eigh().unwrap();
    let eigh_loss = reduce_all(&eigh_values);
    let eigh_tangent = ad.jvp(&eigh_loss, &spd, &dspd).unwrap();

    let Eig {
        values: eig_values,
        vectors: _eig_vectors,
    } = general.eig().unwrap();
    let eig_loss = reduce_all(&eig_values);
    let eig_tangent = ad.jvp(&eig_loss, &general, &dgeneral).unwrap();

    let solve_loss = reduce_all(&general.solve(&rhs).unwrap());
    let solve_tangent = ad.jvp(&solve_loss, &rhs, &drhs).unwrap();
    let triangular_loss = reduce_all(
        &general
            .triangular_solve_with(&rhs, &TriangularSolveOptions::default())
            .unwrap(),
    );
    let triangular_tangent = ad.jvp(&triangular_loss, &rhs, &drhs).unwrap();

    let Lu {
        p: _p,
        l: lu_l,
        u: lu_u,
        parity: _parity,
    } = general.lu().unwrap();
    let lu_loss = (&reduce_all(&lu_l) + &reduce_all(&lu_u)).unwrap();
    let lu_tangent = ad.jvp(&lu_loss, &general, &dgeneral).unwrap();

    let FullPivLu {
        p: _p,
        l: full_lu_l,
        u: full_lu_u,
        q: _q,
        parity: _full_parity,
    } = general.full_piv_lu().unwrap();
    let full_lu_loss = (&reduce_all(&full_lu_l) + &reduce_all(&full_lu_u)).unwrap();
    let full_lu_tangent = ad.jvp(&full_lu_loss, &general, &dgeneral).unwrap();

    let outputs = [
        &chol_tangent,
        &qr_tangent,
        &eigh_tangent,
        &eig_tangent,
        &solve_tangent,
        &triangular_tangent,
        &lu_tangent,
        &full_lu_tangent,
    ];
    let results = eval_many(&outputs);

    assert_close_scalar(
        "cholesky directional JVP",
        get_f64_data(&results[0])[0],
        finite_diff_directional_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let loss = reduce_all(&input.cholesky().unwrap());
                get_f64_data(&eval(&loss))[0]
            },
            &spd_data,
            &dspd_data,
            1.0e-6,
        ),
        1.0e-4,
    );
    assert_close_scalar(
        "qr directional JVP",
        get_f64_data(&results[1])[0],
        finite_diff_directional_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let Qr { q, r } = input.qr().unwrap();
                let loss = (&reduce_all(&q) + &reduce_all(&r)).unwrap();
                get_f64_data(&eval(&loss))[0]
            },
            &general_data,
            &dgeneral_data,
            1.0e-6,
        ),
        1.0e-4,
    );
    assert_close_scalar(
        "eigh directional JVP",
        get_f64_data(&results[2])[0],
        finite_diff_directional_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let Eigh {
                    values,
                    vectors: _vectors,
                } = input.eigh().unwrap();
                get_f64_data(&eval(&reduce_all(&values)))[0]
            },
            &spd_data,
            &dspd_data,
            1.0e-6,
        ),
        1.0e-4,
    );
    assert_close_complex_scalar(
        "eig directional JVP",
        get_c64_data(&results[3])[0],
        finite_diff_directional_complex(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let Eig {
                    values,
                    vectors: _vectors,
                } = input.eig().unwrap();
                get_c64_data(&eval(&reduce_all(&values)))[0]
            },
            &general_data,
            &dgeneral_data,
            1.0e-6,
        ),
        1.0e-4,
    );
    assert_close_scalar(
        "solve rhs directional JVP",
        get_f64_data(&results[4])[0],
        finite_diff_directional_scalar(
            |xs| {
                let rhs = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 1], xs.to_vec()))
                    .unwrap();
                let loss = reduce_all(&general.solve(&rhs).unwrap());
                get_f64_data(&eval(&loss))[0]
            },
            &rhs_data,
            &drhs_data,
            1.0e-6,
        ),
        1.0e-4,
    );
    assert_close_scalar(
        "triangular_solve rhs directional JVP",
        get_f64_data(&results[5])[0],
        finite_diff_directional_scalar(
            |xs| {
                let rhs = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 1], xs.to_vec()))
                    .unwrap();
                let loss = reduce_all(
                    &general
                        .triangular_solve_with(&rhs, &TriangularSolveOptions::default())
                        .unwrap(),
                );
                get_f64_data(&eval(&loss))[0]
            },
            &rhs_data,
            &drhs_data,
            1.0e-6,
        ),
        1.0e-4,
    );
    assert_close_scalar(
        "lu directional JVP",
        get_f64_data(&results[6])[0],
        finite_diff_directional_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let Lu {
                    p: _p,
                    l,
                    u,
                    parity: _parity,
                } = input.lu().unwrap();
                let loss = (&reduce_all(&l) + &reduce_all(&u)).unwrap();
                get_f64_data(&eval(&loss))[0]
            },
            &general_data,
            &dgeneral_data,
            1.0e-6,
        ),
        1.0e-4,
    );

    assert_eq!(results[7].shape(), &[] as &[usize]);
    assert_finite_tensor(&results[7]);
}

#[test]
fn eigvalsh_jvp_matches_finite_diff_through_values_only_eigh() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let data = vec![2.0, 0.2, 0.2, 4.0];
    let tangent_data = vec![0.1, 0.03, 0.03, -0.2];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], data.clone()))
        .unwrap();
    let tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], tangent_data.clone()))
        .unwrap();

    let values = matrix.eigvalsh().unwrap();
    let loss = reduce_all(&values);
    let actual = eval(&ad.jvp(&loss, &matrix, &tangent).unwrap());

    assert_close_scalar(
        "eigvalsh directional JVP",
        get_f64_data(&actual)[0],
        finite_diff_directional_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let values = input.eigvalsh().unwrap();
                get_f64_data(&eval(&reduce_all(&values)))[0]
            },
            &data,
            &tangent_data,
            1.0e-6,
        ),
        1.0e-4,
    );
}

#[test]
fn complex_hermitian_eigvalsh_jvp_matches_the_trace_of_the_tangent() {
    // Regression: the eigenvalue linear rule projects the tangent with
    // `diag(V^H dA V)`, whose Hadamard form needs `conj(V^H)` and not `V^H`.
    // A real input cannot see the difference, so this case has to be complex.
    // The reference is exact for a Hermitian matrix: d(sum of eigenvalues) is
    // the trace of the self-adjoint tangent.
    let ad = ad_context();
    let trace = TraceContext::new();
    let base = vec![
        num_complex::Complex64::new(3.0, 0.0),
        num_complex::Complex64::new(0.2, 0.4),
        num_complex::Complex64::new(0.2, -0.4),
        num_complex::Complex64::new(-1.0, 0.0),
    ];
    let tangent = vec![
        num_complex::Complex64::new(0.7, 0.0),
        num_complex::Complex64::new(-0.3, -0.5),
        num_complex::Complex64::new(-0.3, 0.5),
        num_complex::Complex64::new(-0.3, 0.0),
    ];
    let matrix = trace
        .from_tensor_concrete_shape(c64_tensor(vec![2, 2], base.clone()))
        .unwrap();
    let direction = trace
        .from_tensor_concrete_shape(c64_tensor(vec![2, 2], tangent.clone()))
        .unwrap();

    let values = matrix.eigvalsh().unwrap();
    let loss = reduce_all(&values);
    let actual = eval(&ad.jvp(&loss, &matrix, &direction).unwrap());

    assert_close_scalar(
        "complex Hermitian eigvalsh directional JVP",
        get_f64_data(&actual)[0],
        tangent[0].re + tangent[3].re,
        1.0e-10,
    );

    // The same JVP must stay real for a purely imaginary Hermitian tangent:
    // `tr(dA)` is real, so the imaginary part of the tangent may not leak in.
    let imaginary = vec![
        num_complex::Complex64::new(0.0, 0.0),
        num_complex::Complex64::new(0.9, 0.0),
        num_complex::Complex64::new(0.9, 0.0),
        num_complex::Complex64::new(0.0, 0.0),
    ];
    let direction = trace
        .from_tensor_concrete_shape(c64_tensor(vec![2, 2], imaginary))
        .unwrap();
    let actual = eval(&ad.jvp(&loss, &matrix, &direction).unwrap());
    assert_close_scalar(
        "complex Hermitian eigvalsh JVP with a zero-trace tangent",
        get_f64_data(&actual)[0],
        0.0,
        1.0e-10,
    );
}

#[test]
fn eigvals_jvp_matches_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let data = vec![2.0, 0.5, 0.25, 3.0];
    let tangent_data = vec![0.2, 0.1, -0.1, 0.4];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], data.clone()))
        .unwrap();
    let tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], tangent_data.clone()))
        .unwrap();

    let values = matrix.eigvals().unwrap();
    let loss = reduce_all(&values);
    let actual = eval(&ad.jvp(&loss, &matrix, &tangent).unwrap());

    assert_close_complex_scalar(
        "eigvals directional JVP",
        get_c64_data(&actual)[0],
        finite_diff_directional_complex(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let values = input.eigvals().unwrap();
                get_c64_data(&eval(&reduce_all(&values)))[0]
            },
            &data,
            &tangent_data,
            1.0e-6,
        ),
        1.0e-4,
    );
}

#[test]
fn solve_matrix_operand_jvp_matches_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();

    let matrix_data = vec![2.0, 0.5, 0.25, 3.0];
    let matrix_tangent_data = vec![0.1, -0.05, 0.2, -0.1];
    let rhs_data = vec![1.0, 2.0];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], matrix_data.clone()))
        .unwrap();
    let matrix_tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], matrix_tangent_data.clone()))
        .unwrap();
    let rhs = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], rhs_data.clone()))
        .unwrap();

    let loss = reduce_all(&matrix.solve(&rhs).unwrap());
    let tangent = ad.jvp(&loss, &matrix, &matrix_tangent).unwrap();
    let result = eval(&tangent);

    assert_close_scalar(
        "solve matrix directional JVP",
        get_f64_data(&result)[0],
        finite_diff_directional_scalar(
            |xs| {
                let matrix = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let rhs = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 1], rhs_data.clone()))
                    .unwrap();
                let loss = reduce_all(&matrix.solve(&rhs).unwrap());
                get_f64_data(&eval(&loss))[0]
            },
            &matrix_data,
            &matrix_tangent_data,
            1.0e-6,
        ),
        1.0e-4,
    );
}

#[test]
fn triangular_solve_matrix_operand_jvp_matches_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();

    let matrix_data = vec![2.0, 0.25, 0.0, 3.0];
    let matrix_tangent_data = vec![0.1, -0.05, 0.0, -0.2];
    let rhs_data = vec![1.0, 2.0];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], matrix_data.clone()))
        .unwrap();
    let matrix_tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], matrix_tangent_data.clone()))
        .unwrap();
    let rhs = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], rhs_data.clone()))
        .unwrap();

    let loss = reduce_all(
        &matrix
            .triangular_solve_with(&rhs, &TriangularSolveOptions::default())
            .unwrap(),
    );
    let tangent = ad.jvp(&loss, &matrix, &matrix_tangent).unwrap();
    let result = eval(&tangent);

    assert_close_scalar(
        "triangular_solve matrix directional JVP",
        get_f64_data(&result)[0],
        finite_diff_directional_scalar(
            |xs| {
                let matrix = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let rhs = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 1], rhs_data.clone()))
                    .unwrap();
                let loss = reduce_all(
                    &matrix
                        .triangular_solve_with(&rhs, &TriangularSolveOptions::default())
                        .unwrap(),
                );
                get_f64_data(&eval(&loss))[0]
            },
            &matrix_data,
            &matrix_tangent_data,
            1.0e-6,
        ),
        1.0e-4,
    );
}

#[test]
fn svd_vector_observable_jvp_matches_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();

    let matrix_data = vec![3.0, 0.1, 0.2, 0.3, 2.0, 0.4];
    let matrix_tangent_data = vec![0.05, -0.03, 0.02, 0.04, -0.06, 0.01];
    let u_weights = vec![0.7, 1.1, -0.3, 0.2, -0.5, 0.9];
    let vt_weights = vec![1.2, -0.4, 0.6, 0.8];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], matrix_data.clone()))
        .unwrap();
    let matrix_tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2], matrix_tangent_data.clone()))
        .unwrap();

    let Svd { u, s: _s, vh: vt } = matrix.svd().unwrap();
    let u_loss = weighted_square_sum(&u, vec![3, 2], u_weights.clone());
    let vt_loss = weighted_square_sum(&vt, vec![2, 2], vt_weights.clone());
    let loss = (&u_loss + &vt_loss).unwrap();
    let tangent = ad.jvp(&loss, &matrix, &matrix_tangent).unwrap();
    let result = eval(&tangent);

    assert_close_scalar(
        "svd vector observable directional JVP",
        get_f64_data(&result)[0],
        finite_diff_directional_scalar(
            |xs| {
                let matrix = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![3, 2], xs.to_vec()))
                    .unwrap();
                let Svd { u, s: _s, vh: vt } = matrix.svd().unwrap();
                let u_loss = weighted_square_sum(&u, vec![3, 2], u_weights.clone());
                let vt_loss = weighted_square_sum(&vt, vec![2, 2], vt_weights.clone());
                let loss = (&u_loss + &vt_loss).unwrap();
                get_f64_data(&eval(&loss))[0]
            },
            &matrix_data,
            &matrix_tangent_data,
            1.0e-6,
        ),
        1.0e-4,
    );
}

#[test]
fn eigh_vector_observable_jvp_matches_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();

    let matrix_data = vec![2.0, 0.2, 0.2, 4.0];
    let matrix_tangent_data = vec![0.1, 0.03, 0.03, -0.2];
    let vector_weights = vec![0.6, -0.7, 1.3, 0.4];
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], matrix_data.clone()))
        .unwrap();
    let matrix_tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], matrix_tangent_data.clone()))
        .unwrap();

    let Eigh {
        values: _values,
        vectors,
    } = matrix.eigh().unwrap();
    let loss = weighted_square_sum(&vectors, vec![2, 2], vector_weights.clone());
    let tangent = ad.jvp(&loss, &matrix, &matrix_tangent).unwrap();
    let result = eval(&tangent);

    assert_close_scalar(
        "eigh vector observable directional JVP",
        get_f64_data(&result)[0],
        finite_diff_directional_scalar(
            |xs| {
                let matrix = trace
                    .from_tensor_concrete_shape(f64_tensor(vec![2, 2], xs.to_vec()))
                    .unwrap();
                let Eigh {
                    values: _values,
                    vectors,
                } = matrix.eigh().unwrap();
                let loss = weighted_square_sum(&vectors, vec![2, 2], vector_weights.clone());
                get_f64_data(&eval(&loss))[0]
            },
            &matrix_data,
            &matrix_tangent_data,
            1.0e-6,
        ),
        1.0e-4,
    );
}

#[test]
fn solve_and_triangular_solve_grad_use_extension_transpose_rules() {
    let ad = ad_context();
    let trace = TraceContext::new();

    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.0, 0.0, 4.0]))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1], vec![4.0, 8.0]))
        .unwrap();

    let solve_loss = reduce_all(&a.solve(&b).unwrap());
    let solve_grad_b = ad.grad(&solve_loss, &b).unwrap();

    let triangular_loss = reduce_all(
        &a.triangular_solve_with(&b, &TriangularSolveOptions::default())
            .unwrap(),
    );
    let triangular_grad_b = ad.grad(&triangular_loss, &b).unwrap();

    let results = eval_many(&[&solve_grad_b, &triangular_grad_b]);
    for result in &results {
        assert_eq!(result.shape(), &[2, 1]);
        assert_eq!(get_f64_data(result), &[0.5, 0.25]);
    }
}

fn lu_sum_loss(input: &TracedTensor) -> TracedTensor {
    let Lu {
        p: _p,
        l,
        u,
        parity: _parity,
    } = input.lu().unwrap();
    (&reduce_all(&l) + &reduce_all(&u)).unwrap()
}

fn qr_sum_loss(input: &TracedTensor) -> TracedTensor {
    let Qr { q, r } = input.qr().unwrap();
    (&reduce_all(&q) + &reduce_all(&r)).unwrap()
}

fn eigh_sum_loss(input: &TracedTensor) -> TracedTensor {
    let Eigh { values, vectors } = input.eigh().unwrap();
    (&reduce_all(&values) + &reduce_all(&vectors)).unwrap()
}

fn eigvalsh_sum_loss(input: &TracedTensor) -> TracedTensor {
    reduce_all(&input.eigvalsh().unwrap())
}

#[derive(Debug)]
struct GraphOpSummary {
    counts: BTreeMap<String, usize>,
    multi_output_ops: usize,
}

#[derive(Debug)]
struct CompiledProgramSummary {
    input_count: usize,
    instruction_count: usize,
    counts: BTreeMap<String, usize>,
}

fn compiled_program_summary(output: &TracedTensor) -> CompiledProgramSummary {
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[output], &[]).unwrap();
    let mut counts = BTreeMap::new();
    for operation in program.program().operations() {
        let label = match operation.op() {
            tenferro_runtime::program::SemanticOpRef::Core(op) => format!("{op:?}")
                .split([' ', '{', '('])
                .next()
                .unwrap_or("Core")
                .to_string(),
            tenferro_runtime::program::SemanticOpRef::Extension(_) => "Extension".to_string(),
            _ => "Unknown".to_string(),
        };
        *counts.entry(label).or_insert(0) += 1;
    }
    let instruction_count = program.program().operations().len();
    CompiledProgramSummary {
        input_count: program.input_count(),
        instruction_count,
        counts,
    }
}

fn graph_op_summary(output: &TracedTensor) -> GraphOpSummary {
    let frozen = output
        .context()
        .frozen_snapshot(&[output.trace_value()])
        .expect("snapshot the traced output");
    let mut counts = BTreeMap::new();
    let mut multi_output_ops = 0;
    for operation in frozen.program.operations() {
        let op = match operation.op() {
            tenferro_runtime::program::SemanticOpRef::Core(op) => StdTensorOp::from(op),
            tenferro_runtime::program::SemanticOpRef::Extension(op) => {
                StdTensorOp::Extension(op.clone_arc())
            }
            _ => StdTensorOp::Neg,
        };
        *counts.entry(op_label(&op)).or_insert(0) += 1;
        if operation.outputs().len() > 1 {
            multi_output_ops += 1;
        }
    }
    GraphOpSummary {
        counts,
        multi_output_ops,
    }
}

fn expected_counts(entries: &[(&str, usize)]) -> BTreeMap<String, usize> {
    entries
        .iter()
        .map(|(name, count)| ((*name).to_string(), *count))
        .collect()
}

fn op_label(op: &StdTensorOp) -> String {
    match op {
        StdTensorOp::Extension(ext) => {
            let debug = format!("{ext:?}");
            for linalg_op in [
                "LuFactorSolve",
                "Lu",
                "Qr",
                "TriangularSolve",
                "LuSolvePrepared",
                "FullPivLuSolve",
                "Eigh",
                "EighVals",
                "Svd",
                "SvdVals",
                "Eig",
                "EigVals",
                "Cholesky",
                "FullPivLu",
                "LuFactor",
            ] {
                if debug.contains(&format!("op: {linalg_op}")) {
                    return format!("Extension({linalg_op})");
                }
            }
            format!("Extension({debug})")
        }
        other => {
            let debug = format!("{other:?}");
            debug
                .split([' ', '{', '('])
                .next()
                .unwrap_or(debug.as_str())
                .to_string()
        }
    }
}

fn assert_gradient_matches_finite_difference(
    name: &str,
    shape: Vec<usize>,
    data: Vec<f64>,
    loss: fn(&TracedTensor) -> TracedTensor,
) {
    let ad = ad_context();
    let trace = TraceContext::new();
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(shape.clone(), data.clone()))
        .unwrap();
    let grad = ad.grad(&loss(&matrix), &matrix).unwrap();
    let result = eval(&grad);
    let actual = get_f64_data(&result);

    assert_eq!(result.shape(), shape.as_slice(), "{name} gradient shape");
    assert_eq!(actual.len(), data.len(), "{name} gradient length");
    for (idx, actual_value) in actual.iter().enumerate() {
        let expected = finite_diff_scalar(
            |xs| {
                let input = trace
                    .from_tensor_concrete_shape(f64_tensor(shape.clone(), xs.to_vec()))
                    .unwrap();
                get_f64_data(&eval(&loss(&input)))[0]
            },
            &data,
            idx,
            1.0e-6,
        );
        let diff = (*actual_value - expected).abs();
        assert!(
            diff <= 1.0e-4,
            "{name} idx {idx}: expected {expected}, got {}, diff {diff}",
            actual_value
        );
    }
}

#[test]
fn lu_sum_grad_compiled_program_does_not_retain_tangent_sweep() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.5, 0.25, 3.0]))
        .unwrap();
    let grad = ad.grad(&lu_sum_loss(&matrix), &matrix).unwrap();
    let summary = compiled_program_summary(&grad);

    assert_eq!(
        summary.input_count, 2,
        "compiled LU VJP should bind only the primal input and cotangent: {summary:?}"
    );
    assert_eq!(
        summary.counts.get("DotGeneral").copied().unwrap_or(0),
        3,
        "compiled LU VJP should not retain the zero tangent matmul chain: {summary:?}"
    );
    assert_eq!(
        summary.counts.get("Extension").copied().unwrap_or(0),
        3,
        "compiled LU VJP should contain primal LU plus two triangular-solve pullback ops: {summary:?}"
    );
    assert!(
        summary.instruction_count <= 21,
        "compiled LU VJP should stay near the direct transpose baseline: {summary:?}"
    );
}

#[test]
fn eigvalsh_sum_grad_compiled_program_does_not_retain_tangent_sweep() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.2, 0.2, 4.0]))
        .unwrap();
    let grad = ad.grad(&eigvalsh_sum_loss(&matrix), &matrix).unwrap();
    let summary = compiled_program_summary(&grad);

    assert_eq!(
        summary.input_count, 2,
        "compiled eigvalsh VJP should bind only the primal input and cotangent: {summary:?}"
    );
    assert_eq!(
        summary.counts.get("DotGeneral").copied().unwrap_or(0),
        1,
        "compiled eigvalsh VJP should pull the eigenvalue coefficient back with one \
matmul and a Hadamard scale, not two matmuls: {summary:?}"
    );
    assert_eq!(
        summary.counts.get("Mul").copied().unwrap_or(0),
        1,
        "compiled eigvalsh VJP should scale by the eigenvector Hadamard factor once: {summary:?}"
    );
    assert!(
        summary.counts.get("Extension").copied().unwrap_or(0) <= 2,
        "compiled eigvalsh VJP should not retain extra extension ops from the zero tangent chain: {summary:?}"
    );
    // Exactly 12, with `Transpose` 2 (the factor `V^T` and the pullback of the
    // self-adjoint projection). Before #2429 the semantic linear transpose emitted
    // `V^T` twice (for `V^H` and for the Hadamard factor) and then `(V^H)^H` for
    // the coefficient matmul, giving 14; `FixedCoreOps` in
    // `tenferro-linalg/src/ad/semantic.rs` now reuses equal fixed ops and adjoints
    // a fixed transpose back to its source. Kept exact so a regression shows.
    assert_eq!(
        summary.instruction_count, 12,
        "compiled eigvalsh VJP should stay compact after linearize+transpose: {summary:?}"
    );
}

#[test]
fn lu_sum_grad_optimized_graph_is_structurally_compact() {
    let ad = ad_context();
    let trace = TraceContext::new();
    for (name, shape, data, _expected) in [
        (
            "square",
            vec![2, 2],
            vec![2.0, 0.5, 0.25, 3.0],
            expected_counts(&[
                ("Add", 1),
                ("BroadcastInDim", 2),
                ("DotGeneral", 3),
                ("Extension(TriangularSolve)", 2),
                ("Reshape", 2),
                ("Tril", 1),
                ("Triu", 1),
            ]),
        ),
        (
            "wide",
            vec![2, 3],
            vec![2.0, 0.5, 0.25, 3.0, 1.0, -0.4],
            expected_counts(&[
                ("Add", 1),
                ("BroadcastInDim", 2),
                ("DotGeneral", 4),
                ("Extension(TriangularSolve)", 2),
                ("Reshape", 2),
                ("Tril", 1),
                ("Triu", 1),
            ]),
        ),
        (
            "tall",
            vec![3, 2],
            vec![2.0, 0.5, 0.1, 0.25, 3.0, -0.4],
            expected_counts(&[
                ("Add", 1),
                ("BroadcastInDim", 2),
                ("DotGeneral", 4),
                ("Extension(TriangularSolve)", 2),
                ("Reshape", 2),
                ("Tril", 1),
                ("Triu", 1),
            ]),
        ),
    ] {
        let matrix = trace
            .from_tensor_concrete_shape(f64_tensor(shape, data))
            .unwrap();
        let grad = ad.grad(&lu_sum_loss(&matrix), &matrix).unwrap();
        let summary = graph_op_summary(&grad);

        assert!(
            summary.counts.get("Extension(Lu)").copied().unwrap_or(0) <= 1,
            "{name}: semantic VJP should keep at most one primal LU residual carrier: {summary:?}"
        );
        assert!(
            summary.multi_output_ops <= 1,
            "{name}: semantic VJP should bound uncompiled multi-output residual carriers: {summary:?}"
        );
        assert_eq!(
            summary
                .counts
                .get("Extension(TriangularSolve)")
                .copied()
                .unwrap_or(0),
            2,
            "{name}: LU pullback should still use the two triangular-solve structure"
        );
    }
}

#[test]
fn eigvalsh_sum_grad_optimized_graph_is_structurally_compact() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.2, 0.2, 4.0]))
        .unwrap();
    let grad = ad.grad(&eigvalsh_sum_loss(&matrix), &matrix).unwrap();
    let summary = graph_op_summary(&grad);

    assert_eq!(
        summary
            .counts
            .get("Extension(EighVals)")
            .copied()
            .unwrap_or(0),
        0,
        "optimized generic VJP should not keep a values-only Eigh transpose carrier"
    );
    assert!(
        summary.counts.get("Extension(Eigh)").copied().unwrap_or(0) <= 2,
        "semantic VJP should bound full Eigh residual carriers before compile pruning: {summary:?}"
    );
    assert!(
        summary.multi_output_ops <= 2,
        "semantic VJP should bound uncompiled multi-output Eigh residual carriers: {summary:?}"
    );
    let expected = expected_counts(&[
        ("Add", 2),
        ("BroadcastInDim", 2),
        ("DotGeneral", 1),
        ("EmbedDiag", 1),
        ("ExtractDiag", 1),
        ("Mul", 1),
        ("Transpose", 3),
        ("Tril", 1),
    ]);
    assert_eq!(
        summary.counts.get("DotGeneral").copied().unwrap_or(0),
        expected.get("DotGeneral").copied().unwrap(),
        "eigvalsh VJP should pull the eigenvalue coefficient back with one matmul \
and a Hadamard scale instead of two matmuls"
    );
    assert_eq!(
        summary.counts.get("Mul").copied().unwrap_or(0),
        expected.get("Mul").copied().unwrap(),
        "eigvalsh VJP should apply the eigenvector Hadamard factor exactly once"
    );
}

#[test]
fn full_eigh_sum_grad_optimized_graph_is_structurally_compact() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let matrix = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 2], vec![2.0, 0.2, 0.2, 4.0]))
        .unwrap();
    let grad = ad.grad(&eigh_sum_loss(&matrix), &matrix).unwrap();
    let summary = graph_op_summary(&grad);

    assert!(
        summary.counts.get("Extension(Eigh)").copied().unwrap_or(0) <= 1,
        "semantic VJP should keep at most one full Eigh residual carrier before compile pruning: {summary:?}"
    );
    assert!(
        summary.multi_output_ops <= 1,
        "semantic VJP should bound uncompiled multi-output Eigh residual carriers: {summary:?}"
    );
    assert_eq!(
        summary.counts.get("DotGeneral"),
        Some(&3),
        "full Eigh VJP needs only the projection and pullback products"
    );
}

#[test]
fn qr_sum_grad_optimized_graph_is_structurally_compact() {
    let ad = ad_context();
    let trace = TraceContext::new();
    for (name, shape, data, expected) in [
        (
            "square",
            vec![2, 2],
            vec![2.0, 0.5, 0.25, 3.0],
            expected_counts(&[
                ("Add", 4),
                ("BroadcastInDim", 2),
                ("DotGeneral", 3),
                ("EmbedDiag", 1),
                ("Extension(TriangularSolve)", 1),
                ("ExtractDiag", 1),
                ("Mul", 1),
                ("Neg", 1),
                ("Reshape", 2),
                ("Transpose", 3),
                ("Triu", 1),
            ]),
        ),
        (
            "wide",
            vec![2, 3],
            vec![2.0, 0.5, 0.25, 3.0, 1.0, -0.4],
            expected_counts(&[
                ("Add", 7),
                ("BroadcastInDim", 2),
                ("DotGeneral", 9),
                ("EmbedDiag", 1),
                ("Extension(TriangularSolve)", 1),
                ("ExtractDiag", 1),
                ("Mul", 1),
                ("Neg", 3),
                ("Reshape", 2),
                ("Transpose", 3),
                ("Triu", 1),
            ]),
        ),
        (
            "tall",
            vec![3, 2],
            vec![2.0, 0.5, 0.1, 0.25, 3.0, -0.4],
            expected_counts(&[
                ("Add", 4),
                ("BroadcastInDim", 2),
                ("DotGeneral", 3),
                ("EmbedDiag", 1),
                ("Extension(TriangularSolve)", 1),
                ("ExtractDiag", 1),
                ("Mul", 1),
                ("Neg", 1),
                ("Reshape", 2),
                ("Transpose", 3),
                ("Triu", 1),
            ]),
        ),
    ] {
        let matrix = trace
            .from_tensor_concrete_shape(f64_tensor(shape, data))
            .unwrap();
        let grad = ad.grad(&qr_sum_loss(&matrix), &matrix).unwrap();
        let summary = graph_op_summary(&grad);

        assert!(
            summary.counts.get("Extension(Qr)").copied().unwrap_or(0) <= 1,
            "{name}: semantic VJP should keep at most one QR residual carrier before compile pruning: {summary:?}"
        );
        assert!(
            summary.multi_output_ops <= 1,
            "{name}: semantic VJP should bound uncompiled multi-output QR residual carriers: {summary:?}"
        );
        assert_eq!(
            summary
                .counts
                .get("Extension(TriangularSolve)")
                .copied()
                .unwrap_or(0),
            expected
                .get("Extension(TriangularSolve)")
                .copied()
                .unwrap_or(0),
            "{name}: QR pullback should keep the triangular solve count"
        );
    }
}

#[test]
fn lu_qr_sum_grads_match_finite_diff() {
    assert_gradient_matches_finite_difference(
        "lu square sum gradient",
        vec![2, 2],
        vec![2.0, 0.5, 0.25, 3.0],
        lu_sum_loss,
    );
    assert_gradient_matches_finite_difference(
        "lu wide sum gradient",
        vec![2, 3],
        vec![2.0, 0.5, 0.25, 3.0, 1.0, -0.4],
        lu_sum_loss,
    );
    assert_gradient_matches_finite_difference(
        "lu tall sum gradient",
        vec![3, 2],
        vec![2.0, 0.5, 0.1, 0.25, 3.0, -0.4],
        lu_sum_loss,
    );
    assert_gradient_matches_finite_difference(
        "qr full-rank sum gradient",
        vec![3, 2],
        vec![2.0, 0.5, 0.1, 0.25, 3.0, -0.4],
        qr_sum_loss,
    );
    assert_gradient_matches_finite_difference(
        "qr wide sum gradient",
        vec![2, 3],
        vec![2.0, 0.5, 0.25, 3.0, 1.0, -0.4],
        qr_sum_loss,
    );
}

#[test]
fn full_eigh_sum_grad_matches_finite_diff() {
    assert_gradient_matches_finite_difference(
        "full eigh sum gradient",
        vec![2, 2],
        vec![2.0, 0.2, 0.2, 4.0],
        eigh_sum_loss,
    );
}

#[test]
fn complex_eigh_values_grad_executes_with_complex_input_dtype() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let h = trace
        .from_tensor_concrete_shape(c64_tensor(
            vec![2, 2],
            vec![
                num_complex::Complex64::new(3.0, 0.0),
                num_complex::Complex64::new(0.2, -0.4),
                num_complex::Complex64::new(0.2, 0.4),
                num_complex::Complex64::new(2.0, 0.0),
            ],
        ))
        .unwrap();
    let Eigh {
        values,
        vectors: _vectors,
    } = h.eigh().unwrap();
    let loss = values.reduce_sum(Some(&[0])).unwrap();

    let grad = ad.grad(&loss, &h).unwrap();
    let out = eval(&grad);

    assert_eq!(out.dtype(), DType::C64);
    assert_eq!(out.shape(), &[2, 2]);
    assert_finite_tensor(&out);
}

#[test]
fn batched_solve_sum_grad_wrt_matrix_uses_native_batch_layout() {
    let ad = ad_context();
    let trace = TraceContext::new();

    let a = trace
        .from_tensor_concrete_shape(f64_tensor(
            vec![2, 2, 2],
            vec![2.0, 0.0, 0.0, 4.0, 3.0, 0.0, 0.0, 5.0],
        ))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![2, 1, 2], vec![4.0, 8.0, 6.0, 10.0]))
        .unwrap();

    let x = a.solve(&b).unwrap();
    let loss = x.reduce_sum(Some(&[0, 1, 2])).unwrap();
    let grad_a = ad.grad(&loss, &a).unwrap();
    let out = eval(&grad_a);

    assert_eq!(out.shape(), &[2, 2, 2]);
    assert_close_slice(
        get_f64_data(&out),
        &[-1.0, -0.5, -1.0, -0.5, -2.0 / 3.0, -0.4, -2.0 / 3.0, -0.4],
        1.0e-12,
    );
}

fn finite_diff_scalar(f: impl Fn(&[f64]) -> f64, base: &[f64], index: usize, step: f64) -> f64 {
    let mut plus = base.to_vec();
    let mut minus = base.to_vec();
    plus[index] += step;
    minus[index] -= step;
    (f(&plus) - f(&minus)) / (2.0 * step)
}

fn finite_diff_directional_scalar(
    f: impl Fn(&[f64]) -> f64,
    base: &[f64],
    tangent: &[f64],
    step: f64,
) -> f64 {
    let mut plus = base.to_vec();
    let mut minus = base.to_vec();
    for ((plus, minus), &direction) in plus.iter_mut().zip(minus.iter_mut()).zip(tangent) {
        *plus += step * direction;
        *minus -= step * direction;
    }
    (f(&plus) - f(&minus)) / (2.0 * step)
}

fn finite_diff_directional_complex(
    f: impl Fn(&[f64]) -> num_complex::Complex64,
    base: &[f64],
    tangent: &[f64],
    step: f64,
) -> num_complex::Complex64 {
    let mut plus = base.to_vec();
    let mut minus = base.to_vec();
    for ((plus, minus), &direction) in plus.iter_mut().zip(minus.iter_mut()).zip(tangent) {
        *plus += step * direction;
        *minus -= step * direction;
    }
    (f(&plus) - f(&minus)) / (2.0 * step)
}

/// Batched 3x3 systems whose dominant cyclic subdiagonal forces row pivoting.
fn pivoting_solve_fixture() -> (Vec<f64>, Vec<f64>) {
    let mut a = vec![
        0.3, -0.2, 0.1, 0.2, 0.4, -0.3, -0.1, 0.25, 0.15, //
        -0.35, 0.05, 0.2, 0.1, -0.15, 0.3, 0.2, 0.1, -0.25,
    ];
    for k in 0..2 {
        for col in 0..3 {
            a[k * 9 + (col + 1) % 3 + col * 3] += 4.0;
        }
    }
    let b = vec![
        1.0, -2.0, 0.5, 0.25, 1.5, -1.0, -0.5, 2.0, 1.0, 0.75, -1.25, 0.5,
    ];
    (a, b)
}

fn solve_linalg_op_debugs(output: &TracedTensor) -> Vec<String> {
    graph_op_debugs(output)
        .into_iter()
        .filter(|debug| debug.contains("op: LuFactor") || debug.contains("op: Solve"))
        .collect()
}

#[test]
fn traced_primal_solve_compiles_to_one_fused_factor_solve() {
    let trace = TraceContext::new();
    let (a_data, b_data) = pivoting_solve_fixture();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 3, 2], a_data.clone()))
        .unwrap();
    let b = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2, 2], b_data.clone()))
        .unwrap();
    let x = a.solve(&b).unwrap();

    let ops = solve_linalg_op_debugs(&x);
    assert_eq!(ops.len(), 1, "one fused op per solve: {ops:#?}");
    assert!(ops[0].contains("op: LuFactorSolve"), "{ops:#?}");

    // The compiler keeps the fused op (no LuFactor then LuSolvePrepared split)
    // even though a primal only program never reads the factors.
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&x], &[]).unwrap();
    let extension_ops: Vec<String> = program
        .program()
        .operations()
        .filter_map(|operation| match operation.op() {
            tenferro_runtime::program::SemanticOpRef::Extension(ext) => Some(format!("{ext:?}")),
            _ => None,
        })
        .collect();
    assert_eq!(extension_ops.len(), 1, "{extension_ops:#?}");
    assert!(
        extension_ops[0].contains("op: LuFactorSolve"),
        "primal solve should compile to the fused factor solve: {extension_ops:#?}"
    );

    let solved = eval(&x);
    let expected = support::with_cpu_linalg(&mut tenferro_cpu::CpuEngine::serial(), |session| {
        use tenferro_linalg::provider::LinalgBackend;
        session.solve(
            &f64_tensor(vec![3, 3, 2], a_data.clone()),
            &f64_tensor(vec![3, 2, 2], b_data.clone()),
        )
    })
    .unwrap();
    assert_close_slice(get_f64_data(&solved), get_f64_data(&expected), 1.0e-13);
}

#[test]
fn traced_solve_vjp_reuses_fused_factors_and_matches_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();
    let (a_data, b_data) = pivoting_solve_fixture();
    let weights: Vec<f64> = (0..12).map(|i| 0.5 + 0.125 * i as f64).collect();
    let loss_of = |a: &[f64], b: &[f64]| {
        let a = trace
            .from_tensor_concrete_shape(f64_tensor(vec![3, 3, 2], a.to_vec()))
            .unwrap();
        let b = trace
            .from_tensor_concrete_shape(f64_tensor(vec![3, 2, 2], b.to_vec()))
            .unwrap();
        let x = a.solve(&b).unwrap();
        (
            a,
            b,
            weighted_square_sum(&x, vec![3, 2, 2], weights.clone()),
        )
    };

    let (a, b, loss) = loss_of(&a_data, &b_data);
    let grad_a = ad.grad(&loss, &a).unwrap();
    let grad_b = ad.grad(&loss, &b).unwrap();
    let grads = eval_many(&[&grad_a, &grad_b]);

    // The adjoint solve reads the fused op's saved factors: the gradient
    // graph holds exactly one factorization, the fused forward op.
    let ops = solve_linalg_op_debugs(&grad_a);
    let factorizations = ops.iter().filter(|op| op.contains("op: LuFactor")).count();
    let fused = ops
        .iter()
        .filter(|op| op.contains("op: LuFactorSolve"))
        .count();
    assert_eq!((factorizations, fused), (1, 1), "{ops:#?}");

    let a_direction: Vec<f64> = (0..18).map(|i| ((i * 7) % 5) as f64 * 0.1 - 0.2).collect();
    let b_direction: Vec<f64> = (0..12).map(|i| ((i * 3) % 4) as f64 * 0.15 - 0.2).collect();
    let dot = |g: &[f64], d: &[f64]| g.iter().zip(d).map(|(g, d)| g * d).sum::<f64>();
    let fd_a = finite_diff_directional_scalar(
        |xs| get_f64_data(&eval(&loss_of(xs, &b_data).2))[0],
        &a_data,
        &a_direction,
        1.0e-6,
    );
    let fd_b = finite_diff_directional_scalar(
        |xs| get_f64_data(&eval(&loss_of(&a_data, xs).2))[0],
        &b_data,
        &b_direction,
        1.0e-6,
    );
    assert_close_scalar(
        "solve VJP wrt A",
        dot(get_f64_data(&grads[0]), &a_direction),
        fd_a,
        1.0e-6,
    );
    assert_close_scalar(
        "solve VJP wrt B",
        dot(get_f64_data(&grads[1]), &b_direction),
        fd_b,
        1.0e-6,
    );

    // JVP through the same lowering agrees with the VJP pairing.
    let a_tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 3, 2], a_direction.clone()))
        .unwrap();
    let jvp = eval(&ad.jvp(&loss, &a, &a_tangent).unwrap());
    assert_close_scalar("solve JVP wrt A", get_f64_data(&jvp)[0], fd_a, 1.0e-6);
    let b_tangent = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 2, 2], b_direction.clone()))
        .unwrap();
    let jvp = eval(&ad.jvp(&loss, &b, &b_tangent).unwrap());
    assert_close_scalar("solve JVP wrt B", get_f64_data(&jvp)[0], fd_b, 1.0e-6);
}

#[test]
fn traced_complex_solve_vjp_matches_finite_diff() {
    use num_complex::Complex64;
    let ad = ad_context();
    let trace = TraceContext::new();
    let (a_re, b_re) = pivoting_solve_fixture();
    let a_data: Vec<Complex64> = a_re
        .iter()
        .enumerate()
        .map(|(i, &re)| Complex64::new(re, 0.1 * ((i % 3) as f64 - 1.0)))
        .collect();
    let b_data: Vec<Complex64> = b_re
        .iter()
        .enumerate()
        .map(|(i, &re)| Complex64::new(re, 0.2 * ((i % 4) as f64 - 1.5)))
        .collect();
    // Real loss sum |x|^2 of the complex solution.
    let loss_of = |a: &[Complex64], b: &[Complex64]| {
        let a = trace
            .from_tensor_concrete_shape(c64_tensor(vec![3, 3, 2], a.to_vec()))
            .unwrap();
        let b = trace
            .from_tensor_concrete_shape(c64_tensor(vec![3, 2, 2], b.to_vec()))
            .unwrap();
        let x = a.solve(&b).unwrap();
        let loss = reduce_all(&(&x.conj().unwrap() * &x).unwrap());
        (a, b, loss)
    };
    let (a, b, loss) = loss_of(&a_data, &b_data);
    let grads = eval_many(&[&ad.grad(&loss, &a).unwrap(), &ad.grad(&loss, &b).unwrap()]);

    // Split each complex entry into (re, im) coordinates for finite differences.
    let pack = |v: &[Complex64]| v.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<f64>>();
    let unpack = |v: &[f64]| {
        v.as_chunks::<2>()
            .0
            .iter()
            .map(|&[re, im]| Complex64::new(re, im))
            .collect::<Vec<_>>()
    };
    let loss_value = |a: &[Complex64], b: &[Complex64]| get_c64_data(&eval(&loss_of(a, b).2))[0].re;
    for (label, grad, base, is_a) in [
        ("A", &grads[0], &a_data, true),
        ("B", &grads[1], &b_data, false),
    ] {
        let direction: Vec<f64> = (0..2 * base.len())
            .map(|i| ((i * 5) % 7) as f64 * 0.05 - 0.15)
            .collect();
        let fd = finite_diff_directional_scalar(
            |xs| {
                let z = unpack(xs);
                if is_a {
                    loss_value(&z, &b_data)
                } else {
                    loss_value(&a_data, &z)
                }
            },
            &pack(base),
            &direction,
            1.0e-6,
        );
        // tenferro follows the PyTorch convention: the gradient of a real loss
        // is dL/dRe + i dL/dIm, so the directional derivative is Re <g, d>.
        let analytic: f64 = get_c64_data(grad)
            .iter()
            .zip(unpack(&direction))
            .map(|(g, d)| g.re * d.re + g.im * d.im)
            .sum();
        assert_close_scalar(
            &format!("complex solve VJP wrt {label}"),
            analytic,
            fd,
            1.0e-6,
        );
    }
}

fn f32_tensor(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
    Tensor::from_typed::<f32>(TypedTensor::from_vec_col_major(shape, data).unwrap())
}

fn c32_tensor(shape: Vec<usize>, data: Vec<num_complex::Complex32>) -> Tensor {
    Tensor::from_typed::<num_complex::Complex32>(
        TypedTensor::from_vec_col_major(shape, data).unwrap(),
    )
}

fn spectral_vectors(a: &TracedTensor, kind: &str) -> TracedTensor {
    match kind {
        "eigh_v" => a.eigh().unwrap().vectors,
        "svd_u" => a.svd().unwrap().u,
        "svd_vh" => a.svd().unwrap().vh,
        _ => panic!("unknown spectral test output {kind}"),
    }
}

fn weighted_spectral_hvps(
    ad: &AdContext,
    kind: &str,
    a: &TracedTensor,
    da: &TracedTensor,
    weights: &TracedTensor,
) -> Vec<Tensor> {
    let vectors = spectral_vectors(a, kind);
    let real = match a.dtype() {
        DType::C32 => Some(DType::F32),
        DType::C64 => Some(DType::F64),
        _ => None,
    };
    let loss = if let Some(dtype) = real {
        let abs_sq = (&vectors * &vectors.conj().unwrap()).unwrap();
        reduce_all(&(&abs_sq * weights).unwrap())
            .cast(dtype)
            .unwrap()
    } else {
        reduce_all(&(&(&vectors * &vectors).unwrap() * weights).unwrap())
    };
    let g = ad.grad(&loss, a).unwrap();
    let h_for = ad.jvp(&g, a, da).unwrap();
    let h_rof = ad.grad(&ad.jvp(&loss, a, da).unwrap(), a).unwrap();
    let inner = if let Some(dtype) = real {
        reduce_all(&(&g.conj().unwrap() * da).unwrap())
            .cast(dtype)
            .unwrap()
    } else {
        reduce_all(&(&g * da).unwrap())
    };
    let h_ror = ad.grad(&inner, a).unwrap();
    let outs = eval_many(&[&h_for, &h_rof, &h_ror]);
    for (mode, out) in ["FoR", "RoF", "RoR"].into_iter().zip(&outs) {
        assert_eq!(
            out.shape(),
            &[3, 3],
            "{kind} {mode} HVP shape for {:?}",
            a.dtype()
        );
    }
    outs
}

#[test]
fn traced_eigh_and_svd_second_order_rof_and_ror_match_for_f64_and_c64() {
    use num_complex::Complex64;

    let ad = ad_context();
    let spd = vec![4.0_f64, 0.5, -0.3, 0.5, 3.0, 0.4, -0.3, 0.4, 2.5];
    let dspd = vec![0.2_f64, -0.1, 0.05, -0.1, 0.15, -0.08, 0.05, -0.08, -0.12];
    let weights = vec![1.1_f64, -0.4, 0.7, 0.3, 0.9, -0.5, -0.2, 0.6, 1.3];

    // Real F64: eigh eigenvectors, svd U, and svd Vh across FoR / RoF / RoR.
    for kind in ["eigh_v", "svd_u", "svd_vh"] {
        let trace = TraceContext::new();
        let a = trace
            .from_tensor_concrete_shape(f64_tensor(vec![3, 3], spd.clone()))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(f64_tensor(vec![3, 3], dspd.clone()))
            .unwrap();
        let w = trace
            .from_tensor_concrete_shape(f64_tensor(vec![3, 3], weights.clone()))
            .unwrap();
        let outs = weighted_spectral_hvps(&ad, kind, &a, &da, &w);
        let for_data = get_f64_data(&outs[0]);
        let rof_data = get_f64_data(&outs[1]);
        let ror_data = get_f64_data(&outs[2]);
        for (mode, actual) in [("RoF", rof_data), ("RoR", ror_data)] {
            for (idx, (&got, &want)) in actual.iter().zip(for_data).enumerate() {
                let err = (got - want).abs();
                assert!(
                    err <= 1.0e-11,
                    "f64 {kind} {mode} idx {idx}: expected {want}, got {got}, err {err}"
                );
            }
        }
    }

    // Complex C64: Hermitian eigh eigenvectors, svd U and Vh across FoR / RoF / RoR.
    let c64_a = vec![
        Complex64::new(4.0, 0.0),
        Complex64::new(0.5, 0.2),
        Complex64::new(-0.3, 0.1),
        Complex64::new(0.5, -0.2),
        Complex64::new(3.0, 0.0),
        Complex64::new(0.4, -0.3),
        Complex64::new(-0.3, -0.1),
        Complex64::new(0.4, 0.3),
        Complex64::new(2.5, 0.0),
    ];
    let c64_da = vec![
        Complex64::new(0.2, 0.0),
        Complex64::new(-0.1, 0.05),
        Complex64::new(0.05, -0.02),
        Complex64::new(-0.1, -0.05),
        Complex64::new(0.15, 0.0),
        Complex64::new(-0.08, 0.04),
        Complex64::new(0.05, 0.02),
        Complex64::new(-0.08, -0.04),
        Complex64::new(-0.12, 0.0),
    ];
    let c64_w: Vec<Complex64> = weights.iter().map(|&x| Complex64::new(x, 0.0)).collect();
    for kind in ["eigh_v", "svd_u", "svd_vh"] {
        let trace = TraceContext::new();
        let a = trace
            .from_tensor_concrete_shape(c64_tensor(vec![3, 3], c64_a.clone()))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(c64_tensor(vec![3, 3], c64_da.clone()))
            .unwrap();
        let w = trace
            .from_tensor_concrete_shape(c64_tensor(vec![3, 3], c64_w.clone()))
            .unwrap();
        let outs = weighted_spectral_hvps(&ad, kind, &a, &da, &w);
        let for_data = get_c64_data(&outs[0]);
        for (mode, actual) in [
            ("RoF", get_c64_data(&outs[1])),
            ("RoR", get_c64_data(&outs[2])),
        ] {
            for (idx, (&got, &want)) in actual.iter().zip(for_data).enumerate() {
                let err = (got - want).norm();
                assert!(
                    err <= 1.0e-11,
                    "c64 {kind} {mode} idx {idx}: expected {want:?}, got {got:?}, err {err}"
                );
            }
        }
    }

    // Batched rank-3 [3, 3, 2] eigh eigenvectors: RoF matches FoR.
    let mut spd_batched = spd.clone();
    spd_batched.extend(spd.iter().map(|&x| x * 1.25));
    let mut dspd_batched = dspd.clone();
    dspd_batched.extend(dspd.iter().map(|&x| x * -0.75));
    let mut w_batched = weights.clone();
    w_batched.extend(weights.iter().map(|&x| x * 0.8));
    let trace = TraceContext::new();
    let a = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 3, 2], spd_batched))
        .unwrap();
    let da = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 3, 2], dspd_batched))
        .unwrap();
    let w = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 3, 2], w_batched))
        .unwrap();
    let Eigh { vectors, .. } = a.eigh().unwrap();
    let y = reduce_all(&(&(&vectors * &vectors).unwrap() * &w).unwrap());
    let grad = ad.grad(&y, &a).unwrap();
    let h_for = ad.jvp(&grad, &a, &da).unwrap();
    let dy = ad.jvp(&y, &a, &da).unwrap();
    let h_rof = ad.grad(&dy, &a).unwrap();
    let outs = eval_many(&[&h_for, &h_rof]);
    assert_close_slice(get_f64_data(&outs[1]), get_f64_data(&outs[0]), 1.0e-11);
}

#[test]
fn traced_eigh_and_svd_second_order_f32_and_c32_are_finite_and_consistent() {
    use num_complex::Complex32;

    let ad = ad_context();
    let spd32 = vec![4.0_f32, 0.5, -0.3, 0.5, 3.0, 0.4, -0.3, 0.4, 2.5];
    let dspd32 = vec![0.2_f32, -0.1, 0.05, -0.1, 0.15, -0.08, 0.05, -0.08, -0.12];
    let w32 = vec![1.1_f32, -0.4, 0.7, 0.3, 0.9, -0.5, -0.2, 0.6, 1.3];

    for kind in ["eigh_v", "svd_u", "svd_vh"] {
        let trace = TraceContext::new();
        let a = trace
            .from_tensor_concrete_shape(f32_tensor(vec![3, 3], spd32.clone()))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(f32_tensor(vec![3, 3], dspd32.clone()))
            .unwrap();
        let w = trace
            .from_tensor_concrete_shape(f32_tensor(vec![3, 3], w32.clone()))
            .unwrap();
        let outs = weighted_spectral_hvps(&ad, kind, &a, &da, &w);
        let for_data = outs[0].as_slice::<f32>().unwrap();
        let rof_data = outs[1].as_slice::<f32>().unwrap();
        let ror_data = outs[2].as_slice::<f32>().unwrap();
        assert!(
            for_data.iter().all(|v| v.is_finite()),
            "f32 {kind} FoR: {for_data:?}"
        );
        assert!(
            rof_data.iter().all(|v| v.is_finite()),
            "f32 {kind} RoF: {rof_data:?}"
        );
        assert!(
            ror_data.iter().all(|v| v.is_finite()),
            "f32 {kind} RoR: {ror_data:?}"
        );
        for idx in 0..for_data.len() {
            assert!(
                (rof_data[idx] - for_data[idx]).abs() <= 1.0e-5,
                "f32 {kind} RoF vs FoR at {idx}: {} vs {}",
                rof_data[idx],
                for_data[idx]
            );
            assert!(
                (ror_data[idx] - for_data[idx]).abs() <= 1.0e-5,
                "f32 {kind} RoR vs FoR at {idx}: {} vs {}",
                ror_data[idx],
                for_data[idx]
            );
        }
    }

    let c32_a = vec![
        Complex32::new(4.0, 0.0),
        Complex32::new(0.5, 0.2),
        Complex32::new(-0.3, 0.1),
        Complex32::new(0.5, -0.2),
        Complex32::new(3.0, 0.0),
        Complex32::new(0.4, -0.3),
        Complex32::new(-0.3, -0.1),
        Complex32::new(0.4, 0.3),
        Complex32::new(2.5, 0.0),
    ];
    let c32_da = vec![
        Complex32::new(0.2, 0.0),
        Complex32::new(-0.1, 0.05),
        Complex32::new(0.05, -0.02),
        Complex32::new(-0.1, -0.05),
        Complex32::new(0.15, 0.0),
        Complex32::new(-0.08, 0.04),
        Complex32::new(0.05, 0.02),
        Complex32::new(-0.08, -0.04),
        Complex32::new(-0.12, 0.0),
    ];
    let c32_w: Vec<Complex32> = w32.iter().map(|&x| Complex32::new(x, 0.0)).collect();
    for kind in ["eigh_v", "svd_u", "svd_vh"] {
        let trace = TraceContext::new();
        let a = trace
            .from_tensor_concrete_shape(c32_tensor(vec![3, 3], c32_a.clone()))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(c32_tensor(vec![3, 3], c32_da.clone()))
            .unwrap();
        let w = trace
            .from_tensor_concrete_shape(c32_tensor(vec![3, 3], c32_w.clone()))
            .unwrap();
        let outs = weighted_spectral_hvps(&ad, kind, &a, &da, &w);
        let for_data = outs[0].as_slice::<Complex32>().unwrap();
        for (mode, actual) in [
            ("RoF", outs[1].as_slice::<Complex32>().unwrap()),
            ("RoR", outs[2].as_slice::<Complex32>().unwrap()),
        ] {
            assert!(
                actual.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
                "c32 {kind} {mode}: {actual:?}"
            );
            for (idx, (&got, &want)) in actual.iter().zip(for_data).enumerate() {
                assert!(
                    (got - want).norm() <= 1.0e-5,
                    "c32 {kind} {mode} idx {idx}: expected {want:?}, got {got:?}"
                );
            }
        }
    }
}

#[test]
fn eigh_cauchy_preserves_offdiag_bits_and_protects_the_diagonal() {
    use tenferro_runtime::program::{CoreSemanticOp, ProgramImport, SemanticOpRef};
    let ad = ad_context();
    // With the large epsilon, the negative quotient for the smallest gap
    // rounds to -0. The smaller epsilon makes the diagonal shift observable.
    for eps in [0.5, 1e18] {
        let trace = TraceContext::new();
        let a = trace
            .from_tensor_concrete_shape(f32_tensor(
                vec![3, 3],
                vec![0., 0., 0., 0., 1e-10, 0., 0., 0., 1.],
            ))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(f32_tensor(vec![3, 3], vec![1.; 9]))
            .unwrap();
        let options = tenferro_linalg::EighOptions::default().derivative_eps(eps);
        let v = a.eigh_with(&options).unwrap().vectors;
        let dv = ad.jvp(&v, &a, &da).unwrap();
        // Inspect F before V (F ⊙ (Vᴴ dA V)) can lose the sign of a zero in a dot product.
        let frozen = trace.frozen_snapshot(&[dv.trace_value()]).unwrap();
        let product = frozen
            .program
            .operations()
            .filter(|op| matches!(op.op(), SemanticOpRef::Core(CoreSemanticOp::Mul)))
            .last()
            .unwrap();
        let div = frozen
            .program
            .operations()
            .find(|op| matches!(op.op(), SemanticOpRef::Core(CoreSemanticOp::Div)))
            .unwrap();
        let ctx = TraceContext::new();
        let values = ctx
            .import_values(ProgramImport {
                program: &frozen.program,
                bindings: Some(&frozen.bindings),
                roots: &[product.inputs()[0], div.inputs()[1]],
                input_map: &[],
            })
            .unwrap();
        let f = ctx.derive_tensor(values[0]).unwrap();
        let denom = ctx.derive_tensor(values[1]).unwrap();
        let out = eval_many(&[&f, &denom]);
        let f = out[0].as_slice::<f32>().unwrap();
        let denom = out[1].as_slice::<f32>().unwrap();
        let eps_sq = (eps * eps) as f32;
        let w = [0.0_f32, 1e-10, 1.0];
        for i in 0..9 {
            let gap = w[i / 3] - w[i % 3];
            let expected = if i % 4 == 0 {
                assert_eq!(
                    denom[i],
                    1.0 + eps_sq,
                    "eigh diagonal denominator {i}, eps={eps}"
                );
                0.0
            } else {
                gap / (gap * gap + eps_sq)
            };
            assert_eq!(
                f[i].to_bits(),
                expected.to_bits(),
                "eigh Cauchy entry {i}, gap {gap}, eps={eps}"
            );
        }
    }
}

#[test]
fn symbolic_batched_spectral_hvps_cover_empty_singleton_and_rectangular_inputs() {
    let ad = ad_context();
    for kind in ["eigh_v", "svd_u", "svd_vh"] {
        let trace = TraceContext::new();
        let a = trace.input_symbolic_shape(DType::F64, 3).unwrap();
        let da = trace.input_symbolic_shape(DType::F64, 3).unwrap();
        let v = spectral_vectors(&a, kind);
        // Fourth powers keep the loss independent of singular/eigenvector signs.
        let squared = (&v * &v).unwrap();
        let loss = reduce_all(&(&squared * &squared).unwrap());
        let g = ad.grad(&loss, &a).unwrap();
        let h_for = ad.jvp(&g, &a, &da).unwrap();
        let rof = ad.grad(&ad.jvp(&loss, &a, &da).unwrap(), &a).unwrap();
        let ror = ad.grad(&reduce_all(&(&g * &da).unwrap()), &a).unwrap();
        let mut compiler = GraphCompiler::new();
        let hvps = compiler.compile(&[&h_for, &rof, &ror], &[&a, &da]).unwrap();
        let gradient = compiler.compile(&[&g], &[&a]).unwrap();

        // Bind multiple sizes to the same traced graph. Each batch is column-major.
        let shapes: &[_] = if kind == "eigh_v" {
            &[(0, 0), (1, 1), (2, 2)]
        } else {
            &[(0, 0), (1, 1), (3, 2), (2, 3)]
        };
        for &(m, n) in shapes {
            let shape = vec![m, n, 2];
            let matrix: &[f64] = match (m, n) {
                (0, 0) => &[],
                (1, 1) => &[3.],
                (2, 2) => &[3., 0.2, 0.2, 2.],
                (3, 2) => &[3., 0.2, 0.1, 0.4, 2., 0.7],
                _ => &[3., 0.4, 0.2, 2., 0.1, 0.7],
            };
            let d = &[0.2, -0.3, -0.3, 0.5, -0.1, 0.3][..m * n];
            let batched = |xs: &[f64], scale: f64| {
                xs.iter()
                    .copied()
                    .chain(xs.iter().map(|x| scale * x))
                    .collect::<Vec<_>>()
            };
            let data = batched(matrix, 1.25);
            let direction = batched(d, -0.75);
            let input = |h: f64| {
                f64_tensor(
                    shape.clone(),
                    data.iter()
                        .zip(&direction)
                        .map(|(x, d)| x + h * d)
                        .collect(),
                )
            };
            let out = support::run_all(
                &hvps,
                &[&input(0.), &f64_tensor(shape.clone(), direction.clone())],
            )
            .unwrap();
            assert_eq!(out.len(), 3, "{kind} {shape:?} must return all HVP modes");
            let reference = get_f64_data(&out[0]);
            for (mode, hvp) in ["FoR", "RoF", "RoR"].into_iter().zip(&out) {
                assert_eq!(hvp.shape(), shape, "{kind} {mode} HVP shape");
                for (i, &x) in get_f64_data(hvp).iter().enumerate() {
                    if m == 1 {
                        assert_eq!(x, 0., "{kind} singleton {mode} batch {i}");
                    }
                    let expected = reference[i];
                    assert!(
                        (x - expected).abs() <= 1e-11,
                        "{kind} {mode} {shape:?} index {i}: {x} vs {expected}"
                    );
                }
            }
            if m < 2 {
                continue;
            }
            let grad_at = |h| support::run_all(&gradient, &[&input(h)]).unwrap().remove(0);
            let errors = [1e-3, 5e-4, 2.5e-4].map(|h| {
                let plus = grad_at(h);
                let minus = grad_at(-h);
                assert_eq!(plus.shape(), shape, "{kind} gradient at +{h}");
                assert_eq!(minus.shape(), shape, "{kind} gradient at -{h}");
                let mut err = 0.0_f64;
                for (i, (&p, &q)) in get_f64_data(&plus)
                    .iter()
                    .zip(get_f64_data(&minus))
                    .enumerate()
                {
                    let fd = (p - q) / (2. * h);
                    assert!(
                        fd.is_finite(),
                        "{kind} {shape:?} finite difference at {i}, h={h}: {fd}"
                    );
                    err = err.max((fd - reference[i]).abs());
                }
                err
            });
            assert!(
                errors[2] < 1e-7 && errors.windows(2).all(|e| e[1] < 0.30 * e[0]),
                "{kind} {shape:?} HVP max errors must decay quadratically: {errors:?}"
            );
        }
    }
}

fn make_exact_rank2_f64(m: usize, n: usize) -> Vec<f64> {
    let mut data = vec![0.0; m * n];
    for col in 0..n {
        for row in 0..m {
            let val = if (m > n && col == n - 1) || (n > m && row == m - 1) {
                0.0
            } else {
                (row + 1) as f64 * 0.7 - (col + 1) as f64 * 0.3 + if row == col { 1.5 } else { 0.0 }
            };
            data[row + m * col] = val;
        }
    }
    data
}

fn make_exact_rank2_c64(m: usize, n: usize) -> Vec<num_complex::Complex64> {
    use num_complex::Complex64;
    let mut data = vec![Complex64::new(0.0, 0.0); m * n];
    for col in 0..n {
        for row in 0..m {
            let val = if (m > n && col == n - 1) || (n > m && row == m - 1) {
                Complex64::new(0.0, 0.0)
            } else {
                let re = (row + 1) as f64 * 0.7 - (col + 1) as f64 * 0.3
                    + if row == col { 1.5 } else { 0.0 };
                let sign = if (row + col) % 2 == 0 { 1.0 } else { -1.0 };
                let im = (row + 2) as f64 * 0.25 * sign;
                Complex64::new(re, im)
            };
            data[row + m * col] = val;
        }
    }
    data
}

fn make_trig_weights(rows: usize, cols: usize, offset: f64) -> Vec<f64> {
    let mut data = vec![0.0; rows * cols];
    for col in 0..cols {
        for row in 0..rows {
            data[row + rows * col] =
                (0.7 * (row + 1) as f64 + 1.3 * (col + 1) as f64 + offset).sin();
        }
    }
    data
}

fn batched_matmul(lhs: &TracedTensor, rhs: &TracedTensor) -> TracedTensor {
    let rank = lhs.rank();
    let batch_dims: Vec<usize> = (2..rank).collect();
    lhs.dot_general(
        rhs,
        tenferro_tensor::DotGeneralConfig {
            lhs_contracting_dims: [1].as_slice().into(),
            rhs_contracting_dims: [0].as_slice().into(),
            lhs_batch_dims: batch_dims.as_slice().into(),
            rhs_batch_dims: batch_dims.as_slice().into(),
        },
    )
    .unwrap()
}

fn adjoint_traced(t: &TracedTensor) -> TracedTensor {
    let rank = t.rank();
    let mut perm: Vec<isize> = (0..rank as isize).collect();
    perm.swap(0, 1);
    let transposed = t.transpose(&perm).unwrap();
    if matches!(t.dtype(), DType::C32 | DType::C64) {
        transposed.conj().unwrap()
    } else {
        transposed
    }
}

fn truncated_svd_loss_f64(
    a: &TracedTensor,
    m: usize,
    n: usize,
    r: usize,
    batch: &[usize],
    include_u: bool,
    include_vh: bool,
) -> TracedTensor {
    let Svd { u, s, vh } = a.svd().unwrap();
    let trace = a.context();
    let batch_count: usize = batch.iter().product::<usize>();
    let sr = s.slice_axis(0, 0..r).unwrap();
    let mut ws_shape = vec![r];
    ws_shape.extend_from_slice(batch);
    let ws_data: Vec<f64> = (0..r * batch_count)
        .map(|i| 1.3 - 0.65 * (i % r) as f64 + 0.1 * (i / r) as f64)
        .collect();
    let ws = trace
        .from_tensor_concrete_shape(f64_tensor(ws_shape, ws_data))
        .unwrap();
    let mut loss = reduce_all(&(&sr * &ws).unwrap());

    if include_u {
        let ur = u.slice_axis(1, 0..r).unwrap();
        let pu = batched_matmul(&ur, &adjoint_traced(&ur));
        let mut wu_shape = vec![m, m];
        wu_shape.extend_from_slice(batch);
        let mut wu_data = Vec::with_capacity(m * m * batch_count);
        for b in 0..batch_count {
            wu_data.extend(make_trig_weights(m, m, 0.1 + 0.3 * b as f64));
        }
        let wu = trace
            .from_tensor_concrete_shape(f64_tensor(wu_shape, wu_data))
            .unwrap();
        let u_term = reduce_all(&(&pu * &wu).unwrap());
        loss = (&loss + &u_term).unwrap();
    }

    if include_vh {
        let vhr = vh.slice_axis(0, 0..r).unwrap();
        let pv = batched_matmul(&adjoint_traced(&vhr), &vhr);
        let mut wv_shape = vec![n, n];
        wv_shape.extend_from_slice(batch);
        let mut wv_data = Vec::with_capacity(n * n * batch_count);
        for b in 0..batch_count {
            wv_data.extend(make_trig_weights(n, n, 2.3 + 0.4 * b as f64));
        }
        let wv = trace
            .from_tensor_concrete_shape(f64_tensor(wv_shape, wv_data))
            .unwrap();
        let v_term = reduce_all(&(&pv * &wv).unwrap());
        loss = (&loss + &v_term).unwrap();
    }

    loss
}

fn truncated_svd_loss_c64(
    a: &TracedTensor,
    m: usize,
    n: usize,
    r: usize,
    include_u: bool,
    include_vh: bool,
) -> TracedTensor {
    use num_complex::Complex64;
    let Svd { u, s, vh } = a.svd().unwrap();
    let trace = a.context();
    let sr = s.slice_axis(0, 0..r).unwrap();
    let ws = trace
        .from_tensor_concrete_shape(f64_tensor(vec![r], vec![1.3, -0.7][..r].to_vec()))
        .unwrap();
    let s_term = reduce_all(&(&sr * &ws).unwrap())
        .convert(DType::C64)
        .unwrap();
    let half = trace
        .from_tensor_concrete_shape(c64_tensor(vec![], vec![Complex64::new(0.5, 0.0)]))
        .unwrap();
    let mut loss = s_term;

    if include_u {
        let ur = u.slice_axis(1, 0..r).unwrap();
        let pu = batched_matmul(&ur, &adjoint_traced(&ur));
        let pu_real = (&pu + &pu.conj().unwrap()).unwrap();
        let wu_data: Vec<Complex64> = make_trig_weights(m, m, 0.1)
            .into_iter()
            .map(|x| Complex64::new(x, 0.0))
            .collect();
        let wu = trace
            .from_tensor_concrete_shape(c64_tensor(vec![m, m], wu_data))
            .unwrap();
        let u_term = (&reduce_all(&(&pu_real * &wu).unwrap()) * &half).unwrap();
        loss = (&loss + &u_term).unwrap();
    }

    if include_vh {
        let vhr = vh.slice_axis(0, 0..r).unwrap();
        let pv = batched_matmul(&adjoint_traced(&vhr), &vhr);
        let pv_real = (&pv + &pv.conj().unwrap()).unwrap();
        let wv_data: Vec<Complex64> = make_trig_weights(n, n, 2.3)
            .into_iter()
            .map(|x| Complex64::new(x, 0.0))
            .collect();
        let wv = trace
            .from_tensor_concrete_shape(c64_tensor(vec![n, n], wv_data))
            .unwrap();
        let v_term = (&reduce_all(&(&pv_real * &wv).unwrap()) * &half).unwrap();
        loss = (&loss + &v_term).unwrap();
    }

    loss
}

#[test]
fn rectangular_rank_deficient_truncated_svd_f64_vjp_and_jvp_match_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();
    for (label, m, n, include_u, include_vh) in [
        ("tall 5x3 both", 5, 3, true, true),
        ("tall 5x3 u-only", 5, 3, true, false),
        ("wide 3x5 both", 3, 5, true, true),
        ("wide 3x5 vh-only", 3, 5, false, true),
    ] {
        let base = make_exact_rank2_f64(m, n);
        let direction: Vec<f64> = (0..m * n)
            .map(|i| ((i * 7 + 3) % 11) as f64 * 0.04 - 0.2)
            .collect();

        let a = trace
            .from_tensor_concrete_shape(f64_tensor(vec![m, n], base.clone()))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(f64_tensor(vec![m, n], direction.clone()))
            .unwrap();
        let loss = truncated_svd_loss_f64(&a, m, n, 2, &[], include_u, include_vh);

        let grad = eval(&ad.grad(&loss, &a).unwrap());
        let jvp = eval(&ad.jvp(&loss, &a, &da).unwrap());
        assert_finite_tensor(&grad);
        assert_finite_tensor(&jvp);

        let eval_loss = |xs: &[f64]| {
            let x = trace
                .from_tensor_concrete_shape(f64_tensor(vec![m, n], xs.to_vec()))
                .unwrap();
            let l = truncated_svd_loss_f64(&x, m, n, 2, &[], include_u, include_vh);
            get_f64_data(&eval(&l))[0]
        };

        let grad_slice = get_f64_data(&grad);
        for (idx, &grad_val) in grad_slice.iter().enumerate() {
            let fd = finite_diff_scalar(eval_loss, &base, idx, 1.0e-6);
            assert_close_scalar(
                &format!("truncated svd f64 VJP {label} idx {idx}"),
                grad_val,
                fd,
                1.0e-6,
            );
        }

        let fd_dir = finite_diff_directional_scalar(eval_loss, &base, &direction, 1.0e-6);
        assert_close_scalar(
            &format!("truncated svd f64 JVP {label}"),
            get_f64_data(&jvp)[0],
            fd_dir,
            1.0e-6,
        );
    }
}

#[test]
fn rectangular_rank_deficient_truncated_svd_c64_vjp_and_jvp_match_finite_diff() {
    use num_complex::Complex64;
    let ad = ad_context();
    let trace = TraceContext::new();
    let pack = |v: &[Complex64]| v.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<f64>>();
    let unpack = |v: &[f64]| {
        v.as_chunks::<2>()
            .0
            .iter()
            .map(|&[re, im]| Complex64::new(re, im))
            .collect::<Vec<_>>()
    };

    for (label, m, n, include_u, include_vh) in [
        ("tall 5x3 both", 5, 3, true, true),
        ("tall 5x3 u-only", 5, 3, true, false),
        ("wide 3x5 both", 3, 5, true, true),
        ("wide 3x5 vh-only", 3, 5, false, true),
    ] {
        let base = make_exact_rank2_c64(m, n);
        let dir_packed: Vec<f64> = (0..2 * m * n)
            .map(|i| ((i * 5 + 1) % 9) as f64 * 0.04 - 0.16)
            .collect();
        let dir = unpack(&dir_packed);

        let a = trace
            .from_tensor_concrete_shape(c64_tensor(vec![m, n], base.clone()))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(c64_tensor(vec![m, n], dir.clone()))
            .unwrap();
        let loss = truncated_svd_loss_c64(&a, m, n, 2, include_u, include_vh);

        let grad = eval(&ad.grad(&loss, &a).unwrap());
        let jvp = eval(&ad.jvp(&loss, &a, &da).unwrap());
        assert_finite_tensor(&grad);
        assert_finite_tensor(&jvp);

        let eval_loss = |xs: &[f64]| {
            let x = trace
                .from_tensor_concrete_shape(c64_tensor(vec![m, n], unpack(xs)))
                .unwrap();
            let l = truncated_svd_loss_c64(&x, m, n, 2, include_u, include_vh);
            get_c64_data(&eval(&l))[0].re
        };

        let base_packed = pack(&base);
        let grad_slice = get_c64_data(&grad);
        for (idx, &grad_val) in grad_slice.iter().enumerate() {
            let fd_re = finite_diff_scalar(eval_loss, &base_packed, 2 * idx, 1.0e-6);
            let fd_im = finite_diff_scalar(eval_loss, &base_packed, 2 * idx + 1, 1.0e-6);
            assert_close_complex_scalar(
                &format!("truncated svd c64 VJP {label} idx {idx}"),
                grad_val,
                Complex64::new(fd_re, fd_im),
                1.0e-6,
            );
        }

        let fd_dir = finite_diff_directional_scalar(eval_loss, &base_packed, &dir_packed, 1.0e-6);
        let jvp_val = get_c64_data(&jvp)[0];
        assert_close_scalar(
            &format!("truncated svd c64 JVP real {label}"),
            jvp_val.re,
            fd_dir,
            1.0e-6,
        );
        assert_close_scalar(
            &format!("truncated svd c64 JVP imag {label}"),
            jvp_val.im,
            0.0,
            1.0e-6,
        );
    }
}

#[test]
fn rectangular_rank_deficient_pinv_f64_and_c64_vjp_and_jvp_match_finite_diff() {
    use num_complex::Complex64;
    use tenferro_linalg::PinvOptions;
    let ad = ad_context();
    let trace = TraceContext::new();
    let opts = PinvOptions::default().rtol(Some(1.0e-3));

    for (label, m, n) in [("tall 5x3", 5, 3), ("wide 3x5", 3, 5)] {
        let base = make_exact_rank2_f64(m, n);
        let direction: Vec<f64> = (0..m * n)
            .map(|i| ((i * 5 + 2) % 9) as f64 * 0.03 - 0.12)
            .collect();
        let wp_data = make_trig_weights(n, m, 4.7);

        let loss_fn = |xs: &[f64]| {
            let x = trace
                .from_tensor_concrete_shape(f64_tensor(vec![m, n], xs.to_vec()))
                .unwrap();
            let ap = x.pinv_with(&opts).unwrap();
            let wp = trace
                .from_tensor_concrete_shape(f64_tensor(vec![n, m], wp_data.clone()))
                .unwrap();
            let l = reduce_all(&(&(&ap * &ap).unwrap() * &wp).unwrap());
            (x, l)
        };

        let (a, loss) = loss_fn(&base);
        let da = trace
            .from_tensor_concrete_shape(f64_tensor(vec![m, n], direction.clone()))
            .unwrap();
        let grad = eval(&ad.grad(&loss, &a).unwrap());
        let jvp = eval(&ad.jvp(&loss, &a, &da).unwrap());
        assert_finite_tensor(&grad);
        assert_finite_tensor(&jvp);

        let grad_slice = get_f64_data(&grad);
        for (idx, &grad_val) in grad_slice.iter().enumerate() {
            let fd = finite_diff_scalar(
                |xs| get_f64_data(&eval(&loss_fn(xs).1))[0],
                &base,
                idx,
                1.0e-6,
            );
            assert_close_scalar(
                &format!("pinv f64 VJP {label} idx {idx}"),
                grad_val,
                fd,
                1.0e-6,
            );
        }
        let fd_dir = finite_diff_directional_scalar(
            |xs| get_f64_data(&eval(&loss_fn(xs).1))[0],
            &base,
            &direction,
            1.0e-6,
        );
        assert_close_scalar(
            &format!("pinv f64 JVP {label}"),
            get_f64_data(&jvp)[0],
            fd_dir,
            1.0e-6,
        );
    }

    let pack = |v: &[Complex64]| v.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<f64>>();
    let unpack = |v: &[f64]| {
        v.as_chunks::<2>()
            .0
            .iter()
            .map(|&[re, im]| Complex64::new(re, im))
            .collect::<Vec<_>>()
    };

    for (label, m, n) in [("tall 5x3", 5, 3), ("wide 3x5", 3, 5)] {
        let base = make_exact_rank2_c64(m, n);
        let dir_packed: Vec<f64> = (0..2 * m * n)
            .map(|i| ((i * 3 + 1) % 7) as f64 * 0.03 - 0.09)
            .collect();
        let dir = unpack(&dir_packed);
        let wp_data: Vec<Complex64> = make_trig_weights(n, m, 4.7)
            .into_iter()
            .map(|x| Complex64::new(x, 0.0))
            .collect();

        let loss_fn = |xs: &[f64]| {
            let x = trace
                .from_tensor_concrete_shape(c64_tensor(vec![m, n], unpack(xs)))
                .unwrap();
            let ap = x.pinv_with(&opts).unwrap();
            let wp = trace
                .from_tensor_concrete_shape(c64_tensor(vec![n, m], wp_data.clone()))
                .unwrap();
            let sq = (&ap.conj().unwrap() * &ap).unwrap();
            let l = reduce_all(&(&sq * &wp).unwrap());
            (x, l)
        };

        let base_packed = pack(&base);
        let (a, loss) = loss_fn(&base_packed);
        let da = trace
            .from_tensor_concrete_shape(c64_tensor(vec![m, n], dir.clone()))
            .unwrap();
        let grad = eval(&ad.grad(&loss, &a).unwrap());
        let jvp = eval(&ad.jvp(&loss, &a, &da).unwrap());
        assert_finite_tensor(&grad);
        assert_finite_tensor(&jvp);

        let grad_slice = get_c64_data(&grad);
        for (idx, &grad_val) in grad_slice.iter().enumerate() {
            let fd_re = finite_diff_scalar(
                |xs| get_c64_data(&eval(&loss_fn(xs).1))[0].re,
                &base_packed,
                2 * idx,
                1.0e-6,
            );
            let fd_im = finite_diff_scalar(
                |xs| get_c64_data(&eval(&loss_fn(xs).1))[0].re,
                &base_packed,
                2 * idx + 1,
                1.0e-6,
            );
            assert_close_complex_scalar(
                &format!("pinv c64 VJP {label} idx {idx}"),
                grad_val,
                Complex64::new(fd_re, fd_im),
                1.0e-6,
            );
        }
        let fd_dir = finite_diff_directional_scalar(
            |xs| get_c64_data(&eval(&loss_fn(xs).1))[0].re,
            &base_packed,
            &dir_packed,
            1.0e-6,
        );
        let jvp_val = get_c64_data(&jvp)[0];
        assert_close_scalar(
            &format!("pinv c64 JVP real {label}"),
            jvp_val.re,
            fd_dir,
            1.0e-6,
        );
        assert_close_scalar(
            &format!("pinv c64 JVP imag {label}"),
            jvp_val.im,
            0.0,
            1.0e-6,
        );
    }
}

#[test]
fn batched_rectangular_rank_deficient_svd_vjp_and_jvp_match_finite_diff() {
    let ad = ad_context();
    let trace = TraceContext::new();
    for (label, m, n) in [("batched tall 5x3x2", 5, 3), ("batched wide 3x5x2", 3, 5)] {
        let mut base = make_exact_rank2_f64(m, n);
        let second: Vec<f64> = make_exact_rank2_f64(m, n)
            .into_iter()
            .enumerate()
            .map(|(i, v)| {
                if v == 0.0 {
                    0.0
                } else {
                    v * 1.15 + 0.05 * (i % 3) as f64
                }
            })
            .collect();
        base.extend(second);
        let direction: Vec<f64> = (0..2 * m * n)
            .map(|i| ((i * 7 + 5) % 13) as f64 * 0.03 - 0.18)
            .collect();

        let a = trace
            .from_tensor_concrete_shape(f64_tensor(vec![m, n, 2], base.clone()))
            .unwrap();
        let da = trace
            .from_tensor_concrete_shape(f64_tensor(vec![m, n, 2], direction.clone()))
            .unwrap();
        let loss = truncated_svd_loss_f64(&a, m, n, 2, &[2], true, true);

        let grad = eval(&ad.grad(&loss, &a).unwrap());
        let jvp = eval(&ad.jvp(&loss, &a, &da).unwrap());
        assert_finite_tensor(&grad);
        assert_finite_tensor(&jvp);

        let eval_loss = |xs: &[f64]| {
            let x = trace
                .from_tensor_concrete_shape(f64_tensor(vec![m, n, 2], xs.to_vec()))
                .unwrap();
            let l = truncated_svd_loss_f64(&x, m, n, 2, &[2], true, true);
            get_f64_data(&eval(&l))[0]
        };

        let dot: f64 = get_f64_data(&grad)
            .iter()
            .zip(&direction)
            .map(|(g, d)| g * d)
            .sum();
        // Halving the central-difference step should quarter the truncation
        // error before roundoff dominates. Check both modes independently.
        let steps = [0.02, 0.01, 0.005, 0.0025];
        let estimates =
            steps.map(|h| finite_diff_directional_scalar(eval_loss, &base, &direction, h));
        for (mode, derivative) in [("VJP", dot), ("JVP", get_f64_data(&jvp)[0])] {
            let errors = estimates.map(|fd| (derivative - fd).abs());
            for pair in errors.windows(2) {
                assert!(
                    (3.0..5.0).contains(&(pair[0] / pair[1])),
                    "{label} {mode} central differences at {steps:?}, errors {errors:?}"
                );
            }
        }
        let fd_dir = finite_diff_directional_scalar(eval_loss, &base, &direction, 1.0e-6);
        assert_close_scalar(&format!("batched svd VJP {label}"), dot, fd_dir, 1.0e-6);
        assert_close_scalar(
            &format!("batched svd JVP {label}"),
            get_f64_data(&jvp)[0],
            fd_dir,
            1.0e-6,
        );
    }
}

#[test]
fn rectangular_svd_f32_preserves_representable_derivatives_at_extreme_scales() {
    let ad = ad_context();
    for (s, eps) in [(1e30_f32, 1e-12), (1.0, 1e-30)] {
        let trace = TraceContext::new();
        let a = trace
            .from_vec_col_major([3, 2], vec![s, 0., 0., 0., 0., 0.])
            .unwrap();
        let da = trace
            .from_vec_col_major([3, 2], vec![0_f32, 1., 1., 0., 0., 0.])
            .unwrap();
        let Svd { u, vh, .. } = a
            .svd_with(&tenferro_linalg::SvdOptions::default().derivative_eps(eps))
            .unwrap();
        let du = ad.jvp(&u, &a, &da).unwrap();
        let values = eval_many(&[&du, &vh]);
        let du = values[0].as_slice::<f32>().unwrap();
        let sign = values[1].as_slice::<f32>().unwrap()[0];
        // dA perturbs the leading column both inside and outside span(U).
        // Multiplying by Vh[0,0] cancels the arbitrary singular-vector sign.
        for row in [1, 2] {
            let residual = (s * du[row] * sign - 1.).abs();
            assert!(
                residual <= 4. * f32::EPSILON,
                "F32 s={s:e} eps={eps:e} row={row} residual={residual:e} du={du:?}"
            );
        }
        assert!(
            du.iter().all(|x| x.is_finite()),
            "F32 null column at s={s:e} eps={eps:e}: {du:?}"
        );
    }
}

#[test]
fn symbolic_rectangular_svd_c32_uses_configured_broadening() {
    use num_complex::Complex32;
    let ad = ad_context();
    for shape in [[2, 1], [1, 2]] {
        let trace = TraceContext::new();
        let input = |data| {
            trace
                .from_tensor_symbolic_shape(Tensor::from_vec_col_major(shape, data).unwrap())
                .unwrap()
        };
        let a = input(vec![Complex32::new(0., 2.), Complex32::ZERO]);
        let da = input(vec![Complex32::ZERO, Complex32::new(1., 1.)]);
        let Svd { u, vh, .. } = a
            .svd_with(&tenferro_linalg::SvdOptions::default().derivative_eps(2.))
            .unwrap();
        let (factor, other) = if shape[0] > shape[1] {
            (&u, &vh)
        } else {
            (&vh, &u)
        };
        let d = ad.jvp(factor, &a, &da).unwrap();
        let values = eval_many(&[&d, other]);
        let actual = values[0].as_slice::<Complex32>().unwrap()[1]
            * values[1].as_slice::<Complex32>().unwrap()[0];
        // The phase cancels and s/(s^2 + eps^2) = 2/8 on the complement.
        let residual = (actual - Complex32::new(0.25, 0.25)).norm();
        assert!(
            residual <= 4. * f32::EPSILON,
            "C32 symbolic {shape:?} complement {actual:?}, residual={residual:e}"
        );
    }
}

#[test]
fn rectangular_svd_rejects_invalid_widths_and_pinv_cutoffs() {
    use tenferro_linalg::{LinalgOps, PinvOptions, SvdOptions};
    use tenferro_tensor::{Dest, ValidationError};
    let trace = TraceContext::new();
    let matrix = Tensor::from_vec_col_major([2, 1], vec![2_f32, 0.]).unwrap();
    let a = trace.from_vec_col_major([2, 1], vec![2_f32, 0.]).unwrap();
    let mut engine = tenferro_cpu::CpuEngine::serial();
    for eps in [0., -1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            matches!(
                a.svd_with(&SvdOptions::default().derivative_eps(eps)),
                Err(Error::TensorRuntime(TensorError::Validation {
                    source: ValidationError::InvalidArgument {
                        argument: "derivative_eps",
                        ..
                    },
                    ..
                }))
            ),
            "invalid SVD width {eps} must fail at tracing"
        );
    }
    let ad = ad_context();
    for eps in [1e-50, 1e50] {
        let svd = a
            .svd_with(&SvdOptions::default().derivative_eps(eps))
            .unwrap();
        let result = catch_unwind(AssertUnwindSafe(|| ad.jvp(&svd.u, &a, &a)));
        assert_invalid_ad_graph_build(
            result,
            "jvp",
            "tenferro-linalg.linearize_svd",
            "derivative_eps",
        );
    }
    let eager = tenferro_ad::EagerRuntime::with_ad_context(&ad).unwrap();
    let input = eager
        .constant_from(Tensor::from_vec_col_major([2, 1], vec![2_f32, 0.]).unwrap())
        .unwrap();
    for rtol in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let opts = PinvOptions::default().rtol(Some(rtol));
        let invalid_cutoff = |err: &TensorError| {
            matches!(
                err,
                TensorError::Validation {
                    source: ValidationError::InvalidArgument {
                        argument: "rtol",
                        ..
                    },
                    ..
                }
            )
        };
        assert!(
            matches!(a.pinv_with(&opts), Err(Error::TensorRuntime(e)) if invalid_cutoff(&e)),
            "traced pinv must reject {rtol}"
        );
        assert!(
            matches!(matrix.pinv_with(&opts, &mut engine), Err(e) if invalid_cutoff(&e)),
            "concrete pinv must reject {rtol}"
        );
        let mut out = Tensor::from_vec_col_major([1, 2], vec![7_f32, -3.]).unwrap();
        let result = matrix.pinv_into(&opts, &mut engine, Dest::overwrite(&mut out));
        assert!(
            matches!(result, Err(e) if invalid_cutoff(&e)),
            "pinv_into must reject nonfinite rtol={rtol}"
        );
        assert_eq!(
            out.as_slice::<f32>().unwrap(),
            &[7., -3.],
            "pinv_into modified its destination for rtol={rtol}"
        );
        use tenferro_linalg::EagerLinalgOps;
        let result =
            eager.with_eager_session(&mut engine, |session| session.pinv_with(&input, &opts));
        assert!(
            matches!(result, Err(Error::TensorRuntime(e)) if invalid_cutoff(&e)),
            "eager pinv must reject {rtol}"
        );
    }
    let inverse = eval(
        &a.pinv_with(&PinvOptions::default().rtol(Some(-1.)))
            .unwrap(),
    );
    assert_eq!(inverse.as_slice::<f32>().unwrap(), &[0.5, 0.]);
}

#[test]
fn svd_and_eigh_spectrum_broadcast_matches_fd() {
    use num_complex::Complex64;
    let ad = ad_context();
    let trace = TraceContext::new();

    // Square F64 SVD with all three outputs active.
    let sq_data = vec![3.0, 0.2, -0.1, 0.4, 2.0, 0.3, -0.2, 0.1, 1.2];
    let sq_dir = vec![0.05, -0.02, 0.03, 0.01, -0.04, 0.02, -0.03, 0.04, 0.01];
    let u_w = vec![0.7, -0.3, 0.5, 0.2, 0.9, -0.4, -0.6, 0.8, 0.1];
    let vh_w = vec![0.4, 0.6, -0.5, -0.2, 0.3, 0.7, 0.9, -0.1, -0.8];
    let svd_loss_f64 = |xs: &[f64]| {
        let a = trace
            .from_tensor_concrete_shape(f64_tensor(vec![3, 3], xs.to_vec()))
            .unwrap();
        let Svd { u, s, vh } = a.svd().unwrap();
        let lu = weighted_square_sum(&u, vec![3, 3], u_w.clone());
        let lvh = weighted_square_sum(&vh, vec![3, 3], vh_w.clone());
        let ls = reduce_all(&s);
        let l = (&(&lu + &lvh).unwrap() + &ls).unwrap();
        (a, l)
    };
    let (a, loss) = svd_loss_f64(&sq_data);
    let grad = ad.grad(&loss, &a).unwrap();
    let grad_val = eval(&grad);
    let dot_vjp: f64 = get_f64_data(&grad_val)
        .iter()
        .zip(&sq_dir)
        .map(|(g, d)| g * d)
        .sum();
    let da = trace
        .from_tensor_concrete_shape(f64_tensor(vec![3, 3], sq_dir.clone()))
        .unwrap();
    let jvp_val = eval(&ad.jvp(&loss, &a, &da).unwrap());
    let fd_svd = finite_diff_directional_scalar(
        |xs| get_f64_data(&eval(&svd_loss_f64(xs).1))[0],
        &sq_data,
        &sq_dir,
        1.0e-6,
    );
    assert_close_scalar(
        "square f64 svd VJP after broadcast refactor",
        dot_vjp,
        fd_svd,
        1.0e-6,
    );
    assert_close_scalar(
        "square f64 svd JVP after broadcast refactor",
        get_f64_data(&jvp_val)[0],
        fd_svd,
        1.0e-6,
    );

    // 2. Batched C64 Eigh VJP & JVP vs central finite differences.
    let eigh_base = vec![
        Complex64::new(4.0, 0.0),
        Complex64::new(0.3, -0.2),
        Complex64::new(0.3, 0.2),
        Complex64::new(1.5, 0.0),
        Complex64::new(5.0, 0.0),
        Complex64::new(-0.4, 0.25),
        Complex64::new(-0.4, -0.25),
        Complex64::new(2.2, 0.0),
    ];
    let eigh_dir = vec![
        Complex64::new(0.08, 0.0),
        Complex64::new(0.03, -0.04),
        Complex64::new(0.03, 0.04),
        Complex64::new(-0.05, 0.0),
        Complex64::new(-0.06, 0.0),
        Complex64::new(0.02, 0.05),
        Complex64::new(0.02, -0.05),
        Complex64::new(0.07, 0.0),
    ];
    let v_weights: Vec<Complex64> = [0.6, -0.7, 1.3, 0.4, -0.5, 0.9, 0.2, -1.1]
        .into_iter()
        .map(|w| Complex64::new(w, 0.0))
        .collect();
    let eigh_loss_c64 = |zs: &[Complex64]| {
        let h = trace
            .from_tensor_concrete_shape(c64_tensor(vec![2, 2, 2], zs.to_vec()))
            .unwrap();
        let Eigh { values, vectors } = h.eigh().unwrap();
        let v_sq = (&vectors.conj().unwrap() * &vectors).unwrap();
        let w_tensor = trace
            .from_tensor_concrete_shape(c64_tensor(vec![2, 2, 2], v_weights.clone()))
            .unwrap();
        let v_term = reduce_all(&(&v_sq * &w_tensor).unwrap());
        let w_term = reduce_all(&values).convert(DType::C64).unwrap();
        (h, (&v_term + &w_term).unwrap())
    };
    let (h, h_loss) = eigh_loss_c64(&eigh_base);
    let dh = trace
        .from_tensor_concrete_shape(c64_tensor(vec![2, 2, 2], eigh_dir.clone()))
        .unwrap();
    let h_grad = ad.grad(&h_loss, &h).unwrap();
    let h_grad_val = eval(&h_grad);
    let h_jvp_val = eval(&ad.jvp(&h_loss, &h, &dh).unwrap());
    let pack = |v: &[Complex64]| v.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<f64>>();
    let unpack = |v: &[f64]| {
        v.as_chunks::<2>()
            .0
            .iter()
            .map(|&[re, im]| Complex64::new(re, im))
            .collect::<Vec<_>>()
    };
    let fd_eigh = finite_diff_directional_scalar(
        |xs| get_c64_data(&eval(&eigh_loss_c64(&unpack(xs)).1))[0].re,
        &pack(&eigh_base),
        &pack(&eigh_dir),
        1.0e-6,
    );
    let vjp_eigh: f64 = get_c64_data(&h_grad_val)
        .iter()
        .zip(&eigh_dir)
        .map(|(g, d)| g.re * d.re + g.im * d.im)
        .sum();
    assert_close_scalar(
        "batched c64 eigh VJP after broadcast refactor",
        vjp_eigh,
        fd_eigh,
        1.0e-6,
    );
    assert_close_scalar(
        "batched c64 eigh JVP after broadcast refactor",
        get_c64_data(&h_jvp_val)[0].re,
        fd_eigh,
        1.0e-6,
    );
}

#[test]
fn single_precision_spectrum_hvps_match_eigenvector_curvature() {
    let ad = ad_context();
    let trace = TraceContext::new();
    // For diag(1, 1 + gap) with symmetric off-diagonal perturbation t,
    // the initially zero component of the first vector has squared magnitude
    // t²/gap² + O(t⁴). SVD orders the same positive spectrum in reverse.
    for dtype in [DType::F32, DType::C32] {
        let matrix = |data: Vec<f32>| {
            let shape = [2, 2, 2, 2];
            let input = if dtype == DType::C32 {
                let data = data
                    .into_iter()
                    .map(num_complex::Complex32::from)
                    .collect::<Vec<_>>();
                Tensor::from_vec_col_major(shape, data).unwrap()
            } else {
                Tensor::from_vec_col_major(shape, data).unwrap()
            };
            trace.from_tensor_concrete_shape(input).unwrap()
        };
        let gaps = [2.0_f32, 3.0, 4.0, 5.0];
        let a = matrix(gaps.iter().flat_map(|g| [1.0, 0.0, 0.0, 1.0 + g]).collect());
        let da = matrix([0.0, 1.0, 1.0, 0.0].repeat(4));
        for (op, vectors, mask) in [
            ("eigh", a.eigh().unwrap().vectors, [0.0, 1.0, 0.0, 0.0]),
            ("svd", a.svd().unwrap().u, [1.0, 0.0, 0.0, 0.0]),
        ] {
            let weight = matrix(mask.repeat(4));
            let squared = (&vectors * &vectors.conj().unwrap()).unwrap();
            let loss = reduce_all(&(&weight * &squared).unwrap());
            let grad = ad.grad(&loss, &a).unwrap();
            let hvp = ad.jvp(&grad, &a, &da).unwrap();
            let result = eval(&hvp.convert(DType::C64).unwrap());
            assert_eq!(result.shape(), &[2, 2, 2, 2]);
            let (blocks, rest) = get_c64_data(&result).as_chunks::<4>();
            assert!(rest.is_empty());
            assert_eq!(blocks.len(), gaps.len());
            for (batch, (&gap, block)) in gaps.iter().zip(blocks).enumerate() {
                let expected = 2.0 / f64::from(gap).powi(2);
                let curvature = block[1] + block[2];
                assert!(
                    (curvature - expected).norm() < 1.0e-6,
                    "{op} {dtype:?} batch {batch}: got {curvature}, expected {expected}"
                );
            }
        }
    }
}
