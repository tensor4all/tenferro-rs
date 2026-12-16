#![cfg(feature = "autodiff")]

use num_complex::Complex64;
use tenferro_ad::{AdContext, EagerRuntime, EagerTensor, Tensor};
use tenferro_linalg::{EagerLinalgOps, TracedLinalgOps};
use tenferro_linalg::{KeepDims, NormOptions, NormOrd};
use tenferro_linalg::{PinvOptions, Slogdet};
use tenferro_runtime::{DType, Error, ErrorPhase, TraceContext, TracedTensor, TypedTensor};
use tenferro_tensor::AxisVec;
use tenferro_tensor::Error as TensorError;

fn eager(data: Vec<f64>, shape: Vec<usize>) -> EagerTensor {
    (EagerRuntime::new().unwrap())
        .constant_from(Tensor::from_vec_col_major(shape, data).unwrap())
        .unwrap()
}

fn eager_complex(data: Vec<Complex64>, shape: Vec<usize>) -> EagerTensor {
    (EagerRuntime::new().unwrap())
        .constant_from(Tensor::from_vec_col_major(shape, data).unwrap())
        .unwrap()
}

fn eager_i32(data: Vec<i32>, shape: Vec<usize>) -> EagerTensor {
    (EagerRuntime::new().unwrap())
        .constant_from(Tensor::from_vec_col_major(shape, data).unwrap())
        .unwrap()
}

fn traced_i32(trace: &TraceContext, data: Vec<i32>, shape: Vec<usize>) -> TracedTensor {
    trace
        .from_tensor_concrete_shape(Tensor::from_typed::<i32>(
            TypedTensor::from_vec_col_major(shape, data).unwrap(),
        ))
        .unwrap()
}

fn assert_lstsq_validation_reason(
    label: &str,
    eager_result: tenferro_ad::Result<EagerTensor>,
    traced_result: tenferro_runtime::Result<TracedTensor>,
    expected_reason: &str,
) {
    let eager_error = eager_result.expect_err(label);
    let traced_error = traced_result.expect_err(label);
    assert!(
        eager_error.to_string().contains(expected_reason),
        "{label}: eager expected {expected_reason:?}, got {eager_error}"
    );
    assert!(
        traced_error.to_string().contains(expected_reason),
        "{label}: traced expected {expected_reason:?}, got {traced_error}"
    );
}

fn assert_lstsq_wide_error_contract(
    eager_error: &Error,
    traced_error: &Error,
    expected_reason: &str,
) {
    assert!(matches!(
        eager_error,
        Error::Validation {
            phase: ErrorPhase::GraphBuild,
            ..
        }
    ));
    assert_eq!(eager_error.phase(), Some(ErrorPhase::GraphBuild));
    assert_eq!(
        eager_error.to_string(),
        Error::invalid_argument("lstsq", ErrorPhase::GraphBuild, "shape", expected_reason)
            .to_string()
    );

    assert!(matches!(
        traced_error,
        Error::TensorRuntime(tenferro_tensor::Error::Validation { .. })
    ));
    assert_eq!(traced_error.phase(), Some(ErrorPhase::Execution));
    assert_eq!(
        traced_error.to_string(),
        tenferro_tensor::Error::invalid_argument("lstsq", "shape", expected_reason).to_string()
    );
}

fn f64_values(tensor: &EagerTensor) -> Vec<f64> {
    tensor
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(tensor)
        })
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec()
}

fn eager_lstsq(matrix: &EagerTensor, rhs: &EagerTensor) -> tenferro_ad::Result<EagerTensor> {
    matrix
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.lstsq(matrix, rhs)
        })
}

fn eager_norm(
    input: &EagerTensor,
    ord: Option<f64>,
    dim: Option<&[usize]>,
    keepdim: bool,
) -> tenferro_ad::Result<EagerTensor> {
    input
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let mut options = NormOptions::default();
            options = match ord {
                None => options,
                Some(0.0) => options.ord(NormOrd::Zero),
                Some(p) if p == f64::INFINITY => options.ord(NormOrd::Inf),
                Some(p) if p == f64::NEG_INFINITY => options.ord(NormOrd::NegInf),
                Some(p) => options.ord(NormOrd::P(p)),
            };
            if let Some(dim) = dim {
                options = options.axes(Some(
                    dim.iter().map(|&axis| axis as isize).collect::<AxisVec>(),
                ));
            }
            if keepdim {
                options = options.keep_dims(KeepDims::Yes);
            }
            session.norm_with(input, &options)
        })
}

#[test]
fn eager_composites_match_diagonal_matrix_values() {
    let a = eager(vec![2.0, 0.0, 0.0, 4.0], vec![2, 2]);

    let (sign, logabsdet, det, inv, eigvalsh, eigvals, inverse, inverse_with_rtol) = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            let Slogdet {
                sign,
                log_abs_det: logabsdet,
            } = session.slogdet(&a)?;
            Ok::<_, tenferro_ad::Error>((
                sign,
                logabsdet,
                session.det(&a)?,
                session.inv(&a)?,
                session.eigvalsh(&a)?,
                session.eigvals(&a)?,
                session.pinv(&a)?,
                session.pinv_with(&a, &PinvOptions::default().rtol(Some(1.0e-12)))?,
            ))
        })
        .unwrap();
    assert_eq!(f64_values(&sign), vec![1.0]);
    assert!((f64_values(&logabsdet)[0] - 8.0_f64.ln()).abs() < 1.0e-12);
    assert!((f64_values(&det)[0] - 8.0).abs() < 1.0e-12);
    assert_eq!(f64_values(&inv), vec![0.5, 0.0, 0.0, 0.25]);
    assert_eq!(f64_values(&eigvalsh), vec![2.0, 4.0]);
    let mut eigvals = eigvals
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.duplicate_value(&eigvals)
        })
        .unwrap()
        .as_slice::<Complex64>()
        .unwrap()
        .to_vec();
    eigvals.sort_by(|lhs, rhs| lhs.re.total_cmp(&rhs.re));
    assert_eq!(
        eigvals,
        vec![Complex64::new(2.0, 0.0), Complex64::new(4.0, 0.0)]
    );
    assert_eq!(f64_values(&inverse), vec![0.5, 0.0, 0.0, 0.25]);
    assert_eq!(f64_values(&inverse_with_rtol), vec![0.5, 0.0, 0.0, 0.25]);
    assert!(
        (f64_values(&eager_norm(&a, None, None, false).unwrap())[0] - 20.0_f64.sqrt()).abs()
            < 1.0e-12
    );
}

#[test]
fn eager_vector_norm_and_keepdim_follow_traced_contract() {
    let x = eager(vec![3.0, 4.0], vec![2]);

    let norm = eager_norm(&x, Some(2.0), Some(&[0]), true).unwrap();
    let no_op = eager_norm(&x, None, Some(&[]), false).unwrap();

    assert_eq!(norm.shape(), &[1]);
    assert!((f64_values(&norm)[0] - 5.0).abs() < 1.0e-12);
    assert_eq!(no_op.shape(), x.shape());
    assert_eq!(no_op.dtype(), DType::F64);
    assert_eq!(f64_values(&no_op), f64_values(&x));
}

#[test]
fn eager_norm_with_empty_axes_returns_the_elementwise_modulus() {
    let real = eager(vec![1.0, -3.0, -4.0, 2.5], vec![2, 2]);
    let complex = eager_complex(
        vec![Complex64::new(3.0, -4.0), Complex64::new(0.0, 2.0)],
        vec![2],
    );

    let real_norm = eager_norm(&real, None, Some(&[]), false).unwrap();
    assert_eq!(real_norm.shape(), real.shape());
    assert_eq!(real_norm.dtype(), DType::F64);
    assert_eq!(f64_values(&real_norm), vec![1.0, 3.0, 4.0, 2.5]);

    let complex_norm = eager_norm(&complex, None, Some(&[]), false).unwrap();
    assert_eq!(complex_norm.shape(), complex.shape());
    assert_eq!(complex_norm.dtype(), DType::F64);
    assert_eq!(f64_values(&complex_norm), vec![5.0, 2.0]);
}

#[test]
fn eager_norm_supports_zero_and_matrix_induced_orders() {
    let vector = eager(vec![1.0, 0.0, 2.0, -3.0], vec![4]);
    let complex_vector = eager_complex(
        vec![
            Complex64::new(3.0, 4.0),
            Complex64::new(0.0, -12.0),
            Complex64::new(5.0, 0.0),
        ],
        vec![3],
    );
    let matrix = eager(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]);

    let cases = [
        (
            eager_norm(&vector, Some(0.0), Some(&[0]), false).unwrap(),
            3.0,
        ),
        (
            eager_norm(&vector, Some(f64::INFINITY), Some(&[0]), false).unwrap(),
            3.0,
        ),
        (
            eager_norm(&vector, Some(f64::NEG_INFINITY), Some(&[0]), false).unwrap(),
            0.0,
        ),
        (
            eager_norm(&vector, Some(3.0), Some(&[0]), false).unwrap(),
            36.0_f64.cbrt(),
        ),
        (
            eager_norm(&complex_vector, Some(2.0), Some(&[0]), false).unwrap(),
            194.0_f64.sqrt(),
        ),
        (
            eager_norm(&matrix, Some(1.0), Some(&[0, 1]), false).unwrap(),
            6.0,
        ),
        (
            eager_norm(&matrix, Some(-1.0), Some(&[0, 1]), false).unwrap(),
            4.0,
        ),
        (
            eager_norm(&matrix, Some(f64::INFINITY), Some(&[0, 1]), false).unwrap(),
            7.0,
        ),
        (
            eager_norm(&matrix, Some(f64::NEG_INFINITY), Some(&[0, 1]), false).unwrap(),
            3.0,
        ),
    ];

    for (actual, expected) in cases {
        assert!((f64_values(&actual)[0] - expected).abs() < 1.0e-12);
    }
}

#[test]
fn eager_spectral_norm_preserves_signed_and_complex_input() {
    let signed = eager(vec![1.0, 1.0, 1.0, -1.0], vec![2, 2]);
    let complex = eager_complex(
        vec![
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, -1.0),
        ],
        vec![2, 2],
    );

    for order in [Some(2.0), Some(-2.0)] {
        let signed_value = f64_values(&eager_norm(&signed, order, Some(&[0, 1]), false).unwrap());
        let complex_value = f64_values(&eager_norm(&complex, order, Some(&[0, 1]), false).unwrap());
        assert!((signed_value[0] - 2.0_f64.sqrt()).abs() < 1.0e-12);
        assert!((complex_value[0] - 2.0_f64.sqrt()).abs() < 1.0e-12);
    }
}

#[test]
fn eager_composite_records_existing_primitives_for_backward() {
    let ad = AdContext::builder()
        .with_semantic_extension_rules(tenferro_linalg::semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let runtime = EagerRuntime::with_ad_context(&ad).unwrap();
    let a = runtime
        .variable_from(
            Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 4.0]).unwrap(),
        )
        .unwrap();

    ({
        let t = a
            .runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                session.det(&a)
            })
            .unwrap();
        t.runtime()
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.backward(&t))
    })
    .unwrap();

    let grad = a.grad().unwrap().unwrap();
    let actual = grad.as_slice::<f64>().unwrap();
    for (&actual, expected) in actual.iter().zip([4.0, 0.0, 0.0, 2.0]) {
        assert!((actual - expected).abs() < 1.0e-12);
    }
}

#[test]
fn lstsq_validation_is_paired_across_eager_and_traced_surfaces() {
    let trace = tenferro_runtime::TraceContext::new();
    let eager_a = eager_i32(vec![1, 0, 0, 1], vec![2, 2]);
    let eager_b = eager_i32(vec![1, 2], vec![2, 1]);
    let traced_a = traced_i32(&trace, vec![1, 0, 0, 1], vec![2, 2]);
    let traced_b = traced_i32(&trace, vec![1, 2], vec![2, 1]);
    assert_lstsq_validation_reason(
        "integer dtype",
        eager_lstsq(&eager_a, &eager_b),
        traced_a.lstsq(&traced_b),
        "does not support dtype I32",
    );

    let eager_a = eager(vec![1.0, 2.0], vec![2]);
    let eager_b = eager(vec![1.0, 2.0], vec![2, 1]);
    let traced_a = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let traced_b = trace
        .from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])
        .unwrap();
    assert_lstsq_validation_reason(
        "rank-one A",
        eager_lstsq(&eager_a, &eager_b),
        traced_a.lstsq(&traced_b),
        "rank mismatch",
    );

    let eager_a = eager(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
    let eager_b = eager(vec![1.0, 2.0], vec![2]);
    let traced_a = trace
        .from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 1.0])
        .unwrap();
    let traced_b = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    assert_lstsq_validation_reason(
        "rank-one B",
        eager_lstsq(&eager_a, &eager_b),
        traced_a.lstsq(&traced_b),
        "rank mismatch",
    );

    let eager_a = eager(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![2, 3]);
    let eager_b = eager(vec![1.0, 2.0], vec![2, 1]);
    let traced_a = trace
        .from_vec_col_major(vec![2, 3], vec![1.0_f64, 0.0, 0.0, 1.0, 1.0, 1.0])
        .unwrap();
    let traced_b = trace
        .from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])
        .unwrap();
    let eager_error = eager_lstsq(&eager_a, &eager_b).unwrap_err();
    let traced_error = traced_a.lstsq(&traced_b).unwrap_err();
    const WIDE_REASON: &str = "lstsq requires a tall or square matrix (rows 2 >= cols 3); \
        underdetermined (wide) systems are not supported";
    assert!(eager_error.to_string().contains("tall or square"));
    assert!(traced_error.to_string().contains("tall or square"));
    assert_lstsq_wide_error_contract(&eager_error, &traced_error, WIDE_REASON);
}

/// Assert that an eager `lstsq` refused a rank-deficient system with the typed
/// `Singular` source, and show the returned values when it did not.
fn assert_eager_lstsq_singular(label: &str, result: tenferro_ad::Result<EagerTensor>) {
    let error = match result {
        Err(error) => error,
        Ok(solution) => {
            let shown = match solution.dtype() {
                DType::F64 => format!("{:?}", f64_values(&solution)),
                dtype => format!("<{dtype:?} values>"),
            };
            panic!(
                "{label}: expected a typed Singular error, got Ok(shape {:?}, x = {shown})",
                solution.shape()
            );
        }
    };
    assert_eq!(
        error.kind(),
        tenferro_tensor::ErrorKind::NumericalFailure,
        "{label}: {error}"
    );
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&error);
    let mut found = None;
    while let Some(current) = source {
        if let Some(linalg) = current.downcast_ref::<tenferro_linalg::Error>() {
            found = Some(linalg);
            break;
        }
        source = current.source();
    }
    assert!(
        matches!(
            found,
            Some(tenferro_linalg::Error::Singular { op: "lstsq" })
        ),
        "{label}: expected Singular {{ op: \"lstsq\" }} in the source chain, got {error:?}"
    );
}

/// Place `data` in `runtime`, so that `A` and `b` of one solve share a context.
fn eager_in<T: tenferro_tensor::TensorScalar>(
    runtime: &std::sync::Arc<EagerRuntime>,
    data: Vec<T>,
    shape: Vec<usize>,
) -> EagerTensor {
    runtime
        .constant_from(Tensor::from_vec_col_major(shape, data).unwrap())
        .unwrap()
}

// #2583: the eager surface used to return `Ok([inf, -inf])` here.
#[test]
fn eager_lstsq_rejects_rank_deficient_matrix() {
    let rt = EagerRuntime::new().unwrap();
    // Column-major 4x2, second column equal to the first: QR gives R[1,1] == 0.
    let a = eager_in(
        &rt,
        vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
        vec![4, 2],
    );
    let b = eager_in(&rt, vec![1.0, 0.0, 0.0, 1.0], vec![4, 1]);
    assert_eager_lstsq_singular("duplicated column", eager_lstsq(&a, &b));

    // Third column = 0.5 * first + 0.25 * second, formed in floating point,
    // so the last pivot is roundoff-level rather than an exact zero.
    let c0 = [1.0, 2.0, 3.0, 4.0, 5.0];
    let c1 = [0.1, 0.7, 0.3, 0.9, 0.2];
    let mut data = Vec::new();
    data.extend_from_slice(&c0);
    data.extend_from_slice(&c1);
    data.extend(c0.iter().zip(c1).map(|(x, y)| 0.5 * x + 0.25 * y));
    let a = eager_in(&rt, data, vec![5, 3]);
    let b = eager_in(&rt, vec![1.0, -1.0, 2.0, 0.5, 3.0], vec![5, 1]);
    assert_eager_lstsq_singular("dependent column (roundoff pivot)", eager_lstsq(&a, &b));

    // Complex duplicated column.
    let col = [
        Complex64::new(1.0, 1.0),
        Complex64::new(2.0, -1.0),
        Complex64::new(0.5, 0.0),
    ];
    let a = eager_in(&rt, [col, col].concat(), vec![3, 2]);
    let b = eager_in(&rt, vec![Complex64::new(1.0, 0.0); 3], vec![3, 1]);
    assert_eager_lstsq_singular("complex duplicated column", eager_lstsq(&a, &b));

    // Batched: batch 0 is full rank, batch 1 has a zero column.
    let a = eager_in(
        &rt,
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
        vec![3, 2, 2],
    );
    let b = eager_in(&rt, vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0], vec![3, 1, 2]);
    assert_eager_lstsq_singular("batched, one rank-deficient slice", eager_lstsq(&a, &b));
}

// The rank check must not move full-rank inputs, including ill-conditioned ones
// whose smallest pivot is far above the `max(m, n) * eps` relative cutoff.
#[test]
fn eager_lstsq_rank_check_keeps_ill_conditioned_full_rank_solves() {
    let rt = EagerRuntime::new().unwrap();
    // Column scales 1 and 1e-8: cond(A) ~ 1e8, pivot ratio 1e-8 >> 4 * eps.
    let a = eager_in(
        &rt,
        vec![1.0, 1.0, 1.0, 1.0, 0.0, 1e-8, 2e-8, 3e-8],
        vec![4, 2],
    );
    let x_true = [2.0, -3.0e8];
    let b_data: Vec<f64> = (0..4)
        .map(|i| x_true[0] + x_true[1] * 1e-8 * i as f64)
        .collect();
    let b = eager_in(&rt, b_data, vec![4, 1]);
    let x = f64_values(&eager_lstsq(&a, &b).expect("ill-conditioned full-rank lstsq"));
    assert!((x[0] - x_true[0]).abs() < 1e-6, "x = {x:?}");
    assert!(((x[1] - x_true[1]) / x_true[1]).abs() < 1e-6, "x = {x:?}");

    // An all-NaN input is not reported as rank deficient: the check skips a
    // slice with non-finite pivots and the NaN reaches the solution.
    let a = eager_in(&rt, vec![f64::NAN; 4], vec![2, 2]);
    let b = eager_in(&rt, vec![1.0, 1.0], vec![2, 1]);
    let x = f64_values(&eager_lstsq(&a, &b).expect("NaN input propagates"));
    assert!(x.iter().all(|v| v.is_nan()), "x = {x:?}");
}

#[test]
fn traced_lstsq_symbolic_shape_keeps_dtype_and_rank_precedence() {
    let trace = tenferro_runtime::TraceContext::new();
    let b = trace
        .from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0])
        .unwrap();

    let symbolic_i32 = trace.input_symbolic_shape(DType::I32, 2).unwrap();
    let error = symbolic_i32.lstsq(&b).unwrap_err();
    assert!(error.to_string().contains("does not support dtype I32"));
    assert!(!error.to_string().contains("symbolic shape"));

    let symbolic_rank_one = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let error = symbolic_rank_one.lstsq(&b).unwrap_err();
    assert!(error.to_string().contains("rank mismatch"));
    assert!(!error.to_string().contains("symbolic shape"));

    let a = trace.input_symbolic_shape(DType::F64, 2).unwrap();
    let rank_one_b = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let error = a.lstsq(&rank_one_b).unwrap_err();
    assert!(error.to_string().contains("rank mismatch"));
    assert!(!error.to_string().contains("symbolic shape"));

    let error = a.lstsq(&b).unwrap_err();
    let expected = Error::TensorRuntime(tenferro_tensor::Error::invalid_argument(
        "lstsq",
        "shape",
        "symbolic shape is not supported by this traced linalg helper",
    ));
    assert!(matches!(error, Error::TensorRuntime(_)));
    assert_eq!(error.phase(), Some(ErrorPhase::Execution));
    assert_eq!(error.to_string(), expected.to_string());
}

#[test]
fn eager_norm_covers_remaining_orders_permutations_and_errors() {
    let matrix = eager(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]);
    let tensor = eager(vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0], vec![2, 2, 2]);
    let empty = eager(vec![], vec![0, 2]);

    for order in [Some(2.0), Some(-2.0), Some(0.0), Some(3.0)] {
        eager_norm(&matrix, order, Some(&[0, 1]), false).unwrap();
    }
    eager_norm(&tensor, None, Some(&[2, 0]), true).unwrap();
    eager_norm(&tensor, Some(f64::INFINITY), None, false).unwrap();
    eager_norm(&tensor, Some(f64::NEG_INFINITY), None, false).unwrap();
    eager_norm(&tensor, Some(0.0), None, false).unwrap();
    eager_norm(&tensor, Some(3.0), None, false).unwrap();

    assert!(eager_norm(&tensor, None, Some(&[0, 0]), false).is_err());
    assert!(eager_norm(&tensor, None, Some(&[3]), false).is_err());
    assert!(eager_norm(&tensor, Some(f64::NAN), None, false).is_err());
    for error in [
        eager_norm(&empty, None, Some(&[0, 0]), false).unwrap_err(),
        eager_norm(&tensor, None, Some(&[0, 0]), false).unwrap_err(),
    ] {
        assert!(matches!(
            error,
            Error::TensorRuntime(TensorError::Validation {
                op: "norm",
                source: tenferro_tensor::ValidationError::DuplicateAxis {
                    axis: 0,
                    role: "axes"
                }
            })
        ));
    }
}

#[test]
fn zero_order_norm_counts_nan_entries_as_nonzero() {
    // #2359: ord = 0 counts x != 0. abs(NaN) > 0 is false in IEEE 754, so the
    // former greater-than mask dropped NaN entries from the count. The same
    // boundary matrix as the concrete surface is pinned on the eager surface.
    let real_cases: [(&str, Vec<f64>, f64); 5] = [
        ("nan_zero_two", vec![f64::NAN, 0.0, 2.0], 2.0),
        ("nan_one", vec![f64::NAN, 1.0], 2.0),
        ("signed_zeros_only", vec![-0.0, 0.0, -0.0], 0.0),
        (
            "both_infinities",
            vec![f64::INFINITY, f64::NEG_INFINITY, 0.0],
            2.0,
        ),
        ("inf_and_zero", vec![f64::INFINITY, 0.0], 1.0),
    ];
    for (label, data, expected) in real_cases {
        let vector = eager(data.clone(), vec![data.len()]);
        let count = eager_norm(&vector, Some(0.0), Some(&[0]), false).unwrap();
        assert!(
            (f64_values(&count)[0] - expected).abs() < 1.0e-12,
            "{label}: expected {expected}, got {:?}",
            f64_values(&count)
        );
    }

    let complex_cases: [(&str, Vec<Complex64>, f64); 4] = [
        (
            "real_nan",
            vec![
                Complex64::new(f64::NAN, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 1.0),
            ],
            2.0,
        ),
        (
            "imag_nan",
            vec![Complex64::new(0.0, f64::NAN), Complex64::new(0.0, 0.0)],
            1.0,
        ),
        (
            "signed_zeros_only",
            vec![Complex64::new(-0.0, -0.0), Complex64::new(0.0, 0.0)],
            0.0,
        ),
        (
            "infinities",
            vec![
                Complex64::new(f64::INFINITY, 0.0),
                Complex64::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
                Complex64::new(0.0, 0.0),
            ],
            2.0,
        ),
    ];
    for (label, data, expected) in complex_cases {
        let vector = eager_complex(data.clone(), vec![data.len()]);
        let count = eager_norm(&vector, Some(0.0), Some(&[0]), false).unwrap();
        assert!(
            (f64_values(&count)[0] - expected).abs() < 1.0e-12,
            "{label}: expected {expected}, got {:?}",
            f64_values(&count)
        );
    }

    let matrix = eager(vec![f64::NAN, 0.0, 3.0, 0.0], vec![2, 2]);
    let complex_matrix = eager_complex(
        vec![
            Complex64::new(f64::NAN, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 1.0),
        ],
        vec![2, 2],
    );
    for value in [
        eager_norm(&matrix, Some(0.0), Some(&[0, 1]), false).unwrap(),
        eager_norm(&complex_matrix, Some(0.0), Some(&[0, 1]), false).unwrap(),
    ] {
        assert!((f64_values(&value)[0] - 2.0).abs() < 1.0e-12);
    }
}

#[test]
fn eager_pinv_rtol_drops_singular_values_below_the_threshold() {
    let a = eager(vec![2.0, 0.0, 0.0, 0.5], vec![2, 2]);
    // The threshold is `rtol * max(s)` = 1, so 0.5 is dropped and 2 is inverted.
    let inverse = a
        .runtime()
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.pinv_with(&a, &PinvOptions::default().rtol(Some(0.5)))
        })
        .unwrap();
    assert_eq!(f64_values(&inverse), vec![0.5, 0.0, 0.0, 0.0]);
}

#[test]
fn eager_p_norm_raises_to_p_then_to_one_over_p() {
    // Columns `[1, 1]` and `[2, 0]`: two nonzeros, so swapping `p` and `1/p` gives 8, not 2^(1/3).
    let a = eager(vec![1.0, 1.0, 2.0, 0.0], vec![2, 2]);
    let norm = eager_norm(&a, Some(3.0), Some(&[0]), false).unwrap();
    let values = f64_values(&norm);
    assert!((values[0] - 2.0_f64.cbrt()).abs() < 1.0e-12, "{values:?}");
    assert!((values[1] - 2.0).abs() < 1.0e-12, "{values:?}");
}
