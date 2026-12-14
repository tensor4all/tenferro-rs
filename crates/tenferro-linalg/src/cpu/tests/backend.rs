use super::*;
use tenferro_tensor::AsView;

#[test]
fn test_solve_zero_dim_returns_zeros() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![0, 0], vec![]).unwrap());
    let b = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![0, 1], vec![]).unwrap());
    let x = with_cpu_linalg(&mut backend, |backend| backend.solve(&a, &b)).unwrap();
    assert_eq!(x.shape(), &[0, 1]);
}

#[test]
fn test_solve_with_1d_vector_rhs() {
    let a = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![2.0, 1.0, 0.0, 3.0]).unwrap(),
    );
    let b = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2], vec![5.0, 7.0]).unwrap(),
    );
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let x = with_cpu_linalg(&mut backend, |backend| backend.solve(&a, &b)).unwrap();
    assert_eq!(x.shape(), &[2]);
    let expected = matmul_f64(
        &[2.0, 1.0, 0.0, 3.0],
        &[get_f64(&x, &[0]), get_f64(&x, &[1])],
        2,
        2,
        1,
    );
    assert_f64_close_tol(expected[0], 5.0, 1e-10);
    assert_f64_close_tol(expected[1], 7.0, 1e-10);
}

#[test]
fn test_prepared_lu_solve_reuses_an_entered_cpu_session() {
    let a = Tensor::from_vec_col_major([2, 2], vec![2.0_f64, 1.0, 0.0, 3.0]).unwrap();
    let b = Tensor::from_vec_col_major([2, 1], vec![4.0_f64, 9.0]).unwrap();
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let factors = with_cpu_linalg(&mut backend, |backend| backend.lu_factor(&a)).unwrap();

    let (direct, transposed) = with_cpu_linalg(&mut backend, |session| {
        let direct =
            session.lu_solve_prepared(&a, &factors.packed_lu, &factors.pivots, &b, false, false)?;
        let transposed =
            session.lu_solve_prepared(&a, &factors.packed_lu, &factors.pivots, &b, true, false)?;
        Ok::<_, tenferro_tensor::Error>((direct, transposed))
    })
    .unwrap();

    assert_f64_close(get_f64(&direct, &[0, 0]), 2.0);
    assert_f64_close(get_f64(&direct, &[1, 0]), 7.0 / 3.0);
    assert_f64_close(get_f64(&transposed, &[0, 0]), 0.5);
    assert_f64_close(get_f64(&transposed, &[1, 0]), 3.0);
}

#[test]
fn test_solve_with_batched_vector_rhs() {
    let a = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(
            vec![2, 2, 2],
            vec![2.0, 1.0, 0.0, 3.0, 1.0, 0.0, 1.0, 2.0],
        )
        .unwrap(),
    );
    let b = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![5.0, 7.0, 3.0, 4.0]).unwrap(),
    );
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let x = with_cpu_linalg(&mut backend, |backend| backend.solve(&a, &b)).unwrap();
    assert_eq!(x.shape(), &[2, 2]);
}

#[test]
fn test_triangular_solve_dtype_mismatch_and_unsupported() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a_f32 = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0f32, 0.0, 0.0, 1.0]).unwrap(),
    );
    let b_f64 = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 1], vec![1.0, 2.0]).unwrap(),
    );
    let err = with_cpu_linalg(&mut backend, |backend| {
        backend.triangular_solve(&a_f32, &b_f64, true, true, false, false)
    })
    .unwrap_err();
    assert!(matches!(
        err,
        tenferro_tensor::Error::Validation {
            op: "triangular_solve",
            source: tenferro_tensor::ValidationError::DTypeMismatch { .. },
        }
    ));

    let a_i64 = Tensor::from_typed::<i64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1_i64, 0, 0, 1]).unwrap(),
    );
    let b_i64 = Tensor::from_typed::<i64>(
        TypedTensor::from_vec_col_major(vec![2, 1], vec![1_i64, 2]).unwrap(),
    );
    let err = with_cpu_linalg(&mut backend, |backend| {
        backend.triangular_solve(&a_i64, &b_i64, true, true, false, false)
    })
    .unwrap_err();
    assert!(matches!(
        err,
        tenferro_tensor::Error::Extension {
            op: "triangular_solve",
            family: crate::LINALG_EXTENSION_FAMILY_ID,
            kind: tenferro_tensor::ErrorKind::Unsupported,
            ..
        }
    ));
}

#[test]
fn test_linalg_returns_errors_for_unsupported_dtypes() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let i64_matrix = Tensor::from_typed::<i64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1_i64, 0, 0, 1]).unwrap(),
    );
    let i64_rhs = Tensor::from_typed::<i64>(
        TypedTensor::from_vec_col_major(vec![2, 1], vec![1_i64, 2]).unwrap(),
    );

    with_cpu_linalg(&mut backend, |backend| {
        assert!(backend.cholesky(&i64_matrix).is_err());
        assert!(backend.svd(&i64_matrix).is_err());
        assert!(backend.qr(&i64_matrix).is_err());
        assert!(backend.eigh(&i64_matrix).is_err());
        assert!(backend.eig(&i64_matrix).is_err());
        assert!(backend.solve(&i64_matrix, &i64_rhs).is_err());
        assert!(backend
            .triangular_solve(&i64_matrix, &i64_rhs, true, true, false, false)
            .is_err());
    });
}

#[test]
fn test_solve_zero_dim_rhs_returns_zeros() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let a = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap(),
    );
    let b = Tensor::from_typed::<f64>(TypedTensor::from_vec_col_major(vec![2, 0], vec![]).unwrap());
    let x = with_cpu_linalg(&mut backend, |backend| backend.solve(&a, &b)).unwrap();
    assert_eq!(x.shape(), &[2, 0]);
}

#[test]
fn test_solve_zero_dim_rejects_incompatible_rhs() {
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let a = Tensor::from_vec_col_major([2, 2], vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap();
    for shape in [vec![3, 0], vec![0], vec![2, 0, 1]] {
        let b = Tensor::zeros(tenferro_tensor::DType::F64, &shape).unwrap();
        with_cpu_linalg(&mut engine, |backend| {
            for (op, result) in [
                ("solve", backend.solve(&a, &b)),
                ("solve", backend.solve_read(a.as_read(), b.as_read())),
                (
                    "full_piv_lu_solve",
                    backend.full_piv_lu_solve(&a, &b, false),
                ),
            ] {
                assert!(
                    matches!(result, Err(tenferro_tensor::Error::Validation {
                    op: actual,
                    source: tenferro_tensor::ValidationError::ShapeMismatch { .. },
                }) if actual == op),
                    "{op}: {shape:?}"
                );
            }
        });
    }
}

#[test]
fn test_solve_zero_dim_matrix_rejects_mismatched_rhs() {
    // A zero-dim square `a` must still reject a non-empty `b` whose rows
    // disagree with it (#3130); the empty return is not a shape validation.
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let a = Tensor::zeros(tenferro_tensor::DType::F64, [0, 0]).unwrap();
    let b = Tensor::from_vec_col_major([2, 1], vec![1.0_f64, 1.0]).unwrap();
    with_cpu_linalg(&mut engine, |backend| {
        for (op, result) in [
            ("solve", backend.solve(&a, &b)),
            ("solve", backend.solve_read(a.as_read(), b.as_read())),
            (
                "full_piv_lu_solve",
                backend.full_piv_lu_solve(&a, &b, false),
            ),
        ] {
            assert!(
                matches!(result, Err(tenferro_tensor::Error::Validation {
                op: actual,
                source: tenferro_tensor::ValidationError::ShapeMismatch { .. },
            }) if actual == op),
                "{op}"
            );
        }
    });
}

#[test]
fn test_prepared_lu_zero_dim_validates_shapes_and_singularity() {
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let a = Tensor::from_vec_col_major([2, 2], vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap();
    let pivots = Tensor::from_vec_col_major([2], vec![1_i32, 2]).unwrap();
    let b = Tensor::zeros(tenferro_tensor::DType::F64, [2, 0]).unwrap();
    let bad_rhs = Tensor::zeros(tenferro_tensor::DType::F64, [3, 0]).unwrap();
    let bad_lu = Tensor::zeros(tenferro_tensor::DType::F64, [2, 3]).unwrap();
    let bad_pivots = Tensor::from_vec_col_major([1], vec![0_i32]).unwrap();
    with_cpu_linalg(&mut engine, |backend| {
        assert!(matches!(
            backend.lu_solve_prepared(&a, &a, &pivots, &bad_rhs, false, false),
            Err(tenferro_tensor::Error::Validation {
                source: tenferro_tensor::ValidationError::InvalidArgument { .. },
                ..
            })
        ));
        for (lu, pivots, rhs) in [(&bad_lu, &pivots, &b), (&a, &bad_pivots, &b)] {
            assert!(matches!(
                backend.lu_solve_prepared(&a, lu, pivots, rhs, false, false),
                Err(tenferro_tensor::Error::Validation {
                    source: tenferro_tensor::ValidationError::ShapeMismatch { .. },
                    ..
                })
            ));
        }
        let singular = Tensor::from_vec_col_major([2, 2], vec![1.0_f64, 0.0, 0.0, 0.0]).unwrap();
        assert!(matches!(
            backend.lu_solve_prepared(&a, &singular, &pivots, &b, false, false),
            Err(tenferro_tensor::Error::Extension {
                kind: tenferro_tensor::ErrorKind::NumericalFailure,
                ..
            })
        ));
        assert_eq!(
            backend
                .lu_solve_prepared(&a, &a, &pivots, &b, false, false)
                .unwrap()
                .shape(),
            &[2, 0]
        );
        assert_eq!(
            backend.full_piv_lu_solve(&a, &b, false).unwrap().shape(),
            &[2, 0]
        );
    });
}

#[test]
fn test_solve_with_regular_matrix_rhs() {
    let a = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![2.0, 1.0, 0.0, 3.0]).unwrap(),
    );
    let b = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![5.0, 7.0, 3.0, 4.0]).unwrap(),
    );
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let x = with_cpu_linalg(&mut backend, |backend| backend.solve(&a, &b)).unwrap();
    assert_eq!(x.shape(), &[2, 2]);
    let x_data = &x
        .as_typed::<f64>()
        .expect("expected f64 tensor")
        .host_data()
        .unwrap()
        .to_vec();
    let recon = matmul_f64(&[2.0, 1.0, 0.0, 3.0], x_data, 2, 2, 2);
    assert_f64_close_tol(recon[0], 5.0, 1e-10);
    assert_f64_close_tol(recon[1], 7.0, 1e-10);
    assert_f64_close_tol(recon[2], 3.0, 1e-10);
    assert_f64_close_tol(recon[3], 4.0, 1e-10);
}

#[test]
fn test_lu_unsupported_dtype_returns_error() {
    let input = Tensor::from_typed::<i64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1_i64, 0, 0, 1]).unwrap(),
    );
    let mut backend = tenferro_cpu::CpuEngine::serial();
    assert!(with_cpu_linalg(&mut backend, |backend| backend.lu(&input)).is_err());
}

#[test]
fn test_lu_zero_sized_batch_outputs_empty_parity() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2, 0], Vec::new()).unwrap(),
    );
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let outputs = with_cpu_linalg(&mut backend, |backend| backend.lu(&input)).unwrap();

    assert_eq!(outputs.p.shape(), &[2, 2, 0]);
    assert_eq!(outputs.l.shape(), &[2, 2, 0]);
    assert_eq!(outputs.u.shape(), &[2, 2, 0]);
    assert_eq!(outputs.parity.shape(), &[0]);
    for output in [&outputs.p, &outputs.l, &outputs.u, &outputs.parity] {
        assert!(output
            .as_typed::<f64>()
            .expect("expected f64 tensor")
            .host_data()
            .unwrap()
            .is_empty());
    }
}

#[test]
fn test_svd_unsupported_dtype_returns_error() {
    let input = Tensor::from_typed::<i64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1_i64, 0, 0, 1]).unwrap(),
    );
    let mut backend = tenferro_cpu::CpuEngine::serial();
    assert!(with_cpu_linalg(&mut backend, |backend| backend.svd(&input)).is_err());
}

#[test]
fn test_faer_svd_decomposition_failure_returns_error() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let input = TypedTensor::from_vec_col_major(vec![2, 2], vec![f64::NAN, 0.0, 0.0, 1.0]).unwrap();
    let input = input.as_view().try_host("svd").unwrap();

    let err = with_cpu_linalg(&mut backend, |backend| {
        backend.with_linalg_pool(|context, buffers| faer_linalg::svd(context, buffers, &input))
    })
    .unwrap_err();

    assert!(err.to_string().contains("svd"), "unexpected error: {err}");
}

#[test]
fn test_faer_eig_decomposition_failure_returns_error() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![f64::NAN, 0.0, 0.0, 1.0]).unwrap(),
    );
    let input = TensorRead::from_tensor(&input).try_host("eig").unwrap();

    let err = with_cpu_linalg(&mut backend, |backend| {
        backend.with_linalg_pool(|context, buffers| faer_linalg::eig(context, buffers, &input))
    })
    .unwrap_err();

    assert!(err.to_string().contains("eig"), "unexpected error: {err}");
}

#[test]
fn test_qr_unsupported_dtype_returns_error() {
    let input = Tensor::from_typed::<i64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1_i64, 0, 0, 1]).unwrap(),
    );
    let mut backend = tenferro_cpu::CpuEngine::serial();
    assert!(with_cpu_linalg(&mut backend, |backend| backend.qr(&input)).is_err());
}

#[test]
fn test_eig_returns_complex_outputs_for_real_input() {
    let input = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![0.0, -1.0, 1.0, 0.0]).unwrap(),
    );
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let outputs = with_cpu_linalg(&mut backend, |backend| backend.eig(&input)).unwrap();
    assert_eq!(outputs.values.shape(), &[2]);
    assert_eq!(outputs.vectors.shape(), &[2, 2]);
}

/// `eig` on a zero-extent input returns empty complex outputs whose precision follows the input: a real
/// input widens to the complex type of the same width. The f64 path is exercised elsewhere, so this drives
/// the f32 and c32 arms.
#[test]
fn test_faer_eig_zero_extent_returns_empty_complex_outputs_per_input_width() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let cases = [
        Tensor::from_typed::<f32>(
            TypedTensor::from_vec_col_major(vec![0, 0], Vec::<f32>::new()).unwrap(),
        ),
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(vec![0, 0], Vec::<Complex32>::new()).unwrap(),
        ),
    ];

    for input in &cases {
        let input = TensorRead::from_tensor(input).try_host("eig").unwrap();
        let outputs = with_cpu_linalg(&mut backend, |backend| {
            backend.with_linalg_pool(|context, buffers| faer_linalg::eig(context, buffers, &input))
        })
        .unwrap();

        assert_eq!(outputs.values.dtype(), DType::C32);
        assert_eq!(outputs.vectors.dtype(), DType::C32);
    }
}

/// The faer value-only entries adapt their result into a typed accessor per precision. The existing tests
/// drive the double-precision instantiations, so this drives the single-precision ones for both entries.
#[test]
fn test_faer_value_only_entries_cover_the_single_precision_arms() {
    let mut backend = tenferro_cpu::CpuEngine::serial();
    let general = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 0.0, 0.0, 1.0]).unwrap(),
    );
    let symmetric = Tensor::from_typed::<f32>(
        TypedTensor::from_vec_col_major(vec![2, 2], vec![2.0_f32, 0.0, 0.0, 3.0]).unwrap(),
    );

    let svd = with_cpu_linalg(&mut backend, |backend| backend.svd_values(&general)).unwrap();
    assert_eq!(svd.dtype(), DType::F32);
    assert_eq!(svd.shape(), &[2]);

    let eigh = with_cpu_linalg(&mut backend, |backend| backend.eigh_values(&symmetric)).unwrap();
    assert_eq!(eigh.dtype(), DType::F32);
    assert_eq!(eigh.shape(), &[2]);
}
