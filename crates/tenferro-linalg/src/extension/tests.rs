mod saved_solve;

use num_complex::{Complex32, Complex64};
use tenferro_ops::ext_op::invoke_extension_shape_inference;
use tenferro_ops::SymDim;
use tenferro_runtime::extension::ExtensionOp;
use tenferro_tensor::{DType, Error, Tensor, TypedTensor};

use super::{
    apply_eigh_gauge, apply_qr_gauge, apply_svd_gauge, canonical_svd_gauge_layout, promote_dtypes,
    EighBatchPolicy, EighDriver, EighGauge, LinalgExtensionOp, LinalgOp, QrGauge, SvdDriver,
    SvdGauge, LINALG_EXTENSION_FAMILY_ID,
};

#[test]
fn session_support_admits_every_cpu_linear_algebra_op() {
    use tenferro_cpu::CpuEngine;

    // The CPU exec session runs every linalg kernel; admission must never be
    // narrowed below the session executor's real support (issue #1665), or
    // `apply_eager` would fall back to the compiled-program path for CPU
    // solve/svd/eigh.
    let ops = [
        LinalgOp::Cholesky,
        LinalgOp::Lu,
        LinalgOp::LuFactor,
        LinalgOp::LuSolvePrepared {
            transpose_a: false,
            conjugate_a: false,
        },
        LinalgOp::LuSolvePrepared {
            transpose_a: false,
            conjugate_a: true,
        },
        LinalgOp::LuSolvePrepared {
            transpose_a: true,
            conjugate_a: false,
        },
        LinalgOp::LuSolvePrepared {
            transpose_a: true,
            conjugate_a: true,
        },
        LinalgOp::SignDetFromLuFactor,
        LinalgOp::LogAbsDetFromLuFactor,
        LinalgOp::FullPivLu,
        LinalgOp::FullPivLuSolve { transpose_a: false },
        LinalgOp::FullPivLuSolve { transpose_a: true },
        LinalgOp::Solve,
        LinalgOp::LuFactorSolve,
        LinalgOp::Svd {
            derivative_eps: 0.0,
            gauge: SvdGauge::Raw,
            driver: SvdDriver::Auto,
        },
        LinalgOp::SvdVals {
            derivative_eps: 0.0,
            driver: SvdDriver::Auto,
        },
        LinalgOp::Qr {
            gauge: QrGauge::Raw,
        },
        LinalgOp::Eigh {
            derivative_eps: 0.0,
            gauge: EighGauge::Raw,
            driver: EighDriver::Auto,
            batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
            uplo: crate::flags::Uplo::Lower,
        },
        LinalgOp::EighVals {
            derivative_eps: 0.0,
            driver: EighDriver::Auto,
        },
        LinalgOp::Eig {
            input_dtype: DType::F64,
        },
        LinalgOp::EigVals {
            input_dtype: DType::F64,
        },
        LinalgOp::TriangularSolve {
            left_side: false,
            lower: false,
            transpose_a: false,
            unit_diagonal: false,
        },
        LinalgOp::HouseholderQrFactor,
        LinalgOp::HouseholderQrFromFactors,
        LinalgOp::HouseholderQrAppend,
        LinalgOp::HouseholderQrR {
            gauge: QrGauge::Raw,
        },
        LinalgOp::HouseholderQrQColumns {
            start: 0,
            end: 1,
            gauge: QrGauge::Raw,
        },
        LinalgOp::HouseholderQrThinQ {
            gauge: QrGauge::Raw,
        },
        LinalgOp::HouseholderQrAppendTangent,
        LinalgOp::HouseholderQrSplitTangent { right: false },
        LinalgOp::HouseholderQrSplitTangent { right: true },
    ];
    for op in ops {
        let admitted =
            super::linalg_borrowed_engine_supported::<CpuEngine>(&LinalgExtensionOp::new(op));
        assert!(
            admitted,
            "the CPU linalg session executor runs every op; admission must not narrow: {op:?}"
        );
    }

    // Full-matrices SVD is now implemented by the CPU provider, so the
    // type-only seam admits it like every other CPU linalg kernel.
    let svd_full = LinalgExtensionOp::new(LinalgOp::SvdFull);
    assert!(
        super::linalg_borrowed_engine_supported::<CpuEngine>(&svd_full),
        "SvdFull must be admitted on CPU: faer executes it in-session"
    );
}

#[test]
fn extension_reads_preserve_strided_inputs() {
    use tenferro_cpu::with_cpu_engine;
    use tenferro_tensor::{TensorRead, TensorView};

    // Owned, compact, transposed and offset reads describe the same spectrum.
    let input = Tensor::from_vec_col_major([2, 3], vec![3., 0., 0., 2., 0., 0.]).unwrap();
    let typed = input.as_typed::<f64>().unwrap();
    let offset_data = [99., 99., 3., 0., 0., 2., 0., 0.];
    let offset =
        tenferro_tensor::TypedTensorView::from_slice([2, 3], [1, 2], 2, &offset_data).unwrap();
    let reads = [
        TensorRead::from_tensor(&input),
        TensorRead::from_view(TensorView::F64(typed.as_view())),
        TensorRead::from_view(TensorView::F64(
            typed.as_view().transpose_view([1, 0]).unwrap(),
        )),
        TensorRead::from_view(TensorView::F64(offset)),
    ];
    let mut backend = tenferro_cpu::CpuEngine::serial();
    for read in reads {
        let outputs = with_cpu_engine(&mut backend, |session| {
            super::execute_linalg_extension_reads_in_session(
                &LinalgExtensionOp::new(LinalgOp::SvdVals {
                    derivative_eps: 0.0,
                    driver: SvdDriver::Auto,
                }),
                &[read],
                session,
            )
        })
        .unwrap()
        .unwrap();
        let values = outputs[0].as_slice::<f64>().unwrap();
        assert_eq!(values.len(), 2);
        assert!((values[0] - 3.).abs() < 1e-12);
        assert!((values[1] - 2.).abs() < 1e-12);
    }
    assert_eq!(input.as_slice::<f64>().unwrap(), &[3., 0., 0., 2., 0., 0.]);
    assert_eq!(offset_data, [99., 99., 3., 0., 0., 2., 0., 0.]);
}

#[test]
fn read_capable_extension_ops_dispatch_before_owned_fallback() {
    let source = include_str!("../extension.rs");
    let body = source
        .split("fn execute_linalg_extension_reads_in_session")
        .nth(1)
        .unwrap()
        .split("let materialized_inputs")
        .next()
        .unwrap()
        // rustfmt may break the `session\n    .hook(` call chain across lines.
        .split_whitespace()
        .collect::<String>();
    for hook in [
        "svd_with_options_read",
        "svd_full_read",
        "svd_values_with_driver_read",
        "qr_with_options_read",
        "rank_revealing_qr_read",
        "eigh_with_options_read",
        "eigh_values_with_driver_read",
        "eig_values_read",
        "solve_read",
        "lu_read",
        "full_piv_lu_read",
        "eig_read",
        "cholesky_read",
        "triangular_solve_read",
    ] {
        assert!(
            body.contains(&format!("session.{hook}(")),
            "missing direct read hook: {hook}"
        );
    }
}

#[test]
fn infer_output_meta_returns_error_on_input_count_mismatch() {
    let op = LinalgExtensionOp::new(LinalgOp::Cholesky);

    let err = invoke_extension_shape_inference(&op, &[], &[]).unwrap_err();

    assert!(matches!(
        err,
        Error::Validation {
            op: "extension",
            source,
        } if source.to_string().contains(LINALG_EXTENSION_FAMILY_ID)
    ));
}

#[test]
fn compact_qr_metadata_enforces_state_and_factor_invariants() {
    let packed = [SymDim::from(4), SymDim::from(3)];
    let coeff = [SymDim::from(3)];
    let thin_q = LinalgExtensionOp::new(LinalgOp::HouseholderQrThinQ {
        gauge: QrGauge::PositiveDiagonal,
    });
    let inferred =
        invoke_extension_shape_inference(&thin_q, &[DType::F64, DType::F64], &[&packed, &coeff])
            .unwrap();
    assert_eq!(
        inferred.output_metas[0].1,
        vec![SymDim::from(4), SymDim::from(3)]
    );

    let bad_coeff = [SymDim::from(2)];
    assert!(invoke_extension_shape_inference(
        &thin_q,
        &[DType::F64, DType::F64],
        &[&packed, &bad_coeff],
    )
    .is_err());

    let q = [SymDim::from(4), SymDim::from(2)];
    let bad_r = [SymDim::from(3), SymDim::from(3)];
    let from_factors = LinalgExtensionOp::new(LinalgOp::HouseholderQrFromFactors);
    assert!(invoke_extension_shape_inference(
        &from_factors,
        &[DType::F64, DType::F64],
        &[&q, &bad_r],
    )
    .is_err());

    let bad_block = [SymDim::from(3), SymDim::from(1)];
    let append = LinalgExtensionOp::new(LinalgOp::HouseholderQrAppend);
    assert!(invoke_extension_shape_inference(
        &append,
        &[DType::F64, DType::F64, DType::F64],
        &[&q, &[SymDim::from(2)], &bad_block],
    )
    .is_err());

    let block_tangent = [SymDim::from(4), SymDim::from(1)];
    let append_tangent = LinalgExtensionOp::new(LinalgOp::HouseholderQrAppendTangent);
    assert!(invoke_extension_shape_inference(
        &append_tangent,
        &[DType::F64; 4],
        &[&q, &block_tangent, &q, &bad_block],
    )
    .is_err());
}

#[test]
fn extension_dtype_promotion_delegates_to_canonical_tensor_rules() {
    let source = include_str!("../extension.rs");
    assert!(
        !source.contains("fn promote_dtype("),
        "linalg extension metadata must not duplicate the canonical dtype promotion lattice"
    );

    let dtypes = [
        DType::Bool,
        DType::I32,
        DType::I64,
        DType::F32,
        DType::F64,
        DType::C32,
        DType::C64,
    ];
    for lhs in dtypes {
        for rhs in dtypes {
            assert_eq!(
                promote_dtypes(&[lhs, rhs]),
                tenferro_tensor::validate::promote_dtype(lhs, rhs),
                "promotion mismatch for {lhs:?}, {rhs:?}"
            );
        }
    }
}

#[test]
fn svd_driver_is_part_of_op_identity_and_survives_pruning() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;

    fn payload_hash(op: &LinalgExtensionOp) -> u64 {
        let mut hasher = DefaultHasher::new();
        op.payload_hash(&mut hasher);
        hasher.finish()
    }

    let make = |driver: SvdDriver| {
        LinalgExtensionOp::new(LinalgOp::Svd {
            derivative_eps: 1.0e-12,
            gauge: SvdGauge::Raw,
            driver,
        })
    };
    let auto = make(SvdDriver::Auto);
    let gesvd = make(SvdDriver::QrBased);
    let gesvdj = make(SvdDriver::Jacobi);
    let xgesvdp = make(SvdDriver::Polar);
    for other in [&auto, &gesvd, &gesvdj] {
        assert!(!xgesvdp.payload_eq(other));
        assert_ne!(payload_hash(&xgesvdp), payload_hash(other));
    }
    let polar_values = xgesvdp.prune_outputs(&[false, true, false]).unwrap();
    let polar_values = polar_values
        .as_any()
        .downcast_ref::<LinalgExtensionOp>()
        .unwrap();
    assert_eq!(
        polar_values.op(),
        LinalgOp::SvdVals {
            derivative_eps: 1.0e-12,
            driver: SvdDriver::Polar,
        }
    );
    for driver in [SvdDriver::Auto, SvdDriver::QrBased, SvdDriver::Jacobi] {
        let other = LinalgExtensionOp::new(LinalgOp::SvdVals {
            derivative_eps: 1.0e-12,
            driver,
        });
        assert!(!polar_values.payload_eq(&other));
        assert_ne!(payload_hash(polar_values), payload_hash(&other));
    }

    // Drivers are part of the traced op identity: a forced-driver SVD must not
    // be deduplicated against the default policy op.
    assert!(!auto.payload_eq(&gesvd));
    assert!(!gesvd.payload_eq(&gesvdj));
    assert!(gesvd.payload_eq(&make(SvdDriver::QrBased)));
    assert_ne!(payload_hash(&auto), payload_hash(&gesvd));
    assert_ne!(payload_hash(&gesvd), payload_hash(&gesvdj));
    assert_eq!(
        payload_hash(&gesvd),
        payload_hash(&make(SvdDriver::QrBased))
    );

    // Pruning `U`/`Vt` keeps the caller's kernel choice on the values-only op.
    let pruned = gesvd
        .prune_outputs(&[false, true, false])
        .expect("S-only SVD should prune to SvdVals");
    let pruned = pruned
        .as_any()
        .downcast_ref::<LinalgExtensionOp>()
        .expect("pruned SVD op should stay in linalg family");
    assert_eq!(
        pruned.op(),
        LinalgOp::SvdVals {
            derivative_eps: 1.0e-12,
            driver: SvdDriver::QrBased,
        }
    );
    let pruned_auto = LinalgExtensionOp::new(LinalgOp::SvdVals {
        derivative_eps: 1.0e-12,
        driver: SvdDriver::Auto,
    });
    assert!(!pruned.payload_eq(&pruned_auto));
    assert_ne!(payload_hash(pruned), payload_hash(&pruned_auto));
}

#[test]
fn decomposition_value_outputs_prune_to_values_only_ops() {
    let svd = LinalgExtensionOp::new(LinalgOp::Svd {
        derivative_eps: 1.0e-12,
        gauge: SvdGauge::CanonicalPivot,
        driver: SvdDriver::Auto,
    });
    let pruned_svd = svd
        .prune_outputs(&[false, true, false])
        .expect("S-only SVD should prune to SvdVals");
    let pruned_svd = pruned_svd
        .as_any()
        .downcast_ref::<LinalgExtensionOp>()
        .expect("pruned SVD op should stay in linalg family");
    assert_eq!(
        pruned_svd.op(),
        LinalgOp::SvdVals {
            derivative_eps: 1.0e-12,
            driver: SvdDriver::Auto,
        }
    );

    let eigh = LinalgExtensionOp::new(LinalgOp::Eigh {
        derivative_eps: 1.0e-12,
        gauge: EighGauge::Raw,
        driver: EighDriver::Jacobi,
        batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
        uplo: crate::flags::Uplo::Lower,
    });
    let pruned_eigh = eigh
        .prune_outputs(&[true, false])
        .expect("eigenvalue-only Hermitian eigendecomposition should prune to EighVals");
    let pruned_eigh = pruned_eigh
        .as_any()
        .downcast_ref::<LinalgExtensionOp>()
        .expect("pruned Eigh op should stay in linalg family");
    assert_eq!(
        pruned_eigh.op(),
        LinalgOp::EighVals {
            derivative_eps: 1.0e-12,
            driver: EighDriver::Jacobi,
        }
    );

    let eig = LinalgExtensionOp::new(LinalgOp::Eig {
        input_dtype: DType::F64,
    });
    let pruned_eig = eig
        .prune_outputs(&[true, false])
        .expect("eigenvalue-only general eigendecomposition should prune to EigVals");
    let pruned_eig = pruned_eig
        .as_any()
        .downcast_ref::<LinalgExtensionOp>()
        .expect("pruned Eig op should stay in linalg family");
    assert_eq!(
        pruned_eig.op(),
        LinalgOp::EigVals {
            input_dtype: DType::F64
        }
    );
}

#[test]
fn canonical_pivot_svd_gauge_flips_real_vectors_and_vt_rows_together() {
    let mut outputs = vec![
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, -2.0, -3.0, 0.5]).unwrap(),
        Tensor::from_vec_col_major(vec![2], vec![4.0_f64, 1.0]).unwrap(),
        Tensor::from_vec_col_major(vec![2, 2], vec![10.0_f64, 20.0, 30.0, 40.0]).unwrap(),
    ];

    apply_svd_gauge(SvdGauge::CanonicalPivot, &mut outputs).unwrap();

    assert_eq!(
        outputs[0].as_slice::<f64>().unwrap(),
        &[-1.0, 2.0, 3.0, -0.5]
    );
    assert_eq!(
        outputs[2].as_slice::<f64>().unwrap(),
        &[-10.0, -20.0, -30.0, -40.0]
    );
}

#[test]
fn canonical_pivot_svd_gauge_removes_complex_pivot_phase() {
    let mut outputs = vec![
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2, 1],
                vec![Complex64::new(1.0, 1.0), Complex64::new(0.1, 0.0)],
            )
            .unwrap(),
        ),
        Tensor::from_vec_col_major(vec![1], vec![2.0_f64]).unwrap(),
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![1, 2],
                vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, 4.0)],
            )
            .unwrap(),
        ),
    ];

    apply_svd_gauge(SvdGauge::CanonicalPivot, &mut outputs).unwrap();

    let scale = 2.0_f64.sqrt();
    let u = outputs[0].as_slice::<Complex64>().unwrap();
    assert!((u[0].re - scale).abs() < 1.0e-12);
    assert!(u[0].im.abs() < 1.0e-12);
    assert!((u[1].re - 0.1 / scale).abs() < 1.0e-12);
    assert!((u[1].im + 0.1 / scale).abs() < 1.0e-12);

    let vt = outputs[2].as_slice::<Complex64>().unwrap();
    assert!((vt[0].re - scale).abs() < 1.0e-12);
    assert!((vt[0].im - scale).abs() < 1.0e-12);
    assert!((vt[1].re + 1.0 / scale).abs() < 1.0e-12);
    assert!((vt[1].im - 7.0 / scale).abs() < 1.0e-12);
}

#[test]
fn canonical_svd_gauge_rejects_batch_product_overflow() {
    let error = canonical_svd_gauge_layout(1, 1, 1, &[usize::MAX, 2])
        .expect_err("overflowing SVD batch shape should be rejected");

    assert!(matches!(
        error,
        Error::Validation {
            op: "tenferro-linalg.svd",
            ..
        }
    ));
    assert!(error.to_string().contains("canonical SVD batch"));
}

#[test]
fn canonical_svd_gauge_rejects_u_batch_span_overflow() {
    let error = canonical_svd_gauge_layout(usize::MAX, 2, 1, &[])
        .expect_err("overflowing U batch span should be rejected");

    assert!(matches!(
        error,
        Error::Validation {
            op: "tenferro-linalg.svd",
            ..
        }
    ));
    assert!(error.to_string().contains("canonical SVD U batch"));
}

#[test]
fn canonical_svd_gauge_rejects_vt_batch_span_overflow() {
    let error = canonical_svd_gauge_layout(1, usize::MAX, 2, &[])
        .expect_err("overflowing VT batch span should be rejected");

    assert!(matches!(
        error,
        Error::Validation {
            op: "tenferro-linalg.svd",
            ..
        }
    ));
    assert!(error.to_string().contains("canonical SVD VT batch"));
}

#[test]
fn canonical_svd_gauge_rejects_u_storage_span_overflow() {
    let error = canonical_svd_gauge_layout(usize::MAX, 1, 1, &[2])
        .expect_err("overflowing U storage span should be rejected");

    assert!(matches!(
        error,
        Error::Validation {
            op: "tenferro-linalg.svd",
            ..
        }
    ));
    assert!(error.to_string().contains("canonical SVD U storage"));
}

#[test]
fn canonical_svd_gauge_rejects_vt_storage_span_overflow() {
    let error = canonical_svd_gauge_layout(1, 1, usize::MAX, &[2])
        .expect_err("overflowing VT storage span should be rejected");

    assert!(matches!(
        error,
        Error::Validation {
            op: "tenferro-linalg.svd",
            ..
        }
    ));
    assert!(error.to_string().contains("canonical SVD VT storage"));
}

#[test]
fn canonical_svd_gauge_rejects_short_u_storage() {
    let layout = canonical_svd_gauge_layout(1, 1, 1, &[2]).unwrap();
    let error = layout
        .validate_storage(1, 2)
        .expect_err("short U storage should be rejected before gauge indexing");

    assert!(matches!(
        error,
        Error::Validation {
            op: "tenferro-linalg.svd",
            ..
        }
    ));
    assert!(error
        .to_string()
        .contains("expected U storage length 2, got 1"));
}

#[test]
fn canonical_pivot_svd_gauge_handles_batched_f32_and_c32_outputs() {
    let mut real_outputs = vec![
        Tensor::from_vec_col_major(vec![2, 1, 2], vec![-2.0_f32, 1.0, 0.5, -3.0]).unwrap(),
        Tensor::from_vec_col_major(vec![1, 2], vec![2.0_f32, 3.0]).unwrap(),
        Tensor::from_vec_col_major(vec![1, 2, 2], vec![10.0_f32, 20.0, 30.0, 40.0]).unwrap(),
    ];

    apply_svd_gauge(SvdGauge::CanonicalPivot, &mut real_outputs).unwrap();

    assert_eq!(
        real_outputs[0].as_slice::<f32>().unwrap(),
        &[2.0, -1.0, -0.5, 3.0]
    );
    assert_eq!(
        real_outputs[2].as_slice::<f32>().unwrap(),
        &[-10.0, -20.0, -30.0, -40.0]
    );

    let mut complex_outputs = vec![
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(
                vec![1, 1, 2],
                vec![Complex32::new(1.0, 1.0), Complex32::new(0.0, -2.0)],
            )
            .unwrap(),
        ),
        Tensor::from_vec_col_major(vec![1, 2], vec![2.0_f32, 3.0]).unwrap(),
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(
                vec![1, 1, 2],
                vec![Complex32::new(2.0, 0.0), Complex32::new(3.0, 0.0)],
            )
            .unwrap(),
        ),
    ];

    apply_svd_gauge(SvdGauge::CanonicalPivot, &mut complex_outputs).unwrap();

    let scale = 2.0_f32.sqrt();
    let u = complex_outputs[0].as_slice::<Complex32>().unwrap();
    assert!((u[0].re - scale).abs() < 1.0e-6);
    assert!(u[0].im.abs() < 1.0e-6);
    assert!((u[1].re - 2.0).abs() < 1.0e-6);
    assert!(u[1].im.abs() < 1.0e-6);
    let vt = complex_outputs[2].as_slice::<Complex32>().unwrap();
    assert!((vt[0].re - scale).abs() < 1.0e-6);
    assert!((vt[0].im - scale).abs() < 1.0e-6);
    assert!(vt[1].re.abs() < 1.0e-6);
    assert!((vt[1].im + 3.0).abs() < 1.0e-6);
}

#[test]
fn canonical_pivot_svd_gauge_accepts_zero_batch() {
    let mut outputs = vec![
        Tensor::from_vec_col_major(vec![2, 1, 0], Vec::<f64>::new()).unwrap(),
        Tensor::from_vec_col_major(vec![1, 0], Vec::<f64>::new()).unwrap(),
        Tensor::from_vec_col_major(vec![1, 2, 0], Vec::<f64>::new()).unwrap(),
    ];

    apply_svd_gauge(SvdGauge::CanonicalPivot, &mut outputs).unwrap();

    assert!(outputs[0].as_slice::<f64>().unwrap().is_empty());
    assert!(outputs[2].as_slice::<f64>().unwrap().is_empty());
}

#[test]
fn canonical_pivot_eigh_gauge_flips_real_eigenvector_columns() {
    let mut outputs = vec![
        Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 3.0]).unwrap(),
        Tensor::from_vec_col_major(vec![2, 2], vec![-0.9_f64, 0.2, -0.8, 0.1]).unwrap(),
    ];
    let before_reconstruction = reconstruct_eigh_f64(
        outputs[0].as_slice::<f64>().unwrap(),
        outputs[1].as_slice::<f64>().unwrap(),
        2,
    );

    apply_eigh_gauge(EighGauge::CanonicalPivot, &mut outputs).unwrap();

    assert_eq!(
        outputs[1].as_slice::<f64>().unwrap(),
        &[0.9, -0.2, 0.8, -0.1]
    );
    let after_reconstruction = reconstruct_eigh_f64(
        outputs[0].as_slice::<f64>().unwrap(),
        outputs[1].as_slice::<f64>().unwrap(),
        2,
    );
    assert_slice_close_f64(&after_reconstruction, &before_reconstruction, 1.0e-12);
}

#[test]
fn canonical_pivot_eigh_gauge_removes_complex_eigenvector_phase() {
    let mut outputs = vec![
        Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap(),
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex64::new(1.0, 1.0),
                    Complex64::new(0.1, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(1.0, 0.0),
                ],
            )
            .unwrap(),
        ),
    ];
    let before_reconstruction = reconstruct_eigh_c64(
        outputs[0].as_slice::<f64>().unwrap(),
        outputs[1].as_slice::<Complex64>().unwrap(),
        2,
    );

    apply_eigh_gauge(EighGauge::CanonicalPivot, &mut outputs).unwrap();

    let scale = 2.0_f64.sqrt();
    let vectors = outputs[1].as_slice::<Complex64>().unwrap();
    assert!((vectors[0].re - scale).abs() < 1.0e-12);
    assert!(vectors[0].im.abs() < 1.0e-12);
    assert!((vectors[1].re - 0.1 / scale).abs() < 1.0e-12);
    assert!((vectors[1].im + 0.1 / scale).abs() < 1.0e-12);
    let after_reconstruction = reconstruct_eigh_c64(
        outputs[0].as_slice::<f64>().unwrap(),
        outputs[1].as_slice::<Complex64>().unwrap(),
        2,
    );
    assert_slice_close_c64(&after_reconstruction, &before_reconstruction, 1.0e-12);
}

#[test]
fn eigh_gauge_covers_f32_and_c32_paths() {
    let mut real_outputs = vec![
        Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 3.0]).unwrap(),
        Tensor::from_vec_col_major(vec![2, 2], vec![-0.7_f32, 0.2, 0.5, -0.8]).unwrap(),
    ];
    let before_real = reconstruct_eigh_f64(
        &real_outputs[0]
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>(),
        &real_outputs[1]
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>(),
        2,
    );

    apply_eigh_gauge(EighGauge::CanonicalPivot, &mut real_outputs).unwrap();

    assert_eq!(
        real_outputs[1].as_slice::<f32>().unwrap(),
        &[0.7, -0.2, -0.5, 0.8]
    );
    let after_real = reconstruct_eigh_f64(
        &real_outputs[0]
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>(),
        &real_outputs[1]
            .as_slice::<f32>()
            .unwrap()
            .iter()
            .map(|&value| f64::from(value))
            .collect::<Vec<_>>(),
        2,
    );
    assert_slice_close_f64(&after_real, &before_real, 1.0e-6);

    let mut complex_outputs = vec![
        Tensor::from_vec_col_major(vec![2], vec![2.0_f32, 3.0]).unwrap(),
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex32::new(1.0, 1.0),
                    Complex32::new(0.1, 0.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(0.0, 0.0),
                ],
            )
            .unwrap(),
        ),
    ];

    apply_eigh_gauge(EighGauge::CanonicalPivot, &mut complex_outputs).unwrap();

    let scale = 2.0_f32.sqrt();
    let vectors = complex_outputs[1].as_slice::<Complex32>().unwrap();
    assert!((vectors[0].re - scale).abs() < 1.0e-6);
    assert!(vectors[0].im.abs() < 1.0e-6);
    assert!((vectors[1].re - 0.1 / scale).abs() < 1.0e-6);
    assert!((vectors[1].im + 0.1 / scale).abs() < 1.0e-6);
    assert_eq!(vectors[2], Complex32::new(0.0, 0.0));
    assert_eq!(vectors[3], Complex32::new(0.0, 0.0));
}

#[test]
fn positive_diagonal_qr_gauge_flips_real_q_columns_and_r_rows() {
    let mut outputs = vec![
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap(),
        Tensor::from_vec_col_major(vec![2, 2], vec![-5.0_f64, 0.0, 6.0, -7.0]).unwrap(),
    ];
    let before_product = matmul_f64(
        outputs[0].as_slice::<f64>().unwrap(),
        outputs[1].as_slice::<f64>().unwrap(),
        2,
        2,
        2,
    );

    apply_qr_gauge(QrGauge::PositiveDiagonal, &mut outputs).unwrap();

    assert_eq!(
        outputs[0].as_slice::<f64>().unwrap(),
        &[-1.0, -2.0, -3.0, -4.0]
    );
    assert_eq!(
        outputs[1].as_slice::<f64>().unwrap(),
        &[5.0, -0.0, -6.0, 7.0]
    );
    let after_product = matmul_f64(
        outputs[0].as_slice::<f64>().unwrap(),
        outputs[1].as_slice::<f64>().unwrap(),
        2,
        2,
        2,
    );
    assert_slice_close_f64(&after_product, &before_product, 1.0e-12);
}

#[test]
fn positive_diagonal_qr_gauge_removes_complex_diagonal_phase() {
    let mut outputs = vec![
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2, 1],
                vec![Complex64::new(2.0, 0.0), Complex64::new(0.0, 1.0)],
            )
            .unwrap(),
        ),
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![1, 2],
                vec![Complex64::new(1.0, 1.0), Complex64::new(3.0, 4.0)],
            )
            .unwrap(),
        ),
    ];
    let before_product = matmul_c64(
        outputs[0].as_slice::<Complex64>().unwrap(),
        outputs[1].as_slice::<Complex64>().unwrap(),
        2,
        1,
        2,
    );

    apply_qr_gauge(QrGauge::PositiveDiagonal, &mut outputs).unwrap();

    let scale = 2.0_f64.sqrt();
    let q = outputs[0].as_slice::<Complex64>().unwrap();
    assert!((q[0].re - scale).abs() < 1.0e-12);
    assert!((q[0].im - scale).abs() < 1.0e-12);
    assert!((q[1].re + 1.0 / scale).abs() < 1.0e-12);
    assert!((q[1].im - 1.0 / scale).abs() < 1.0e-12);

    let r = outputs[1].as_slice::<Complex64>().unwrap();
    assert!((r[0].re - scale).abs() < 1.0e-12);
    assert!(r[0].im.abs() < 1.0e-12);
    assert!((r[1].re - 7.0 / scale).abs() < 1.0e-12);
    assert!((r[1].im - 1.0 / scale).abs() < 1.0e-12);
    let after_product = matmul_c64(
        outputs[0].as_slice::<Complex64>().unwrap(),
        outputs[1].as_slice::<Complex64>().unwrap(),
        2,
        1,
        2,
    );
    assert_slice_close_c64(&after_product, &before_product, 1.0e-12);
}

#[test]
fn qr_gauge_covers_f32_and_c32_paths() {
    let mut real_outputs = vec![
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 2.0, 3.0, 4.0]).unwrap(),
        Tensor::from_vec_col_major(vec![2, 2], vec![-5.0_f32, 0.0, 6.0, -7.0]).unwrap(),
    ];

    apply_qr_gauge(QrGauge::PositiveDiagonal, &mut real_outputs).unwrap();

    assert_eq!(
        real_outputs[0].as_slice::<f32>().unwrap(),
        &[-1.0, -2.0, -3.0, -4.0]
    );
    assert_eq!(
        real_outputs[1].as_slice::<f32>().unwrap(),
        &[5.0, -0.0, -6.0, 7.0]
    );

    let mut complex_outputs = vec![
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex32::new(2.0, 0.0),
                    Complex32::new(0.0, 1.0),
                    Complex32::new(0.5, 0.0),
                    Complex32::new(1.0, 0.0),
                ],
            )
            .unwrap(),
        ),
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex32::new(1.0, 1.0),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(3.0, 4.0),
                    Complex32::new(0.0, 0.0),
                ],
            )
            .unwrap(),
        ),
    ];

    apply_qr_gauge(QrGauge::PositiveDiagonal, &mut complex_outputs).unwrap();

    let scale = 2.0_f32.sqrt();
    let q = complex_outputs[0].as_slice::<Complex32>().unwrap();
    assert!((q[0].re - scale).abs() < 1.0e-6);
    assert!((q[0].im - scale).abs() < 1.0e-6);
    assert!((q[1].re + 1.0 / scale).abs() < 1.0e-6);
    assert!((q[1].im - 1.0 / scale).abs() < 1.0e-6);
    assert_eq!(q[2], Complex32::new(0.5, 0.0));
    assert_eq!(q[3], Complex32::new(1.0, 0.0));

    let r = complex_outputs[1].as_slice::<Complex32>().unwrap();
    assert!((r[0].re - scale).abs() < 1.0e-6);
    assert!(r[0].im.abs() < 1.0e-6);
    assert!((r[2].re - 7.0 / scale).abs() < 1.0e-6);
    assert!((r[2].im - 1.0 / scale).abs() < 1.0e-6);
    assert_eq!(r[3], Complex32::new(0.0, 0.0));
}

#[test]
fn raw_gauges_leave_outputs_unchanged() {
    let mut eigh_outputs = vec![
        Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap(),
        Tensor::from_vec_col_major(vec![2, 2], vec![-1.0_f64, 0.0, 0.0, -1.0]).unwrap(),
    ];
    let original_vectors = eigh_outputs[1].as_slice::<f64>().unwrap().to_vec();

    apply_eigh_gauge(EighGauge::Raw, &mut eigh_outputs).unwrap();

    assert_eq!(eigh_outputs[1].as_slice::<f64>().unwrap(), original_vectors);

    let mut qr_outputs = vec![
        Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 2.0]).unwrap(),
        Tensor::from_vec_col_major(vec![1, 2], vec![-3.0_f64, 4.0]).unwrap(),
    ];
    let original_q = qr_outputs[0].as_slice::<f64>().unwrap().to_vec();
    let original_r = qr_outputs[1].as_slice::<f64>().unwrap().to_vec();

    apply_qr_gauge(QrGauge::Raw, &mut qr_outputs).unwrap();

    assert_eq!(qr_outputs[0].as_slice::<f64>().unwrap(), original_q);
    assert_eq!(qr_outputs[1].as_slice::<f64>().unwrap(), original_r);
}

#[test]
fn gauge_validation_errors_cover_malformed_outputs() {
    assert_invalid_config(apply_eigh_gauge(EighGauge::CanonicalPivot, &mut []));

    let mut bad_eigh_rank = vec![
        Tensor::from_vec_col_major(vec![], vec![1.0_f64]).unwrap(),
        Tensor::from_vec_col_major(vec![1, 1], vec![1.0_f64]).unwrap(),
    ];
    assert_invalid_config(apply_eigh_gauge(
        EighGauge::CanonicalPivot,
        &mut bad_eigh_rank,
    ));

    let mut bad_eigh_shape = vec![
        Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap(),
        Tensor::from_vec_col_major(vec![2, 1], vec![1.0_f64, 0.0]).unwrap(),
    ];
    assert_invalid_config(apply_eigh_gauge(
        EighGauge::CanonicalPivot,
        &mut bad_eigh_shape,
    ));

    let mut bad_eigh_dtype = vec![
        Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap(),
        Tensor::from_vec_col_major(vec![1, 1], vec![1_i32]).unwrap(),
    ];
    assert!(matches!(
        apply_eigh_gauge(EighGauge::CanonicalPivot, &mut bad_eigh_dtype),
        Err(Error::Unsupported { .. })
    ));

    assert_invalid_config(apply_qr_gauge(QrGauge::PositiveDiagonal, &mut []));

    let mut bad_qr_rank = vec![
        Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap(),
        Tensor::from_vec_col_major(vec![1, 1], vec![1.0_f64]).unwrap(),
    ];
    assert_invalid_config(apply_qr_gauge(QrGauge::PositiveDiagonal, &mut bad_qr_rank));

    let mut bad_qr_shape = vec![
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap(),
        Tensor::from_vec_col_major(vec![1, 2], vec![1.0_f64, 0.0]).unwrap(),
    ];
    assert_invalid_config(apply_qr_gauge(QrGauge::PositiveDiagonal, &mut bad_qr_shape));

    let mut bad_qr_dtype = vec![
        Tensor::from_vec_col_major(vec![1, 1], vec![1.0_f64]).unwrap(),
        Tensor::from_vec_col_major(vec![1, 1], vec![1.0_f32]).unwrap(),
    ];
    assert!(matches!(
        apply_qr_gauge(QrGauge::PositiveDiagonal, &mut bad_qr_dtype),
        Err(Error::Validation {
            source: tenferro_tensor::ValidationError::DTypeMismatch { .. },
            ..
        })
    ));
}

fn reconstruct_eigh_f64(values: &[f64], vectors: &[f64], n: usize) -> Vec<f64> {
    let mut output = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..n {
            let mut sum = 0.0;
            for eig in 0..n {
                sum += vectors[row + n * eig] * values[eig] * vectors[col + n * eig];
            }
            output[row + n * col] = sum;
        }
    }
    output
}

fn reconstruct_eigh_c64(values: &[f64], vectors: &[Complex64], n: usize) -> Vec<Complex64> {
    let mut output = vec![Complex64::new(0.0, 0.0); n * n];
    for col in 0..n {
        for row in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for eig in 0..n {
                sum += vectors[row + n * eig] * values[eig] * vectors[col + n * eig].conj();
            }
            output[row + n * col] = sum;
        }
    }
    output
}

fn matmul_f64(lhs: &[f64], rhs: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut output = vec![0.0; m * n];
    for col in 0..n {
        for row in 0..m {
            let mut sum = 0.0;
            for inner in 0..k {
                sum += lhs[row + m * inner] * rhs[inner + k * col];
            }
            output[row + m * col] = sum;
        }
    }
    output
}

fn matmul_c64(
    lhs: &[Complex64],
    rhs: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<Complex64> {
    let mut output = vec![Complex64::new(0.0, 0.0); m * n];
    for col in 0..n {
        for row in 0..m {
            let mut sum = Complex64::new(0.0, 0.0);
            for inner in 0..k {
                sum += lhs[row + m * inner] * rhs[inner + k * col];
            }
            output[row + m * col] = sum;
        }
    }
    output
}

fn assert_slice_close_f64(actual: &[f64], expected: &[f64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tol,
            "index {index}: actual={actual}, expected={expected}, tol={tol}"
        );
    }
}

fn assert_slice_close_c64(actual: &[Complex64], expected: &[Complex64], tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).norm() <= tol,
            "index {index}: actual={actual:?}, expected={expected:?}, tol={tol}"
        );
    }
}

fn assert_invalid_config(result: tenferro_tensor::Result<()>) {
    assert!(matches!(result, Err(Error::Validation { .. })));
}

// Regression tests for the canonical-pivot overflow (the four `canonical_pivot_*_picks_larger_overflow_scale_*`
// tests below, eigh/svd x c64/c32): the complex pivot search must not square
// entries. Above ~1.3e154 (f64) or ~1.8e19 (f32) `norm_sqr` is `inf` (squaring
// overflows there), two such entries tie, and row 0 wins.
// Each column below has the larger-magnitude entry in row 1.

#[test]
fn canonical_pivot_eigh_gauge_picks_larger_overflow_scale_c64_entry() {
    let a = 2.0_f64.powi(520);
    let mut outputs = vec![
        Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap(),
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex64::new(a, 0.0),
                    Complex64::new(0.0, 2.0 * a),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(1.0, 0.0),
                ],
            )
            .unwrap(),
        ),
    ];

    apply_eigh_gauge(EighGauge::CanonicalPivot, &mut outputs).unwrap();

    let vectors = outputs[1].as_slice::<Complex64>().unwrap();
    // Row 1 (magnitude 2a) is the pivot and becomes positive-real.
    assert_eq!(vectors[1], Complex64::new(2.0 * a, 0.0));
    assert_eq!(vectors[0], Complex64::new(0.0, -a));
    assert_eq!(vectors[3], Complex64::new(1.0, 0.0));
}

#[test]
fn canonical_pivot_eigh_gauge_picks_larger_overflow_scale_c32_entry() {
    let a = 1.0e30_f32;
    let mut outputs = vec![
        Tensor::from_vec_col_major(vec![2], vec![1.0_f32, 2.0]).unwrap(),
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(
                vec![2, 2],
                vec![
                    Complex32::new(a, 0.0),
                    Complex32::new(0.0, 2.0 * a),
                    Complex32::new(0.0, 0.0),
                    Complex32::new(1.0, 0.0),
                ],
            )
            .unwrap(),
        ),
    ];

    apply_eigh_gauge(EighGauge::CanonicalPivot, &mut outputs).unwrap();

    let vectors = outputs[1].as_slice::<Complex32>().unwrap();
    assert!((vectors[1].re - 2.0 * a).abs() <= 1.0e-6 * a);
    assert!(vectors[1].im.abs() <= 1.0e-6 * a);
    assert!(vectors[0].re.abs() <= 1.0e-6 * a);
    assert!((vectors[0].im + a).abs() <= 1.0e-6 * a);
    assert_eq!(vectors[3], Complex32::new(1.0, 0.0));
}

#[test]
fn canonical_pivot_svd_gauge_picks_larger_overflow_scale_c64_entry() {
    let a = 2.0_f64.powi(520);
    let mut outputs = vec![
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(
                vec![2, 1, 1],
                vec![Complex64::new(a, 0.0), Complex64::new(0.0, 2.0 * a)],
            )
            .unwrap(),
        ),
        Tensor::from_vec_col_major(vec![1, 1], vec![1.0_f64]).unwrap(),
        Tensor::from_typed::<tenferro_tensor::Complex64>(
            TypedTensor::from_vec_col_major(vec![1, 1, 1], vec![Complex64::new(1.0, 0.0)]).unwrap(),
        ),
    ];

    apply_svd_gauge(SvdGauge::CanonicalPivot, &mut outputs).unwrap();

    let u = outputs[0].as_slice::<Complex64>().unwrap();
    assert_eq!(u[1], Complex64::new(2.0 * a, 0.0));
    assert_eq!(u[0], Complex64::new(0.0, -a));
    // The conjugate phase is applied to the matching row of Vt.
    let vt = outputs[2].as_slice::<Complex64>().unwrap();
    assert_eq!(vt[0], Complex64::new(0.0, 1.0));
}

#[test]
fn canonical_pivot_svd_gauge_picks_larger_overflow_scale_c32_entry() {
    let a = 1.0e30_f32;
    let mut outputs = vec![
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(
                vec![2, 1, 1],
                vec![Complex32::new(a, 0.0), Complex32::new(0.0, 2.0 * a)],
            )
            .unwrap(),
        ),
        Tensor::from_vec_col_major(vec![1, 1], vec![1.0_f32]).unwrap(),
        Tensor::from_typed::<tenferro_tensor::Complex32>(
            TypedTensor::from_vec_col_major(vec![1, 1, 1], vec![Complex32::new(1.0, 0.0)]).unwrap(),
        ),
    ];

    apply_svd_gauge(SvdGauge::CanonicalPivot, &mut outputs).unwrap();

    let u = outputs[0].as_slice::<Complex32>().unwrap();
    assert!((u[1].re - 2.0 * a).abs() <= 1.0e-6 * a);
    assert!(u[1].im.abs() <= 1.0e-6 * a);
    assert!(u[0].re.abs() <= 1.0e-6 * a);
    assert!((u[0].im + a).abs() <= 1.0e-6 * a);
    let vt = outputs[2].as_slice::<Complex32>().unwrap();
    assert!(vt[0].re.abs() <= 1.0e-6);
    assert!((vt[0].im - 1.0).abs() <= 1.0e-6);
}
