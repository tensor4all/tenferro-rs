mod saved_solve;

use tenferro_runtime::extension::{infer_extension_output_meta, ExtensionOp};
use tenferro_runtime::{DimExpr, Error as RuntimeError};

use tenferro_tensor::{DType, Error, Tensor};

use super::{
    promote_dtypes, EighBatchPolicy, EighDriver, EighGauge, LinalgExtensionOp, LinalgOp, QrGauge,
    SvdDriver, SvdGauge, LINALG_EXTENSION_FAMILY_ID,
};

#[cfg(feature = "autodiff")]
#[test]
fn cuda_target_is_rejected_when_cuda_feature_is_off() {
    let engine_id = tenferro_runtime::EngineId::new("tenferro.cuda.default.v1").unwrap();
    let error = match super::eager::eager_extension_module_for_backend(
        tenferro_ad::extension::EagerExtensionBackendKind::Cuda,
        engine_id,
    ) {
        Ok(_) => panic!("a CUDA target must be rejected without the cuda feature"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("without its cuda feature"));
    assert!(error.to_string().contains("tenferro.cuda.default.v1"));
}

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

    let err = infer_extension_output_meta(&op, &[], &[]).unwrap_err();

    assert!(matches!(
        err,
        RuntimeError::TensorRuntime(Error::Validation {
            op: "extension",
            source,
        }) if source.to_string().contains(LINALG_EXTENSION_FAMILY_ID)
    ));
}

#[test]
fn compact_qr_metadata_enforces_state_and_factor_invariants() {
    let packed = [DimExpr::Const(4), DimExpr::Const(3)];
    let coeff = [DimExpr::Const(3)];
    let thin_q = LinalgExtensionOp::new(LinalgOp::HouseholderQrThinQ {
        gauge: QrGauge::PositiveDiagonal,
    });
    let inferred =
        infer_extension_output_meta(&thin_q, &[DType::F64, DType::F64], &[&packed, &coeff])
            .unwrap();
    assert_eq!(inferred[0].1, vec![DimExpr::Const(4), DimExpr::Const(3)]);

    let bad_coeff = [DimExpr::Const(2)];
    assert!(infer_extension_output_meta(
        &thin_q,
        &[DType::F64, DType::F64],
        &[&packed, &bad_coeff],
    )
    .is_err());

    let q = [DimExpr::Const(4), DimExpr::Const(2)];
    let bad_r = [DimExpr::Const(3), DimExpr::Const(3)];
    let from_factors = LinalgExtensionOp::new(LinalgOp::HouseholderQrFromFactors);
    assert!(
        infer_extension_output_meta(&from_factors, &[DType::F64, DType::F64], &[&q, &bad_r],)
            .is_err()
    );

    let bad_block = [DimExpr::Const(3), DimExpr::Const(1)];
    let append = LinalgExtensionOp::new(LinalgOp::HouseholderQrAppend);
    assert!(infer_extension_output_meta(
        &append,
        &[DType::F64, DType::F64, DType::F64],
        &[&q, &[DimExpr::Const(2)], &bad_block],
    )
    .is_err());

    let block_tangent = [DimExpr::Const(4), DimExpr::Const(1)];
    let append_tangent = LinalgExtensionOp::new(LinalgOp::HouseholderQrAppendTangent);
    assert!(infer_extension_output_meta(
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
    let fast = make(SvdDriver::Fast);
    let gesvd = make(SvdDriver::QrBased);
    let gesvdj = make(SvdDriver::Jacobi);
    let xgesvdp = make(SvdDriver::Polar);
    let all_svd = [&auto, &fast, &gesvd, &gesvdj, &xgesvdp];
    for (i, &lhs) in all_svd.iter().enumerate() {
        for (j, &rhs) in all_svd.iter().enumerate() {
            if i == j {
                assert!(lhs.payload_eq(rhs));
                assert_eq!(payload_hash(lhs), payload_hash(rhs));
            } else {
                assert!(!lhs.payload_eq(rhs));
                assert_ne!(payload_hash(lhs), payload_hash(rhs));
            }
        }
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
    let all_svd_vals: Vec<_> = [
        SvdDriver::Auto,
        SvdDriver::Fast,
        SvdDriver::QrBased,
        SvdDriver::Jacobi,
        SvdDriver::Polar,
    ]
    .into_iter()
    .map(|driver| {
        LinalgExtensionOp::new(LinalgOp::SvdVals {
            derivative_eps: 1.0e-12,
            driver,
        })
    })
    .collect();
    for (i, lhs) in all_svd_vals.iter().enumerate() {
        for (j, rhs) in all_svd_vals.iter().enumerate() {
            if i == j {
                assert!(lhs.payload_eq(rhs));
                assert_eq!(payload_hash(lhs), payload_hash(rhs));
            } else {
                assert!(!lhs.payload_eq(rhs));
                assert_ne!(payload_hash(lhs), payload_hash(rhs));
            }
        }
    }
    assert!(polar_values.payload_eq(&all_svd_vals[4]));
    assert_eq!(payload_hash(polar_values), payload_hash(&all_svd_vals[4]));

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
