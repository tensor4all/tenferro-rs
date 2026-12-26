use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::provider::LinalgBackend;
use tenferro_linalg::{
    CholeskyOptions, Eig, EighBatchPolicy, EighOptions, KeepDims, LinalgOps, MatOp, NormOptions,
    NormOrd, PinvOptions, Qr, QrOptions, RankRevealingQrOptions, Slogdet, Svd, SvdOptions,
    TriangularSolveOptions, Uplo,
};
use tenferro_tensor::{
    AxisVec, DType, Dest, StridedSliceSpec, Tensor, TensorRead, TensorReduction, TensorScalar,
    TypedTensor,
};

#[test]
fn cpu_execution_session_implements_linalg_backend() {
    fn assert_linalg_backend<B: LinalgBackend>() {}

    assert_linalg_backend::<tenferro_cpu::CpuEngine>();
}

#[test]
fn dynamic_and_read_surfaces_return_fixed_tuples() {
    let input = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 4.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        let Svd { s, .. } = input.svd(&mut host).unwrap();
        let svdvals = input.svdvals(&mut host).unwrap();
        let Qr { r, .. } = TensorRead::from_tensor(&input).qr(&mut host).unwrap();
        let Slogdet {
            sign,
            log_abs_det: logabsdet,
        } = input.slogdet(&mut host).unwrap();

        assert_eq!(s.as_slice::<f64>().unwrap(), &[4.0, 2.0]);
        assert_eq!(svdvals.as_slice::<f64>().unwrap(), &[4.0, 2.0]);
        assert_eq!(r.shape(), &[2, 2]);
        assert_eq!(sign.as_slice::<f64>().unwrap(), &[1.0]);
        assert!((logabsdet.as_slice::<f64>().unwrap()[0] - 8.0_f64.ln()).abs() < 1.0e-12);
    };
}

#[test]
fn rank_revealing_qr_handles_interspersed_dependence() {
    // Columns are a, a, b. A prefix-only non-pivoted rank guard cannot retain
    // the later independent column, whereas CPQR must report rank two.
    let input = Tensor::from_vec_col_major(
        vec![4, 3],
        vec![
            1.0_f64, 2.0, 3.0, 4.0, // a
            1.0, 2.0, 3.0, 4.0, // duplicate a
            0.0, 1.0, 0.0, 0.0, // independent b
        ],
    )
    .unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        let result = input
            .rank_revealing_qr_with(&RankRevealingQrOptions::default().rtol(1.0e-12), &mut host)
            .unwrap();
        assert_eq!(result.q.shape(), &[4, 3]);
        assert_eq!(result.r.shape(), &[3, 3]);
        assert_eq!(result.column_permutation.shape(), &[3]);
        assert_eq!(result.rank.shape(), &[] as &[usize]);
        assert_eq!(result.rank.as_slice::<i64>().unwrap(), &[2]);

        let permutation = result.column_permutation.as_slice::<i64>().unwrap();
        let mut sorted = permutation.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2]);

        let q = result.q.as_slice::<f64>().unwrap();
        let r = result.r.as_slice::<f64>().unwrap();
        let source = input.as_slice::<f64>().unwrap();
        for lhs_col in 0..3 {
            for rhs_col in 0..3 {
                let inner = (0..4)
                    .map(|row| q[row + lhs_col * 4] * q[row + rhs_col * 4])
                    .sum::<f64>();
                let expected = if lhs_col == rhs_col { 1.0 } else { 0.0 };
                assert!((inner - expected).abs() < 1.0e-11);
            }
        }
        for factor_col in 0..3 {
            let source_col = usize::try_from(permutation[factor_col]).unwrap();
            for row in 0..4 {
                let reconstructed = (0..3)
                    .map(|inner| q[row + inner * 4] * r[inner + factor_col * 3])
                    .sum::<f64>();
                assert!((reconstructed - source[row + source_col * 4]).abs() < 1.0e-11);
            }
        }
    };
}

#[test]
fn rank_revealing_qr_supports_all_float_and_complex_dtypes() {
    use num_complex::Complex32;

    let inputs = vec![
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f32, 0.0, 1.0, 0.0]).unwrap(),
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 1.0, 0.0]).unwrap(),
        Tensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex32::new(1.0, 1.0),
                Complex32::new(0.0, 0.0),
                Complex32::new(1.0, 1.0),
                Complex32::new(0.0, 0.0),
            ],
        )
        .unwrap(),
        Tensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex64::new(1.0, 1.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0, 1.0),
                Complex64::new(0.0, 0.0),
            ],
        )
        .unwrap(),
    ];
    let mut host = tenferro_cpu::CpuEngine::serial();
    {
        for input in &inputs {
            let result = input
                .rank_revealing_qr_with(&RankRevealingQrOptions::default().rtol(1.0e-6), &mut host)
                .unwrap();
            assert_eq!(result.q.dtype(), input.dtype());
            assert_eq!(result.r.dtype(), input.dtype());
            assert_eq!(result.rank.as_slice::<i64>().unwrap(), &[1]);
        }
    };
}

#[test]
fn rank_revealing_qr_handles_empty_dimensions_and_empty_batches() {
    let inputs: [(Vec<usize>, Vec<f64>); 3] = [
        (vec![0, 3], vec![]),
        (vec![3, 0], vec![]),
        (vec![2, 2, 0], vec![]),
    ];
    let mut host = tenferro_cpu::CpuEngine::serial();
    {
        for (shape, data) in inputs {
            let input = Tensor::from_vec_col_major(shape, data).unwrap();
            let result = input
                .rank_revealing_qr_with(&RankRevealingQrOptions::default(), &mut host)
                .unwrap();
            let ranks = result.rank.as_slice::<i64>().unwrap();
            if result.rank.shape().is_empty() {
                assert_eq!(ranks, &[0]);
            } else {
                assert!(ranks.is_empty());
            }
        }
    };
}

#[test]
fn rank_revealing_qr_rejects_non_finite_input() {
    let input = Tensor::from_vec_col_major(vec![2, 1], vec![f64::NAN, 1.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();
    {
        assert!(input
            .rank_revealing_qr_with(&RankRevealingQrOptions::default(), &mut host)
            .is_err());
    };
}

#[test]
fn rank_revealing_qr_rejects_invalid_tolerances() {
    let input = Tensor::from_vec_col_major(vec![1, 1], vec![1.0_f64]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();
    {
        for options in [
            RankRevealingQrOptions::default().rtol(f64::NAN),
            RankRevealingQrOptions::default().rtol(-1.0),
            RankRevealingQrOptions::default().atol(f64::INFINITY),
        ] {
            assert!(input.rank_revealing_qr_with(&options, &mut host).is_err());
        }
    };
}

#[test]
fn rank_revealing_qr_zero_and_batched_metadata() {
    let input = Tensor::from_vec_col_major(vec![2, 2, 2], vec![0.0_f64; 8]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();
    {
        let result = input
            .rank_revealing_qr_with(&RankRevealingQrOptions::default(), &mut host)
            .unwrap();
        assert_eq!(result.q.shape(), &[2, 2, 2]);
        assert_eq!(result.r.shape(), &[2, 2, 2]);
        assert_eq!(result.column_permutation.shape(), &[2, 2]);
        assert_eq!(result.rank.shape(), &[2]);
        assert_eq!(result.rank.as_slice::<i64>().unwrap(), &[0, 0]);
    };
}

/// The compile-time CPU provider this build selected.
fn rrqr_provider_backends() -> Vec<CpuEngine> {
    vec![tenferro_cpu::CpuEngine::serial()]
}

/// An all-zero item between nonzero items gets the canonical zero-rank factors from one batched
/// provider call, on every route, while the nonzero items keep their own factors and ranks.
#[test]
fn rank_revealing_qr_mixes_zero_and_nonzero_items_in_one_batch() {
    // Items: diag(3, 2) (rank 2), zeros (rank 0), [[1, 1], [1, 1]] (rank 1).
    let data = vec![
        3.0_f64, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0,
    ];
    let input = Tensor::from_vec_col_major(vec![2, 2, 3], data).unwrap();
    for mut host in rrqr_provider_backends() {
        {
            let result = input
                .rank_revealing_qr_with(&RankRevealingQrOptions::default().rtol(1.0e-12), &mut host)
                .unwrap();
            assert_eq!(result.rank.as_slice::<i64>().unwrap(), &[2, 0, 1]);
            let q = result.q.as_slice::<f64>().unwrap();
            let r = result.r.as_slice::<f64>().unwrap();
            let p = result.column_permutation.as_slice::<i64>().unwrap();
            assert_eq!(
                &q[4..8],
                &[1.0, 0.0, 0.0, 1.0],
                "zero item: identity Q columns"
            );
            assert_eq!(&r[4..8], &[0.0; 4], "zero item: zero R");
            assert_eq!(&p[2..4], &[0, 1], "zero item: identity permutation");
        };
    }
}

/// A non-finite item is reported before any item is factored, on every route.
#[test]
fn rank_revealing_qr_reports_non_finite_input_first_on_every_route() {
    let data = vec![1.0_f64, 0.0, 0.0, 1.0, f64::INFINITY, 0.0, 0.0, 1.0];
    let input = Tensor::from_vec_col_major(vec![2, 2, 2], data).unwrap();
    for mut host in rrqr_provider_backends() {
        {
            let error = input
                .rank_revealing_qr_with(&RankRevealingQrOptions::default(), &mut host)
                .unwrap_err();
            assert!(error.to_string().contains("non-finite input"), "{error}");
        };
    }
}

#[test]
fn typed_surface_exposes_associated_real_and_complex_outputs() {
    let real =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 4.0]).unwrap();
    let complex = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(2.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(4.0, 0.0),
        ],
    )
    .unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        let Svd {
            s: singular_values, ..
        }: Svd<TypedTensor<f64>> = real.svd(&mut host).unwrap();
        let Eig {
            values: eigenvalues,
            ..
        }: Eig<TypedTensor<Complex64>> = real.eig(&mut host).unwrap();
        let Svd {
            s: complex_singular_values,
            ..
        }: Svd<TypedTensor<Complex64>, TypedTensor<f64>> = complex.svd(&mut host).unwrap();
        let real_values: TypedTensor<f64> = real.svdvals(&mut host).unwrap();
        let complex_values: TypedTensor<f64> = complex.svdvals(&mut host).unwrap();

        assert_eq!(singular_values.as_slice().unwrap(), &[4.0, 2.0]);
        assert_eq!(complex_singular_values.as_slice().unwrap(), &[4.0, 2.0]);
        assert_eq!(real_values.as_slice().unwrap(), &[4.0, 2.0]);
        assert_eq!(complex_values.as_slice().unwrap(), &[4.0, 2.0]);
        assert_eq!(eigenvalues.shape(), &[2]);
    };
}

#[test]
fn typed_input_is_erased_as_a_borrowed_read() {
    let input =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![4.0_f64, 2.0, 2.0, 3.0]).unwrap();
    let read = f64::tensor_read(&input);
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        let factor = read.cholesky(&mut host).unwrap();
        assert_eq!(factor.shape(), &[2, 2]);
    };
}

#[test]
fn dynamic_composites_cover_inverse_pseudoinverse_eigenvalues_and_norm() {
    let input = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 4.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        let det = input.det(&mut host).unwrap();
        let inv = input.inv(&mut host).unwrap();
        let pinv = input.pinv(&mut host).unwrap();
        let eigvalsh = input.eigvalsh(&mut host).unwrap();
        let eigvals = input.eigvals(&mut host).unwrap();
        let norm = input
            .norm_with(
                &NormOptions::default()
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>()))
                    .keep_dims(KeepDims::Yes),
                &mut host,
            )
            .unwrap();

        assert!((det.as_slice::<f64>().unwrap()[0] - 8.0).abs() < 1.0e-12);
        assert_eq!(inv.as_slice::<f64>().unwrap(), &[0.5, 0.0, 0.0, 0.25]);
        assert_eq!(pinv.as_slice::<f64>().unwrap(), &[0.5, 0.0, 0.0, 0.25]);
        assert_eq!(eigvalsh.as_slice::<f64>().unwrap(), &[2.0, 4.0]);
        assert_eq!(eigvals.dtype(), tenferro_tensor::DType::C64);
        assert_eq!(norm.shape(), &[1, 1]);
        assert!((norm.as_slice::<f64>().unwrap()[0] - 20.0_f64.sqrt()).abs() < 1.0e-12);
    };
}

#[test]
fn read_surface_accepts_a_strided_view_without_an_input_clone() {
    let input =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 3], vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0])
            .unwrap();
    let transposed = input.as_view().transpose_view([1, 0]).unwrap();
    let values_view = input.as_view().transpose_view([1, 0]).unwrap();
    let read = TensorRead::from_view(f64::tensor_view(transposed));
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        let Svd {
            u: _u,
            s: singular_values,
            vh: _vt,
        } = read.svd(&mut host).unwrap();
        let values = TensorRead::from_view(f64::tensor_view(values_view))
            .svdvals(&mut host)
            .unwrap();
        assert_eq!(singular_values.as_slice::<f64>().unwrap(), &[2.0, 1.0]);
        assert_eq!(values.as_slice::<f64>().unwrap(), &[2.0, 1.0]);
    };
}

#[test]
fn typed_complex_composites_return_real_outputs_where_required() {
    let input = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(2.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(4.0, 0.0),
        ],
    )
    .unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        let Slogdet {
            log_abs_det: logabsdet,
            ..
        }: Slogdet<TypedTensor<Complex64>, TypedTensor<f64>> = input.slogdet(&mut host).unwrap();
        let norm: TypedTensor<f64> = input
            .norm_with(
                &NormOptions::default().axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap();

        assert!((logabsdet.as_slice().unwrap()[0] - 8.0_f64.ln()).abs() < 1.0e-12);
        assert!((norm.as_slice().unwrap()[0] - 20.0_f64.sqrt()).abs() < 1.0e-12);
    };
}

#[test]
fn typed_solve_surfaces_accept_vector_and_matrix_rhs() {
    let a =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 4.0]).unwrap();
    let vector = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![4.0, 8.0]).unwrap();
    let matrix = TypedTensor::<f64>::from_vec_col_major(vec![2, 1], vec![4.0, 8.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        let vector_x = a.full_piv_lu_solve(&vector, &mut host).unwrap();
        let matrix_x = a.full_piv_lu_solve(&matrix, &mut host).unwrap();
        let triangular_x = a
            .triangular_solve_with(
                &matrix,
                &TriangularSolveOptions::default().uplo(Uplo::Upper),
                &mut host,
            )
            .unwrap();

        assert_eq!(vector_x.as_slice().unwrap(), &[2.0, 2.0]);
        assert_eq!(matrix_x.as_slice().unwrap(), &[2.0, 2.0]);
        assert_eq!(triangular_x.as_slice().unwrap(), &[2.0, 2.0]);
    };
}

#[test]
fn concrete_norm_distinguishes_empty_axes_and_rejects_invalid_axes() {
    let input = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0]).unwrap();
    let empty = Tensor::from_vec_col_major([0, 2], Vec::<f64>::new()).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();
    assert_eq!(host.num_threads(), 1);

    {
        let identity = input
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::P(2.0))
                    .axes(Some([].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap();
        let error = input
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::P(2.0))
                    .axes(Some([1].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap_err();
        let duplicate_nonempty = input
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::P(2.0))
                    .axes(Some([0, 0].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap_err();
        let duplicate_empty = empty
            .norm_with(
                &NormOptions::default().axes(Some([0, 0].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap_err();

        assert_eq!(identity.as_slice::<f64>().unwrap(), &[3.0, 4.0]);
        assert!(error.to_string().contains("axis 1"));
        for error in [duplicate_nonempty, duplicate_empty] {
            assert!(matches!(
                error,
                tenferro_tensor::Error::Validation {
                    op: "norm",
                    source: tenferro_tensor::ValidationError::DuplicateAxis {
                        axis: 0,
                        role: "axes"
                    }
                }
            ));
        }
    };
}

#[test]
fn concrete_norm_with_empty_axes_returns_the_elementwise_modulus() {
    let mut host = tenferro_cpu::CpuEngine::serial();
    let no_axes = || [].into_iter().collect::<AxisVec>();

    let real = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, -3.0, -4.0, 2.5]).unwrap();
    let real_norm = real
        .norm_with(&NormOptions::default().axes(Some(no_axes())), &mut host)
        .unwrap();
    assert_eq!(real_norm.shape(), real.shape());
    assert_eq!(real_norm.dtype(), DType::F64);
    assert_eq!(real_norm.as_slice::<f64>().unwrap(), &[1.0, 3.0, 4.0, 2.5]);

    // `ord = 0` over no axes is the same empty reduction, not the nonzero count.
    let zero_norm = real
        .norm_with(
            &NormOptions::default()
                .ord(NormOrd::Zero)
                .axes(Some(no_axes())),
            &mut host,
        )
        .unwrap();
    assert_eq!(zero_norm.dtype(), DType::F64);
    assert_eq!(zero_norm.as_slice::<f64>().unwrap(), &[1.0, 3.0, 4.0, 2.5]);

    let complex = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex64::new(3.0, -4.0), Complex64::new(0.0, 2.0)],
    )
    .unwrap();
    let complex_norm = complex
        .norm_with(&NormOptions::default().axes(Some(no_axes())), &mut host)
        .unwrap();
    assert_eq!(complex_norm.shape(), complex.shape());
    assert_eq!(complex_norm.dtype(), DType::F64);
    assert_eq!(complex_norm.as_slice::<f64>().unwrap(), &[5.0, 2.0]);
}

#[test]
fn read_surface_covers_factorizations_and_composites() {
    let a = Tensor::from_vec_col_major(vec![2, 2], vec![4.0_f64, 1.0, 1.0, 3.0]).unwrap();
    let b = Tensor::from_vec_col_major(vec![2], vec![9.0_f64, 7.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        TensorRead::from_tensor(&a)
            .svd_with(&SvdOptions::default(), &mut host)
            .unwrap();
        TensorRead::from_tensor(&a)
            .qr_with(&QrOptions::default(), &mut host)
            .unwrap();
        TensorRead::from_tensor(&a).lu(&mut host).unwrap();
        TensorRead::from_tensor(&a).full_piv_lu(&mut host).unwrap();
        let x = TensorRead::from_tensor(&a)
            .full_piv_lu_solve(&TensorRead::from_tensor(&b), &mut host)
            .unwrap();
        TensorRead::from_tensor(&a)
            .solve(&TensorRead::from_tensor(&b), &mut host)
            .unwrap();
        TensorRead::from_tensor(&a)
            .eigh_with(&EighOptions::default(), &mut host)
            .unwrap();
        TensorRead::from_tensor(&a).eig(&mut host).unwrap();
        TensorRead::from_tensor(&a).slogdet(&mut host).unwrap();
        TensorRead::from_tensor(&a).det(&mut host).unwrap();
        TensorRead::from_tensor(&a).inv(&mut host).unwrap();
        let svdvals = TensorRead::from_tensor(&a).svdvals(&mut host).unwrap();
        let eigvalsh = TensorRead::from_tensor(&a).eigvalsh(&mut host).unwrap();
        let eigvals = TensorRead::from_tensor(&a).eigvals(&mut host).unwrap();
        // Values-only reads must still produce the same eigenvalues as the
        // full decomposition surfaces (issue #1666). A = [[4, 1], [1, 3]] has
        // eigenvalues (7 ± √5) / 2.
        let svdvals_values = svdvals.as_slice::<f64>().unwrap();
        assert!((svdvals_values[0] - (7.0 + 5.0_f64.sqrt()) / 2.0).abs() < 1.0e-12);
        assert!((svdvals_values[1] - (7.0 - 5.0_f64.sqrt()) / 2.0).abs() < 1.0e-12);
        let eigvalsh_values = eigvalsh.as_slice::<f64>().unwrap();
        assert!((eigvalsh_values[0] - (7.0 - 5.0_f64.sqrt()) / 2.0).abs() < 1.0e-12);
        assert!((eigvalsh_values[1] - (7.0 + 5.0_f64.sqrt()) / 2.0).abs() < 1.0e-12);
        assert_eq!(eigvals.dtype(), tenferro_tensor::DType::C64);
        assert_eq!(eigvals.shape(), &[2]);
        TensorRead::from_tensor(&a).pinv(&mut host).unwrap();
        TensorRead::from_tensor(&a)
            .pinv_with(&PinvOptions::default().rtol(Some(1.0e-12)), &mut host)
            .unwrap();
        TensorRead::from_tensor(&a)
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::P(2.0))
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap();

        let actual = x.as_slice::<f64>().unwrap();
        assert!((actual[0] - 20.0 / 11.0).abs() < 1.0e-12);
        assert!((actual[1] - 19.0 / 11.0).abs() < 1.0e-12);
    };
}

#[test]
fn read_surface_solve_into_writes_the_caller_buffer_directly() {
    // The concrete `solve_into` keeps the direct write path: the CPU
    // exec session solves into the caller's buffer without an allocate-then-
    // copy round trip (issue #1680 Phase 3).
    let a = Tensor::from_vec_col_major(vec![2, 2], vec![3.0_f64, 1.0, 0.0, 2.0]).unwrap();
    let b = Tensor::from_vec_col_major(vec![2, 1], vec![7.0_f64, 4.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    let mut owned = Tensor::from_vec_col_major([2, 1], vec![-9.0_f64; 2]).unwrap();
    {
        TensorRead::from_tensor(&a).solve_into(
            &TensorRead::from_tensor(&b),
            &mut host,
            Dest::overwrite(tenferro_tensor::TensorWrite::from_tensor(&mut owned)),
        )
    }
    .unwrap();
    let solved = owned.as_slice::<f64>().unwrap();
    assert!((solved[0] - 7.0 / 3.0).abs() < 1.0e-12);
    assert!((solved[1] - 5.0 / 6.0).abs() < 1.0e-12);

    // Strided output: only the destination entries are touched.
    let mut storage = vec![-17.0_f64; 8];
    let view =
        tenferro_tensor::TypedTensorViewMut::from_slice([2, 1], [1, 4], 1, &mut storage).unwrap();
    {
        TensorRead::from_tensor(&a).solve_into(
            &TensorRead::from_tensor(&b),
            &mut host,
            Dest::overwrite(tenferro_tensor::TensorWrite::from_view(
                tenferro_tensor::TensorViewMut::F64(view),
            )),
        )
    }
    .unwrap();
    assert_eq!(storage[0], -17.0);
    assert!((storage[1] - 7.0 / 3.0).abs() < 1.0e-12);
    assert!((storage[2] - 5.0 / 6.0).abs() < 1.0e-12);
    assert_eq!(storage[3], -17.0);
}

#[test]
fn typed_surface_covers_all_receiver_adapters() {
    let a = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![4.0, 1.0, 1.0, 3.0]).unwrap();
    let b = TypedTensor::<f64>::from_vec_col_major(vec![2, 1], vec![9.0, 7.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        a.svd_with(&SvdOptions::default(), &mut host).unwrap();
        a.qr(&mut host).unwrap();
        a.qr_with(&QrOptions::default(), &mut host).unwrap();
        a.lu(&mut host).unwrap();
        a.full_piv_lu(&mut host).unwrap();
        a.solve(&b, &mut host).unwrap();
        a.cholesky(&mut host).unwrap();
        a.eigh(&mut host).unwrap();
        a.eigh_with(&EighOptions::default(), &mut host).unwrap();
        a.det(&mut host).unwrap();
        a.inv(&mut host).unwrap();
        a.eigvalsh(&mut host).unwrap();
        a.eigvals(&mut host).unwrap();
        a.pinv(&mut host).unwrap();
        a.pinv_with(&PinvOptions::default().rtol(Some(1.0e-12)), &mut host)
            .unwrap();
        let norm = a
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::Inf)
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap();

        assert_eq!(norm.as_slice().unwrap(), &[5.0]);
    };
}

#[test]
fn concrete_spectral_norm_preserves_signed_and_complex_input_across_surfaces() {
    let signed = Tensor::from_vec_col_major([2, 2], vec![1.0_f64, 1.0, 1.0, -1.0]).unwrap();
    let complex = Tensor::from_typed::<tenferro_tensor::Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex64::new(0.0, 1.0),
                Complex64::new(0.0, 1.0),
                Complex64::new(0.0, 1.0),
                Complex64::new(0.0, -1.0),
            ],
        )
        .unwrap(),
    );
    let typed_signed =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0_f64, 1.0, 1.0, -1.0]).unwrap();
    let typed_complex = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(0.0, -1.0),
        ],
    )
    .unwrap();
    let mut backend = tenferro_cpu::CpuEngine::serial();
    assert_eq!(backend.num_threads(), 1);

    {
        for order in [NormOrd::P(2.0), NormOrd::P(-2.0)] {
            for value in [
                signed
                    .norm_with(
                        &NormOptions::default()
                            .ord(order)
                            .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                        &mut backend,
                    )
                    .unwrap(),
                TensorRead::from_tensor(&signed)
                    .norm_with(
                        &NormOptions::default()
                            .ord(order)
                            .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                        &mut backend,
                    )
                    .unwrap(),
                complex
                    .norm_with(
                        &NormOptions::default()
                            .ord(order)
                            .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                        &mut backend,
                    )
                    .unwrap(),
                TensorRead::from_tensor(&complex)
                    .norm_with(
                        &NormOptions::default()
                            .ord(order)
                            .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                        &mut backend,
                    )
                    .unwrap(),
                TensorRead::from_view(tenferro_tensor::TensorView::F64(
                    typed_signed.as_view().transpose_view([1, 0]).unwrap(),
                ))
                .norm_with(
                    &NormOptions::default()
                        .ord(order)
                        .axes(Some([1, 0].into_iter().collect::<AxisVec>()))
                        .keep_dims(KeepDims::Yes),
                    &mut backend,
                )
                .unwrap(),
                TensorRead::from_view(tenferro_tensor::TensorView::C64(
                    typed_complex.as_view().transpose_view([1, 0]).unwrap(),
                ))
                .norm_with(
                    &NormOptions::default()
                        .ord(order)
                        .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                    &mut backend,
                )
                .unwrap(),
            ] {
                assert!((value.as_slice::<f64>().unwrap()[0] - 2.0_f64.sqrt()).abs() < 1.0e-12);
            }

            let signed_value = typed_signed
                .norm_with(
                    &NormOptions::default()
                        .ord(order)
                        .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                    &mut backend,
                )
                .unwrap();
            let complex_value = typed_complex
                .norm_with(
                    &NormOptions::default()
                        .ord(order)
                        .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                    &mut backend,
                )
                .unwrap();
            assert!((signed_value.as_slice().unwrap()[0] - 2.0_f64.sqrt()).abs() < 1.0e-12);
            assert!((complex_value.as_slice().unwrap()[0] - 2.0_f64.sqrt()).abs() < 1.0e-12);
        }
    };
}

#[test]
fn concrete_norm_covers_orders_axis_permutation_and_validation() {
    let matrix = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, 2.0, 4.0]).unwrap();
    let tensor = Tensor::from_vec_col_major(
        vec![2, 2, 2],
        vec![1.0_f64, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0],
    )
    .unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();

    {
        for order in [
            NormOrd::Zero,
            NormOrd::P(1.0),
            NormOrd::P(-1.0),
            NormOrd::P(2.0),
            NormOrd::P(-2.0),
            NormOrd::Inf,
            NormOrd::NegInf,
        ] {
            matrix
                .norm_with(
                    &NormOptions::default()
                        .ord(order)
                        .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                    &mut host,
                )
                .unwrap();
        }
        tensor
            .norm_with(
                &NormOptions::default()
                    .axes(Some([2, 0].into_iter().collect::<AxisVec>()))
                    .keep_dims(KeepDims::Yes),
                &mut host,
            )
            .unwrap();
        tensor
            .norm_with(&NormOptions::default().ord(NormOrd::P(3.0)), &mut host)
            .unwrap();

        assert!(tensor
            .norm_with(
                &NormOptions::default().axes(Some([0, 0].into_iter().collect::<AxisVec>())),
                &mut host
            )
            .is_err());
        assert!(tensor
            .norm_with(&NormOptions::default().ord(NormOrd::Zero), &mut host)
            .is_ok());
    };
}

#[test]
fn concrete_spectral_norm_avoids_retaining_singular_vector_buffers() {
    let n = 96;
    let input = Tensor::from_vec_col_major(
        [n, n],
        (0..n * n)
            .map(|i| ((i * 13 + i / n) % 127) as f64 / 127.0)
            .collect(),
    )
    .unwrap();
    let options = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0, 1].into_iter().collect::<AxisVec>()));
    // Use the documented 100 MiB default regardless of the process's pool setting.
    let retention_limit = 100 * 1024 * 1024;
    let mut norm_host = CpuEngine::serial();
    norm_host.set_buffer_pool_limit_bytes(retention_limit);
    let mut full_host = CpuEngine::serial();
    full_host.set_buffer_pool_limit_bytes(retention_limit);
    let actual = {
        let out = input.norm_with(&options, &mut norm_host).unwrap();
        out.as_slice::<f64>().unwrap()[0]
    };
    let expected = {
        let s = LinalgBackend::svd(&mut full_host, &input).unwrap().s;
        let out = full_host
            .reduce_max_read(TensorRead::from_tensor(&s), &[0])
            .unwrap();
        out.as_slice::<f64>().unwrap()[0]
    };
    assert!(
        (actual - expected).abs() <= 1e-10 + 1e-10 * expected.abs(),
        "spectral norm {actual}, full SVD reference {expected}"
    );
    // All outputs have been dropped, so their leases count toward retained capacity.
    let norm_pool = norm_host.buffer_pool_stats().capacity_bytes;
    let full_pool = full_host.buffer_pool_stats().capacity_bytes;
    assert!(
        norm_pool < full_pool,
        "norm pool {norm_pool}, full SVD pool {full_pool}"
    );
}

#[test]
fn concrete_spectral_norm_handles_repeated_and_rank_deficient_spectra() {
    let mut host = CpuEngine::serial();
    let options = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0, 1].into_iter().collect::<AxisVec>()));
    let rank_deficient =
        Tensor::from_vec_col_major([2, 3], vec![3.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    let repeated =
        Tensor::from_vec_col_major([2, 3], vec![3.0_f64, 0.0, 0.0, 3.0, 0.0, 0.0]).unwrap();
    for input in [&repeated, &rank_deficient] {
        let norm = input.norm_with(&options, &mut host).unwrap();
        let s = LinalgBackend::svd(&mut host, input).unwrap().s;
        let expected = host
            .reduce_max_read(TensorRead::from_tensor(&s), &[0])
            .unwrap();
        assert!(norm.shape().is_empty());
        assert_eq!(norm.dtype(), DType::F64);
        let norm = norm.as_slice::<f64>().unwrap()[0];
        let expected = expected.as_slice::<f64>().unwrap()[0];
        assert!(
            (norm - expected).abs() <= 1e-10 + 1e-10 * expected.abs(),
            "spectral norm {norm}, full SVD reference {expected}"
        );
        assert!((norm - 3.0).abs() <= 4e-10, "spectral norm {norm}");
    }
    let minimum = rank_deficient
        .norm_with(&options.ord(NormOrd::P(-2.0)), &mut host)
        .unwrap();
    let minimum = minimum.as_slice::<f64>().unwrap()[0];
    assert!(minimum.abs() <= 1e-10, "smallest singular value {minimum}");
}

#[test]
fn concrete_spectral_norm_keeps_complex_batch_axis_order_and_real_dtype() {
    let batch_entries = [Complex64::new(3.0, 4.0), Complex64::new(0.0, 6.0)];
    let mut data = vec![Complex64::new(0.0, 0.0); 12];
    data[..2].copy_from_slice(&batch_entries);
    let mut padded = vec![Complex64::new(100.0, 0.0); 18];
    let (padded_batches, _) = padded.as_chunks_mut::<3>();
    let (batches, _) = data.as_chunks::<2>();
    for (padded_batch, batch) in padded_batches.iter_mut().zip(batches) {
        padded_batch[1..].copy_from_slice(batch);
    }
    let input = Tensor::from_vec_col_major([2, 2, 3], data).unwrap();
    let padded = TypedTensor::<Complex64>::from_vec_col_major([3, 2, 3], padded).unwrap();
    let transposed = padded
        .as_view()
        .slice_axis_view(0, StridedSliceSpec::new(1, Some(3), 1))
        .unwrap()
        .transpose_view([1, 2, 0])
        .unwrap();

    let mut host = CpuEngine::serial();
    // Build the full-SVD input directly in [column, row, batch] order.
    let mut packed = vec![Complex64::new(0.0, 0.0); 12];
    let (matrices, _) = packed.as_chunks_mut::<6>();
    for (matrix, entry) in matrices.iter_mut().zip(batch_entries) {
        matrix[0] = entry;
    }
    let packed = Tensor::from_vec_col_major([3, 2, 2], packed).unwrap();
    let s = LinalgBackend::svd(&mut host, &packed).unwrap().s;
    let reference = host
        .reduce_max_read(TensorRead::from_tensor(&s), &[0])
        .unwrap();
    assert_eq!(reference.shape(), &[2]);
    let reference = reference.as_slice::<f64>().unwrap();

    let options = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .keep_dims(KeepDims::Yes);
    for (input, axes, shape) in [
        (TensorRead::from_tensor(&input), [2, 1], [2, 1, 1]),
        (
            TensorRead::from_view(Complex64::tensor_view(transposed)),
            [1, 0],
            [1, 1, 2],
        ),
    ] {
        let norm = input
            .norm_with(
                &options.clone().axes(Some(axes.into_iter().collect())),
                &mut host,
            )
            .unwrap();
        assert_eq!(norm.shape(), shape);
        assert_eq!(norm.dtype(), DType::F64);
        let actual = norm.as_slice::<f64>().unwrap();
        for ((&actual, &reference), expected) in actual.iter().zip(reference).zip([5.0_f64, 6.0]) {
            assert!(
                (actual - expected).abs() <= 1e-10 + 1e-10 * expected.abs(),
                "spectral norm with axes {axes:?}: {actual}, expected {expected}"
            );
            assert!(
                (actual - reference).abs() <= 1e-10 + 1e-10 * reference.abs(),
                "spectral norm with axes {axes:?}: {actual}, full SVD reference {reference}"
            );
        }
    }
}

#[test]
fn concrete_spectral_norm_matches_full_svd_for_an_empty_matrix() {
    let input = Tensor::from_vec_col_major([0, 2], Vec::<f64>::new()).unwrap();
    let options = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0, 1].into_iter().collect::<AxisVec>()));
    let mut host = CpuEngine::serial();
    let actual = input.norm_with(&options, &mut host);
    let expected = LinalgBackend::svd(&mut host, &input)
        .and_then(|svd| host.reduce_max_read(TensorRead::from_tensor(&svd.s), &[0]));
    match (actual, expected) {
        (Ok(actual), Ok(expected)) => {
            assert_eq!(actual.shape(), expected.shape());
            assert_eq!(actual.dtype(), expected.dtype());
            assert_eq!(
                actual.as_slice::<f64>().unwrap(),
                expected.as_slice::<f64>().unwrap()
            );
        }
        (Err(actual), Err(expected)) => assert_eq!(actual.kind(), expected.kind()),
        (actual, expected) => panic!("empty spectral norm {actual:?}, full SVD {expected:?}"),
    }
}

#[test]
fn concrete_spectral_norm_returns_the_full_svd_error_on_numerical_failure() {
    let input = Tensor::from_vec_col_major([2, 2], vec![f64::NAN, 0.0, 0.0, 1.0]).unwrap();
    let options = NormOptions::default()
        .ord(NormOrd::P(2.0))
        .axes(Some([0, 1].into_iter().collect::<AxisVec>()));
    let mut host = CpuEngine::serial();
    let values_error = LinalgBackend::svd_values(&mut host, &input).unwrap_err();
    assert_eq!(
        values_error.kind(),
        tenferro_tensor::ErrorKind::NumericalFailure
    );
    let full_svd_error = LinalgBackend::svd(&mut host, &input).unwrap_err();
    let norm_error = input.norm_with(&options, &mut host).unwrap_err();
    assert_eq!(norm_error.kind(), full_svd_error.kind());
    assert!(matches!(
        norm_error,
        tenferro_tensor::Error::Extension { op: "svd", .. }
    ));
}

#[test]
fn complex_pinv_matches_the_moore_penrose_inverse() {
    // #2049: for a complex input the singular values are real, so the inverted
    // values that scale `v` are real too, while `v` is complex; the multiply
    // requires one dtype.
    let input = Tensor::from_typed::<Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex64::new(2.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(4.0, 1.0),
            ],
        )
        .unwrap(),
    );
    let mut host = tenferro_cpu::CpuEngine::serial();
    {
        let pinv = input.pinv(&mut host).unwrap();
        assert_eq!(pinv.dtype(), tenferro_tensor::DType::C64);
        let values = pinv.as_slice::<Complex64>().unwrap().to_vec();
        // diag(2, 4+i) has the pseudoinverse diag(1/2, 1/(4+i)) = diag(1/2, (4-i)/17).
        let expected = [
            Complex64::new(0.5, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(4.0 / 17.0, -1.0 / 17.0),
        ];
        for (index, (actual, expected)) in values.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).norm() < 1.0e-12,
                "pinv[{index}]: {actual:?} against {expected:?}"
            );
        }

        let with_rtol = input
            .pinv_with(&PinvOptions::default().rtol(Some(1.0e-12)), &mut host)
            .unwrap();
        for (index, (actual, expected)) in with_rtol
            .as_slice::<Complex64>()
            .unwrap()
            .iter()
            .zip(values.iter())
            .enumerate()
        {
            assert!(
                (actual - expected).norm() < 1.0e-12,
                "pinv_with_rtol[{index}]: {actual:?} against {expected:?}"
            );
        }
    }
}

/// Assert the public `eig` column gauge on a square `[n, n]` eigenvector
/// matrix: every column has unit 2-norm.
fn assert_unit_norm_eigenvector_columns(vectors: &Tensor) {
    let [n, columns_count] = <[usize; 2]>::try_from(vectors.shape()).unwrap();
    assert_eq!(n, columns_count);
    let columns = vectors.as_slice::<Complex64>().unwrap();
    for column in 0..n {
        let norm = (0..n)
            .map(|row| columns[column * n + row].norm_sqr())
            .sum::<f64>()
            .sqrt();
        assert!(
            (norm - 1.0).abs() < 1.0e-12,
            "eigenvector column {column} must have unit 2-norm, got {norm}"
        );
    }
}

#[test]
fn eig_enforces_unit_norm_eigenvector_columns_and_refuses_non_finite_ones() {
    // #2148: the vendored oracle records unit 2-norm eigenvector columns for
    // tenferro and PyTorch, so the seam is where that becomes true for every
    // provider, and a column a provider left non-finite is a typed numerical
    // failure rather than NaN.
    let diagonalizable =
        Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 1.0, 0.0, 2.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();
    {
        let Eig { values, vectors } = diagonalizable.eig(&mut host).unwrap();
        assert_eq!(values.shape(), &[2]);
        assert_eq!(vectors.shape(), &[2, 2]);
        assert_unit_norm_eigenvector_columns(&vectors);
    };

    // A finite defective (Jordan) input: unit-norm columns or a typed
    // numerical failure - never NaN. Checking finiteness alone would miss a
    // provider that returned a finite but non-unit column, so assert the same
    // norm contract on the `Ok` branch here too.
    let defective = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 1.0, 0.0, 1.0]).unwrap();
    match defective.eig(&mut host) {
        Ok(Eig { vectors, .. }) => assert_unit_norm_eigenvector_columns(&vectors),
        Err(error) => assert_eq!(error.kind(), tenferro_tensor::ErrorKind::NumericalFailure),
    };
}

#[test]
fn full_piv_lu_solve_rejects_rank_deficiency_on_every_surface() {
    // The second pivot is below `eps * max|pivot|`: rank 1.
    let a = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 0.0, 0.0, 1.0e-17]).unwrap();
    let b = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 1.0e-17]).unwrap();
    let mut host = CpuEngine::serial();

    assert!(a.full_piv_lu_solve(&b, &mut host).is_err());
    assert!(TensorRead::from_tensor(&a)
        .full_piv_lu_solve(&TensorRead::from_tensor(&b), &mut host)
        .is_err());
    let typed_a =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0e-17]).unwrap();
    let typed_b = TypedTensor::<f64>::from_vec_col_major(vec![2], vec![1.0, 1.0e-17]).unwrap();
    assert!(typed_a.full_piv_lu_solve(&typed_b, &mut host).is_err());
}

#[test]
fn zero_order_norm_counts_nan_entries_as_nonzero() {
    // #2359: ord = 0 counts x != 0. abs(NaN) > 0 is false in IEEE 754 while
    // NaN != 0 is true, so the greater-than form silently dropped NaN entries.
    // The whole boundary matrix is pinned here (-0.0, both infinities, complex
    // NaN in either component, vector and matrix routes) so a future refactor
    // cannot change one of them unnoticed.
    let mut host = tenferro_cpu::CpuEngine::serial();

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
        let vector = Tensor::from_vec_col_major(vec![data.len()], data).unwrap();
        let count = vector
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::Zero)
                    .axes(Some([0].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap();
        assert_eq!(count.as_slice::<f64>().unwrap(), &[expected], "{label}");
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
        let vector = Tensor::from_typed::<Complex64>(
            TypedTensor::from_vec_col_major(vec![data.len()], data).unwrap(),
        );
        let count = vector
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::Zero)
                    .axes(Some([0].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap();
        assert_eq!(count.as_slice::<f64>().unwrap(), &[expected], "{label}");
    }

    // The two-axis matrix route and the single-axis route of a complex matrix
    // agree with the vector route.
    let matrix = Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN, 0.0_f64, 3.0, 0.0]).unwrap();
    let complex_matrix = Tensor::from_typed::<Complex64>(
        TypedTensor::from_vec_col_major(
            vec![2, 2],
            vec![
                Complex64::new(f64::NAN, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 1.0),
            ],
        )
        .unwrap(),
    );
    for count in [
        matrix
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::Zero)
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap(),
        complex_matrix
            .norm_with(
                &NormOptions::default()
                    .ord(NormOrd::Zero)
                    .axes(Some([0, 1].into_iter().collect::<AxisVec>())),
                &mut host,
            )
            .unwrap(),
    ] {
        assert_eq!(count.as_slice::<f64>().unwrap(), &[2.0]);
    }
}

/// A batch of two well-separated `[[2+b, 0], [0, 5+b]]` spectra on the trailing
/// axis, so every batch member is diagonal.
fn batched_hermitian(batch: usize) -> Tensor {
    let mut data = Vec::with_capacity(4 * batch);
    for b in 0..batch {
        data.extend_from_slice(&[2.0 + b as f64, 0.0, 0.0, 5.0 + b as f64]);
    }
    Tensor::from_vec_col_major(vec![2, 2, batch], data).unwrap()
}

#[test]
fn require_batched_is_unsupported_on_a_provider_without_a_batched_eigensolver() {
    // The CPU provider diagonaises one matrix per call, so it cannot honour a
    // whole-batch single launch. `RequireBatched` must say so instead of
    // looping, and it must name the refused fallback (#2616).
    let batched = batched_hermitian(3);
    let strict = EighOptions::default().batch_policy(EighBatchPolicy::RequireBatched);
    let mut host = tenferro_cpu::CpuEngine::serial();

    let owned = batched.eigh_with(&strict, &mut host).unwrap_err();
    assert_eq!(owned.kind(), tenferro_tensor::ErrorKind::Unsupported);
    let message = format!("{owned}");
    for needle in [
        "RequireBatched",
        "one launch per matrix",
        "AllowPerMatrixFallback",
    ] {
        assert!(
            message.contains(needle),
            "the refusal should name {needle}: {message}"
        );
    }

    let read = TensorRead::from_tensor(&batched)
        .eigh_with(&strict, &mut host)
        .unwrap_err();
    assert_eq!(read.kind(), tenferro_tensor::ErrorKind::Unsupported);

    // The policy must not pre-empt the ordinary rank validation: a vector is
    // rejected as a rank problem, not by this refusal.
    let vector = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let rank = vector.eigh_with(&strict, &mut host).unwrap_err();
    assert_ne!(rank.kind(), tenferro_tensor::ErrorKind::Unsupported);

    // The default policy keeps taking the per-matrix route and answers the same
    // values.
    let permissive = batched
        .eigh_with(&EighOptions::default(), &mut host)
        .unwrap();
    assert_eq!(permissive.values.shape(), &[2, 3]);
    assert_eq!(permissive.vectors.shape(), &[2, 2, 3]);
    assert_eq!(
        permissive.values.as_slice::<f64>().unwrap(),
        &[2.0, 5.0, 3.0, 6.0, 4.0, 7.0]
    );
}

#[test]
fn require_batched_allows_one_matrix_and_singleton_batches() {
    // One matrix is one call, so the policy has nothing to refuse: a rank-2
    // operand and a rank-3 operand with a singleton batch both succeed and match
    // the permissive policy bit for bit.
    let strict = EighOptions::default().batch_policy(EighBatchPolicy::RequireBatched);
    let mut host = tenferro_cpu::CpuEngine::serial();

    let single = Tensor::from_vec_col_major(vec![2, 2], vec![2.0_f64, 0.0, 0.0, 5.0]).unwrap();
    for input in [single, batched_hermitian(1)] {
        let strict_result = input.eigh_with(&strict, &mut host).unwrap();
        let default_result = input.eigh_with(&EighOptions::default(), &mut host).unwrap();
        assert_eq!(strict_result.values.shape(), default_result.values.shape());
        assert_eq!(
            strict_result.values.as_slice::<f64>().unwrap(),
            default_result.values.as_slice::<f64>().unwrap(),
            "shape {:?}",
            input.shape()
        );
    }
}

/// `Uplo::Upper` returns `u = l^H`, so `u^H u == a` and `u` is upper triangular.
#[test]
fn cholesky_upper_uplo_reconstructs_the_matrix() {
    let mut host = tenferro_cpu::CpuEngine::serial();
    // Column-major [[4, 1, 1], [1, 3, 0], [1, 0, 2]]: Hermitian, positive definite.
    let a = Tensor::from_vec_col_major(
        vec![3, 3],
        vec![4.0_f64, 1.0, 1.0, 1.0, 3.0, 0.0, 1.0, 0.0, 2.0],
    )
    .unwrap();

    let lower = a
        .cholesky_with(&CholeskyOptions::default().uplo(Uplo::Lower), &mut host)
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec();
    let upper = a
        .cholesky_with(&CholeskyOptions::default().uplo(Uplo::Upper), &mut host)
        .unwrap()
        .as_slice::<f64>()
        .unwrap()
        .to_vec();

    let close = |x: f64, y: f64| (x - y).abs() < 1e-9;
    // `u` is the conjugate transpose of `l`, entry by entry: `u[i][j] = l[j][i]`.
    for i in 0..3 {
        for j in 0..3 {
            assert!(
                close(upper[i + 3 * j], lower[j + 3 * i]),
                "u[{i}][{j}] = {} but conj(l[{j}][{i}]) = {}",
                upper[i + 3 * j],
                lower[j + 3 * i]
            );
        }
    }
    // Only the upper triangle is populated.
    for i in 1..3 {
        for j in 0..i {
            assert_eq!(upper[i + 3 * j], 0.0, "u[{i}][{j}] should be zero");
        }
    }
    // `u^H u == a`.
    for i in 0..3 {
        for j in 0..3 {
            let mut sum = 0.0;
            for k in 0..3 {
                sum += upper[k + 3 * i] * upper[k + 3 * j];
            }
            assert!(
                close(sum, a.as_slice::<f64>().unwrap()[i + 3 * j]),
                "(u^H u)[{i}][{j}] = {sum}"
            );
        }
    }
}

/// `EighOptions::uplo(Upper)` reads the upper triangle: the lower half is garbage.
#[test]
fn eigh_upper_uplo_reads_only_the_upper_triangle() {
    let mut host = tenferro_cpu::CpuEngine::serial();
    let close = |x: f64, y: f64| (x - y).abs() < 1e-9;

    // Upper triangle of [[4, 2], [2, 3]]; the lower half is `NaN`.
    let mut upper = vec![4.0_f64, f64::NAN, 2.0, 3.0];
    let upper_tensor = Tensor::from_vec_col_major(vec![2, 2], upper.clone()).unwrap();
    let from_upper = upper_tensor
        .eigh_with(&EighOptions::default().uplo(Uplo::Upper), &mut host)
        .unwrap();

    // The same matrix spelled with its lower triangle, read with the default.
    upper[1] = 2.0;
    let lower = vec![4.0_f64, 2.0, f64::NAN, 3.0];
    let lower_tensor = Tensor::from_vec_col_major(vec![2, 2], lower).unwrap();
    let from_lower = lower_tensor
        .eigh_with(&EighOptions::default().uplo(Uplo::Lower), &mut host)
        .unwrap();

    let expected = [(7.0 - 17.0_f64.sqrt()) / 2.0, (7.0 + 17.0_f64.sqrt()) / 2.0];
    let got = from_upper.values.as_slice::<f64>().unwrap();
    assert!(close(got[0], expected[0]) && close(got[1], expected[1]));
    assert_eq!(
        got,
        from_lower.values.as_slice::<f64>().unwrap(),
        "the two triangles name the same matrix"
    );

    // The default is still the lower triangle: reading `upper`'s NaN lower half
    // with `Uplo::Lower` does not give the same answer.
    let naive = upper_tensor
        .eigh_with(&EighOptions::default(), &mut host)
        .unwrap();
    assert!(!close(
        naive.values.as_slice::<f64>().unwrap()[0],
        expected[0]
    ));
}

/// Complex `MatOp::Adjoint` conjugates before transposing: `a^H x = b`.
#[test]
fn complex_triangular_solve_honours_adjoint() {
    let mut host = tenferro_cpu::CpuEngine::serial();
    // Lower triangular, column-major:
    //   a = [[1 + i,     0,     0],
    //        [2,      3 - i,    0],
    //        [0,        4i,   5 + 0i]]
    let a = Tensor::from_vec_col_major(
        vec![3, 3],
        vec![
            Complex64::new(1.0, 1.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(3.0, -1.0),
            Complex64::new(0.0, 4.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(5.0, 0.0),
        ],
    )
    .unwrap();

    // Hand-picked `x`, so `b = a^H x` is known exactly in complex arithmetic.
    let x = [
        Complex64::new(1.0, -2.0),
        Complex64::new(0.5, 0.25),
        Complex64::new(-1.0, 3.0),
    ];
    // a^H = conj(a)^T. Its row `i` is conj(a) column `i`, i.e. conj(a[i][:]).
    let a_slice = a.as_slice::<Complex64>().unwrap().to_vec();
    let mut b = [Complex64::new(0.0, 0.0); 3];
    for i in 0..3 {
        let mut sum = Complex64::new(0.0, 0.0);
        for k in 0..3 {
            // (a^H)[i][k] = conj(a[k][i]).
            sum += a_slice[k + 3 * i].conj() * x[k];
        }
        b[i] = sum;
    }
    let b_tensor = Tensor::from_vec_col_major(vec![3, 1], b.to_vec()).unwrap();

    let solved = a
        .triangular_solve_with(
            &b_tensor,
            &TriangularSolveOptions::default().op(MatOp::Adjoint),
            &mut host,
        )
        .unwrap();
    let got = solved.as_slice::<Complex64>().unwrap();

    for i in 0..3 {
        assert!(
            (got[i] - x[i]).norm() < 1e-12,
            "x[{i}]: got {:?}, want {:?}",
            got[i],
            x[i]
        );
    }

    // `MatOp::Transpose` of the same matrix is a different system: check the
    // adjoint path is not just the transpose path.
    let transposed = a
        .triangular_solve_with(
            &b_tensor,
            &TriangularSolveOptions::default().op(MatOp::Transpose),
            &mut host,
        )
        .unwrap();
    let other = transposed.as_slice::<Complex64>().unwrap();
    assert!(
        (0..3).any(|i| (other[i] - x[i]).norm() > 1e-9),
        "transpose and adjoint must not agree on a complex matrix"
    );
}

#[test]
fn matrix_norm_with_identity_axes_reads_the_input_in_place() {
    // Column-major [[1, -2], [3, 4]].
    let input = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 3.0, -2.0, 4.0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();
    let axes = || Some([0, 1].into_iter().collect::<AxisVec>());
    let scalar = |ord: NormOrd, host: &mut CpuEngine| {
        let out = input
            .norm_with(&NormOptions::default().ord(ord).axes(axes()), host)
            .unwrap();
        out.as_slice::<f64>().unwrap()[0]
    };
    assert_eq!(scalar(NormOrd::P(1.0), &mut host), 6.0);
    assert_eq!(scalar(NormOrd::Inf, &mut host), 7.0);
    assert_eq!(scalar(NormOrd::NegInf, &mut host), 3.0);
    assert_eq!(scalar(NormOrd::Frobenius, &mut host), 30.0_f64.sqrt());

    // The same matrix through a transposed view and swapped axes must agree.
    let transposed =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, -2.0, 3.0, 4.0]).unwrap();
    let view = TensorRead::from_view(f64::tensor_view(
        transposed.as_view().transpose_view([1, 0]).unwrap(),
    ));
    let out = view
        .norm_with(
            &NormOptions::default().ord(NormOrd::P(1.0)).axes(axes()),
            &mut host,
        )
        .unwrap();
    assert_eq!(out.as_slice::<f64>().unwrap()[0], 6.0);
}

#[test]
fn matrix_two_norm_with_leading_axes_reads_a_strided_view_in_place() {
    // Column-major [[0, 4], [3, 0]]; its transposed view is [[0, 3], [4, 0]]
    // with non-leading strides and exact singular values {4, 3}.
    let owned =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![0.0, 3.0, 4.0, 0.0]).unwrap();
    let view = owned.as_view().transpose_view([1, 0]).unwrap();
    let input = TensorRead::from_view(f64::tensor_view(view));
    let mut host = CpuEngine::serial();
    let axes = || Some([0, 1].into_iter().collect::<AxisVec>());
    let scalar = |ord: NormOrd, host: &mut CpuEngine| {
        input
            .norm_with(&NormOptions::default().ord(ord).axes(axes()), host)
            .unwrap()
            .as_slice::<f64>()
            .unwrap()[0]
    };
    let tolerance = 1e-12;
    let largest = scalar(NormOrd::P(2.0), &mut host);
    assert!(
        (largest - 4.0).abs() <= tolerance,
        "largest singular value {largest}, expected 4 within {tolerance:e}"
    );
    let smallest = scalar(NormOrd::P(-2.0), &mut host);
    assert!(
        (smallest - 3.0).abs() <= tolerance,
        "smallest singular value {smallest}, expected 3 within {tolerance:e}"
    );
}

#[test]
#[cfg(target_pointer_width = "64")]
fn require_batched_rejects_a_batch_product_that_overflows_usize() {
    // #3196: each trailing extent fits `usize` but their product does not. The
    // zero leading extents make the tensor a legal empty operand, so the
    // product must be checked rather than panicking (debug) or wrapping to
    // zero (release) before the provider's rank validation runs.
    let empty = Tensor::from_vec_col_major(
        vec![0usize, 0, 1usize << 32, 1usize << 32],
        Vec::<f64>::new(),
    )
    .unwrap();
    let strict = EighOptions::default().batch_policy(EighBatchPolicy::RequireBatched);
    let mut host = tenferro_cpu::CpuEngine::serial();

    let error = empty.eigh_with(&strict, &mut host).unwrap_err();
    assert!(
        matches!(
            &error,
            tenferro_tensor::Error::Validation {
                source: tenferro_tensor::ValidationError::IntegerOverflow,
                ..
            }
        ),
        "the refusal should be a typed overflow: {error}"
    );

    let error = TensorRead::from_tensor(&empty)
        .eigh_with(&strict, &mut host)
        .unwrap_err();
    assert!(matches!(
        &error,
        tenferro_tensor::Error::Validation {
            source: tenferro_tensor::ValidationError::IntegerOverflow,
            ..
        }
    ));
}

#[test]
fn matrix_one_and_inf_norms_handle_non_leading_axes_and_batches() {
    let input = Tensor::from_vec_col_major(
        vec![2, 2, 2],
        vec![1.0_f64, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0],
    )
    .unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();
    let axes = || Some([2, 0].into_iter().collect::<AxisVec>());
    let norm = |ord: NormOrd, host: &mut CpuEngine| {
        input
            .norm_with(&NormOptions::default().ord(ord).axes(axes()), host)
            .unwrap()
            .as_slice::<f64>()
            .unwrap()
            .to_vec()
    };
    assert_eq!(norm(NormOrd::P(1.0), &mut host), vec![8.0, 12.0]);
    assert_eq!(norm(NormOrd::P(-1.0), &mut host), vec![6.0, 10.0]);
    assert_eq!(norm(NormOrd::Inf, &mut host), vec![11.0, 15.0]);
    assert_eq!(norm(NormOrd::NegInf, &mut host), vec![3.0, 7.0]);
}

#[test]
fn public_overwrite_destinations_for_eig_eigvals_det_slogdet_and_norm() {
    let mut host = CpuEngine::serial();
    let c_nan = Complex64::new(f64::NAN, f64::NAN);

    // Real rotation-scaled matrix [[1, -2], [2, 1]] has conjugate eigenvalues 1 ± 2i.
    let rot =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, -2.0, 1.0]).unwrap();
    let mut eig_vals =
        TypedTensor::<Complex64>::from_vec_col_major(vec![2], vec![c_nan; 2]).unwrap();
    let mut eig_vecs =
        TypedTensor::<Complex64>::from_vec_col_major(vec![2, 2], vec![c_nan; 4]).unwrap();
    rot.eig_into(
        &mut host,
        Eig {
            values: Dest::overwrite(&mut eig_vals),
            vectors: Dest::overwrite(&mut eig_vecs),
        },
    )
    .unwrap();
    let mut vals_only =
        TypedTensor::<Complex64>::from_vec_col_major(vec![2], vec![c_nan; 2]).unwrap();
    rot.eigvals_into(&mut host, Dest::overwrite(&mut vals_only))
        .unwrap();
    for v in eig_vals.host_data().unwrap() {
        assert!((v.re - 1.0).abs() < 1e-12 && (v.im.abs() - 2.0).abs() < 1e-12);
    }
    assert_eq!(
        vals_only.host_data().unwrap(),
        eig_vals.host_data().unwrap()
    );

    // Singular matrix: det = 0, sign = 0, log_abs_det = -inf.
    let singular = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 2.0, 4.0]).unwrap();
    let mut det_out = Tensor::from_vec_col_major(vec![], vec![f64::NAN]).unwrap();
    singular
        .det_into(&mut host, Dest::overwrite(&mut det_out))
        .unwrap();
    assert_eq!(det_out.as_slice::<f64>().unwrap(), &[0.0]);

    let mut sign_out = Tensor::from_vec_col_major(vec![], vec![f64::NAN]).unwrap();
    let mut log_out = Tensor::from_vec_col_major(vec![], vec![f64::NAN]).unwrap();
    singular
        .slogdet_into(
            &mut host,
            Slogdet {
                sign: Dest::overwrite(&mut sign_out),
                log_abs_det: Dest::overwrite(&mut log_out),
            },
        )
        .unwrap();
    assert_eq!(sign_out.as_slice::<f64>().unwrap(), &[0.0]);
    assert_eq!(log_out.as_slice::<f64>().unwrap(), &[f64::NEG_INFINITY]);

    // Complex norm into real magnitude destination.
    let cmat = TypedTensor::<Complex64>::from_vec_col_major(
        vec![2, 2],
        vec![
            Complex64::new(3.0, 4.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 12.0),
        ],
    )
    .unwrap();
    let mut norm_out = TypedTensor::<f64>::from_vec_col_major(vec![], vec![f64::NAN]).unwrap();
    cmat.norm_into(
        &NormOptions::default(),
        &mut host,
        Dest::overwrite(&mut norm_out),
    )
    .unwrap();
    assert!((norm_out.host_data().unwrap()[0] - 13.0).abs() < 1e-12);
}
