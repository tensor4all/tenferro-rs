//! Public linalg error contracts for builds with a reduced set of dtype kernels.

#![cfg(not(all(
    feature = "dtype-f64",
    feature = "dtype-f32",
    feature = "dtype-c64",
    feature = "dtype-c32"
)))]

#[test]
fn concrete_spectral_norm_preserves_disabled_dtype_svd_error() {
    use tenferro_linalg::provider::LinalgBackend;
    use tenferro_linalg::{LinalgOps, NormOptions, NormOrd};
    use tenferro_tensor::{Error, Tensor};

    let fixtures = [
        #[cfg(not(feature = "dtype-f64"))]
        (
            Tensor::from_vec_col_major([2, 2], vec![1.0_f64; 4]).unwrap(),
            "dtype-f64",
        ),
        #[cfg(not(feature = "dtype-f32"))]
        (
            Tensor::from_vec_col_major([2, 2], vec![1.0_f32; 4]).unwrap(),
            "dtype-f32",
        ),
        #[cfg(not(feature = "dtype-c64"))]
        (
            Tensor::from_vec_col_major([2, 2], vec![num_complex::Complex64::new(1.0, 0.0); 4])
                .unwrap(),
            "dtype-c64",
        ),
        #[cfg(not(feature = "dtype-c32"))]
        (
            Tensor::from_vec_col_major([2, 2], vec![num_complex::Complex32::new(1.0, 0.0); 4])
                .unwrap(),
            "dtype-c32",
        ),
    ];
    let mut host = tenferro_cpu::CpuEngine::serial();
    let options = NormOptions::default().ord(NormOrd::P(2.0));
    for (input, feature) in fixtures {
        let actual = input.norm_with(&options, &mut host).unwrap_err();
        let reference = LinalgBackend::svd(&mut host, &input).unwrap_err();
        match (actual, reference) {
            (
                Error::Unsupported { op, message },
                Error::Unsupported {
                    op: "svd",
                    message: expected,
                },
            ) => {
                assert_eq!(op, "svd", "disabled `{feature}`");
                assert!(message.contains(feature), "{message}");
                assert_eq!(message, expected);
            }
            (actual, reference) => {
                panic!("disabled `{feature}`: norm {actual:?}, SVD {reference:?}")
            }
        }
    }
}

fn assert_disabled_dtype_view_norm_keeps_materialization_error<
    T: tenferro_tensor::TensorScalar + Copy,
>(
    data: Vec<T>,
    feature: &str,
) {
    use tenferro_linalg::{LinalgOps, NormOptions, NormOrd};
    use tenferro_tensor::{Error, TensorRead, TensorStructural, TypedTensor};

    let owned = TypedTensor::<T>::from_vec_col_major(vec![2, 2], data).unwrap();
    let view = owned.as_view().transpose_view([1, 0]).unwrap();
    let mut host = tenferro_cpu::CpuEngine::serial();
    let options = NormOptions::default().ord(NormOrd::P(2.0));
    let actual = TensorRead::from_view(T::tensor_view(view.clone()))
        .norm_with(&options, &mut host)
        .unwrap_err();
    let reference = TensorStructural::to_contiguous_read(
        &mut host,
        TensorRead::from_view(T::tensor_view(view)),
    )
    .unwrap_err();
    match (actual, reference) {
        (
            Error::Unsupported { op, message },
            Error::Unsupported {
                op: expected_op,
                message: expected_message,
            },
        ) => {
            assert_eq!(op, expected_op, "disabled `{feature}`");
            assert!(message.contains(feature), "{message}");
            assert_eq!(message, expected_message);
        }
        (actual, reference) => {
            panic!("disabled `{feature}` view: norm {actual:?}, staging {reference:?}")
        }
    }
}

#[test]
fn concrete_spectral_norm_view_preserves_disabled_dtype_staging_error() {
    #[cfg(not(feature = "dtype-f64"))]
    assert_disabled_dtype_view_norm_keeps_materialization_error(vec![1.0_f64; 4], "dtype-f64");
    #[cfg(not(feature = "dtype-f32"))]
    assert_disabled_dtype_view_norm_keeps_materialization_error(vec![1.0_f32; 4], "dtype-f32");
    #[cfg(not(feature = "dtype-c64"))]
    assert_disabled_dtype_view_norm_keeps_materialization_error(
        vec![num_complex::Complex64::new(1.0, 0.0); 4],
        "dtype-c64",
    );
    #[cfg(not(feature = "dtype-c32"))]
    assert_disabled_dtype_view_norm_keeps_materialization_error(
        vec![num_complex::Complex32::new(1.0, 0.0); 4],
        "dtype-c32",
    );
}
