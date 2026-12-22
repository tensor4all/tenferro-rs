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
