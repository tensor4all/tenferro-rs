//! tenferro-rs#2909: a kernel compiled out by a `dtype-*` feature reports
//! [`Error::Unsupported`](tenferro_tensor::Error::Unsupported) naming the feature.
//!
//! The file is empty in a build that contains every dtype. The CI lane builds `tenferro-cpu` with
//! `--no-default-features --features dtype-f64` and runs this test; it asserts only the error
//! path, never a number the numerical tests already cover.
#![cfg(all(
    feature = "dtype-f64",
    not(feature = "dtype-f32"),
    not(feature = "dtype-c64")
))]

use num_complex::Complex64;
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{Error, Tensor, TensorAnalytic, TensorElementwise, TensorRead};

/// Fixed-seed data (an LCG), so the inputs are the same in every run.
fn samples(n: usize) -> Vec<f64> {
    let mut state = 0x2909_u64;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) % 1000) as f64 / 250.0
        })
        .collect()
}

fn assert_names_feature(err: Error, op: &str, feature: &str) {
    match &err {
        Error::Unsupported { op: got, message } => {
            assert_eq!(*got, op, "{err}");
            assert!(
                message.contains(&format!("`{feature}` is not enabled")),
                "the message must name the missing feature: {err}"
            );
        }
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
}

#[test]
fn compiled_out_dtypes_are_unsupported_and_the_kept_dtype_still_runs() {
    let mut engine = CpuEngine::serial();
    let data = samples(8);

    // f32 and c64 tensors can always be created: only their kernels are compiled out.
    let a32 =
        Tensor::from_vec_col_major(vec![8], data.iter().map(|&x| x as f32).collect::<Vec<_>>())
            .unwrap();
    let c64 = Tensor::from_vec_col_major(
        vec![8],
        data.iter()
            .map(|&x| Complex64::new(x, -x))
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let err = engine
        .add_read(TensorRead::from_tensor(&a32), TensorRead::from_tensor(&a32))
        .unwrap_err();
    assert_names_feature(err, "add", "dtype-f32");

    let err = engine.exp_read(TensorRead::from_tensor(&c64)).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported { .. }),
        "c64 exp must be Unsupported: {err}"
    );
    assert!(err.to_string().contains("dtype-c64"), "{err}");

    // No cast and no fallback: a mixed pair is refused, not widened.
    let a64 = Tensor::from_vec_col_major(vec![8], data).unwrap();
    let err = engine
        .add_read(TensorRead::from_tensor(&a64), TensorRead::from_tensor(&a32))
        .unwrap_err();
    assert!(err.to_string().contains("dtype-f32"), "{err}");

    // The dtype that is compiled in is unaffected.
    let sum = engine
        .add_read(TensorRead::from_tensor(&a64), TensorRead::from_tensor(&a64))
        .unwrap();
    assert_eq!(sum.shape(), &[8]);
}
