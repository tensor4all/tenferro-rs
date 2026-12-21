//! `rocm_contract::contract` on a real AMD device.
//!
//! Every device test is `#[ignore]`d (run with `--ignored`) so a machine without ROCm reports
//! "ignored", not a pass.
#![cfg(feature = "rocm")]

use num_complex::Complex64;
use tenferro_linalg::rocm_contract::{contract, RocmContractError, RocmScalar};

#[test]
#[ignore = "needs ROCm and an AMD device; run with --ignored"]
fn matmul_2x2_known_values() {
    let c = contract(
        "ij,jk->ik",
        (&[2, 2], &[1.0_f64, 3.0, 2.0, 4.0]),
        (&[2, 2], &[5.0_f64, 7.0, 6.0, 8.0]),
    )
    .unwrap();
    assert_eq!(c.data, [19.0, 43.0, 22.0, 50.0]);
}

#[test]
fn trait_is_implemented_for_the_four_gemm_dtypes() {
    fn needs<T: RocmScalar>() {}
    needs::<f32>();
    needs::<f64>();
    needs::<num_complex::Complex32>();
    needs::<Complex64>();
}

#[test]
fn checked_shape_overflow_in_m_n_k_and_batch_returns_shape_error() {
    let cases: [(&str, &str, &[usize], &[usize]); 4] = [
        ("m", "ijk,kl->ijl", &[usize::MAX, 2, 1], &[1, 1]),
        ("n", "ik,kjl->ijl", &[1, 1], &[1, usize::MAX, 2]),
        ("k", "ijk,jkl->il", &[1, usize::MAX, 2], &[usize::MAX, 2, 1]),
        (
            "batch",
            "abij,abjk->abik",
            &[usize::MAX, 2, 1, 1],
            &[usize::MAX, 2, 1, 1],
        ),
    ];

    for (dim, spec, a_shape, b_shape) in cases {
        let err = contract::<f64>(spec, (a_shape, &[]), (b_shape, &[]))
            .expect_err("overflowing GEMM dimension must return a Shape error");
        match err {
            RocmContractError::Shape(msg) => {
                assert!(
                    msg.contains(dim) && msg.contains("overflow"),
                    "expected {dim} overflow message, got: {msg}"
                );
            }
            other => panic!("expected RocmContractError::Shape for {dim} overflow, got: {other:?}"),
        }
    }
}

#[test]
fn checked_shape_overflow_in_operand_and_output_len_returns_shape_error() {
    // Operand A element count overflows usize even though single-label m/n/k/batch fit.
    let err = contract::<f64>("ij,jk->ik", (&[usize::MAX, 2], &[]), (&[2, 2], &[0.0; 4]))
        .expect_err("overflowing operand A extent product must return a Shape error");
    match err {
        RocmContractError::Shape(msg) => {
            assert!(
                msg.contains("operand A") && msg.contains("overflow"),
                "expected operand A overflow message, got: {msg}"
            );
        }
        other => panic!("expected RocmContractError::Shape for operand A overflow, got: {other:?}"),
    }

    // Output element count (m * n * batch) overflows usize even when k == 0 gives empty operands.
    let half_plus_one = usize::MAX / 2 + 1;
    let err = contract::<f64>("ij,jk->ik", (&[half_plus_one, 0], &[]), (&[0, 2], &[]))
        .expect_err("overflowing output element count must return a Shape error");
    match err {
        RocmContractError::Shape(msg) => {
            assert!(
                msg.contains("output") && msg.contains("overflow"),
                "expected output element count overflow message, got: {msg}"
            );
        }
        other => panic!("expected RocmContractError::Shape for c_len overflow, got: {other:?}"),
    }
}

#[test]
fn rocm_contract_source_uses_checked_shape_products() {
    let source = include_str!("../src/rocm_contract.rs");
    let prod_code = source.split("#[cfg(test)]").next().unwrap_or(source);
    let normalized: String = prod_code.chars().filter(|c| !c.is_whitespace()).collect();
    for forbidden in ["iter().product", "product::<usize>", "s*=dims"] {
        assert!(
            !normalized.contains(forbidden),
            "src/rocm_contract.rs must not use unchecked `{forbidden}`"
        );
    }
}
