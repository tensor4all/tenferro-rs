//! CPU `erfc` and `xlogy` kernel accuracy, special values, strided fallback,
//! and dtype rejection tests.

use super::*;
use tenferro_tensor::{TensorRead, TensorView};

/// Fixed reference table for `erfc(x)` (from `libm::erfc` / standard high-precision values).
const ERFC_REFERENCE: &[(f64, f64)] = &[
    (0.0, 1.0),
    (1.0, 0.157_299_207_050_285_13),
    (0.5, 0.479_500_122_186_953_5),
    (2.0, 0.004_677_734_981_047_266),
    (3.0, 0.000_022_090_496_998_585_44),
    (5.0, 1.537_459_794_428_035e-12),
    (-0.5, 1.520_499_877_813_046_5),
    (-1.0, 1.842_700_792_949_715),
    (-2.0, 1.995_322_265_018_952_7),
    (-5.0, 1.999_999_999_998_462_6),
];

#[test]
fn erfc_f64_fixed_values_and_symmetry() {
    let xs: Vec<f64> = ERFC_REFERENCE.iter().map(|row| row.0).collect();
    let input = Tensor::from_vec_col_major(vec![xs.len()], xs).unwrap();
    let out = crate::analytic::erfc(&input).unwrap();
    let out = out.as_slice::<f64>().unwrap();
    for (&got, &(x, want)) in out.iter().zip(ERFC_REFERENCE) {
        let tol = 4.0 * f64::EPSILON * want.abs().max(1.0e-300);
        assert!(
            (got - want).abs() <= tol,
            "erfc({x}) = {got}, expected {want} (tol={tol})"
        );
    }
    assert_eq!(out[0], 1.0);
    assert!((out[1] - 0.157_299_207_050_285_13).abs() <= 4.0 * f64::EPSILON);

    // erfc(-x) = 2 - erfc(x) across fixed positive points.
    let pos = [0.0_f64, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0];
    let neg: Vec<f64> = pos.iter().map(|&x| -x).collect();
    let p_out =
        crate::analytic::erfc(&Tensor::from_vec_col_major(vec![pos.len()], pos.to_vec()).unwrap())
            .unwrap();
    let n_out =
        crate::analytic::erfc(&Tensor::from_vec_col_major(vec![neg.len()], neg).unwrap()).unwrap();
    for ((&x, &ep), &en) in pos
        .iter()
        .zip(p_out.as_slice::<f64>().unwrap())
        .zip(n_out.as_slice::<f64>().unwrap())
    {
        assert!(
            (en - (2.0 - ep)).abs() <= 4.0 * f64::EPSILON,
            "erfc(-{x}) = {en}, 2 - erfc({x}) = {}",
            2.0 - ep
        );
    }
}

#[test]
fn erfc_f32_fixed_values_and_symmetry() {
    let xs: Vec<f32> = ERFC_REFERENCE.iter().map(|row| row.0 as f32).collect();
    let input = Tensor::from_vec_col_major(vec![xs.len()], xs).unwrap();
    let out = crate::analytic::erfc(&input).unwrap();
    let out = out.as_slice::<f32>().unwrap();
    for (&got, &(x, want)) in out.iter().zip(ERFC_REFERENCE) {
        let want32 = want as f32;
        let tol = 8.0 * f32::EPSILON * want32.abs().max(1.0e-30);
        assert!(
            (got - want32).abs() <= tol,
            "erfcf({x}) = {got}, expected {want32} (tol={tol})"
        );
    }
    assert_eq!(out[0], 1.0_f32);
    assert!((out[1] - 0.157_299_2_f32).abs() <= 4.0 * f32::EPSILON);

    let pos = [0.0_f32, 0.25, 0.5, 1.0, 2.0, 3.0];
    let neg: Vec<f32> = pos.iter().map(|&x| -x).collect();
    let p_out =
        crate::analytic::erfc(&Tensor::from_vec_col_major(vec![pos.len()], pos.to_vec()).unwrap())
            .unwrap();
    let n_out =
        crate::analytic::erfc(&Tensor::from_vec_col_major(vec![neg.len()], neg).unwrap()).unwrap();
    for ((&x, &ep), &en) in pos
        .iter()
        .zip(p_out.as_slice::<f32>().unwrap())
        .zip(n_out.as_slice::<f32>().unwrap())
    {
        assert!(
            (en - (2.0_f32 - ep)).abs() <= 8.0 * f32::EPSILON,
            "erfcf(-{x}) = {en}, 2 - erfcf({x}) = {}",
            2.0_f32 - ep
        );
    }
}

#[test]
fn erfc_special_values_follow_ieee_limits() {
    let input = Tensor::from_vec_col_major(
        vec![5],
        vec![0.0_f64, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN],
    )
    .unwrap();
    let out = crate::analytic::erfc(&input).unwrap();
    let out = out.as_slice::<f64>().unwrap();
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], 1.0);
    assert_eq!(out[2], 0.0);
    assert_eq!(out[3], 2.0);
    assert!(out[4].is_nan());

    let input = Tensor::from_vec_col_major(
        vec![5],
        vec![0.0_f32, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN],
    )
    .unwrap();
    let out = crate::analytic::erfc(&input).unwrap();
    let out = out.as_slice::<f32>().unwrap();
    assert_eq!(out[0], 1.0_f32);
    assert_eq!(out[1], 1.0_f32);
    assert_eq!(out[2], 0.0_f32);
    assert_eq!(out[3], 2.0_f32);
    assert!(out[4].is_nan());
}

#[test]
fn erfc_session_path_reads_strided_views_and_rejects_non_real_dtypes() {
    let mut backend = crate::CpuEngine::serial();
    let base =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![0.0, 1.0, 2.0, -1.0]).unwrap();
    let transposed = base.as_view().transpose_view([1, 0]).unwrap();
    let out = crate::test_support::on_engine(&mut backend, |session| {
        session.erfc_read(TensorRead::from_view(TensorView::F64(transposed)))
    })
    .unwrap()
    .unwrap();
    let out = out.as_slice::<f64>().unwrap();
    // Column-major [[0.0, 2.0], [1.0, -1.0]] transposed reads 0.0, 2.0, 1.0, -1.0.
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], libm::erfc(2.0));
    assert_eq!(out[2], libm::erfc(1.0));
    assert_eq!(out[3], libm::erfc(-1.0));

    for input in [
        Tensor::from_vec_col_major(vec![1], vec![num_complex::Complex64::new(0.5, 0.0)]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![num_complex::Complex32::new(0.5, 0.0)]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![1_i32]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![true]).unwrap(),
    ] {
        let err = crate::test_support::on_engine(&mut backend, |session| {
            session.erfc_read(TensorRead::from_tensor(&input))
        })
        .unwrap()
        .unwrap_err();
        assert!(
            matches!(err, crate::Error::UnsupportedDType { op: "erfc", .. }),
            "{err:?}"
        );
    }
}

#[test]
fn xlogy_f64_and_f32_fixed_values_and_specials() {
    let mut backend = crate::CpuEngine::serial();
    let a = Tensor::from_vec_col_major(
        vec![16],
        vec![
            0.0_f64,
            -0.0,
            0.0,
            2.0,
            2.0,
            -3.0,
            0.0,
            0.0,
            0.0,
            0.0,
            2.0,
            -2.0,
            2.0,
            f64::NAN,
            f64::INFINITY,
            f64::INFINITY,
        ],
    )
    .unwrap();
    let b = Tensor::from_vec_col_major(
        vec![16],
        vec![
            0.0_f64,
            0.0,
            2.0,
            1.0,
            std::f64::consts::E,
            2.0,
            f64::INFINITY,
            -1.0,
            f64::NEG_INFINITY,
            f64::NAN,
            0.0,
            0.0,
            -1.0,
            1.0,
            2.0,
            1.0,
        ],
    )
    .unwrap();
    let out = crate::test_support::on_engine(&mut backend, |session| {
        session.xlogy_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))
    })
    .unwrap()
    .unwrap();
    let out = out.as_slice::<f64>().unwrap();
    assert_eq!(out[0], 0.0); // xlogy(0, 0) = 0
    assert_eq!(out[1], 0.0); // xlogy(-0, 0) = 0
    assert_eq!(out[2], 0.0); // xlogy(0, 2) = 0
    assert_eq!(out[3], 0.0); // xlogy(2, 1) = 0
    assert!((out[4] - 2.0).abs() <= 4.0 * f64::EPSILON); // xlogy(2, e) = 2
    assert!((out[5] - (-3.0 * 2.0_f64.ln())).abs() <= 4.0 * f64::EPSILON);
    assert_eq!(out[6], 0.0); // xlogy(0, +inf) = 0
    assert_eq!(out[7], 0.0); // xlogy(0, -1) = 0 (SciPy/PyTorch/JAX convention)
    assert_eq!(out[8], 0.0); // xlogy(0, -inf) = 0
    assert!(out[9].is_nan()); // xlogy(0, NaN) = NaN
    assert_eq!(out[10], f64::NEG_INFINITY); // xlogy(2, 0) = -inf
    assert_eq!(out[11], f64::INFINITY); // xlogy(-2, 0) = +inf
    assert!(out[12].is_nan()); // xlogy(2, -1) = NaN
    assert!(out[13].is_nan()); // xlogy(NaN, 1) = NaN
    assert_eq!(out[14], f64::INFINITY); // xlogy(+inf, 2) = +inf
    assert!(out[15].is_nan()); // xlogy(+inf, 1) = NaN

    // Same cases in f32.
    let a32 = Tensor::from_vec_col_major(
        vec![14],
        vec![
            0.0_f32,
            0.0,
            2.0,
            2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            2.0,
            -2.0,
            2.0,
            f32::NAN,
            f32::INFINITY,
            f32::INFINITY,
        ],
    )
    .unwrap();
    let b32 = Tensor::from_vec_col_major(
        vec![14],
        vec![
            0.0_f32,
            2.0,
            1.0,
            std::f32::consts::E,
            f32::INFINITY,
            -1.0,
            f32::NEG_INFINITY,
            f32::NAN,
            0.0,
            0.0,
            -1.0,
            0.0,
            2.0,
            0.5,
        ],
    )
    .unwrap();
    let out32 = crate::test_support::on_engine(&mut backend, |session| {
        session.xlogy_read(TensorRead::from_tensor(&a32), TensorRead::from_tensor(&b32))
    })
    .unwrap()
    .unwrap();
    let out32 = out32.as_slice::<f32>().unwrap();
    assert_eq!(out32[0], 0.0_f32);
    assert_eq!(out32[1], 0.0_f32);
    assert_eq!(out32[2], 0.0_f32);
    assert!((out32[3] - 2.0_f32).abs() <= 8.0 * f32::EPSILON);
    assert_eq!(out32[4], 0.0_f32);
    assert_eq!(out32[5], 0.0_f32); // xlogy(0, -1) = 0
    assert_eq!(out32[6], 0.0_f32); // xlogy(0, -inf) = 0
    assert!(out32[7].is_nan());
    assert_eq!(out32[8], f32::NEG_INFINITY);
    assert_eq!(out32[9], f32::INFINITY);
    assert!(out32[10].is_nan());
    assert!(out32[11].is_nan());
    assert_eq!(out32[12], f32::INFINITY);
    assert_eq!(out32[13], f32::NEG_INFINITY);
}

#[test]
fn xlogy_strided_fallback_scalar_broadcast_and_dtype_errors() {
    let mut backend = crate::CpuEngine::serial();

    // Strided view exercises the scalar zip_map2_into fallback (including xlogy(0, -1) = 0).
    let lhs = TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![0.0, 2.0, 3.0, 0.0]).unwrap();
    let rhs =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![0.0, 1.0, 2.0, -1.0]).unwrap();
    let lhs_t = lhs.as_view().transpose_view([1, 0]).unwrap();
    let rhs_t = rhs.as_view().transpose_view([1, 0]).unwrap();
    let out = crate::test_support::on_engine(&mut backend, |session| {
        session.xlogy_read(
            TensorRead::from_view(TensorView::F64(lhs_t)),
            TensorRead::from_view(TensorView::F64(rhs_t)),
        )
    })
    .unwrap()
    .unwrap();
    let out = out.as_slice::<f64>().unwrap();
    assert_eq!(out[0], 0.0);
    assert!((out[1] - 3.0 * 2.0_f64.ln()).abs() <= 4.0 * f64::EPSILON);
    assert_eq!(out[2], 0.0);
    assert_eq!(out[3], 0.0);

    // Rank-0 scalar broadcast (both left-scalar and right-scalar).
    let scalar_zero = Tensor::from_vec_col_major(vec![], vec![0.0_f64]).unwrap();
    let scalar_two = Tensor::from_vec_col_major(vec![], vec![2.0_f64]).unwrap();
    let vec_y = Tensor::from_vec_col_major(vec![3], vec![0.0_f64, 1.0, 4.0]).unwrap();
    let left_bcast = crate::test_support::on_engine(&mut backend, |session| {
        session.xlogy_read(
            TensorRead::from_tensor(&scalar_zero),
            TensorRead::from_tensor(&vec_y),
        )
    })
    .unwrap()
    .unwrap();
    assert_eq!(left_bcast.as_slice::<f64>().unwrap(), &[0.0, 0.0, 0.0]);

    let right_bcast = crate::test_support::on_engine(&mut backend, |session| {
        session.xlogy_read(
            TensorRead::from_tensor(&vec_y),
            TensorRead::from_tensor(&scalar_two),
        )
    })
    .unwrap()
    .unwrap();
    let right_bcast = right_bcast.as_slice::<f64>().unwrap();
    assert_eq!(right_bcast[0], 0.0);
    assert!((right_bcast[1] - 2.0_f64.ln()).abs() <= 4.0 * f64::EPSILON);
    assert!((right_bcast[2] - 4.0 * 2.0_f64.ln()).abs() <= 4.0 * f64::EPSILON);

    // Reject non-real dtypes and mismatched dtypes.
    for input in [
        Tensor::from_vec_col_major(vec![1], vec![num_complex::Complex64::new(1.0, 0.0)]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![num_complex::Complex32::new(1.0, 0.0)]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![1_i64]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![1_i32]).unwrap(),
        Tensor::from_vec_col_major(vec![1], vec![true]).unwrap(),
    ] {
        let err = crate::test_support::on_engine(&mut backend, |session| {
            session.xlogy_read(
                TensorRead::from_tensor(&input),
                TensorRead::from_tensor(&input),
            )
        })
        .unwrap()
        .unwrap_err();
        assert!(
            matches!(err, crate::Error::UnsupportedDType { op: "xlogy", .. }),
            "{err:?}"
        );
    }

    let f32_t = Tensor::from_vec_col_major(vec![1], vec![1.0_f32]).unwrap();
    let f64_t = Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap();
    let mismatch = crate::test_support::on_engine(&mut backend, |session| {
        session.xlogy_read(
            TensorRead::from_tensor(&f32_t),
            TensorRead::from_tensor(&f64_t),
        )
    })
    .unwrap()
    .unwrap_err();
    assert!(
        matches!(mismatch, crate::Error::Validation { .. }),
        "{mismatch:?}"
    );
}
