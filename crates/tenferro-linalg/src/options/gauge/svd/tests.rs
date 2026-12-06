use num_complex::{Complex32, Complex64};
use tenferro_tensor::{Error, Tensor, TypedTensor};

use super::{apply_svd_gauge, canonical_svd_gauge_layout};
use crate::options::SvdGauge;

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

// Regression tests for the canonical-pivot overflow (the two `canonical_pivot_svd_gauge_picks_larger_overflow_scale_*`
// tests below, svd x c64/c32): the complex pivot search must not square
// entries. Above ~1.3e154 (f64) or ~1.8e19 (f32) `norm_sqr` is `inf` (squaring
// overflows there), two such entries tie, and row 0 wins.
// Each column below has the larger-magnitude entry in row 1.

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
