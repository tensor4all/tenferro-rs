use num_complex::{Complex32, Complex64};

use super::normalize_eig_vectors;

fn norm64(column: &[Complex64]) -> f64 {
    column.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
}

#[test]
fn every_column_of_every_block_is_unit() {
    let mut vectors = [
        Complex64::new(3.0, 4.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(-2.0, 2.0),
        Complex64::new(0.5, 0.0),
        Complex64::new(0.0, -6.0),
        Complex64::new(1.0, 1.0),
        Complex64::new(1.0, 1.0),
    ];
    normalize_eig_vectors(&mut vectors, 2, 2).unwrap();
    for block in [&vectors[..4], &vectors[4..]] {
        for column in [&block[..2], &block[2..]] {
            assert!((norm64(column) - 1.0).abs() < 1e-12);
        }
    }
}

#[test]
fn a_huge_f32_column_does_not_square_to_infinity() {
    // 1e30 squared is inf in f32; the scaled sum keeps both terms in [0, 1].
    let mut vectors = [
        Complex32::new(1e30, 0.0),
        Complex32::new(1e30, 0.0),
        Complex32::new(0.0, 0.0),
        Complex32::new(0.0, -1e30),
    ];
    normalize_eig_vectors(&mut vectors, 2, 1).unwrap();
    let scale = 1.0 / 2.0_f32.sqrt();
    assert!((vectors[0].re - scale).abs() < 1e-6);
    assert!((vectors[1].re - scale).abs() < 1e-6);
    assert_eq!(vectors[3], Complex32::new(0.0, -1.0));
}

#[test]
fn a_tiny_f64_column_does_not_square_to_zero() {
    let mut vectors = [
        Complex64::new(1e-200, 0.0),
        Complex64::new(0.0, 1e-200),
        Complex64::new(0.0, 0.0),
        Complex64::new(1e-200, 0.0),
    ];
    normalize_eig_vectors(&mut vectors, 2, 1).unwrap();
    let scale = 1.0 / 2.0_f64.sqrt();
    assert!((vectors[0].re - scale).abs() < 1e-12);
    assert!((vectors[1].im - scale).abs() < 1e-12);
    assert_eq!(vectors[3], Complex64::new(1.0, 0.0));
}

#[test]
fn a_huge_f32_column_normalizes_to_the_exact_unit_vector() {
    // 1e30 is finite, but its square is inf in f32. Column 0 is
    // [1e30, 1e30], column 1 is [1e30, 0].
    let mut vectors = [
        Complex32::new(1.0e30, 0.0),
        Complex32::new(1.0e30, 0.0),
        Complex32::new(1.0e30, 0.0),
        Complex32::new(0.0, 0.0),
    ];
    normalize_eig_vectors(&mut vectors, 2, 1).unwrap();
    let unit = std::f32::consts::FRAC_1_SQRT_2;
    assert_eq!(vectors[0], Complex32::new(unit, 0.0));
    assert_eq!(vectors[1], Complex32::new(unit, 0.0));
    assert_eq!(vectors[2], Complex32::new(1.0, 0.0));
    assert_eq!(vectors[3], Complex32::new(0.0, 0.0));
}

#[test]
fn a_huge_f64_column_normalizes_to_the_exact_unit_vector() {
    // 1e300 is finite, and its square is finite in f64 but the accumulated
    // norm still has to stay in f64. Column 0 is [1e300, 1e300], column 1
    // is [1e300, 0].
    let mut vectors = [
        Complex64::new(1.0e300, 0.0),
        Complex64::new(1.0e300, 0.0),
        Complex64::new(1.0e300, 0.0),
        Complex64::new(0.0, 0.0),
    ];
    normalize_eig_vectors(&mut vectors, 2, 1).unwrap();
    let unit = 1.0 / 2.0_f64.sqrt();
    assert_eq!(vectors[0], Complex64::new(unit, 0.0));
    assert_eq!(vectors[1], Complex64::new(unit, 0.0));
    assert_eq!(vectors[2], Complex64::new(1.0, 0.0));
    assert_eq!(vectors[3], Complex64::new(0.0, 0.0));
}

#[test]
fn a_column_whose_norm_exceeds_the_element_max_still_normalizes() {
    // 8-15-17: every component is finite and below the element max, but
    // the true norm 17 * 2^k is above it. The old rescale materialized
    // magnitude * sqrt(sum) in the element type, so this was rejected.
    let scale32 = 2.0_f32.powi(124);
    let mut vectors = [
        Complex32::new(8.0 * scale32, 0.0),
        Complex32::new(15.0 * scale32, 0.0),
        Complex32::new(1.0, 0.0),
        Complex32::new(0.0, 0.0),
    ];
    normalize_eig_vectors(&mut vectors, 2, 1).unwrap();
    assert_eq!(vectors[0], Complex32::new(8.0 / 17.0, 0.0));
    assert_eq!(vectors[1], Complex32::new(15.0 / 17.0, 0.0));
    assert_eq!(vectors[2], Complex32::new(1.0, 0.0));
    assert_eq!(vectors[3], Complex32::new(0.0, 0.0));

    let scale64 = 2.0_f64.powi(1020);
    let mut vectors = [
        Complex64::new(8.0 * scale64, 0.0),
        Complex64::new(15.0 * scale64, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
    ];
    normalize_eig_vectors(&mut vectors, 2, 1).unwrap();
    assert_eq!(vectors[0], Complex64::new(8.0 / 17.0, 0.0));
    assert_eq!(vectors[1], Complex64::new(15.0 / 17.0, 0.0));
    assert_eq!(vectors[2], Complex64::new(1.0, 0.0));
    assert_eq!(vectors[3], Complex64::new(0.0, 0.0));
}

#[test]
fn a_non_finite_column_is_still_rejected() {
    for bad in [f64::INFINITY, f64::NAN] {
        let mut vectors = [
            Complex64::new(bad, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];
        let error = normalize_eig_vectors(&mut vectors, 2, 1).unwrap_err();
        assert!(format!("{error:?}").contains("NumericalFailure"));
        assert!(format!("{error:?}").contains("eigenvector column"));
    }
}

#[test]
fn a_failing_column_leaves_the_whole_slice_untouched() {
    // Column 0 is normalizable, column 1 is zero. Validation must run over
    // every column before the first write.
    let mut vectors = [
        Complex64::new(3.0, 0.0),
        Complex64::new(4.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
    ];
    let before = vectors;
    let error = normalize_eig_vectors(&mut vectors, 2, 1).unwrap_err();
    assert!(format!("{error:?}").contains("NumericalFailure"));
    assert!(format!("{error:?}").contains("eigenvector column"));
    assert_eq!(vectors, before);
}

#[test]
fn a_zero_column_is_the_typed_non_finite_failure() {
    let mut vectors = [Complex64::new(0.0, 0.0); 4];
    let error = normalize_eig_vectors(&mut vectors, 2, 1).unwrap_err();
    assert!(format!("{error:?}").contains("NumericalFailure"));
    assert!(format!("{error:?}").contains("eigenvector column"));
}

#[test]
fn a_short_slice_is_rejected_before_anything_is_written() {
    let mut vectors = [Complex64::new(2.0, 0.0), Complex64::new(0.0, 0.0)];
    let error = normalize_eig_vectors(&mut vectors, 2, 2).unwrap_err();
    assert!(format!("{error:?}").contains("8 needed"));
    assert_eq!(vectors[0], Complex64::new(2.0, 0.0));
}

#[test]
fn a_zero_column_count_is_rejected() {
    let mut vectors = [Complex64::new(1.0, 0.0)];
    assert!(normalize_eig_vectors(&mut vectors, 0, 1).is_err());
}
