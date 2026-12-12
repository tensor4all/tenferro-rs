//! Host unit tests for raw CUDA session helpers.

use super::checked_output_bytes;

#[test]
fn checked_output_bytes_accepts_scalars_empty_shapes_and_rejects_overflow() {
    assert_eq!(
        checked_output_bytes::<f32>(&[], "raw_unit_scalar").expect("scalar f32 byte count"),
        std::mem::size_of::<f32>()
    );
    assert_eq!(
        checked_output_bytes::<f32>(&[2, 3], "raw_unit_matrix").expect("2x3 f32 byte count"),
        24
    );
    assert_eq!(
        checked_output_bytes::<f64>(&[0, 3], "raw_unit_empty").expect("empty f64 byte count"),
        0
    );
    assert!(
        checked_output_bytes::<f32>(&[usize::MAX, 2], "raw_unit_count_overflow").is_err(),
        "element-count overflow must be rejected before allocating"
    );
    assert!(
        checked_output_bytes::<f64>(&[usize::MAX / 4], "raw_unit_byte_overflow").is_err(),
        "byte-length overflow must be rejected before allocating"
    );
    assert!(
        checked_output_bytes::<bool>(&[0, isize::MAX as usize + 1], "raw_unit_layout_overflow")
            .is_err(),
        "an extent that overflows column-major metadata must be rejected even for zero-byte shapes"
    );
}
