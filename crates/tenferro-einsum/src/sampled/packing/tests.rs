use super::maps;

#[test]
fn packed_rows() {
    let (order, restore) = maps(
        &[1, 4, 6, 3, 7, 0, 2, 5],
        &[0, 0, 0, 1, 1, 2, 2, 2],
        3,
        9,
        8,
    )
    .unwrap();
    assert_eq!(order, [1, 4, 6, 3, 7, 8, 0, 2, 5]);
    assert_eq!(restore, [0, 1, 2, 3, 4, 6, 7, 8]);
    assert!(maps(
        &[1, 4, 6, 3, 7, 0, 2, 5],
        &[0, 0, 0, 1, 1, 2, 2, 2],
        3,
        8,
        8
    )
    .is_none());
    assert!(maps(&[0, 1, 2], &[0, 1, 2], 3, 9, 3).is_none());
    assert!(maps(
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[0, 0, 0, 0, 0, 0, 1, 2],
        3,
        18,
        8
    )
    .is_none());
}

#[test]
fn packed_rows_reject_malformed_inputs() {
    let left = [0, 1, 2, 3, 4, 5];
    assert!(maps(&left, &[0, 0, 1, 1, 2, 2, 2], 3, 12, 6).is_none());
    assert!(maps(&left, &[0, 1, 0, 1, 2, 2], 3, 12, 6).is_none());
    assert!(maps(&left, &[0, 0, 0, 2, 2, 2], 3, 12, 6).is_none());
    assert!(maps(&left, &[0, 0, 1, 1, 2, 3], 3, 12, 6).is_none());
}
