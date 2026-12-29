use super::*;

#[test]
fn offsets_walk_the_indices_in_column_major_order() {
    let offsets = |layout: &Layout| layout.offsets().collect::<Vec<_>>();
    let compact = Layout::compact(&[2, 3]).unwrap();
    assert_eq!(offsets(&compact), [0, 1, 2, 3, 4, 5]);
    assert_eq!(offsets(&compact.reversed()), [0, 2, 4, 1, 3, 5]);
    let signed = Layout::new(&[3, 1, 2], &[-2, isize::MAX, 0], 5).unwrap();
    assert_eq!(offsets(&signed), [5, 3, 1, 5, 3, 1]);
    assert_eq!(offsets(&Layout::compact(&[]).unwrap()), [0]);
    assert!(offsets(&Layout::compact(&[2, 0]).unwrap()).is_empty());
    let mut high = vec![1; 9];
    high[8] = 3;
    assert_eq!(offsets(&Layout::compact(&high).unwrap()), [0, 1, 2]);
}
