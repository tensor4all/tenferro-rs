use super::*;

#[test]
fn alias_kinds_check_storage_order_and_element_count() {
    let compact = |dims: &[usize]| Layout::compact(dims).unwrap();
    let relabel = AliasKind::CompactRelabel;
    assert!(relabel.admits(&compact(&[2, 3]), &compact(&[6])));
    assert!(relabel.admits(&compact(&[6]), &compact(&[3, 2])));
    assert!(!relabel.admits(&compact(&[2, 3]), &compact(&[5])));
    // Equal dims, but the elements are stored in the other order.
    let permuted = compact(&[2, 3]).reversed();
    assert_eq!(permuted.dims(), compact(&[3, 2]).dims());
    assert!(!relabel.admits(&permuted, &compact(&[3, 2])));
    assert!(!relabel.admits(&Layout::new(&[6], &[1], 1).unwrap(), &compact(&[6])));
    assert!(!AliasKind::SameLayout.admits(&compact(&[2, 3]), &compact(&[6])));
    assert!(AliasKind::SameLayout.admits(&compact(&[2, 3]), &compact(&[2, 3])));
}
