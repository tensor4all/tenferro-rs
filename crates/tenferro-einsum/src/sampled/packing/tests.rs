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

#[test]
fn bucketed_maps_restore_pair_order() {
    use super::{choose, Packing};
    use crate::sampled::plan::EagerPacking;

    let left = [1, 0, 3, 2, 7, 5, 4, 6];
    let right = [0, 0, 0, 0, 0, 0, 1, 2];
    let Some(Packing::Bucketed(rows)) = choose(&left, &right, 8, 3, 18) else {
        panic!("a padding-only rejection should use two buckets");
    };
    assert_eq!(rows.buckets.len(), 2);
    assert_eq!(rows.buckets[0].matrices, [1, 2]);
    assert_eq!(rows.buckets[0].width, 1);
    assert_eq!(rows.buckets[0].order, [6, 7]);
    assert_eq!(rows.buckets[1].matrices, [0]);
    assert_eq!(rows.buckets[1].width, 6);
    assert_eq!(rows.buckets[1].order, [0, 1, 2, 3, 4, 5]);
    assert_eq!(rows.restore, [2, 3, 4, 5, 6, 7, 0, 1]);
    assert_eq!(rows.padded_pair_count, None);
    assert_eq!(rows.held(24, 384, 16), Some(1056));
    assert_eq!(rows.held(usize::MAX, 1, 1), None);
    assert_eq!(
        EagerPacking::Bucketed(rows).fits_peak(0, 100, 0, 1),
        Some(false)
    );
    assert!(choose(&left, &right, 8, 3, 17).is_none());
    let balanced = [0, 0, 0, 1, 1, 2, 2, 2];
    assert!(matches!(
        choose(&left, &balanced, 8, 3, 9),
        Some(Packing::Uniform { .. })
    ));
}

#[test]
fn bucketed_restore_skips_padding_within_a_class() {
    use super::{choose, Packing};

    let left: Vec<_> = (0..32).collect();
    let right: Vec<_> = [0, 1, 1, 1, 2, 2, 2, 2]
        .into_iter()
        .chain(std::iter::repeat_n(3, 24))
        .collect();
    let Some(Packing::Bucketed(rows)) = choose(&left, &right, 32, 4, 96) else {
        panic!("the skewed counts should use three buckets");
    };
    assert_eq!(rows.buckets.len(), 3);
    assert_eq!(rows.buckets[0].matrices, [0]);
    assert_eq!(rows.buckets[0].width, 1);
    assert_eq!(rows.buckets[0].order, [0]);
    assert_eq!(rows.buckets[1].matrices, [1, 2]);
    assert_eq!(rows.buckets[1].width, 4);
    assert_eq!(rows.buckets[1].order, [1, 2, 3, 32, 4, 5, 6, 7]);
    assert_eq!(rows.buckets[2].matrices, [3]);
    assert_eq!(rows.buckets[2].width, 24);
    assert_eq!(rows.buckets[2].order, left[8..]);
    assert_eq!(
        rows.buckets.iter().map(|b| b.order.len()).sum::<usize>(),
        33
    );
    assert_eq!(rows.restore, (0..4).chain(5..33).collect::<Vec<_>>());
    assert_eq!(rows.padded_pair_count, Some(33));
    assert_eq!(rows.held(24, 384, 16), Some(2472));
    assert!(choose(&left, &right, 64, 4, 96).is_some());
}

#[test]
fn bucketed_peak_accounts_for_gather_and_pad_overlap() {
    use super::{choose, Packing};
    use crate::sampled::plan::EagerPacking;

    let counts = [1, 3, 4, 5, 9];
    let left: Vec<_> = (0..22).collect();
    let right: Vec<_> = counts
        .into_iter()
        .enumerate()
        .flat_map(|(matrix, count)| std::iter::repeat_n(matrix, count))
        .collect();
    let Some(Packing::Bucketed(rows)) = choose(&left, &right, 22, counts.len(), 45) else {
        panic!("the overlap case should produce padded buckets before the peak check");
    };
    // The 22 gathered and 23 padded columns coexist, for 1035 elements at
    // 23 per column. The generic step needs 22 pairs of 23 + 23 + 1 elements.
    assert_eq!(rows.held(23, 23, 1), Some(1035));
    assert_eq!(
        EagerPacking::Bucketed(rows).fits_peak(0, 23, 23, 1),
        Some(false)
    );
}
