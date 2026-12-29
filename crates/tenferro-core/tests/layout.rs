use tenferro_core::layout::{Layout, LayoutError};

#[test]
fn scalar_empty_inline_and_spilled_layouts() {
    assert_eq!(Layout::compact(&[]).unwrap().span().unwrap(), 0..1);
    assert_eq!(Layout::compact(&[3, 0, 2]).unwrap().span().unwrap(), 0..0);
    for rank in [1, 8, 9] {
        let dims = vec![2; rank];
        let layout = Layout::compact(&dims).unwrap();
        assert_eq!(layout.dims(), dims);
        assert_eq!(layout.strides()[rank - 1], 1 << (rank - 1));
        assert_eq!(layout.span().unwrap(), 0..(1 << rank));
    }
}

#[test]
fn signed_and_broadcast_strides_round_trip() {
    let layout = Layout::new(&[3, 2], &[-2, 0], 5).unwrap();
    assert_eq!(layout.span().unwrap(), 1..6);
    assert!(layout.raw_ref(&[0; 5]).is_err());
    let data = [0; 6];
    let raw = layout.raw_ref(&data).unwrap();
    assert_eq!(Layout::from_raw_ref(&raw).unwrap(), layout);
}

#[test]
fn index_overflow_and_underflow_are_rejected() {
    assert_eq!(
        Layout::compact(&[isize::MAX as usize, 2]),
        Err(LayoutError::IndexRange)
    );
    assert_eq!(
        Layout::new(&[2], &[1], isize::MAX),
        Err(LayoutError::IndexRange)
    );
    assert_eq!(Layout::new(&[2], &[-2], 1), Err(LayoutError::IndexRange));
}

#[test]
fn compact_and_injective_edge_cases() {
    assert!(!Layout::new(&[2], &[1], 1).unwrap().is_compact());
    let huge = isize::MAX as usize + 1;
    let huge_dim = Layout::new(&[huge], &[1], 0).unwrap();
    assert!(!huge_dim.is_compact());
    let step_overflow = Layout::new(&[2, 1 << 62], &[1, 2], 0).unwrap();
    assert!(!step_overflow.is_compact());

    let count_overflow = Layout::new(&[usize::MAX, 2], &[0, 0], 0).unwrap();
    assert!(!count_overflow.is_injective());
    assert!(Layout::new(&[1], &[7], 0).unwrap().is_injective());

    let large_injective = Layout::new(&[2, 40_000], &[1, 3], 0).unwrap();
    assert!(large_injective.is_injective());
    let large_overlap = Layout::new(&[2, 40_000], &[1, 1], 0).unwrap();
    assert!(!large_overlap.is_injective());
    let large_zero_stride = Layout::new(&[40_000, 2], &[0, 1], 0).unwrap();
    assert!(!large_zero_stride.is_injective());
}

#[test]
fn high_rank_layouts_construct_clone_compare_and_transpose() {
    for rank in [8usize, 9, 32] {
        let dims: Vec<usize> = (0..rank).map(|i| (i % 3) + 2).collect();
        let layout = Layout::compact(&dims).unwrap();
        assert_eq!(layout.dims(), dims.as_slice());
        assert!(layout.is_compact());
        let cloned = layout.clone();
        assert_eq!(cloned, layout);
        let perm: Vec<usize> = (0..rank).rev().collect();
        let transposed = layout.transpose(&perm).unwrap();
        let expected_dims: Vec<usize> = perm.iter().map(|&axis| dims[axis]).collect();
        let expected_strides: Vec<isize> =
            perm.iter().map(|&axis| layout.strides()[axis]).collect();
        assert_eq!(transposed.dims(), expected_dims.as_slice());
        assert_eq!(transposed.strides(), expected_strides.as_slice());
        assert_ne!(transposed, layout);
        assert_eq!(transposed.transpose(&perm).unwrap(), layout);

        let non_compact = Layout::new(&dims, &vec![2_isize; rank], 0).unwrap();
        assert_eq!(non_compact.dims(), dims.as_slice());
        assert_eq!(non_compact.strides(), &vec![2_isize; rank][..]);
        assert!(!non_compact.is_compact());
        assert_eq!(non_compact.clone(), non_compact);
    }
    assert!(Layout::compact(&[2, 3]).unwrap().transpose(&[0]).is_err());
    assert!(Layout::compact(&[2, 3])
        .unwrap()
        .transpose(&[0, 0])
        .is_err());
}
