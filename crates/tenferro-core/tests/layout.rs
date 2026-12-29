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
