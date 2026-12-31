use tenferro_core::layout::{Layout, LayoutError};

#[test]
fn scalar_empty_inline_and_spilled_layouts() {
    assert_eq!(Layout::compact(&[]).unwrap().span(), 0..1);
    assert_eq!(Layout::compact(&[3, 0, 2]).unwrap().span(), 0..0);
    for rank in [1, 8, 9] {
        let dims = vec![2; rank];
        let layout = Layout::compact(&dims).unwrap();
        assert_eq!(layout.dims(), dims);
        assert_eq!(layout.strides()[rank - 1], 1 << (rank - 1));
        assert_eq!(layout.span(), 0..(1 << rank));
    }
}

#[test]
fn signed_and_broadcast_strides_round_trip() {
    let layout = Layout::new(&[3, 2], &[-2, 0], 5).unwrap();
    assert_eq!(layout.span(), 1..6);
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
    assert_eq!(Layout::new(&[huge], &[1], 0), Err(LayoutError::IndexRange));
    // Neither the elements of a compact layout nor those of a broadcast one
    // may exceed the index space.
    for strides in [[1, 2], [0, 0]] {
        assert_eq!(
            Layout::new(&[2, 1 << 62], &strides, 0),
            Err(LayoutError::IndexRange)
        );
    }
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

#[test]
fn raw_descriptors_preserve_bounds_for_signed_empty_and_offset_layouts() {
    use strided_view::{RawStridedMut, RawStridedRef};
    use tenferro_core::tensor::Tensor;

    let cases = vec![
        Layout::compact(&[2, 3]).unwrap(),
        Layout::compact(&[2, 3]).unwrap().reversed(),
        Layout::new(&[3, 2], &[-2, 1], 5).unwrap(),
        Layout::new(&[3, 2], &[0, 1], 2).unwrap(),
        Layout::new(&[1, 3], &[-7, 2], 4).unwrap(),
        Layout::compact(&[2, 2, 2, 2, 2, 2, 2, 2, 2]).unwrap(),
        Layout::compact(&[0, 3]).unwrap(),
        Layout::new(&[2, 0], &[1, 2], 9).unwrap(),
    ];

    for layout in cases {
        let end = layout.span().end;
        let is_empty = layout.dims().contains(&0);

        // Exact backing length: matches `RawStridedRef::new` and `RawStridedMut::new`.
        let mut exact = vec![0_i32; end];
        let got_ref = layout.raw_ref(&exact).unwrap();
        let ref_oracle =
            RawStridedRef::new(&exact, layout.dims(), layout.strides(), layout.offset()).unwrap();
        assert_eq!(got_ref.dims(), ref_oracle.dims());
        assert_eq!(got_ref.strides(), ref_oracle.strides());
        assert_eq!(got_ref.offset(), ref_oracle.offset());
        assert_eq!(got_ref.data().len(), ref_oracle.data().len());

        let got_mut = layout.raw_mut(&mut exact).unwrap();
        let mut exact_oracle = vec![0_i32; end];
        let mut_oracle = RawStridedMut::new(
            &mut exact_oracle,
            layout.dims(),
            layout.strides(),
            layout.offset(),
        )
        .unwrap();
        assert_eq!(got_mut.dims(), mut_oracle.dims());
        assert_eq!(got_mut.strides(), mut_oracle.strides());
        assert_eq!(got_mut.offset(), mut_oracle.offset());

        // Short buffer: fails iff non-empty, matching `strided_view`.
        let short_len = end.saturating_sub(1);
        let mut short = vec![0_i32; short_len];
        assert_eq!(
            layout.raw_ref(&short).is_ok(),
            RawStridedRef::new(&short, layout.dims(), layout.strides(), layout.offset()).is_ok()
        );
        assert_eq!(layout.raw_ref(&short).is_ok(), is_empty);
        assert_eq!(layout.raw_mut(&mut short).is_ok(), is_empty);

        // HostGuard / HostMutGuard span descriptors match the span-shifted offset.
        let buf = hostbuf::Buffer::from(vec![7_i32; end]);
        let mut tensor = Tensor::from_host_buffer(layout.clone(), buf).ok().unwrap();
        let expected_offset = layout.offset() - layout.span().start as isize;
        {
            let guard = tensor.map().unwrap();
            let host = guard.host().unwrap();
            assert_eq!(host.dims(), layout.dims());
            assert_eq!(host.strides(), layout.strides());
            assert_eq!(host.offset(), expected_offset);
            assert_eq!(host.data().len(), layout.span().len());
        }
        if layout.is_injective() {
            let mut mguard = tensor.map_mut().unwrap();
            let mhost = mguard.host().unwrap();
            assert_eq!(mhost.dims(), layout.dims());
            assert_eq!(mhost.strides(), layout.strides());
            assert_eq!(mhost.offset(), expected_offset);
            assert_eq!(mhost.data().len(), layout.span().len());
            mguard.commit();
        }
    }
}
