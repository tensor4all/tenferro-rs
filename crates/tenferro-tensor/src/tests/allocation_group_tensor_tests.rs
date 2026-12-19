use std::sync::atomic::Ordering;

use crate::storage::tests::group::ByteAllocation;
use crate::{DynRank, GroupError};

#[test]
fn set_placement_survives_the_allocation_group_round_trip() {
    let mut tensor =
        crate::TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0; 4]).unwrap();
    let placement = crate::Placement {
        memory_kind: crate::MemoryKind::PinnedHost,
        device: None,
        cpu_affinity: Some(crate::CpuDomainId::new(3)),
    };
    tensor
        .set_placement(placement.clone())
        .expect("pinned host memory describes the host payload");
    let tensor = crate::Tensor::from_typed(tensor);

    let (mut group, slots) = crate::Tensor::pack_into_group(vec![tensor]).unwrap();
    assert_eq!(
        crate::TensorRead::from_group(&group, slots[0])
            .unwrap()
            .placement(),
        &placement,
        "read_view must report the placement the tensor entered the group with"
    );
    let extracted = crate::Tensor::take_from_group(&mut group, slots[0]).unwrap();
    assert_eq!(
        extracted.placement(),
        &placement,
        "take_tensor must restore the placement set before the round trip"
    );
    assert_eq!(extracted.as_slice::<f64>().unwrap(), &[1.0; 4]);
}

#[test]
fn provider_view_host_mapping_uses_derived_layout_and_releases_guard() {
    let (allocation, reads, _) = ByteAllocation::build(901, 16);
    let mut tensor = crate::TypedTensor::<i32>::from_backend_allocation(
        [2, 2],
        allocation,
        crate::Placement {
            memory_kind: crate::MemoryKind::Managed,
            device: None,
            cpu_affinity: None,
        },
    )
    .unwrap();
    tensor
        .with_host_write(|data| data.copy_from_slice(&[1, 2, 3, 4]))
        .unwrap();
    let view = tensor
        .as_view()
        .slice_axis_view(1, crate::StridedSliceSpec::new(1, Some(2), 1))
        .unwrap();
    assert_eq!(
        view.with_host_read(|data| data.to_vec()).unwrap(),
        vec![3, 4]
    );
    assert_eq!(reads.load(Ordering::Relaxed), 1);
    let transposed = tensor.as_view().transpose_view([1, 0]).unwrap();
    assert!(transposed.with_host_read(|_| ()).is_err());
    assert_eq!(
        reads.load(Ordering::Relaxed),
        1,
        "reject unsupported layout before mapping"
    );
    drop((view, transposed));
    tensor.with_host_write(|data| data[0] = 9).unwrap();
    tensor
        .with_host_read(|data| assert_eq!(data, &[9, 2, 3, 4]))
        .unwrap();
    let placement = tensor.placement().clone();
    let (group, slots) =
        crate::Tensor::pack_into_group(vec![crate::Tensor::from_typed(tensor)]).unwrap();
    assert_eq!(
        crate::TensorRead::from_group(&group, slots[0])
            .unwrap()
            .placement(),
        &placement
    );
    assert_eq!(
        crate::Tensor::from_group(group, slots[0])
            .unwrap()
            .placement(),
        &placement
    );
}

/// Extraction must not change values: a strided view-shaped descriptor is
/// refused and the group keeps reading the view (#1938 PR review).
#[test]
fn non_compact_view_descriptors_are_refused_by_extraction_and_keep_their_values() {
    let base = || crate::Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]);
    let cases: Vec<(&str, crate::TensorValue, Vec<f64>)> = vec![
        (
            "transpose",
            crate::TensorValue::from_tensor(base().unwrap())
                .transpose_view([1, 0])
                .unwrap(),
            vec![1.0, 3.0, 2.0, 4.0],
        ),
        (
            "broadcast",
            crate::TensorValue::from_tensor(
                crate::Tensor::from_vec_col_major(vec![2], vec![5.0_f64, 6.0]).unwrap(),
            )
            .broadcast_in_dim_view([2, 2], [0])
            .unwrap(),
            vec![5.0, 6.0, 5.0, 6.0],
        ),
    ];
    for (name, value, expected) in cases {
        let Ok((group, slot, _, _)) = value.try_into_group_parts() else {
            panic!("{name}: a pooled value enters a group");
        };
        let (group, error) = match crate::Tensor::from_group(group, slot) {
            Ok(tensor) => panic!("{name}: extracted {:?}", tensor.as_slice::<f64>()),
            Err(failure) => failure,
        };
        assert_eq!(
            error,
            GroupError::NonCompactDescriptor { slot: slot.index() },
            "{name}"
        );
        // The unchanged group still reads the logical view values.
        let read = crate::TensorRead::from_group(&group, slot).unwrap();
        let mut values = Vec::new();
        let crate::TensorView::F64(view) = read
            .tensor_view()
            .expect("a group descriptor holds a preset scalar")
        else {
            panic!("{name}: an f64 descriptor");
        };
        let shape = view.shape().to_vec();
        let mut index = vec![0usize; shape.len()];
        for _ in 0..shape.iter().product::<usize>() {
            values.push(*view.get(&index).unwrap());
            for (axis, extent) in shape.iter().enumerate() {
                index[axis] += 1;
                if index[axis] < *extent {
                    break;
                }
                index[axis] = 0;
            }
        }
        assert_eq!(values, expected, "{name}");
    }

    // A compact whole-allocation descriptor still extracts.
    let (group, slots) = crate::Tensor::pack_into_group(vec![base().unwrap()]).unwrap();
    let tensor = crate::Tensor::from_group(group, slots[0]).unwrap();
    assert_eq!(tensor.as_slice::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
}

/// The extracted owner of the compact `[1..3]` slice of a four-element `f64`
/// root (#2023): a host owner whose descriptor offset is one.
fn offset_slice_owner() -> crate::TypedTensor<f64> {
    let value = crate::TensorValue::from_tensor(
        crate::Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap(),
    )
    .slice_view(&crate::SliceConfig {
        starts: vec![1],
        limits: vec![3],
        strides: vec![1],
    })
    .unwrap();
    let (group, slot, _, _) = value
        .try_into_group_parts()
        .expect("a pooled value enters a group");
    let tensor =
        crate::Tensor::from_group(group, slot).expect("a compact root-spanning slice extracts");
    <f64 as crate::TensorScalar>::into_typed(tensor).unwrap_or_else(|_| unreachable!())
}

/// A compact offset slice extracts by preserving its descriptor layout over the
/// whole root allocation: logical reads stay slice-bounded while the root is
/// retained so an in-place consumer can write only the slice (#2023).
#[test]
fn compact_slice_extraction_preserves_offset_extent_and_root() {
    let value = crate::TensorValue::from_tensor(
        crate::Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap(),
    )
    .slice_view(&crate::SliceConfig {
        starts: vec![1],
        limits: vec![3],
        strides: vec![1],
    })
    .unwrap();
    // The logical layout keeps the slice offset and extent before extraction.
    assert_eq!(value.shape(), &[2]);
    assert_eq!(value.offset(), 1);
    assert_eq!(
        value
            .tensor_read()
            .expect("a preset dtype always has the requested representation")
            .as_slice::<f64>()
            .unwrap(),
        &[2.0, 3.0]
    );
    let (group, slot, _, _) = value
        .try_into_group_parts()
        .expect("a pooled value enters a group");
    let tensor =
        crate::Tensor::from_group(group, slot).expect("a compact root-spanning slice extracts");
    let mut typed =
        <f64 as crate::TensorScalar>::into_typed(tensor).unwrap_or_else(|_| unreachable!());
    // The extracted owner still retains the whole root allocation, reachable
    // through the typed view that carries the descriptor offset.
    assert_eq!(
        typed.as_view().host_storage().unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(typed.as_view().offset(), 1);
    // Every logical accessor reads the slice, never the root prefix.
    assert_eq!(typed.as_view().as_slice().unwrap(), &[2.0, 3.0]);
    assert_eq!(typed.as_slice().unwrap(), &[2.0, 3.0]);
    assert_eq!(typed.get(&[0]).unwrap(), &2.0);
    assert_eq!(typed.get(&[1]).unwrap(), &3.0);
    *typed.get_mut(&[1]).unwrap() = 30.0;
    assert_eq!(
        typed.as_view().host_storage().unwrap(),
        &[1.0, 2.0, 30.0, 4.0],
        "logical indexing must write the slice element and nothing outside it"
    );
    // The host mapping guards expose the same logical extent, so a
    // mapping-based consumer cannot read or overwrite the root prefix (#2023).
    assert_eq!(typed.map_read().unwrap().len(), 2);
    assert_eq!(&typed.map_read().unwrap()[..], &[2.0, 30.0]);
    typed
        .map_write()
        .unwrap()
        .copy_from_slice(&[2.0, 40.0])
        .unwrap_or_else(|_| unreachable!());
    assert_eq!(
        typed.as_view().host_storage().unwrap(),
        &[1.0, 2.0, 40.0, 4.0],
        "a mapping write must not touch the root outside the slice"
    );
    // The exclusive view applies the descriptor offset once and stays inside
    // the slice.
    {
        let mut view = typed.as_view_mut();
        assert_eq!(view.offset(), 1);
        *view.get_mut(&[1]).unwrap() = 50.0;
    }
    assert_eq!(
        typed.as_view().host_storage().unwrap(),
        &[1.0, 2.0, 50.0, 4.0]
    );
    assert_eq!(typed.host_data().unwrap(), &[2.0, 50.0]);
    // An explicit copy keeps the logical shape, extent and values.
    let copy = typed.duplicate().unwrap();
    assert_eq!(copy.shape(), &[2]);
    assert_eq!(copy.as_slice().unwrap(), &[2.0, 50.0]);
    // The parts export keeps the logical extent as well.
    let (buffer, layout, _placement) = copy.into_parts().expect("a host owner extracts its parts");
    assert_eq!(layout.shape(), &[2]);
    let crate::StorageBuffer::Host(data) = buffer else {
        unreachable!("an extracted host owner keeps its host root")
    };
    assert_eq!(data.as_slice(), &[2.0, 50.0]);
    // The vector export returns the slice, not the root allocation.
    let (shape, data) = typed.into_vec_col_major().unwrap();
    assert_eq!(shape, vec![2]);
    assert_eq!(data.as_slice(), &[2.0, 50.0]);
}

/// #2023: the parts export consumes the descriptor's logical extent too, so an
/// offset owner is not exported as its root.
#[test]
fn offset_owner_exports_its_logical_extent() {
    let typed = offset_slice_owner();
    let (buffer, layout, _placement) = typed.into_parts().expect("a host owner exports its parts");
    assert_eq!(layout.shape(), &[2]);
    let crate::StorageBuffer::Host(data) = buffer else {
        unreachable!("an extracted host owner keeps its host root")
    };
    assert_eq!(data.as_slice(), &[2.0, 3.0]);
}

/// #2023: an owning reinterpretation rebases the descriptor over the same root,
/// and a value over the result duplicates like the original.
#[test]
fn offset_owner_owning_reinterpretation_round_trips() {
    let value = crate::TensorValue::from_tensor(
        crate::Tensor::from_vec_col_major(
            vec![4],
            (1..=4)
                .map(|x| crate::Complex64::new(x as f64, 0.0))
                .collect(),
        )
        .unwrap(),
    )
    .slice_view(&crate::SliceConfig {
        starts: vec![1],
        limits: vec![3],
        strides: vec![1],
    })
    .unwrap();
    let (group, slot, _, _) = value
        .try_into_group_parts()
        .expect("a pooled value enters a group");
    let tensor =
        crate::Tensor::from_group(group, slot).expect("a compact root-spanning slice extracts");
    let typed = <crate::Complex64 as crate::TensorScalar>::into_typed(tensor)
        .unwrap_or_else(|_| unreachable!());
    let real = typed.into_real().unwrap_or_else(|_| unreachable!());
    let reals = [2.0_f64, 0.0, 3.0, 0.0];
    assert_eq!(real.host_data().unwrap(), &reals);
    let value = crate::TensorValue::from_tensor(crate::Tensor::from_typed(real));
    let duplicated = value
        .duplicate()
        .expect("a reinterpreted root-relative value duplicates");
    assert_eq!(
        duplicated
            .tensor_read()
            .expect("a preset dtype always has the requested representation")
            .as_slice::<f64>()
            .unwrap(),
        &reals
    );
}

/// #2023: a backend owner stays whole-root. The provider binding path reads the
/// root handle without a descriptor offset, so a compact slice of a managed or
/// device allocation must not extract - even when its placement metadata says
/// host.
#[test]
fn compact_slice_extraction_refuses_a_backend_owner() {
    let host_label = crate::Placement {
        memory_kind: crate::MemoryKind::UnpinnedHost,
        device: None,
        cpu_affinity: None,
    };
    for (case, relabel_as_host) in [("managed placement", false), ("host-labelled", true)] {
        let (allocation, _reads, _writes) = ByteAllocation::build(902, 32);
        let placement = crate::Placement {
            memory_kind: crate::MemoryKind::Managed,
            device: None,
            cpu_affinity: None,
        };
        let mut tensor =
            crate::TypedTensor::<i64>::from_backend_allocation([4], allocation, placement).unwrap();
        // The label is not authority: relabelling a backend root as host must
        // not make its compact slice extractable.
        if relabel_as_host {
            // A backend handle is opaque to the tensor crate, so a host label on
            // one is a routing key it cannot contradict. The extraction path
            // must still refuse the owner, because the label is not authority.
            tensor
                .set_placement(host_label.clone())
                .expect("a backend handle may carry a caller-chosen storage class");
        }
        let value = crate::TensorValue::from_tensor(crate::Tensor::from_typed(tensor))
            .slice_view(&crate::SliceConfig {
                starts: vec![1],
                limits: vec![3],
                strides: vec![1],
            })
            .unwrap();
        let (group, slot, _, _) = value
            .try_into_group_parts()
            .expect("a pooled value enters a group");
        assert!(
            matches!(
                crate::Tensor::from_group(group, slot),
                Err((_, GroupError::NonCompactDescriptor { .. }))
            ),
            "{case} must not extract"
        );
    }
}

/// #2023: a value whose layout is relative to a retained root duplicates that
/// backing root, not the exported prefix the owner's logical accessors expose.
#[test]
fn root_relative_value_duplicates_its_backing_root() {
    let value = crate::TensorValue::from_tensor(
        crate::Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap(),
    )
    .slice_view(&crate::SliceConfig {
        starts: vec![1],
        limits: vec![3],
        strides: vec![1],
    })
    .unwrap();
    let (group, slot, _, _) = value
        .try_into_group_parts()
        .expect("a pooled value enters a group");
    let tensor =
        crate::Tensor::from_group(group, slot).expect("a compact root-spanning slice extracts");
    let typed = <f64 as crate::TensorScalar>::into_typed(tensor).unwrap_or_else(|_| unreachable!());
    let value = crate::TensorValue::from_tensor(crate::Tensor::from_typed(typed));
    assert_eq!(value.offset(), 1);
    let duplicated = value
        .duplicate()
        .expect("a root-relative value duplicates its backing storage");
    assert_eq!(duplicated.shape(), &[2]);
    assert_eq!(duplicated.offset(), 1);
    assert_eq!(
        duplicated
            .tensor_read()
            .expect("a preset dtype always has the requested representation")
            .as_slice::<f64>()
            .unwrap(),
        &[2.0, 3.0]
    );
    // The duplicate is the same kind of value as the original: both keep the
    // root-relative descriptor, so both convert to an owned tensor.
    assert_eq!(
        value.as_tensor().is_some(),
        duplicated.as_tensor().is_some()
    );
    assert!(duplicated.as_tensor().is_some());
    assert_eq!(
        duplicated.into_tensor().unwrap().as_slice::<f64>().unwrap(),
        &[2.0, 3.0]
    );
}

/// #2023: an exclusive real reinterpretation of a root-preserving complex owner
/// reads the same root region as the borrowed one, so the descriptor offset is
/// applied once.
#[test]
fn compact_slice_extraction_reinterprets_through_the_same_root() {
    let value = crate::TensorValue::from_tensor(
        crate::Tensor::from_vec_col_major(
            vec![4],
            (1..=4)
                .map(|x| crate::Complex64::new(x as f64, 0.0))
                .collect(),
        )
        .unwrap(),
    )
    .slice_view(&crate::SliceConfig {
        starts: vec![1],
        limits: vec![3],
        strides: vec![1],
    })
    .unwrap();
    let (group, slot, _, _) = value
        .try_into_group_parts()
        .expect("a pooled value enters a group");
    let tensor =
        crate::Tensor::from_group(group, slot).expect("a compact root-spanning slice extracts");
    let mut typed = <crate::Complex64 as crate::TensorScalar>::into_typed(tensor)
        .unwrap_or_else(|_| unreachable!());
    let slice_reals = [2.0_f64, 0.0, 3.0, 0.0];
    assert_eq!(
        typed.as_real_view().unwrap().as_slice().unwrap(),
        &slice_reals
    );
    assert_eq!(
        typed
            .as_real_view_mut()
            .unwrap()
            .as_read_only()
            .as_slice()
            .unwrap(),
        &slice_reals,
        "the exclusive reinterpretation must not shift into the root prefix"
    );
}

/// An owning real reinterpretation keeps the complex root, so the descriptor's
/// dtype and the root's scalar type differ from then on. Both read routes must
/// see it: the extracted owner and the group's own read view.
#[test]
fn owning_reinterpretation_of_a_complex_root_reads_back() {
    let value = crate::TensorValue::from_tensor(
        crate::Tensor::from_vec_col_major(
            vec![4],
            (1..=4)
                .map(|x| crate::Complex64::new(x as f64, 0.0))
                .collect(),
        )
        .unwrap(),
    )
    .slice_view(&crate::SliceConfig {
        starts: vec![1],
        limits: vec![3],
        strides: vec![1],
    })
    .unwrap();
    let (group, slot, _, _) = value
        .try_into_group_parts()
        .expect("a pooled value enters a group");
    let tensor =
        crate::Tensor::from_group(group, slot).expect("a compact root-spanning slice extracts");
    let typed = <crate::Complex64 as crate::TensorScalar>::into_typed(tensor)
        .unwrap_or_else(|_| unreachable!());
    let real = typed.into_real().unwrap_or_else(|_| unreachable!());
    let reals = [2.0_f64, 0.0, 3.0, 0.0];
    assert_eq!(real.host_data().unwrap(), &reals);

    // The extracted owner, then the same owner back in a group: the group read
    // resolves the descriptor's `f64` over a `Complex64` root.
    let value = crate::TensorValue::from_tensor(crate::Tensor::from_typed(real));
    assert_eq!(
        value
            .tensor_read()
            .expect("a preset dtype always has the requested representation")
            .as_slice::<f64>()
            .unwrap(),
        &reals
    );

    let (group, slot, _, _) = value
        .try_into_group_parts()
        .expect("the reinterpreted value enters a group again");
    let read = crate::TensorRead::from_group(&group, slot)
        .expect("the reinterpreted descriptor has backing storage");
    let crate::TensorView::F64(view) = read
        .tensor_view()
        .expect("a group descriptor holds a preset scalar")
    else {
        panic!("the reinterpreted descriptor is f64");
    };
    assert_eq!(view.shape(), &[2, 2]);
    assert_eq!(
        crate::Tensor::from_typed(
            <f64 as crate::TensorScalar>::into_typed(
                crate::Tensor::from_group(group, slot).unwrap()
            )
            .unwrap_or_else(|_| unreachable!())
        )
        .as_slice::<f64>()
        .unwrap(),
        &reals
    );
}

/// A group-backed zero-extent owner whose descriptor carries non-canonical
/// strides must not claim the stored compact fact: `layout()` then reports the
/// canonical compact layout instead of tripping the debug assertion in
/// `TensorLayout::from_stored_compact_col_major`.
#[test]
fn zero_extent_group_owner_with_noncanonical_strides_reports_compact_layout() {
    let empty = crate::Tensor::from_vec_col_major(vec![0, 3], Vec::<f64>::new()).unwrap();
    let (group, slots) = crate::Tensor::pack_into_group(vec![empty]).unwrap();
    let layout = crate::TensorLayout::<DynRank>::from_parts(
        vec![0, 3].into_iter().collect(),
        vec![5, 7].into_iter().collect(),
        0,
        0,
    )
    .unwrap();
    let tensor = crate::Tensor::from_group_with_layout(group, slots[0], &layout).unwrap();
    let typed = <f64 as crate::TensorScalar>::into_typed(tensor).unwrap();
    let reported = typed.layout();
    assert_eq!(reported.shape(), &[0, 3]);
    assert_eq!(reported.strides(), &[1, 0]);
}
