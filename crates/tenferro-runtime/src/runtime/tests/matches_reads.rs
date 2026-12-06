use super::super::contract::signature::layout_class;
use super::super::*;
use tenferro_tensor::{
    AllocationDomainId, DType, MemoryKind, StridedSliceSpec, Tensor, TensorRead, TensorView,
};

fn tensor(len: usize) -> Tensor {
    Tensor::from_vec_col_major(vec![len], vec![1.0_f64; len]).unwrap()
}

/// `matches_reads` must agree with the full equality it replaces.
fn agrees(sig: &InputSignature, reads: &[TensorRead<'_>]) -> bool {
    let expected = InputSignature::from_reads(reads).is_ok_and(|s| s == *sig);
    let actual = sig.matches_reads(reads);
    assert_eq!(actual, expected);
    actual
}

fn mutated(sig: &InputSignature, change: impl FnOnce(&mut InputSignatureEntry)) -> InputSignature {
    let mut entries = sig.entries().to_vec();
    change(&mut entries[0]);
    InputSignature::new(entries)
}

#[test]
fn equal_inputs_match() {
    let x = tensor(4);
    let reads = [TensorRead::from_tensor(&x)];
    let sig = InputSignature::from_reads(&reads).unwrap();
    assert!(agrees(&sig, &reads));
    assert!(!agrees(&sig, &[]));
}

#[test]
fn each_differing_field_is_a_mismatch() {
    let x = tensor(4);
    let reads = [TensorRead::from_tensor(&x)];
    let sig = InputSignature::from_reads(&reads).unwrap();

    let cases: Vec<(&str, InputSignature)> = vec![
        ("dtype", mutated(&sig, |e| e.dtype = DType::F32)),
        ("extent", mutated(&sig, |e| e.shape[0] = 5)),
        (
            "placement",
            mutated(&sig, |e| e.placement.memory_kind = MemoryKind::PinnedHost),
        ),
        (
            "layout class",
            mutated(&sig, |e| e.layout_class = layout_class(false)),
        ),
        // Same layout class (compact), different strides.
        ("strides", mutated(&sig, |e| e.strides[0] = 2)),
        ("alignment", mutated(&sig, |e| e.alignment_log2 = Some(0))),
        (
            "alignment known",
            mutated(&sig, |e| e.alignment_log2 = None),
        ),
        (
            "backend family",
            mutated(&sig, |e| e.backend_family = Some("other")),
        ),
        (
            "allocation domain",
            mutated(&sig, |e| {
                e.allocation_domain = Some(AllocationDomainId::fresh())
            }),
        ),
    ];
    for (name, other) in cases {
        assert!(!agrees(&other, &reads), "a differing {name} must not match");
    }
}

#[test]
fn strided_view_matches_itself_and_differs_by_stride_only() {
    let x = tensor(8);
    let typed = x.as_typed::<f64>().unwrap();
    let step = |step: isize| {
        typed
            .as_view()
            .slice_axis_view(0, StridedSliceSpec::new(0, None, step))
            .unwrap()
    };
    let (v2, v3) = (step(2), step(3));
    let r2 = [TensorRead::from_view(TensorView::F64(v2))];
    let r3 = [TensorRead::from_view(TensorView::F64(v3))];
    let s2 = InputSignature::from_reads(&r2).unwrap();
    assert!(agrees(&s2, &r2));
    // Both are the strided layout class; only strides (and extent) differ.
    assert!(!agrees(&s2, &r3));
    let compact = [TensorRead::from_tensor(&x)];
    assert!(!agrees(&s2, &compact));
    // Same class, same extent, different strides.
    let only_strides = mutated(&s2, |e| e.strides[0] = 3);
    assert!(!agrees(&only_strides, &r2));
}
