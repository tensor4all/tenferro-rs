use tenferro_tensor::DType;

#[test]
fn a_retained_owned_value_reads_back_and_renders_its_container() {
    // A value retained from an owned tensor keeps that tensor whole, so no
    // allocation group is promoted and no elements are copied
    // (tenferro-rs#2780 item 1, #2779 item 1). The handle renders the container
    // it holds rather than a slot.
    let tensor =
        tenferro_tensor::Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).expect("shape");
    let retained = super::RetainedValue::from_tensor(tensor);

    assert_eq!(retained.dtype(), DType::F64);
    assert_eq!(retained.shape(), &[2]);
    assert!(retained.is_owner_layout());
    let rendered = format!("{retained:?}");
    assert!(rendered.contains("RetainedValue"), "{rendered}");
    assert!(rendered.contains("Owned"), "{rendered}");

    // An owner-layout handle reads its tensor through the same view a compact
    // tensor offers, once `tensor_read` lifts the whole-tensor arm back to it.
    match retained.tensor_read().expect("an owner-layout read") {
        tenferro_tensor::TensorRead::Tensor(tensor) => {
            assert_eq!(
                tenferro_tensor::TensorRead::from_tensor(tensor)
                    .tensor_view()
                    .expect("preset scalar")
                    .as_slice::<f64>()
                    .expect("slice"),
                &[1.0, 2.0]
            );
        }
        tenferro_tensor::TensorRead::View(view) => {
            assert_eq!(view.as_slice::<f64>().expect("slice"), &[1.0, 2.0]);
        }
    }
    assert_eq!(
        retained
            .tensor_view()
            .expect("compact host view")
            .as_slice::<f64>()
            .expect("slice"),
        &[1.0, 2.0]
    );
}

#[test]
fn input_key_rejects_computed_values() {
    // A traced leaf is an addressable program input; a computed value is not, and
    // the traced layer reports that by returning no key instead of a fabricated one.
    use crate::{TraceContext, TracedTensor};

    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let computed = x.neg().unwrap();

    assert!(computed.input_key().is_none());
    let leaf_key = x.input_key().expect("a leaf exposes its input key");

    let derived: TracedTensor = trace.derive_tensor(x.trace_value()).unwrap();
    assert_eq!(derived.input_key(), Some(leaf_key));
}

#[test]
fn traced_tensor_debug_summarizes_without_graph_payload() {
    // Debug output is a summary: rank/dtype/shape and whether data is attached,
    // never the traced graph or the tensor payload.
    use crate::TraceContext;

    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(vec![1], vec![7.0_f64]).unwrap();

    let debug = format!("{x:?}");

    assert!(debug.contains("TracedTensor"), "{debug}");
    assert!(debug.contains("rank: 1"), "{debug}");
    assert!(debug.contains("has_data: true"), "{debug}");
    assert!(
        !debug.contains("7.0"),
        "payload stays out of Debug: {debug}"
    );
}

#[test]
fn derived_tensor_preserves_summary_fields() {
    // The AD transform hands the traced layer a value of its own context, and the
    // rebuilt tensor carries that value's authoritative metadata.
    use crate::{TraceContext, TracedTensor};

    let trace = TraceContext::new();
    let x = trace.from_vec_col_major(vec![1], vec![3.0_f64]).unwrap();

    let derived: TracedTensor = trace.derive_tensor(x.trace_value()).unwrap();

    assert_eq!(derived.rank, 1);
    assert_eq!(derived.dtype, DType::F64);
    assert_eq!(
        derived.sym_shape().map(<[crate::SymDim]>::to_vec),
        Some(vec![crate::SymDim::from(1)])
    );
    assert!(derived.context().same_context(&trace));
}
