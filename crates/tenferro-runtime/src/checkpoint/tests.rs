use super::{RetainedIntoError, RetainedValue};
use tenferro_tensor::{Tensor, TensorRead};

#[test]
fn a_retained_value_debugs_its_metadata_and_not_its_payload() {
    let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let retained = RetainedValue::from_tensor(tensor);

    assert_eq!(retained.shape(), &[2]);
    let text = format!("{retained:?}");
    assert!(text.contains("RetainedValue"), "{text}");
    // One retained value holds exactly one tensor, so nothing is pooled.
    assert!(text.contains("Owned"), "{text}");
    assert!(
        !text.contains("1.0"),
        "the retained payload stays out of Debug: {text}"
    );

    let read: TensorRead<'_> = retained.tensor_read().unwrap();
    assert_eq!(read.shape(), &[2]);
}

/// tenferro-rs#2779 item 2: a structural view is a layout over one shared
/// container, and `try_into_tensor` refuses it instead of handing back a
/// whole owner the caller asked to see only a part of.
#[test]
fn a_structural_layout_shares_the_container_and_refuses_extraction() {
    let tensor = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let retained = RetainedValue::from_tensor(tensor);
    let compact = retained
        .layout()
        .transpose_view([1, 0])
        .expect("a permutation of a compact layout");
    let transposed = retained.with_layout(compact).expect("a checked layout");

    assert_eq!(transposed.shape(), &[2, 2]);
    assert_eq!(transposed.strides(), &[2, 1]);
    assert!(!transposed.is_owner_layout());
    // The view reads the same storage: element (0, 1) is the owner's (1, 0).
    let read = transposed.tensor_read().expect("a shared view");
    assert_eq!(read.strides().expect("checked metadata"), vec![2, 1]);

    assert!(matches!(
        transposed.try_into_tensor().unwrap_err(),
        RetainedIntoError::Extract { .. }
    ));
    // The owner-layout handle is still extractable, because the view above
    // has been consumed.
    assert!(retained.try_into_tensor().is_ok());
}

#[test]
fn a_unique_retained_value_hands_its_tensor_back() {
    let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let retained = RetainedValue::from_tensor(tensor);

    let tensor = retained.try_into_tensor().expect("unique handle extracts");
    assert_eq!(tensor.shape(), &[2]);
}

#[test]
fn a_shared_retained_value_is_returned_unchanged() {
    let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let retained = RetainedValue::from_tensor(tensor);
    let other = retained.clone();

    let refused = retained.try_into_tensor().unwrap_err();
    assert!(matches!(refused, RetainedIntoError::Shared(_)));
    drop(refused);
    assert!(other.try_into_tensor().is_ok());
}

/// A compact slice of a uniquely held root is handed back as an owner that
/// still presents the slice layout over the whole retained root (#2023).
#[test]
fn a_compact_slice_of_a_unique_root_extracts_with_its_layout() {
    let tensor = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let retained = RetainedValue::from_tensor(tensor);
    let slice_layout = tenferro_tensor::TensorLayout::<tenferro_tensor::DynRank>::from_parts(
        [2usize].into_iter().collect(),
        [1isize].into_iter().collect(),
        1,
        4,
    )
    .expect("a slice inside the root");
    let slice = retained
        .with_layout(slice_layout)
        .expect("a checked layout");
    drop(retained);
    assert!(!slice.is_owner_layout());

    let tensor = slice.try_into_tensor().expect("a unique compact slice");
    assert_eq!(tensor.shape(), &[2]);
    assert_eq!(tensor.as_slice::<f64>().unwrap(), &[2.0, 3.0]);
}

/// While the owner handle is alive the slice is shared, so it is refused
/// unchanged instead of stealing the root.
#[test]
fn a_compact_slice_of_a_shared_root_stays_shared() {
    let tensor = Tensor::from_vec_col_major(vec![4], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let retained = RetainedValue::from_tensor(tensor);
    let slice_layout = tenferro_tensor::TensorLayout::<tenferro_tensor::DynRank>::from_parts(
        [2usize].into_iter().collect(),
        [1isize].into_iter().collect(),
        1,
        4,
    )
    .expect("a slice inside the root");
    let slice = retained
        .with_layout(slice_layout)
        .expect("a checked layout");

    assert!(matches!(
        slice.try_into_tensor().unwrap_err(),
        RetainedIntoError::Shared(_)
    ));
}

#[test]
fn restoring_owner_layout_marks_retained_value_as_owner_layout_again() {
    let tensor = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    let retained = RetainedValue::from_tensor(tensor);
    assert!(retained.is_owner_layout());

    let transposed = retained.transpose([1, 0]).unwrap();
    assert!(!transposed.is_owner_layout());
    assert_eq!(transposed.shape(), &[3, 2]);

    let restored = transposed.transpose([1, 0]).unwrap();
    assert!(restored.is_owner_layout());
    assert_eq!(restored.shape(), &[2, 3]);

    drop(retained);
    drop(transposed);
    let owned = restored
        .try_into_tensor()
        .expect("restored owner layout extracts without copying");
    assert_eq!(owned.shape(), &[2, 3]);
}
