use num_complex::{Complex32, Complex64};

use crate::storage::StorageElement;
use crate::TensorScalar;

fn assert_same_dtype<T: TensorScalar>() {
    assert_eq!(
        <T as TensorScalar>::dtype(),
        <T as StorageElement>::STORAGE_DTYPE
    );
}

#[test]
fn storage_element_dtype_matches_tensor_scalar_dtype() {
    assert_same_dtype::<f32>();
    assert_same_dtype::<f64>();
    assert_same_dtype::<i32>();
    assert_same_dtype::<i64>();
    assert_same_dtype::<bool>();
    assert_same_dtype::<Complex32>();
    assert_same_dtype::<Complex64>();
}
