use super::{concrete_tensor_meta, tensor_meta_from_tensor};
use tenferro_tensor::Tensor;

#[test]
fn a_tensor_converts_to_its_exact_runtime_metadata() {
    let tensor = Tensor::from_vec_col_major(vec![2, 3], vec![1.0_f64; 6]).unwrap();
    let meta = tensor_meta_from_tensor(&tensor);

    assert_eq!(meta.rank(), 2);
    assert_eq!(meta, concrete_tensor_meta(tensor.dtype(), &[2, 3]));
}

#[test]
fn a_scalar_tensor_has_rank_zero_metadata() {
    let tensor = Tensor::from_vec_col_major(Vec::<usize>::new(), vec![4_i32]).unwrap();

    assert_eq!(tensor_meta_from_tensor(&tensor).rank(), 0);
}
