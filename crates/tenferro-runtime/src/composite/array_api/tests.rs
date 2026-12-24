use super::{expand_dims_shape, keepdims_shape, moveaxis_perm, squeeze_shape};
use tenferro_tensor::Error;

#[test]
fn keepdims_shape_sets_reduced_axes_to_one() -> Result<(), Error> {
    assert_eq!(keepdims_shape("t", &[2, 3, 4], Some(&[-1, 0]))?, [1, 3, 1]);
    assert_eq!(keepdims_shape("t", &[2, 3], None)?, [1, 1]);
    assert_eq!(keepdims_shape("t", &[2, 3], Some(&[]))?, [2, 3]);
    assert!(keepdims_shape("t", &[2, 3], Some(&[2])).is_err());
    assert!(keepdims_shape("t", &[2, 3], Some(&[1, -1])).is_err());
    Ok(())
}

#[test]
fn expand_dims_places_new_axes_in_the_result() -> Result<(), Error> {
    assert_eq!(expand_dims_shape(&[2, 3], &[0, -1])?, [1, 2, 3, 1]);
    assert_eq!(expand_dims_shape::<usize>(&[], &[0])?, [1]);
    assert!(expand_dims_shape(&[2], &[2]).is_err());
    assert!(expand_dims_shape(&[2], &[0, -3]).is_err());
    Ok(())
}

#[test]
fn squeeze_removes_only_unit_axes() -> Result<(), Error> {
    assert_eq!(squeeze_shape(&[1, 2, 1], &[0, -1])?, [2]);
    assert!(squeeze_shape(&[1, 2], &[1]).is_err());
    assert!(squeeze_shape(&[1, 2], &[2]).is_err());
    Ok(())
}

#[test]
fn moveaxis_keeps_the_order_of_the_other_axes() -> Result<(), Error> {
    assert_eq!(moveaxis_perm(4, &[0], &[-1])?, [1, 2, 3, 0]);
    assert_eq!(moveaxis_perm(4, &[-1], &[0])?, [3, 0, 1, 2]);
    assert_eq!(moveaxis_perm(4, &[0, 1], &[-1, -2])?, [2, 3, 1, 0]);
    assert!(moveaxis_perm(3, &[0, 1], &[0]).is_err());
    assert!(moveaxis_perm(3, &[0, 0], &[1, 2]).is_err());
    Ok(())
}
