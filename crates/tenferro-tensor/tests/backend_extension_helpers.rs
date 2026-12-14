//! Public-API-only tests for backend/extension helpers (`read_owned_tensor`,
//! `accumulate_dot_result_into`) (#2694).

use tenferro_tensor::backend::{accumulate_dot_result_into, read_owned_tensor};
use tenferro_tensor::{
    Complex64, ContractionScalar, DType, DotGeneralAccumulation, ErrorKind, Tensor, TensorRead,
    TensorView, TensorViewMut, TensorWrite, TypedTensor, TypedTensorViewMut, ValidationKind,
};

#[test]
fn read_owned_tensor_accepts_owned_and_rejects_borrowed_view() {
    let owned = Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let borrowed = read_owned_tensor("custom_op", TensorRead::from_tensor(&owned)).unwrap();
    assert!(std::ptr::eq(borrowed, &owned));

    let typed = TypedTensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    let err = read_owned_tensor(
        "custom_op",
        TensorRead::from_view(TensorView::F64(typed.as_view())),
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported);
    assert!(err.to_string().contains("custom_op"), "{err}");
}

#[test]
fn accumulate_dot_result_into_scales_overwrites_and_handles_strided_views() {
    // Compact beta != 0 accumulation on complex values.
    let dot = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex64::new(1.0, 2.0), Complex64::new(-3.0, 0.5)],
    )
    .unwrap();
    let mut out = Tensor::from_vec_col_major(
        vec![2],
        vec![Complex64::new(4.0, -1.0), Complex64::new(2.0, 3.0)],
    )
    .unwrap();
    let mut write = TensorWrite::from_tensor(&mut out);
    accumulate_dot_result_into(
        &dot,
        DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: ContractionScalar::C64(Complex64::new(2.0, 0.0)),
            beta: ContractionScalar::C64(Complex64::new(0.5, 0.0)),
        },
        &mut write,
    )
    .unwrap();
    assert_eq!(
        out.as_slice::<Complex64>().unwrap(),
        &[Complex64::new(4.0, 3.5), Complex64::new(-5.0, 2.5)]
    );

    // Compact beta == 0 overwrites NaN without propagating it.
    let dot_f64 = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, -5.0]).unwrap();
    let mut nan_out = Tensor::from_vec_col_major(vec![2], vec![f64::NAN, f64::NAN]).unwrap();
    let mut write_nan = TensorWrite::from_tensor(&mut nan_out);
    accumulate_dot_result_into(
        &dot_f64,
        DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: ContractionScalar::F64(2.0),
            beta: ContractionScalar::F64(0.0),
        },
        &mut write_nan,
    )
    .unwrap();
    assert_eq!(nan_out.as_slice::<f64>().unwrap(), &[6.0, -10.0]);

    // Strided mutable view accumulation leaves interleaved elements untouched.
    let mut storage = [10.0_f64, 77.0, 20.0];
    let view = TypedTensorViewMut::from_slice([2], [2], 0, &mut storage).unwrap();
    let mut write_view = TensorWrite::from_view(TensorViewMut::F64(view));
    accumulate_dot_result_into(
        &dot_f64,
        DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: ContractionScalar::F64(1.0),
            beta: ContractionScalar::F64(1.0),
        },
        &mut write_view,
    )
    .unwrap();
    assert_eq!(storage, [13.0, 77.0, 15.0]);
}

#[test]
fn accumulate_dot_result_into_rejects_shape_and_dtype_mismatches_without_panicking() {
    let dot = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();

    // Shape mismatch returns ValidationError::ShapeMismatch before touching out.
    let mut wrong_shape = Tensor::from_vec_col_major(vec![3], vec![9.0_f64, 8.0, 7.0]).unwrap();
    let mut write_shape = TensorWrite::from_tensor(&mut wrong_shape);
    let shape_err = accumulate_dot_result_into(
        &dot,
        DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: ContractionScalar::F64(1.0),
            beta: ContractionScalar::F64(0.0),
        },
        &mut write_shape,
    )
    .unwrap_err();
    assert_eq!(
        shape_err.kind(),
        ErrorKind::Validation(ValidationKind::ShapeMismatch)
    );
    assert_eq!(wrong_shape.as_slice::<f64>().unwrap(), &[9.0, 8.0, 7.0]);

    // Output dtype mismatch returns ValidationError::DTypeMismatch (never panics).
    let mut wrong_dtype = Tensor::from_vec_col_major(vec![2], vec![5.0_f32, 6.0]).unwrap();
    let mut write_dtype = TensorWrite::from_tensor(&mut wrong_dtype);
    let dtype_err = accumulate_dot_result_into(
        &dot,
        DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: ContractionScalar::F64(1.0),
            beta: ContractionScalar::F64(0.0),
        },
        &mut write_dtype,
    )
    .unwrap_err();
    assert_eq!(
        dtype_err.kind(),
        ErrorKind::Validation(ValidationKind::DTypeMismatch)
    );
    assert_eq!(wrong_dtype.as_slice::<f32>().unwrap(), &[5.0, 6.0]);

    // Accumulation beta scalar mismatch returns DTypeMismatch.
    let mut ok_out = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap();
    let mut write_ok = TensorWrite::from_tensor(&mut ok_out);
    let beta_err = accumulate_dot_result_into(
        &dot,
        DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: ContractionScalar::F64(1.0),
            beta: ContractionScalar::F32(0.0),
        },
        &mut write_ok,
    )
    .unwrap_err();
    assert_eq!(
        beta_err.kind(),
        ErrorKind::Validation(ValidationKind::DTypeMismatch)
    );
    assert!(beta_err.to_string().contains(&format!("{:?}", DType::F32)));

    // Non-floating dtype returns DTypeMismatch.
    let int_dot = Tensor::from_vec_col_major(vec![2], vec![1_i32, 2]).unwrap();
    let mut int_out = Tensor::from_vec_col_major(vec![2], vec![3_i32, 4]).unwrap();
    let mut write_int = TensorWrite::from_tensor(&mut int_out);
    let int_err = accumulate_dot_result_into(
        &int_dot,
        DotGeneralAccumulation {
            lhs_conj: false,
            rhs_conj: false,
            alpha: ContractionScalar::F64(1.0),
            beta: ContractionScalar::F64(0.0),
        },
        &mut write_int,
    )
    .unwrap_err();
    assert_eq!(
        int_err.kind(),
        ErrorKind::Validation(ValidationKind::DTypeMismatch)
    );
}
