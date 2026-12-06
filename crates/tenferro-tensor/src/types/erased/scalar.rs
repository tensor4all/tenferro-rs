//! `TensorScalar` implementations for the supported element types.

use crate::error::ReinterpretError;
use crate::types::{
    PresetTensor, Tensor, TensorPayload, TensorRead, TensorScalar, TensorView, TensorViewMut,
    TensorWrite, TypedTensor, TypedTensorView, TypedTensorViewMut,
};
use num_complex::{Complex32, Complex64};
use tenferro_tensor_core::{DType, ValidationError};

macro_rules! impl_tensor_scalar {
    ($ty:ty, $real:ty, $variant:ident) => {
        impl TensorScalar for $ty {
            type Real = $real;

            #[inline]
            fn dtype() -> DType {
                <Self as crate::storage::StorageElement>::STORAGE_DTYPE
            }

            fn into_tensor(shape: Vec<usize>, data: Vec<Self>) -> crate::Result<Tensor> {
                TypedTensor::from_vec_col_major(shape, data).map(Self::typed_tensor_into_tensor)
            }

            fn typed_tensor_into_tensor(tensor: TypedTensor<Self>) -> Tensor {
                Tensor {
                    payload: TensorPayload::Native(PresetTensor::$variant(tensor)),
                }
            }

            fn tensor_read(tensor: &TypedTensor<Self>) -> TensorRead<'_> {
                TensorRead::from_view(TensorView::$variant(tensor.as_view()))
            }

            #[inline]
            fn tensor_view<'a>(view: TypedTensorView<'a, Self>) -> TensorView<'a> {
                TensorView::$variant(view)
            }

            #[inline]
            fn tensor_view_mut<'a>(view: TypedTensorViewMut<'a, Self>) -> TensorViewMut<'a> {
                TensorViewMut::$variant(view)
            }

            fn tensor_write(tensor: &mut TypedTensor<Self>) -> TensorWrite<'_> {
                TensorWrite::from_view(TensorViewMut::$variant(tensor.as_view_mut()))
            }

            fn as_slice(tensor: &Tensor) -> crate::Result<&[Self]> {
                tensor
                    .as_typed::<Self>()
                    .ok_or_else(|| {
                        crate::Error::validation(
                            "Tensor::as_slice",
                            ValidationError::DTypeMismatch {
                                expected: Self::dtype(),
                                actual: tensor.dtype(),
                            },
                        )
                    })?
                    .host_data()
            }

            fn as_slice_mut(tensor: &mut Tensor) -> crate::Result<&mut [Self]> {
                let actual = tensor.dtype();
                let typed = tensor.as_typed_mut::<Self>().ok_or_else(|| {
                    crate::Error::validation(
                        "Tensor::as_slice_mut",
                        ValidationError::DTypeMismatch {
                            expected: Self::dtype(),
                            actual,
                        },
                    )
                })?;
                typed.host_data_mut()
            }

            fn into_typed(
                tensor: Tensor,
            ) -> std::result::Result<TypedTensor<Self>, ReinterpretError<Tensor>> {
                let actual = tensor.dtype();
                match tensor.payload {
                    TensorPayload::Native(PresetTensor::$variant(typed)) => Ok(typed),
                    payload => Err(ReinterpretError::new(
                        Tensor { payload },
                        crate::Error::validation(
                            "TensorScalar::into_typed",
                            ValidationError::DTypeMismatch {
                                expected: Self::dtype(),
                                actual,
                            },
                        ),
                    )),
                }
            }
        }
    };
}

impl_tensor_scalar!(f64, f64, F64);

impl_tensor_scalar!(f32, f32, F32);

impl_tensor_scalar!(i64, i64, I64);

impl_tensor_scalar!(i32, i32, I32);

impl_tensor_scalar!(bool, bool, Bool);

impl_tensor_scalar!(Complex64, f64, C64);

impl_tensor_scalar!(Complex32, f32, C32);
