//! Scalar dtype helpers shared by the linalg layers.

use tenferro_tensor::DType;

pub(crate) fn real_values_dtype(dtype: DType) -> DType {
    match dtype {
        DType::C64 => DType::F64,
        DType::C32 => DType::F32,
        other => other,
    }
}
