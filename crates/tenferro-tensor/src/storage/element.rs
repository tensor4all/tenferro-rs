//! The dtype tag storage needs from an element type.

use num_complex::{Complex32, Complex64};
use tenferro_tensor_core::DType;

/// Sealed element tag for typed storage access.
///
/// The module is private and the trait is not re-exported, so no downstream
/// crate can implement it. It carries only the dtype: storage code needs no
/// other `TensorScalar` capability.
pub trait StorageElement: Copy + Send + Sync + 'static {
    /// The [`DType`] tag of this element type.
    const STORAGE_DTYPE: DType;
}

macro_rules! impl_storage_element {
    ($($ty:ty => $dtype:ident),+ $(,)?) => {
        $(
            impl StorageElement for $ty {
                const STORAGE_DTYPE: DType = DType::$dtype;
            }
        )+
    };
}

impl_storage_element!(
    f64 => F64,
    f32 => F32,
    i32 => I32,
    i64 => I64,
    bool => Bool,
    Complex64 => C64,
    Complex32 => C32,
);
