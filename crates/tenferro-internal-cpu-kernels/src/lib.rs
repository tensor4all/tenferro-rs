#![doc(hidden)]
// A reduced build compiles dispatch arms out, which leaves helpers and imports that only those arms
// used; they are live in the default (`full`) build, where this lint stays on.
#![cfg_attr(
    not(feature = "full"),
    allow(unused_imports, unused_variables, unused_mut, dead_code)
)]

//! Internal ordinary CPU kernel implementations.
//!
//! Shared resource ownership is implemented by `tenferro-cpu-basic`; this crate
//! owns the ordinary dtype-dispatch kernel family.

/// The Rust scalar type behind a preset variant name a macro received.
#[allow(unused_macros)]
macro_rules! preset_scalar {
    (F32) => {
        f32
    };
    (F64) => {
        f64
    };
    (I32) => {
        i32
    };
    (I64) => {
        i64
    };
    (Bool) => {
        bool
    };
    (C32) => {
        num_complex::Complex32
    };
    (C64) => {
        num_complex::Complex64
    };
}
pub type Result<T> = tenferro_tensor::Result<T>;
pub use tenferro_cpu_basic::{
    cpu_backend_buffer_error, cpu_division_by_zero, typed_host_data, typed_view,
    typed_view_from_view, ConjElem, CpuNumericalError,
};
pub use tenferro_tensor::{CacheStats, DType, Error, ErrorKind};

pub mod dispatch;
pub mod elementwise;
pub mod read_into;
pub mod scalar_ops;
pub use read_into::elementwise_read_into_with_exec;

// Re-exported so the exported dispatch macros can name them with `$crate` paths.
pub use num_complex::{Complex32, Complex64};
#[cfg(test)]
use std::mem::MaybeUninit;
#[cfg(test)]
use strided_kernel::{map_into, Identity, StridedView};
#[cfg(test)]
use tenferro_cpu_basic::{BufferPool, PoolScalar, PooledUninitOutput};
#[cfg(test)]
use tenferro_tensor::{Tensor, TensorRank, TensorRead, TensorView, TypedTensor, TypedTensorView};

#[cfg(test)]
pub(crate) fn materialize_tensor_read(
    buffers: &mut BufferPool,
    op: &'static str,
    input: TensorRead<'_>,
) -> Result<Tensor> {
    match input {
        TensorRead::Tensor(tensor) => clone_host_tensor_read(op, tensor),
        TensorRead::View(view) => materialize_tensor_view(buffers, op, view),
    }
}

#[cfg(test)]
fn clone_host_tensor_read(op: &'static str, tensor: &Tensor) -> Result<Tensor> {
    macro_rules! clone_host {
        ($variant:ident, $tensor:expr) => {{
            typed_host_data(op, $tensor)?;
            Ok(Tensor::from_typed::<preset_scalar!($variant)>(
                $tensor.duplicate()?,
            ))
        }};
    }
    match tensor.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {
            let tensor = host_typed::<f32>(op, tensor)?;
            clone_host!(F32, tensor)
        }
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {
            let tensor = host_typed::<f64>(op, tensor)?;
            clone_host!(F64, tensor)
        }
        #[cfg(feature = "dtype-i32")]
        DType::I32 => {
            let tensor = host_typed::<i32>(op, tensor)?;
            clone_host!(I32, tensor)
        }
        #[cfg(feature = "dtype-i64")]
        DType::I64 => {
            let tensor = host_typed::<i64>(op, tensor)?;
            clone_host!(I64, tensor)
        }
        #[cfg(feature = "dtype-bool")]
        DType::Bool => {
            let tensor = host_typed::<bool>(op, tensor)?;
            clone_host!(Bool, tensor)
        }
        #[cfg(feature = "dtype-c32")]
        DType::C32 => {
            let tensor = host_typed::<Complex32>(op, tensor)?;
            clone_host!(C32, tensor)
        }
        #[cfg(feature = "dtype-c64")]
        DType::C64 => {
            let tensor = host_typed::<Complex64>(op, tensor)?;
            clone_host!(C64, tensor)
        }
        // A caller-owned payload must be duplicated by its owner, because this
        // crate cannot clone an erased element type.
        DType::External(type_id) => Err(tenferro_cpu_basic::unsupported_dtype_or_disabled(
            op,
            tenferro_tensor::DType::External(type_id),
            "an externally defined payload must be duplicated by its owner",
        )),
    }
}

#[cfg(test)]
/// The typed tensor behind `tensor`, or this module's refusal for a dtype it cannot clone.
///
/// Callers reach this from a match on `tensor.dtype()`, so `None` means the tag table and the
/// runtime dtype disagree rather than a caller mistake; the refusal carries the same text the
/// externally defined arm uses.
fn host_typed<'a, T: tenferro_tensor::TensorScalar>(
    op: &'static str,
    tensor: &'a Tensor,
) -> Result<&'a TypedTensor<T>> {
    tensor.as_typed::<T>().ok_or_else(|| {
        tenferro_cpu_basic::unsupported_dtype_or_disabled(
            op,
            tensor.dtype(),
            "an externally defined payload must be duplicated by its owner",
        )
    })
}

#[cfg(test)]
fn materialize_tensor_view(
    buffers: &mut BufferPool,
    op: &'static str,
    view: TensorView<'_>,
) -> Result<Tensor> {
    macro_rules! materialize {
        ($variant:ident, $view:expr) => {{
            Ok(Tensor::from_typed::<preset_scalar!($variant)>(
                typed_materialize_view_for_tests(buffers, &$view, op)?,
            ))
        }};
    }
    match view {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => materialize!(F32, view),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => materialize!(F64, view),
        #[cfg(feature = "dtype-i32")]
        TensorView::I32(view) => materialize!(I32, view),
        #[cfg(feature = "dtype-i64")]
        TensorView::I64(view) => materialize!(I64, view),
        #[cfg(feature = "dtype-bool")]
        TensorView::Bool(view) => materialize!(Bool, view),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => materialize!(C32, view),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => materialize!(C64, view),
    }
}

#[cfg(test)]
fn typed_materialize_view_for_tests<T, R>(
    buffers: &mut BufferPool,
    view: &TypedTensorView<'_, T, R>,
    op: &'static str,
) -> Result<TypedTensor<T, R>>
where
    T: Copy + Clone + PoolScalar + 'static,
    R: TensorRank,
{
    if view.backend_buffer().is_some() {
        return Err(cpu_backend_buffer_error(op));
    }
    let src: StridedView<'_, T, Identity> = StridedView::new(
        view.host_storage()?,
        view.shape(),
        view.strides(),
        view.offset(),
    )
    .map_err(|err| Error::backend_source(op, err))?;
    let mut out = PooledUninitOutput::<T>::new(buffers, view.shape())?;
    map_into(
        &mut out.as_uninit_view_mut()?,
        &src,
        |x| MaybeUninit::new(x),
        strided_kernel::Exec::serial(),
    )
    .map_err(|err| Error::backend_source(op, err))?;
    // SAFETY: the successful map replay writes every logical destination element.
    let out = unsafe { out.assume_init_as_recycled::<R>()? };
    let shape = R::shape_from_vec(view.shape().iter().copied().collect())
        .map_err(|err| Error::backend_source(op, err))?;
    let mut tensor = TypedTensor::from_vec_col_major(
        shape,
        out.into_vec_col_major()
            .map_err(|failure| failure.into_parts().1)?
            .1,
    )?;
    tensor.set_placement(view.placement().clone())?;
    Ok(tensor)
}

#[cfg(test)]
mod tests;
