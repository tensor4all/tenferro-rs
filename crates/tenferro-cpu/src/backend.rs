//! Pool helpers shared by the CPU engine's operations.

use std::mem::MaybeUninit;

use num_complex::{Complex32, Complex64};
use tenferro_tensor::{DType, ElementwiseReadOp, TensorViewMut, TypedTensorViewMut};
use threadteam::Exec;

use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::{Tensor, TensorRead, TensorWrite, TypedTensor};

use super::{activation, analytic, copy_tensor_read_into, elementwise};

pub(crate) fn elementwise_read_into_fallback_with_pool(
    buffers: &mut BufferPool,
    op: ElementwiseReadOp,
    inputs: &[TensorRead<'_>],
    out: TensorWrite<'_>,
    mut exec: Exec<'_>,
) -> crate::Result<()> {
    let result = match op {
        ElementwiseReadOp::Add => elementwise::add_read_with_pool(
            buffers,
            inputs[0].clone(),
            inputs[1].clone(),
            exec.reborrow(),
        )?,
        ElementwiseReadOp::Subtract => elementwise::sub_read_with_pool(
            buffers,
            inputs[0].clone(),
            inputs[1].clone(),
            exec.reborrow(),
        )?,
        ElementwiseReadOp::Multiply => elementwise::mul_read_with_pool(
            buffers,
            inputs[0].clone(),
            inputs[1].clone(),
            exec.reborrow(),
        )?,
        ElementwiseReadOp::Negate => {
            elementwise::neg_read_with_pool(buffers, inputs[0].clone(), exec.reborrow())?
        }
        ElementwiseReadOp::Conj => {
            elementwise::conj_read_with_pool(buffers, inputs[0].clone(), exec.reborrow())?
        }
        ElementwiseReadOp::Divide => elementwise::div_read_with_pool(
            buffers,
            inputs[0].clone(),
            inputs[1].clone(),
            exec.reborrow(),
        )?,
        ElementwiseReadOp::Sign => {
            elementwise::sign_read_with_pool(buffers, inputs[0].clone(), exec.reborrow())?
        }
        // These own their destination: they write it directly where the result is bit-identical
        // to the allocating form, and stage through the pool otherwise.
        ElementwiseReadOp::Exp => {
            return analytic::exp_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Log => {
            return analytic::log_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Expm1 => {
            return analytic::expm1_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Log1p => {
            return analytic::log1p_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Erf => {
            return analytic::erf_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Erfc => {
            return analytic::erfc_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Sin => {
            return analytic::sin_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Cos => {
            return analytic::cos_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Tanh => {
            return analytic::tanh_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Sqrt => {
            return analytic::sqrt_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Rsqrt => {
            return analytic::rsqrt_read_into_with_pool(buffers, inputs[0].clone(), out, exec)
        }
        ElementwiseReadOp::Activation(op) => {
            return activation::activation_read_into_with_pool(
                buffers,
                op,
                inputs[0].clone(),
                out,
                exec,
            )
        }
        _ => {
            return Err(crate::Error::unsupported(
                "CpuEngine::elementwise_read_into",
                format!("CPU backend does not implement {op:?}"),
            ))
        }
    };
    copy_staged_into(buffers, result, out, exec)
}

/// Copy a pooled result into the caller's destination and return its buffer to the pool.
pub(crate) fn copy_staged_into(
    buffers: &mut BufferPool,
    result: Tensor,
    out: TensorWrite<'_>,
    exec: Exec<'_>,
) -> crate::Result<()> {
    let copied = copy_tensor_read_into(
        "CpuEngine::elementwise_read_into",
        TensorRead::from_tensor(&result),
        out,
        exec,
    );
    // The staged result is scratch: return it to the pool for the next op.
    reclaim_tensor(buffers, result);
    copied
}

/// The typed mutable view behind an erased write target.
pub(crate) trait TypedDestination: PoolScalar + tenferro_tensor::TensorScalar {
    /// Refuses a target of another dtype with a dtype mismatch.
    fn typed_destination<'a>(
        op: &'static str,
        out: TensorWrite<'a>,
    ) -> crate::Result<TypedTensorViewMut<'a, Self>>;
}

macro_rules! impl_typed_destination {
    ($($ty:ty => $variant:ident;)*) => {$(
        impl TypedDestination for $ty {
            fn typed_destination<'a>(
                op: &'static str,
                out: TensorWrite<'a>,
            ) -> crate::Result<TypedTensorViewMut<'a, Self>> {
                let actual = out.dtype();
                let view = match out {
                    TensorWrite::View(TensorViewMut::$variant(view)) => Some(view),
                    TensorWrite::View(_) => None,
                    TensorWrite::Tensor(tensor) => {
                        tensor.as_typed_mut::<$ty>().map(|typed| typed.as_view_mut())
                    }
                };
                view.ok_or_else(|| {
                    let expected = <$ty as tenferro_tensor::TensorScalar>::dtype();
                    crate::Error::dtype_mismatch(op, expected, actual)
                })
            }
        }
    )*};
}

impl_typed_destination! {
    f32 => F32;
    f64 => F64;
    Complex32 => C32;
    Complex64 => C64;
}

/// Reborrow an initialized full-overwrite destination as kernel output slots.
///
/// # Safety
///
/// The caller must only store initialized values through the returned slice: the elements stay
/// owned by the destination, which assumes they are initialized.
pub(crate) unsafe fn as_overwrite_slots<T: Copy>(data: &mut [T]) -> &mut [MaybeUninit<T>] {
    let len = data.len();
    // SAFETY: `MaybeUninit<T>` has the layout of `T`, and the unique borrow moves into the
    // result. The caller upholds that no uninitialized value is stored.
    unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<MaybeUninit<T>>(), len) }
}

pub(crate) fn reclaim_tensor(buffers: &mut BufferPool, tensor: Tensor) {
    match tensor.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => reclaim_tensor_typed::<f32>(buffers, tensor),
        #[cfg(feature = "dtype-f64")]
        DType::F64 => reclaim_tensor_typed::<f64>(buffers, tensor),
        #[cfg(feature = "dtype-i32")]
        DType::I32 => reclaim_tensor_typed::<i32>(buffers, tensor),
        #[cfg(feature = "dtype-i64")]
        DType::I64 => reclaim_tensor_typed::<i64>(buffers, tensor),
        #[cfg(feature = "dtype-bool")]
        DType::Bool => reclaim_tensor_typed::<bool>(buffers, tensor),
        #[cfg(feature = "dtype-c32")]
        DType::C32 => reclaim_tensor_typed::<Complex32>(buffers, tensor),
        #[cfg(feature = "dtype-c64")]
        DType::C64 => reclaim_tensor_typed::<Complex64>(buffers, tensor),
        // An external payload, or a dtype compiled out of this build, is dropped instead of pooled.
        #[allow(unreachable_patterns)]
        _ => {}
    }
}

/// Hand the typed tensor back to the pool when the tag table reached the matching tag.
fn reclaim_tensor_typed<T: tenferro_cpu_basic::PoolScalar>(
    buffers: &mut BufferPool,
    tensor: Tensor,
) {
    if let Ok(typed) = tensor.into_typed::<T>() {
        reclaim_typed(buffers, typed);
    }
}

pub(crate) fn reclaim_typed<T: PoolScalar>(pool: &mut BufferPool, typed: TypedTensor<T>) {
    let view = typed.as_view();
    // `into_parts` may copy a compact subrange. Reclaim only whole roots;
    // dropping anything else lets its original owner return or release it.
    match (view.host_storage(), view.as_slice()) {
        (Ok(root), Ok(logical)) if view.offset() == 0 && logical.len() == root.len() => {}
        _ => return,
    }
    if let Ok((tenferro_tensor::StorageBuffer::Host(buffer), _layout, _placement)) =
        typed.into_parts()
    {
        pool.reclaim_buffer(buffer);
    }
}

#[cfg(test)]
mod tests;
