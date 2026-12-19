//! Pool helpers shared by the CPU engine's operations.

use num_complex::{Complex32, Complex64};
use tenferro_tensor::{DType, ElementwiseReadOp};
use threadteam::Exec;

use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::{Tensor, TensorRead, TensorWrite, TypedTensor};

use super::{copy_tensor_read_into, elementwise};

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
        _ => {
            return Err(crate::Error::unsupported(
                "CpuEngine::elementwise_read_into",
                format!("CPU backend does not implement {op:?}"),
            ))
        }
    };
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
