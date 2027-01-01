//! Fused real-float activations: one SIMD pass per element.
//!
//! `elem-simd-math` evaluates `sigmoid`, `silu`, `softplus`, `gelu` and
//! `gelu_tanh` in one vector pass each, the way PyTorch's CPU `Vectorized`
//! activations do, so no intermediate is materialized. This module owns only
//! the tensor boundary: dtype dispatch, the pooled output and the parallel
//! split from [`crate::parallel`]; the arithmetic lives in the math crate.
//!
//! The module is private: it is the CPU
//! [`tenferro_tensor::TensorAnalytic::activation_read`], the one implementation
//! of the five activation ops that the direct API, the eager session and traced
//! programs all reach.

use std::cell::Cell;
use std::mem::MaybeUninit;

use tenferro_cpu_basic::PooledUninitOutput;
use tenferro_tensor::{ActivationOp, DType, Tensor, TensorRead, TensorScalar};

use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::materialize_tensor_read;
use crate::parallel::run_chunks;
use threadteam::Exec;

thread_local! {
    /// Activation kernel entries on this thread (test and benchmark instrumentation).
    static ACTIVATION_KERNEL_ENTRIES: Cell<u64> = const { Cell::new(0) };
}

/// Record one entry of the CPU activation kernel on the calling thread.
pub(crate) fn count_activation_kernel_entry() {
    ACTIVATION_KERNEL_ENTRIES.with(|count| count.set(count.get() + 1));
}

/// Activation kernel entries recorded on this thread so far.
pub(crate) fn activation_kernel_entry_count() -> u64 {
    ACTIVATION_KERNEL_ENTRIES.with(Cell::get)
}

/// Elements per unit of work handed to one worker; a multiple of every SIMD
/// width, so no task ends on a partial vector except the last.
const CHUNK: usize = 2048;

/// Allocate a pooled, compact output of `shape`, let `fill` write every
/// element, and hand it back as a recycled tensor.
///
/// INVARIANT: `fill` must initialize every element of the slice it receives.
pub(crate) fn fill_pooled<T: PoolScalar + TensorScalar>(
    buffers: &BufferPool,
    shape: &[usize],
    mut exec: Exec<'_>,
    fill: impl FnOnce(&mut [MaybeUninit<T>], Exec<'_>),
) -> crate::Result<Tensor> {
    let mut out = PooledUninitOutput::<T>::new(buffers, shape.to_vec())?;
    out.touch_fresh_pages(&mut exec);
    fill(out.as_uninit_slice_mut(), exec);
    // SAFETY: `fill` initializes every element (the invariant above).
    unsafe { out.assume_init_recycled() }.map(Tensor::from_typed::<T>)
}

/// One slice kernel of `elem-simd-math` for a scalar type.
type Kernel<T> = fn(&[T], &mut [MaybeUninit<T>]) -> Result<(), elem_simd_math::LengthMismatch>;

/// The fused kernel for `op` over the `f32` family.
fn kernel_f32(op: ActivationOp) -> Kernel<f32> {
    use elem_simd_math::f32 as k;
    match op {
        ActivationOp::Sigmoid => k::sigmoid,
        ActivationOp::Silu => k::silu,
        ActivationOp::Softplus => k::softplus,
        ActivationOp::Gelu => k::gelu,
        ActivationOp::GeluTanh => k::gelu_tanh,
    }
}

/// The fused kernel for `op` over the `f64` family.
fn kernel_f64(op: ActivationOp) -> Kernel<f64> {
    use elem_simd_math::f64 as k;
    match op {
        ActivationOp::Sigmoid => k::sigmoid,
        ActivationOp::Silu => k::silu,
        ActivationOp::Softplus => k::softplus,
        ActivationOp::Gelu => k::gelu,
        ActivationOp::GeluTanh => k::gelu_tanh,
    }
}

/// Apply `kernel` over equal-length slices, split over `exec` into tasks of
/// whole chunks; small inputs stay on fewer workers and a serial token stays on
/// the calling thread.
fn apply_parallel<T: Copy + Send + Sync>(
    kernel: Kernel<T>,
    src: &[T],
    dst: &mut [MaybeUninit<T>],
    exec: Exec<'_>,
) {
    let n = src.len();
    run_chunks(
        dst,
        src,
        CHUNK.min(n.max(1)),
        |out, input| {
            // The chunks are built from one length, so the kernel's length check
            // cannot fail.
            kernel(input, out).expect("equal-length chunks");
        },
        exec,
    );
}

/// Evaluate `op` on a contiguous slice into a fresh pooled tensor.
fn fused_slice<T: Copy + Send + Sync + PoolScalar + TensorScalar>(
    buffers: &BufferPool,
    kernel: Kernel<T>,
    shape: &[usize],
    data: &[T],
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    // INVARIANT: `apply_parallel` covers every element of the destination
    // exactly once; each kernel writes every slot on success.
    fill_pooled(buffers, shape, exec, |out, exec| {
        apply_parallel(kernel, data, out, exec)
    })
}

/// The CPU activation kernel: one `elem-simd-math` pass per element.
///
/// A strided or offset input is materialized once, into the pool, before the
/// single pass.
///
/// # Errors
///
/// Returns [`tenferro_tensor::Error::UnsupportedDType`] for a dtype other than
/// `F32`/`F64` (or one whose kernel feature is off), and the pool's or
/// materialization's errors.
pub(crate) fn activation_read_with_pool(
    buffers: &mut BufferPool,
    op: ActivationOp,
    input: TensorRead<'_>,
    mut exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let shape = input.shape().to_vec();
    match input.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {
            if let Ok(data) = input.as_slice::<f32>() {
                return fused_slice(buffers, kernel_f32(op), &shape, data, exec);
            }
            let tensor = materialize_tensor_read(buffers, op.label(), input, exec.reborrow())?;
            fused_slice(
                buffers,
                kernel_f32(op),
                &shape,
                tensor.as_slice::<f32>()?,
                exec,
            )
        }
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {
            if let Ok(data) = input.as_slice::<f64>() {
                return fused_slice(buffers, kernel_f64(op), &shape, data, exec);
            }
            let tensor = materialize_tensor_read(buffers, op.label(), input, exec.reborrow())?;
            fused_slice(
                buffers,
                kernel_f64(op),
                &shape,
                tensor.as_slice::<f64>()?,
                exec,
            )
        }
        other => Err(tenferro_tensor::Error::unsupported_dtype(
            op.label(),
            other,
            format!("{} is defined for real F32/F64 tensors", op.label()),
        )),
    }
}

#[cfg(test)]
mod tests;
