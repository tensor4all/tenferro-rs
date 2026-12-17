//! Host-tensor helpers shared with the lower numerical libraries.
//!
//! tenferro owns tensor semantics, placement and resource lifetime; cpueinsum,
//! tcontract and tlinalg own numerical execution, lane selection and
//! scheduling. The two helpers here are the host-side steps a provider call
//! needs around its numerical work: materializing a strided read and reshaping a
//! compact tensor. Both take the operation's one [`cpueinsum::Exec`] bundle (the
//! provider token, see [`crate::CpuEngine::exec`]) so any copy they make runs on
//! the placement that operation was granted, never on an ambient pool.

use cpueinsum::Exec;
use tenferro_tensor::{Tensor, TensorRead};

use crate::buffer_pool::BufferPool;

/// Materialize a borrowed tensor view for one scoped operation and reclaim
/// its temporary host buffer before returning.
///
/// Owned tensor inputs are borrowed directly. View inputs are materialized
/// from `buffers`, passed to `operation`, and returned to the same pool on
/// both success and ordinary error. `op` names the operation in errors.
///
/// # Cost
///
/// An owned tensor costs nothing beyond the call. A view always pays one
/// pooled host buffer of the view's element count and one strided copy into
/// it, run on `exec`; that buffer goes back to `buffers` afterwards, so a
/// steady loop reuses it instead of allocating. A provider that accepts
/// strided reads directly should take the view and skip this helper.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::{with_materialized_tensor_read, BufferPool, CpuEngine};
/// use tenferro_tensor::{Tensor, TensorRead};
///
/// let mut engine = CpuEngine::serial();
/// let mut pool = BufferPool::new();
/// let tensor = Tensor::from_vec_col_major([2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
/// let mut exec = engine.exec()?;
/// let sum = with_materialized_tensor_read(
///     &mut exec,
///     &mut pool,
///     "example_sum",
///     TensorRead::from_tensor(&tensor),
///     |compact, _pool, _exec| Ok(compact.as_slice::<f64>()?.iter().sum::<f64>()),
/// )?;
/// assert_eq!(sum, 10.0);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`tenferro_tensor::Error::RuntimeState`] when the view is not
/// accessible from CPU host memory, propagates typed view-materialization
/// errors, and otherwise returns the error produced by `operation`.
pub fn with_materialized_tensor_read<R>(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    op: &'static str,
    input: TensorRead<'_>,
    operation: impl FnOnce(&Tensor, &mut BufferPool, &mut Exec<'_>) -> tenferro_tensor::Result<R>,
) -> tenferro_tensor::Result<R> {
    match input {
        TensorRead::Tensor(tensor) => operation(tensor, buffers, exec),
        TensorRead::View(view) => {
            let materialized =
                crate::materialize_tensor_read(buffers, op, TensorRead::View(view), exec.token())?;
            let result = operation(&materialized, buffers, exec);
            crate::backend::reclaim_tensor(buffers, materialized);
            result
        }
    }
}

/// Reshape a compact tensor on the placement of `exec`.
///
/// Small inputs and a serial `exec` keep the serial host copy. A large input
/// under a parallel `exec` materializes through the same pooled strided copy the
/// session's `reshape_read` uses, sharing `structural::reshape_uses_pool` and
/// its gate rather than a second copy of either. The pooled branch takes a
/// buffer from the caller's pool.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::{reshape_tensor, BufferPool, CpuEngine};
/// use tenferro_tensor::Tensor;
///
/// let mut engine = CpuEngine::serial();
/// let mut pool = BufferPool::new();
/// let tensor = Tensor::from_vec_col_major([2, 2], vec![1.0_f64, 2.0, 3.0, 4.0])?;
/// let mut exec = engine.exec()?;
/// let reshaped = reshape_tensor(&mut exec, &mut pool, &tensor, &[4])?;
/// assert_eq!(reshaped.shape(), &[4]);
/// assert_eq!(reshaped.as_slice::<f64>()?.len(), 4);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
///
/// # Errors
///
/// Returns [`tenferro_tensor::Error::Validation`] when the input and output
/// shapes have different element counts or the requested layout is invalid.
pub fn reshape_tensor(
    exec: &mut Exec<'_>,
    buffers: &mut BufferPool,
    input: &Tensor,
    shape: &[usize],
) -> tenferro_tensor::Result<Tensor> {
    if crate::structural::reshape_uses_pool(input, &exec.token())? {
        return crate::structural::reshape_read_with_pool(
            buffers,
            TensorRead::from_tensor(input),
            shape,
            exec.token(),
        );
    }
    crate::structural::reshape(input, shape)
}
