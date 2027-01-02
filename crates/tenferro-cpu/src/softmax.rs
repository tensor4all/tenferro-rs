//! CPU `SoftmaxRow` forward and backward (VJP) adapter over any axis.
//!
//! # Supported variants
//!
//! - **Any axis**: views a compact column-major tensor as `[inner, axis_len, outer]`
//!   where `inner = prod(shape[..axis])`, `axis_len = shape[axis]`, and
//!   `outer = prod(shape[axis + 1..])`.
//!   - `inner == 1` (contiguous axis, e.g. axis 0): contiguous row schedule.
//!   - `inner > 1` (strided axis, e.g. trailing axis `rank - 1` or any middle axis):
//!     tiled column-block schedule with no transpose and no full-size staging copy.
//! - **`log` variant**: `log == false` computes softmax (`exp(x' - m') / sum'`),
//!   `log == true` computes log-softmax (`(x' - m') - ln(sum')`).
//! - **`masked` variant**: optional right-aligned broadcast `Bool` mask read through
//!   [`MaskRef`] (`Linear(stride)` or precomputed `Table`) without materializing the
//!   mask to `x`'s full shape. Masked-out entries (`false`) act as `-inf` in forward
//!   (output `0.0` / `-inf`, even for `NaN` or infinite `x`) and exact `0.0` in
//!   backward (selected directly so non-finite cotangents at masked positions never
//!   poison the row).
//! - **Non-contiguous inputs**: materialized once into the engine's [`BufferPool`]
//!   before running the kernel; compact inputs are read in place with zero copy.
//! - **Delegation to `strided-nn`**:
//!   - Forward: every `f64` form (short and long), every `f32` long-row form
//!     (`axis_len * size_of::<f32>() > SHORT_ROW_BYTES` when `inner == 1`, or
//!     `axis_len > LONG_ROW_CHUNK_ELEMS` when `inner > 1`), and `f32` short-row
//!     `log` and `masked` forms delegate to `strided_nn::row::softmax_row_forward`
//!     with uninitialized pooled scratch. Short-row unmasked `f32` `log == false`
//!     delegates to `strided_nn::softmax_axis_f32`.
//!   - Backward (VJP): every form (`f32` and `f64`, short and long, contiguous and
//!     tiled) delegates to `strided_nn::row::softmax_row_vjp` with uninitialized
//!     pooled scratch (`log == false`: `dx = y * (dy - sum_axis(y * dy))`;
//!     `log == true`: `dx = dy - exp(y) * sum_axis(dy)`, widening the exponential
//!     for the multiply and subtraction in `f32` and narrowing only the final gradient).
//!   - Long rows split across threads at fixed `ROW_CHUNK_BYTES` boundaries inside
//!     `strided_nn::row` and merge widened (`f64`) partials in ascending chunk order,
//!     so output bits are invariant across thread counts.
//!
//! All fan-out goes through the caller's [`Exec`] placement token (`strided_basic`), so
//! a serial engine stays on the calling thread and a pooled engine never touches Rayon's
//! global pool (#2206, #2273).

use std::mem::MaybeUninit;

use strided_basic::execution::parallel_map_reduce;
use strided_nn::row::{
    self, softmax_row_forward, softmax_row_scratch_len, SoftmaxEntry, SoftmaxRow,
};
use strided_nn::{softmax_axis_f32, softmax_axis_scratch_len, AxisShape};
use tenferro_tensor::{DType, Error, Tensor, TensorRead, TensorScalar};
use threadteam::Exec;

use crate::activation::fill_pooled;
use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::{materialize_tensor_read, PooledUninitOutput};

/// Contiguous short-row threshold in bytes (L1d per-core cache budget).
///
/// Used by `norm_row` and to keep short-row plain unmasked `f32` softmax on
/// `softmax_axis_f32`.
pub(crate) const SHORT_ROW_BYTES: usize = 32 * 1024;

/// Fixed chunk length (in elements) shared with `norm_row` and the short-row tiled
/// threshold for plain unmasked `f32` softmax.
pub(crate) const LONG_ROW_CHUNK_ELEMS: usize = 16_384;

/// Cache budget in bytes of one column block in the tiled (`inner > 1`) schedule (used by `norm_row`).
const TILED_BLOCK_BYTES: usize = 2 * 1024 * 1024;

/// Minimum column-block width in the tiled schedule (one 64-byte cache line of `f32`; used by `norm_row`).
pub(crate) const MIN_BLOCK: usize = 16;

/// Minimum bytes of a row slice per parallel tiled task (avoids over-splitting small `inner`; used by `norm_row`).
const PAR_BLOCK_BYTES: usize = 512;

/// Index map for the `inner` or `outer` dimension group of a broadcast mask.
#[derive(Clone, Debug)]
enum MaskMap {
    /// Every element in the group is addressed linearly (`idx * stride`; `0` = broadcast).
    Linear(usize),
    /// Mixed broadcast inside a multi-axis group; precomputed once per call.
    Table(Vec<usize>),
}

impl MaskMap {
    #[inline(always)]
    fn offset(&self, idx: usize) -> usize {
        match self {
            Self::Linear(stride) => idx * stride,
            Self::Table(table) => table[idx],
        }
    }

    fn as_row_map(&self) -> row::Map<'_> {
        match self {
            Self::Linear(stride) => row::Map::Linear(*stride),
            Self::Table(table) => row::Map::Table(table),
        }
    }
}

/// Zero-copy layout descriptor mapping `[inner, axis_len, outer]` coordinates to a
/// compact column-major `Bool` mask buffer.
struct MaskRef<'a> {
    data: &'a [bool],
    inner: MaskMap,
    axis_stride: usize,
    outer: MaskMap,
}

impl<'a> MaskRef<'a> {
    /// Build a right-aligned broadcast mask map for `x_shape` reduced along `axis`.
    fn build(x_shape: &[usize], axis: usize, mask_shape: &[usize], data: &'a [bool]) -> Self {
        let rank = x_shape.len();
        let m_rank = mask_shape.len();
        debug_assert!(m_rank <= rank);

        let mut aligned_strides = vec![0usize; rank];
        let mut stride = 1usize;
        let shift = rank - m_rank;
        for d in 0..m_rank {
            let ext = mask_shape[d];
            aligned_strides[shift + d] = if ext <= 1 { 0 } else { stride };
            stride = stride.saturating_mul(ext);
        }

        let inner = build_group_map(&x_shape[..axis], &aligned_strides[..axis]);
        let axis_stride = aligned_strides[axis];
        let outer = build_group_map(&x_shape[axis + 1..], &aligned_strides[axis + 1..]);

        Self {
            data,
            inner,
            axis_stride,
            outer,
        }
    }

    /// The same mask as `strided-nn` reads it: one byte per element, `0` = masked out.
    fn as_row_mask(&self) -> row::MaskRef<'_> {
        // SAFETY: `bool` has the size and alignment of `u8` and is always the initialized byte
        // `0` or `1`; the shared borrow and the length are those of `self.data`.
        let data = unsafe {
            core::slice::from_raw_parts(self.data.as_ptr().cast::<u8>(), self.data.len())
        };
        row::MaskRef {
            data,
            inner: self.inner.as_row_map(),
            axis_stride: self.axis_stride,
            outer: self.outer.as_row_map(),
        }
    }
}

/// Build a [`MaskMap`] for a contiguous group of logical dimensions with column-major order.
fn build_group_map(extents: &[usize], strides: &[usize]) -> MaskMap {
    if extents
        .iter()
        .zip(strides)
        .all(|(&ext, &st)| ext <= 1 || st == 0)
    {
        return MaskMap::Linear(0);
    }

    let mut prod = 1usize;
    let mut base: Option<usize> = None;
    let mut linear = true;
    for (&ext, &st) in extents.iter().zip(strides) {
        if ext <= 1 {
            continue;
        }
        match base {
            None => {
                if prod == 1 {
                    base = Some(st);
                } else {
                    linear = false;
                    break;
                }
            }
            Some(b) => {
                if st != b.saturating_mul(prod) {
                    linear = false;
                    break;
                }
            }
        }
        prod = prod.saturating_mul(ext);
    }
    if linear {
        return MaskMap::Linear(base.unwrap_or(0));
    }

    let total: usize = extents.iter().product();
    let mut table = Vec::with_capacity(total);
    for mut flat in 0..total {
        let mut off = 0usize;
        for (&ext, &st) in extents.iter().zip(strides) {
            let coord = flat % ext;
            flat /= ext;
            off += coord * st;
        }
        table.push(off);
    }
    MaskMap::Table(table)
}

/// Real float scalar adapter operations for `SoftmaxRow`.
trait SoftmaxFloat: Copy + Send + Sync + PoolScalar + TensorScalar + 'static {
    const ZERO: Self;
    const NEG_INF: Self;
    fn is_nan(self) -> bool;

    /// Forward of every form over rows of any length.
    fn forward(
        buffers: &mut BufferPool,
        shape: &[usize],
        axis_shape: AxisShape,
        input: &[Self],
        mask: Option<&MaskRef<'_>>,
        log: bool,
        exec: Exec<'_>,
    ) -> crate::Result<Tensor>;
}

/// Whether an `f32` forward call routes to `strided_nn::softmax_axis_f32` rather than
/// `strided_nn::row::softmax_row_forward`.
#[inline]
fn uses_f32_short_axis_forward(axis_shape: AxisShape, masked: bool, log: bool) -> bool {
    if log || masked {
        return false;
    }
    if axis_shape.inner == 1 {
        !is_long_contiguous_row::<f32>(axis_shape.axis_len)
    } else {
        axis_shape.axis_len <= LONG_ROW_CHUNK_ELEMS
    }
}

impl SoftmaxFloat for f32 {
    const ZERO: Self = 0.0;
    const NEG_INF: Self = f32::NEG_INFINITY;

    #[inline(always)]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }

    // Plain unmasked `f32` short-row forward stays on `softmax_axis_f32`; long rows and every
    // `log` / `masked` form run `strided_nn::row::softmax_row_forward` (which splits long rows
    // across threads at fixed 32 KiB chunks, uses runtime `pulp` SIMD dispatch, and widens row
    // sums to `f64`).
    fn forward(
        buffers: &mut BufferPool,
        shape: &[usize],
        axis_shape: AxisShape,
        input: &[Self],
        mask: Option<&MaskRef<'_>>,
        log: bool,
        exec: Exec<'_>,
    ) -> crate::Result<Tensor> {
        if uses_f32_short_axis_forward(axis_shape, mask.is_some(), log) {
            let scratch_len = softmax_axis_scratch_len::<f32>(axis_shape, exec.budget().get());
            let mut scratch = PooledScratch::<f32>::acquire_zeroed(buffers, scratch_len);
            return try_fill_pooled(scratch.pool, shape, |out| {
                softmax_axis_f32(axis_shape, input, out, &mut scratch.buf, exec)
                    .map_err(|err| Error::backend_source("softmax", err))
            });
        }
        softmax_row_forward_strided(buffers, shape, axis_shape, input, mask, log, exec)
    }
}

impl SoftmaxFloat for f64 {
    const ZERO: Self = 0.0;
    const NEG_INF: Self = f64::NEG_INFINITY;

    #[inline(always)]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }

    fn forward(
        buffers: &mut BufferPool,
        shape: &[usize],
        axis_shape: AxisShape,
        input: &[Self],
        mask: Option<&MaskRef<'_>>,
        log: bool,
        exec: Exec<'_>,
    ) -> crate::Result<Tensor> {
        softmax_row_forward_strided(buffers, shape, axis_shape, input, mask, log, exec)
    }
}

/// Delegate forward to `strided_nn::row::softmax_row_forward` with uninitialized pooled scratch
/// and exact masked entries in `NaN` rows.
fn softmax_row_forward_strided<T: SoftmaxFloat + row::RowFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis_shape: AxisShape,
    input: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let spec = SoftmaxRow { log };
    let row_mask = mask.map(MaskRef::as_row_mask);
    let scratch_len =
        softmax_row_scratch_len::<T>(spec, axis_shape, SoftmaxEntry::Forward, exec.budget().get());
    // INVARIANT: `softmax_row_forward` writes every scratch slot before reading it,
    // so uninitialized spare capacity from the buffer pool needs no zero-fill.
    let mut scratch = PooledScratch::<T>::acquire_with_capacity(buffers, scratch_len);
    let scratch_buf = &mut scratch.buf.spare_capacity_mut()[..scratch_len];
    try_fill_pooled(scratch.pool, shape, |out| {
        softmax_row_forward(spec, axis_shape, input, row_mask, out, scratch_buf, exec)
            .map_err(|err| Error::backend_source("softmax", err))?;
        if let Some(mask) = mask {
            // SAFETY: `softmax_row_forward` returned `Ok`, so it wrote every element of `out`.
            let out = unsafe { assume_init_slice_mut(out) };
            restore_masked_in_nan_rows(axis_shape, mask, log, out);
        }
        Ok(())
    })
}

/// Put the masked-out value (`0`, or `-inf` for `log`) back in the rows of `y` that are `NaN`.
///
/// `strided_nn::row` finalizes a row with one statistic, so a kept `NaN` or `+inf` also turns the
/// masked entries of its row into `NaN`; the contract here keeps those entries exact.
///
/// INVARIANT: a `NaN` statistic makes every entry of its row `NaN` and any other statistic makes
/// none, so entry `j = 0` tells the two apart. Without such a row this sequential pass reads
/// `inner * outer` entries, one per row, and not the tensor.
fn restore_masked_in_nan_rows<T: SoftmaxFloat>(
    shape: AxisShape,
    mask: &MaskRef<'_>,
    log: bool,
    y: &mut [T],
) {
    if y.is_empty() {
        return;
    }
    let masked_out = if log { T::NEG_INF } else { T::ZERO };
    let inner = shape.inner;
    for (o, slab) in y.chunks_exact_mut(inner * shape.axis_len).enumerate() {
        if !slab[..inner].iter().any(|&v| v.is_nan()) {
            continue;
        }
        let outer_off = mask.outer.offset(o);
        // `j = 0` goes last: until then its entries say which rows are `NaN`.
        for j in (0..shape.axis_len).rev() {
            let axis_off = j * mask.axis_stride + outer_off;
            for i in 0..inner {
                if slab[i].is_nan() && !mask.data[mask.inner.offset(i) + axis_off] {
                    slab[j * inner + i] = masked_out;
                }
            }
        }
    }
}

/// RAII guard returning a pooled scratch `Vec<T>` to `BufferPool` on drop.
pub(crate) struct PooledScratch<'a, T: PoolScalar> {
    pub(crate) pool: &'a mut BufferPool,
    pub(crate) buf: Vec<T>,
}

impl<'a, T: PoolScalar> PooledScratch<'a, T> {
    pub(crate) fn acquire_zeroed(pool: &'a mut BufferPool, len: usize) -> Self {
        let buf = if len == 0 {
            Vec::new()
        } else {
            pool.acquire_zeroed::<T>(len)
        };
        Self { pool, buf }
    }

    pub(crate) fn acquire_with_capacity(pool: &'a mut BufferPool, cap: usize) -> Self {
        let buf = pool.acquire_with_capacity::<T>(cap);
        debug_assert!(buf.is_empty() && buf.capacity() >= cap);
        Self { pool, buf }
    }
}

impl<T: PoolScalar> Drop for PooledScratch<'_, T> {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        if buf.capacity() > 0 {
            T::pool_release(self.pool, buf);
        }
    }
}

/// Fan out `0..tasks` through `exec`, inline on the calling thread for a serial token.
pub(crate) fn fan_out<F: Fn(usize) + Sync>(tasks: usize, exec: Exec<'_>, body: F) {
    if tasks <= 1 {
        if tasks == 1 {
            body(0);
        }
        return;
    }
    parallel_map_reduce(
        0..tasks,
        exec,
        &|range| {
            for task in range {
                body(task);
            }
        },
        &|(), ()| (),
    );
}

/// Loop body of one fan-out task, compiled once per SIMD level by [`fan_out_simd`].
///
/// `run` and every helper that holds a loop must be `#[inline(always)]`: a function left out of
/// line is compiled for the baseline target (SSE2 on `x86_64`), whatever level was dispatched.
pub(crate) trait TaskBody: Copy + Sync {
    fn run(self, task: usize);
}

struct AtTask<B>(B, usize);

impl<B: TaskBody> pulp::WithSimd for AtTask<B> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        self.0.run(self.1);
    }
}

/// [`fan_out`] with each task inside one runtime SIMD dispatch (AVX-512, AVX2, NEON or baseline).
///
/// The level changes the vector width only: the bodies use fixed lanes, source-order sums and no
/// fused multiply-add, so their own arithmetic has the same bits at every level.
pub(crate) fn fan_out_simd<B: TaskBody>(tasks: usize, exec: Exec<'_>, body: B) {
    fan_out(tasks, exec, |task| {
        pulp::Arch::new().dispatch(AtTask(body, task));
    });
}

/// Reinterpret an initialized `MaybeUninit<T>` span as `&mut [T]`.
///
/// # Safety
/// Every element of `slice` must have been initialized.
#[inline(always)]
pub(crate) unsafe fn assume_init_slice_mut<T>(slice: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: `MaybeUninit<T>` has the layout of `T` and the caller guarantees initialization.
    unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<T>(), slice.len()) }
}

/// Write an empty pooled tensor of `shape` and dtype `T`.
pub(crate) fn empty_tensor<T: PoolScalar + TensorScalar>(
    buffers: &BufferPool,
    shape: &[usize],
) -> crate::Result<Tensor> {
    fill_pooled::<T>(buffers, shape, |out| {
        debug_assert!(out.is_empty());
    })
}

/// Validate `axis` against `rank`.
pub(crate) fn validate_axis(op: &'static str, axis: usize, rank: usize) -> crate::Result<()> {
    if axis < rank {
        Ok(())
    } else {
        Err(Error::validation(
            op,
            tenferro_tensor::ValidationError::AxisOutOfBounds {
                axis: isize::try_from(axis).unwrap_or(isize::MAX),
                rank,
            },
        ))
    }
}

/// Validate an optional `Bool` mask for right-aligned broadcasting against `x_shape`.
fn validate_mask(op: &'static str, mask: &TensorRead<'_>, x_shape: &[usize]) -> crate::Result<()> {
    if mask.dtype() != DType::Bool {
        return Err(Error::dtype_mismatch(op, DType::Bool, mask.dtype()));
    }
    let m_shape = mask.shape();
    let broadcastable = m_shape.len() <= x_shape.len()
        && m_shape
            .iter()
            .rev()
            .zip(x_shape.iter().rev())
            .all(|(&m, &ext)| m == ext || m == 1);
    if broadcastable {
        Ok(())
    } else {
        Err(Error::shape_mismatch(
            op,
            x_shape.to_vec(),
            m_shape.to_vec(),
        ))
    }
}

/// Compute `[inner, axis_len, outer]` for `shape` reduced along `axis`.
pub(crate) fn split_axis_shape(shape: &[usize], axis: usize) -> AxisShape {
    AxisShape {
        inner: shape[..axis].iter().product(),
        axis_len: shape[axis],
        outer: shape[axis + 1..].iter().product(),
    }
}

/// Column block width for the tiled (`inner > 1`) schedule, at least `min_cols` wide.
fn tiled_block_width(inner: usize, axis_len: usize, size: usize, min_cols: usize) -> usize {
    let per_col = axis_len.saturating_mul(size).max(1);
    let by_cache = (TILED_BLOCK_BYTES / per_col) / MIN_BLOCK * MIN_BLOCK;
    by_cache.max(min_cols).min(inner)
}

/// Column block width narrowed for `budget` while respecting [`PAR_BLOCK_BYTES`].
fn tiled_block_for_budget(
    inner: usize,
    axis_len: usize,
    outer: usize,
    size: usize,
    budget: usize,
    min_cols: usize,
) -> usize {
    let cache = tiled_block_width(inner, axis_len, size, min_cols);
    if budget <= 1 {
        return cache;
    }
    let per_slab = budget.div_ceil(outer.max(1));
    let even = inner
        .div_ceil(per_slab)
        .div_ceil(MIN_BLOCK)
        .saturating_mul(MIN_BLOCK);
    let floor = (PAR_BLOCK_BYTES / size.max(1)).max(MIN_BLOCK);
    cache.min(even.max(floor)).min(inner)
}

/// Tiled task split descriptor.
#[derive(Clone, Copy)]
pub(crate) struct TiledSplit {
    pub(crate) block: usize,
    pub(crate) units: usize,
    pub(crate) per_task: usize,
    pub(crate) tasks: usize,
}

/// Split a tiled call into column blocks and tasks; `min_cols` is the narrowest cache block.
pub(crate) fn plan_tiled_split(
    shape: AxisShape,
    size: usize,
    width: usize,
    budget: usize,
    min_cols: usize,
) -> TiledSplit {
    let block = tiled_block_for_budget(
        shape.inner,
        shape.axis_len,
        shape.outer,
        size,
        budget,
        min_cols,
    );
    let blocks = shape.inner.div_ceil(block);
    let units = blocks.saturating_mul(shape.outer);
    let cap = width.min(units).max(1);
    let per_task = units.div_ceil(cap);
    let tasks = units.div_ceil(per_task);
    TiledSplit {
        block,
        units,
        per_task,
        tasks,
    }
}

/// Whether `shape` routes to the contiguous long-row path (`inner == 1` and row bytes > 32 KiB).
#[inline]
pub(crate) fn is_long_contiguous_row<T>(axis_len: usize) -> bool {
    axis_len.saturating_mul(size_of::<T>()) > SHORT_ROW_BYTES
}

// ---------------------------------------------------------------------------
// SoftmaxRow forward
// ---------------------------------------------------------------------------

/// Fused CPU `SoftmaxRow` forward over any `axis`, supporting `log` and optional `Bool` `mask`.
///
/// Returns `Ok(None)` for non-real dtypes (or disabled dtype features) so callers keep
/// the shared composite validation / fallback path.
pub(crate) fn softmax_row_read_with_pool(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    mask: Option<TensorRead<'_>>,
    axis: usize,
    log: bool,
    mut exec: Exec<'_>,
) -> crate::Result<Option<Tensor>> {
    let op = match (log, mask.is_some()) {
        (false, false) => "softmax",
        (true, false) => "log_softmax",
        (false, true) => "masked_softmax",
        (true, true) => "masked_log_softmax",
    };

    // Only real floats are handled by `SoftmaxRow`; other dtypes return `Ok(None)` so
    // the composite path produces the exact `UnsupportedDType` error.
    let dtype = input.dtype();
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {}
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {}
        _ => return Ok(None),
    }

    let shape = input.shape().to_vec();
    validate_axis(op, axis, shape.len())?;
    if let Some(ref m) = mask {
        validate_mask(op, m, &shape)?;
    }

    crate::count_softmax_row_kernel_entry();

    // Prepare compact mask slice once (never broadcast to `x`'s full shape).
    let materialized_mask;
    let mask_ref = if let Some(m) = mask {
        let m_shape = m.shape().to_vec();
        let data = if let Ok(slice) = m.as_slice::<bool>() {
            slice
        } else {
            materialized_mask = materialize_tensor_read(buffers, op, m, exec.reborrow())?;
            materialized_mask.as_slice::<bool>()?
        };
        Some(MaskRef::build(&shape, axis, &m_shape, data))
    } else {
        None
    };

    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {
            if let Ok(data) = input.as_slice::<f32>() {
                return softmax_row_forward_typed(
                    buffers,
                    &shape,
                    axis,
                    data,
                    mask_ref.as_ref(),
                    log,
                    exec,
                )
                .map(Some);
            }
            let tensor = materialize_tensor_read(buffers, op, input, exec.reborrow())?;
            softmax_row_forward_typed(
                buffers,
                &shape,
                axis,
                tensor.as_slice::<f32>()?,
                mask_ref.as_ref(),
                log,
                exec,
            )
            .map(Some)
        }
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {
            if let Ok(data) = input.as_slice::<f64>() {
                return softmax_row_forward_typed(
                    buffers,
                    &shape,
                    axis,
                    data,
                    mask_ref.as_ref(),
                    log,
                    exec,
                )
                .map(Some);
            }
            let tensor = materialize_tensor_read(buffers, op, input, exec.reborrow())?;
            softmax_row_forward_typed(
                buffers,
                &shape,
                axis,
                tensor.as_slice::<f64>()?,
                mask_ref.as_ref(),
                log,
                exec,
            )
            .map(Some)
        }
        _ => Ok(None),
    }
}

fn softmax_row_forward_typed<T: SoftmaxFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis: usize,
    x: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let axis_shape = split_axis_shape(shape, axis);
    if x.is_empty() || axis_shape.axis_len == 0 || axis_shape.inner == 0 || axis_shape.outer == 0 {
        return empty_tensor::<T>(buffers, shape);
    }

    T::forward(buffers, shape, axis_shape, x, mask, log, exec)
}

/// Like [`fill_pooled`], for a fallible full-overwrite kernel.
///
/// INVARIANT: `fill` initializes every element of `out` whenever it returns `Ok(())`.
fn try_fill_pooled<T: PoolScalar + TensorScalar>(
    buffers: &BufferPool,
    shape: &[usize],
    fill: impl FnOnce(&mut [MaybeUninit<T>]) -> crate::Result<()>,
) -> crate::Result<Tensor> {
    let mut out = PooledUninitOutput::<T>::new(buffers, shape.to_vec())?;
    fill(out.as_uninit_slice_mut())?;
    // SAFETY: `fill` returned `Ok(())`, so every element is initialized.
    unsafe { out.assume_init_recycled() }.map(Tensor::from_typed::<T>)
}

// ---------------------------------------------------------------------------
// SoftmaxRow backward (VJP)
// ---------------------------------------------------------------------------

/// Fused CPU `SoftmaxRow` backward (VJP) over any `axis`, supporting `log` and optional `mask`.
///
/// - `log == false`: `dx = y * (dy - sum_axis(y * dy))`
/// - `log == true`: `dx = dy - exp(y) * sum_axis(dy)`
///
/// When `mask` is present, the reduction sums unmasked entries only and masked entries
/// are written as exact `0.0` by selection.
pub(crate) fn softmax_row_vjp_read_with_pool(
    buffers: &mut BufferPool,
    output: TensorRead<'_>,
    cotangent: TensorRead<'_>,
    mask: Option<TensorRead<'_>>,
    axis: usize,
    log: bool,
    mut exec: Exec<'_>,
) -> crate::Result<Option<Tensor>> {
    let op = match (log, mask.is_some()) {
        (false, false) => "softmax_vjp",
        (true, false) => "log_softmax_vjp",
        (false, true) => "masked_softmax_vjp",
        (true, true) => "masked_log_softmax_vjp",
    };

    let dtype = output.dtype();
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {}
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {}
        _ => return Ok(None),
    }

    if cotangent.dtype() != dtype {
        return Err(Error::dtype_mismatch(op, dtype, cotangent.dtype()));
    }
    let shape = output.shape().to_vec();
    if cotangent.shape() != shape.as_slice() {
        return Err(Error::shape_mismatch(op, shape, cotangent.shape().to_vec()));
    }
    validate_axis(op, axis, shape.len())?;
    if let Some(ref m) = mask {
        validate_mask(op, m, &shape)?;
    }

    crate::count_softmax_row_kernel_entry();

    let materialized_mask;
    let mask_ref = if let Some(m) = mask {
        let m_shape = m.shape().to_vec();
        let data = if let Ok(slice) = m.as_slice::<bool>() {
            slice
        } else {
            materialized_mask = materialize_tensor_read(buffers, op, m, exec.reborrow())?;
            materialized_mask.as_slice::<bool>()?
        };
        Some(MaskRef::build(&shape, axis, &m_shape, data))
    } else {
        None
    };

    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {
            let y_owned;
            let y_slice = if let Ok(s) = output.as_slice::<f32>() {
                s
            } else {
                y_owned = materialize_tensor_read(buffers, op, output, exec.reborrow())?;
                y_owned.as_slice::<f32>()?
            };
            let dy_owned;
            let dy_slice = if let Ok(s) = cotangent.as_slice::<f32>() {
                s
            } else {
                dy_owned = materialize_tensor_read(buffers, op, cotangent, exec.reborrow())?;
                dy_owned.as_slice::<f32>()?
            };
            softmax_row_vjp_typed(
                buffers,
                &shape,
                axis,
                y_slice,
                dy_slice,
                mask_ref.as_ref(),
                log,
                exec,
            )
            .map(Some)
        }
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {
            let y_owned;
            let y_slice = if let Ok(s) = output.as_slice::<f64>() {
                s
            } else {
                y_owned = materialize_tensor_read(buffers, op, output, exec.reborrow())?;
                y_owned.as_slice::<f64>()?
            };
            let dy_owned;
            let dy_slice = if let Ok(s) = cotangent.as_slice::<f64>() {
                s
            } else {
                dy_owned = materialize_tensor_read(buffers, op, cotangent, exec.reborrow())?;
                dy_owned.as_slice::<f64>()?
            };
            softmax_row_vjp_typed(
                buffers,
                &shape,
                axis,
                y_slice,
                dy_slice,
                mask_ref.as_ref(),
                log,
                exec,
            )
            .map(Some)
        }
        _ => Ok(None),
    }
}

#[allow(clippy::too_many_arguments)]
fn softmax_row_vjp_typed<T: SoftmaxFloat + row::RowFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis: usize,
    y: &[T],
    dy: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let axis_shape = split_axis_shape(shape, axis);
    if y.is_empty() || axis_shape.axis_len == 0 || axis_shape.inner == 0 || axis_shape.outer == 0 {
        return empty_tensor::<T>(buffers, shape);
    }

    let spec = SoftmaxRow { log };
    let scratch_len =
        softmax_row_scratch_len::<T>(spec, axis_shape, SoftmaxEntry::Vjp, exec.budget().get());
    // INVARIANT: softmax_row_vjp initializes scratch before reading it and
    // fully writes dx on success, including masked positions.
    let mut scratch = PooledScratch::<T>::acquire_with_capacity(buffers, scratch_len);
    let scratch_buf = &mut scratch.buf.spare_capacity_mut()[..scratch_len];
    let mask = mask.map(MaskRef::as_row_mask);
    try_fill_pooled(scratch.pool, shape, |dx| {
        row::softmax_row_vjp(spec, axis_shape, y, mask, dy, dx, scratch_buf, exec)
            .map_err(|err| Error::backend_source("softmax_row_vjp", err))
    })
}

#[cfg(test)]
mod tests;
