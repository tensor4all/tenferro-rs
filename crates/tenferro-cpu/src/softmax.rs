//! Fused CPU `SoftmaxRow` forward and backward (VJP) kernels over any axis.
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
//! - **Backward (VJP)**:
//!   - `log == false`: `dx = y * (dy - sum_axis(y * dy))`
//!   - `log == true`: `dx = dy - exp(y) * sum_axis(dy)` (recomputing `exp(y)` via
//!     `elem-simd-math` in cache-sized chunks; no extra forward residuals).
//!
//! # Long-row policy
//!
//! The short-row vs. long-row route depends only on shape, dtype, and fixed cache
//! constants — never on thread count — so reduction order and output bits are
//! invariant across thread counts:
//!
//! - **Contiguous schedule (`inner == 1`)**:
//!   - Threshold: [`SHORT_ROW_BYTES`] (`32 KiB`, L1d per-core budget, matching
//!     `strided-nn`'s `GROUP_BYTES`).
//!   - **Short rows** (`axis_len * size_of::<T>() <= SHORT_ROW_BYTES`): whole rows are
//!     packed into cache-sized groups (`<= 32 KiB`) so R1 (max), E1+R2 (shift/exp/sum),
//!     and E2 (scale or subtract `log(sum)`) stay L1d-resident (one DRAM read of `x`,
//!     one DRAM write of `y`). `f64` delegates every form to `strided-nn`'s
//!     `row::softmax_row_forward` with pooled scratch; `f32` delegates only the unmasked
//!     `log == false` form, to `softmax_axis_f32`.
//!   - **Long rows** (`axis_len * size_of::<T>() > SHORT_ROW_BYTES`): a single row
//!     exceeds L1d, allocating `O(axis_len)` per-task scratch would stage full rows,
//!     and small `outer` (e.g. one long row) would starve worker threads. Long rows
//!     route to a chunked multi-pass kernel using fixed [`LONG_ROW_CHUNK_ELEMS`]
//!     (`16_384` elements: 64 KiB `f32` / 128 KiB `f64`, L2-resident per task).
//!     Chunks run in parallel across `(row, chunk)` within `exec` and combine partials
//!     in ascending chunk order, bounding scratch to `O(tasks * LONG_ROW_CHUNK_ELEMS)`
//!     and keeping results bitwise invariant across thread counts.
//! - **Tiled schedule (`inner > 1`)**:
//!   - Threshold: [`TILED_BLOCK_BYTES`] (`2 MiB` column-block budget, never cut below
//!     [`SOFTMAX_ROW_BYTES`] = `8 KiB` of a row except to give each thread a block of at least
//!     [`PAR_BLOCK_BYTES`] = 512 bytes) and [`LONG_ROW_CHUNK_ELEMS`] along `axis_len`.
//!   - Short/medium rows (`axis_len <= LONG_ROW_CHUNK_ELEMS`): the same `strided-nn`
//!     entries with pooled scratch; `f32` `log` and `masked` run the pooled tiled kernel
//!     with bounded block-sized scratch per task.
//!   - Long tiled rows (`axis_len > LONG_ROW_CHUNK_ELEMS`): even a narrow column
//!     block exceeds cache; the tiled kernel keeps bounded block-sized scratch per task
//!     and walks `axis_len` in ascending strips (multi-pass over memory, zero transpose,
//!     bitwise thread-count invariant).
//!
//! All fan-out goes through the caller's [`Exec`] placement token (`strided_basic`), so
//! a serial engine stays on the calling thread and a pooled engine never touches Rayon's
//! global pool (#2206, #2273).

use std::mem::MaybeUninit;

use strided_basic::execution::{parallel_map_reduce, tree_width, KernelClass, SendPtr};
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
/// Rows with `axis_len * size_of::<T>() <= SHORT_ROW_BYTES` run the L1-resident
/// grouped path; longer rows route to the chunked long-row path.
pub(crate) const SHORT_ROW_BYTES: usize = 32 * 1024;

/// Fixed chunk length (in elements) for the long-row path (64 KiB `f32` / 128 KiB `f64`).
///
/// Independent of thread count so chunk boundaries and ascending partial merges are
/// bitwise invariant across worker counts.
pub(crate) const LONG_ROW_CHUNK_ELEMS: usize = 16_384;

/// Cache budget in bytes of one column block in the tiled (`inner > 1`) schedule.
const TILED_BLOCK_BYTES: usize = 2 * 1024 * 1024;

/// Minimum column-block width in the tiled schedule (one 64-byte cache line of `f32`).
pub(crate) const MIN_BLOCK: usize = 16;

/// Narrowest row slice, in bytes, that the softmax column blocks are cut to for cache reasons.
///
/// The passes stream rows that lie `inner` elements apart. Below this width the shorter runs cost
/// more (hardware prefetch, and set conflicts when the stride is a power of two) than the reuse of
/// a [`TILED_BLOCK_BYTES`] block gains; above it the per-column scratch rows leave L1.
const SOFTMAX_ROW_BYTES: usize = 8 * 1024;

/// Minimum bytes of a row slice per parallel tiled task (avoids over-splitting small `inner`).
const PAR_BLOCK_BYTES: usize = 512;

/// Minimum contiguous VJP elements per parallel task (avoids dispatch overhead on tiny tensors).
const VJP_TASK_ELEMS: usize = 16_384;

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

/// Real float scalar operations for `SoftmaxRow`.
trait SoftmaxFloat: Copy + Send + Sync + PoolScalar + TensorScalar + Into<f64> + 'static {
    fn from_f64(value: f64) -> Self;
    const ZERO: Self;
    const NEG_INF: Self;

    /// Branchless IEEE max (auto-vectorizable). Any participating `NaN` still propagates
    /// through `x[k] - safe_max = NaN -> exp(NaN) = NaN -> sum = NaN` across the whole row.
    ///
    /// `self` is an accumulator seeded with `-inf`, so it is never `NaN` and one ordered compare
    /// (a single `maxps`/`maxpd`) skips a `NaN` in `other` exactly like `max`.
    fn fast_max(self, other: Self) -> Self;
    fn clamp_max(self) -> Self;
    fn clamp_sum(self) -> Self;
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn div(self, other: Self) -> Self;
    fn ln(self) -> Self;
    fn exp_slice(src: &[Self], dst: &mut [MaybeUninit<Self>]);
    /// Forward of every form over rows that are not long (module docs, "Long-row policy").
    fn short_row_forward(
        buffers: &mut BufferPool,
        shape: &[usize],
        axis_shape: AxisShape,
        input: &[Self],
        mask: Option<&MaskRef<'_>>,
        log: bool,
        exec: Exec<'_>,
    ) -> crate::Result<Tensor>;
}

impl SoftmaxFloat for f32 {
    fn from_f64(value: f64) -> Self {
        value as Self
    }

    const ZERO: Self = 0.0;
    const NEG_INF: Self = f32::NEG_INFINITY;

    #[inline(always)]
    fn fast_max(self, other: Self) -> Self {
        if other > self {
            other
        } else {
            self
        }
    }

    #[inline(always)]
    fn clamp_max(self) -> Self {
        if self.is_nan() {
            self
        } else if self < f32::MIN {
            f32::MIN
        } else {
            self
        }
    }

    #[inline(always)]
    fn clamp_sum(self) -> Self {
        if self.is_nan() {
            self
        } else if self < f32::MIN_POSITIVE {
            f32::MIN_POSITIVE
        } else {
            self
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self + other
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self - other
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self * other
    }

    #[inline(always)]
    fn div(self, other: Self) -> Self {
        self / other
    }

    #[inline(always)]
    fn ln(self) -> Self {
        f32::ln(self)
    }

    #[inline]
    fn exp_slice(src: &[Self], dst: &mut [MaybeUninit<Self>]) {
        if elem_simd_math::f32::exp(src, dst).is_err() {
            for (slot, &v) in dst.iter_mut().zip(src) {
                slot.write(v.exp());
            }
        }
    }

    // Not the row API: this `f32` plain forward stays on `softmax_axis_f32`. In `strided-nn`
    // 0.19.5+ `ROW_DISPATCH` was removed and `softmax_row_forward`/`softmax_row_vjp` run runtime
    // `pulp` SIMD dispatch unconditionally for both `f32` and `f64` (`dispatch = true`).
    fn short_row_forward(
        buffers: &mut BufferPool,
        shape: &[usize],
        axis_shape: AxisShape,
        input: &[Self],
        mask: Option<&MaskRef<'_>>,
        log: bool,
        exec: Exec<'_>,
    ) -> crate::Result<Tensor> {
        if log || mask.is_some() {
            return if axis_shape.inner == 1 {
                softmax_forward_contiguous_short(buffers, shape, axis_shape, input, mask, log, exec)
            } else {
                softmax_forward_tiled(buffers, shape, axis_shape, input, mask, log, exec)
            };
        }
        let scratch_len = softmax_axis_scratch_len::<f32>(axis_shape, exec.budget().get());
        let mut scratch = PooledScratch::<f32>::acquire_zeroed(buffers, scratch_len);
        try_fill_pooled(scratch.pool, shape, |out| {
            softmax_axis_f32(axis_shape, input, out, &mut scratch.buf, exec)
                .map_err(|err| Error::backend_source("softmax", err))
        })
    }
}

impl SoftmaxFloat for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }

    const ZERO: Self = 0.0;
    const NEG_INF: Self = f64::NEG_INFINITY;

    #[inline(always)]
    fn fast_max(self, other: Self) -> Self {
        if other > self {
            other
        } else {
            self
        }
    }

    #[inline(always)]
    fn clamp_max(self) -> Self {
        if self.is_nan() {
            self
        } else if self < f64::MIN {
            f64::MIN
        } else {
            self
        }
    }

    #[inline(always)]
    fn clamp_sum(self) -> Self {
        if self.is_nan() {
            self
        } else if self < f64::MIN_POSITIVE {
            f64::MIN_POSITIVE
        } else {
            self
        }
    }

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self + other
    }

    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self - other
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self * other
    }

    #[inline(always)]
    fn div(self, other: Self) -> Self {
        self / other
    }

    #[inline(always)]
    fn ln(self) -> Self {
        f64::ln(self)
    }

    #[inline]
    fn exp_slice(src: &[Self], dst: &mut [MaybeUninit<Self>]) {
        if elem_simd_math::f64::exp(src, dst).is_err() {
            for (slot, &v) in dst.iter_mut().zip(src) {
                slot.write(v.exp());
            }
        }
    }

    fn short_row_forward(
        buffers: &mut BufferPool,
        shape: &[usize],
        axis_shape: AxisShape,
        input: &[Self],
        mask: Option<&MaskRef<'_>>,
        log: bool,
        exec: Exec<'_>,
    ) -> crate::Result<Tensor> {
        let spec = SoftmaxRow { log };
        let row_mask = mask.map(MaskRef::as_row_mask);
        let scratch_len = softmax_row_scratch_len::<f64>(
            spec,
            axis_shape,
            SoftmaxEntry::Forward,
            exec.budget().get(),
        );
        // INVARIANT: `softmax_row_forward` writes every scratch slot before reading it,
        // so uninitialized spare capacity from the buffer pool needs no zero-fill.
        let mut scratch = PooledScratch::<f64>::acquire_with_capacity(buffers, scratch_len);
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
}

/// Put the masked-out value (`0`, or `-inf` for `log`) back in the rows of `y` that are `NaN`.
///
/// `strided_nn::row` finalizes a row with one statistic, so a kept `NaN` or `+inf` also turns the
/// masked entries of its row into `NaN`; the contract here keeps those entries exact.
///
/// INVARIANT: a `NaN` statistic makes every entry of its row `NaN` and any other statistic makes
/// none, so entry `j = 0` tells the two apart. Without such a row this sequential pass reads
/// `inner * outer` entries, one per row, and not the tensor.
fn restore_masked_in_nan_rows(shape: AxisShape, mask: &MaskRef<'_>, log: bool, y: &mut [f64]) {
    if y.is_empty() {
        return;
    }
    let masked_out = if log { f64::NEG_INFINITY } else { 0.0 };
    let inner = shape.inner;
    for (o, slab) in y.chunks_exact_mut(inner * shape.axis_len).enumerate() {
        if !slab[..inner].iter().any(|v| v.is_nan()) {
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

// ---------------------------------------------------------------------------
// Fixed-8-lane vectorizable reductions (deterministic across thread counts)
// ---------------------------------------------------------------------------

/// Lanes of the maximum reductions: several vectors at every level, so the loop is bound by
/// throughput and not by the latency of one compare. `max` gives the same value in any order.
const MAX_LANES: usize = 32;

#[inline(always)]
fn merge_max<T: SoftmaxFloat>(acc: [T; MAX_LANES]) -> T {
    acc.into_iter().fold(T::NEG_INF, T::fast_max)
}

#[inline(always)]
fn max_slice_lanes<T: SoftmaxFloat>(xs: &[T]) -> T {
    let mut acc = [T::NEG_INF; MAX_LANES];
    let (chunks, rem) = xs.as_chunks::<MAX_LANES>();
    for c in chunks {
        for i in 0..MAX_LANES {
            acc[i] = acc[i].fast_max(c[i]);
        }
    }
    rem.iter().fold(merge_max(acc), |m, &v| m.fast_max(v))
}

#[inline(always)]
fn masked_max_slice_lanes<T: SoftmaxFloat>(xs: &[T], ms: &[bool]) -> T {
    let mut acc = [T::NEG_INF; MAX_LANES];
    let (x_chunks, x_rem) = xs.as_chunks::<MAX_LANES>();
    let (m_chunks, m_rem) = ms.as_chunks::<MAX_LANES>();
    for (xc, mc) in x_chunks.iter().zip(m_chunks) {
        for i in 0..MAX_LANES {
            let v = if mc[i] { xc[i] } else { T::NEG_INF };
            acc[i] = acc[i].fast_max(v);
        }
    }
    x_rem
        .iter()
        .zip(m_rem)
        .fold(merge_max(acc), |m, (&xv, &kept)| {
            m.fast_max(if kept { xv } else { T::NEG_INF })
        })
}

#[inline(always)]
fn sum_slice_lanes<T: SoftmaxFloat>(xs: &[T]) -> f64 {
    let mut acc = [0.0_f64; 8];
    let (chunks, rem) = xs.as_chunks::<8>();
    for c in chunks {
        for i in 0..8 {
            acc[i] += <T as Into<f64>>::into(c[i]);
        }
    }
    let s0 = acc[0] + acc[1] + (acc[2] + acc[3]);
    let s1 = acc[4] + acc[5] + (acc[6] + acc[7]);
    let mut s = s0 + s1;
    for &v in rem {
        s += <T as Into<f64>>::into(v);
    }
    s
}

#[inline]
fn masked_sum_slice_lanes<T: SoftmaxFloat>(xs: &[T], ms: &[bool]) -> f64 {
    let mut acc = [0.0_f64; 8];
    let (x_chunks, x_rem) = xs.as_chunks::<8>();
    let (m_chunks, m_rem) = ms.as_chunks::<8>();
    for (xc, mc) in x_chunks.iter().zip(m_chunks) {
        for i in 0..8 {
            if mc[i] {
                acc[i] += <T as Into<f64>>::into(xc[i]);
            }
        }
    }
    let s0 = acc[0] + acc[1] + (acc[2] + acc[3]);
    let s1 = acc[4] + acc[5] + (acc[6] + acc[7]);
    let mut s = s0 + s1;
    for (&xv, &kept) in x_rem.iter().zip(m_rem) {
        if kept {
            s += <T as Into<f64>>::into(xv);
        }
    }
    s
}

#[inline]
fn dot_slice_lanes<T: SoftmaxFloat>(ys: &[T], dys: &[T]) -> f64 {
    let mut acc = [0.0_f64; 8];
    let (y_chunks, y_rem) = ys.as_chunks::<8>();
    let (dy_chunks, dy_rem) = dys.as_chunks::<8>();
    for (yc, dyc) in y_chunks.iter().zip(dy_chunks) {
        for i in 0..8 {
            acc[i] += <T as Into<f64>>::into(yc[i]) * <T as Into<f64>>::into(dyc[i]);
        }
    }
    let s0 = acc[0] + acc[1] + (acc[2] + acc[3]);
    let s1 = acc[4] + acc[5] + (acc[6] + acc[7]);
    let mut s = s0 + s1;
    for (&yv, &dyv) in y_rem.iter().zip(dy_rem) {
        s += <T as Into<f64>>::into(yv) * <T as Into<f64>>::into(dyv);
    }
    s
}

#[inline]
fn masked_dot_slice_lanes<T: SoftmaxFloat>(ys: &[T], dys: &[T], ms: &[bool]) -> f64 {
    let mut acc = [0.0_f64; 8];
    let (y_chunks, y_rem) = ys.as_chunks::<8>();
    let (dy_chunks, dy_rem) = dys.as_chunks::<8>();
    let (m_chunks, m_rem) = ms.as_chunks::<8>();
    for ((yc, dyc), mc) in y_chunks.iter().zip(dy_chunks).zip(m_chunks) {
        for i in 0..8 {
            if mc[i] {
                acc[i] += <T as Into<f64>>::into(yc[i]) * <T as Into<f64>>::into(dyc[i]);
            }
        }
    }
    let s0 = acc[0] + acc[1] + (acc[2] + acc[3]);
    let s1 = acc[4] + acc[5] + (acc[6] + acc[7]);
    let mut s = s0 + s1;
    for ((&yv, &dyv), &kept) in y_rem.iter().zip(dy_rem).zip(m_rem) {
        if kept {
            s += <T as Into<f64>>::into(yv) * <T as Into<f64>>::into(dyv);
        }
    }
    s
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

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.buf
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
    pub(crate) blocks: usize,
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
        blocks,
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

/// Whether `shape` routes to the tiled long-row path (`inner > 1` and `axis_len > 16_384`).
#[inline]
pub(crate) fn is_long_tiled_row(axis_len: usize) -> bool {
    axis_len > LONG_ROW_CHUNK_ELEMS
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

    if axis_shape.inner == 1 && is_long_contiguous_row::<T>(axis_shape.axis_len) {
        softmax_forward_contiguous_long(buffers, shape, axis_shape, x, mask, log, exec)
    } else if axis_shape.inner > 1 && is_long_tiled_row(axis_shape.axis_len) {
        softmax_forward_tiled(buffers, shape, axis_shape, x, mask, log, exec)
    } else {
        T::short_row_forward(buffers, shape, axis_shape, x, mask, log, exec)
    }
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

/// One task of [`softmax_forward_contiguous_short`]: a run of cache-sized row groups.
#[derive(Clone, Copy)]
struct ShortForward<'a, T> {
    x: &'a [T],
    mask: Option<&'a MaskRef<'a>>,
    log: bool,
    axis_len: usize,
    outer: usize,
    rows_per_group: usize,
    group_elems: usize,
    groups: usize,
    groups_per_task: usize,
    scratch_ptr: SendPtr<T>,
    out_ptr: SendPtr<MaybeUninit<T>>,
}

impl<T: SoftmaxFloat> TaskBody for ShortForward<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self {
            x,
            mask,
            log,
            axis_len,
            outer,
            rows_per_group,
            group_elems,
            groups,
            groups_per_task,
            scratch_ptr,
            out_ptr,
        } = self;
        let g_start = task * groups_per_task;
        let g_end = (g_start + groups_per_task).min(groups);
        // SAFETY: `task < tasks`, scratch has `tasks * group_elems` initialized elements,
        // and distinct tasks access disjoint `group_elems` slices.
        let temp_buf = unsafe {
            core::slice::from_raw_parts_mut(
                scratch_ptr.as_ptr().add(task * group_elems),
                group_elems,
            )
        };

        for g in g_start..g_end {
            let r_start = g * rows_per_group;
            let r_end = (r_start + rows_per_group).min(outer);
            let n_rows = r_end - r_start;
            let elem_start = r_start * axis_len;
            let elem_len = n_rows * axis_len;

            let temp = &mut temp_buf[..elem_len];
            // R1 + E1: per-row max, clamp, and shift into `temp`.
            for local_r in 0..n_rows {
                let o = r_start + local_r;
                let row_x = &x[(o * axis_len)..((o + 1) * axis_len)];
                let row_t = &mut temp[(local_r * axis_len)..((local_r + 1) * axis_len)];
                if let Some(m) = mask {
                    let base_m = m.inner.offset(0) + m.outer.offset(o);
                    if m.axis_stride == 0 {
                        if m.data[base_m] {
                            shift_unmasked_row(row_x, row_t);
                        } else {
                            row_t.fill(T::NEG_INF);
                        }
                    } else if m.axis_stride == 1 {
                        let row_m = &m.data[base_m..base_m + axis_len];
                        let safe_max = masked_max_slice_lanes(row_x, row_m).clamp_max();
                        for ((dst, &val), &kept) in row_t.iter_mut().zip(row_x).zip(row_m.iter()) {
                            let v = if kept { val } else { T::NEG_INF };
                            *dst = v.sub(safe_max);
                        }
                    } else {
                        let mut max = T::NEG_INF;
                        for (j, &val) in row_x.iter().enumerate() {
                            let v = if m.data[base_m + j * m.axis_stride] {
                                val
                            } else {
                                T::NEG_INF
                            };
                            max = max.fast_max(v);
                        }
                        let safe_max = max.clamp_max();
                        for (j, (dst, &val)) in row_t.iter_mut().zip(row_x).enumerate() {
                            let v = if m.data[base_m + j * m.axis_stride] {
                                val
                            } else {
                                T::NEG_INF
                            };
                            *dst = v.sub(safe_max);
                        }
                    }
                } else {
                    shift_unmasked_row(row_x, row_t);
                }
            }

            // SAFETY: `elem_start + elem_len <= x.len() == out.len()`, and groups partition
            // `0..outer`, so distinct tasks own disjoint spans of `out`.
            let out_group = unsafe {
                core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(elem_start), elem_len)
            };
            // Vectorized `exp` straight into `out_group` (reused as staging for `log = true`).
            T::exp_slice(temp, out_group);
            // SAFETY: `exp_slice` initialized every slot in `out_group`.
            let out_group = unsafe { assume_init_slice_mut(out_group) };

            // R2 + E2: sum each row (8-lane deterministic), clamp, and finalize.
            for local_r in 0..n_rows {
                let row_o = &mut out_group[(local_r * axis_len)..((local_r + 1) * axis_len)];
                let safe_sum = T::from_f64(sum_slice_lanes(row_o)).clamp_sum();
                if let Some(m) = mask.filter(|_| is_nan(safe_sum)) {
                    let base = m.inner.offset(0) + m.outer.offset(r_start + local_r);
                    let row_t = &temp[(local_r * axis_len)..((local_r + 1) * axis_len)];
                    let stat = if log { safe_sum.ln() } else { safe_sum };
                    for (j, (dst, &shifted)) in row_o.iter_mut().zip(row_t).enumerate() {
                        *dst = if !m.data[base + j * m.axis_stride] {
                            if log {
                                T::NEG_INF
                            } else {
                                T::ZERO
                            }
                        } else if log {
                            shifted.sub(stat)
                        } else {
                            dst.div(stat)
                        };
                    }
                } else if log {
                    let log_sum = safe_sum.ln();
                    let row_t = &temp[(local_r * axis_len)..((local_r + 1) * axis_len)];
                    for (dst, &s) in row_o.iter_mut().zip(row_t) {
                        *dst = s.sub(log_sum);
                    }
                } else {
                    for dst in row_o.iter_mut() {
                        *dst = dst.div(safe_sum);
                    }
                }
            }
        }
    }
}

/// Contiguous short-row forward (`inner == 1`, `axis_len * size <= SHORT_ROW_BYTES`)
/// for the `f32` `log` and/or `masked` variants: L1-resident cache-sized groups, pooled scratch.
fn softmax_forward_contiguous_short<T: SoftmaxFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis_shape: AxisShape,
    x: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let axis_len = axis_shape.axis_len;
    let outer = axis_shape.outer;
    let row_bytes = axis_len.saturating_mul(size_of::<T>()).max(1);
    let rows_per_group = (SHORT_ROW_BYTES / row_bytes).max(1).min(outer);
    let group_elems = rows_per_group * axis_len;
    let groups = outer.div_ceil(rows_per_group);

    let width = tree_width(&exec, KernelClass::Transcendental, x.len());
    let exec = exec.limit(width);
    let tasks = groups.min(width.get()).max(1);
    let groups_per_task = groups.div_ceil(tasks);
    let tasks = groups.div_ceil(groups_per_task);

    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, tasks * group_elems);
    let scratch_ptr = SendPtr(scratch.as_mut_slice().as_mut_ptr());

    fill_pooled(scratch.pool, shape, |out| {
        let out_ptr = SendPtr(out.as_mut_ptr());
        let body = ShortForward {
            x,
            mask,
            log,
            axis_len,
            outer,
            rows_per_group,
            group_elems,
            groups,
            groups_per_task,
            scratch_ptr,
            out_ptr,
        };
        fan_out_simd(tasks, exec, body);
    })
}

/// Whether a row statistic is `NaN`, the only case where finalizing must read the mask again.
///
/// E1 writes `-inf` at masked entries, so `exp` leaves `+0` there, and finalizing with any other
/// statistic (a clamped sum is positive and finite) keeps `0 / sum = 0` and `-inf - ln(sum) = -inf`.
#[inline(always)]
fn is_nan<T: SoftmaxFloat>(stat: T) -> bool {
    <T as Into<f64>>::into(stat).is_nan()
}

/// E1 for one cache-sized run: evaluate `exp(shifted)` and return the exponentials to sum.
///
/// `out` keeps what the finalizing pass needs, so that pass reads neither `x` nor the mask:
/// the exponentials for `log == false`, the shifted values for `log == true`.
#[inline(always)]
fn exp_stage<'a, T: SoftmaxFloat>(
    shifted: &'a mut [T],
    out: &'a mut [MaybeUninit<T>],
    log: bool,
) -> &'a [T] {
    if log {
        let kept: &[T] = out.write_copy_of_slice(shifted);
        // SAFETY: `MaybeUninit<T>` has the layout of `T`, and `exp_slice` only writes initialized
        // values, so `shifted` stays initialized.
        let exps = unsafe {
            core::slice::from_raw_parts_mut(
                shifted.as_mut_ptr().cast::<MaybeUninit<T>>(),
                shifted.len(),
            )
        };
        T::exp_slice(kept, exps);
        shifted
    } else {
        T::exp_slice(shifted, out);
        // SAFETY: `exp_slice` initialized every slot in `out`.
        unsafe { assume_init_slice_mut(out) }
    }
}

#[inline(always)]
fn shift_unmasked_row<T: SoftmaxFloat>(row_x: &[T], row_t: &mut [T]) {
    let safe_max = max_slice_lanes(row_x).clamp_max();
    for (dst, &v) in row_t.iter_mut().zip(row_x) {
        *dst = v.sub(safe_max);
    }
}

/// Pass 1 (R1) of [`softmax_forward_contiguous_long`]: one maximum per chunk.
#[derive(Clone, Copy)]
struct LongMax<'a, T> {
    x: &'a [T],
    mask: Option<&'a MaskRef<'a>>,
    axis_len: usize,
    chunk_elems: usize,
    n_chunks: usize,
    total_units: usize,
    units_per_task: usize,
    chunk_max_ptr: SendPtr<T>,
}

impl<T: SoftmaxFloat> TaskBody for LongMax<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self {
            x,
            mask,
            axis_len,
            chunk_elems,
            n_chunks,
            total_units,
            units_per_task,
            chunk_max_ptr,
        } = self;
        let u_start = task * units_per_task;
        let u_end = (u_start + units_per_task).min(total_units);
        for u in u_start..u_end {
            let o = u / n_chunks;
            let c = u % n_chunks;
            let j0 = c * chunk_elems;
            let j1 = (j0 + chunk_elems).min(axis_len);
            let row_base = o * axis_len;
            let cx = &x[row_base + j0..row_base + j1];
            let mval = if let Some(m) = mask {
                let base_m = m.inner.offset(0) + m.outer.offset(o);
                if m.axis_stride == 0 {
                    if m.data[base_m] {
                        max_slice_lanes(cx)
                    } else {
                        T::NEG_INF
                    }
                } else if m.axis_stride == 1 {
                    masked_max_slice_lanes(cx, &m.data[base_m + j0..base_m + j1])
                } else {
                    let mut mv = T::NEG_INF;
                    for (k, &xv) in cx.iter().enumerate() {
                        let v = if m.data[base_m + (j0 + k) * m.axis_stride] {
                            xv
                        } else {
                            T::NEG_INF
                        };
                        mv = mv.fast_max(v);
                    }
                    mv
                }
            } else {
                max_slice_lanes(cx)
            };
            // SAFETY: `u < total_units == chunk_max.len()` and each `u` is written once.
            unsafe {
                *chunk_max_ptr.as_ptr().add(u) = mval;
            }
        }
    }
}

/// Pass 2 (E1 + R2) of [`softmax_forward_contiguous_long`]: shift, `exp` and sum per chunk.
#[derive(Clone, Copy)]
struct LongExpSum<'a, T> {
    x: &'a [T],
    mask: Option<&'a MaskRef<'a>>,
    log: bool,
    axis_len: usize,
    chunk_elems: usize,
    n_chunks: usize,
    total_units: usize,
    units_per_task: usize,
    row_max: &'a [T],
    scratch_ptr: SendPtr<T>,
    chunk_sum_ptr: SendPtr<T>,
    out_ptr: SendPtr<MaybeUninit<T>>,
}

impl<T: SoftmaxFloat> TaskBody for LongExpSum<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self {
            x,
            mask,
            log,
            axis_len,
            chunk_elems,
            n_chunks,
            total_units,
            units_per_task,
            row_max,
            scratch_ptr,
            chunk_sum_ptr,
            out_ptr,
        } = self;
        let u_start = task * units_per_task;
        let u_end = (u_start + units_per_task).min(total_units);
        // SAFETY: `task < tasks`; each task owns its disjoint `chunk_elems` scratch slice.
        let temp_buf = unsafe {
            core::slice::from_raw_parts_mut(
                scratch_ptr.as_ptr().add(task * chunk_elems),
                chunk_elems,
            )
        };
        for u in u_start..u_end {
            let o = u / n_chunks;
            let c = u % n_chunks;
            let j0 = c * chunk_elems;
            let j1 = (j0 + chunk_elems).min(axis_len);
            let len = j1 - j0;
            let row_base = o * axis_len;
            let safe_max = row_max[o];
            let cx = &x[row_base + j0..row_base + j1];
            let temp = &mut temp_buf[..len];

            if let Some(m) = mask {
                let base_m = m.inner.offset(0) + m.outer.offset(o);
                if m.axis_stride == 0 {
                    if m.data[base_m] {
                        for (dst, &v) in temp.iter_mut().zip(cx) {
                            *dst = v.sub(safe_max);
                        }
                    } else {
                        temp.fill(T::NEG_INF);
                    }
                } else if m.axis_stride == 1 {
                    let cm = &m.data[base_m + j0..base_m + j1];
                    for ((dst, &v), &kept) in temp.iter_mut().zip(cx).zip(cm) {
                        let val = if kept { v } else { T::NEG_INF };
                        *dst = val.sub(safe_max);
                    }
                } else {
                    for (k, (dst, &xv)) in temp.iter_mut().zip(cx).enumerate() {
                        let v = if m.data[base_m + (j0 + k) * m.axis_stride] {
                            xv
                        } else {
                            T::NEG_INF
                        };
                        *dst = v.sub(safe_max);
                    }
                }
            } else {
                for (dst, &v) in temp.iter_mut().zip(cx) {
                    *dst = v.sub(safe_max);
                }
            }

            // SAFETY: `(o, c)` chunks partition `0..out.len()` without overlap.
            let out_chunk = unsafe {
                core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(row_base + j0), len)
            };
            let sum = T::from_f64(sum_slice_lanes(exp_stage(temp, out_chunk, log)));
            // SAFETY: `u < total_units == chunk_sum.len()` and each `u` is written once.
            unsafe {
                *chunk_sum_ptr.as_ptr().add(u) = sum;
            }
        }
    }
}

/// Pass 3 (E2) of [`softmax_forward_contiguous_long`]: finalize each chunk.
#[derive(Clone, Copy)]
struct LongFinish<'a, T> {
    mask: Option<&'a MaskRef<'a>>,
    log: bool,
    axis_len: usize,
    chunk_elems: usize,
    n_chunks: usize,
    total_units: usize,
    units_per_task: usize,
    row_stat: &'a [T],
    out_ptr: SendPtr<MaybeUninit<T>>,
}

impl<T: SoftmaxFloat> TaskBody for LongFinish<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self {
            mask,
            log,
            axis_len,
            chunk_elems,
            n_chunks,
            total_units,
            units_per_task,
            row_stat,
            out_ptr,
        } = self;
        let u_start = task * units_per_task;
        let u_end = (u_start + units_per_task).min(total_units);
        for u in u_start..u_end {
            let o = u / n_chunks;
            let c = u % n_chunks;
            let j0 = c * chunk_elems;
            let j1 = (j0 + chunk_elems).min(axis_len);
            let len = j1 - j0;
            let row_base = o * axis_len;
            let stat = row_stat[o];
            // SAFETY: every slot of `out` was initialized in Pass 2 and chunks are disjoint.
            let out_chunk = unsafe {
                assume_init_slice_mut(core::slice::from_raw_parts_mut(
                    out_ptr.as_ptr().add(row_base + j0),
                    len,
                ))
            };
            if let Some(m) = mask.filter(|_| is_nan(stat)) {
                let base = m.inner.offset(0) + m.outer.offset(o);
                for (k, dst) in out_chunk.iter_mut().enumerate() {
                    *dst = match (m.data[base + (j0 + k) * m.axis_stride], log) {
                        (true, true) => dst.sub(stat),
                        (true, false) => dst.div(stat),
                        (false, true) => T::NEG_INF,
                        (false, false) => T::ZERO,
                    };
                }
            } else if log {
                for dst in out_chunk.iter_mut() {
                    *dst = dst.sub(stat);
                }
            } else {
                for dst in out_chunk.iter_mut() {
                    *dst = dst.div(stat);
                }
            }
        }
    }
}

/// Contiguous long-row forward (`inner == 1`, `axis_len * size > SHORT_ROW_BYTES`):
/// fixed [`LONG_ROW_CHUNK_ELEMS`] chunks combined in ascending chunk order so scratch is
/// `O(tasks * LONG_ROW_CHUNK_ELEMS)` and results are bitwise invariant across thread counts.
fn softmax_forward_contiguous_long<T: SoftmaxFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis_shape: AxisShape,
    x: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let axis_len = axis_shape.axis_len;
    let outer = axis_shape.outer;
    let chunk_elems = LONG_ROW_CHUNK_ELEMS;
    let n_chunks = axis_len.div_ceil(chunk_elems);
    let total_units = outer * n_chunks;

    let width = tree_width(&exec, KernelClass::Transcendental, x.len());
    let mut exec = exec.limit(width);
    let tasks = total_units.min(width.get()).max(1);
    let units_per_task = total_units.div_ceil(tasks);
    let tasks = total_units.div_ceil(units_per_task);

    // Pass 1 (R1): per-chunk max (8-lane), merged in ascending chunk order.
    let mut chunk_max = vec![T::NEG_INF; total_units];
    let chunk_max_ptr = SendPtr(chunk_max.as_mut_ptr());
    let body = LongMax {
        x,
        mask,
        axis_len,
        chunk_elems,
        n_chunks,
        total_units,
        units_per_task,
        chunk_max_ptr,
    };
    fan_out_simd(tasks, exec.reborrow(), body);

    let mut row_max = vec![T::NEG_INF; outer];
    for (o, dst) in row_max.iter_mut().enumerate() {
        let mut mval = T::NEG_INF;
        for &cm in &chunk_max[o * n_chunks..(o + 1) * n_chunks] {
            mval = mval.fast_max(cm);
        }
        *dst = mval.clamp_max();
    }

    // Pass 2 (E1 + R2) and Pass 3 (E2): bounded `tasks * chunk_elems` pooled scratch.
    let mut chunk_sum = vec![T::ZERO; total_units];
    let chunk_sum_ptr = SendPtr(chunk_sum.as_mut_ptr());
    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, tasks * chunk_elems);
    let scratch_ptr = SendPtr(scratch.as_mut_slice().as_mut_ptr());

    fill_pooled(scratch.pool, shape, |out| {
        let out_ptr = SendPtr(out.as_mut_ptr());
        let body = LongExpSum {
            x,
            mask,
            log,
            axis_len,
            chunk_elems,
            n_chunks,
            total_units,
            units_per_task,
            row_max: &row_max,
            scratch_ptr,
            chunk_sum_ptr,
            out_ptr,
        };
        fan_out_simd(tasks, exec.reborrow(), body);

        let mut row_stat = vec![T::ZERO; outer];
        for (o, dst) in row_stat.iter_mut().enumerate() {
            let mut sum = T::ZERO;
            for &cs in &chunk_sum[o * n_chunks..(o + 1) * n_chunks] {
                sum = sum.add(cs);
            }
            let safe_sum = sum.clamp_sum();
            *dst = if log { safe_sum.ln() } else { safe_sum };
        }

        // Pass 3 (E2): finalize each chunk.
        let body = LongFinish {
            mask,
            log,
            axis_len,
            chunk_elems,
            n_chunks,
            total_units,
            units_per_task,
            row_stat: &row_stat,
            out_ptr,
        };
        fan_out_simd(tasks, exec, body);
    })
}

/// One task of [`softmax_forward_tiled`]: a run of column blocks.
#[derive(Clone, Copy)]
struct TiledForward<'a, T> {
    x: &'a [T],
    mask: Option<&'a MaskRef<'a>>,
    log: bool,
    inner: usize,
    axis_len: usize,
    plan: TiledSplit,
    scratch_ptr: SendPtr<T>,
    wide_ptr: SendPtr<f64>,
    out_ptr: SendPtr<MaybeUninit<T>>,
}

impl<T: SoftmaxFloat> TaskBody for TiledForward<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self {
            x,
            mask,
            log,
            inner,
            axis_len,
            plan,
            scratch_ptr,
            wide_ptr,
            out_ptr,
        } = self;
        // SAFETY: each task owns its own block of the wide accumulator.
        let wide = unsafe {
            core::slice::from_raw_parts_mut(wide_ptr.as_ptr().add(task * plan.block), plan.block)
        };
        // SAFETY: `task < plan.tasks`, scratch holds `plan.tasks * 3 * plan.block` elements,
        // and distinct tasks access disjoint regions.
        let region = unsafe {
            core::slice::from_raw_parts_mut(
                scratch_ptr.as_ptr().add(task * 3 * plan.block),
                3 * plan.block,
            )
        };
        let (max_buf, rest) = region.split_at_mut(plan.block);
        let (sum_buf, temp_buf) = rest.split_at_mut(plan.block);

        let first = task * plan.per_task;
        let last = (first + plan.per_task).min(plan.units);
        for unit in first..last {
            let slab = unit / plan.blocks;
            let block_idx = unit % plan.blocks;
            let col = block_idx * plan.block;
            let w = plan.block.min(inner - col);
            let base = slab * inner * axis_len + col;
            let (max, sum, temp) = (&mut max_buf[..w], &mut sum_buf[..w], &mut temp_buf[..w]);

            let outer_off = mask.map_or(0, |m| m.outer.offset(slab));

            // R1: running max per column across `j = 0..axis_len` (branchless vectorizable).
            max.fill(T::NEG_INF);
            for j in 0..axis_len {
                let at = base + j * inner;
                let row_x = &x[at..at + w];
                if let Some(m) = mask {
                    let axis_off = j * m.axis_stride + outer_off;
                    match &m.inner {
                        MaskMap::Linear(1) => {
                            let row_m = &m.data[col + axis_off..col + axis_off + w];
                            for ((mval, &xv), &kept) in max.iter_mut().zip(row_x).zip(row_m.iter())
                            {
                                let v = if kept { xv } else { T::NEG_INF };
                                *mval = mval.fast_max(v);
                            }
                        }
                        MaskMap::Linear(0) => {
                            if m.data[axis_off] {
                                for (mval, &xv) in max.iter_mut().zip(row_x) {
                                    *mval = mval.fast_max(xv);
                                }
                            }
                        }
                        MaskMap::Linear(s) => {
                            for (k, (mval, &xv)) in max.iter_mut().zip(row_x).enumerate() {
                                let v = if m.data[(col + k) * s + axis_off] {
                                    xv
                                } else {
                                    T::NEG_INF
                                };
                                *mval = mval.fast_max(v);
                            }
                        }
                        MaskMap::Table(table) => {
                            let t_slice = &table[col..col + w];
                            for ((mval, &xv), &ti) in max.iter_mut().zip(row_x).zip(t_slice.iter())
                            {
                                let v = if m.data[ti + axis_off] {
                                    xv
                                } else {
                                    T::NEG_INF
                                };
                                *mval = mval.fast_max(v);
                            }
                        }
                    }
                } else {
                    for (mval, &xv) in max.iter_mut().zip(row_x) {
                        *mval = mval.fast_max(xv);
                    }
                }
            }
            for mval in max.iter_mut() {
                *mval = mval.clamp_max();
            }

            // E1 + R2: shift into `temp`, vectorized `exp` into `out`, accumulate `sum`.
            // In f32, individually tiny terms can all round away after the maximum's 1.
            let wide = &mut wide[..w];
            wide.fill(0.0);
            for j in 0..axis_len {
                let at = base + j * inner;
                let row_x = &x[at..at + w];
                if let Some(m) = mask {
                    let axis_off = j * m.axis_stride + outer_off;
                    match &m.inner {
                        MaskMap::Linear(1) => {
                            let row_m = &m.data[col + axis_off..col + axis_off + w];
                            for (((tv, &xv), &mv), &kept) in
                                temp.iter_mut().zip(row_x).zip(max.iter()).zip(row_m.iter())
                            {
                                let v = if kept { xv } else { T::NEG_INF };
                                *tv = v.sub(mv);
                            }
                        }
                        MaskMap::Linear(0) => {
                            if m.data[axis_off] {
                                for ((tv, &xv), &mv) in temp.iter_mut().zip(row_x).zip(max.iter()) {
                                    *tv = xv.sub(mv);
                                }
                            } else {
                                temp.fill(T::NEG_INF);
                            }
                        }
                        MaskMap::Linear(s) => {
                            for (k, ((tv, &xv), &mv)) in
                                temp.iter_mut().zip(row_x).zip(max.iter()).enumerate()
                            {
                                let v = if m.data[(col + k) * s + axis_off] {
                                    xv
                                } else {
                                    T::NEG_INF
                                };
                                *tv = v.sub(mv);
                            }
                        }
                        MaskMap::Table(table) => {
                            let t_slice = &table[col..col + w];
                            for (((tv, &xv), &mv), &ti) in temp
                                .iter_mut()
                                .zip(row_x)
                                .zip(max.iter())
                                .zip(t_slice.iter())
                            {
                                let v = if m.data[ti + axis_off] {
                                    xv
                                } else {
                                    T::NEG_INF
                                };
                                *tv = v.sub(mv);
                            }
                        }
                    }
                } else {
                    for ((tv, &xv), &mv) in temp.iter_mut().zip(row_x).zip(max.iter()) {
                        *tv = xv.sub(mv);
                    }
                }
                // SAFETY: `(slab, col..col+w, j)` lies inside `out` and distinct units own
                // disjoint `(slab, col)` blocks.
                let row_out =
                    unsafe { core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(at), w) };
                let exps = exp_stage(temp, row_out, log);
                for (sv, &ev) in wide.iter_mut().zip(exps) {
                    *sv += ev.into();
                }
            }

            for (sv, &acc) in sum.iter_mut().zip(wide.iter()) {
                *sv = if log && acc > 0.0 {
                    T::from_f64(acc.ln())
                } else {
                    let safe_sum = T::from_f64(acc).clamp_sum();
                    if log {
                        safe_sum.ln()
                    } else {
                        safe_sum
                    }
                };
            }

            // E2: divide by `sum'` (`log = false`) or subtract `ln(sum')` (`log = true`).
            let nan_mask = mask.filter(|_| sum.iter().any(|&sv| is_nan(sv)));
            for j in 0..axis_len {
                let at = base + j * inner;
                // SAFETY: every slot was initialized in E1+R2 above and units are disjoint.
                let row_out = unsafe {
                    assume_init_slice_mut(core::slice::from_raw_parts_mut(
                        out_ptr.as_ptr().add(at),
                        w,
                    ))
                };
                if let Some(m) = nan_mask {
                    let axis_off = j * m.axis_stride + outer_off;
                    for (k, (ov, &sv)) in row_out.iter_mut().zip(sum.iter()).enumerate() {
                        *ov = match (m.data[m.inner.offset(col + k) + axis_off], log) {
                            (true, true) => ov.sub(sv),
                            (true, false) => ov.div(sv),
                            (false, true) => T::NEG_INF,
                            (false, false) => T::ZERO,
                        };
                    }
                } else if log {
                    for (ov, &sv) in row_out.iter_mut().zip(sum.iter()) {
                        *ov = ov.sub(sv);
                    }
                } else {
                    for (ov, &sv) in row_out.iter_mut().zip(sum.iter()) {
                        *ov = ov.div(sv);
                    }
                }
            }
        }
    }
}

/// Tiled forward (`inner > 1`) for `f32` `log` and `masked`, and for long tiled rows
/// (`axis_len > 16_384`) of either dtype.
///
/// Walks `j = 0..axis_len` contiguously across column blocks of width `w <= block` using
/// three scalar blocks and one `f64` accumulator block of pooled scratch per task
/// (no transpose, no full-size temporary).
fn softmax_forward_tiled<T: SoftmaxFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis_shape: AxisShape,
    x: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let AxisShape {
        inner,
        axis_len,
        outer: _,
    } = axis_shape;
    let width = tree_width(&exec, KernelClass::Transcendental, x.len());
    let plan = plan_tiled_split(
        axis_shape,
        size_of::<T>(),
        width.get(),
        exec.budget().get(),
        SOFTMAX_ROW_BYTES / size_of::<T>(),
    );
    let exec = exec.limit(width);

    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, plan.tasks * 3 * plan.block);
    let scratch_ptr = SendPtr(scratch.as_mut_slice().as_mut_ptr());
    let mut wide = PooledScratch::<f64>::acquire_zeroed(scratch.pool, plan.tasks * plan.block);
    let wide_ptr = SendPtr(wide.as_mut_slice().as_mut_ptr());

    fill_pooled(wide.pool, shape, |out| {
        let out_ptr = SendPtr(out.as_mut_ptr());
        let body = TiledForward {
            x,
            mask,
            log,
            inner,
            axis_len,
            plan,
            scratch_ptr,
            wide_ptr,
            out_ptr,
        };
        fan_out_simd(plan.tasks, exec, body);
    })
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
fn softmax_row_vjp_typed<T: SoftmaxFloat>(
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

    if axis_shape.inner == 1 {
        if is_long_contiguous_row::<T>(axis_shape.axis_len) {
            softmax_vjp_contiguous_long(buffers, shape, axis_shape, y, dy, mask, log, exec)
        } else {
            softmax_vjp_contiguous_short(buffers, shape, axis_shape, y, dy, mask, log, exec)
        }
    } else {
        softmax_vjp_tiled(buffers, shape, axis_shape, y, dy, mask, log, exec)
    }
}

/// Contiguous short-row VJP (`inner == 1`, `axis_len * size <= SHORT_ROW_BYTES`).
#[allow(clippy::too_many_arguments)]
fn softmax_vjp_contiguous_short<T: SoftmaxFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis_shape: AxisShape,
    y: &[T],
    dy: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let axis_len = axis_shape.axis_len;
    let outer = axis_shape.outer;
    let class = if log {
        KernelClass::Transcendental
    } else {
        KernelClass::Map
    };
    let width = tree_width(&exec, class, y.len());
    let max_tasks = (y.len() / VJP_TASK_ELEMS).max(1);
    let tasks = outer.min(width.get()).min(max_tasks).max(1);
    let rows_per_task = outer.div_ceil(tasks);
    let tasks = outer.div_ceil(rows_per_task);
    let exec = exec.limit(width);

    let scratch_per_task = if log { axis_len } else { 0 };
    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, tasks * scratch_per_task);
    let scratch_ptr = SendPtr(scratch.as_mut_slice().as_mut_ptr());

    fill_pooled(scratch.pool, shape, |dx| {
        let dx_ptr = SendPtr(dx.as_mut_ptr());
        fan_out(tasks, exec, |task| {
            let r_start = task * rows_per_task;
            let r_end = (r_start + rows_per_task).min(outer);
            let mut exp_buf = if log {
                // SAFETY: `task < tasks` and scratch has `tasks * axis_len` elements.
                Some(unsafe {
                    core::slice::from_raw_parts_mut(
                        scratch_ptr
                            .as_ptr()
                            .add(task * axis_len)
                            .cast::<MaybeUninit<T>>(),
                        axis_len,
                    )
                })
            } else {
                None
            };

            for o in r_start..r_end {
                let start = o * axis_len;
                let row_y = &y[start..start + axis_len];
                let row_dy = &dy[start..start + axis_len];
                // SAFETY: `o` ranges are disjoint across tasks and lie within `0..dx.len()`.
                let row_dx = unsafe {
                    core::slice::from_raw_parts_mut(dx_ptr.as_ptr().add(start), axis_len)
                };

                if let Some(m) = mask {
                    let base_m = m.inner.offset(0) + m.outer.offset(o);
                    if m.axis_stride == 0 {
                        if m.data[base_m] {
                            vjp_unmasked_row(row_y, row_dy, row_dx, log, exp_buf.as_deref_mut());
                        } else {
                            for slot in row_dx.iter_mut() {
                                slot.write(T::ZERO);
                            }
                        }
                        continue;
                    }
                    if m.axis_stride == 1 {
                        let row_m = &m.data[base_m..base_m + axis_len];
                        if log {
                            let sum_dy = T::from_f64(masked_sum_slice_lanes(row_dy, row_m));
                            let ebuf = exp_buf.as_deref_mut().expect("log VJP scratch");
                            T::exp_slice(row_y, ebuf);
                            // SAFETY: `exp_slice` initialized every slot in `ebuf`.
                            let ebuf = unsafe { assume_init_slice_mut(ebuf) };
                            for (((dst, &g), &ey), &kept) in row_dx
                                .iter_mut()
                                .zip(row_dy)
                                .zip(ebuf.iter())
                                .zip(row_m.iter())
                            {
                                let val = if kept { g.sub(ey.mul(sum_dy)) } else { T::ZERO };
                                dst.write(val);
                            }
                        } else {
                            let dot = T::from_f64(masked_dot_slice_lanes(row_y, row_dy, row_m));
                            for (((dst, &yv), &g), &kept) in
                                row_dx.iter_mut().zip(row_y).zip(row_dy).zip(row_m.iter())
                            {
                                let val = if kept { yv.mul(g.sub(dot)) } else { T::ZERO };
                                dst.write(val);
                            }
                        }
                        continue;
                    }
                    if log {
                        let mut sum_dy = 0.0_f64;
                        for (j, &g) in row_dy.iter().enumerate() {
                            if m.data[base_m + j * m.axis_stride] {
                                sum_dy += <T as Into<f64>>::into(g);
                            }
                        }
                        let sum_dy = T::from_f64(sum_dy);
                        let ebuf = exp_buf.as_deref_mut().expect("log VJP scratch");
                        T::exp_slice(row_y, ebuf);
                        // SAFETY: `exp_slice` initialized every slot in `ebuf`.
                        let ebuf = unsafe { assume_init_slice_mut(ebuf) };
                        for (j, ((dst, &g), &ey)) in
                            row_dx.iter_mut().zip(row_dy).zip(ebuf.iter()).enumerate()
                        {
                            let val = if m.data[base_m + j * m.axis_stride] {
                                g.sub(ey.mul(sum_dy))
                            } else {
                                T::ZERO
                            };
                            dst.write(val);
                        }
                    } else {
                        let mut dot = 0.0_f64;
                        for (j, (&yv, &g)) in row_y.iter().zip(row_dy).enumerate() {
                            if m.data[base_m + j * m.axis_stride] {
                                dot += <T as Into<f64>>::into(yv) * <T as Into<f64>>::into(g);
                            }
                        }
                        let dot = T::from_f64(dot);
                        for (j, ((dst, &yv), &g)) in
                            row_dx.iter_mut().zip(row_y).zip(row_dy).enumerate()
                        {
                            let val = if m.data[base_m + j * m.axis_stride] {
                                yv.mul(g.sub(dot))
                            } else {
                                T::ZERO
                            };
                            dst.write(val);
                        }
                    }
                } else {
                    vjp_unmasked_row(row_y, row_dy, row_dx, log, exp_buf.as_deref_mut());
                }
            }
        });
    })
}

#[inline]
fn vjp_unmasked_row<T: SoftmaxFloat>(
    row_y: &[T],
    row_dy: &[T],
    row_dx: &mut [MaybeUninit<T>],
    log: bool,
    exp_buf: Option<&mut [MaybeUninit<T>]>,
) {
    if log {
        let sum_dy = T::from_f64(sum_slice_lanes(row_dy));
        let ebuf = exp_buf.expect("log VJP scratch");
        T::exp_slice(row_y, ebuf);
        // SAFETY: `exp_slice` initialized every slot in `ebuf`.
        let ebuf = unsafe { assume_init_slice_mut(ebuf) };
        for ((dst, &g), &ey) in row_dx.iter_mut().zip(row_dy).zip(ebuf.iter()) {
            dst.write(g.sub(ey.mul(sum_dy)));
        }
    } else {
        let dot = T::from_f64(dot_slice_lanes(row_y, row_dy));
        for ((dst, &yv), &g) in row_dx.iter_mut().zip(row_y).zip(row_dy) {
            dst.write(yv.mul(g.sub(dot)));
        }
    }
}

/// Contiguous long-row VJP (`inner == 1`, `axis_len * size > SHORT_ROW_BYTES`):
/// fixed [`LONG_ROW_CHUNK_ELEMS`] chunks combined in ascending chunk order.
#[allow(clippy::too_many_arguments)]
fn softmax_vjp_contiguous_long<T: SoftmaxFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis_shape: AxisShape,
    y: &[T],
    dy: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let axis_len = axis_shape.axis_len;
    let outer = axis_shape.outer;
    let chunk_elems = LONG_ROW_CHUNK_ELEMS;
    let n_chunks = axis_len.div_ceil(chunk_elems);
    let total_units = outer * n_chunks;

    let class = if log {
        KernelClass::Transcendental
    } else {
        KernelClass::Map
    };
    let width = tree_width(&exec, class, y.len());
    let mut exec = exec.limit(width);
    let tasks = total_units.min(width.get()).max(1);
    let units_per_task = total_units.div_ceil(tasks);
    let tasks = total_units.div_ceil(units_per_task);

    // Pass 1: per-chunk dot (`log == false`) or sum(dy) (`log == true`), unmasked entries only.
    let mut chunk_partials = vec![0.0_f64; total_units];
    let partials_ptr = SendPtr(chunk_partials.as_mut_ptr());
    fan_out(tasks, exec.reborrow(), |task| {
        let u_start = task * units_per_task;
        let u_end = (u_start + units_per_task).min(total_units);
        for u in u_start..u_end {
            let o = u / n_chunks;
            let c = u % n_chunks;
            let j0 = c * chunk_elems;
            let j1 = (j0 + chunk_elems).min(axis_len);
            let row_base = o * axis_len;
            let cy = &y[row_base + j0..row_base + j1];
            let cdy = &dy[row_base + j0..row_base + j1];
            let acc = if let Some(m) = mask {
                let base_m = m.inner.offset(0) + m.outer.offset(o);
                if m.axis_stride == 0 {
                    if m.data[base_m] {
                        chunk_vjp_reduce(cy, cdy, log)
                    } else {
                        0.0
                    }
                } else if m.axis_stride == 1 {
                    let cm = &m.data[base_m + j0..base_m + j1];
                    if log {
                        masked_sum_slice_lanes(cdy, cm)
                    } else {
                        masked_dot_slice_lanes(cy, cdy, cm)
                    }
                } else {
                    let mut s = 0.0_f64;
                    for k in 0..(j1 - j0) {
                        if m.data[base_m + (j0 + k) * m.axis_stride] {
                            let term = if log {
                                <T as Into<f64>>::into(cdy[k])
                            } else {
                                <T as Into<f64>>::into(cy[k]) * <T as Into<f64>>::into(cdy[k])
                            };
                            s += term;
                        }
                    }
                    s
                }
            } else {
                chunk_vjp_reduce(cy, cdy, log)
            };
            // SAFETY: `u < total_units == chunk_partials.len()` and each `u` is written once.
            unsafe {
                *partials_ptr.as_ptr().add(u) = acc;
            }
        }
    });

    let mut row_stat = vec![0.0_f64; outer];
    for (o, dst) in row_stat.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for &p in &chunk_partials[o * n_chunks..(o + 1) * n_chunks] {
            acc += p;
        }
        *dst = acc;
    }

    // Pass 2: elementwise output per chunk with bounded scratch for `log == true`.
    let scratch_per_task = if log { chunk_elems } else { 0 };
    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, tasks * scratch_per_task);
    let scratch_ptr = SendPtr(scratch.as_mut_slice().as_mut_ptr());

    fill_pooled(scratch.pool, shape, |dx| {
        let dx_ptr = SendPtr(dx.as_mut_ptr());
        fan_out(tasks, exec, |task| {
            let u_start = task * units_per_task;
            let u_end = (u_start + units_per_task).min(total_units);
            let mut exp_buf = if log {
                // SAFETY: `task < tasks` and scratch has `tasks * chunk_elems` elements.
                Some(unsafe {
                    core::slice::from_raw_parts_mut(
                        scratch_ptr
                            .as_ptr()
                            .add(task * chunk_elems)
                            .cast::<MaybeUninit<T>>(),
                        chunk_elems,
                    )
                })
            } else {
                None
            };

            for u in u_start..u_end {
                let o = u / n_chunks;
                let c = u % n_chunks;
                let j0 = c * chunk_elems;
                let j1 = (j0 + chunk_elems).min(axis_len);
                let len = j1 - j0;
                let row_base = o * axis_len;
                let stat = row_stat[o];
                let cy = &y[row_base + j0..row_base + j1];
                let cdy = &dy[row_base + j0..row_base + j1];
                // SAFETY: `(o, c)` chunks partition `0..dx.len()` without overlap.
                let cdx = unsafe {
                    core::slice::from_raw_parts_mut(dx_ptr.as_ptr().add(row_base + j0), len)
                };

                if let Some(m) = mask {
                    let base_m = m.inner.offset(0) + m.outer.offset(o);
                    if m.axis_stride == 0 {
                        if m.data[base_m] {
                            chunk_vjp_apply(
                                cy,
                                cdy,
                                cdx,
                                stat,
                                log,
                                exp_buf.as_deref_mut().map(|b| &mut b[..len]),
                            );
                        } else {
                            for slot in cdx.iter_mut() {
                                slot.write(T::ZERO);
                            }
                        }
                        continue;
                    }
                    if m.axis_stride == 1 {
                        let cm = &m.data[base_m + j0..base_m + j1];
                        if log {
                            let ebuf = &mut exp_buf.as_deref_mut().expect("log VJP scratch")[..len];
                            T::exp_slice(cy, ebuf);
                            // SAFETY: `exp_slice` initialized every slot in `ebuf`.
                            let ebuf = unsafe { assume_init_slice_mut(ebuf) };
                            for (((dst, &g), &ey), &kept) in
                                cdx.iter_mut().zip(cdy).zip(ebuf.iter()).zip(cm.iter())
                            {
                                let val = if kept {
                                    g.sub(ey.mul(T::from_f64(stat)))
                                } else {
                                    T::ZERO
                                };
                                dst.write(val);
                            }
                        } else {
                            for (((dst, &yv), &g), &kept) in
                                cdx.iter_mut().zip(cy).zip(cdy).zip(cm.iter())
                            {
                                let val = if kept {
                                    yv.mul(g.sub(T::from_f64(stat)))
                                } else {
                                    T::ZERO
                                };
                                dst.write(val);
                            }
                        }
                        continue;
                    }
                    if log {
                        let ebuf = &mut exp_buf.as_deref_mut().expect("log VJP scratch")[..len];
                        T::exp_slice(cy, ebuf);
                        // SAFETY: `exp_slice` initialized every slot in `ebuf`.
                        let ebuf = unsafe { assume_init_slice_mut(ebuf) };
                        for (k, ((dst, &g), &ey)) in
                            cdx.iter_mut().zip(cdy).zip(ebuf.iter()).enumerate()
                        {
                            let val = if m.data[base_m + (j0 + k) * m.axis_stride] {
                                g.sub(ey.mul(T::from_f64(stat)))
                            } else {
                                T::ZERO
                            };
                            dst.write(val);
                        }
                    } else {
                        for (k, ((dst, &yv), &g)) in cdx.iter_mut().zip(cy).zip(cdy).enumerate() {
                            let val = if m.data[base_m + (j0 + k) * m.axis_stride] {
                                yv.mul(g.sub(T::from_f64(stat)))
                            } else {
                                T::ZERO
                            };
                            dst.write(val);
                        }
                    }
                } else {
                    chunk_vjp_apply(
                        cy,
                        cdy,
                        cdx,
                        stat,
                        log,
                        exp_buf.as_deref_mut().map(|b| &mut b[..len]),
                    );
                }
            }
        });
    })
}

#[inline]
fn chunk_vjp_reduce<T: SoftmaxFloat>(cy: &[T], cdy: &[T], log: bool) -> f64 {
    if log {
        sum_slice_lanes(cdy)
    } else {
        dot_slice_lanes(cy, cdy)
    }
}

#[inline]
fn chunk_vjp_apply<T: SoftmaxFloat>(
    cy: &[T],
    cdy: &[T],
    cdx: &mut [MaybeUninit<T>],
    stat: f64,
    log: bool,
    exp_buf: Option<&mut [MaybeUninit<T>]>,
) {
    if log {
        let ebuf = exp_buf.expect("log VJP scratch");
        T::exp_slice(cy, ebuf);
        // SAFETY: `exp_slice` initialized every slot in `ebuf`.
        let ebuf = unsafe { assume_init_slice_mut(ebuf) };
        for ((dst, &g), &ey) in cdx.iter_mut().zip(cdy).zip(ebuf.iter()) {
            dst.write(g.sub(ey.mul(T::from_f64(stat))));
        }
    } else {
        for ((dst, &yv), &g) in cdx.iter_mut().zip(cy).zip(cdy) {
            dst.write(yv.mul(g.sub(T::from_f64(stat))));
        }
    }
}

/// Tiled VJP (`inner > 1`) for any non-axis-0 (including trailing axis), `log`, and `masked`.
#[allow(clippy::too_many_arguments)]
fn softmax_vjp_tiled<T: SoftmaxFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    axis_shape: AxisShape,
    y: &[T],
    dy: &[T],
    mask: Option<&MaskRef<'_>>,
    log: bool,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let AxisShape {
        inner,
        axis_len,
        outer: _,
    } = axis_shape;
    let class = if log {
        KernelClass::Transcendental
    } else {
        KernelClass::Map
    };
    let width = tree_width(&exec, class, y.len());
    let plan = plan_tiled_split(
        axis_shape,
        size_of::<T>(),
        width.get(),
        exec.budget().get(),
        SOFTMAX_ROW_BYTES / size_of::<T>(),
    );
    let exec = exec.limit(width);

    let scratch_len = if log { plan.tasks * plan.block } else { 0 };
    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, scratch_len);
    let scratch_ptr = SendPtr(scratch.as_mut_slice().as_mut_ptr());
    let mut wide = PooledScratch::<f64>::acquire_zeroed(scratch.pool, plan.tasks * plan.block);
    let wide_ptr = SendPtr(wide.as_mut_slice().as_mut_ptr());

    fill_pooled(wide.pool, shape, |dx| {
        let dx_ptr = SendPtr(dx.as_mut_ptr());
        fan_out(plan.tasks, exec, |task| {
            // SAFETY: `task < plan.tasks`; each task owns a disjoint `plan.block` slice of the
            // f64 accumulator and (when `log`) the T exp scratch.
            let stat_buf = unsafe {
                core::slice::from_raw_parts_mut(
                    wide_ptr.as_ptr().add(task * plan.block),
                    plan.block,
                )
            };
            let exp_raw: &mut [T] = if log {
                unsafe {
                    core::slice::from_raw_parts_mut(
                        scratch_ptr.as_ptr().add(task * plan.block),
                        plan.block,
                    )
                }
            } else {
                &mut []
            };

            let first = task * plan.per_task;
            let last = (first + plan.per_task).min(plan.units);
            for unit in first..last {
                let slab = unit / plan.blocks;
                let block_idx = unit % plan.blocks;
                let col = block_idx * plan.block;
                let w = plan.block.min(inner - col);
                let base = slab * inner * axis_len + col;
                let stat = &mut stat_buf[..w];
                let outer_off = mask.map_or(0, |m| m.outer.offset(slab));

                // Pass 1: accumulate `dot = sum(y * dy)` (`log = false`) or `sum(dy)` (`log = true`).
                stat.fill(0.0);
                for j in 0..axis_len {
                    let at = base + j * inner;
                    let row_y = &y[at..at + w];
                    let row_dy = &dy[at..at + w];
                    if let Some(m) = mask {
                        let axis_off = j * m.axis_stride + outer_off;
                        match &m.inner {
                            MaskMap::Linear(1) => {
                                let row_m = &m.data[col + axis_off..col + axis_off + w];
                                if log {
                                    for ((sv, &g), &kept) in
                                        stat.iter_mut().zip(row_dy).zip(row_m.iter())
                                    {
                                        if kept {
                                            *sv += <T as Into<f64>>::into(g);
                                        }
                                    }
                                } else {
                                    for (((sv, &yv), &g), &kept) in
                                        stat.iter_mut().zip(row_y).zip(row_dy).zip(row_m.iter())
                                    {
                                        if kept {
                                            *sv += <T as Into<f64>>::into(yv)
                                                * <T as Into<f64>>::into(g);
                                        }
                                    }
                                }
                            }
                            MaskMap::Linear(0) => {
                                if m.data[axis_off] {
                                    if log {
                                        for (sv, &g) in stat.iter_mut().zip(row_dy) {
                                            *sv += <T as Into<f64>>::into(g);
                                        }
                                    } else {
                                        for ((sv, &yv), &g) in
                                            stat.iter_mut().zip(row_y).zip(row_dy)
                                        {
                                            *sv += <T as Into<f64>>::into(yv)
                                                * <T as Into<f64>>::into(g);
                                        }
                                    }
                                }
                            }
                            MaskMap::Linear(s) => {
                                if log {
                                    for (k, (sv, &g)) in stat.iter_mut().zip(row_dy).enumerate() {
                                        if m.data[(col + k) * s + axis_off] {
                                            *sv += <T as Into<f64>>::into(g);
                                        }
                                    }
                                } else {
                                    for (k, ((sv, &yv), &g)) in
                                        stat.iter_mut().zip(row_y).zip(row_dy).enumerate()
                                    {
                                        if m.data[(col + k) * s + axis_off] {
                                            *sv += <T as Into<f64>>::into(yv)
                                                * <T as Into<f64>>::into(g);
                                        }
                                    }
                                }
                            }
                            MaskMap::Table(table) => {
                                let t_slice = &table[col..col + w];
                                if log {
                                    for ((sv, &g), &ti) in
                                        stat.iter_mut().zip(row_dy).zip(t_slice.iter())
                                    {
                                        if m.data[ti + axis_off] {
                                            *sv += <T as Into<f64>>::into(g);
                                        }
                                    }
                                } else {
                                    for (((sv, &yv), &g), &ti) in
                                        stat.iter_mut().zip(row_y).zip(row_dy).zip(t_slice.iter())
                                    {
                                        if m.data[ti + axis_off] {
                                            *sv += <T as Into<f64>>::into(yv)
                                                * <T as Into<f64>>::into(g);
                                        }
                                    }
                                }
                            }
                        }
                    } else if log {
                        for (sv, &g) in stat.iter_mut().zip(row_dy) {
                            *sv += <T as Into<f64>>::into(g);
                        }
                    } else {
                        for ((sv, &yv), &g) in stat.iter_mut().zip(row_y).zip(row_dy) {
                            *sv += <T as Into<f64>>::into(yv) * <T as Into<f64>>::into(g);
                        }
                    }
                }

                // Pass 2: compute `dx` row by row, selecting exact `0.0` at masked positions.
                for j in 0..axis_len {
                    let at = base + j * inner;
                    let row_y = &y[at..at + w];
                    let row_dy = &dy[at..at + w];
                    // SAFETY: `(slab, col..col+w, j)` lies inside `dx` and units are disjoint.
                    let row_dx =
                        unsafe { core::slice::from_raw_parts_mut(dx_ptr.as_ptr().add(at), w) };

                    if log {
                        // SAFETY: `exp_raw` has length `plan.block >= w` and is valid for writes.
                        let ebuf = unsafe {
                            core::slice::from_raw_parts_mut(
                                exp_raw.as_mut_ptr().cast::<MaybeUninit<T>>(),
                                w,
                            )
                        };
                        T::exp_slice(row_y, ebuf);
                        // SAFETY: `exp_slice` initialized every slot in `ebuf`.
                        let ebuf = unsafe { assume_init_slice_mut(ebuf) };
                        if let Some(m) = mask {
                            let axis_off = j * m.axis_stride + outer_off;
                            match &m.inner {
                                MaskMap::Linear(1) => {
                                    let row_m = &m.data[col + axis_off..col + axis_off + w];
                                    for ((((dst, &g), &ey), &sv), &kept) in row_dx
                                        .iter_mut()
                                        .zip(row_dy)
                                        .zip(ebuf.iter())
                                        .zip(stat.iter())
                                        .zip(row_m.iter())
                                    {
                                        let val = if kept {
                                            g.sub(ey.mul(T::from_f64(sv)))
                                        } else {
                                            T::ZERO
                                        };
                                        dst.write(val);
                                    }
                                }
                                MaskMap::Linear(0) => {
                                    if m.data[axis_off] {
                                        for (((dst, &g), &ey), &sv) in row_dx
                                            .iter_mut()
                                            .zip(row_dy)
                                            .zip(ebuf.iter())
                                            .zip(stat.iter())
                                        {
                                            dst.write(g.sub(ey.mul(T::from_f64(sv))));
                                        }
                                    } else {
                                        for dst in row_dx.iter_mut() {
                                            dst.write(T::ZERO);
                                        }
                                    }
                                }
                                MaskMap::Linear(s) => {
                                    for (k, (((dst, &g), &ey), &sv)) in row_dx
                                        .iter_mut()
                                        .zip(row_dy)
                                        .zip(ebuf.iter())
                                        .zip(stat.iter())
                                        .enumerate()
                                    {
                                        let val = if m.data[(col + k) * s + axis_off] {
                                            g.sub(ey.mul(T::from_f64(sv)))
                                        } else {
                                            T::ZERO
                                        };
                                        dst.write(val);
                                    }
                                }
                                MaskMap::Table(table) => {
                                    let t_slice = &table[col..col + w];
                                    for ((((dst, &g), &ey), &sv), &ti) in row_dx
                                        .iter_mut()
                                        .zip(row_dy)
                                        .zip(ebuf.iter())
                                        .zip(stat.iter())
                                        .zip(t_slice.iter())
                                    {
                                        let val = if m.data[ti + axis_off] {
                                            g.sub(ey.mul(T::from_f64(sv)))
                                        } else {
                                            T::ZERO
                                        };
                                        dst.write(val);
                                    }
                                }
                            }
                        } else {
                            for (((dst, &g), &ey), &sv) in row_dx
                                .iter_mut()
                                .zip(row_dy)
                                .zip(ebuf.iter())
                                .zip(stat.iter())
                            {
                                dst.write(g.sub(ey.mul(T::from_f64(sv))));
                            }
                        }
                    } else if let Some(m) = mask {
                        let axis_off = j * m.axis_stride + outer_off;
                        match &m.inner {
                            MaskMap::Linear(1) => {
                                let row_m = &m.data[col + axis_off..col + axis_off + w];
                                for ((((dst, &yv), &g), &sv), &kept) in row_dx
                                    .iter_mut()
                                    .zip(row_y)
                                    .zip(row_dy)
                                    .zip(stat.iter())
                                    .zip(row_m.iter())
                                {
                                    let val = if kept {
                                        yv.mul(g.sub(T::from_f64(sv)))
                                    } else {
                                        T::ZERO
                                    };
                                    dst.write(val);
                                }
                            }
                            MaskMap::Linear(0) => {
                                if m.data[axis_off] {
                                    for (((dst, &yv), &g), &sv) in
                                        row_dx.iter_mut().zip(row_y).zip(row_dy).zip(stat.iter())
                                    {
                                        dst.write(yv.mul(g.sub(T::from_f64(sv))));
                                    }
                                } else {
                                    for dst in row_dx.iter_mut() {
                                        dst.write(T::ZERO);
                                    }
                                }
                            }
                            MaskMap::Linear(s) => {
                                for (k, (((dst, &yv), &g), &sv)) in row_dx
                                    .iter_mut()
                                    .zip(row_y)
                                    .zip(row_dy)
                                    .zip(stat.iter())
                                    .enumerate()
                                {
                                    let val = if m.data[(col + k) * s + axis_off] {
                                        yv.mul(g.sub(T::from_f64(sv)))
                                    } else {
                                        T::ZERO
                                    };
                                    dst.write(val);
                                }
                            }
                            MaskMap::Table(table) => {
                                let t_slice = &table[col..col + w];
                                for ((((dst, &yv), &g), &sv), &ti) in row_dx
                                    .iter_mut()
                                    .zip(row_y)
                                    .zip(row_dy)
                                    .zip(stat.iter())
                                    .zip(t_slice.iter())
                                {
                                    let val = if m.data[ti + axis_off] {
                                        yv.mul(g.sub(T::from_f64(sv)))
                                    } else {
                                        T::ZERO
                                    };
                                    dst.write(val);
                                }
                            }
                        }
                    } else {
                        for (((dst, &yv), &g), &sv) in
                            row_dx.iter_mut().zip(row_y).zip(row_dy).zip(stat.iter())
                        {
                            dst.write(yv.mul(g.sub(T::from_f64(sv))));
                        }
                    }
                }
            }
        });
    })
}
#[cfg(test)]
mod tests;
