//! Fused CPU `NormRow` kernels (`layer_norm` / `rms_norm`) over any axis.
//!
//! The input is read as a compact column-major `[inner, axis_len, outer]` slice
//! (`inner = prod(shape[..axis])`, `outer = prod(shape[axis + 1..])`); non-compact views
//! are materialized once into the engine's [`BufferPool`].
//!
//! - **Forward**: `center` (layer_norm) computes `mean = sum(x) / n`, the biased
//!   variance of the centered row, `inv = 1 / sqrt(var + eps)` and
//!   `y = ((x - mean) * inv) * w + b`; `!center` (rms_norm) computes
//!   `inv = 1 / sqrt(sum(x^2) / n + eps)` and `y = (x * inv) * w + b`. The per-row
//!   statistics are optional outputs (`emit_stats`) for the VJPs.
//! - **`vjp_input`**: `g = dy * w`, `xhat = (x - mean) * inv` (or `x * inv`),
//!   `dx = inv * (g - sum(g) / n - xhat * sum(g * xhat) / n)` (no `sum(g)` term for rms).
//! - **`vjp_params`**: `dw[j] = sum(dy * xhat)`, `db[j] = sum(dy)` over every
//!   `(i, o)`, reduced in fixed cells (a function of the shape alone, see [`ParamCells`]) whose
//!   sums combine in ascending order. A gradient that is not requested is not computed.
//!
//! # Schedules
//!
//! - `inner == 1` (contiguous axis): one task owns whole rows; each row is reduced with
//!   eight fixed lane accumulators, so the summation order depends on the row length only.
//! - `inner > 1` (strided axis): column blocks of the tiled softmax split, accumulated in
//!   ascending axis order across the contiguous `inner` dimension (no transpose).
//!
//! # Long-row policy
//!
//! A contiguous row above `SHORT_ROW_BYTES` (32 KiB) is always reduced in chunks of
//! `LONG_ROW_CHUNK_ELEMS` elements whose lane sums merge in ascending order, at every thread
//! count. The passes stay the exact ones (layer_norm: mean, squares, write; rms_norm: squares,
//! write), each reading the row again from memory. When there are too few rows to occupy the
//! engine's threads, tasks own single chunks instead of whole rows; the bits are the same.
//!
//! Every reduction order is a function of the shape, so outputs are bitwise invariant
//! across thread counts. Task bodies run inside one runtime SIMD dispatch each, with fixed
//! lanes and no fused multiply-add, so they are also invariant across SIMD levels. All
//! fan-out goes through the caller's [`Exec`] token.

use std::mem::MaybeUninit;
use std::ops::{Add, Div, Mul, Range, Sub};

use strided_basic::execution::{tree_width, KernelClass, SendPtr};
use strided_nn::AxisShape;
use tenferro_cpu_basic::PooledUninitOutput;
use tenferro_tensor::backend::{NormRowForward, NormRowParamGrads, NormRowParams, NormRowStats};
use tenferro_tensor::{DType, Error, Tensor, TensorRead, TensorScalar};
use threadteam::Exec;

use crate::activation::fill_pooled;
use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::materialize_tensor_read;
use crate::softmax::{
    assume_init_slice_mut, empty_tensor, fan_out_simd, is_long_contiguous_row, plan_tiled_split,
    split_axis_shape, validate_axis, PooledScratch, TaskBody, TiledSplit, LONG_ROW_CHUNK_ELEMS,
    MIN_BLOCK,
};

/// Lane accumulators of the contiguous row reductions.
const LANES: usize = 8;

/// Elements per fixed `vjp_params` row chunk (shape-only, so thread-count invariant).
const PARAMS_CHUNK_ELEMS: usize = 1 << 16;

/// Axis length from which `vjp_params` cells hold one slab, so that the gradients accumulate in
/// place instead of in per-cell partials (which would grow with the input).
const PARAMS_LONG_AXIS: usize = 4096;

/// Real float scalar operations for `NormRow`.
pub(crate) trait NormFloat:
    Copy
    + Send
    + Sync
    + PoolScalar
    + TensorScalar
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    fn from_f64(value: f64) -> Self;
    fn sqrt(self) -> Self;
}

impl NormFloat for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value as Self
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
}

impl NormFloat for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    #[inline(always)]
    fn from_f64(value: f64) -> Self {
        value
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
}

/// `sum(f(x))` with [`LANES`] fixed accumulators and a fixed pairwise combine.
#[inline(always)]
fn lane_sum<T: NormFloat>(xs: &[T], f: impl Fn(T) -> T) -> T {
    let (chunks, tail) = xs.as_chunks::<LANES>();
    let mut acc = [T::ZERO; LANES];
    for chunk in chunks {
        for k in 0..LANES {
            acc[k] = acc[k] + f(chunk[k]);
        }
    }
    for (k, &v) in tail.iter().enumerate() {
        acc[k] = acc[k] + f(v);
    }
    combine_lanes(acc)
}

/// The two [`LANES`]-lane sums of `f(x, g)` with `g = dy * w` (or `dy`), in one pass and in the
/// order of [`lane_sum`].
#[inline(always)]
fn lane_sum_pair<T: NormFloat>(
    xs: &[T],
    dys: &[T],
    ws: Option<&[T]>,
    f: impl Fn(T, T) -> (T, T),
) -> (T, T) {
    let mut acc = ([T::ZERO; LANES], [T::ZERO; LANES]);
    let (xc, xt) = xs.as_chunks::<LANES>();
    let (gc, gt) = dys.as_chunks::<LANES>();
    match ws {
        Some(ws) => {
            let (wc, wt) = ws.as_chunks::<LANES>();
            for ((x, g), w) in xc.iter().zip(gc).zip(wc) {
                add_pair(&mut acc, |k| f(x[k], g[k] * w[k]));
            }
            for (k, ((&x, &g), &w)) in xt.iter().zip(gt).zip(wt).enumerate() {
                let (a, b) = f(x, g * w);
                acc.0[k] = acc.0[k] + a;
                acc.1[k] = acc.1[k] + b;
            }
        }
        None => {
            for (x, g) in xc.iter().zip(gc) {
                add_pair(&mut acc, |k| f(x[k], g[k]));
            }
            for (k, (&x, &g)) in xt.iter().zip(gt).enumerate() {
                let (a, b) = f(x, g);
                acc.0[k] = acc.0[k] + a;
                acc.1[k] = acc.1[k] + b;
            }
        }
    }
    (combine_lanes(acc.0), combine_lanes(acc.1))
}

/// Add one lane group to both accumulators.
#[inline(always)]
fn add_pair<T: NormFloat>(acc: &mut ([T; LANES], [T; LANES]), f: impl Fn(usize) -> (T, T)) {
    for k in 0..LANES {
        let (a, b) = f(k);
        acc.0[k] = acc.0[k] + a;
        acc.1[k] = acc.1[k] + b;
    }
}

#[inline(always)]
fn combine_lanes<T: NormFloat>(a: [T; LANES]) -> T {
    ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
}

/// Compact typed view of a read, materialized into pooled storage when not compact.
struct Compact<'r> {
    read: TensorRead<'r>,
    owned: Option<Tensor>,
}

impl<'r> Compact<'r> {
    fn new<T: NormFloat>(
        buffers: &mut BufferPool,
        op: &'static str,
        read: TensorRead<'r>,
        exec: Exec<'_>,
    ) -> crate::Result<Self> {
        let owned = if read.as_slice::<T>().is_ok() {
            None
        } else {
            Some(materialize_tensor_read(buffers, op, read.clone(), exec)?)
        };
        Ok(Self { read, owned })
    }

    fn slice<T: NormFloat>(&self) -> crate::Result<&[T]> {
        match &self.owned {
            Some(tensor) => tensor.as_slice::<T>(),
            None => self.read.as_slice::<T>(),
        }
    }
}

fn real_float(dtype: DType) -> bool {
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => true,
        #[cfg(feature = "dtype-f64")]
        DType::F64 => true,
        _ => false,
    }
}

/// Whether `param` is a same-dtype rank-1 vector of length `n`.
fn is_affine(param: Option<&TensorRead<'_>>, dtype: DType, n: usize) -> bool {
    param.is_none_or(|p| p.dtype() == dtype && p.shape() == [n])
}

fn reduced_shape(shape: &[usize], axis: usize) -> Vec<usize> {
    let mut out = shape.to_vec();
    out.remove(axis);
    out
}

/// An uninitialized pooled output when `want`.
fn optional_output<T: NormFloat>(
    buffers: &BufferPool,
    shape: &[usize],
    want: bool,
) -> crate::Result<Option<PooledUninitOutput<T>>> {
    want.then(|| PooledUninitOutput::<T>::new(buffers, shape.to_vec()))
        .transpose()
}

fn uninit_ptr<T: NormFloat>(out: &mut PooledUninitOutput<T>) -> SendPtr<MaybeUninit<T>> {
    SendPtr(out.as_uninit_slice_mut().as_mut_ptr())
}

/// Finish an output of [`optional_output`].
///
/// # Safety
/// Every element of `out` must have been written.
unsafe fn finish_output<T: NormFloat>(
    out: Option<PooledUninitOutput<T>>,
) -> crate::Result<Option<Tensor>> {
    // SAFETY: the caller wrote every element.
    out.map(|out| unsafe { out.assume_init_recycled() }.map(Tensor::from_typed::<T>))
        .transpose()
}

/// The contiguous (`inner == 1`) schedule of one call.
///
/// `chunk` and `per_row` depend on the row length and dtype alone and fix the summation order: a
/// row statistic is the ascending sum of the lane sums of its chunks. A short row is one chunk.
/// Whether tasks own whole rows or single chunks (`by_chunk`) changes no bit of the result.
#[derive(Clone, Copy)]
struct RowPlan {
    n: usize,
    chunk: usize,
    per_row: usize,
    by_chunk: bool,
    /// Rows, or chunks when `by_chunk`.
    units: usize,
    per_task: usize,
    tasks: usize,
}

impl RowPlan {
    fn new<T>(shape: AxisShape, width: usize) -> Self {
        let (n, rows) = (shape.axis_len, shape.outer);
        let chunk = if is_long_contiguous_row::<T>(n) {
            LONG_ROW_CHUNK_ELEMS
        } else {
            n
        };
        let per_row = n.div_ceil(chunk);
        // Whole rows balance once every task has several; below that, long rows are cut.
        let by_chunk = width > 1 && per_row > 1 && rows < 4 * width;
        let units = if by_chunk { rows * per_row } else { rows };
        let per_task = units.div_ceil(width.min(units).max(1));
        Self {
            n,
            chunk,
            per_row,
            by_chunk,
            units,
            per_task,
            tasks: units.div_ceil(per_task),
        }
    }

    /// Partial statistics per call: one slot per chunk when tasks own chunks.
    fn partials(&self) -> usize {
        if self.by_chunk {
            self.units
        } else {
            0
        }
    }

    #[inline(always)]
    fn units_of(&self, task: usize) -> Range<usize> {
        let start = task * self.per_task;
        start..(start + self.per_task).min(self.units)
    }

    /// Element range of chunk `c` within its row.
    #[inline(always)]
    fn chunk_range(&self, c: usize) -> Range<usize> {
        c * self.chunk..((c + 1) * self.chunk).min(self.n)
    }

    /// Row and element range (within the row) of chunk unit `unit`.
    #[inline(always)]
    fn chunk_unit(&self, unit: usize) -> (usize, Range<usize>) {
        (unit / self.per_row, self.chunk_range(unit % self.per_row))
    }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

/// Fused CPU `NormRow` forward. `Ok(None)` declines arguments that the shared composite
/// must reject (non-real dtype, invalid axis or `eps`, mismatched affine parameters), so
/// its validation error stays the only one.
pub(crate) fn norm_row_read_with_pool(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    weight: Option<TensorRead<'_>>,
    bias: Option<TensorRead<'_>>,
    params: NormRowParams,
    exec: Exec<'_>,
) -> crate::Result<Option<NormRowForward>> {
    let dtype = input.dtype();
    let shape = input.shape().to_vec();
    if !real_float(dtype)
        || params.axis >= shape.len()
        || !params.eps.is_finite()
        || params.eps < 0.0
        || !is_affine(weight.as_ref(), dtype, shape[params.axis])
        || !is_affine(bias.as_ref(), dtype, shape[params.axis])
    {
        return Ok(None);
    }
    crate::count_norm_row_kernel_entry();
    match dtype {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {
            forward_typed::<f32>(buffers, &shape, input, weight, bias, params, exec).map(Some)
        }
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {
            forward_typed::<f64>(buffers, &shape, input, weight, bias, params, exec).map(Some)
        }
        _ => Ok(None),
    }
}

/// Shared per-call arguments of the forward schedules.
#[derive(Clone, Copy)]
struct Forward<'a, T> {
    x: &'a [T],
    w: Option<&'a [T]>,
    b: Option<&'a [T]>,
    eps: T,
    n: T,
    shape: AxisShape,
    out: SendPtr<MaybeUninit<T>>,
    /// Row means, indexed by `i + inner * o`; present exactly when the norm is centered.
    mean: Option<SendPtr<MaybeUninit<T>>>,
    /// Row scales, indexed like `mean`.
    inv: SendPtr<MaybeUninit<T>>,
}

fn forward_typed<T: NormFloat>(
    buffers: &mut BufferPool,
    shape: &[usize],
    input: TensorRead<'_>,
    weight: Option<TensorRead<'_>>,
    bias: Option<TensorRead<'_>>,
    params: NormRowParams,
    mut exec: Exec<'_>,
) -> crate::Result<NormRowForward> {
    const OP: &str = "norm_row";
    let NormRowParams {
        axis,
        eps,
        center,
        emit_stats,
    } = params;
    let axis_shape = split_axis_shape(shape, axis);
    let rows = axis_shape.inner * axis_shape.outer;
    let stats_shape = reduced_shape(shape, axis);
    if axis_shape.axis_len == 0 || rows == 0 {
        let output = empty_tensor::<T>(buffers, shape)?;
        let zeros = |buffers: &BufferPool| {
            fill_pooled::<T>(buffers, &stats_shape, |out| {
                out.fill(MaybeUninit::new(T::ZERO));
            })
        };
        let mean = (emit_stats && center).then(|| zeros(buffers)).transpose()?;
        let inv = emit_stats.then(|| zeros(buffers)).transpose()?;
        return Ok(NormRowForward { output, mean, inv });
    }

    let x = Compact::new::<T>(buffers, OP, input, exec.reborrow())?;
    let w = weight
        .map(|w| Compact::new::<T>(buffers, OP, w, exec.reborrow()))
        .transpose()?;
    let b = bias
        .map(|b| Compact::new::<T>(buffers, OP, b, exec.reborrow()))
        .transpose()?;
    let x = x.slice::<T>()?;
    let w = w.as_ref().map(Compact::slice::<T>).transpose()?;
    let b = b.as_ref().map(Compact::slice::<T>).transpose()?;

    let width = tree_width(&exec, KernelClass::Reduce, x.len());
    let exec = exec.limit(width);
    let plan = RowPlan::new::<T>(axis_shape, width.get());
    let partials = if axis_shape.inner == 1 {
        plan.partials()
    } else {
        0
    };
    // Statistics nobody reads live in scratch: `[inv; rows]`, then `[mean; rows]` when centered.
    let own_stats = match (emit_stats, center) {
        (true, _) => 0,
        (false, false) => rows,
        (false, true) => 2 * rows,
    };
    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, partials + own_stats);
    let pool = &*scratch.pool;
    let (partials, own) = scratch.buf.split_at_mut(partials);
    let mut mean_out = optional_output::<T>(pool, &stats_shape, emit_stats && center)?;
    let mut inv_out = optional_output::<T>(pool, &stats_shape, emit_stats)?;
    let own = own.as_mut_ptr().cast::<MaybeUninit<T>>();
    let inv = inv_out.as_mut().map_or(SendPtr(own), uninit_ptr);
    let mean = center.then(|| match mean_out.as_mut() {
        Some(out) => uninit_ptr(out),
        // SAFETY: without `emit_stats` a centered call owns `2 * rows` scratch slots.
        None => SendPtr(unsafe { own.add(rows) }),
    });
    let output = fill_pooled::<T>(pool, shape, |out| {
        let args = Forward {
            x,
            w,
            b,
            eps: T::from_f64(eps),
            n: T::from_f64(axis_shape.axis_len as f64),
            shape: axis_shape,
            out: SendPtr(out.as_mut_ptr()),
            mean,
            inv,
        };
        if axis_shape.inner > 1 {
            let split = plan_tiled_split(
                axis_shape,
                size_of::<T>(),
                width.get(),
                exec.budget().get(),
                MIN_BLOCK,
            );
            fan_out_simd(split.tasks, exec, ForwardTiled { args, split });
        } else if plan.by_chunk {
            forward_long_rows(args, plan, partials, exec);
        } else {
            fan_out_simd(plan.tasks, exec, ForwardRows { args, plan });
        }
    })?;
    // SAFETY: every schedule writes the statistics of every row.
    let (mean, inv) = unsafe { (finish_output(mean_out)?, finish_output(inv_out)?) };
    Ok(NormRowForward { output, mean, inv })
}

/// Write one normalized run (`dst[j]` for `src[j]`) with the optional affine parameters.
#[inline(always)]
fn write_run<T: NormFloat>(
    src: &[T],
    w: Option<&[T]>,
    b: Option<&[T]>,
    dst: &mut [MaybeUninit<T>],
    norm: impl Fn(T) -> T,
) {
    match (w, b) {
        (None, None) => {
            for (d, &v) in dst.iter_mut().zip(src) {
                *d = MaybeUninit::new(norm(v));
            }
        }
        (Some(w), None) => {
            for ((d, &v), &wj) in dst.iter_mut().zip(src).zip(w) {
                *d = MaybeUninit::new(norm(v) * wj);
            }
        }
        (None, Some(b)) => {
            for ((d, &v), &bj) in dst.iter_mut().zip(src).zip(b) {
                *d = MaybeUninit::new(norm(v) + bj);
            }
        }
        (Some(w), Some(b)) => {
            for (((d, &v), &wj), &bj) in dst.iter_mut().zip(src).zip(w).zip(b) {
                *d = MaybeUninit::new(norm(v) * wj + bj);
            }
        }
    }
}

impl<T: NormFloat> Forward<'_, T> {
    /// `1 / sqrt(ss / n + eps)`.
    #[inline(always)]
    fn scale(&self, ss: T) -> T {
        T::ONE / (ss / self.n + self.eps).sqrt()
    }

    /// Write elements `range` of contiguous row `r`.
    ///
    /// # Safety
    /// The caller owns those elements of `out`.
    #[inline(always)]
    unsafe fn write_row(&self, r: usize, range: Range<usize>, mean: Option<T>, inv: T) {
        let start = r * self.shape.axis_len + range.start;
        let src = &self.x[start..start + range.len()];
        let w = self.w.map(|w| &w[range.clone()]);
        let b = self.b.map(|b| &b[range.clone()]);
        // SAFETY: the caller owns `range` of row `r`.
        let dst =
            unsafe { core::slice::from_raw_parts_mut(self.out.as_ptr().add(start), range.len()) };
        match mean {
            Some(m) => write_run(src, w, b, dst, |v| (v - m) * inv),
            None => write_run(src, w, b, dst, |v| v * inv),
        }
    }
}

/// Lane sum of the squares of `src`, centered on `mean` when present.
#[inline(always)]
fn square_sum<T: NormFloat>(src: &[T], mean: Option<T>) -> T {
    match mean {
        Some(m) => lane_sum(src, |v| {
            let d = v - m;
            d * d
        }),
        None => lane_sum(src, |v| v * v),
    }
}

/// Contiguous forward, whole rows per task.
#[derive(Clone, Copy)]
struct ForwardRows<'a, T> {
    args: Forward<'a, T>,
    plan: RowPlan,
}

impl<T: NormFloat> TaskBody for ForwardRows<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self { args, plan } = self;
        for r in plan.units_of(task) {
            let row = &args.x[r * plan.n..(r + 1) * plan.n];
            let mean = args.mean.map(|slot| {
                let mut sum = T::ZERO;
                for c in 0..plan.per_row {
                    sum = sum + lane_sum(&row[plan.chunk_range(c)], |v| v);
                }
                let mean = sum / args.n;
                // SAFETY: rows partition across tasks; slot `r` belongs to this one.
                unsafe { slot.as_ptr().add(r).write(MaybeUninit::new(mean)) };
                mean
            });
            let mut ss = T::ZERO;
            for c in 0..plan.per_row {
                ss = ss + square_sum(&row[plan.chunk_range(c)], mean);
            }
            let inv = args.scale(ss);
            // SAFETY: as above, for slot `r` and the elements of row `r`.
            unsafe {
                args.inv.as_ptr().add(r).write(MaybeUninit::new(inv));
                args.write_row(r, 0..plan.n, mean, inv);
            }
        }
    }
}

/// One pass of [`forward_long_rows`].
#[derive(Clone, Copy)]
enum LongPass {
    Sum,
    Squares,
    Write,
}

/// Contiguous forward, single chunks of long rows per task.
#[derive(Clone, Copy)]
struct ForwardChunks<'a, T> {
    args: Forward<'a, T>,
    plan: RowPlan,
    partials: SendPtr<T>,
    pass: LongPass,
}

impl<T: NormFloat> TaskBody for ForwardChunks<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self {
            args,
            plan,
            partials,
            pass,
        } = self;
        for unit in plan.units_of(task) {
            let (r, range) = plan.chunk_unit(unit);
            let src = &args.x[r * plan.n + range.start..r * plan.n + range.end];
            // SAFETY: the passes run one after the other. Each one reads only the statistics the
            // earlier passes wrote for every row, and writes only what chunk `unit` owns: its
            // partial slot, or its elements of `out`.
            unsafe {
                let mean = || args.mean.map(|m| m.as_ptr().add(r).read().assume_init());
                match pass {
                    LongPass::Sum => *partials.as_ptr().add(unit) = lane_sum(src, |v| v),
                    LongPass::Squares => {
                        *partials.as_ptr().add(unit) = square_sum(src, mean());
                    }
                    LongPass::Write => {
                        let inv = args.inv.as_ptr().add(r).read().assume_init();
                        args.write_row(r, range, mean(), inv);
                    }
                }
            }
        }
    }
}

/// Long rows cut across tasks: each pass fans out over the chunks of every row, and the partial
/// sums of a row merge in ascending chunk order on the calling thread.
fn forward_long_rows<T: NormFloat>(
    args: Forward<'_, T>,
    plan: RowPlan,
    partials: &mut [T],
    mut exec: Exec<'_>,
) {
    let body = |partials: &mut [T], pass| ForwardChunks {
        args,
        plan,
        partials: SendPtr(partials.as_mut_ptr()),
        pass,
    };
    let merged = |parts: &[T]| parts.iter().fold(T::ZERO, |acc, &p| acc + p);
    if let Some(mean) = args.mean {
        fan_out_simd(plan.tasks, exec.reborrow(), body(partials, LongPass::Sum));
        for (r, parts) in partials.chunks_exact(plan.per_row).enumerate() {
            let value = MaybeUninit::new(merged(parts) / args.n);
            // SAFETY: `r < rows`, and no task runs between the passes.
            unsafe { mean.as_ptr().add(r).write(value) };
        }
    }
    fan_out_simd(
        plan.tasks,
        exec.reborrow(),
        body(partials, LongPass::Squares),
    );
    for (r, parts) in partials.chunks_exact(plan.per_row).enumerate() {
        let value = MaybeUninit::new(args.scale(merged(parts)));
        // SAFETY: as above.
        unsafe { args.inv.as_ptr().add(r).write(value) };
    }
    fan_out_simd(plan.tasks, exec, body(partials, LongPass::Write));
}

/// Tiled forward: column blocks across `inner`.
#[derive(Clone, Copy)]
struct ForwardTiled<'a, T> {
    args: Forward<'a, T>,
    split: TiledSplit,
}

/// Zero `len` uninitialized slots at `ptr` and borrow them.
///
/// # Safety
/// The slots are in bounds and nobody else accesses them for `'a`.
#[inline(always)]
unsafe fn zeroed_slots<'a, T: NormFloat>(ptr: *mut MaybeUninit<T>, len: usize) -> &'a mut [T] {
    // SAFETY: in bounds and exclusive by the caller's contract; `fill` initializes every slot.
    unsafe {
        let slots = core::slice::from_raw_parts_mut(ptr, len);
        slots.fill(MaybeUninit::new(T::ZERO));
        assume_init_slice_mut(slots)
    }
}

impl<T: NormFloat> TaskBody for ForwardTiled<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self { args, split } = self;
        let AxisShape {
            inner, axis_len: n, ..
        } = args.shape;
        let u0 = task * split.per_task;
        for unit in u0..(u0 + split.per_task).min(split.units) {
            let o = unit / split.blocks;
            let i0 = (unit % split.blocks) * split.block;
            let bw = split.block.min(inner - i0);
            let base = o * inner * n + i0;
            let r0 = o * inner + i0;
            let col = |j: usize| &args.x[base + j * inner..base + j * inner + bw];
            // SAFETY: units partition the `(block, o)` pairs, so the statistics slots
            // `r0..r0 + bw` belong to this unit only.
            let (mean, inv) = unsafe {
                (
                    args.mean.map(|m| zeroed_slots(m.as_ptr().add(r0), bw)),
                    zeroed_slots(args.inv.as_ptr().add(r0), bw),
                )
            };
            let mean = mean.map(|mean| {
                for j in 0..n {
                    for (m, &v) in mean.iter_mut().zip(col(j)) {
                        *m = *m + v;
                    }
                }
                for m in mean.iter_mut() {
                    *m = *m / args.n;
                }
                &*mean
            });
            // contraction-kernel-ok: (centered) sum of squares for the row scale, a per-column reduction fused into the NormRow pass, not a contraction.
            for j in 0..n {
                match mean {
                    Some(mean) => {
                        for ((s, &m), &v) in inv.iter_mut().zip(mean).zip(col(j)) {
                            let d = v - m;
                            *s = *s + d * d;
                        }
                    }
                    None => {
                        for (s, &v) in inv.iter_mut().zip(col(j)) {
                            *s = *s + v * v;
                        }
                    }
                }
            }
            for s in inv.iter_mut() {
                *s = args.scale(*s);
            }
            for j in 0..n {
                // SAFETY: the `bw` elements at `base + j * inner` belong to this unit only.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(args.out.as_ptr().add(base + j * inner), bw)
                };
                match (args.w.map(|w| w[j]), args.b.map(|b| b[j])) {
                    (None, None) => write_col(col(j), mean, inv, dst, |y| y),
                    (Some(w), None) => write_col(col(j), mean, inv, dst, |y| y * w),
                    (None, Some(b)) => write_col(col(j), mean, inv, dst, |y| y + b),
                    (Some(w), Some(b)) => write_col(col(j), mean, inv, dst, |y| y * w + b),
                }
            }
        }
    }
}

/// Write one normalized cross-row run (`src[i]` belongs to row `i`).
#[inline(always)]
fn write_col<T: NormFloat>(
    src: &[T],
    mean: Option<&[T]>,
    inv: &[T],
    dst: &mut [MaybeUninit<T>],
    affine: impl Fn(T) -> T,
) {
    match mean {
        Some(mean) => {
            for (((d, &v), &m), &s) in dst.iter_mut().zip(src).zip(mean).zip(inv) {
                *d = MaybeUninit::new(affine((v - m) * s));
            }
        }
        None => {
            for ((d, &v), &s) in dst.iter_mut().zip(src).zip(inv) {
                *d = MaybeUninit::new(affine(v * s));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// VJP
// ---------------------------------------------------------------------------

/// Typed operands shared by both VJPs, validated against `[inner, axis_len, outer]`.
struct VjpOperands<'r> {
    shape: Vec<usize>,
    axis_shape: AxisShape,
    x: Compact<'r>,
    dy: Compact<'r>,
    mean: Option<Compact<'r>>,
    inv: Compact<'r>,
}

fn vjp_operands<'r, T: NormFloat>(
    buffers: &mut BufferPool,
    op: &'static str,
    input: TensorRead<'r>,
    stats: NormRowStats<'r>,
    cotangent: TensorRead<'r>,
    axis: usize,
    mut exec: Exec<'_>,
) -> crate::Result<VjpOperands<'r>> {
    let shape = input.shape().to_vec();
    validate_axis(op, axis, shape.len())?;
    let dtype = input.dtype();
    if cotangent.shape() != shape.as_slice() {
        return Err(Error::shape_mismatch(op, shape, cotangent.shape().to_vec()));
    }
    let axis_shape = split_axis_shape(&shape, axis);
    let rows = axis_shape.inner * axis_shape.outer;
    for read in [Some(&cotangent), stats.mean.as_ref(), Some(&stats.inv)]
        .into_iter()
        .flatten()
    {
        if read.dtype() != dtype {
            return Err(Error::dtype_mismatch(op, dtype, read.dtype()));
        }
    }
    for read in [stats.mean.as_ref(), Some(&stats.inv)]
        .into_iter()
        .flatten()
    {
        if read.shape().iter().product::<usize>() != rows {
            return Err(Error::shape_mismatch(
                op,
                reduced_shape(&shape, axis),
                read.shape().to_vec(),
            ));
        }
    }
    Ok(VjpOperands {
        x: Compact::new::<T>(buffers, op, input, exec.reborrow())?,
        dy: Compact::new::<T>(buffers, op, cotangent, exec.reborrow())?,
        mean: stats
            .mean
            .map(|m| Compact::new::<T>(buffers, op, m, exec.reborrow()))
            .transpose()?,
        inv: Compact::new::<T>(buffers, op, stats.inv, exec.reborrow())?,
        shape,
        axis_shape,
    })
}

/// Fused CPU `NormRow` input VJP. `Ok(None)` for non-real dtypes.
pub(crate) fn norm_row_vjp_input_read_with_pool(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    stats: NormRowStats<'_>,
    weight: Option<TensorRead<'_>>,
    cotangent: TensorRead<'_>,
    axis: usize,
    exec: Exec<'_>,
) -> crate::Result<Option<Tensor>> {
    if !real_float(input.dtype()) {
        return Ok(None);
    }
    crate::count_norm_row_kernel_entry();
    match input.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {
            vjp_input_typed::<f32>(buffers, input, stats, weight, cotangent, axis, exec).map(Some)
        }
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {
            vjp_input_typed::<f64>(buffers, input, stats, weight, cotangent, axis, exec).map(Some)
        }
        _ => Ok(None),
    }
}

/// Typed slices of one input-VJP call.
#[derive(Clone, Copy)]
struct VjpInput<'a, T> {
    x: &'a [T],
    dy: &'a [T],
    mean: Option<&'a [T]>,
    inv: &'a [T],
    w: Option<&'a [T]>,
    n: T,
    shape: AxisShape,
    out: SendPtr<MaybeUninit<T>>,
}

fn vjp_input_typed<T: NormFloat>(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    stats: NormRowStats<'_>,
    weight: Option<TensorRead<'_>>,
    cotangent: TensorRead<'_>,
    axis: usize,
    mut exec: Exec<'_>,
) -> crate::Result<Tensor> {
    const OP: &str = "norm_row_vjp_input";
    let ops = vjp_operands::<T>(buffers, OP, input, stats, cotangent, axis, exec.reborrow())?;
    let shape = ops.axis_shape;
    let n = shape.axis_len;
    if let Some(w) = &weight {
        if w.dtype() != T::dtype() {
            return Err(Error::dtype_mismatch(OP, T::dtype(), w.dtype()));
        }
        if w.shape() != [n] {
            return Err(Error::shape_mismatch(OP, vec![n], w.shape().to_vec()));
        }
    }
    if n == 0 || shape.inner * shape.outer == 0 {
        return empty_tensor::<T>(buffers, &ops.shape);
    }
    let w = weight
        .map(|w| Compact::new::<T>(buffers, OP, w, exec.reborrow()))
        .transpose()?;
    let x = ops.x.slice::<T>()?;
    let dy = ops.dy.slice::<T>()?;
    let mean = ops.mean.as_ref().map(Compact::slice::<T>).transpose()?;
    let inv = ops.inv.slice::<T>()?;
    let w = w.as_ref().map(Compact::slice::<T>).transpose()?;
    let args = |out: &mut [MaybeUninit<T>]| VjpInput {
        x,
        dy,
        mean,
        inv,
        w,
        n: T::from_f64(n as f64),
        shape,
        out: SendPtr(out.as_mut_ptr()),
    };
    let width = tree_width(&exec, KernelClass::Reduce, x.len());
    let exec = exec.limit(width);
    if shape.inner == 1 {
        let plan = RowPlan::new::<T>(shape, width.get());
        // `[sum(g); chunks]`, then `[sum(g * xhat); chunks]`.
        let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, 2 * plan.partials());
        return fill_pooled::<T>(scratch.pool, &ops.shape, |out| {
            let args = args(out);
            if plan.by_chunk {
                vjp_input_long_rows(args, plan, &mut scratch.buf, exec);
            } else {
                fan_out_simd(plan.tasks, exec, VjpInputRows { args, plan });
            }
        });
    }
    let split = plan_tiled_split(
        shape,
        size_of::<T>(),
        width.get(),
        exec.budget().get(),
        MIN_BLOCK,
    );
    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, split.tasks * 2 * split.block);
    let sums = SendPtr(scratch.buf.as_mut_ptr());
    fill_pooled::<T>(scratch.pool, &ops.shape, |out| {
        let args = args(out);
        fan_out_simd(split.tasks, exec, VjpInputTiled { args, split, sums });
    })
}

impl<T: NormFloat> VjpInput<'_, T> {
    /// `(sum(g), sum(g * xhat))` over elements `range` of contiguous row `r`; the first is only
    /// meaningful for a centered norm.
    #[inline(always)]
    fn row_sums(&self, r: usize, range: Range<usize>) -> (T, T) {
        let start = r * self.shape.axis_len;
        let at = start + range.start..start + range.end;
        let (x, dy) = (&self.x[at.clone()], &self.dy[at]);
        let w = self.w.map(|w| &w[range]);
        let inv = self.inv[r];
        match self.mean.map(|m| m[r]) {
            Some(m) => lane_sum_pair(x, dy, w, |v, g| (g, g * ((v - m) * inv))),
            None => lane_sum_pair(x, dy, w, |v, g| (T::ZERO, g * (v * inv))),
        }
    }

    /// Write the gradient of elements `range` of contiguous row `r` from the row's sums.
    ///
    /// # Safety
    /// The caller owns those elements of `out`.
    #[inline(always)]
    unsafe fn write_row(&self, r: usize, range: Range<usize>, (s1, s2): (T, T)) {
        let start = r * self.shape.axis_len;
        let at = start + range.start..start + range.end;
        // SAFETY: the caller owns `range` of row `r`.
        let dst = unsafe {
            core::slice::from_raw_parts_mut(self.out.as_ptr().add(at.start), range.len())
        };
        let (x, dy) = (&self.x[at.clone()], &self.dy[at]);
        let w = self.w.map(|w| &w[range]);
        let inv = self.inv[r];
        let (s1, s2) = (s1 / self.n, s2 / self.n);
        match self.mean.map(|m| m[r]) {
            Some(m) => write_grad(x, dy, w, dst, |v, g| inv * (g - s1 - ((v - m) * inv) * s2)),
            None => write_grad(x, dy, w, dst, |v, g| inv * (g - (v * inv) * s2)),
        }
    }
}

/// `dst = f(x, g)` with `g = dy * w` (or `dy`).
#[inline(always)]
fn write_grad<T: NormFloat>(
    x: &[T],
    dy: &[T],
    w: Option<&[T]>,
    dst: &mut [MaybeUninit<T>],
    f: impl Fn(T, T) -> T,
) {
    match w {
        Some(w) => {
            for (((d, &v), &g), &wj) in dst.iter_mut().zip(x).zip(dy).zip(w) {
                *d = MaybeUninit::new(f(v, g * wj));
            }
        }
        None => {
            for ((d, &v), &g) in dst.iter_mut().zip(x).zip(dy) {
                *d = MaybeUninit::new(f(v, g));
            }
        }
    }
}

/// Contiguous input VJP, whole rows per task.
#[derive(Clone, Copy)]
struct VjpInputRows<'a, T> {
    args: VjpInput<'a, T>,
    plan: RowPlan,
}

impl<T: NormFloat> TaskBody for VjpInputRows<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self { args, plan } = self;
        for r in plan.units_of(task) {
            let mut sums = (T::ZERO, T::ZERO);
            for c in 0..plan.per_row {
                let part = args.row_sums(r, plan.chunk_range(c));
                sums = (sums.0 + part.0, sums.1 + part.1);
            }
            // SAFETY: rows partition across tasks; row `r` of `out` belongs to this one.
            unsafe { args.write_row(r, 0..plan.n, sums) };
        }
    }
}

/// Contiguous input VJP, single chunks of long rows per task: the partial sums, or (`write`) the
/// gradient from the merged sums in the first slots of each row.
#[derive(Clone, Copy)]
struct VjpInputChunks<'a, T> {
    args: VjpInput<'a, T>,
    plan: RowPlan,
    partials: SendPtr<T>,
    write: bool,
}

impl<T: NormFloat> TaskBody for VjpInputChunks<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self {
            args,
            plan,
            partials,
            write,
        } = self;
        for unit in plan.units_of(task) {
            let (r, range) = plan.chunk_unit(unit);
            // SAFETY: the summing pass writes the two slots of chunk `unit` only. The writing pass
            // runs after the merge, reads slots nobody writes, and owns chunk `unit` of `out`.
            unsafe {
                if write {
                    let first = r * plan.per_row;
                    let sums = (
                        *partials.as_ptr().add(first),
                        *partials.as_ptr().add(plan.units + first),
                    );
                    args.write_row(r, range, sums);
                } else {
                    let (s1, s2) = args.row_sums(r, range);
                    *partials.as_ptr().add(unit) = s1;
                    *partials.as_ptr().add(plan.units + unit) = s2;
                }
            }
        }
    }
}

/// Long rows cut across tasks; partial sums merge in ascending chunk order.
fn vjp_input_long_rows<T: NormFloat>(
    args: VjpInput<'_, T>,
    plan: RowPlan,
    partials: &mut [T],
    mut exec: Exec<'_>,
) {
    let body = |partials: &mut [T], write| VjpInputChunks {
        args,
        plan,
        partials: SendPtr(partials.as_mut_ptr()),
        write,
    };
    fan_out_simd(plan.tasks, exec.reborrow(), body(partials, false));
    for parts in partials.chunks_exact_mut(plan.per_row) {
        parts[0] = parts.iter().fold(T::ZERO, |acc, &p| acc + p);
    }
    fan_out_simd(plan.tasks, exec, body(partials, true));
}

/// Tiled input VJP: column blocks across `inner`, `2 * block` sum slots per task.
#[derive(Clone, Copy)]
struct VjpInputTiled<'a, T> {
    args: VjpInput<'a, T>,
    split: TiledSplit,
    sums: SendPtr<T>,
}

impl<T: NormFloat> TaskBody for VjpInputTiled<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self { args, split, sums } = self;
        let AxisShape {
            inner, axis_len: n, ..
        } = args.shape;
        // SAFETY: each task owns its `2 * block` scratch slots.
        let sums = unsafe {
            core::slice::from_raw_parts_mut(
                sums.as_ptr().add(task * 2 * split.block),
                2 * split.block,
            )
        };
        let (s1, s2) = sums.split_at_mut(split.block);
        let u0 = task * split.per_task;
        for unit in u0..(u0 + split.per_task).min(split.units) {
            let o = unit / split.blocks;
            let i0 = (unit % split.blocks) * split.block;
            let bw = split.block.min(inner - i0);
            let base = o * inner * n + i0;
            let r0 = o * inner + i0;
            let (s1, s2) = (&mut s1[..bw], &mut s2[..bw]);
            s1.fill(T::ZERO);
            s2.fill(T::ZERO);
            let inv = &args.inv[r0..r0 + bw];
            let mean = args.mean.map(|m| &m[r0..r0 + bw]);
            let run = |j: usize| base + j * inner..base + j * inner + bw;
            for j in 0..n {
                let (x, dy) = (&args.x[run(j)], &args.dy[run(j)]);
                let wj = args.w.map_or(T::ONE, |w| w[j]);
                match mean {
                    Some(mean) => {
                        for (((((a, b), &v), &g), &m), &s) in s1
                            .iter_mut()
                            .zip(s2.iter_mut())
                            .zip(x)
                            .zip(dy)
                            .zip(mean)
                            .zip(inv)
                        {
                            let g = g * wj;
                            *a = *a + g;
                            *b = *b + g * ((v - m) * s);
                        }
                    }
                    None => {
                        for (((b, &v), &g), &s) in s2.iter_mut().zip(x).zip(dy).zip(inv) {
                            *b = *b + (g * wj) * (v * s);
                        }
                    }
                }
            }
            for s in s1.iter_mut().chain(s2.iter_mut()) {
                *s = *s / args.n;
            }
            for j in 0..n {
                let (x, dy) = (&args.x[run(j)], &args.dy[run(j)]);
                let wj = args.w.map_or(T::ONE, |w| w[j]);
                // SAFETY: the `bw` elements of `run(j)` belong to this unit only.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(args.out.as_ptr().add(run(j).start), bw)
                };
                match mean {
                    Some(mean) => {
                        for ((((((d, &v), &g), &a), &b), &m), &s) in dst
                            .iter_mut()
                            .zip(x)
                            .zip(dy)
                            .zip(&*s1)
                            .zip(&*s2)
                            .zip(mean)
                            .zip(inv)
                        {
                            let dx = s * (g * wj - a - ((v - m) * s) * b);
                            *d = MaybeUninit::new(dx);
                        }
                    }
                    None => {
                        for ((((d, &v), &g), &b), &s) in
                            dst.iter_mut().zip(x).zip(dy).zip(&*s2).zip(inv)
                        {
                            *d = MaybeUninit::new(s * (g * wj - (v * s) * b));
                        }
                    }
                }
            }
        }
    }
}

/// Fused CPU `NormRow` parameter VJP. `Ok(None)` for non-real dtypes.
pub(crate) fn norm_row_vjp_params_read_with_pool(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    stats: NormRowStats<'_>,
    cotangent: TensorRead<'_>,
    axis: usize,
    want: (bool, bool),
    exec: Exec<'_>,
) -> crate::Result<Option<NormRowParamGrads>> {
    if !real_float(input.dtype()) {
        return Ok(None);
    }
    crate::count_norm_row_kernel_entry();
    match input.dtype() {
        #[cfg(feature = "dtype-f32")]
        DType::F32 => {
            vjp_params_typed::<f32>(buffers, input, stats, cotangent, axis, want, exec).map(Some)
        }
        #[cfg(feature = "dtype-f64")]
        DType::F64 => {
            vjp_params_typed::<f64>(buffers, input, stats, cotangent, axis, want, exec).map(Some)
        }
        _ => Ok(None),
    }
}

/// The fixed cells the parameter gradients are summed over, a function of the shape alone.
///
/// A cell is a run of whole `o` slabs, or a piece of one slab's `inner` range when that range is
/// long. `grad[j]` is the ascending sum over the cells of the cell's own sum, which itself adds one
/// lane sum over `inner` per `o`. No schedule changes that order.
#[derive(Clone, Copy)]
struct ParamCells {
    shape: AxisShape,
    slabs: usize,
    piece: usize,
    pieces: usize,
    cells: usize,
}

impl ParamCells {
    fn new(shape: AxisShape) -> Self {
        let slab = shape.inner.saturating_mul(shape.axis_len).max(1);
        let slabs = if shape.axis_len >= PARAMS_LONG_AXIS {
            1
        } else {
            (PARAMS_CHUNK_ELEMS / slab).max(1)
        };
        let piece = shape.inner.clamp(1, LONG_ROW_CHUNK_ELEMS);
        let pieces = shape.inner.div_ceil(piece);
        Self {
            shape,
            slabs,
            piece,
            pieces,
            cells: if slabs > 1 {
                shape.outer.div_ceil(slabs)
            } else {
                shape.outer * pieces
            },
        }
    }

    /// The `o` range and the `inner` range of cell `c`.
    #[inline(always)]
    fn cell(&self, c: usize) -> (Range<usize>, Range<usize>) {
        if self.slabs > 1 {
            let o = c * self.slabs;
            (
                o..(o + self.slabs).min(self.shape.outer),
                0..self.shape.inner,
            )
        } else {
            let (o, i) = (c / self.pieces, (c % self.pieces) * self.piece);
            (o..o + 1, i..(i + self.piece).min(self.shape.inner))
        }
    }
}

/// Typed slices of one parameter-VJP call.
#[derive(Clone, Copy)]
struct VjpParams<'a, T> {
    x: &'a [T],
    dy: &'a [T],
    mean: Option<&'a [T]>,
    inv: &'a [T],
    cells: ParamCells,
}

impl<T: NormFloat> VjpParams<'_, T> {
    /// Add cell `c` of the entries `js` to the requested gradients (`dw[0]` is entry `js.start`).
    #[inline(always)]
    fn add_cell(&self, c: usize, js: Range<usize>, dw: Option<&mut [T]>, db: Option<&mut [T]>) {
        let AxisShape {
            inner, axis_len: n, ..
        } = self.cells.shape;
        let (os, is) = self.cells.cell(c);
        if let Some(dw) = dw {
            for o in os.clone() {
                let rows = o * inner + is.start..o * inner + is.end;
                let inv = &self.inv[rows.clone()];
                let mean = self.mean.map(|m| &m[rows]);
                if inner == 1 {
                    let at = o * n + js.start..o * n + js.end;
                    let (x, dy, s) = (&self.x[at.clone()], &self.dy[at], inv[0]);
                    match mean.map(|m| m[0]) {
                        Some(m) => add_run(dw, x, dy, |v, g| g * ((v - m) * s)),
                        None => add_run(dw, x, dy, |v, g| g * (v * s)),
                    }
                    continue;
                }
                for (d, j) in dw.iter_mut().zip(js.clone()) {
                    let base = inner * (j + n * o);
                    let at = base + is.start..base + is.end;
                    let (x, dy) = (&self.x[at.clone()], &self.dy[at]);
                    *d = *d + weight_sum(x, dy, mean, inv);
                }
            }
        }
        if let Some(db) = db {
            for o in os {
                if inner == 1 {
                    let dy = &self.dy[o * n + js.start..o * n + js.end];
                    for (d, &g) in db.iter_mut().zip(dy) {
                        *d = *d + g;
                    }
                    continue;
                }
                for (d, j) in db.iter_mut().zip(js.clone()) {
                    let base = inner * (j + n * o);
                    *d = *d + lane_sum(&self.dy[base + is.start..base + is.end], |g| g);
                }
            }
        }
    }
}

/// `acc += f(x, dy)` elementwise.
#[inline(always)]
fn add_run<T: NormFloat>(acc: &mut [T], x: &[T], dy: &[T], f: impl Fn(T, T) -> T) {
    for ((d, &v), &g) in acc.iter_mut().zip(x).zip(dy) {
        *d = *d + f(v, g);
    }
}

/// Lane sum of `dy * xhat` across rows, with per-row statistics.
#[inline(always)]
fn weight_sum<T: NormFloat>(x: &[T], dy: &[T], mean: Option<&[T]>, inv: &[T]) -> T {
    let mut acc = [T::ZERO; LANES];
    let (xc, xt) = x.as_chunks::<LANES>();
    let (gc, gt) = dy.as_chunks::<LANES>();
    let (sc, st) = inv.as_chunks::<LANES>();
    match mean {
        Some(mean) => {
            let (mc, mt) = mean.as_chunks::<LANES>();
            // contraction-kernel-ok: the weight gradient recomputes `xhat` per element from the saved statistics; a contraction would need a full-size `xhat` first.
            for (((x, g), m), s) in xc.iter().zip(gc).zip(mc).zip(sc) {
                for k in 0..LANES {
                    acc[k] = acc[k] + g[k] * ((x[k] - m[k]) * s[k]);
                }
            }
            for (k, (((&x, &g), &m), &s)) in xt.iter().zip(gt).zip(mt).zip(st).enumerate() {
                acc[k] = acc[k] + g * ((x - m) * s);
            }
        }
        None => {
            // contraction-kernel-ok: as above, with `xhat = x * inv`.
            for ((x, g), s) in xc.iter().zip(gc).zip(sc) {
                for k in 0..LANES {
                    acc[k] = acc[k] + g[k] * (x[k] * s[k]);
                }
            }
            for (k, ((&x, &g), &s)) in xt.iter().zip(gt).zip(st).enumerate() {
                acc[k] = acc[k] + g * (x * s);
            }
        }
    }
    combine_lanes(acc)
}

/// Requested gradient outputs, `n` slots each.
#[derive(Clone, Copy)]
struct ParamOutputs<T> {
    dw: Option<SendPtr<MaybeUninit<T>>>,
    db: Option<SendPtr<MaybeUninit<T>>>,
}

impl<T: NormFloat> ParamOutputs<T> {
    /// Zeroed exclusive borrows of the entries `js`.
    ///
    /// # Safety
    /// The caller owns the entries `js` of both outputs for `'a`.
    #[inline(always)]
    unsafe fn claim<'a>(self, js: &Range<usize>) -> [Option<&'a mut [T]>; 2] {
        [self.dw, self.db].map(|out| {
            // SAFETY: in bounds and exclusive by the caller's contract.
            out.map(|out| unsafe { zeroed_slots(out.as_ptr().add(js.start), js.len()) })
        })
    }
}

/// Entry-split schedule: a task owns whole blocks of `j` and adds every cell straight into the
/// outputs, in ascending cell order.
#[derive(Clone, Copy)]
struct ParamsByEntry<'a, T> {
    args: VjpParams<'a, T>,
    out: ParamOutputs<T>,
    block: usize,
}

impl<T: NormFloat> TaskBody for ParamsByEntry<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let n = self.args.cells.shape.axis_len;
        let js = task * self.block..((task + 1) * self.block).min(n);
        // SAFETY: the blocks partition `0..n` across tasks.
        let [mut dw, mut db] = unsafe { self.out.claim(&js) };
        for c in 0..self.args.cells.cells {
            self.args
                .add_cell(c, js.clone(), dw.as_deref_mut(), db.as_deref_mut());
        }
    }
}

/// Cell-split schedule: a task owns whole cells and their zeroed partials, `[dw; n]` then `[db; n]`
/// (each only when requested) per cell.
#[derive(Clone, Copy)]
struct ParamsByCell<'a, T> {
    args: VjpParams<'a, T>,
    partials: SendPtr<T>,
    want: (bool, bool),
    per_task: usize,
}

impl<T: NormFloat> TaskBody for ParamsByCell<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let n = self.args.cells.shape.axis_len;
        let (has_w, has_b) = self.want;
        let stride = n * (usize::from(has_w) + usize::from(has_b));
        let c0 = task * self.per_task;
        for c in c0..(c0 + self.per_task).min(self.args.cells.cells) {
            // SAFETY: cell `c` owns the partial slots `c * stride..(c + 1) * stride`.
            let part = unsafe {
                core::slice::from_raw_parts_mut(self.partials.as_ptr().add(c * stride), stride)
            };
            let (dw, db) = part.split_at_mut(if has_w { n } else { 0 });
            self.args
                .add_cell(c, 0..n, has_w.then_some(dw), has_b.then_some(db));
        }
    }
}

fn vjp_params_typed<T: NormFloat>(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    stats: NormRowStats<'_>,
    cotangent: TensorRead<'_>,
    axis: usize,
    want: (bool, bool),
    mut exec: Exec<'_>,
) -> crate::Result<NormRowParamGrads> {
    const OP: &str = "norm_row_vjp_params";
    let ops = vjp_operands::<T>(buffers, OP, input, stats, cotangent, axis, exec.reborrow())?;
    let n = ops.axis_shape.axis_len;
    let cells = ParamCells::new(ops.axis_shape);
    let args = VjpParams {
        x: ops.x.slice::<T>()?,
        dy: ops.dy.slice::<T>()?,
        mean: ops.mean.as_ref().map(Compact::slice::<T>).transpose()?,
        inv: ops.inv.slice::<T>()?,
        cells,
    };
    let width = tree_width(&exec, KernelClass::Reduce, args.x.len());
    let exec = exec.limit(width);
    let width = width.get();
    // Same bits either way: splitting the entries needs no partials, but only feeds `n` tasks, and
    // reads multi-slab cells with a stride.
    let by_entry = cells.cells <= 1 || (cells.slabs == 1 && n >= width);
    let grads = usize::from(want.0) + usize::from(want.1);
    let stride = n * grads;
    let partials = if by_entry { 0 } else { cells.cells * stride };
    let mut partials = PooledScratch::<T>::acquire_zeroed(buffers, partials);
    let pool = &*partials.pool;
    let mut dw = optional_output::<T>(pool, &[n], want.0)?;
    let mut db = optional_output::<T>(pool, &[n], want.1)?;
    let out = ParamOutputs {
        dw: dw.as_mut().map(uninit_ptr),
        db: db.as_mut().map(uninit_ptr),
    };
    if by_entry {
        let block = n.div_ceil(width).clamp(1, LONG_ROW_CHUNK_ELEMS);
        fan_out_simd(n.div_ceil(block), exec, ParamsByEntry { args, out, block });
    } else {
        let per_task = cells.cells.div_ceil(width.min(cells.cells));
        let body = ParamsByCell {
            args,
            partials: SendPtr(partials.buf.as_mut_ptr()),
            want,
            per_task,
        };
        fan_out_simd(cells.cells.div_ceil(per_task), exec, body);
        // SAFETY: the tasks are done; this thread owns both outputs.
        let outputs = unsafe { out.claim(&(0..n)) };
        for (k, out) in outputs.into_iter().flatten().enumerate() {
            for cell in partials.buf.chunks_exact(stride.max(1)) {
                for (d, &p) in out.iter_mut().zip(&cell[k * n..]) {
                    *d = *d + p;
                }
            }
        }
    }
    // SAFETY: both schedules write every requested entry.
    let (dweight, dbias) = unsafe { (finish_output(dw)?, finish_output(db)?) };
    Ok(NormRowParamGrads { dweight, dbias })
}

#[cfg(test)]
mod tests;
