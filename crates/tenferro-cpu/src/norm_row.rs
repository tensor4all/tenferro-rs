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
//!   `g_c = g - xhat * sum(g * xhat) / n`, `dx = inv * (g_c - sum(g_c) / n)`
//!   (no `sum(g_c)` term for rms).
//! - **`vjp_params`**: `dw[j] = sum(dy * xhat)`, `db[j] = sum(dy)` over every
//!   `(i, o)`, reduced in fixed cells (a function of the shape alone, see [`ParamCells`]) whose
//!   sums combine in ascending order. A gradient that is not requested is not computed.
//!
//! # Schedules
//!
//! [`RowPlan`] holds the schedule of the forward and of `vjp_input`:
//!
//! - `inner == 1` (contiguous axis): each row is reduced with eight fixed lane accumulators.
//! - `inner > 1` (strided axis): accumulated in ascending axis order across the contiguous
//!   `inner` dimension (no transpose), over the column blocks of the tiled softmax split.
//!
//! # Long-row policy
//!
//! These axes are always reduced in fixed chunks whose partial sums merge in ascending order, at
//! every thread count:
//!
//! - a contiguous row above `SHORT_ROW_BYTES` (32 KiB), in chunks of `LONG_ROW_CHUNK_ELEMS`;
//! - a strided axis with `inner` up to [`SLAB_CHUNK_INNER`], in chunks of about
//!   [`SLAB_CHUNK_ELEMS`] elements. Cutting so narrow a slab into column blocks for the threads
//!   leaves runs too short for the prefetcher, `inner` elements apart.
//!
//! The passes stay the exact ones (layer_norm: mean, squares, write; rms_norm: squares, write),
//! each reading the row again. When there are too few rows to occupy the engine's threads, tasks
//! own single chunks instead of whole rows; the bits are the same.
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
    split_axis_shape, validate_axis, PooledScratch, TaskBody, LONG_ROW_CHUNK_ELEMS, MIN_BLOCK,
};

/// Lane accumulators of the contiguous row reductions.
const LANES: usize = 8;

/// Widest `inner` whose strided axis is reduced in fixed chunks. A chunk then has at least
/// `SLAB_CHUNK_ELEMS / SLAB_CHUNK_INNER` = 32 entries, which bounds the partial sums to 1/32 of
/// the input.
const SLAB_CHUNK_INNER: usize = 2048;

/// Elements per axis chunk of such a slab.
const SLAB_CHUNK_ELEMS: usize = 1 << 16;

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

/// The three [`LANES`]-lane sums of `f(x, g)` with `g = dy * w` (or `dy`), in one pass and in the
/// order of [`lane_sum`].
#[inline(always)]
fn lane_sum_triple<T: NormFloat>(
    xs: &[T],
    dys: &[T],
    ws: Option<&[T]>,
    f: impl Fn(T, T) -> (T, T, T),
) -> (T, T, T) {
    let mut acc = ([T::ZERO; LANES], [T::ZERO; LANES], [T::ZERO; LANES]);
    let (xc, xt) = xs.as_chunks::<LANES>();
    let (gc, gt) = dys.as_chunks::<LANES>();
    match ws {
        Some(ws) => {
            let (wc, wt) = ws.as_chunks::<LANES>();
            for ((x, g), w) in xc.iter().zip(gc).zip(wc) {
                for k in 0..LANES {
                    let (a, b, c) = f(x[k], g[k] * w[k]);
                    acc.0[k] = acc.0[k] + a;
                    acc.1[k] = acc.1[k] + b;
                    acc.2[k] = acc.2[k] + c;
                }
            }
            for (k, ((&x, &g), &w)) in xt.iter().zip(gt).zip(wt).enumerate() {
                let (a, b, c) = f(x, g * w);
                acc.0[k] = acc.0[k] + a;
                acc.1[k] = acc.1[k] + b;
                acc.2[k] = acc.2[k] + c;
            }
        }
        None => {
            for (x, g) in xc.iter().zip(gc) {
                for k in 0..LANES {
                    let (a, b, c) = f(x[k], g[k]);
                    acc.0[k] = acc.0[k] + a;
                    acc.1[k] = acc.1[k] + b;
                    acc.2[k] = acc.2[k] + c;
                }
            }
            for (k, (&x, &g)) in xt.iter().zip(gt).enumerate() {
                let (a, b, c) = f(x, g);
                acc.0[k] = acc.0[k] + a;
                acc.1[k] = acc.1[k] + b;
                acc.2[k] = acc.2[k] + c;
            }
        }
    }
    (
        combine_lanes(acc.0),
        combine_lanes(acc.1),
        combine_lanes(acc.2),
    )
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
    exec: &mut Exec<'_>,
) -> crate::Result<Option<PooledUninitOutput<T>>> {
    let mut out = want
        .then(|| PooledUninitOutput::<T>::new(buffers, shape.to_vec()))
        .transpose()?;
    if let Some(out) = out.as_mut() {
        out.touch_fresh_pages(exec);
    }
    Ok(out)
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

/// The schedule of one forward or input-VJP call over `[inner, axis_len, outer]`.
///
/// `chunk` and `chunks` depend on the shape and dtype alone and fix the summation order: a row
/// statistic is the ascending sum, over the axis chunks, of each chunk's own sum. Everything else
/// only decides who computes what:
///
/// - whole units (`by_chunk == false`): a task owns `block` rows of one `o` and runs every pass
///   over them;
/// - chunk units (`by_chunk`): a task owns one axis chunk of all the rows of one `o`, and the
///   passes fan out one after the other. Used when whole units are too few for the threads.
#[derive(Clone, Copy)]
struct RowPlan {
    shape: AxisShape,
    chunk: usize,
    chunks: usize,
    by_chunk: bool,
    block: usize,
    blocks: usize,
    units: usize,
    per_task: usize,
    tasks: usize,
}

impl RowPlan {
    fn new<T>(shape: AxisShape, width: usize, budget: usize) -> Self {
        let AxisShape {
            inner,
            axis_len: n,
            outer,
        } = shape;
        let chunk = if inner == 1 {
            if is_long_contiguous_row::<T>(n) {
                LONG_ROW_CHUNK_ELEMS
            } else {
                n
            }
        } else if inner <= SLAB_CHUNK_INNER {
            (SLAB_CHUNK_ELEMS / inner).min(n)
        } else {
            n
        };
        let chunks = n.div_ceil(chunk);
        // Whole units balance once every task has several; below that, chunked rows are cut.
        let by_chunk = width > 1 && chunks > 1 && outer < 4 * width;
        let (block, units, per_task, tasks) = if by_chunk || inner == 1 || chunks > 1 {
            let units = if by_chunk { outer * chunks } else { outer };
            let per_task = units.div_ceil(width.min(units).max(1));
            (inner, units, per_task, units.div_ceil(per_task))
        } else {
            let split = plan_tiled_split(shape, size_of::<T>(), width, budget, MIN_BLOCK);
            (split.block, split.units, split.per_task, split.tasks)
        };
        Self {
            shape,
            chunk,
            chunks,
            by_chunk,
            block,
            blocks: inner.div_ceil(block),
            units,
            per_task,
            tasks,
        }
    }

    /// Length of one set of partial sums. Padded so that tasks do not share a cache line.
    fn slot(&self) -> usize {
        if self.by_chunk {
            self.block
        } else {
            self.block.next_multiple_of(MIN_BLOCK)
        }
    }

    /// Sets of partial sums per statistic: one per chunk unit, or one per task when whole units
    /// have several chunks.
    fn partial_sets(&self) -> usize {
        match (self.by_chunk, self.chunks > 1) {
            (true, _) => self.units,
            (false, true) => self.tasks,
            (false, false) => 0,
        }
    }

    #[inline(always)]
    fn units_of(&self, task: usize) -> Range<usize> {
        let start = task * self.per_task;
        start..(start + self.per_task).min(self.units)
    }

    #[inline(always)]
    fn chunk_range(&self, c: usize) -> Range<usize> {
        c * self.chunk..((c + 1) * self.chunk).min(self.shape.axis_len)
    }

    /// The rows of whole unit `unit`.
    #[inline(always)]
    fn whole_unit(&self, unit: usize) -> Rows {
        let i0 = unit % self.blocks * self.block;
        Rows {
            o: unit / self.blocks,
            i0,
            len: self.block.min(self.shape.inner - i0),
        }
    }

    /// The rows and the axis range of chunk unit `unit`.
    #[inline(always)]
    fn chunk_unit(&self, unit: usize) -> (Rows, Range<usize>) {
        let rows = Rows {
            o: unit / self.chunks,
            i0: 0,
            len: self.shape.inner,
        };
        (rows, self.chunk_range(unit % self.chunks))
    }
}

/// `len` neighbouring rows of one `o`, starting at `i0`.
#[derive(Clone, Copy)]
struct Rows {
    o: usize,
    i0: usize,
    len: usize,
}

impl Rows {
    /// Index of the first row in a statistics buffer.
    #[inline(always)]
    fn stat(&self, shape: AxisShape) -> usize {
        self.o * shape.inner + self.i0
    }

    /// Element range of axis entry `j` of these rows.
    #[inline(always)]
    fn entry(&self, shape: AxisShape, j: usize) -> Range<usize> {
        let start = shape.inner * (j + shape.axis_len * self.o) + self.i0;
        start..start + self.len
    }

    /// Element range of entries `js` of one contiguous row (`inner == 1`).
    #[inline(always)]
    fn run(&self, shape: AxisShape, js: &Range<usize>) -> Range<usize> {
        let start = shape.axis_len * self.o;
        start + js.start..start + js.end
    }
}

/// `acc += part` elementwise.
#[inline(always)]
fn add_assign<T: NormFloat>(acc: &mut [T], part: &[T]) {
    for (a, &p) in acc.iter_mut().zip(part) {
        *a = *a + p;
    }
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

/// Borrow `len` slots at `ptr`.
///
/// # Safety
/// The slots are initialized, in bounds, and nobody writes them for `'a`.
#[inline(always)]
unsafe fn read_slots<'a, T>(ptr: *const MaybeUninit<T>, len: usize) -> &'a [T] {
    // SAFETY: the caller's contract; `MaybeUninit<T>` has the layout of `T`.
    unsafe { core::slice::from_raw_parts(ptr.cast::<T>(), len) }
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
        let mut zeros = |buffers: &BufferPool| {
            fill_pooled::<T>(buffers, &stats_shape, exec.reborrow(), |out, _exec| {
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
    let mut exec = exec.limit(width);
    let plan = RowPlan::new::<T>(axis_shape, width.get(), exec.budget().get());
    let partials = plan.partial_sets() * plan.slot();
    // Statistics nobody reads live in scratch: `[inv; rows]`, then `[mean; rows]` when centered.
    let own_stats = match (emit_stats, center) {
        (true, _) => 0,
        (false, false) => rows,
        (false, true) => 2 * rows,
    };
    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, partials + own_stats);
    let pool = &*scratch.pool;
    let (partials, own) = scratch.buf.split_at_mut(partials);
    let mut mean_out = optional_output::<T>(pool, &stats_shape, emit_stats && center, &mut exec)?;
    let mut inv_out = optional_output::<T>(pool, &stats_shape, emit_stats, &mut exec)?;
    let own = own.as_mut_ptr().cast::<MaybeUninit<T>>();
    let inv = inv_out.as_mut().map_or(SendPtr(own), uninit_ptr);
    let mean = center.then(|| match mean_out.as_mut() {
        Some(out) => uninit_ptr(out),
        // SAFETY: without `emit_stats` a centered call owns `2 * rows` scratch slots.
        None => SendPtr(unsafe { own.add(rows) }),
    });
    let output = fill_pooled::<T>(pool, shape, exec, |out, exec| {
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
        if plan.by_chunk {
            forward_by_chunk(args, plan, partials, exec);
        } else {
            let partials = SendPtr(partials.as_mut_ptr());
            let body = ForwardWhole {
                args,
                plan,
                partials,
            };
            fan_out_simd(plan.tasks, exec, body);
        }
    })?;
    // SAFETY: every schedule writes the statistics of every row.
    let (mean, inv) = unsafe { (finish_output(mean_out)?, finish_output(inv_out)?) };
    Ok(NormRowForward { output, mean, inv })
}

/// Write one normalized run of a contiguous row with the optional affine parameters.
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

/// Write one axis entry of several rows (`src[i]` belongs to row `i`).
#[inline(always)]
fn write_entry<T: NormFloat>(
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

/// The passes over entries `js` of `rows`; statistics slices hold one slot per row.
impl<T: NormFloat> Forward<'_, T> {
    /// `acc += sum(x)`.
    #[inline(always)]
    fn add_sum(&self, rows: Rows, js: Range<usize>, acc: &mut [T]) {
        if self.shape.inner == 1 {
            acc[0] = acc[0] + lane_sum(&self.x[rows.run(self.shape, &js)], |v| v);
            return;
        }
        for j in js {
            add_assign(acc, &self.x[rows.entry(self.shape, j)]);
        }
    }

    /// `acc += sum((x - mean)^2)`, or `sum(x^2)` without `mean`.
    #[inline(always)]
    fn add_squares(&self, rows: Rows, js: Range<usize>, mean: Option<&[T]>, acc: &mut [T]) {
        if self.shape.inner == 1 {
            let src = &self.x[rows.run(self.shape, &js)];
            let sum = match mean {
                Some(mean) => {
                    let m = mean[0];
                    lane_sum(src, |v| {
                        let d = v - m;
                        d * d
                    })
                }
                None => lane_sum(src, |v| v * v),
            };
            acc[0] = acc[0] + sum;
            return;
        }
        // contraction-kernel-ok: (centered) sum of squares for the row scale, a per-row reduction fused into the NormRow pass, not a contraction.
        for j in js {
            let src = &self.x[rows.entry(self.shape, j)];
            match mean {
                Some(mean) => {
                    for ((a, &v), &m) in acc.iter_mut().zip(src).zip(mean) {
                        let d = v - m;
                        *a = *a + d * d;
                    }
                }
                None => {
                    for (a, &v) in acc.iter_mut().zip(src) {
                        *a = *a + v * v;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn finish_mean(&self, sums: &mut [T]) {
        for m in sums {
            *m = *m / self.n;
        }
    }

    /// `1 / sqrt(sum / n + eps)` in place.
    #[inline(always)]
    fn finish_scale(&self, sums: &mut [T]) {
        for s in sums {
            *s = T::ONE / (*s / self.n + self.eps).sqrt();
        }
    }

    /// Write the output.
    ///
    /// # Safety
    /// The caller owns entries `js` of `rows` in `out`.
    #[inline(always)]
    unsafe fn write(&self, rows: Rows, js: Range<usize>, mean: Option<&[T]>, inv: &[T]) {
        let claim = |at: &Range<usize>| {
            // SAFETY: `at` lies in the elements the caller owns.
            unsafe { core::slice::from_raw_parts_mut(self.out.as_ptr().add(at.start), at.len()) }
        };
        if self.shape.inner == 1 {
            let at = rows.run(self.shape, &js);
            let dst = claim(&at);
            let src = &self.x[at];
            let w = self.w.map(|w| &w[js.clone()]);
            let b = self.b.map(|b| &b[js]);
            let s = inv[0];
            match mean.map(|m| m[0]) {
                Some(m) => write_run(src, w, b, dst, |v| (v - m) * s),
                None => write_run(src, w, b, dst, |v| v * s),
            }
            return;
        }
        for j in js {
            let at = rows.entry(self.shape, j);
            let dst = claim(&at);
            let src = &self.x[at];
            match (self.w.map(|w| w[j]), self.b.map(|b| b[j])) {
                (None, None) => write_entry(src, mean, inv, dst, |y| y),
                (Some(w), None) => write_entry(src, mean, inv, dst, |y| y * w),
                (None, Some(b)) => write_entry(src, mean, inv, dst, |y| y + b),
                (Some(w), Some(b)) => write_entry(src, mean, inv, dst, |y| y * w + b),
            }
        }
    }
}

/// Forward over whole units: every pass of a unit runs in one task.
#[derive(Clone, Copy)]
struct ForwardWhole<'a, T> {
    args: Forward<'a, T>,
    plan: RowPlan,
    /// One set of partial sums per task when rows have several chunks.
    partials: SendPtr<T>,
}

impl<T: NormFloat> TaskBody for ForwardWhole<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self {
            args,
            plan,
            partials,
        } = self;
        let chunked = plan.chunks > 1;
        let slot = if chunked { plan.slot() } else { 0 };
        // SAFETY: the scratch holds one slot per task when `chunked`; otherwise this is empty.
        let part =
            unsafe { core::slice::from_raw_parts_mut(partials.as_ptr().add(task * slot), slot) };
        for unit in plan.units_of(task) {
            let rows = plan.whole_unit(unit);
            let at = rows.stat(args.shape);
            let part = &mut part[..if chunked { rows.len } else { 0 }];
            // SAFETY: whole units partition the rows, so these statistics slots and the elements
            // written below belong to this unit only.
            let (mean, inv) = unsafe {
                (
                    args.mean
                        .map(|m| zeroed_slots(m.as_ptr().add(at), rows.len)),
                    zeroed_slots(args.inv.as_ptr().add(at), rows.len),
                )
            };
            let mean = mean.map(|mean| {
                for c in 0..plan.chunks {
                    let js = plan.chunk_range(c);
                    if chunked {
                        part.fill(T::ZERO);
                        args.add_sum(rows, js, part);
                        add_assign(mean, part);
                    } else {
                        args.add_sum(rows, js, mean);
                    }
                }
                args.finish_mean(mean);
                &*mean
            });
            for c in 0..plan.chunks {
                let js = plan.chunk_range(c);
                if chunked {
                    part.fill(T::ZERO);
                    args.add_squares(rows, js, mean, part);
                    add_assign(inv, part);
                } else {
                    args.add_squares(rows, js, mean, inv);
                }
            }
            args.finish_scale(inv);
            // SAFETY: as above.
            unsafe { args.write(rows, 0..args.shape.axis_len, mean, inv) };
        }
    }
}

/// One pass of [`forward_by_chunk`].
#[derive(Clone, Copy)]
enum ForwardPass {
    Sum,
    Squares,
    Write,
}

/// One forward pass over chunk units.
#[derive(Clone, Copy)]
struct ForwardChunks<'a, T> {
    args: Forward<'a, T>,
    plan: RowPlan,
    partials: SendPtr<T>,
    pass: ForwardPass,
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
            let (rows, js) = plan.chunk_unit(unit);
            let at = rows.stat(args.shape);
            let slot = plan.slot();
            // SAFETY: the passes run one after the other. Each one reads only the statistics the
            // earlier passes finished for every row, and writes only what this chunk unit owns:
            // its set of partial sums, or its elements of `out`.
            unsafe {
                let part = || {
                    let part =
                        core::slice::from_raw_parts_mut(partials.as_ptr().add(unit * slot), slot);
                    part.fill(T::ZERO);
                    part
                };
                let mean = || args.mean.map(|m| read_slots(m.as_ptr().add(at), rows.len));
                match pass {
                    ForwardPass::Sum => args.add_sum(rows, js, part()),
                    ForwardPass::Squares => args.add_squares(rows, js, mean(), part()),
                    ForwardPass::Write => {
                        let inv = read_slots(args.inv.as_ptr().add(at), rows.len);
                        args.write(rows, js, mean(), inv);
                    }
                }
            }
        }
    }
}

/// Forward with the axis cut across tasks: each pass fans out over the chunks of every row, and
/// the partial sums merge in ascending chunk order on the calling thread.
fn forward_by_chunk<T: NormFloat>(
    args: Forward<'_, T>,
    plan: RowPlan,
    partials: &mut [T],
    mut exec: Exec<'_>,
) {
    let inner = args.shape.inner;
    let mut fan_out = |partials: &mut [T], pass| {
        let body = ForwardChunks {
            args,
            plan,
            partials: SendPtr(partials.as_mut_ptr()),
            pass,
        };
        fan_out_simd(plan.tasks, exec.reborrow(), body);
    };
    let merge = |partials: &[T], stats: SendPtr<MaybeUninit<T>>, finish: &dyn Fn(&mut [T])| {
        for (o, parts) in partials.chunks_exact(plan.chunks * inner).enumerate() {
            // SAFETY: `o < outer`, and no task runs between the passes.
            let total = unsafe { zeroed_slots(stats.as_ptr().add(o * inner), inner) };
            for part in parts.chunks_exact(inner) {
                add_assign(total, part);
            }
            finish(total);
        }
    };
    if let Some(mean) = args.mean {
        fan_out(partials, ForwardPass::Sum);
        merge(partials, mean, &|sums| args.finish_mean(sums));
    }
    fan_out(partials, ForwardPass::Squares);
    merge(partials, args.inv, &|sums| args.finish_scale(sums));
    fan_out(partials, ForwardPass::Write);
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
        if !read
            .shape()
            .iter()
            .eq(shape[..axis].iter().chain(&shape[axis + 1..]))
        {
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
    let plan = RowPlan::new::<T>(shape, width.get(), exec.budget().get());
    // Sets of `sum(g)`, `sum(g * xhat)` and, when centered, `sum(xhat)`: per chunk unit, or a
    // total and a partial per task.
    let sets = if plan.by_chunk {
        plan.units
    } else {
        2 * plan.tasks
    };
    let sums = if mean.is_some() { 3 } else { 2 };
    let mut scratch = PooledScratch::<T>::acquire_zeroed(buffers, sums * sets * plan.slot());
    fill_pooled::<T>(scratch.pool, &ops.shape, exec, |out, exec| {
        let args = args(out);
        if plan.by_chunk {
            vjp_input_by_chunk(args, plan, &mut scratch.buf, exec);
        } else {
            let sums = SendPtr(scratch.buf.as_mut_ptr());
            fan_out_simd(plan.tasks, exec, VjpInputWhole { args, plan, sums });
        }
    })
}

/// The passes over entries `js` of `rows`; the sum slices hold one slot per row.
impl<T: NormFloat> VjpInput<'_, T> {
    /// Number of sums per set: `sum(g)`, `sum(g * xhat)` and, when centered, `sum(xhat)`.
    #[inline(always)]
    fn sums_per_set(&self) -> usize {
        if self.mean.is_some() {
            3
        } else {
            2
        }
    }

    /// `s1 += sum(g)` (centered norms only), `s2 += sum(g * xhat)` and, when centered,
    /// `s3 += sum(xhat)`.
    #[inline(always)]
    fn add_sums(&self, rows: Rows, js: Range<usize>, s1: &mut [T], s2: &mut [T], s3: &mut [T]) {
        let at = rows.stat(self.shape);
        let inv = &self.inv[at..at + rows.len];
        let mean = self.mean.map(|m| &m[at..at + rows.len]);
        if self.shape.inner == 1 {
            let at = rows.run(self.shape, &js);
            let (x, dy) = (&self.x[at.clone()], &self.dy[at]);
            let w = self.w.map(|w| &w[js]);
            let s = inv[0];
            match mean.map(|m| m[0]) {
                Some(m) => {
                    let (a, b, c) = lane_sum_triple(x, dy, w, |v, g| {
                        let h = (v - m) * s;
                        (g, g * h, h)
                    });
                    s1[0] = s1[0] + a;
                    s2[0] = s2[0] + b;
                    s3[0] = s3[0] + c;
                }
                None => {
                    let (a, b) = lane_sum_pair(x, dy, w, |v, g| (T::ZERO, g * (v * s)));
                    s1[0] = s1[0] + a;
                    s2[0] = s2[0] + b;
                }
            }
            return;
        }
        for j in js {
            let at = rows.entry(self.shape, j);
            let (x, dy) = (&self.x[at.clone()], &self.dy[at]);
            let wj = self.w.map_or(T::ONE, |w| w[j]);
            match mean {
                Some(mean) => {
                    let sums = s1.iter_mut().zip(s2.iter_mut()).zip(s3.iter_mut());
                    for ((((((a, b), c), &v), &g), &m), &s) in
                        sums.zip(x).zip(dy).zip(mean).zip(inv)
                    {
                        let g = g * wj;
                        let h = (v - m) * s;
                        *a = *a + g;
                        *b = *b + g * h;
                        *c = *c + h;
                    }
                }
                None => {
                    for (((b, &v), &g), &s) in s2.iter_mut().zip(x).zip(dy).zip(inv) {
                        *b = *b + (g * wj) * (v * s);
                    }
                }
            }
        }
    }

    /// Write the gradient from the complete sums divided by `n`.
    ///
    /// # Safety
    /// The caller owns entries `js` of `rows` in `out`.
    #[inline(always)]
    unsafe fn write(&self, rows: Rows, js: Range<usize>, s1: &[T], s2: &[T], s3: &[T]) {
        let claim = |at: &Range<usize>| {
            // SAFETY: `at` lies in the elements the caller owns.
            unsafe { core::slice::from_raw_parts_mut(self.out.as_ptr().add(at.start), at.len()) }
        };
        let at = rows.stat(self.shape);
        let inv = &self.inv[at..at + rows.len];
        let mean = self.mean.map(|m| &m[at..at + rows.len]);
        if self.shape.inner == 1 {
            let at = rows.run(self.shape, &js);
            let dst = claim(&at);
            let (x, dy) = (&self.x[at.clone()], &self.dy[at]);
            let w = self.w.map(|w| &w[js]);
            let (s, a, b) = (inv[0], s1[0], s2[0]);
            match mean.map(|m| m[0]) {
                Some(m) => {
                    let shift = a - s3[0] * b;
                    write_grad(x, dy, w, dst, |v, g| s * ((g - (v - m) * s * b) - shift));
                }
                None => write_grad(x, dy, w, dst, |v, g| s * (g - (v * s) * b)),
            }
            return;
        }
        for j in js {
            let at = rows.entry(self.shape, j);
            let dst = claim(&at);
            let grads = dst.iter_mut().zip(&self.x[at.clone()]).zip(&self.dy[at]);
            let wj = self.w.map_or(T::ONE, |w| w[j]);
            match mean {
                Some(mean) => {
                    let rows = grads.zip(s3).zip(s1).zip(s2).zip(mean).zip(inv);
                    for (((((((d, &v), &g), &c), &a), &b), &m), &s) in rows {
                        let g = g * wj;
                        let xhat = (v - m) * s;
                        *d = MaybeUninit::new(s * ((g - xhat * b) - (a - c * b)));
                    }
                }
                None => {
                    for ((((d, &v), &g), &b), &s) in grads.zip(s2).zip(inv) {
                        *d = MaybeUninit::new(s * (g * wj - (v * s) * b));
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn finish_sums(&self, sums: &mut [T]) {
        for s in sums {
            *s = *s / self.n;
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

/// Input VJP over whole units: both passes of a unit run in one task.
#[derive(Clone, Copy)]
struct VjpInputWhole<'a, T> {
    args: VjpInput<'a, T>,
    plan: RowPlan,
    /// Two sets of sums per task: the totals, then the partial sums of one chunk.
    sums: SendPtr<T>,
}

impl<T: NormFloat> TaskBody for VjpInputWhole<'_, T> {
    #[inline(always)]
    fn run(self, task: usize) {
        let Self { args, plan, sums } = self;
        let slot = plan.slot();
        let stride = args.sums_per_set() * slot;
        // SAFETY: the scratch holds two sets per task, each `args.sums_per_set()` slots.
        let sums = unsafe {
            core::slice::from_raw_parts_mut(sums.as_ptr().add(task * 2 * stride), 2 * stride)
        };
        let (totals, parts) = sums.split_at_mut(stride);
        let (s1, rest) = totals.split_at_mut(slot);
        let (s2, s3) = rest.split_at_mut(slot);
        let (p1, rest) = parts.split_at_mut(slot);
        let (p2, p3) = rest.split_at_mut(slot);
        for unit in plan.units_of(task) {
            let rows = plan.whole_unit(unit);
            let centered_len = if args.mean.is_some() { rows.len } else { 0 };
            let (s1, s2, s3) = (
                &mut s1[..rows.len],
                &mut s2[..rows.len],
                &mut s3[..centered_len],
            );
            let (p1, p2, p3) = (
                &mut p1[..rows.len],
                &mut p2[..rows.len],
                &mut p3[..centered_len],
            );
            s1.fill(T::ZERO);
            s2.fill(T::ZERO);
            s3.fill(T::ZERO);
            for c in 0..plan.chunks {
                let js = plan.chunk_range(c);
                if plan.chunks > 1 {
                    p1.fill(T::ZERO);
                    p2.fill(T::ZERO);
                    p3.fill(T::ZERO);
                    args.add_sums(rows, js, p1, p2, p3);
                    add_assign(s1, p1);
                    add_assign(s2, p2);
                    add_assign(s3, p3);
                } else {
                    args.add_sums(rows, js, s1, s2, s3);
                }
            }
            args.finish_sums(s1);
            args.finish_sums(s2);
            args.finish_sums(s3);
            // SAFETY: whole units partition the rows; these elements belong to this unit only.
            unsafe { args.write(rows, 0..args.shape.axis_len, s1, s2, s3) };
        }
    }
}

/// One input-VJP pass over chunk units: the partial sums, or (`write`) the gradient from the
/// totals, which the merge leaves in the first chunk's slots.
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
        let slot = plan.slot();
        let stride = args.sums_per_set() * slot;
        for unit in plan.units_of(task) {
            let (rows, js) = plan.chunk_unit(unit);
            // SAFETY: the summing pass writes the slots of chunk `unit` only. The writing pass
            // runs after the merge, reads slots nobody writes, and owns chunk `unit` of `out`.
            unsafe {
                if write {
                    let totals = partials.as_ptr().add(rows.o * plan.chunks * stride);
                    let totals = core::slice::from_raw_parts(totals, stride);
                    let (s1, rest) = totals.split_at(slot);
                    let (s2, s3) = rest.split_at(slot);
                    args.write(rows, js, s1, s2, s3);
                } else {
                    let sums = partials.as_ptr().add(unit * stride);
                    let sums = core::slice::from_raw_parts_mut(sums, stride);
                    sums.fill(T::ZERO);
                    let (s1, rest) = sums.split_at_mut(slot);
                    let (s2, s3) = rest.split_at_mut(slot);
                    args.add_sums(rows, js, s1, s2, s3);
                }
            }
        }
    }
}

/// Input VJP with the axis cut across tasks; partial sums merge in ascending chunk order.
fn vjp_input_by_chunk<T: NormFloat>(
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
    let set = args.sums_per_set() * plan.slot();
    for parts in partials.chunks_exact_mut(plan.chunks * set) {
        let (total, rest) = parts.split_at_mut(set);
        for part in rest.chunks_exact(set) {
            add_assign(total, part);
        }
        args.finish_sums(total);
    }
    fan_out_simd(plan.tasks, exec, body(partials, true));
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
    let mut exec = exec.limit(width);
    let width = width.get();
    // Same bits either way: splitting the entries needs no partials, but only feeds `n` tasks, and
    // reads multi-slab cells with a stride.
    let by_entry = cells.cells <= 1 || (cells.slabs == 1 && n >= width);
    let grads = usize::from(want.0) + usize::from(want.1);
    let stride = n * grads;
    let partials = if by_entry { 0 } else { cells.cells * stride };
    let mut partials = PooledScratch::<T>::acquire_zeroed(buffers, partials);
    let pool = &*partials.pool;
    let mut dw = optional_output::<T>(pool, &[n], want.0, &mut exec)?;
    let mut db = optional_output::<T>(pool, &[n], want.1, &mut exec)?;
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
