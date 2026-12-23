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
//!   `(i, o)`, reduced in fixed row chunks (a function of the shape alone) whose
//!   partials combine in ascending chunk order.
//!
//! # Schedules
//!
//! - `inner == 1` (contiguous axis): one task owns whole rows; each row is reduced with
//!   eight fixed lane accumulators, so the summation order depends on the row length only.
//! - `inner > 1` (strided axis): column blocks of the tiled softmax split, accumulated in
//!   ascending axis order across the contiguous `inner` dimension (no transpose).
//!
//! Every reduction order is a function of the shape, so outputs are bitwise invariant
//! across thread counts. All fan-out goes through the caller's [`Exec`] token.

use std::mem::MaybeUninit;
use std::ops::{Add, Div, Mul, Sub};

use strided_basic::execution::{tree_width, KernelClass, SendPtr};
use strided_nn::AxisShape;
use tenferro_tensor::backend::{NormRowForward, NormRowParamGrads, NormRowParams, NormRowStats};
use tenferro_tensor::{DType, Error, Tensor, TensorRead, TensorScalar};
use threadteam::Exec;

use crate::activation::fill_pooled;
use crate::buffer_pool::{BufferPool, PoolScalar};
use crate::materialize_tensor_read;
use crate::softmax::{
    empty_tensor, fan_out, plan_tiled_split, split_axis_shape, validate_axis, PooledScratch,
    MIN_BLOCK,
};

/// Lane accumulators of the contiguous row reductions.
const LANES: usize = 8;

/// Elements per fixed `vjp_params` row chunk (shape-only, so thread-count invariant).
const PARAMS_CHUNK_ELEMS: usize = 1 << 16;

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

/// `sum(f(j))` over `0..n` with [`LANES`] fixed accumulators (same order as [`lane_sum`]).
#[inline(always)]
fn lane_sum_index<T: NormFloat>(n: usize, f: impl Fn(usize) -> T) -> T {
    let mut acc = [T::ZERO; LANES];
    let full = n / LANES * LANES;
    let mut j = 0;
    while j < full {
        for (k, slot) in acc.iter_mut().enumerate() {
            *slot = *slot + f(j + k);
        }
        j += LANES;
    }
    for (k, jj) in (full..n).enumerate() {
        acc[k] = acc[k] + f(jj);
    }
    combine_lanes(acc)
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
struct Forward<'a, T> {
    x: &'a [T],
    w: Option<&'a [T]>,
    b: Option<&'a [T]>,
    eps: T,
    n: T,
    center: bool,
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
    let axis_shape = split_axis_shape(shape, params.axis);
    let rows = axis_shape.inner * axis_shape.outer;
    let stats_shape = reduced_shape(shape, params.axis);
    if axis_shape.axis_len == 0 || rows == 0 {
        let output = empty_tensor::<T>(buffers, shape)?;
        let zeros = |buffers: &BufferPool| {
            fill_pooled::<T>(buffers, &stats_shape, |out| {
                out.fill(MaybeUninit::new(T::ZERO));
            })
        };
        let mean = (params.emit_stats && params.center)
            .then(|| zeros(buffers))
            .transpose()?;
        let inv = params.emit_stats.then(|| zeros(buffers)).transpose()?;
        return Ok(NormRowForward { output, mean, inv });
    }

    let x = Compact::new::<T>(buffers, OP, input, exec.reborrow())?;
    let w = weight
        .map(|w| Compact::new::<T>(buffers, OP, w, exec.reborrow()))
        .transpose()?;
    let b = bias
        .map(|b| Compact::new::<T>(buffers, OP, b, exec.reborrow()))
        .transpose()?;
    let args = Forward {
        x: x.slice::<T>()?,
        w: w.as_ref().map(Compact::slice::<T>).transpose()?,
        b: b.as_ref().map(Compact::slice::<T>).transpose()?,
        eps: T::from_f64(params.eps),
        n: T::from_f64(axis_shape.axis_len as f64),
        center: params.center,
    };

    // `[mean; rows]` then `[inv; rows]`, indexed by `i + inner * o`.
    let mut stats = PooledScratch::<T>::acquire_zeroed(buffers, 2 * rows);
    let stats_ptr = SendPtr(stats.as_mut_slice().as_mut_ptr());
    let output = fill_pooled::<T>(stats.pool, shape, |out| {
        let out_ptr = SendPtr(out.as_mut_ptr());
        if axis_shape.inner == 1 {
            forward_contiguous(&args, axis_shape, out_ptr, stats_ptr, exec);
        } else {
            forward_tiled(&args, axis_shape, out_ptr, stats_ptr, exec);
        }
    })?;
    let (mean, inv) = if params.emit_stats {
        let (mean_s, inv_s) = stats.buf.split_at(rows);
        let copy = |src: &[T]| {
            fill_pooled::<T>(stats.pool, &stats_shape, |out| {
                for (dst, &v) in out.iter_mut().zip(src) {
                    *dst = MaybeUninit::new(v);
                }
            })
        };
        let mean = params.center.then(|| copy(mean_s)).transpose()?;
        (mean, Some(copy(inv_s)?))
    } else {
        (None, None)
    };
    Ok(NormRowForward { output, mean, inv })
}

/// Write one normalized row (`dst[j]` for `x[j]`) with the optional affine parameters.
#[inline(always)]
fn write_row<T: NormFloat>(
    args: &Forward<'_, T>,
    src: &[T],
    dst: &mut [MaybeUninit<T>],
    mean: T,
    inv: T,
) {
    let center = args.center;
    let norm = |v: T| if center { (v - mean) * inv } else { v * inv };
    match (args.w, args.b) {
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

fn forward_contiguous<T: NormFloat>(
    args: &Forward<'_, T>,
    shape: AxisShape,
    out_ptr: SendPtr<MaybeUninit<T>>,
    stats_ptr: SendPtr<T>,
    exec: Exec<'_>,
) {
    let n = shape.axis_len;
    let rows = shape.outer;
    let width = tree_width(&exec, KernelClass::Reduce, args.x.len());
    let exec = exec.limit(width);
    let tasks = width.get().min(rows).max(1);
    let per_task = rows.div_ceil(tasks);
    let tasks = rows.div_ceil(per_task);
    fan_out(tasks, exec, |task| {
        let r0 = task * per_task;
        let r1 = (r0 + per_task).min(rows);
        for r in r0..r1 {
            let src = &args.x[r * n..(r + 1) * n];
            let (mean, var) = if args.center {
                let mean = lane_sum(src, |v| v) / args.n;
                let ss = lane_sum(src, |v| {
                    let d = v - mean;
                    d * d
                });
                (mean, ss / args.n)
            } else {
                (T::ZERO, lane_sum(src, |v| v * v) / args.n)
            };
            let inv = T::ONE / (var + args.eps).sqrt();
            // SAFETY: rows partition `0..outer` across tasks, so the row span of `out` and
            // the stats slots `r` / `rows + r` are written by exactly one task.
            unsafe {
                *stats_ptr.as_ptr().add(r) = mean;
                *stats_ptr.as_ptr().add(rows + r) = inv;
                let dst = core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(r * n), n);
                write_row(args, src, dst, mean, inv);
            }
        }
    });
}

fn forward_tiled<T: NormFloat>(
    args: &Forward<'_, T>,
    shape: AxisShape,
    out_ptr: SendPtr<MaybeUninit<T>>,
    stats_ptr: SendPtr<T>,
    exec: Exec<'_>,
) {
    let AxisShape {
        inner,
        axis_len: n,
        outer,
    } = shape;
    let rows = inner * outer;
    let width = tree_width(&exec, KernelClass::Reduce, args.x.len());
    let exec = exec.limit(width);
    let split = plan_tiled_split(
        shape,
        size_of::<T>(),
        width.get(),
        exec.budget().get(),
        MIN_BLOCK,
    );
    fan_out(split.tasks, exec, |task| {
        let u0 = task * split.per_task;
        let u1 = (u0 + split.per_task).min(split.units);
        for unit in u0..u1 {
            let o = unit / split.blocks;
            let i0 = (unit % split.blocks) * split.block;
            let bw = split.block.min(inner - i0);
            let base = o * inner * n + i0;
            let r0 = o * inner + i0;
            // SAFETY: units partition `(block, o)` pairs, so the stats slots
            // `r0..r0 + bw` (and their `rows` offsets) belong to this unit only.
            let (mean, inv) = unsafe {
                (
                    core::slice::from_raw_parts_mut(stats_ptr.as_ptr().add(r0), bw),
                    core::slice::from_raw_parts_mut(stats_ptr.as_ptr().add(rows + r0), bw),
                )
            };
            let col = |j: usize| &args.x[base + j * inner..base + j * inner + bw];
            mean.fill(T::ZERO);
            inv.fill(T::ZERO);
            if args.center {
                for j in 0..n {
                    for (m, &v) in mean.iter_mut().zip(col(j)) {
                        *m = *m + v;
                    }
                }
                for m in mean.iter_mut() {
                    *m = *m / args.n;
                }
                // contraction-kernel-ok: centered sum of squares for the row variance, a per-column reduction fused into the NormRow pass, not a contraction.
                for j in 0..n {
                    for ((s, &m), &v) in inv.iter_mut().zip(mean.iter()).zip(col(j)) {
                        let d = v - m;
                        *s = *s + d * d;
                    }
                }
            } else {
                // contraction-kernel-ok: sum of squares for the RMS norm, a per-column reduction fused into the NormRow pass, not a contraction.
                for j in 0..n {
                    for (s, &v) in inv.iter_mut().zip(col(j)) {
                        *s = *s + v * v;
                    }
                }
            }
            for s in inv.iter_mut() {
                *s = T::ONE / (*s / args.n + args.eps).sqrt();
            }
            let center = args.center;
            for j in 0..n {
                let wj = args.w.map(|w| w[j]);
                let bj = args.b.map(|b| b[j]);
                // SAFETY: the `bw` elements at `base + j * inner` belong to this unit only.
                let dst = unsafe {
                    core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(base + j * inner), bw)
                };
                for (((d, &v), &m), &s) in
                    dst.iter_mut().zip(col(j)).zip(mean.iter()).zip(inv.iter())
                {
                    let mut y = if center { (v - m) * s } else { v * s };
                    if let Some(wj) = wj {
                        y = y * wj;
                    }
                    if let Some(bj) = bj {
                        y = y + bj;
                    }
                    *d = MaybeUninit::new(y);
                }
            }
        }
    });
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
struct VjpInput<'a, T> {
    x: &'a [T],
    dy: &'a [T],
    mean: Option<&'a [T]>,
    inv: &'a [T],
    w: Option<&'a [T]>,
    n: T,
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
    let n = ops.axis_shape.axis_len;
    if let Some(w) = &weight {
        if w.dtype() != T::dtype() {
            return Err(Error::dtype_mismatch(OP, T::dtype(), w.dtype()));
        }
        if w.shape() != [n] {
            return Err(Error::shape_mismatch(OP, vec![n], w.shape().to_vec()));
        }
    }
    if n == 0 || ops.axis_shape.inner * ops.axis_shape.outer == 0 {
        return empty_tensor::<T>(buffers, &ops.shape);
    }
    let w = weight
        .map(|w| Compact::new::<T>(buffers, OP, w, exec.reborrow()))
        .transpose()?;
    let args = VjpInput {
        x: ops.x.slice::<T>()?,
        dy: ops.dy.slice::<T>()?,
        mean: ops.mean.as_ref().map(Compact::slice::<T>).transpose()?,
        inv: ops.inv.slice::<T>()?,
        w: w.as_ref().map(Compact::slice::<T>).transpose()?,
        n: T::from_f64(n as f64),
    };
    let shape = ops.axis_shape;
    let width = tree_width(&exec, KernelClass::Reduce, args.x.len());
    let exec = exec.limit(width);
    if shape.inner == 1 {
        let rows = shape.outer;
        let tasks = width.get().min(rows).max(1);
        let per_task = rows.div_ceil(tasks);
        let tasks = rows.div_ceil(per_task);
        return fill_pooled::<T>(buffers, &ops.shape, |out| {
            let out_ptr = SendPtr(out.as_mut_ptr());
            fan_out(tasks, exec, |task| {
                let r0 = task * per_task;
                for r in r0..(r0 + per_task).min(rows) {
                    // SAFETY: rows partition `0..outer`; this task owns row `r` of `out`.
                    let dst =
                        unsafe { core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(r * n), n) };
                    vjp_input_row(&args, r * n, r, n, dst);
                }
            });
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
    let scratch_ptr = SendPtr(scratch.as_mut_slice().as_mut_ptr());
    let inner = shape.inner;
    fill_pooled::<T>(scratch.pool, &ops.shape, |out| {
        let out_ptr = SendPtr(out.as_mut_ptr());
        fan_out(split.tasks, exec, |task| {
            // SAFETY: each task owns its `2 * block` scratch slots.
            let acc = unsafe {
                core::slice::from_raw_parts_mut(
                    scratch_ptr.as_ptr().add(task * 2 * split.block),
                    2 * split.block,
                )
            };
            let u0 = task * split.per_task;
            for unit in u0..(u0 + split.per_task).min(split.units) {
                let o = unit / split.blocks;
                let i0 = (unit % split.blocks) * split.block;
                let bw = split.block.min(inner - i0);
                let base = o * inner * n + i0;
                let r0 = o * inner + i0;
                let (s1, s2) = acc.split_at_mut(split.block);
                let (s1, s2) = (&mut s1[..bw], &mut s2[..bw]);
                s1.fill(T::ZERO);
                s2.fill(T::ZERO);
                let inv = &args.inv[r0..r0 + bw];
                let mean = args.mean.map(|m| &m[r0..r0 + bw]);
                for j in 0..n {
                    let at = base + j * inner;
                    let wj = args.w.map_or(T::ONE, |w| w[j]);
                    for k in 0..bw {
                        let v = args.x[at + k];
                        let xhat = match mean {
                            Some(m) => (v - m[k]) * inv[k],
                            None => v * inv[k],
                        };
                        let g = args.dy[at + k] * wj;
                        s1[k] = s1[k] + g;
                        s2[k] = s2[k] + g * xhat;
                    }
                }
                for j in 0..n {
                    let at = base + j * inner;
                    let wj = args.w.map_or(T::ONE, |w| w[j]);
                    // SAFETY: the `bw` elements at `at` belong to this unit only.
                    let dst =
                        unsafe { core::slice::from_raw_parts_mut(out_ptr.as_ptr().add(at), bw) };
                    for (k, d) in dst.iter_mut().enumerate() {
                        let v = args.x[at + k];
                        let g = args.dy[at + k] * wj;
                        let dx = match mean {
                            Some(m) => {
                                let xhat = (v - m[k]) * inv[k];
                                inv[k] * (g - s1[k] / args.n - xhat * (s2[k] / args.n))
                            }
                            None => {
                                let xhat = v * inv[k];
                                inv[k] * (g - xhat * (s2[k] / args.n))
                            }
                        };
                        *d = MaybeUninit::new(dx);
                    }
                }
            }
        });
    })
}

/// Input VJP of one contiguous row starting at element `start`, statistics slot `r`.
#[inline(always)]
fn vjp_input_row<T: NormFloat>(
    args: &VjpInput<'_, T>,
    start: usize,
    r: usize,
    n: usize,
    dst: &mut [MaybeUninit<T>],
) {
    let x = &args.x[start..start + n];
    let dy = &args.dy[start..start + n];
    let inv = args.inv[r];
    let mean = args.mean.map(|m| m[r]);
    let xhat = |j: usize| match mean {
        Some(m) => (x[j] - m) * inv,
        None => x[j] * inv,
    };
    let g = |j: usize| match args.w {
        Some(w) => dy[j] * w[j],
        None => dy[j],
    };
    let s2 = lane_sum_index(n, |j| g(j) * xhat(j)) / args.n;
    let s1 = if mean.is_some() {
        lane_sum_index(n, g) / args.n
    } else {
        T::ZERO
    };
    for (j, d) in dst.iter_mut().enumerate() {
        let dx = if mean.is_some() {
            inv * (g(j) - s1 - xhat(j) * s2)
        } else {
            inv * (g(j) - xhat(j) * s2)
        };
        *d = MaybeUninit::new(dx);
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

fn vjp_params_typed<T: NormFloat>(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    stats: NormRowStats<'_>,
    cotangent: TensorRead<'_>,
    axis: usize,
    (has_weight, has_bias): (bool, bool),
    mut exec: Exec<'_>,
) -> crate::Result<NormRowParamGrads> {
    const OP: &str = "norm_row_vjp_params";
    let ops = vjp_operands::<T>(buffers, OP, input, stats, cotangent, axis, exec.reborrow())?;
    let AxisShape {
        inner,
        axis_len: n,
        outer,
    } = ops.axis_shape;
    let x = ops.x.slice::<T>()?;
    let dy = ops.dy.slice::<T>()?;
    let mean = ops.mean.as_ref().map(Compact::slice::<T>).transpose()?;
    let inv = ops.inv.slice::<T>()?;

    // Fixed row chunks over `outer`: a function of the shape alone.
    let slab = inner.saturating_mul(n).max(1);
    let rows_per_chunk = (PARAMS_CHUNK_ELEMS / slab).max(1);
    let chunks = outer.div_ceil(rows_per_chunk);
    let mut partials = PooledScratch::<T>::acquire_zeroed(buffers, chunks * 2 * n);
    let partial_ptr = SendPtr(partials.as_mut_slice().as_mut_ptr());
    if chunks > 0 && n > 0 && inner > 0 {
        let width = tree_width(&exec, KernelClass::Reduce, x.len());
        let exec = exec.limit(width);
        let tasks = width.get().min(chunks).max(1);
        let per_task = chunks.div_ceil(tasks);
        let tasks = chunks.div_ceil(per_task);
        fan_out(tasks, exec, |task| {
            let c0 = task * per_task;
            for c in c0..(c0 + per_task).min(chunks) {
                // SAFETY: chunk `c` owns partial slots `c * 2n .. (c + 1) * 2n`.
                let part = unsafe {
                    core::slice::from_raw_parts_mut(partial_ptr.as_ptr().add(c * 2 * n), 2 * n)
                };
                let (dw, db) = part.split_at_mut(n);
                let o0 = c * rows_per_chunk;
                for o in o0..(o0 + rows_per_chunk).min(outer) {
                    let st = &inv[o * inner..(o + 1) * inner];
                    let mu = mean.map(|m| &m[o * inner..(o + 1) * inner]);
                    for j in 0..n {
                        let at = inner * (j + n * o);
                        let xs = &x[at..at + inner];
                        let gs = &dy[at..at + inner];
                        let mut w_acc = dw[j];
                        let mut b_acc = db[j];
                        for i in 0..inner {
                            let xhat = match mu {
                                Some(m) => (xs[i] - m[i]) * st[i],
                                None => xs[i] * st[i],
                            };
                            w_acc = w_acc + gs[i] * xhat;
                            b_acc = b_acc + gs[i];
                        }
                        dw[j] = w_acc;
                        db[j] = b_acc;
                    }
                }
            }
        });
    }
    let part = &partials.buf;
    let combine = |offset: usize| {
        fill_pooled::<T>(partials.pool, &[n], |out| {
            for (j, d) in out.iter_mut().enumerate() {
                let mut acc = T::ZERO;
                for c in 0..chunks {
                    acc = acc + part[c * 2 * n + offset + j];
                }
                *d = MaybeUninit::new(acc);
            }
        })
    };
    let dweight = has_weight.then(|| combine(0)).transpose()?;
    let dbias = has_bias.then(|| combine(n)).transpose()?;
    Ok(NormRowParamGrads { dweight, dbias })
}

#[cfg(test)]
mod tests;
