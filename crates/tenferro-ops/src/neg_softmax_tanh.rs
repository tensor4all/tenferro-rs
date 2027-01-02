//! Fused CPU chain kernel for `y = -softmax(tanh(x), axis)` on the validated
//! one-route path (tenferro-rs#3138 M2 slice 1).
//!
//! # Kernel contract
//!
//! - **One op/kernel entry**: `NegSoftmaxTanh` implements [`Op`] and executes
//!   the full chain `y = -softmax(tanh(x), axis)` in a single CPU op/kernel
//!   entry through [`Op::run`] without materializing `tanh(x)`, `softmax(...)`,
//!   or a full-size gathered copy of non-compact inputs. (Within that single
//!   op/kernel entry, the parallel long-row chunked schedule fans out across
//!   three barriered passes.)
//! - **Dtypes**: `f32` and `f64`. Other dtypes (including complex and integer
//!   types) return [`Error::Unsupported`], matching [`crate::Softmax`].
//!   Conjugation on real (`f32`/`f64`) operands is a no-op (`tenferro-core`
//!   clears `conj` for real dtypes); any operand arriving at `run` with
//!   `conj == true` is rejected with [`Error::Unsupported`].
//! - **Any axis and input layout**: views a tensor logically as
//!   `[inner, axis_len, outer]` where `inner = prod(shape[..axis])`,
//!   `axis_len = shape[axis]`, and `outer = prod(shape[axis + 1..])`.
//!   Compact column-major inputs are read directly; non-compact inputs
//!   (transposed, padded, reversed, or broadcast) are gathered in bounded
//!   tiles/chunks inside the same on-chip buffers the kernel already uses, so
//!   workspace scratch stays bounded independent of total tensor size.
//! - **Destinations**: compact overwrite targets execute natively in place;
//!   non-compact or `TargetMode::Combine` targets report
//!   [`Support::WithTemporary`](tenferro_core::op::Support::WithTemporary) so
//!   the validated entry stages a compact temporary and scatters/combines via
//!   `Engine::combine`. If `run` is ever given a non-compact target directly,
//!   it returns [`Error::Layout`] before writing any element.
//! - **Numerics**:
//!   - Prologue `t = tanh(x)` and row exponential `exp(t - m')` use
//!     `elem_simd_math::{f32, f64}::{tanh, exp}`, matching [`crate::Map`] and
//!     `strided-nn::row::softmax_row_forward`.
//!   - Row sums accumulate in `f64` for both `f32` and `f64` in eight fixed
//!     lane accumulators (contiguous) or ascending axis order (tiled), are
//!     clamped in `f64` to `f64::from(T::MIN_POSITIVE)` (propagating `NaN`),
//!     and remain in `f64` through the negated reciprocal `-(1.0_f64 / sum')`
//!     before narrowing to `T` for the final elementwise multiply.
//!   - Epilogue negation is folded into that `f64` reciprocal scale factor
//!     `neg_r = T::narrow(-(1.0_f64 / sum'))`. Flipping the sign of the
//!     multiplier is IEEE-754 bit-identical to `-(exp(s) * r)`, which matches
//!     the composite formula bit-for-bit only where the composite computes the
//!     same `r` and multiplies by it (for `f32`, keeping `sum'` in `f64`
//!     through `1.0_f64 / sum'` avoids double rounding of the reciprocal; and
//!     multiplying by the reciprocal can differ by up to 1 ulp from direct
//!     division `exp(s) / sum'`). Parity tests verify agreement against both
//!     the 3-op composite chain and a scalar `f64` oracle across tested shapes
//!     and axes.
//!   - Special values match `Softmax(tanh(x))`: `±inf` maps through `tanh` to
//!     `±1.0`; any `NaN` in a row propagates through `max` and makes the entire
//!     row `NaN` in both contiguous and tiled paths; zero-length tensors are an
//!     `Ok` no-op.
//!
//! # Long-row policy and memory passes
//!
//! The short-row vs. long-row regime (`axis_len <= short_row_elems`) depends
//! only on shape, dtype, and fixed cache constants, while task partitioning
//! (`rows_per_unit`, row-vs-chunk fan-out, and tiled column-block width) adapts
//! to `exec.budget()` / `tree_width`. Across all thread counts, the reduction
//! tree and ascending chunk/`j` order are fixed so output bits are bitwise
//! invariant across thread counts:
//!
//! - **Contiguous short rows** (`inner == 1` and
//!   `axis_len * size_of::<T>() <= SHORT_ROW_BYTES`, `32 KiB`):
//!   whole rows are grouped up to `GROUP_BYTES` (`16 KiB` when smaller rows fit)
//!   into per-task scratch so `tanh(x)` -> `max` -> shift -> `exp` -> `sum` ->
//!   `*(-1/sum')` stay L1/L2-resident on chip (schedule estimate: 1 read of
//!   `x`, 1 write of `y`).
//! - **Contiguous long rows** (`inner == 1` and
//!   `axis_len * size_of::<T>() > SHORT_ROW_BYTES`):
//!   rows are split into fixed `LONG_ROW_CHUNK_ELEMS` (`16_384` elements:
//!   `64 KiB` `f32` / `128 KiB` `f64`) chunks and evaluated in three exact
//!   passes without online recurrence (preserving `strided-nn` rounding):
//!   1. `tanh(x)` into `y` + per-chunk `max` (reads `x` once; `tanh` computed
//!      once);
//!   2. shift `y - m'` into chunk scratch + `exp` back into `y` + per-chunk
//!      `f64` sum, merged in ascending chunk order;
//!   3. scale `y` in place by `-(1.0 / sum')`.
//!
//!   When `outer` is smaller than the thread width (including a single very
//!   long row), tasks fan out over `(row, chunk)` while merging chunk partials
//!   in ascending chunk order, so output bits are invariant across thread
//!   counts.
//! - **Tiled strided rows** (`inner > 1`):
//!   column blocks of width up to `TILED_BLOCK_BYTES` (`2 MiB`, never cut below
//!   `ROW_MIN_BLOCK_BYTES` = `8 KiB` for serial cache reuse, capped so per-task
//!   scratch stays within `TILED_SCRATCH_BYTES` = `64 KiB`, and down to
//!   `MIN_BLOCK` = `16` columns when parallel tasks each hold at least
//!   `PAR_TILE_WORK_BYTES` = `4 KiB` of tile work) run the same 3-stage
//!   `tanh -> exp -> neg-scale` pipeline over `y` in place with bounded
//!   `O(block)` per-task scratch and no transpose. When a column block stays
//!   cache-resident, `x` is read once and `y` is written once to DRAM (note
//!   that the serial minimum block `ROW_MIN_BLOCK_BYTES` can exceed the
//!   nominal `2 MiB` budget for long `axis_len`, spilling intermediate passes
//!   to lower cache/DRAM); reduction stays in ascending `j = 0..axis_len`
//!   order.

use std::mem::MaybeUninit;
use std::num::NonZeroUsize;
use std::ops::{Mul, Sub};

use strided_basic::execution::{parallel_map_reduce, tree_width, KernelClass, SendPtr};
use strided_kernel::{Exec, KernelStorageElement};
use tenferro_core::{
    engine::Workspace,
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};

use crate::host::{
    arena_bytes, assume_init_slice, compact_slice, element_count, read, run_op, uninit_slice,
    write_target, Arena,
};

/// Contiguous short-row threshold in bytes (L1d per-core budget, matching
/// `strided_nn::row::ROW_CHUNK_BYTES`).
pub(crate) const SHORT_ROW_BYTES: usize = 32 * 1024;

/// Target grouping bytes for packing multiple short rows per `tanh`/`exp` call
/// so both the scratch tile and output tile fit comfortably in L1d.
const GROUP_BYTES: usize = 16 * 1024;

/// Fixed chunk length in elements for contiguous long rows (`64 KiB` `f32` /
/// `128 KiB` `f64`), matching `tenferro-cpu`'s long-row policy.
pub(crate) const LONG_ROW_CHUNK_ELEMS: usize = 16_384;

/// Cache budget in bytes of one column block in the tiled (`inner > 1`)
/// schedule, matching `strided-nn`.
const TILED_BLOCK_BYTES: usize = 2 * 1024 * 1024;

/// Maximum per-task scratch bytes in the tiled (`inner > 1`) schedule so
/// per-column accumulators (`mx`, `tmp`, `sm`, and optional `inner_offs`) stay
/// L2-resident and strictly bounded even when `axis_len` is small and `inner`
/// is very large.
const TILED_SCRATCH_BYTES: usize = 64 * 1024;

/// Narrowest row slice in bytes for cache-driven tiled blocking.
const ROW_MIN_BLOCK_BYTES: usize = 8 * 1024;

/// Minimum column-block width in elements (one 64-byte cache line of `f32`).
const MIN_BLOCK: usize = 16;

/// Minimum bytes of tile work (`block * axis_len * size_of::<T>()`) per
/// parallel tiled task before narrowing `block` down to `MIN_BLOCK`.
const PAR_TILE_WORK_BYTES: usize = 4 * 1024;

/// Lanes of the wide loop in [`row_max`].
const MAX_LANES: usize = 32;

/// Lanes of the medium loop in [`row_max`].
const SHORT_MAX_LANES: usize = 8;

/// Fused semantic operation `y = -softmax(tanh(x), axis)` along one axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::apply;
/// use tenferro_core::tensor::Tensor;
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::NegSoftmaxTanh;
///
/// let x = Tensor::new([2], &[0.0_f64, 0.0])?;
/// let y = apply(&NegSoftmaxTanh::new(0), &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[-0.5, -0.5]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NegSoftmaxTanh {
    axis: usize,
}

impl NegSoftmaxTanh {
    /// Creates `y = -softmax(tanh(x), axis)` reduced along `axis`.
    pub fn new(axis: usize) -> Self {
        Self { axis }
    }

    /// The reduced axis.
    pub fn axis(&self) -> usize {
        self.axis
    }
}

impl Op for NegSoftmaxTanh {
    fn infer(&self, _cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [input] = x else {
            return Err(Error::Shape);
        };
        if self.axis >= input.dims.len() {
            return Err(Error::Shape);
        }
        if !matches!(input.dtype, DType::F32 | DType::F64) {
            return Err(Error::Unsupported);
        }
        y.push(Meta::new(input.dtype, input.dims.clone()));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_op(self, call, |x, y, exec, work| {
            self.run_chain(x, y, exec, work)
        })
    }
}

impl NegSoftmaxTanh {
    fn run_chain(
        &self,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
        exec: Exec<'_>,
        work: Option<&mut Workspace<'_>>,
    ) -> Result<(), Error> {
        let [input] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let (view, conj) = read(*input)?;
        // `tenferro-core` clears `conj` for real dtypes (`f32`/`f64`), where
        // conjugation is a no-op; reject any remaining `conj == true` rather
        // than silently discarding it.
        if conj {
            return Err(Error::Unsupported);
        }
        match view.dtype() {
            DType::F32 => run_chain_typed::<f32>(self.axis, view, target, exec, work),
            DType::F64 => run_chain_typed::<f64>(self.axis, view, target, exec, work),
            _ => Err(Error::Unsupported),
        }
    }
}

trait ChainFloat:
    Element
    + KernelStorageElement
    + Copy
    + Send
    + Sync
    + Sub<Output = Self>
    + Mul<Output = Self>
    + PartialOrd
    + 'static
{
    const NEG_INFINITY: Self;
    const LOWEST: Self;
    const MIN_POSITIVE: Self;

    fn widen(self) -> f64;
    fn narrow(v: f64) -> Self;
    fn is_nan(self) -> bool;
    fn tanh_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool;
    fn exp_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool;
}

impl ChainFloat for f32 {
    const NEG_INFINITY: Self = f32::NEG_INFINITY;
    const LOWEST: Self = f32::MIN;
    const MIN_POSITIVE: Self = f32::MIN_POSITIVE;

    #[inline(always)]
    fn widen(self) -> f64 {
        f64::from(self)
    }

    #[inline(always)]
    fn narrow(v: f64) -> Self {
        v as f32
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }

    fn tanh_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
        elem_simd_math::f32::tanh(src, dst).is_ok()
    }

    fn exp_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
        elem_simd_math::f32::exp(src, dst).is_ok()
    }
}

impl ChainFloat for f64 {
    const NEG_INFINITY: Self = f64::NEG_INFINITY;
    const LOWEST: Self = f64::MIN;
    const MIN_POSITIVE: Self = f64::MIN_POSITIVE;

    #[inline(always)]
    fn widen(self) -> f64 {
        self
    }

    #[inline(always)]
    fn narrow(v: f64) -> Self {
        v
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }

    fn tanh_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
        elem_simd_math::f64::tanh(src, dst).is_ok()
    }

    fn exp_into(src: &[Self], dst: &mut [MaybeUninit<Self>]) -> bool {
        elem_simd_math::f64::exp(src, dst).is_ok()
    }
}

#[derive(Clone, Copy, Debug)]
struct AxisShape {
    inner: usize,
    axis_len: usize,
    outer: usize,
}

#[derive(Clone, Copy, Debug)]
enum PlanKind {
    ContiguousShort {
        rows_per_unit: usize,
        units: usize,
        tasks: usize,
    },
    ContiguousLongRows {
        tasks: usize,
    },
    ContiguousLongChunks {
        n_chunks: usize,
        tasks: usize,
    },
    Tiled {
        block: usize,
        blocks: usize,
        units: usize,
        tasks: usize,
    },
}

fn short_row_elems<T>() -> usize {
    (SHORT_ROW_BYTES / size_of::<T>().max(1)).max(1)
}

fn group_elems<T>() -> usize {
    (GROUP_BYTES / size_of::<T>().max(1)).max(1)
}

fn tiled_block_width<T>(inner: usize, axis_len: usize, outer: usize, budget: usize) -> usize {
    let size = size_of::<T>().max(1);
    let per_column = axis_len.saturating_mul(size).max(1);
    let per_col_scratch = 2 * size + size_of::<f64>() + size_of::<isize>();
    let max_by_scratch = ((TILED_SCRATCH_BYTES / per_col_scratch) / MIN_BLOCK * MIN_BLOCK)
        .max(MIN_BLOCK)
        .max(ROW_MIN_BLOCK_BYTES / size);
    let by_cache = (TILED_BLOCK_BYTES / per_column) / MIN_BLOCK * MIN_BLOCK;
    let cache = by_cache
        .max(MIN_BLOCK)
        .min(inner)
        .max(inner.min(ROW_MIN_BLOCK_BYTES / size))
        .min(max_by_scratch)
        .min(inner);
    if budget <= 1 {
        return cache;
    }
    let per_slab = budget.div_ceil(outer.max(1));
    let even = inner
        .div_ceil(per_slab)
        .div_ceil(MIN_BLOCK)
        .saturating_mul(MIN_BLOCK);
    let floor = PAR_TILE_WORK_BYTES
        .div_ceil(per_column)
        .div_ceil(MIN_BLOCK)
        .saturating_mul(MIN_BLOCK)
        .max(MIN_BLOCK);
    cache.min(even.max(floor)).min(inner)
}

fn plan_schedule<T: ChainFloat>(shape: AxisShape, len: usize, exec: &Exec<'_>) -> PlanKind {
    let budget = exec.budget().get().max(1);
    let width = tree_width(exec, KernelClass::Transcendental, len)
        .get()
        .max(1);
    if shape.inner == 1 {
        if shape.axis_len <= short_row_elems::<T>() {
            let base_group = (group_elems::<T>() / shape.axis_len.max(1)).max(1);
            let rows_per_unit = base_group.min(shape.outer.div_ceil(width).max(1)).max(1);
            let units = shape.outer.div_ceil(rows_per_unit);
            let tasks = width.min(units).max(1);
            PlanKind::ContiguousShort {
                rows_per_unit,
                units,
                tasks,
            }
        } else {
            let n_chunks = shape.axis_len.div_ceil(LONG_ROW_CHUNK_ELEMS);
            if width == 1 || shape.outer >= width {
                let tasks = width.min(shape.outer).max(1);
                PlanKind::ContiguousLongRows { tasks }
            } else {
                let total_chunks = shape.outer.saturating_mul(n_chunks);
                let tasks = width.min(total_chunks).max(1);
                PlanKind::ContiguousLongChunks { n_chunks, tasks }
            }
        }
    } else {
        let block = tiled_block_width::<T>(shape.inner, shape.axis_len, shape.outer, budget);
        let blocks = shape.inner.div_ceil(block);
        let units = blocks.saturating_mul(shape.outer);
        let tasks = width.min(units).max(1);
        PlanKind::Tiled {
            block,
            blocks,
            units,
            tasks,
        }
    }
}

#[derive(Clone, Copy)]
enum InputSource<'a, T> {
    Compact(&'a [T]),
    Strided(StridedInput<'a, T>),
}

#[derive(Clone, Copy)]
struct StridedInput<'a, T> {
    data: &'a [T],
    offset: isize,
    inner_dims: &'a [usize],
    inner_strides: &'a [isize],
    inner_linear_stride: Option<isize>,
    axis_stride: isize,
    outer_dims: &'a [usize],
    outer_strides: &'a [isize],
    outer_linear_stride: Option<isize>,
}

/// Returns `Some(stride)` when column-major flat coordinates across `dims`
/// address elements linearly as `flat * stride`.
fn linear_stride(dims: &[usize], strides: &[isize]) -> Option<isize> {
    let mut prod = 1_usize;
    let mut base: Option<isize> = None;
    for (&dim, &st) in dims.iter().zip(strides) {
        if dim <= 1 {
            continue;
        }
        match base {
            None => base = Some(st),
            Some(b) => {
                let prod_i = isize::try_from(prod).ok()?;
                if b.checked_mul(prod_i) != Some(st) {
                    return None;
                }
            }
        }
        prod = prod.checked_mul(dim)?;
    }
    Some(base.unwrap_or(0))
}

impl<'a, T: Copy> StridedInput<'a, T> {
    fn new(
        data: &'a [T],
        dims: &'a [usize],
        strides: &'a [isize],
        offset: isize,
        axis: usize,
    ) -> Self {
        let inner_dims = &dims[..axis];
        let inner_strides = &strides[..axis];
        let outer_dims = &dims[axis + 1..];
        let outer_strides = &strides[axis + 1..];
        Self {
            data,
            offset,
            inner_dims,
            inner_strides,
            inner_linear_stride: linear_stride(inner_dims, inner_strides),
            axis_stride: strides[axis],
            outer_dims,
            outer_strides,
            outer_linear_stride: linear_stride(outer_dims, outer_strides),
        }
    }

    #[inline(always)]
    fn outer_offset(&self, mut flat: usize) -> isize {
        if let Some(s) = self.outer_linear_stride {
            return self.offset.wrapping_add((flat as isize).wrapping_mul(s));
        }
        let mut off = self.offset;
        for (&dim, &st) in self.outer_dims.iter().zip(self.outer_strides) {
            if dim > 1 {
                let c = flat % dim;
                flat /= dim;
                off = off.wrapping_add((c as isize).wrapping_mul(st));
            }
        }
        off
    }

    #[inline(always)]
    fn gather_axis_slice<'b>(
        &self,
        row_base: isize,
        lo: usize,
        dst: &'b mut [MaybeUninit<T>],
    ) -> &'b [T] {
        let w = dst.len();
        let mut idx = row_base.wrapping_add((lo as isize).wrapping_mul(self.axis_stride));
        if self.axis_stride == 1 {
            let start = idx as usize;
            dst.write_copy_of_slice(&self.data[start..start + w]);
        } else if self.axis_stride == 0 {
            let val = self.data[idx as usize];
            dst.fill(MaybeUninit::new(val));
        } else {
            for slot in dst.iter_mut() {
                slot.write(self.data[idx as usize]);
                idx = idx.wrapping_add(self.axis_stride);
            }
        }
        // SAFETY: every slot of `dst` was just written.
        unsafe { assume_init_slice(dst) }
    }

    #[inline(always)]
    fn fill_inner_offsets<'b>(&self, col: usize, out: &'b mut [MaybeUninit<isize>]) -> &'b [isize] {
        let w = out.len();
        if let Some(s) = self.inner_linear_stride {
            let mut off = (col as isize).wrapping_mul(s);
            for slot in out.iter_mut() {
                slot.write(off);
                off = off.wrapping_add(s);
            }
            // SAFETY: every slot of `out` was just written.
            return unsafe { assume_init_slice(out) };
        }
        let rank = self.inner_dims.len();
        if rank <= 8 {
            let mut coords = [0usize; 8];
            let mut flat = col;
            let mut off = 0isize;
            for ((coord, &dim), &st) in coords[..rank]
                .iter_mut()
                .zip(self.inner_dims)
                .zip(self.inner_strides)
            {
                if dim > 1 {
                    let c = flat % dim;
                    flat /= dim;
                    *coord = c;
                    off = off.wrapping_add((c as isize).wrapping_mul(st));
                }
            }
            for (k, slot) in out.iter_mut().enumerate() {
                slot.write(off);
                if k + 1 < w {
                    for ((coord, &dim), &st) in coords[..rank]
                        .iter_mut()
                        .zip(self.inner_dims)
                        .zip(self.inner_strides)
                    {
                        if dim <= 1 {
                            continue;
                        }
                        *coord += 1;
                        if *coord < dim {
                            off = off.wrapping_add(st);
                            break;
                        }
                        *coord = 0;
                        off = off.wrapping_sub(((dim - 1) as isize).wrapping_mul(st));
                    }
                }
            }
        } else {
            for (k, slot) in out.iter_mut().enumerate() {
                let mut flat = col + k;
                let mut off = 0isize;
                for (&dim, &st) in self.inner_dims.iter().zip(self.inner_strides) {
                    if dim > 1 {
                        let c = flat % dim;
                        flat /= dim;
                        off = off.wrapping_add((c as isize).wrapping_mul(st));
                    }
                }
                slot.write(off);
            }
        }
        // SAFETY: every slot of `out` was just written.
        unsafe { assume_init_slice(out) }
    }
}

fn scratch_bytes<T: ChainFloat>(
    plan: PlanKind,
    axis_shape: AxisShape,
    need_inner_offsets: bool,
) -> usize {
    match plan {
        PlanKind::ContiguousShort {
            rows_per_unit,
            tasks,
            ..
        } => {
            let per_task = rows_per_unit.min(axis_shape.outer) * axis_shape.axis_len;
            arena_bytes::<T>(tasks.saturating_mul(per_task))
        }
        PlanKind::ContiguousLongRows { tasks } => {
            arena_bytes::<T>(tasks.saturating_mul(LONG_ROW_CHUNK_ELEMS))
        }
        PlanKind::ContiguousLongChunks { n_chunks, tasks } => {
            let total_chunks = axis_shape.outer.saturating_mul(n_chunks);
            arena_bytes::<T>(total_chunks)
                .saturating_add(arena_bytes::<f64>(total_chunks))
                .saturating_add(arena_bytes::<T>(axis_shape.outer))
                .saturating_add(arena_bytes::<T>(axis_shape.outer))
                .saturating_add(arena_bytes::<T>(tasks.saturating_mul(LONG_ROW_CHUNK_ELEMS)))
        }
        PlanKind::Tiled { block, tasks, .. } => {
            let n = tasks.saturating_mul(block);
            let base = arena_bytes::<T>(n)
                .saturating_add(arena_bytes::<T>(n))
                .saturating_add(arena_bytes::<f64>(n));
            if need_inner_offsets {
                base.saturating_add(arena_bytes::<isize>(n))
            } else {
                base
            }
        }
    }
}

fn run_chain_typed<T: ChainFloat>(
    axis: usize,
    input: View<'_>,
    target: &mut Target<'_>,
    exec: Exec<'_>,
    work: Option<&mut Workspace<'_>>,
) -> Result<(), Error> {
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let shape = view.dims();
    if axis >= shape.len() {
        return Err(Error::Shape);
    }
    let len = element_count(shape).ok_or(Error::Shape)?;
    if target.layout().dims() != shape {
        return Err(Error::Shape);
    }
    if !target.layout().is_compact() {
        return Err(Error::Layout);
    }
    crate::path_counters::record_neg_softmax_tanh();
    if len == 0 {
        return write_target::<T>(target, |_, _, _| Ok(()));
    }

    let axis_shape = AxisShape {
        inner: shape[..axis].iter().product(),
        axis_len: shape[axis],
        outer: shape[axis + 1..].iter().product(),
    };
    let x_source = match compact_slice(&view) {
        Some(slice) => InputSource::Compact(slice),
        None => InputSource::Strided(StridedInput::new(
            view.data(),
            view.dims(),
            view.strides(),
            view.offset(),
            axis,
        )),
    };
    let plan = plan_schedule::<T>(axis_shape, len, &exec);
    let need_inner_offsets = matches!(
        (plan, x_source),
        (PlanKind::Tiled { .. }, InputSource::Strided(s)) if s.inner_linear_stride.is_none()
    );
    let total_bytes = scratch_bytes::<T>(plan, axis_shape, need_inner_offsets);

    let mut owned = Vec::<u128>::new();
    let mut empty: [MaybeUninit<u8>; 0] = [];
    let bytes: &mut [MaybeUninit<u8>] = if total_bytes == 0 {
        &mut empty[..]
    } else {
        match work {
            Some(work) => work.byte_scratch(total_bytes)?,
            None => {
                owned.resize(total_bytes.div_ceil(16), 0);
                // SAFETY: `owned` outlives `arena` and is 16-byte aligned for every scalar.
                unsafe {
                    std::slice::from_raw_parts_mut(
                        owned.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                        total_bytes,
                    )
                }
            }
        }
    };

    let mut arena = Arena::new(bytes);

    write_target::<T>(target, |dest, _, _| {
        if dest.len() != len {
            return Err(Error::Shape);
        }
        execute_plan(
            plan,
            axis_shape,
            x_source,
            dest,
            need_inner_offsets,
            &mut arena,
            exec,
        );
        Ok(())
    })
}

fn execute_plan<T: ChainFloat>(
    plan: PlanKind,
    shape: AxisShape,
    x: InputSource<'_, T>,
    y: &mut [MaybeUninit<T>],
    need_inner_offsets: bool,
    arena: &mut Arena<'_>,
    exec: Exec<'_>,
) {
    match plan {
        PlanKind::ContiguousShort {
            rows_per_unit,
            units,
            tasks,
        } => {
            let per_task = rows_per_unit.min(shape.outer) * shape.axis_len;
            let scratch = arena.take::<T>(tasks * per_task);
            run_contiguous_short(
                shape,
                rows_per_unit,
                units,
                tasks,
                per_task,
                x,
                y,
                scratch,
                exec,
            );
        }
        PlanKind::ContiguousLongRows { tasks } => {
            let scratch = arena.take::<T>(tasks * LONG_ROW_CHUNK_ELEMS);
            run_contiguous_long_rows(shape, tasks, x, y, scratch, exec);
        }
        PlanKind::ContiguousLongChunks { n_chunks, tasks } => {
            let total_chunks = shape.outer * n_chunks;
            let chunk_maxs = arena.take::<T>(total_chunks);
            let chunk_sums = arena.take::<f64>(total_chunks);
            let row_maxs = arena.take::<T>(shape.outer);
            let row_neg_r = arena.take::<T>(shape.outer);
            let scratch = arena.take::<T>(tasks * LONG_ROW_CHUNK_ELEMS);
            run_contiguous_long_chunks(
                shape, n_chunks, tasks, x, y, chunk_maxs, chunk_sums, row_maxs, row_neg_r, scratch,
                exec,
            );
        }
        PlanKind::Tiled {
            block,
            blocks,
            units,
            tasks,
        } => {
            let mx = arena.take::<T>(tasks * block);
            let tmp = arena.take::<T>(tasks * block);
            let sm = arena.take::<f64>(tasks * block);
            let inner_offs = if need_inner_offsets {
                arena.take::<isize>(tasks * block)
            } else {
                &mut []
            };
            run_tiled(
                shape, block, blocks, units, tasks, x, y, mx, tmp, sm, inner_offs, exec,
            );
        }
    }
}

/// Runs `tasks` tasks in parallel through `exec`, each inside one `pulp`
/// runtime SIMD dispatch.
fn fan_out_simd<F: Fn(usize) + Sync>(tasks: usize, exec: Exec<'_>, body: F) {
    if tasks <= 1 {
        pulp::Arch::new().dispatch(SimdTask {
            body: &body,
            task: 0,
        });
        return;
    }
    let limit = NonZeroUsize::new(tasks).unwrap_or(NonZeroUsize::MIN);
    parallel_map_reduce(
        0..tasks,
        exec.limit(limit),
        &|range| {
            for task in range {
                pulp::Arch::new().dispatch(SimdTask { body: &body, task });
            }
        },
        &|(), ()| (),
    );
}

struct SimdTask<'a, F> {
    body: &'a F,
    task: usize,
}

impl<F: Fn(usize)> pulp::WithSimd for SimdTask<'_, F> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _simd: S) {
        (self.body)(self.task);
    }
}

/// SAFETY: `start..start + len` must be in bounds and disjoint across all
/// concurrent tasks.
#[inline(always)]
unsafe fn span_mut<'a, T>(ptr: SendPtr<T>, start: usize, len: usize) -> &'a mut [T] {
    // SAFETY: forwarded to caller.
    unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr().add(start), len) }
}

/// SAFETY: every element of `slots` must have been initialized.
#[inline(always)]
unsafe fn assume_init_mut<T>(slots: &mut [MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: `MaybeUninit<T>` has the same layout as `T`, and the caller guarantees init.
    unsafe { std::slice::from_raw_parts_mut(slots.as_mut_ptr().cast::<T>(), slots.len()) }
}

#[inline(always)]
fn nan_max<T: ChainFloat>(a: T, b: T) -> T {
    if (a > b) | a.is_nan() {
        a
    } else {
        b
    }
}

#[inline(always)]
fn clamp_max<T: ChainFloat>(m: T) -> T {
    nan_max(m, T::LOWEST)
}

/// Clamps an `f64`-accumulated row sum in `f64` (propagating `NaN`), computes
/// the negated reciprocal in `f64`, and narrows to `T` once for scaling.
#[inline(always)]
fn neg_recip_wide_sum<T: ChainFloat>(s: f64) -> T {
    let clamped = nan_max(s, T::MIN_POSITIVE.widen());
    T::narrow(-(1.0_f64 / clamped))
}

#[inline(always)]
fn tanh_slots<'a, T: ChainFloat>(src: &[T], dst: &'a mut [MaybeUninit<T>]) -> &'a mut [T] {
    assert!(T::tanh_into(src, dst), "equal lengths");
    // SAFETY: `tanh_into` returned `true` and wrote every slot of `dst`.
    unsafe { assume_init_mut(dst) }
}

#[inline(always)]
fn exp_slots<'a, T: ChainFloat>(src: &[T], dst: &'a mut [MaybeUninit<T>]) -> &'a mut [T] {
    assert!(T::exp_into(src, dst), "equal lengths");
    // SAFETY: `exp_into` returned `true` and wrote every slot of `dst`.
    unsafe { assume_init_mut(dst) }
}

/// Maximum of entries of `x`, propagating `NaN` (`-inf` if empty).
///
/// Any `NaN` at any position in a row makes `m` and every output in the row
/// `NaN`, matching the tiled path and `Softmax(tanh(x))`.
#[inline(always)]
fn row_max<T: ChainFloat>(x: &[T]) -> T {
    let (wide, rest) = x.as_chunks::<MAX_LANES>();
    let (short, tail) = rest.as_chunks::<SHORT_MAX_LANES>();
    let mut m = T::NEG_INFINITY;
    if !wide.is_empty() {
        m = chunks_max(wide);
    }
    if !short.is_empty() {
        m = nan_max(m, chunks_max(short));
    }
    for &v in tail {
        m = nan_max(m, v);
    }
    m
}

#[inline(always)]
fn chunks_max<T: ChainFloat, const L: usize>(chunks: &[[T; L]]) -> T {
    let mut acc = [T::NEG_INFINITY; L];
    for c in chunks {
        for k in 0..L {
            acc[k] = nan_max(acc[k], c[k]);
        }
    }
    acc.iter().fold(T::NEG_INFINITY, |m, &v| nan_max(m, v))
}

/// Fixed 8-lane `f64` sum of a slice, combined in a fixed balanced tree so
/// rounding is independent of thread count and SIMD width.
#[inline(always)]
fn wide_sum_8<T: ChainFloat>(x: &[T]) -> f64 {
    let mut acc = [0.0_f64; 8];
    let (chunks, tail) = x.as_chunks::<8>();
    for c in chunks {
        for k in 0..8 {
            acc[k] += c[k].widen();
        }
    }
    for k in 0..8 {
        if k < tail.len() {
            acc[k] += tail[k].widen();
        }
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

#[inline(always)]
fn shift_in_place<T: ChainFloat>(row: &mut [T], m: T) {
    for v in row {
        *v = *v - m;
    }
}

#[inline(always)]
fn shift_into<T: ChainFloat>(src: &[T], dst: &mut [MaybeUninit<T>], m: T) {
    for (slot, &v) in dst.iter_mut().zip(src) {
        slot.write(v - m);
    }
}

#[inline(always)]
fn scale_in_place<T: ChainFloat>(row: &mut [T], factor: T) {
    for v in row {
        *v = *v * factor;
    }
}

// ------------------------------------------------------------ Contiguous short

#[allow(clippy::too_many_arguments)]
fn run_contiguous_short<T: ChainFloat>(
    shape: AxisShape,
    rows_per_unit: usize,
    units: usize,
    tasks: usize,
    per_task: usize,
    x: InputSource<'_, T>,
    y: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    exec: Exec<'_>,
) {
    let n = shape.axis_len;
    let units_per_task = units.div_ceil(tasks);
    let actual_tasks = units.div_ceil(units_per_task);
    let y_ptr = SendPtr(y.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    fan_out_simd(
        actual_tasks,
        exec,
        #[inline(always)]
        |task| {
            let u0 = task * units_per_task;
            let u1 = (u0 + units_per_task).min(units);
            // SAFETY: each task gets its own disjoint `[task * per_task .. +per_task]` region.
            let tmp = unsafe { span_mut(s_ptr, task * per_task, per_task) };
            for u in u0..u1 {
                let r0 = u * rows_per_unit;
                let r1 = (r0 + rows_per_unit).min(shape.outer);
                let span = (r1 - r0) * n;
                // SAFETY: unit `u` owns rows `r0..r1`, disjoint across tasks and within `y`.
                let yg = unsafe { span_mut(y_ptr, r0 * n, span) };
                let t = match x {
                    InputSource::Compact(slice) => {
                        tanh_slots(&slice[r0 * n..r1 * n], &mut tmp[..span])
                    }
                    InputSource::Strided(s) => {
                        for (ri, r) in (r0..r1).enumerate() {
                            let row_base = s.outer_offset(r);
                            s.gather_axis_slice(row_base, 0, &mut yg[ri * n..(ri + 1) * n]);
                        }
                        // SAFETY: the loop above initialized every slot of `yg[..span]`.
                        let xg = unsafe { assume_init_slice(yg) };
                        tanh_slots(xg, &mut tmp[..span])
                    }
                };
                for tr in t.chunks_mut(n) {
                    let m = clamp_max(row_max(tr));
                    shift_in_place(tr, m);
                }
                let e = exp_slots(t, yg);
                for er in e.chunks_mut(n) {
                    let neg_r = neg_recip_wide_sum::<T>(wide_sum_8(er));
                    scale_in_place(er, neg_r);
                }
            }
        },
    );
}

// ------------------------------------------------------------- Contiguous long

fn run_contiguous_long_rows<T: ChainFloat>(
    shape: AxisShape,
    tasks: usize,
    x: InputSource<'_, T>,
    y: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    exec: Exec<'_>,
) {
    let n = shape.axis_len;
    let c = LONG_ROW_CHUNK_ELEMS;
    let rows_per_task = shape.outer.div_ceil(tasks);
    let actual_tasks = shape.outer.div_ceil(rows_per_task);
    let y_ptr = SendPtr(y.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());
    fan_out_simd(
        actual_tasks,
        exec,
        #[inline(always)]
        |task| {
            let r0 = task * rows_per_task;
            let r1 = (r0 + rows_per_task).min(shape.outer);
            // SAFETY: disjoint per-task chunk scratch of `LONG_ROW_CHUNK_ELEMS`.
            let tmp = unsafe { span_mut(s_ptr, task * c, c) };
            for r in r0..r1 {
                let base = r * n;
                // SAFETY: row `r` belongs exclusively to this task and lies in bounds of `y`.
                let yr_uninit = unsafe { span_mut(y_ptr, base, n) };

                // Pass 1: tanh(x) -> y, per-chunk max merged in ascending order.
                let mut m = T::NEG_INFINITY;
                let mut lo = 0;
                match x {
                    InputSource::Compact(slice) => {
                        let xr = &slice[base..base + n];
                        while lo < n {
                            let w = c.min(n - lo);
                            let tc = tanh_slots(&xr[lo..lo + w], &mut yr_uninit[lo..lo + w]);
                            m = nan_max(m, row_max(tc));
                            lo += w;
                        }
                    }
                    InputSource::Strided(s) => {
                        let row_base = s.outer_offset(r);
                        while lo < n {
                            let w = c.min(n - lo);
                            let tc = if s.axis_stride == 1 {
                                let start = row_base.wrapping_add(lo as isize) as usize;
                                tanh_slots(&s.data[start..start + w], &mut yr_uninit[lo..lo + w])
                            } else {
                                let xc = s.gather_axis_slice(row_base, lo, &mut tmp[..w]);
                                tanh_slots(xc, &mut yr_uninit[lo..lo + w])
                            };
                            m = nan_max(m, row_max(tc));
                            lo += w;
                        }
                    }
                }
                let m = clamp_max(m);
                // SAFETY: Pass 1 wrote every chunk of `yr_uninit`.
                let yr = unsafe { assume_init_mut(yr_uninit) };

                // Pass 2: shift y -> tmp, exp(tmp) -> y, per-chunk f64 sum in ascending order.
                let mut total = 0.0_f64;
                let mut lo = 0;
                while lo < n {
                    let w = c.min(n - lo);
                    let t = &mut tmp[..w];
                    shift_into(&yr[lo..lo + w], t, m);
                    // SAFETY: `shift_into` initialized every slot of `t`.
                    let s = unsafe { assume_init_mut(t) };
                    // SAFETY: `exp_slots` overwrites every slot of the chunk before reading.
                    let yc_uninit = unsafe { uninit_slice(&mut yr[lo..lo + w]) };
                    let ec = exp_slots(s, yc_uninit);
                    total += wide_sum_8(ec);
                    lo += w;
                }
                let neg_r = neg_recip_wide_sum::<T>(total);

                // Pass 3: scale y in place by -1 / sum'.
                scale_in_place(yr, neg_r);
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn run_contiguous_long_chunks<T: ChainFloat>(
    shape: AxisShape,
    n_chunks: usize,
    tasks: usize,
    x: InputSource<'_, T>,
    y: &mut [MaybeUninit<T>],
    chunk_maxs: &mut [MaybeUninit<T>],
    chunk_sums: &mut [MaybeUninit<f64>],
    row_maxs: &mut [MaybeUninit<T>],
    row_neg_r: &mut [MaybeUninit<T>],
    scratch: &mut [MaybeUninit<T>],
    mut exec: Exec<'_>,
) {
    let n = shape.axis_len;
    let c = LONG_ROW_CHUNK_ELEMS;
    let total_chunks = shape.outer * n_chunks;
    let chunks_per_task = total_chunks.div_ceil(tasks);
    let actual_tasks = total_chunks.div_ceil(chunks_per_task);

    let y_ptr = SendPtr(y.as_mut_ptr());
    let cm_ptr = SendPtr(chunk_maxs.as_mut_ptr());
    let cs_ptr = SendPtr(chunk_sums.as_mut_ptr());
    let s_ptr = SendPtr(scratch.as_mut_ptr());

    // Pass 1: tanh(x) -> y and per-chunk max across (row, chunk).
    fan_out_simd(
        actual_tasks,
        exec.reborrow(),
        #[inline(always)]
        |task| {
            let u0 = task * chunks_per_task;
            let u1 = (u0 + chunks_per_task).min(total_chunks);
            // SAFETY: disjoint per-task scratch chunk of `LONG_ROW_CHUNK_ELEMS`.
            let tmp = unsafe { span_mut(s_ptr, task * c, c) };
            for u in u0..u1 {
                let r = u / n_chunks;
                let ci = u % n_chunks;
                let lo = ci * c;
                let w = c.min(n - lo);
                let base = r * n + lo;
                // SAFETY: distinct `u` addresses disjoint `(row, chunk)` spans in `y`.
                let yc = unsafe { span_mut(y_ptr, base, w) };
                let tc = match x {
                    InputSource::Compact(slice) => tanh_slots(&slice[base..base + w], yc),
                    InputSource::Strided(s) => {
                        let row_base = s.outer_offset(r);
                        if s.axis_stride == 1 {
                            let start = row_base.wrapping_add(lo as isize) as usize;
                            tanh_slots(&s.data[start..start + w], yc)
                        } else {
                            let xc = s.gather_axis_slice(row_base, lo, &mut tmp[..w]);
                            tanh_slots(xc, yc)
                        }
                    }
                };
                // SAFETY: distinct `u` owns `chunk_maxs[u]`.
                unsafe { cm_ptr.as_ptr().add(u).write(MaybeUninit::new(row_max(tc))) };
            }
        },
    );

    // Serial merge of chunk maxes in ascending chunk order per row.
    // SAFETY: Pass 1 wrote every `chunk_maxs[0..total_chunks]`.
    let chunk_maxs = unsafe { assume_init_mut(chunk_maxs) };
    for r in 0..shape.outer {
        let row_cm = &chunk_maxs[r * n_chunks..(r + 1) * n_chunks];
        let m = row_cm
            .iter()
            .fold(T::NEG_INFINITY, |acc, &v| nan_max(acc, v));
        row_maxs[r].write(clamp_max(m));
    }
    // SAFETY: loop above wrote every `row_maxs[0..outer]`.
    let row_maxs: &[T] = unsafe { assume_init_mut(row_maxs) };

    // Pass 2: shift y - m' -> tmp, exp(tmp) -> y, per-chunk f64 sum.
    fan_out_simd(
        actual_tasks,
        exec.reborrow(),
        #[inline(always)]
        |task| {
            let u0 = task * chunks_per_task;
            let u1 = (u0 + chunks_per_task).min(total_chunks);
            // SAFETY: disjoint per-task scratch chunk of `LONG_ROW_CHUNK_ELEMS`.
            let tmp = unsafe { span_mut(s_ptr, task * c, c) };
            for u in u0..u1 {
                let r = u / n_chunks;
                let ci = u % n_chunks;
                let lo = ci * c;
                let w = c.min(n - lo);
                let base = r * n + lo;
                // SAFETY: Pass 1 initialized `y[base..base + w]`, and distinct `u` owns this span.
                let yc_init = unsafe { assume_init_mut(span_mut(y_ptr, base, w)) };
                let t = &mut tmp[..w];
                shift_into(yc_init, t, row_maxs[r]);
                // SAFETY: `shift_into` initialized every slot of `t`.
                let s = unsafe { assume_init_mut(t) };
                // SAFETY: `exp_slots` overwrites every slot of `yc_uninit`.
                let yc_uninit = unsafe { uninit_slice(yc_init) };
                let ec = exp_slots(s, yc_uninit);
                // SAFETY: distinct `u` owns `chunk_sums[u]`.
                unsafe {
                    cs_ptr
                        .as_ptr()
                        .add(u)
                        .write(MaybeUninit::new(wide_sum_8(ec)));
                }
            }
        },
    );

    // Serial merge of chunk sums in ascending chunk order per row.
    // SAFETY: Pass 2 wrote every `chunk_sums[0..total_chunks]`.
    let chunk_sums = unsafe { assume_init_mut(chunk_sums) };
    for r in 0..shape.outer {
        let row_cs = &chunk_sums[r * n_chunks..(r + 1) * n_chunks];
        let mut total = 0.0_f64;
        for &part in row_cs {
            total += part;
        }
        row_neg_r[r].write(neg_recip_wide_sum::<T>(total));
    }
    // SAFETY: loop above wrote every `row_neg_r[0..outer]`.
    let row_neg_r: &[T] = unsafe { assume_init_mut(row_neg_r) };

    // Pass 3: scale y in place by -1 / sum'.
    fan_out_simd(
        actual_tasks,
        exec,
        #[inline(always)]
        |task| {
            let u0 = task * chunks_per_task;
            let u1 = (u0 + chunks_per_task).min(total_chunks);
            for u in u0..u1 {
                let r = u / n_chunks;
                let ci = u % n_chunks;
                let lo = ci * c;
                let w = c.min(n - lo);
                let base = r * n + lo;
                // SAFETY: Pass 2 initialized `y[base..base + w]`, and distinct `u` owns this span.
                let yc = unsafe { assume_init_mut(span_mut(y_ptr, base, w)) };
                scale_in_place(yc, row_neg_r[r]);
            }
        },
    );
}

// ----------------------------------------------------------------------- Tiled

#[allow(clippy::too_many_arguments)]
fn run_tiled<T: ChainFloat>(
    shape: AxisShape,
    block: usize,
    blocks: usize,
    units: usize,
    tasks: usize,
    x: InputSource<'_, T>,
    y: &mut [MaybeUninit<T>],
    mx_buf: &mut [MaybeUninit<T>],
    tmp_buf: &mut [MaybeUninit<T>],
    sm_buf: &mut [MaybeUninit<f64>],
    inner_offs_buf: &mut [MaybeUninit<isize>],
    exec: Exec<'_>,
) {
    let units_per_task = units.div_ceil(tasks);
    let actual_tasks = units.div_ceil(units_per_task);
    let y_ptr = SendPtr(y.as_mut_ptr());
    let mx_ptr = SendPtr(mx_buf.as_mut_ptr());
    let tmp_ptr = SendPtr(tmp_buf.as_mut_ptr());
    let sm_ptr = SendPtr(sm_buf.as_mut_ptr());
    let io_ptr = SendPtr(inner_offs_buf.as_mut_ptr());

    fan_out_simd(
        actual_tasks,
        exec,
        #[inline(always)]
        |task| {
            let u0 = task * units_per_task;
            let u1 = (u0 + units_per_task).min(units);
            // SAFETY: each task owns its disjoint `[task * block .. +block]` scratch buffers.
            let mx_slots = unsafe { span_mut(mx_ptr, task * block, block) };
            let tmp_slots = unsafe { span_mut(tmp_ptr, task * block, block) };
            let sm_slots = unsafe { span_mut(sm_ptr, task * block, block) };

            for u in u0..u1 {
                let slab = u / blocks;
                let b = u % blocks;
                let col = b * block;
                let w = block.min(shape.inner - col);
                let base = slab * shape.inner * shape.axis_len + col;

                // Pass 1: tanh(x) -> y, running per-column max in ascending j order.
                for slot in &mut mx_slots[..w] {
                    slot.write(T::NEG_INFINITY);
                }
                // SAFETY: every slot of `mx_slots[..w]` was just written.
                let mx = unsafe { assume_init_mut(&mut mx_slots[..w]) };
                match x {
                    InputSource::Compact(slice) => {
                        for j in 0..shape.axis_len {
                            let off = base + j * shape.inner;
                            let xr = &slice[off..off + w];
                            // SAFETY: `(slab, col..col+w, j)` is in bounds and disjoint across units.
                            let yr_uninit = unsafe { span_mut(y_ptr, off, w) };
                            let tr = tanh_slots(xr, yr_uninit);
                            for (m, &v) in mx.iter_mut().zip(tr.iter()) {
                                *m = nan_max(*m, v);
                            }
                        }
                    }
                    InputSource::Strided(s) => {
                        let slab_base = s.outer_offset(slab);
                        match s.inner_linear_stride {
                            Some(1) => {
                                for j in 0..shape.axis_len {
                                    let off = base + j * shape.inner;
                                    let start = slab_base
                                        .wrapping_add((j as isize).wrapping_mul(s.axis_stride))
                                        .wrapping_add(col as isize)
                                        as usize;
                                    let xr = &s.data[start..start + w];
                                    // SAFETY: `(slab, col..col+w, j)` is in bounds and disjoint across units.
                                    let yr_uninit = unsafe { span_mut(y_ptr, off, w) };
                                    let tr = tanh_slots(xr, yr_uninit);
                                    for (m, &v) in mx.iter_mut().zip(tr.iter()) {
                                        *m = nan_max(*m, v);
                                    }
                                }
                            }
                            Some(inner_s) => {
                                let col_base =
                                    slab_base.wrapping_add((col as isize).wrapping_mul(inner_s));
                                for j in 0..shape.axis_len {
                                    let off = base + j * shape.inner;
                                    let mut idx = col_base
                                        .wrapping_add((j as isize).wrapping_mul(s.axis_stride));
                                    for slot in &mut tmp_slots[..w] {
                                        slot.write(s.data[idx as usize]);
                                        idx = idx.wrapping_add(inner_s);
                                    }
                                    // SAFETY: every slot of `tmp_slots[..w]` was just written.
                                    let xr = unsafe { assume_init_slice(&tmp_slots[..w]) };
                                    // SAFETY: `(slab, col..col+w, j)` is in bounds and disjoint across units.
                                    let yr_uninit = unsafe { span_mut(y_ptr, off, w) };
                                    let tr = tanh_slots(xr, yr_uninit);
                                    for (m, &v) in mx.iter_mut().zip(tr.iter()) {
                                        *m = nan_max(*m, v);
                                    }
                                }
                            }
                            None => {
                                // SAFETY: `inner_offs_buf` has `tasks * block` slots when `inner_linear_stride` is `None`.
                                let io_slots = unsafe { span_mut(io_ptr, task * block, block) };
                                let inner_offs = s.fill_inner_offsets(col, &mut io_slots[..w]);
                                for j in 0..shape.axis_len {
                                    let off = base + j * shape.inner;
                                    let j_base = slab_base
                                        .wrapping_add((j as isize).wrapping_mul(s.axis_stride));
                                    for (slot, &ioff) in
                                        tmp_slots[..w].iter_mut().zip(inner_offs.iter())
                                    {
                                        slot.write(s.data[j_base.wrapping_add(ioff) as usize]);
                                    }
                                    // SAFETY: every slot of `tmp_slots[..w]` was just written.
                                    let xr = unsafe { assume_init_slice(&tmp_slots[..w]) };
                                    // SAFETY: `(slab, col..col+w, j)` is in bounds and disjoint across units.
                                    let yr_uninit = unsafe { span_mut(y_ptr, off, w) };
                                    let tr = tanh_slots(xr, yr_uninit);
                                    for (m, &v) in mx.iter_mut().zip(tr.iter()) {
                                        *m = nan_max(*m, v);
                                    }
                                }
                            }
                        }
                    }
                }
                for m in mx.iter_mut() {
                    *m = clamp_max(*m);
                }

                // Pass 2: shift y - m' -> tmp, exp(tmp) -> y, running f64 per-column sum.
                for slot in &mut sm_slots[..w] {
                    slot.write(0.0_f64);
                }
                // SAFETY: every slot of `sm_slots[..w]` was just written.
                let sm = unsafe { assume_init_mut(&mut sm_slots[..w]) };
                let tmp = &mut tmp_slots[..w];
                for j in 0..shape.axis_len {
                    let off = base + j * shape.inner;
                    // SAFETY: Pass 1 initialized `y[off..off + w]`, owned exclusively by unit `u`.
                    let yr_init = unsafe { assume_init_mut(span_mut(y_ptr, off, w)) };
                    for ((slot, &v), &m) in tmp.iter_mut().zip(yr_init.iter()).zip(mx.iter()) {
                        slot.write(v - m);
                    }
                    // SAFETY: every slot of `tmp` was just written.
                    let s = unsafe { assume_init_mut(tmp) };
                    // SAFETY: `exp_slots` overwrites every slot of `yr_uninit`.
                    let yr_uninit = unsafe { uninit_slice(yr_init) };
                    let er = exp_slots(s, yr_uninit);
                    for (a, &v) in sm.iter_mut().zip(er.iter()) {
                        *a += v.widen();
                    }
                }

                // Reuse `mx` to hold the per-column negative reciprocal `-(1 / sum')`.
                for (neg_r, &a) in mx.iter_mut().zip(sm.iter()) {
                    *neg_r = neg_recip_wide_sum::<T>(a);
                }

                // Pass 3: scale y in place by -1 / sum'.
                for j in 0..shape.axis_len {
                    let off = base + j * shape.inner;
                    // SAFETY: Pass 2 initialized `y[off..off + w]`, owned exclusively by unit `u`.
                    let yr = unsafe { assume_init_mut(span_mut(y_ptr, off, w)) };
                    for (v, &r) in yr.iter_mut().zip(mx.iter()) {
                        *v = *v * r;
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neg_recip_wide_sum_keeps_f32_reciprocal_in_f64_and_propagates_nan() {
        // Choose an f64 sum whose rounding to f32 before division differs from
        // computing -(1.0_f64 / s) in f64 and narrowing once.
        let s = 1.0_f64 + 0.51_f64 * 2.0_f64.powi(-23);
        let expected = (-(1.0_f64 / s)) as f32;
        let narrowed_first = -(1.0_f32 / (s as f32));
        assert_ne!(expected.to_bits(), narrowed_first.to_bits());
        assert_eq!(neg_recip_wide_sum::<f32>(s).to_bits(), expected.to_bits());

        // Zero clamps to f64::from(T::MIN_POSITIVE) so f32 reciprocal stays finite.
        let zero32 = neg_recip_wide_sum::<f32>(0.0);
        assert!(zero32.is_finite() && zero32 < 0.0);
        let zero64 = neg_recip_wide_sum::<f64>(0.0);
        assert!(zero64.is_finite() && zero64 < 0.0);

        // NaN propagates for both f32 and f64.
        assert!(neg_recip_wide_sum::<f32>(f64::NAN).is_nan());
        assert!(neg_recip_wide_sum::<f64>(f64::NAN).is_nan());
    }

    #[test]
    fn row_max_propagates_nan_at_any_position() {
        for len in [1usize, 3, 7, 8, 9, 31, 32, 33, 45, 73] {
            for nan_pos in [0, len / 2, len - 1] {
                let mut v64: Vec<f64> = (0..len).map(|i| (i as f64) * 0.25 - 1.0).collect();
                v64[nan_pos] = f64::NAN;
                assert!(
                    row_max(&v64).is_nan(),
                    "f64 row_max missed NaN at pos={nan_pos} len={len}"
                );

                let mut v32: Vec<f32> = (0..len).map(|i| (i as f32) * 0.25 - 1.0).collect();
                v32[nan_pos] = f32::NAN;
                assert!(
                    row_max(&v32).is_nan(),
                    "f32 row_max missed NaN at pos={nan_pos} len={len}"
                );
            }
        }
    }

    #[test]
    fn scratch_bytes_stays_bounded_below_input_size_for_large_shapes() {
        let exec = Exec::serial();
        let cases: &[(AxisShape, bool)] = &[
            // Contiguous short: [1024, 1024] axis=0
            (
                AxisShape {
                    inner: 1,
                    axis_len: 1024,
                    outer: 1024,
                },
                false,
            ),
            // Contiguous long: [20_005, 16] axis=0
            (
                AxisShape {
                    inner: 1,
                    axis_len: 20_005,
                    outer: 16,
                },
                false,
            ),
            // Tiled 2D: [1024, 1024] axis=1
            (
                AxisShape {
                    inner: 1024,
                    axis_len: 1024,
                    outer: 1,
                },
                false,
            ),
            // Tiled wide inner, short axis: [100_000, 2] axis=1 (non-linear inner)
            (
                AxisShape {
                    inner: 100_000,
                    axis_len: 2,
                    outer: 1,
                },
                true,
            ),
            // Tiled 3D non-linear inner: [64, 64, 256] axis=2
            (
                AxisShape {
                    inner: 4096,
                    axis_len: 256,
                    outer: 1,
                },
                true,
            ),
        ];

        for &(shape, need_inner_offsets) in cases {
            let len = shape.inner * shape.axis_len * shape.outer;

            let plan64 = plan_schedule::<f64>(shape, len, &exec);
            let bytes64 = scratch_bytes::<f64>(plan64, shape, need_inner_offsets);
            let input_bytes64 = len * size_of::<f64>();
            assert!(
                bytes64 < input_bytes64 / 4,
                "f64 scratch {bytes64} not well below input size {input_bytes64} for {shape:?}"
            );

            let plan32 = plan_schedule::<f32>(shape, len, &exec);
            let bytes32 = scratch_bytes::<f32>(plan32, shape, need_inner_offsets);
            let input_bytes32 = len * size_of::<f32>();
            assert!(
                bytes32 < input_bytes32 / 4,
                "f32 scratch {bytes32} not well below input size {input_bytes32} for {shape:?}"
            );
        }
    }
}
