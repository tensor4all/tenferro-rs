//! Reductions over arbitrary axes for the validated route.

use std::hash::{Hash, Hasher};
use std::mem::MaybeUninit;
use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use strided_kernel::{
    col_major_strides, ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut,
    ErasedReducePlan, Exec, KernelDType, KernelStorageElement, ReduceOp, StridedView,
    StridedViewMut,
};

use crate::host::{
    arena_bytes, col_major_strides_inline, element_count, gather_conj, map_strided, read,
    try_write_contiguous_target, with_host_exec, with_host_workspace, write_target, Arena,
};
use tenferro_core::{
    engine::{Execution, PlanKey, Workspace},
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};
use tenferro_cpu::one_route::CpuExt;

/// Which reduction to perform.
///
/// # Examples
///
/// ```
/// use tenferro_route_ops::ReduceKind;
/// assert_ne!(ReduceKind::Sum, ReduceKind::Mean);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceKind {
    /// Sum over the axes.
    Sum,
    /// NaN-propagating maximum over the axes.
    Max,
    /// NaN-propagating minimum over the axes.
    Min,
    /// Product over the axes.
    Prod,
    /// Sum of squares over the axes (real floats only).
    SumSquares,
    /// Arithmetic mean over the axes (floats and complex only).
    Mean,
}

/// An axis reduction, optionally keeping reduced axes with extent one.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::apply;
/// use tenferro_core::tensor::Tensor;
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::{Reduce, ReduceKind};
///
/// let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// let y = apply(&Reduce::new(ReduceKind::Sum, [0]), &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[3.0, 7.0, 11.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reduce {
    kind: ReduceKind,
    axes: Vec<usize>,
    keepdims: bool,
}

impl Reduce {
    /// The old core-op names covered by this operation.
    pub const NAMES: &'static [&'static str] = &[
        "reduce_sum",
        "reduce_max",
        "reduce_min",
        "reduce_prod",
        "reduce_sum_squares",
        "reduce_mean",
        "reduce_sum_keepdims",
        "reduce_mean_keepdims",
        "reduce_max_keepdims",
        "reduce_min_keepdims",
        "reduce_prod_keepdims",
    ];

    /// A reduction over `axes`.
    pub fn new(kind: ReduceKind, axes: impl Into<Vec<usize>>) -> Self {
        Self {
            kind,
            axes: axes.into(),
            keepdims: false,
        }
    }

    /// Keeps reduced axes in the output with extent one.
    #[must_use]
    pub fn with_keepdims(mut self, keep: bool) -> Self {
        self.keepdims = keep;
        self
    }

    /// The canonical operation registered under an old core-op name.
    pub fn named(name: &str) -> Option<Self> {
        let (kind, keepdims) = match name {
            "reduce_sum" => (ReduceKind::Sum, false),
            "reduce_max" => (ReduceKind::Max, false),
            "reduce_min" => (ReduceKind::Min, false),
            "reduce_prod" => (ReduceKind::Prod, false),
            "reduce_sum_squares" => (ReduceKind::SumSquares, false),
            "reduce_mean" => (ReduceKind::Mean, false),
            "reduce_sum_keepdims" => (ReduceKind::Sum, true),
            "reduce_mean_keepdims" => (ReduceKind::Mean, true),
            "reduce_max_keepdims" => (ReduceKind::Max, true),
            "reduce_min_keepdims" => (ReduceKind::Min, true),
            "reduce_prod_keepdims" => (ReduceKind::Prod, true),
            _ => return None,
        };
        Some(Self::new(kind, [0]).with_keepdims(keepdims))
    }

    /// The reduction kind.
    pub fn kind(&self) -> ReduceKind {
        self.kind
    }

    /// The reduced axes.
    pub fn axes(&self) -> &[usize] {
        &self.axes
    }

    /// Whether reduced axes stay in the output with extent one.
    pub fn keeps_dims(&self) -> bool {
        self.keepdims
    }
}

#[inline]
fn dtype_supported(kind: ReduceKind, dtype: DType) -> bool {
    match kind {
        ReduceKind::Sum | ReduceKind::Prod => matches!(
            dtype,
            DType::F32 | DType::F64 | DType::I32 | DType::I64 | DType::C32 | DType::C64
        ),
        ReduceKind::SumSquares => matches!(dtype, DType::F32 | DType::F64),
        ReduceKind::Max | ReduceKind::Min => {
            matches!(dtype, DType::F32 | DType::F64 | DType::I32 | DType::I64)
        }
        ReduceKind::Mean => matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64),
    }
}

fn validate_axes(axes: &[usize], rank: usize) -> Result<(), Error> {
    for (index, &axis) in axes.iter().enumerate() {
        if axis >= rank || axes[..index].contains(&axis) {
            return Err(Error::Shape);
        }
    }
    Ok(())
}

#[inline]
fn reduce_op_for(kind: ReduceKind) -> ReduceOp {
    match kind {
        ReduceKind::Sum | ReduceKind::Mean => ReduceOp::Sum,
        ReduceKind::Max => ReduceOp::Max,
        ReduceKind::Min => ReduceOp::Min,
        ReduceKind::Prod => ReduceOp::Product,
        ReduceKind::SumSquares => ReduceOp::SumSquares,
    }
}

/// Compact `Copy` plan key for contiguous reductions up to rank 8.
///
/// Non-contiguous views, `rank > 8`, conjugated complex operands, unsorted
/// multi-axis reductions, and non-contiguous targets keep the fallback path.
#[derive(Clone, Copy)]
struct ReduceKey {
    /// Packed `(dtype_bits << 16) | (reduce_op_bits << 13) | (keepdims << 12) | (rank << 8) | axes_mask`.
    meta: u32,
    dims: [usize; 8],
}

impl ReduceKey {
    #[inline]
    fn rank(self) -> usize {
        ((self.meta >> 8) & 0xF) as usize
    }

}

impl PartialEq for ReduceKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.meta != other.meta {
            return false;
        }
        let rank = self.rank();
        let mut i = 0;
        while i < rank {
            if self.dims[i] != other.dims[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl Eq for ReduceKey {}

impl Hash for ReduceKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.meta.hash(state);
        let rank = self.rank();
        self.dims[..rank].hash(state);
    }
}

/// Compact `Copy` plan key for rank-1 contiguous reductions (the common rank).
///
/// The plan cache separates this key type from [`ReduceKey`]; both yield the
/// same [`CompactReducePlan`] type.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ReduceKey1 {
    /// Same packing as [`ReduceKey::meta`], with `rank = 1` and `axes_mask = 1`.
    meta: u32,
    dim: usize,
}

#[inline]
fn dtype_bits(dtype: DType) -> Option<u32> {
    Some(match dtype {
        DType::F32 => 0,
        DType::F64 => 1,
        DType::I32 => 2,
        DType::I64 => 3,
        DType::C32 => 4,
        DType::C64 => 5,
        _ => return None,
    })
}

#[inline]
fn reduce_op_bits(kind: ReduceKind) -> u32 {
    match kind {
        ReduceKind::Sum | ReduceKind::Mean => 0,
        ReduceKind::Max => 1,
        ReduceKind::Min => 2,
        ReduceKind::Prod => 3,
        ReduceKind::SumSquares => 4,
    }
}

#[inline]
fn kept_dims_from_mask(dims: &[usize], axes_mask: u8, kept: &mut [usize; 8]) -> usize {
    let mut kept_len = 0usize;
    for (axis, &dim) in dims.iter().enumerate() {
        if (axes_mask & (1u8 << axis)) == 0 {
            kept[kept_len] = dim;
            kept_len += 1;
        }
    }
    kept_len
}

/// Cached compact reduction plan together with the input/output geometry that
/// used to be recomputed on every call.
struct CompactReducePlan {
    plan: ErasedReducePlan,
    rank: usize,
    src_dims: [usize; 8],
    src_strides: [isize; 8],
    kept: [usize; 8],
    kept_len: usize,
    kept_strides: [isize; 8],
    dest_total: usize,
}

#[cold]
#[inline(never)]
fn make_compact_reduce_plan_parts(
    meta: u32,
    dims: &[usize],
) -> Result<Arc<CompactReducePlan>, Error> {
    let rank = dims.len();
    let axes_mask = (meta & 0xFF) as u8;
    let kernel_dtype = match (meta >> 16) & 0x7 {
        0 => KernelDType::F32,
        1 => KernelDType::F64,
        2 => KernelDType::I32,
        3 => KernelDType::I64,
        4 => KernelDType::C32,
        _ => KernelDType::C64,
    };
    let reduce_op = match (meta >> 13) & 0x7 {
        0 => ReduceOp::Sum,
        1 => ReduceOp::Max,
        2 => ReduceOp::Min,
        3 => ReduceOp::Product,
        _ => ReduceOp::SumSquares,
    };
    let mut src_dims = [0usize; 8];
    src_dims[..rank].copy_from_slice(dims);
    let mut src_strides = [0isize; 8];
    col_major_strides_inline(dims, &mut src_strides);
    let mut kept = [0usize; 8];
    let kept_len = kept_dims_from_mask(dims, axes_mask, &mut kept);
    let mut kept_strides = [0isize; 8];
    col_major_strides_inline(&kept[..kept_len], &mut kept_strides);
    let dest_total = element_count(&kept[..kept_len]).ok_or(Error::Shape)?;
    let mut axes = [0usize; 8];
    let mut axes_len = 0usize;
    for axis in 0..rank {
        if (axes_mask & (1u8 << axis)) != 0 {
            axes[axes_len] = axis;
            axes_len += 1;
        }
    }
    let plan = ErasedReducePlan::compile_axes(
        kernel_dtype,
        reduce_op,
        dims,
        &src_strides[..rank],
        &kept[..kept_len],
        &kept_strides[..kept_len],
        &axes[..axes_len],
    )
    .map_err(map_strided)?;
    Ok(Arc::new(CompactReducePlan {
        plan,
        rank,
        src_dims,
        src_strides,
        kept,
        kept_len,
        kept_strides,
        dest_total,
    }))
}

#[cold]
#[inline(never)]
fn make_compact_reduce_plan(key: ReduceKey) -> Result<Arc<CompactReducePlan>, Error> {
    let rank = key.rank();
    make_compact_reduce_plan_parts(key.meta, &key.dims[..rank])
}

#[cold]
#[inline(never)]
fn make_compact_reduce_plan1(key: ReduceKey1) -> Result<Arc<CompactReducePlan>, Error> {
    make_compact_reduce_plan_parts(key.meta, &[key.dim])
}

#[inline]
fn compact_reduce_key(
    op: &Reduce,
    input: &View<'_>,
    conj: bool,
    target: &Target<'_>,
) -> Result<Option<(ReduceKey, usize)>, Error> {
    let dtype = input.dtype();
    if !dtype_supported(op.kind, dtype) {
        return Err(Error::Unsupported);
    }
    if conj || op.axes.is_empty() {
        return Ok(None);
    }
    let in_layout = input.layout();
    let dims = in_layout.dims();
    let rank = dims.len();
    if rank > 8 || !in_layout.is_contiguous() || !target.layout().is_contiguous() {
        return Ok(None);
    }
    let mut axes_mask = 0u8;
    let mut prev: Option<usize> = None;
    let mut sorted = true;
    let mut count = 1usize;
    let mut has_zero = false;
    for &axis in &op.axes {
        if axis >= rank {
            return Err(Error::Shape);
        }
        let bit = 1u8 << axis;
        if (axes_mask & bit) != 0 {
            return Err(Error::Shape);
        }
        if prev.is_some_and(|p| axis <= p) {
            sorted = false;
        }
        prev = Some(axis);
        axes_mask |= bit;
        let extent = dims[axis];
        if extent == 0 {
            has_zero = true;
        } else if !has_zero {
            count = count.checked_mul(extent).ok_or(Error::Shape)?;
        }
    }
    if !sorted {
        return Ok(None);
    }
    if has_zero {
        count = 0;
    }
    if matches!(op.kind, ReduceKind::Max | ReduceKind::Min) && count == 0 {
        return Err(Error::Shape);
    }
    if matches!(op.kind, ReduceKind::Mean) && count == 0 {
        return Ok(None);
    }
    let Some(dtype_bits) = dtype_bits(dtype) else {
        return Err(Error::Unsupported);
    };
    let meta = (dtype_bits << 16)
        | (reduce_op_bits(op.kind) << 13)
        | (u32::from(op.keepdims) << 12)
        | ((rank as u32) << 8)
        | u32::from(axes_mask);
    let mut key_dims = [0usize; 8];
    key_dims[..rank].copy_from_slice(dims);
    Ok(Some((
        ReduceKey {
            meta,
            dims: key_dims,
        },
        count,
    )))
}

/// Scalar operations the reduction paths need besides the erased kernel.
pub(crate) trait ReduceScalar:
    Element + KernelStorageElement + Copy + Send + Sync + 'static
{
    fn nan() -> Self;
    fn square(self) -> Self;
    fn div_count(self, count: usize) -> Self;
}

impl ReduceScalar for f32 {
    fn nan() -> Self {
        f32::NAN
    }
    fn square(self) -> Self {
        self * self
    }
    fn div_count(self, count: usize) -> Self {
        self / count as f32
    }
}

impl ReduceScalar for f64 {
    fn nan() -> Self {
        f64::NAN
    }
    fn square(self) -> Self {
        self * self
    }
    fn div_count(self, count: usize) -> Self {
        self / count as f64
    }
}

impl ReduceScalar for i32 {
    fn nan() -> Self {
        0
    }
    fn square(self) -> Self {
        self.wrapping_mul(self)
    }
    fn div_count(self, count: usize) -> Self {
        self.wrapping_div(count as i32)
    }
}

impl ReduceScalar for i64 {
    fn nan() -> Self {
        0
    }
    fn square(self) -> Self {
        self.wrapping_mul(self)
    }
    fn div_count(self, count: usize) -> Self {
        self.wrapping_div(count as i64)
    }
}

impl ReduceScalar for Complex32 {
    fn nan() -> Self {
        Complex32::new(f32::NAN, 0.0)
    }
    fn square(self) -> Self {
        self * self
    }
    fn div_count(self, count: usize) -> Self {
        let count = count as f32;
        Complex32::new(self.re / count, self.im / count)
    }
}

impl ReduceScalar for Complex64 {
    fn nan() -> Self {
        Complex64::new(f64::NAN, 0.0)
    }
    fn square(self) -> Self {
        self * self
    }
    fn div_count(self, count: usize) -> Self {
        let count = count as f64;
        Complex64::new(self.re / count, self.im / count)
    }
}

impl Op for Reduce {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [x] = x else {
            return Err(Error::Shape);
        };
        if !dtype_supported(self.kind, x.dtype) {
            return Err(Error::Unsupported);
        }
        let rank = x.dims.len();
        if rank <= 8 {
            let mut mask = 0u8;
            for &axis in &self.axes {
                if axis >= rank {
                    return Err(Error::Shape);
                }
                let bit = 1u8 << axis;
                if (mask & bit) != 0 {
                    return Err(Error::Shape);
                }
                mask |= bit;
            }
            if matches!(self.kind, ReduceKind::Max | ReduceKind::Min) {
                for &axis in &self.axes {
                    cx.at_least(x.dims[axis], Dim::new(1))?;
                }
            }
            let mut out = [Dim::new(0); 8];
            let mut len = 0usize;
            for (axis, &dim) in x.dims.iter().enumerate() {
                if (mask & (1u8 << axis)) != 0 {
                    if self.keepdims {
                        out[len] = Dim::new(1);
                        len += 1;
                    }
                } else {
                    out[len] = dim;
                    len += 1;
                }
            }
            y.push(Meta::new(x.dtype, Dims::from(&out[..len])));
            return Ok(());
        }
        validate_axes(&self.axes, rank)?;
        if matches!(self.kind, ReduceKind::Max | ReduceKind::Min) {
            for &axis in &self.axes {
                cx.at_least(x.dims[axis], Dim::new(1))?;
            }
        }
        let mut dims = Vec::with_capacity(rank);
        for axis in 0..rank {
            if self.axes.contains(&axis) {
                if self.keepdims {
                    dims.push(Dim::new(1));
                }
            } else {
                dims.push(x.dims[axis]);
            }
        }
        y.push(Meta::new(x.dtype, Dims::from(&dims[..])));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [operand] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let (view, conj) = read(*operand)?;
        let dtype = view.dtype();
        if !dtype_supported(self.kind, dtype) {
            return Err(Error::Unsupported);
        }
        if !conj
            && view.layout().is_contiguous()
            && target.layout().is_contiguous()
            && view.layout().dims().len() == 1
            && self.axes.len() == 1
            && self.axes[0] == 0
        {
            let dim = view.layout().dims()[0];
            if matches!(self.kind, ReduceKind::Max | ReduceKind::Min) && dim == 0 {
                return Err(Error::Shape);
            }
            if !(matches!(self.kind, ReduceKind::Mean) && dim == 0) {
                let Some(dtype_bits) = dtype_bits(dtype) else {
                    return Err(Error::Unsupported);
                };
                let meta = (dtype_bits << 16)
                    | (reduce_op_bits(self.kind) << 13)
                    | (u32::from(self.keepdims) << 12)
                    | (1u32 << 8)
                    | 1;
                let key = ReduceKey1 { meta, dim };
                crate::path_counters::record_reduce_cached_plan();
                return run_cached_reduce_key(
                    &mut e,
                    key,
                    || make_compact_reduce_plan1(key),
                    view,
                    matches!(self.kind, ReduceKind::Mean),
                    dim,
                    target,
                );
            }
        }
        if let Some((key, count)) = compact_reduce_key(self, &view, conj, target)? {
            crate::path_counters::record_reduce_cached_plan();
            return run_cached_reduce_key(
                &mut e,
                key,
                || make_compact_reduce_plan(key),
                view,
                matches!(self.kind, ReduceKind::Mean),
                count,
                target,
            );
        }
        crate::path_counters::record_reduce_fallback();
        with_host_workspace(&mut e, |exec, work| {
            self.run_reduce_fallback(view, conj, target, exec, work)
        })
    }
}

#[inline]
fn run_cached_reduce_key<K: PlanKey>(
    e: &mut Execution<'_>,
    key: K,
    make: impl FnOnce() -> Result<Arc<CompactReducePlan>, Error>,
    view: View<'_>,
    mean: bool,
    count: usize,
    target: &mut Target<'_>,
) -> Result<(), Error> {
    if e.cpu().is_none_or(|cpu| cpu.threads() == 1) {
        let (plan, _) = e.plan_with_workspace(key, make)?;
        return dispatch_cached_reduce(&plan, view, mean, count, target, None);
    }
    run_cached_reduce_parallel(e, key, make, view, mean, count, target)
}

#[inline(never)]
fn run_cached_reduce_parallel<K: PlanKey>(
    e: &mut Execution<'_>,
    key: K,
    make: impl FnOnce() -> Result<Arc<CompactReducePlan>, Error>,
    view: View<'_>,
    mean: bool,
    count: usize,
    target: &mut Target<'_>,
) -> Result<(), Error> {
    let plan = e.plan(key, make)?;
    with_host_exec(e, |mut exec| {
        dispatch_cached_reduce(&plan, view, mean, count, target, Some(&mut exec))
    })
}

#[inline]
fn dispatch_cached_reduce(
    plan: &CompactReducePlan,
    view: View<'_>,
    mean: bool,
    count: usize,
    target: &mut Target<'_>,
    exec: Option<&mut Exec<'_>>,
) -> Result<(), Error> {
    match view.dtype() {
        DType::F32 => execute_cached_reduce::<f32>(plan, view, mean, count, target, exec),
        DType::F64 => execute_cached_reduce::<f64>(plan, view, mean, count, target, exec),
        DType::I32 => execute_cached_reduce::<i32>(plan, view, mean, count, target, exec),
        DType::I64 => execute_cached_reduce::<i64>(plan, view, mean, count, target, exec),
        DType::C32 => execute_cached_reduce::<Complex32>(plan, view, mean, count, target, exec),
        DType::C64 => execute_cached_reduce::<Complex64>(plan, view, mean, count, target, exec),
        _ => Err(Error::Unsupported),
    }
}

#[inline]
fn execute_cached_reduce<T: ReduceScalar>(
    plan: &CompactReducePlan,
    input: View<'_>,
    mean: bool,
    count: usize,
    y: &mut Target<'_>,
    exec: Option<&mut Exec<'_>>,
) -> Result<(), Error> {
    let guard = input.map()?;
    let raw = guard.host::<T>()?;
    // INVARIANT: `input.layout().is_contiguous()` guarantees `raw.data()` holds
    // all logical elements consecutively in column-major order from `raw.offset()`.
    let source = ErasedRawStridedRef::from_slice::<T>(
        raw.data(),
        &plan.src_dims[..plan.rank],
        &plan.src_strides[..plan.rank],
        raw.offset(),
    )
    .map_err(map_strided)?;
    let source_ptr = ErasedRawStridedPtr::from_ref(&source);
    try_write_contiguous_target::<T>(y, |dest| {
        execute_reduce_into_uninit::<T>(
            &plan.plan,
            &source_ptr,
            dest,
            &plan.kept[..plan.kept_len],
            &plan.kept_strides[..plan.kept_len],
            plan.dest_total,
            mean,
            count,
            exec,
        )
    })
}

/// Executes a compiled reduction plan into an uninitialized destination slice
/// and applies the `Mean` count division when requested.
#[inline]
#[allow(clippy::too_many_arguments)]
fn execute_reduce_into_uninit<T: ReduceScalar>(
    plan: &ErasedReducePlan,
    source_ptr: &ErasedRawStridedPtr<'_>,
    dest: &mut [MaybeUninit<T>],
    kept: &[usize],
    kept_strides: &[isize],
    dest_total: usize,
    mean: bool,
    count: usize,
    exec: Option<&mut Exec<'_>>,
) -> Result<(), Error> {
    if dest.len() != dest_total {
        return Err(Error::Shape);
    }
    let mut destination =
        ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, kept, kept_strides, 0)
            .map_err(map_strided)?;
    let exec = match exec {
        Some(exec) => exec.reborrow(),
        None => Exec::serial(),
    };
    plan.execute_uninit(&mut destination, source_ptr, exec)
        .map_err(map_strided)?;
    if mean {
        // SAFETY: `execute_uninit` wrote every destination element.
        let values =
            unsafe { std::slice::from_raw_parts_mut(dest.as_mut_ptr().cast::<T>(), dest.len()) };
        for value in values {
            *value = value.div_count(count);
        }
    }
    Ok(())
}

impl Reduce {
    #[inline(never)]
    fn run_reduce_fallback(
        &self,
        view: View<'_>,
        conj: bool,
        target: &mut Target<'_>,
        exec: Exec<'_>,
        work: Option<&mut Workspace<'_>>,
    ) -> Result<(), Error> {
        match view.dtype() {
            DType::F32 => run_reduce_typed::<f32>(self, view, conj, target, exec, work),
            DType::F64 => run_reduce_typed::<f64>(self, view, conj, target, exec, work),
            DType::I32 => run_reduce_typed::<i32>(self, view, conj, target, exec, work),
            DType::I64 => run_reduce_typed::<i64>(self, view, conj, target, exec, work),
            DType::C32 => run_reduce_typed::<Complex32>(self, view, conj, target, exec, work),
            DType::C64 => run_reduce_typed::<Complex64>(self, view, conj, target, exec, work),
            _ => Err(Error::Unsupported),
        }
    }
}

fn run_reduce_typed<T: ReduceScalar>(
    op: &Reduce,
    input: View<'_>,
    conj: bool,
    y: &mut Target<'_>,
    mut exec: Exec<'_>,
    work: Option<&mut Workspace<'_>>,
) -> Result<(), Error> {
    let guard = input.map()?;
    let view = guard.host::<T>()?;
    let dims = view.dims();
    validate_axes(&op.axes, dims.len())?;
    let len = element_count(dims).ok_or(Error::Shape)?;

    if op.axes.is_empty() {
        let src = StridedView::<T>::new(view.data(), view.dims(), view.strides(), view.offset())
            .map_err(map_strided)?;
        let square = matches!(op.kind, ReduceKind::SumSquares);
        return write_target::<T>(y, |dest, out_dims, out_strides| {
            let mut dst = StridedViewMut::<MaybeUninit<T>>::new(dest, out_dims, out_strides, 0)
                .map_err(map_strided)?;
            strided_kernel::map_into(
                &mut dst,
                &src,
                |value: T| {
                    let value = if conj { value.conjugate() } else { value };
                    MaybeUninit::new(if square { value.square() } else { value })
                },
                exec,
            )
            .map_err(map_strided)
        });
    }

    if matches!(op.kind, ReduceKind::Max | ReduceKind::Min)
        && op.axes.iter().any(|&axis| dims[axis] == 0)
    {
        return Err(Error::Shape);
    }

    let count = if op.axes.iter().any(|&axis| dims[axis] == 0) {
        0
    } else {
        op.axes
            .iter()
            .try_fold(1usize, |count, &axis| count.checked_mul(dims[axis]))
            .ok_or(Error::Shape)?
    };
    if matches!(op.kind, ReduceKind::Mean) && count == 0 {
        return write_target::<T>(y, |dest, _, _| {
            for slot in dest.iter_mut() {
                *slot = MaybeUninit::new(T::nan());
            }
            Ok(())
        });
    }

    if conj {
        let mut owned = Vec::<u128>::new();
        let need = arena_bytes::<T>(len);
        let bytes: &mut [MaybeUninit<u8>] = match work {
            Some(work) => work.byte_scratch(need)?,
            None => {
                owned.resize(need.div_ceil(16), 0);
                // SAFETY: the vector is alive for this function and aligned for every scalar.
                unsafe {
                    std::slice::from_raw_parts_mut(
                        owned.as_mut_ptr().cast::<MaybeUninit<u8>>(),
                        need,
                    )
                }
            }
        };
        let mut arena = Arena::new(bytes);
        let slots = arena.take::<T>(len);
        let gathered = gather_conj(&view, slots, exec.reborrow())?;
        let strides = col_major_strides(view.dims());
        execute_reduce_plan(
            op,
            gathered,
            view.dims(),
            strides.as_slice(),
            0,
            count,
            y,
            exec,
        )
    } else {
        execute_reduce_plan(
            op,
            view.data(),
            view.dims(),
            view.strides(),
            view.offset(),
            count,
            y,
            exec,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_reduce_plan<T: ReduceScalar>(
    op: &Reduce,
    src_data: &[T],
    src_dims: &[usize],
    src_strides: &[isize],
    src_offset: isize,
    count: usize,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let reduce_op = reduce_op_for(op.kind);
    let mean = matches!(op.kind, ReduceKind::Mean);
    let source = ErasedRawStridedRef::from_slice::<T>(src_data, src_dims, src_strides, src_offset)
        .map_err(map_strided)?;
    let source_ptr = ErasedRawStridedPtr::from_ref(&source);
    if src_dims.len() <= 8 {
        let mut kept = [0usize; 8];
        let mut kept_len = 0usize;
        for (axis, &dim) in src_dims.iter().enumerate() {
            if !op.axes.contains(&axis) {
                kept[kept_len] = dim;
                kept_len += 1;
            }
        }
        let mut kept_strides = [0isize; 8];
        col_major_strides_inline(&kept[..kept_len], &mut kept_strides);
        return compile_and_execute_reduce::<T>(
            reduce_op,
            mean,
            count,
            src_dims,
            src_strides,
            &kept[..kept_len],
            &kept_strides[..kept_len],
            &op.axes,
            &source_ptr,
            y,
            exec,
        );
    }
    let kept: Vec<usize> = (0..src_dims.len())
        .filter(|axis| !op.axes.contains(axis))
        .map(|axis| src_dims[axis])
        .collect();
    let kept_strides = col_major_strides(&kept);
    compile_and_execute_reduce::<T>(
        reduce_op,
        mean,
        count,
        src_dims,
        src_strides,
        &kept,
        kept_strides.as_slice(),
        &op.axes,
        &source_ptr,
        y,
        exec,
    )
}

#[allow(clippy::too_many_arguments)]
fn compile_and_execute_reduce<T: ReduceScalar>(
    reduce_op: ReduceOp,
    mean: bool,
    count: usize,
    src_dims: &[usize],
    src_strides: &[isize],
    kept: &[usize],
    kept_strides: &[isize],
    axes: &[usize],
    source_ptr: &ErasedRawStridedPtr<'_>,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let dest_total = element_count(kept).ok_or(Error::Shape)?;
    let plan = ErasedReducePlan::compile_axes(
        <T as KernelStorageElement>::DTYPE,
        reduce_op,
        src_dims,
        src_strides,
        kept,
        kept_strides,
        axes,
    )
    .map_err(map_strided)?;
    let mut exec = exec;
    write_target::<T>(y, |dest, _, _| {
        execute_reduce_into_uninit::<T>(
            &plan,
            source_ptr,
            dest,
            kept,
            kept_strides,
            dest_total,
            mean,
            count,
            Some(&mut exec),
        )
    })
}
