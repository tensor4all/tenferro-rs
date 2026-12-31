//! Reductions over arbitrary axes for the validated route.

use std::mem::MaybeUninit;

use num_complex::{Complex32, Complex64};
use strided_kernel::{
    col_major_strides, ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut,
    ErasedReducePlan, Exec, KernelStorageElement, ReduceOp, StridedView, StridedViewMut,
};

use crate::host::{
    arena_bytes, element_count, gather_conj, map_strided, read_operand, run_op, write_target, Arena,
};
use tenferro_core::{
    engine::Workspace,
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Operand, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};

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
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [x] = x else {
            return Err(Error::Shape);
        };
        if !dtype_supported(self.kind, x.dtype) {
            return Err(Error::Unsupported);
        }
        validate_axes(&self.axes, x.dims.len())?;
        if matches!(self.kind, ReduceKind::Max | ReduceKind::Min) {
            for &axis in &self.axes {
                cx.at_least(x.dims[axis], Dim::new(1))?;
            }
        }
        let mut dims = Vec::with_capacity(x.dims.len());
        for axis in 0..x.dims.len() {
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
        run_op(self, call, |x, y, exec, work| {
            self.run_reduce(x, y, exec, work)
        })
    }
}

impl Reduce {
    fn run_reduce(
        &self,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
        exec: Exec<'_>,
        work: Option<&mut Workspace<'_>>,
    ) -> Result<(), Error> {
        let [operand] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let (view, conj) = read_operand(*operand)?;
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
    let kept: Vec<usize> = (0..src_dims.len())
        .filter(|axis| !op.axes.contains(axis))
        .map(|axis| src_dims[axis])
        .collect();
    let kept_strides = col_major_strides(&kept);
    let dest_total = element_count(&kept).ok_or(Error::Shape)?;
    let reduce_op = match op.kind {
        ReduceKind::Sum | ReduceKind::Mean => ReduceOp::Sum,
        ReduceKind::Max => ReduceOp::Max,
        ReduceKind::Min => ReduceOp::Min,
        ReduceKind::Prod => ReduceOp::Product,
        ReduceKind::SumSquares => ReduceOp::SumSquares,
    };
    let plan = ErasedReducePlan::compile_axes(
        <T as KernelStorageElement>::DTYPE,
        reduce_op,
        src_dims,
        src_strides,
        &kept,
        kept_strides.as_slice(),
        &op.axes,
    )
    .map_err(map_strided)?;
    let source = ErasedRawStridedRef::from_slice::<T>(src_data, src_dims, src_strides, src_offset)
        .map_err(map_strided)?;
    let source_ptr = ErasedRawStridedPtr::from_ref(&source);
    let mean = matches!(op.kind, ReduceKind::Mean);
    write_target::<T>(y, |dest, _, _| {
        if dest.len() != dest_total {
            return Err(Error::Shape);
        }
        let mut destination = ErasedRawStridedUninitMut::from_uninit_slice::<T>(
            dest,
            &kept,
            kept_strides.as_slice(),
            0,
        )
        .map_err(map_strided)?;
        plan.execute_uninit(&mut destination, &source_ptr, exec)
            .map_err(map_strided)?;
        if mean {
            // SAFETY: `execute_uninit` wrote every destination element.
            let values = unsafe {
                std::slice::from_raw_parts_mut(dest.as_mut_ptr().cast::<T>(), dest.len())
            };
            for value in values {
                *value = value.div_count(count);
            }
        }
        Ok(())
    })
}
