use std::mem::size_of_val;
use std::sync::Arc;

use num_complex::{Complex32, Complex64};
use strided_kernel::{col_major_strides, reduce, ErasedReducePlan, Exec, KernelDType, ReduceOp};

use super::{typed_view, typed_view_from_view, PooledUninitOutput};
use crate::buffer_pool::BufferPool;
use crate::elementwise;
use crate::indexed_plan_cache::{IndexedPlanFamily, IndexedPlanKey};
use crate::materialize_tensor_read;
use crate::CpuPlanCache;
use tenferro_tensor::{
    DType, DynRank, Host, ShapeVec, Tensor, TensorRank, TensorRead, TensorScalar, TensorView,
    TypedTensor, TypedTensorView,
};

fn unsupported_dtype_with_supported(
    op: &'static str,
    dtype: DType,
    supported: &'static str,
) -> crate::Error {
    if !tenferro_cpu_basic::dtype_enabled(dtype) {
        return tenferro_cpu_basic::dtype_disabled(op, dtype);
    }
    crate::Error::unsupported(
        op,
        format!("unsupported dtype {dtype:?}; supported dtypes: {supported}"),
    )
}

fn unsupported_sum_squares_dtype(op: &'static str, dtype: DType) -> crate::Error {
    if !tenferro_cpu_basic::dtype_enabled(dtype) {
        return tenferro_cpu_basic::dtype_disabled(op, dtype);
    }
    let remedy =
        matches!(dtype, DType::I32 | DType::I64).then_some("; convert to F64 before reduction");
    crate::Error::unsupported(
        op,
        format!(
            "unsupported dtype {dtype:?}; supported dtypes: F32/F64{}",
            remedy.unwrap_or_default()
        ),
    )
}

fn validate_axes(op: &'static str, axes: &[usize], rank: usize) -> crate::Result<()> {
    // Common ranks track seen axes in a bitmask; only very high ranks allocate.
    // A one-axis reduction is an allocation-free metadata path at inline rank.
    if rank <= u128::BITS as usize {
        let mut seen = 0u128;
        for &axis in axes {
            if axis >= rank {
                return Err(crate::Error::axis_out_of_bounds(op, axis, rank));
            }
            let bit = 1u128 << axis;
            if seen & bit != 0 {
                return Err(crate::Error::duplicate_axis(op, axis, "axes"));
            }
            seen |= bit;
        }
        return Ok(());
    }
    let mut seen = vec![false; rank];
    for &axis in axes {
        if axis >= rank {
            return Err(crate::Error::axis_out_of_bounds(op, axis, rank));
        }
        if seen[axis] {
            return Err(crate::Error::duplicate_axis(op, axis, "axes"));
        }
        seen[axis] = true;
    }
    Ok(())
}
/// A dynamic-rank operand narrowed to host storage once, at a reduction entry.
type HostView<'a, T> = TypedTensorView<'a, T, DynRank, Host>;

/// Narrow a reduction operand to host storage, attributing a refusal to `op`.
///
/// This is the only placement check on the owned-tensor route: the typed reduction below takes
/// the host view it returns and reads its elements without checking again.
fn host_operand<'a>(op: &'static str, input: &'a Tensor) -> crate::Result<TensorView<'a, Host>> {
    TensorRead::from_tensor(input).try_host(op)
}

/// Validate `axes` for a fold of `op`, refusing a zero-length reduced axis only when the fold
/// has no identity to report.
///
/// `sum`, `sum of squares` and `prod` are the empty fold's own unit (`0`, `0`, `1`), so a
/// zero-length axis is a well-defined result and the strided plan writes the identity for every
/// output. `max` and `min` have no finite identity, and reporting `-inf`/`+inf` (or a dtype
/// sentinel) would invent a value the input never held: those stay `InvalidArgument`.
fn validate_reduced_axes(
    op: &'static str,
    shape: &[usize],
    axes: &[usize],
    fold: ReduceOp,
) -> crate::Result<()> {
    validate_axes(op, axes, shape.len())?;
    if empty_fold_has_identity(fold) {
        return Ok(());
    }
    for &axis in axes {
        if shape[axis] == 0 {
            return Err(crate::Error::invalid_argument(
                op,
                "configuration",
                format!("cannot reduce over zero-length axis {axis}"),
            ));
        }
    }
    Ok(())
}

/// Whether `fold` has a unit for an empty domain: `sum` and `sum of squares` return `0`, `prod`
/// returns `1`. The extrema have none, which is why they refuse a zero-length axis.
fn empty_fold_has_identity(fold: ReduceOp) -> bool {
    matches!(
        fold,
        ReduceOp::Sum | ReduceOp::SumSquares | ReduceOp::Product
    )
}

fn reduction_empty_axes_noop(
    op: &'static str,
    input: &Tensor,
    axes: &[usize],
) -> crate::Result<Option<Tensor>> {
    validate_axes(op, axes, input.shape().len())?;
    // INVARIANT: empty-axis reduction is semantic identity, but this public
    // owned-output API must return an independently owned tensor.
    axes.is_empty().then(|| input.duplicate()).transpose()
}

fn reduction_read_empty_axes_noop(
    buffers: &mut BufferPool,
    op: &'static str,
    input: &TensorRead<'_>,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<Option<Tensor>> {
    validate_axes(op, axes, input.shape().len())?;
    if !axes.is_empty() {
        return Ok(None);
    }

    materialize_tensor_read(buffers, op, input.clone(), exec).map(Some)
}

fn kernel_dtype(dtype: DType) -> KernelDType {
    match dtype {
        DType::F32 => KernelDType::F32,
        DType::F64 => KernelDType::F64,
        DType::I32 => KernelDType::I32,
        DType::I64 => KernelDType::I64,
        DType::Bool => KernelDType::Bool,
        DType::C32 => KernelDType::C32,
        DType::C64 => KernelDType::C64,
        // INVARIANT: `KernelDType` is the fixed compiled-kernel vocabulary, and
        // callers reach this after rejecting unsupported dtypes. An externally
        // defined scalar has no entry in it.
        DType::External(_) => unreachable!("KernelDType covers the preset scalars"),
    }
}

fn typed_bytes<T>(data: &[T]) -> &[u8] {
    // SAFETY: `data` is an aligned typed slice. The returned byte slice has
    // the same lifetime and exact byte length, and is read-only.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) }
}

fn reduction_output_shape(input_shape: &[usize], axes: &[usize]) -> ShapeVec {
    input_shape
        .iter()
        .enumerate()
        .filter(|&(axis, _)| !axes.contains(&axis))
        .map(|(_, &dim)| dim)
        .collect()
}

/// Integer dtypes whose erased sum and product reductions wrap on overflow.
trait WrappingReductionElem: Copy + Clone + Send + Sync + 'static {}

impl WrappingReductionElem for i32 {}
impl WrappingReductionElem for i64 {}

/// # Errors
///
/// Returns [`crate::Error::Validation`] with `AxisOutOfBounds` or
/// `DuplicateAxis` for invalid axes, [`crate::Error::Unsupported`] for `Bool`, or a typed backend
/// error when the input storage cannot be read. A zero-length reduced axis is the empty sum:
/// every output element is `0`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn reduce_sum(input: &Tensor, axes: &[usize], exec: Exec<'_>) -> crate::Result<Tensor> {
    reduce_sum_planned(None, input, axes, exec)
}

/// [`reduce_sum`] replaying the engine's cached reduce plan when one is given.
pub(crate) fn reduce_sum_planned(
    plans: Option<&CpuPlanCache>,
    input: &Tensor,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    if let Some(output) = reduction_empty_axes_noop("reduce_sum", input, axes)? {
        return Ok(output);
    }

    let input = host_operand("reduce_sum", input)?;
    match &input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => Ok(Tensor::from_typed::<f32>(typed_reduce_sum(
            plans, view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => Ok(Tensor::from_typed::<f64>(typed_reduce_sum(
            plans, view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-i32")]
        TensorView::I32(view) => Ok(Tensor::from_typed::<i32>(typed_reduce_sum_wrapping(
            plans, view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-i64")]
        TensorView::I64(view) => Ok(Tensor::from_typed::<i64>(typed_reduce_sum_wrapping(
            plans, view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-bool")]
        TensorView::Bool(_) => Err(unsupported_dtype_with_supported(
            "reduce_sum",
            DType::Bool,
            "F32/F64/I32/I64/C32/C64",
        )),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => Ok(Tensor::from_typed::<Complex32>(typed_reduce_sum(
            plans, view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => Ok(Tensor::from_typed::<Complex64>(typed_reduce_sum(
            plans, view, axes, exec,
        )?)),
        #[allow(unreachable_patterns)]
        other => Err(tenferro_cpu_basic::dtype_disabled(
            "reduce_sum",
            other.dtype(),
        )),
    }
}

pub(crate) fn reduce_sum_read(
    plans: Option<&CpuPlanCache>,
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    axes: &[usize],
    mut exec: Exec<'_>,
) -> crate::Result<Tensor> {
    if let Some(output) =
        reduction_read_empty_axes_noop(buffers, "reduce_sum", &input, axes, exec.reborrow())?
    {
        return Ok(output);
    }

    match input {
        TensorRead::Tensor(input) => reduce_sum_planned(plans, input, axes, exec),
        #[cfg(feature = "dtype-f32")]
        TensorRead::View(TensorView::F32(t)) => {
            Ok(Tensor::from_typed::<f32>(typed_reduce_view_erased_with(
                plans,
                buffers,
                &t,
                axes,
                ReduceOp::Sum,
                "reduce_sum",
                exec,
            )?))
        }
        #[cfg(feature = "dtype-f64")]
        TensorRead::View(TensorView::F64(t)) => {
            Ok(Tensor::from_typed::<f64>(typed_reduce_view_erased_with(
                plans,
                buffers,
                &t,
                axes,
                ReduceOp::Sum,
                "reduce_sum",
                exec,
            )?))
        }
        #[cfg(feature = "dtype-i32")]
        TensorRead::View(TensorView::I32(t)) => {
            Ok(Tensor::from_typed::<i32>(typed_reduce_view_erased_with(
                plans,
                buffers,
                &t,
                axes,
                ReduceOp::Sum,
                "reduce_sum",
                exec,
            )?))
        }
        #[cfg(feature = "dtype-i64")]
        TensorRead::View(TensorView::I64(t)) => {
            Ok(Tensor::from_typed::<i64>(typed_reduce_view_erased_with(
                plans,
                buffers,
                &t,
                axes,
                ReduceOp::Sum,
                "reduce_sum",
                exec,
            )?))
        }
        #[cfg(feature = "dtype-bool")]
        TensorRead::View(TensorView::Bool(_)) => Err(unsupported_dtype_with_supported(
            "reduce_sum",
            DType::Bool,
            "F32/F64/I32/I64/C32/C64",
        )),
        #[cfg(feature = "dtype-c32")]
        TensorRead::View(TensorView::C32(t)) => Ok(Tensor::from_typed::<Complex32>(
            typed_reduce_view_erased_with(
                plans,
                buffers,
                &t,
                axes,
                ReduceOp::Sum,
                "reduce_sum",
                exec,
            )?,
        )),
        #[cfg(feature = "dtype-c64")]
        TensorRead::View(TensorView::C64(t)) => Ok(Tensor::from_typed::<Complex64>(
            typed_reduce_view_erased_with(
                plans,
                buffers,
                &t,
                axes,
                ReduceOp::Sum,
                "reduce_sum",
                exec,
            )?,
        )),
        #[allow(unreachable_patterns)]
        TensorRead::View(other) => Err(tenferro_cpu_basic::dtype_disabled("cpu", other.dtype())),
    }
}

/// # Errors
///
/// Returns a typed validation error for invalid axes, `Unsupported` for non-real floating dtypes,
/// or a typed backend error while reading storage or executing the strided kernel. A zero-length
/// reduced axis is the empty sum of squares: every output element is `0`.
pub(crate) fn reduce_sum_squares(
    buffers: &mut BufferPool,
    input: &Tensor,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    if !matches!(input.dtype(), DType::F32 | DType::F64) {
        return Err(unsupported_sum_squares_dtype(
            "reduce_sum_squares",
            input.dtype(),
        ));
    }
    validate_axes("reduce_sum_squares", axes, input.shape().len())?;
    if axes.is_empty() {
        return elementwise::mul_with_pool(buffers, input, input, exec);
    }

    let input = host_operand("reduce_sum_squares", input)?;
    match &input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => Ok(Tensor::from_typed::<f32>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::SumSquares,
            "reduce_sum_squares",
            exec,
        )?)),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => Ok(Tensor::from_typed::<f64>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::SumSquares,
            "reduce_sum_squares",
            exec,
        )?)),
        other => Err(unsupported_sum_squares_dtype(
            "reduce_sum_squares",
            other.dtype(),
        )),
    }
}

/// The typed tensor behind a read's tensor, or this module's refusal for one.
fn norm_operand<'a, T: tenferro_tensor::TensorScalar>(
    op: &'static str,
    tensor: &'a Tensor,
) -> crate::Result<&'a TypedTensor<T>> {
    tensor
        .as_typed::<T>()
        .ok_or_else(|| unsupported_sum_squares_dtype(op, tensor.dtype()))
}

pub(crate) fn norm_squared_read(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let op = "Engine::norm_squared_read";
    match input {
        TensorRead::Tensor(tensor) => match tensor.dtype() {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => {
                let input = norm_operand::<f32>(op, tensor)?;
                let view = typed_view(op, input)?;
                let value = norm_squared_scalar(&view, |x| x * x, 0.0_f32, exec)?;
                pooled_scalar_f32(buffers, value)
            }
            #[cfg(feature = "dtype-f64")]
            DType::F64 => {
                let input = norm_operand::<f64>(op, tensor)?;
                let view = typed_view(op, input)?;
                let value = norm_squared_scalar(&view, |x| x * x, 0.0_f64, exec)?;
                pooled_scalar_f64(buffers, value)
            }
            #[cfg(feature = "dtype-c32")]
            DType::C32 => {
                let input = norm_operand::<Complex32>(op, tensor)?;
                let view = typed_view(op, input)?;
                let value = norm_squared_scalar(&view, |x| x.norm_sqr(), 0.0_f32, exec)?;
                pooled_scalar_f32(buffers, value)
            }
            #[cfg(feature = "dtype-c64")]
            DType::C64 => {
                let input = norm_operand::<Complex64>(op, tensor)?;
                let view = typed_view(op, input)?;
                let value = norm_squared_scalar(&view, |x| x.norm_sqr(), 0.0_f64, exec)?;
                pooled_scalar_f64(buffers, value)
            }
            _ => Err(unsupported_sum_squares_dtype(op, tensor.dtype())),
        },
        TensorRead::View(input) => match input {
            #[cfg(feature = "dtype-f32")]
            TensorView::F32(input) => {
                let view = typed_view_from_view(op, &input)?;
                let value = norm_squared_scalar(&view, |x| x * x, 0.0_f32, exec)?;
                pooled_scalar_f32(buffers, value)
            }
            #[cfg(feature = "dtype-f64")]
            TensorView::F64(input) => {
                let view = typed_view_from_view(op, &input)?;
                let value = norm_squared_scalar(&view, |x| x * x, 0.0_f64, exec)?;
                pooled_scalar_f64(buffers, value)
            }
            #[cfg(feature = "dtype-c32")]
            TensorView::C32(input) => {
                let view = typed_view_from_view(op, &input)?;
                let value = norm_squared_scalar(&view, |x| x.norm_sqr(), 0.0_f32, exec)?;
                pooled_scalar_f32(buffers, value)
            }
            #[cfg(feature = "dtype-c64")]
            TensorView::C64(input) => {
                let view = typed_view_from_view(op, &input)?;
                let value = norm_squared_scalar(&view, |x| x.norm_sqr(), 0.0_f64, exec)?;
                pooled_scalar_f64(buffers, value)
            }
            _ => Err(unsupported_sum_squares_dtype(op, input.dtype())),
        },
    }
}

/// Scaled Euclidean norm `‖x‖₂` avoiding intermediate overflow and underflow.
pub(crate) fn norm_read(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let op = "Engine::norm_read";
    match input {
        TensorRead::Tensor(tensor) => match tensor.dtype() {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => {
                let input = norm_operand::<f32>(op, tensor)?;
                let view = typed_view(op, input)?;
                let value = norm_f32_scalar(&view, exec)?;
                pooled_scalar_f32(buffers, value)
            }
            #[cfg(feature = "dtype-f64")]
            DType::F64 => {
                let input = norm_operand::<f64>(op, tensor)?;
                let view = typed_view(op, input)?;
                let value = norm_f64_scalar(&view, exec)?;
                pooled_scalar_f64(buffers, value)
            }
            #[cfg(feature = "dtype-c32")]
            DType::C32 => {
                let input = norm_operand::<Complex32>(op, tensor)?;
                let view = typed_view(op, input)?;
                let value = norm_c32_scalar(&view, exec)?;
                pooled_scalar_f32(buffers, value)
            }
            #[cfg(feature = "dtype-c64")]
            DType::C64 => {
                let input = norm_operand::<Complex64>(op, tensor)?;
                let view = typed_view(op, input)?;
                let value = norm_c64_scalar(&view, exec)?;
                pooled_scalar_f64(buffers, value)
            }
            _ => Err(unsupported_sum_squares_dtype(op, tensor.dtype())),
        },
        TensorRead::View(input) => match input {
            #[cfg(feature = "dtype-f32")]
            TensorView::F32(input) => {
                let view = typed_view_from_view(op, &input)?;
                let value = norm_f32_scalar(&view, exec)?;
                pooled_scalar_f32(buffers, value)
            }
            #[cfg(feature = "dtype-f64")]
            TensorView::F64(input) => {
                let view = typed_view_from_view(op, &input)?;
                let value = norm_f64_scalar(&view, exec)?;
                pooled_scalar_f64(buffers, value)
            }
            #[cfg(feature = "dtype-c32")]
            TensorView::C32(input) => {
                let view = typed_view_from_view(op, &input)?;
                let value = norm_c32_scalar(&view, exec)?;
                pooled_scalar_f32(buffers, value)
            }
            #[cfg(feature = "dtype-c64")]
            TensorView::C64(input) => {
                let view = typed_view_from_view(op, &input)?;
                let value = norm_c64_scalar(&view, exec)?;
                pooled_scalar_f64(buffers, value)
            }
            _ => Err(unsupported_sum_squares_dtype(op, input.dtype())),
        },
    }
}

#[cfg(feature = "dtype-f32")]
fn norm_f32_scalar(
    input: &strided_kernel::StridedView<'_, f32>,
    exec: Exec<'_>,
) -> crate::Result<f32> {
    // f64 squares cover the full f32 range (including subnormals up to f32::MAX)
    // without intermediate overflow or underflow.
    let sum = reduce(
        input,
        |x| {
            let v = f64::from(x);
            v * v
        },
        |lhs, rhs| lhs + rhs,
        0.0_f64,
        exec,
    )
    .map_err(|err| crate::Error::backend_source("Engine::norm_read", err))?;
    Ok(sum.sqrt() as f32)
}

#[cfg(feature = "dtype-c32")]
fn norm_c32_scalar(
    input: &strided_kernel::StridedView<'_, Complex32>,
    exec: Exec<'_>,
) -> crate::Result<f32> {
    let sum = reduce(
        input,
        |z| {
            let re = f64::from(z.re);
            let im = f64::from(z.im);
            re * re + im * im
        },
        |lhs, rhs| lhs + rhs,
        0.0_f64,
        exec,
    )
    .map_err(|err| crate::Error::backend_source("Engine::norm_read", err))?;
    Ok(sum.sqrt() as f32)
}

/// Blue's three-bucket scaled Euclidean norm accumulator (`sbig`, `smed`, `ssml`)
/// for `f64` / `Complex64`, avoiding intermediate overflow and underflow while
/// forming an associative monoid under componentwise addition.
#[cfg(feature = "dtype-f64")]
#[derive(Clone, Copy)]
struct BlueNormAccum {
    sbig: f64,
    smed: f64,
    ssml: f64,
}

#[cfg(feature = "dtype-f64")]
impl BlueNormAccum {
    const fn pow2(exp: i32) -> f64 {
        // INVARIANT: `exp` is one of the fixed IEEE-754 f64 Blue-scaling exponents
        // in [-563, 563], strictly within normal biased exponent bounds [1, 2046].
        let bits = ((1023_i32 + exp) as u64) << 52;
        f64::from_bits(bits)
    }

    const TSML: f64 = Self::pow2(-511);
    const TBIG: f64 = Self::pow2(486);
    const SSML: f64 = Self::pow2(563);
    const SBIG: f64 = Self::pow2(-563);

    const ZERO: Self = Self {
        sbig: 0.0,
        smed: 0.0,
        ssml: 0.0,
    };

    #[inline]
    fn push(&mut self, x: f64) {
        let ax = x.abs();
        if ax.is_nan() {
            self.smed += ax;
        } else if ax > Self::TBIG {
            let v = ax * Self::SBIG;
            self.sbig += v * v;
        } else if ax < Self::TSML {
            let v = ax * Self::SSML;
            self.ssml += v * v;
        } else {
            self.smed += ax * ax;
        }
    }

    #[inline]
    fn from_real(x: f64) -> Self {
        let mut acc = Self::ZERO;
        acc.push(x);
        acc
    }

    #[cfg(feature = "dtype-c64")]
    #[inline]
    fn from_complex(z: Complex64) -> Self {
        let mut acc = Self::ZERO;
        acc.push(z.re);
        acc.push(z.im);
        acc
    }

    #[inline]
    fn combine(self, rhs: Self) -> Self {
        Self {
            sbig: self.sbig + rhs.sbig,
            smed: self.smed + rhs.smed,
            ssml: self.ssml + rhs.ssml,
        }
    }

    fn finish(self) -> f64 {
        if self.sbig.is_nan() || self.smed.is_nan() || self.ssml.is_nan() {
            return f64::NAN;
        }
        if self.sbig > 0.0 {
            if self.sbig.is_infinite() {
                return f64::INFINITY;
            }
            let abig = self.sbig.sqrt();
            if self.smed > 0.0 {
                let amed = self.smed.sqrt() * Self::SBIG;
                let (ymax, ymin) = if abig >= amed {
                    (abig, amed)
                } else {
                    (amed, abig)
                };
                return (ymax * (1.0 + (ymin / ymax).powi(2)).sqrt()) / Self::SBIG;
            }
            return abig / Self::SBIG;
        }
        if self.smed > 0.0 {
            if self.smed.is_infinite() {
                return f64::INFINITY;
            }
            let ymed = self.smed.sqrt();
            if self.ssml > 0.0 {
                let ysml = self.ssml.sqrt() / Self::SSML;
                let (ymax, ymin) = if ymed >= ysml {
                    (ymed, ysml)
                } else {
                    (ysml, ymed)
                };
                return ymax * (1.0 + (ymin / ymax).powi(2)).sqrt();
            }
            return ymed;
        }
        if self.ssml > 0.0 {
            return self.ssml.sqrt() / Self::SSML;
        }
        0.0
    }
}

#[cfg(feature = "dtype-f64")]
fn norm_f64_scalar(
    input: &strided_kernel::StridedView<'_, f64>,
    exec: Exec<'_>,
) -> crate::Result<f64> {
    let acc = reduce(
        input,
        BlueNormAccum::from_real,
        BlueNormAccum::combine,
        BlueNormAccum::ZERO,
        exec,
    )
    .map_err(|err| crate::Error::backend_source("Engine::norm_read", err))?;
    Ok(acc.finish())
}

#[cfg(feature = "dtype-c64")]
fn norm_c64_scalar(
    input: &strided_kernel::StridedView<'_, Complex64>,
    exec: Exec<'_>,
) -> crate::Result<f64> {
    let acc = reduce(
        input,
        BlueNormAccum::from_complex,
        BlueNormAccum::combine,
        BlueNormAccum::ZERO,
        exec,
    )
    .map_err(|err| crate::Error::backend_source("Engine::norm_read", err))?;
    Ok(acc.finish())
}

fn norm_squared_scalar<T, U, M>(
    input: &strided_kernel::StridedView<'_, T>,
    map_fn: M,
    init: U,
    exec: Exec<'_>,
) -> crate::Result<U>
where
    T: Copy + Send + Sync,
    U: Clone + Send + Sync + std::ops::Add<Output = U>,
    M: Fn(T) -> U + Copy + Send + Sync,
{
    reduce(input, map_fn, |lhs, rhs| lhs + rhs, init, exec)
        .map_err(|err| crate::Error::backend_source("Engine::norm_squared_read", err))
}

#[cfg(feature = "dtype-f32")]
fn pooled_scalar_f32(buffers: &mut BufferPool, value: f32) -> crate::Result<Tensor> {
    let mut output = PooledUninitOutput::<f32>::new(buffers, vec![])?;
    output.as_uninit_slice_mut()[0].write(value);
    // SAFETY: the rank-0 output has exactly one element, initialized above.
    unsafe { output.assume_init_recycled().map(Tensor::from_typed::<f32>) }
}

fn pooled_scalar_f64(buffers: &mut BufferPool, value: f64) -> crate::Result<Tensor> {
    let mut output = PooledUninitOutput::<f64>::new(buffers, vec![])?;
    output.as_uninit_slice_mut()[0].write(value);
    // SAFETY: the rank-0 output has exactly one element, initialized above.
    unsafe { output.assume_init_recycled().map(Tensor::from_typed::<f64>) }
}

fn normalized_abs_sum_view<'a, T>(
    data: &'a [T],
    dims: &[usize],
    strides: &[isize],
    offset: isize,
    label: &'static str,
) -> crate::Result<strided_basic::StridedView<'a, T>> {
    // A singleton extent never advances, so its stride is not part of the
    // logical layout. Zeroing it keeps strided-basic's cursor arithmetic inside
    // the representable range for valid views with extreme singleton strides.
    let normalized: Vec<isize> = dims
        .iter()
        .zip(strides)
        .map(|(&dim, &stride)| if dim == 1 { 0 } else { stride })
        .collect();
    strided_basic::StridedView::new(data, dims, &normalized, offset)
        .map_err(|err| crate::Error::backend_source(label, err))
}

fn reduce_axis_abs_sum<T, U>(
    input: &strided_basic::StridedView<'_, T>,
    axes: &[usize],
    map: impl Fn(T) -> U + Sync + Copy,
    zero: U,
    label: &'static str,
    mut exec: Exec<'_>,
) -> crate::Result<TypedTensor<U>>
where
    T: Copy + Send + Sync,
    U: Copy + Clone + Send + Sync + TensorScalar + std::ops::Add<Output = U> + 'static,
{
    let output_shape = reduction_output_shape(input.dims(), axes);
    let output_len =
        tenferro_tensor::validate::checked_shape_product(label, "output shape", &output_shape)?;
    // Every reduced element is absent on an empty reduced axis, so the empty sum
    // is the zero tensor even when the kept extents include huge dimensions.
    if axes.iter().any(|&axis| input.dims()[axis] == 0) {
        return TypedTensor::from_vec_col_major(output_shape, vec![zero; output_len]);
    }
    let mut ordered: Vec<usize> = axes.to_vec();
    ordered.sort_unstable_by(|a, b| b.cmp(a));
    let first = normalized_abs_sum_view(
        input.data(),
        input.dims(),
        input.strides(),
        input.offset(),
        label,
    )?;
    let mut values =
        strided_basic::reduce_axis(&first, ordered[0], map, |a, b| a + b, zero, exec.reborrow())
            .map_err(|err| crate::Error::backend_source(label, err))?;
    for &axis in &ordered[1..] {
        let next = {
            let view = values.view();
            let normalized = normalized_abs_sum_view(
                view.data(),
                view.dims(),
                view.strides(),
                view.offset(),
                label,
            )?;
            strided_basic::reduce_axis(
                &normalized,
                axis,
                |x| x,
                |a, b| a + b,
                zero,
                exec.reborrow(),
            )
            .map_err(|err| crate::Error::backend_source(label, err))?
        };
        values = next;
    }
    TypedTensor::from_vec_col_major(output_shape, values.into_data())
}

/// # Errors
///
/// Returns a typed validation error for invalid axes, `Unsupported` for dtypes
/// other than `F32`/`F64`/`C32`/`C64`, or a typed backend error while reading
/// storage or executing the strided kernel. A zero-length reduced axis is the
/// empty sum: every output element is `0`. Empty `axes` return elementwise `|x|`
/// with a real dtype for a complex input.
pub(crate) fn reduce_abs_sum_read(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    let op = "reduce_abs_sum";
    // Before the fused hook, `matrix_norm` reached this operand through
    // `abs_read`; an unreadable buffer must therefore keep that typed refusal
    // (op "abs") instead of surfacing a `reduce_abs_sum` error the linalg
    // fallback would not recognise as its hook refusal.
    let input_op = "abs";
    if !matches!(
        input.dtype(),
        DType::F32 | DType::F64 | DType::C32 | DType::C64
    ) {
        return Err(unsupported_dtype_with_supported(
            op,
            input.dtype(),
            "F32/F64/C32/C64",
        ));
    }
    validate_axes(op, axes, input.shape().len())?;
    if axes.is_empty() {
        return elementwise::abs_read_with_pool(buffers, input, exec);
    }

    match input {
        TensorRead::Tensor(tensor) => match tensor.dtype() {
            #[cfg(feature = "dtype-f32")]
            DType::F32 => {
                let view = typed_view(
                    input_op,
                    tensor.as_typed::<f32>().ok_or_else(|| {
                        unsupported_dtype_with_supported(op, tensor.dtype(), "F32/F64/C32/C64")
                    })?,
                )?;
                let result = reduce_axis_abs_sum(&view, axes, |x: f32| x.abs(), 0.0_f32, op, exec)?;
                Ok(Tensor::from_typed::<f32>(result))
            }
            #[cfg(feature = "dtype-f64")]
            DType::F64 => {
                let view = typed_view(
                    input_op,
                    tensor.as_typed::<f64>().ok_or_else(|| {
                        unsupported_dtype_with_supported(op, tensor.dtype(), "F32/F64/C32/C64")
                    })?,
                )?;
                let result = reduce_axis_abs_sum(&view, axes, |x: f64| x.abs(), 0.0_f64, op, exec)?;
                Ok(Tensor::from_typed::<f64>(result))
            }
            #[cfg(feature = "dtype-c32")]
            DType::C32 => {
                let view = typed_view(
                    input_op,
                    tensor.as_typed::<Complex32>().ok_or_else(|| {
                        unsupported_dtype_with_supported(op, tensor.dtype(), "F32/F64/C32/C64")
                    })?,
                )?;
                let result =
                    reduce_axis_abs_sum(&view, axes, |x: Complex32| x.norm(), 0.0_f32, op, exec)?;
                Ok(Tensor::from_typed::<f32>(result))
            }
            #[cfg(feature = "dtype-c64")]
            DType::C64 => {
                let view = typed_view(
                    input_op,
                    tensor.as_typed::<Complex64>().ok_or_else(|| {
                        unsupported_dtype_with_supported(op, tensor.dtype(), "F32/F64/C32/C64")
                    })?,
                )?;
                let result =
                    reduce_axis_abs_sum(&view, axes, |x: Complex64| x.norm(), 0.0_f64, op, exec)?;
                Ok(Tensor::from_typed::<f64>(result))
            }
            _ => Err(unsupported_dtype_with_supported(
                op,
                tensor.dtype(),
                "F32/F64/C32/C64",
            )),
        },
        TensorRead::View(view) => match view {
            #[cfg(feature = "dtype-f32")]
            TensorView::F32(v) => {
                let view = typed_view_from_view(input_op, &v)?;
                let result = reduce_axis_abs_sum(&view, axes, |x: f32| x.abs(), 0.0_f32, op, exec)?;
                Ok(Tensor::from_typed::<f32>(result))
            }
            #[cfg(feature = "dtype-f64")]
            TensorView::F64(v) => {
                let view = typed_view_from_view(input_op, &v)?;
                let result = reduce_axis_abs_sum(&view, axes, |x: f64| x.abs(), 0.0_f64, op, exec)?;
                Ok(Tensor::from_typed::<f64>(result))
            }
            #[cfg(feature = "dtype-c32")]
            TensorView::C32(v) => {
                let view = typed_view_from_view(input_op, &v)?;
                let result =
                    reduce_axis_abs_sum(&view, axes, |x: Complex32| x.norm(), 0.0_f32, op, exec)?;
                Ok(Tensor::from_typed::<f32>(result))
            }
            #[cfg(feature = "dtype-c64")]
            TensorView::C64(v) => {
                let view = typed_view_from_view(input_op, &v)?;
                let result =
                    reduce_axis_abs_sum(&view, axes, |x: Complex64| x.norm(), 0.0_f64, op, exec)?;
                Ok(Tensor::from_typed::<f64>(result))
            }
            other => Err(unsupported_dtype_with_supported(
                op,
                other.dtype(),
                "F32/F64/C32/C64",
            )),
        },
    }
}

pub(crate) fn reduce_sum_squares_read(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<Tensor> {
    if !matches!(input.dtype(), DType::F32 | DType::F64) {
        return Err(unsupported_sum_squares_dtype(
            "reduce_sum_squares",
            input.dtype(),
        ));
    }
    validate_axes("reduce_sum_squares", axes, input.shape().len())?;
    if axes.is_empty() {
        let rhs = input.clone();
        return elementwise::mul_read_with_pool(buffers, input, rhs, exec);
    }

    match input {
        TensorRead::Tensor(input) => reduce_sum_squares(buffers, input, axes, exec),
        #[cfg(feature = "dtype-f32")]
        TensorRead::View(TensorView::F32(t)) => {
            Ok(Tensor::from_typed::<f32>(typed_reduce_view_erased(
                buffers,
                &t,
                axes,
                ReduceOp::SumSquares,
                "reduce_sum_squares",
                exec,
            )?))
        }
        #[cfg(feature = "dtype-f64")]
        TensorRead::View(TensorView::F64(t)) => {
            Ok(Tensor::from_typed::<f64>(typed_reduce_view_erased(
                buffers,
                &t,
                axes,
                ReduceOp::SumSquares,
                "reduce_sum_squares",
                exec,
            )?))
        }
        _ => Err(unsupported_sum_squares_dtype(
            "reduce_sum_squares",
            input.dtype(),
        )),
    }
}

/// # Errors
///
/// Returns [`crate::Error::Validation`] with `AxisOutOfBounds` or
/// `DuplicateAxis` for invalid axes, [`crate::Error::Unsupported`] for `Bool`, or a typed backend
/// error when the input storage cannot be read. A zero-length reduced axis is the empty product:
/// every output element is `1`.
pub(crate) fn reduce_prod(input: &Tensor, axes: &[usize], exec: Exec<'_>) -> crate::Result<Tensor> {
    if let Some(output) = reduction_empty_axes_noop("reduce_prod", input, axes)? {
        return Ok(output);
    }

    let input = host_operand("reduce_prod", input)?;
    match &input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => Ok(Tensor::from_typed::<f32>(typed_reduce_prod(
            view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => Ok(Tensor::from_typed::<f64>(typed_reduce_prod(
            view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-i32")]
        TensorView::I32(view) => Ok(Tensor::from_typed::<i32>(typed_reduce_prod_wrapping(
            view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-i64")]
        TensorView::I64(view) => Ok(Tensor::from_typed::<i64>(typed_reduce_prod_wrapping(
            view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-bool")]
        TensorView::Bool(_) => Err(unsupported_dtype_with_supported(
            "reduce_prod",
            DType::Bool,
            "F32/F64/I32/I64/C32/C64",
        )),
        #[cfg(feature = "dtype-c32")]
        TensorView::C32(view) => Ok(Tensor::from_typed::<Complex32>(typed_reduce_prod(
            view, axes, exec,
        )?)),
        #[cfg(feature = "dtype-c64")]
        TensorView::C64(view) => Ok(Tensor::from_typed::<Complex64>(typed_reduce_prod(
            view, axes, exec,
        )?)),
        #[allow(unreachable_patterns)]
        other => Err(tenferro_cpu_basic::dtype_disabled(
            "reduce_prod",
            other.dtype(),
        )),
    }
}

pub(crate) fn reduce_prod_read(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    axes: &[usize],
    mut exec: Exec<'_>,
) -> crate::Result<Tensor> {
    if let Some(output) =
        reduction_read_empty_axes_noop(buffers, "reduce_prod", &input, axes, exec.reborrow())?
    {
        return Ok(output);
    }

    match input {
        TensorRead::Tensor(input) => reduce_prod(input, axes, exec),
        #[cfg(feature = "dtype-f32")]
        TensorRead::View(TensorView::F32(t)) => Ok(Tensor::from_typed::<f32>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Product, "reduce_prod", exec)?,
        )),
        #[cfg(feature = "dtype-f64")]
        TensorRead::View(TensorView::F64(t)) => Ok(Tensor::from_typed::<f64>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Product, "reduce_prod", exec)?,
        )),
        #[cfg(feature = "dtype-i32")]
        TensorRead::View(TensorView::I32(t)) => Ok(Tensor::from_typed::<i32>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Product, "reduce_prod", exec)?,
        )),
        #[cfg(feature = "dtype-i64")]
        TensorRead::View(TensorView::I64(t)) => Ok(Tensor::from_typed::<i64>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Product, "reduce_prod", exec)?,
        )),
        #[cfg(feature = "dtype-bool")]
        TensorRead::View(TensorView::Bool(_)) => Err(unsupported_dtype_with_supported(
            "reduce_prod",
            DType::Bool,
            "F32/F64/I32/I64/C32/C64",
        )),
        #[cfg(feature = "dtype-c32")]
        TensorRead::View(TensorView::C32(t)) => Ok(Tensor::from_typed::<Complex32>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Product, "reduce_prod", exec)?,
        )),
        #[cfg(feature = "dtype-c64")]
        TensorRead::View(TensorView::C64(t)) => Ok(Tensor::from_typed::<Complex64>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Product, "reduce_prod", exec)?,
        )),
        #[allow(unreachable_patterns)]
        TensorRead::View(other) => Err(tenferro_cpu_basic::dtype_disabled("cpu", other.dtype())),
    }
}

/// # Errors
///
/// Returns [`crate::Error::Validation`] with `AxisOutOfBounds`,
/// `DuplicateAxis`, or `InvalidArgument` for invalid axes or zero-length
/// reductions, [`crate::Error::Unsupported`] for `Bool` and complex dtypes, or
/// a typed backend error when the input storage cannot be read.
pub(crate) fn reduce_max(input: &Tensor, axes: &[usize], exec: Exec<'_>) -> crate::Result<Tensor> {
    if let Some(output) = reduction_empty_axes_noop("reduce_max", input, axes)? {
        return Ok(output);
    }

    let input = host_operand("reduce_max", input)?;
    match &input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => Ok(Tensor::from_typed::<f32>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::Max,
            "reduce_max",
            exec,
        )?)),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => Ok(Tensor::from_typed::<f64>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::Max,
            "reduce_max",
            exec,
        )?)),
        #[cfg(feature = "dtype-i32")]
        TensorView::I32(view) => Ok(Tensor::from_typed::<i32>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::Max,
            "reduce_max",
            exec,
        )?)),
        #[cfg(feature = "dtype-i64")]
        TensorView::I64(view) => Ok(Tensor::from_typed::<i64>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::Max,
            "reduce_max",
            exec,
        )?)),
        TensorView::Bool(_) | TensorView::C32(_) | TensorView::C64(_) => Err(
            unsupported_dtype_with_supported("reduce_max", input.dtype(), "F32/F64/I32/I64"),
        ),
        #[allow(unreachable_patterns)]
        other => Err(tenferro_cpu_basic::dtype_disabled(
            "reduce_max",
            other.dtype(),
        )),
    }
}

pub(crate) fn reduce_max_read(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    axes: &[usize],
    mut exec: Exec<'_>,
) -> crate::Result<Tensor> {
    if let Some(output) =
        reduction_read_empty_axes_noop(buffers, "reduce_max", &input, axes, exec.reborrow())?
    {
        return Ok(output);
    }

    match input {
        TensorRead::Tensor(input) => reduce_max(input, axes, exec),
        #[cfg(feature = "dtype-f32")]
        TensorRead::View(TensorView::F32(t)) => Ok(Tensor::from_typed::<f32>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Max, "reduce_max", exec)?,
        )),
        #[cfg(feature = "dtype-f64")]
        TensorRead::View(TensorView::F64(t)) => Ok(Tensor::from_typed::<f64>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Max, "reduce_max", exec)?,
        )),
        #[cfg(feature = "dtype-i32")]
        TensorRead::View(TensorView::I32(t)) => Ok(Tensor::from_typed::<i32>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Max, "reduce_max", exec)?,
        )),
        #[cfg(feature = "dtype-i64")]
        TensorRead::View(TensorView::I64(t)) => Ok(Tensor::from_typed::<i64>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Max, "reduce_max", exec)?,
        )),
        view => Err(unsupported_dtype_with_supported(
            "reduce_max",
            view.dtype(),
            "F32/F64/I32/I64",
        )),
    }
}

/// # Errors
///
/// Returns [`crate::Error::Validation`] with `AxisOutOfBounds`,
/// `DuplicateAxis`, or `InvalidArgument` for invalid axes or zero-length
/// reductions, [`crate::Error::Unsupported`] for `Bool` and complex dtypes, or
/// a typed backend error when the input storage cannot be read.
pub(crate) fn reduce_min(input: &Tensor, axes: &[usize], exec: Exec<'_>) -> crate::Result<Tensor> {
    if let Some(output) = reduction_empty_axes_noop("reduce_min", input, axes)? {
        return Ok(output);
    }

    let input = host_operand("reduce_min", input)?;
    match &input {
        #[cfg(feature = "dtype-f32")]
        TensorView::F32(view) => Ok(Tensor::from_typed::<f32>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::Min,
            "reduce_min",
            exec,
        )?)),
        #[cfg(feature = "dtype-f64")]
        TensorView::F64(view) => Ok(Tensor::from_typed::<f64>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::Min,
            "reduce_min",
            exec,
        )?)),
        #[cfg(feature = "dtype-i32")]
        TensorView::I32(view) => Ok(Tensor::from_typed::<i32>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::Min,
            "reduce_min",
            exec,
        )?)),
        #[cfg(feature = "dtype-i64")]
        TensorView::I64(view) => Ok(Tensor::from_typed::<i64>(typed_reduce_erased(
            view,
            axes,
            ReduceOp::Min,
            "reduce_min",
            exec,
        )?)),
        TensorView::Bool(_) | TensorView::C32(_) | TensorView::C64(_) => Err(
            unsupported_dtype_with_supported("reduce_min", input.dtype(), "F32/F64/I32/I64"),
        ),
        #[allow(unreachable_patterns)]
        other => Err(tenferro_cpu_basic::dtype_disabled(
            "reduce_min",
            other.dtype(),
        )),
    }
}

pub(crate) fn reduce_min_read(
    buffers: &mut BufferPool,
    input: TensorRead<'_>,
    axes: &[usize],
    mut exec: Exec<'_>,
) -> crate::Result<Tensor> {
    if let Some(output) =
        reduction_read_empty_axes_noop(buffers, "reduce_min", &input, axes, exec.reborrow())?
    {
        return Ok(output);
    }

    match input {
        TensorRead::Tensor(input) => reduce_min(input, axes, exec),
        #[cfg(feature = "dtype-f32")]
        TensorRead::View(TensorView::F32(t)) => Ok(Tensor::from_typed::<f32>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Min, "reduce_min", exec)?,
        )),
        #[cfg(feature = "dtype-f64")]
        TensorRead::View(TensorView::F64(t)) => Ok(Tensor::from_typed::<f64>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Min, "reduce_min", exec)?,
        )),
        #[cfg(feature = "dtype-i32")]
        TensorRead::View(TensorView::I32(t)) => Ok(Tensor::from_typed::<i32>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Min, "reduce_min", exec)?,
        )),
        #[cfg(feature = "dtype-i64")]
        TensorRead::View(TensorView::I64(t)) => Ok(Tensor::from_typed::<i64>(
            typed_reduce_view_erased(buffers, &t, axes, ReduceOp::Min, "reduce_min", exec)?,
        )),
        view => Err(unsupported_dtype_with_supported(
            "reduce_min",
            view.dtype(),
            "F32/F64/I32/I64",
        )),
    }
}

/// The compiled axis-reduction plan for one call-site layout.
///
/// With an engine plan cache the plan is compiled once per
/// (dtype, op, layouts, axes) and replayed afterwards (#2769): compiling it
/// dominates a small reduction. Without one, or for an op this table does not
/// name, the plan is compiled for the call.
#[allow(clippy::too_many_arguments)]
fn reduce_plan(
    plans: Option<&CpuPlanCache>,
    dtype: KernelDType,
    op: ReduceOp,
    src_dims: &[usize],
    src_strides: &[isize],
    dest_dims: &[usize],
    dest_strides: &[isize],
    axes: &[usize],
) -> Result<Arc<ErasedReducePlan>, strided_kernel::StridedError> {
    let compile = || {
        ErasedReducePlan::compile_axes(
            dtype,
            op,
            src_dims,
            src_strides,
            dest_dims,
            dest_strides,
            axes,
        )
    };
    let op_code = match op {
        ReduceOp::Sum => Some(0usize),
        ReduceOp::Product => Some(1),
        ReduceOp::SumSquares => Some(2),
        ReduceOp::Max => Some(3),
        ReduceOp::Min => Some(4),
        _ => None,
    };
    let (Some(plans), Some(op_code)) = (plans, op_code) else {
        return compile().map(Arc::new);
    };
    let key = IndexedPlanKey::from_slices(
        IndexedPlanFamily::Reduce,
        dtype,
        dtype,
        &[src_dims, dest_dims],
        &[src_strides, dest_strides],
        &[axes, &[op_code]],
    );
    plans.reduce(key, compile)
}

fn typed_reduce_erased<T>(
    input: &HostView<'_, T>,
    axes: &[usize],
    op: ReduceOp,
    label: &'static str,
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: Copy + Clone + TensorScalar,
{
    typed_reduce_erased_with(None, input, axes, op, label, exec)
}

fn typed_reduce_erased_with<T>(
    plans: Option<&CpuPlanCache>,
    input: &HostView<'_, T>,
    axes: &[usize],
    op: ReduceOp,
    label: &'static str,
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: Copy + Clone + TensorScalar,
{
    validate_reduced_axes(label, input.shape(), axes, op)?;
    if axes.is_empty() {
        // INVARIANT: empty-axis typed reductions preserve values exactly while
        // satisfying the owned-output contract.
        return input.duplicate();
    }

    let output_shape = reduction_output_shape(input.shape(), axes);
    let output_len =
        tenferro_tensor::validate::checked_shape_product(label, "output shape", &output_shape)?;
    let output_strides = col_major_strides(&output_shape);
    let dtype = kernel_dtype(T::dtype());
    // The host type is the placement evidence; only the layout is described here.
    let input_view = strided_kernel::StridedView::<T>::new(
        input.as_host_slice(),
        input.shape(),
        input.strides(),
        input.offset(),
    )
    .map_err(|err| crate::Error::backend_source(label, err))?;
    let plan = reduce_plan(
        plans,
        dtype,
        op,
        input_view.dims(),
        input_view.strides(),
        &output_shape,
        &output_strides,
        axes,
    )
    .map_err(|err| crate::Error::backend_source(label, err))?;
    let source = unsafe {
        // SAFETY: this operation supplies initialized typed bytes with
        // alignment and dtype matching the descriptor; validated dimensions,
        // strides, and offset keep every reachable source element in bounds
        // for the retained borrow.
        crate::erased_raw_strided_ref(
            dtype,
            typed_bytes(input_view.data()),
            input_view.dims(),
            input_view.strides(),
            input_view.offset(),
        )
    }
    .map_err(|err| crate::Error::backend_source(label, err))?;
    // The destination starts as `MaybeUninit<T>`: no `T` is claimed to exist
    // until the full-overwrite plan below has written every element.
    let mut output: Vec<std::mem::MaybeUninit<T>> = Vec::with_capacity(output_len);
    output.resize_with(output_len, std::mem::MaybeUninit::uninit);
    // SAFETY: `MaybeUninit<T>` has the size and alignment of `T`, so the slice
    // covers exactly `output_len` elements of uninitialized byte storage.
    let output_bytes = unsafe {
        std::slice::from_raw_parts_mut(
            output.as_mut_ptr().cast::<std::mem::MaybeUninit<u8>>(),
            output_len * std::mem::size_of::<T>(),
        )
    };
    let mut dest = unsafe {
        // SAFETY: the storage is exclusively owned, aligned for `T` and sized
        // for the validated column-major output; the following kernel
        // overwrites every reachable element before typed exposure.
        crate::erased_raw_strided_uninit_mut(dtype, output_bytes, &output_shape, &output_strides, 0)
    }
    .map_err(|err| crate::Error::backend_source(label, err))?;
    let source_ptr = strided_kernel::ErasedRawStridedPtr::from_ref(&source);
    plan.execute_uninit(&mut dest, &source_ptr, exec)
        .map_err(|err| crate::Error::backend_source(label, err))?;

    let mut output = std::mem::ManuallyDrop::new(output);
    // SAFETY: the reduction plan wrote every element, and `MaybeUninit<T>` and
    // `T` share layout, so the allocation is a valid `Vec<T>`.
    let output = unsafe {
        Vec::from_raw_parts(
            output.as_mut_ptr().cast::<T>(),
            output.len(),
            output.capacity(),
        )
    };
    TypedTensor::from_vec_col_major(output_shape, output)
}

fn typed_reduce_view_erased<T, TR>(
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T, TR>,
    axes: &[usize],
    op: ReduceOp,
    label: &'static str,
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: Copy + Clone + TensorScalar + crate::buffer_pool::PoolScalar + 'static,
    TR: TensorRank,
{
    typed_reduce_view_erased_with(None, buffers, input, axes, op, label, exec)
}

fn typed_reduce_view_erased_with<T, TR>(
    plans: Option<&CpuPlanCache>,
    buffers: &mut BufferPool,
    input: &TypedTensorView<'_, T, TR>,
    axes: &[usize],
    op: ReduceOp,
    label: &'static str,
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: Copy + Clone + TensorScalar + crate::buffer_pool::PoolScalar + 'static,
    TR: TensorRank,
{
    validate_reduced_axes(label, input.shape(), axes, op)?;
    if axes.is_empty() {
        return Err(crate::Error::unsupported(
            label,
            "empty-axis view reductions require backend-owned materialization",
        ));
    }

    let output_shape = reduction_output_shape(input.shape(), axes);
    let output_strides = col_major_strides(&output_shape);
    let dtype = kernel_dtype(T::dtype());
    let input_view = typed_view_from_view(label, input)?;
    let plan = reduce_plan(
        plans,
        dtype,
        op,
        input_view.dims(),
        input_view.strides(),
        &output_shape,
        &output_strides,
        axes,
    )
    .map_err(|err| crate::Error::backend_source(label, err))?;
    let source = unsafe {
        // SAFETY: this operation supplies initialized typed bytes with
        // alignment and dtype matching the descriptor; validated dimensions,
        // strides, and offset keep every reachable source element in bounds
        // for the retained borrow.
        crate::erased_raw_strided_ref(
            dtype,
            typed_bytes(input_view.data()),
            input_view.dims(),
            input_view.strides(),
            input_view.offset(),
        )
    }
    .map_err(|err| crate::Error::backend_source(label, err))?;
    let mut output = PooledUninitOutput::<T>::new(buffers, &output_shape)?;
    let mut dest = unsafe {
        // SAFETY: the output guard exclusively owns aligned storage whose
        // byte layout agrees with dtype; validated dimensions, strides, and
        // offset keep every destination in bounds, and the following kernel
        // overwrites every reachable element before typed exposure.
        crate::erased_raw_strided_uninit_mut(
            dtype,
            output.as_uninit_bytes_mut(),
            &output_shape,
            &output_strides,
            0,
        )
    }
    .map_err(|err| crate::Error::backend_source(label, err))?;
    let source_ptr = strided_kernel::ErasedRawStridedPtr::from_ref(&source);
    plan.execute_uninit(&mut dest, &source_ptr, exec)
        .map_err(|err| crate::Error::backend_source(label, err))?;

    // SAFETY: the reduction plan writes every logical destination element.
    unsafe { output.assume_init_recycled() }
}

/// # Errors
///
/// Returns [`crate::Error::Validation`] with `AxisOutOfBounds` or
/// `DuplicateAxis` for invalid axes, or a typed backend error while materializing the result. A
/// zero-length reduced axis is the empty sum: every output element is `0`.
pub(crate) fn typed_reduce_sum<T>(
    plans: Option<&CpuPlanCache>,
    input: &HostView<'_, T>,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: Copy + Clone + Send + Sync + TensorScalar,
{
    typed_reduce_erased_with(plans, input, axes, ReduceOp::Sum, "reduce_sum", exec)
}

fn typed_reduce_sum_wrapping<T>(
    plans: Option<&CpuPlanCache>,
    input: &HostView<'_, T>,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: WrappingReductionElem + TensorScalar,
{
    // INVARIANT: the pinned strided-kernel `ErasedReduceScalar` implementation
    // for i32/i64 uses `wrapping_add`; the CPU overflow regression test pins
    // this delegated two's-complement contract.
    typed_reduce_erased_with(plans, input, axes, ReduceOp::Sum, "reduce_sum", exec)
}

/// # Errors
///
/// Returns [`crate::Error::Validation`] with `AxisOutOfBounds` or
/// `DuplicateAxis` for invalid axes, or a typed backend error while materializing the result. A
/// zero-length reduced axis is the empty product: every output element is `1`.
pub(crate) fn typed_reduce_prod<T>(
    input: &HostView<'_, T>,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: Copy + Clone + Send + Sync + TensorScalar,
{
    typed_reduce_erased(input, axes, ReduceOp::Product, "reduce_prod", exec)
}

fn typed_reduce_prod_wrapping<T>(
    input: &HostView<'_, T>,
    axes: &[usize],
    exec: Exec<'_>,
) -> crate::Result<TypedTensor<T>>
where
    T: WrappingReductionElem + TensorScalar,
{
    // INVARIANT: the pinned strided-kernel `ErasedReduceScalar` implementation
    // for i32/i64 uses `wrapping_mul`; the CPU overflow regression test pins
    // this delegated two's-complement contract.
    typed_reduce_erased(input, axes, ReduceOp::Product, "reduce_prod", exec)
}

#[cfg(test)]
mod tests;
