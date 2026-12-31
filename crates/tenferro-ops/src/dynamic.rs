//! Dynamic-extent operations: runtime truncation and padding to a reference.

use strided_kernel::{
    col_major_strides, ErasedRawStridedPtr, ErasedRawStridedUninitMut, ErasedSlicePlan, Exec,
    KernelStorageElement, RawStridedRef,
};

use crate::host::{erased_ref, map_strided, normalize_axis, prepare, with_host_exec, write_target};
use crate::structural::{run_pad_typed, Pad};
use tenferro_core::{
    op::{Call, Dim, Dims, Error, Extent, Meta, Metas, Op, Operand, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};

fn builtin(dtype: DType) -> bool {
    !matches!(dtype, DType::External(_))
}

/// Truncates one signed axis to a run-time scalar size.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::DynamicTruncate;
///
/// let x = Tensor::new([4], &[1.0_f64, 2.0, 3.0, 4.0])?.into_dyn();
/// let size = Tensor::new([], &[2_i64])?.into_dyn();
/// let y = apply(&DynamicTruncate { axis: 0 }, &mut serial(), [&x, &size])?;
/// assert_eq!(y.layout().dims(), &[2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicTruncate {
    /// Signed axis.
    pub axis: isize,
}

impl DynamicTruncate {
    /// Truncates `axis` to the size operand.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::DynamicTruncate;
    /// assert_eq!(DynamicTruncate::new(-1).axis, -1);
    /// ```
    pub const fn new(axis: isize) -> Self {
        Self { axis }
    }
}

impl Op for DynamicTruncate {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand, size] = x else {
            return Err(Error::Shape);
        };
        if !builtin(operand.dtype) {
            return Err(Error::Unsupported);
        }
        if !matches!(size.dtype, DType::F32 | DType::F64 | DType::I64) || !size.dims.is_empty() {
            return Err(Error::Unsupported);
        }
        let axis = normalize_axis(self.axis, operand.dims.len())?;
        let unknown = cx.symbolic()?;
        let mut dims: Vec<Dim> = operand.dims.iter().copied().collect();
        dims[axis] = unknown;
        y.push(Meta::new(operand.dtype, Dims::from(&dims[..])).with_extent(Extent::Deferred));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [operand, size] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let operand = prepare(&mut e, *operand)?;
        let size = prepare(&mut e, *size)?;
        let operand_view = operand.view();
        let size_view = size.view();
        let axis = normalize_axis(self.axis, operand_view.layout().dims().len())?;
        let axis_extent = operand_view.layout().dims()[axis];
        let actual = truncate_size(size_view, axis_extent)?;
        let mut actual_dims = operand_view.layout().dims().to_vec();
        actual_dims[axis] = actual;
        e.allocate(target, &actual_dims)?;
        with_host_exec(&mut e, |exec| {
            dispatch_view!(
                operand_view,
                run_dynamic_truncate,
                &actual_dims,
                target,
                exec
            )
        })
    }
}

fn truncate_size(view: View<'_>, axis_extent: usize) -> Result<usize, Error> {
    if !view.layout().dims().is_empty() {
        return Err(Error::Shape);
    }
    let value = match view.dtype() {
        DType::I64 => {
            let guard = view.map()?;
            let raw = guard.host::<i64>()?;
            let index = usize::try_from(raw.offset()).map_err(|_| Error::Shape)?;
            let value = *raw.data().get(index).ok_or(Error::Shape)?;
            if value <= 0 {
                return Ok(0);
            }
            return Ok(usize::try_from(value).map_or(axis_extent, |v| v.min(axis_extent)));
        }
        DType::F32 => {
            let guard = view.map()?;
            let raw = guard.host::<f32>()?;
            let index = usize::try_from(raw.offset()).map_err(|_| Error::Shape)?;
            f64::from(*raw.data().get(index).ok_or(Error::Shape)?)
        }
        DType::F64 => {
            let guard = view.map()?;
            let raw = guard.host::<f64>()?;
            let index = usize::try_from(raw.offset()).map_err(|_| Error::Shape)?;
            *raw.data().get(index).ok_or(Error::Shape)?
        }
        _ => return Err(Error::Unsupported),
    };
    if !value.is_finite() {
        return Err(Error::Shape);
    }
    let rounded = value.round().max(0.0).min(axis_extent as f64);
    Ok(rounded as usize)
}

fn run_dynamic_truncate<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    limits: &[usize],
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let rank = raw.dims().len();
    let starts = vec![0usize; rank];
    let strides = vec![1usize; rank];
    let out_strides = col_major_strides(y.layout().dims());
    let plan = ErasedSlicePlan::compile(
        <T as KernelStorageElement>::DTYPE,
        raw.dims(),
        raw.strides(),
        y.layout().dims(),
        &out_strides,
        &starts,
        limits,
        &strides,
    )
    .map_err(map_strided)?;
    let operand = erased_ref(&raw)?;
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
    write_target::<T>(y, |dest, dims, target_strides| {
        let mut dst =
            ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, target_strides, 0)
                .map_err(map_strided)?;
        plan.execute_uninit(&mut dst, &operand_ptr, exec)
            .map_err(map_strided)
    })
}

/// Zero-pads one signed axis up to the extent of a reference tensor.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::PadToMatch;
///
/// let x = Tensor::new([2], &[1.0_f64, 2.0])?.into_dyn();
/// let reference = Tensor::new([4], &[0.0_f64; 4])?.into_dyn();
/// let y = apply(&PadToMatch { axis: 0 }, &mut serial(), [&x, &reference])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[1.0, 2.0, 0.0, 0.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadToMatch {
    /// Signed axis.
    pub axis: isize,
}

impl PadToMatch {
    /// Pads `axis` to the reference extent.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::PadToMatch;
    /// assert_eq!(PadToMatch::new(0).axis, 0);
    /// ```
    pub const fn new(axis: isize) -> Self {
        Self { axis }
    }
}

impl Op for PadToMatch {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand, reference] = x else {
            return Err(Error::Shape);
        };
        if !builtin(operand.dtype) {
            return Err(Error::Unsupported);
        }
        let axis = normalize_axis(self.axis, operand.dims.len())?;
        normalize_axis(self.axis, reference.dims.len())?;
        let mut dims: Vec<Dim> = operand.dims.iter().copied().collect();
        dims[axis] = cx.max(operand.dims[axis], reference.dims[axis])?;
        y.push(Meta::new(operand.dtype, Dims::from(&dims[..])));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [operand, reference] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let reference_dims = match reference {
            Operand::Read { view, .. } => view.layout().dims(),
            Operand::InTarget { .. } => return Err(Error::Unsupported),
        };
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        let dims = view.layout().dims();
        let axis = normalize_axis(self.axis, dims.len())?;
        let reference_axis = *reference_dims
            .get(normalize_axis(self.axis, reference_dims.len())?)
            .ok_or(Error::Shape)?;
        let current = dims[axis];
        let mut low = vec![0i64; dims.len()];
        let mut high = vec![0i64; dims.len()];
        let interior = vec![0i64; dims.len()];
        if reference_axis > current {
            let delta = reference_axis.checked_sub(current).ok_or(Error::Shape)?;
            high[axis] = i64::try_from(delta).map_err(|_| Error::Shape)?;
        } else {
            low[axis] = 0;
        }
        let config = Pad {
            edge_padding_low: low,
            edge_padding_high: high,
            interior_padding: interior,
        };
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_pad_dispatch, &config, target, exec)
        })
    }
}

fn run_pad_dispatch<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    config: &Pad,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    run_pad_typed::<T>(raw, config, y, exec)
}
