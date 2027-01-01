//! Layer normalization and RMS normalization along one axis.

use std::mem::MaybeUninit;

use strided_kernel::Exec;
use strided_nn::row::{norm_row_forward, norm_row_scratch_len, NormEntry, NormRow, NormStats};
use strided_nn::NormError;

use crate::host::{
    arena_bytes, contiguous_slice, gather, read, try_write_contiguous_target, with_host_exec,
    with_host_workspace, write_contiguous_target, write_target, Arena,
};
use crate::softmax::{
    axis_shape_inline, grow_row_scratch, RowScalar, RowScratchKey, ROW_SCRATCH_NORM,
};
use tenferro_core::{
    engine::{Execution, Workspace},
    op::{Call, Error, Meta, Metas, Op, Shapes},
    target::Target,
    tensor::{DType, View},
};
use tenferro_cpu::one_route::CpuExt;

/// Layer normalization (`center = true`) or RMS normalization along one axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::apply;
/// use tenferro_core::tensor::Tensor;
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Norm;
///
/// let x = Tensor::new([2], &[1.0_f64, 3.0])?;
/// let y = apply(&Norm::layer(0, 1e-5), &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data().len(), 2);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Norm {
    center: bool,
    axis: usize,
    eps: f64,
    weight: bool,
    bias: bool,
}

impl Norm {
    /// The old core-op names covered by this operation.
    pub const NAMES: &'static [&'static str] = &["layer_norm", "rms_norm"];

    /// A normalization with optional affine operands.
    pub fn new(center: bool, axis: usize, eps: f64, weight: bool, bias: bool) -> Self {
        Self {
            center,
            axis,
            eps,
            weight,
            bias,
        }
    }

    /// Layer normalization along `axis`.
    pub fn layer(axis: usize, eps: f64) -> Self {
        Self::new(true, axis, eps, false, false)
    }

    /// RMS normalization along `axis`.
    pub fn rms(axis: usize, eps: f64) -> Self {
        Self::new(false, axis, eps, false, false)
    }

    /// Selects whether weight and bias operands are present.
    #[must_use]
    pub fn with_affine(mut self, weight: bool, bias: bool) -> Self {
        self.weight = weight;
        self.bias = bias;
        self
    }

    /// The canonical operation registered under an old core-op name.
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "layer_norm" => Self::layer(0, 1e-5),
            "rms_norm" => Self::rms(0, 1e-5),
            _ => return None,
        })
    }

    /// Whether the row mean is subtracted.
    pub fn is_centered(&self) -> bool {
        self.center
    }

    /// The normalized axis.
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// The epsilon added to the variance or mean square.
    pub fn eps(&self) -> f64 {
        self.eps
    }

    /// Whether a weight operand is present.
    pub fn has_weight(&self) -> bool {
        self.weight
    }

    /// Whether a bias operand is present.
    pub fn has_bias(&self) -> bool {
        self.bias
    }
}

fn map_norm_error(error: NormError) -> Error {
    match error {
        NormError::EmptyWidth | NormError::UnevenRows { .. } | NormError::LengthMismatch { .. } => {
            Error::Shape
        }
        NormError::ScratchTooSmall { .. } | NormError::SizeOverflow { .. } => Error::Unsupported,
    }
}

impl Op for Norm {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let arity = 1 + usize::from(self.weight) + usize::from(self.bias);
        if x.len() != arity {
            return Err(Error::Shape);
        }
        let input = &x[0];
        if !matches!(input.dtype, DType::F32 | DType::F64) {
            return Err(Error::Unsupported);
        }
        if self.axis >= input.dims.len() {
            return Err(Error::Shape);
        }
        if !self.eps.is_finite() || self.eps < 0.0 {
            return Err(Error::Unsupported);
        }
        if self.weight || self.bias {
            let extent = input.dims[self.axis];
            let mut index = 1;
            for present in [self.weight, self.bias] {
                if !present {
                    continue;
                }
                let param = &x[index];
                if param.dtype != input.dtype {
                    return Err(Error::Unsupported);
                }
                if param.dims.len() != 1 {
                    return Err(Error::Shape);
                }
                cx.same(param.dims[0], extent)?;
                index += 1;
            }
        }
        y.push(Meta::new(input.dtype, input.dims.clone()));
        Ok(())
    }

    #[inline]
    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let arity = 1 + usize::from(self.weight) + usize::from(self.bias);
        if x.len() != arity {
            return Err(Error::Shape);
        }
        let [target] = y else {
            return Err(Error::Shape);
        };
        let (view, _) = read(x[0])?;
        if !self.weight
            && !self.bias
            && view.layout().is_contiguous()
            && target.layout().is_contiguous()
            && view.layout().dims().len() <= 8
        {
            crate::path_counters::record_norm_direct();
            if e.cpu().is_none_or(|cpu| cpu.threads() == 1) {
                return match view.dtype() {
                    DType::F32 => run_norm_direct_serial::<f32>(self, view, target, &mut e),
                    DType::F64 => run_norm_direct_serial::<f64>(self, view, target, &mut e),
                    _ => Err(Error::Unsupported),
                };
            }
            return match view.dtype() {
                DType::F32 => run_norm_direct_parallel::<f32>(self, view, target, &mut e),
                DType::F64 => run_norm_direct_parallel::<f64>(self, view, target, &mut e),
                _ => Err(Error::Unsupported),
            };
        }
        let mut index = 1;
        let weight = if self.weight {
            let (view, _) = read(x[index])?;
            index += 1;
            Some(view)
        } else {
            None
        };
        let bias = if self.bias {
            let (view, _) = read(x[index])?;
            Some(view)
        } else {
            None
        };
        crate::path_counters::record_norm_fallback();
        with_host_workspace(&mut e, |exec, work| match view.dtype() {
            DType::F32 => run_norm_fallback::<f32>(self, view, weight, bias, target, exec, work),
            DType::F64 => run_norm_fallback::<f64>(self, view, weight, bias, target, exec, work),
            _ => Err(Error::Unsupported),
        })
    }
}

#[inline]
fn run_norm_direct_serial<T: RowScalar>(
    op: &Norm,
    input: View<'_>,
    target: &mut Target<'_>,
    e: &mut Execution<'_>,
) -> Result<(), Error> {
    if !op.eps.is_finite() || op.eps < 0.0 {
        return Err(Error::Unsupported);
    }
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let (axis_shape, len) = axis_shape_inline(view.dims(), op.axis)?;
    if len == 0 {
        return write_contiguous_target::<T>(target, |_| {});
    }
    // INVARIANT: `input.layout().is_contiguous()` guarantees `view.data()` holds
    // all `len` logical elements consecutively in column-major order from `view.offset()`.
    let x_slice = contiguous_slice(&view, len)?;
    let spec = NormRow { center: op.center };
    let eps = T::from_f64(op.eps);
    if axis_shape.inner == 1 {
        // Contiguous rows need no kernel scratch.
        let mut scratch = Vec::new();
        return execute_norm_row_serial(spec, axis_shape, eps, x_slice, len, target, &mut scratch);
    }
    let key = RowScratchKey::new::<T>(ROW_SCRATCH_NORM, op.center, axis_shape);
    let mut scratch = e.lease(key, || Ok(Vec::new()))?;
    execute_norm_row_serial(spec, axis_shape, eps, x_slice, len, target, &mut scratch)
}

#[inline(never)]
fn run_norm_direct_parallel<T: RowScalar>(
    op: &Norm,
    input: View<'_>,
    target: &mut Target<'_>,
    e: &mut Execution<'_>,
) -> Result<(), Error> {
    if !op.eps.is_finite() || op.eps < 0.0 {
        return Err(Error::Unsupported);
    }
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let (axis_shape, len) = axis_shape_inline(view.dims(), op.axis)?;
    if len == 0 {
        return write_contiguous_target::<T>(target, |_| {});
    }
    let x_slice = contiguous_slice(&view, len)?;
    let spec = NormRow { center: op.center };
    let eps = T::from_f64(op.eps);
    if axis_shape.inner == 1 {
        let mut scratch = Vec::new();
        return with_host_exec(e, |exec| {
            execute_norm_row_parallel(
                spec,
                axis_shape,
                eps,
                x_slice,
                len,
                target,
                exec,
                &mut scratch,
            )
        });
    }
    let key = RowScratchKey::new::<T>(ROW_SCRATCH_NORM, op.center, axis_shape);
    let mut scratch = e.lease(key, || Ok(Vec::new()))?;
    with_host_exec(e, |exec| {
        execute_norm_row_parallel(
            spec,
            axis_shape,
            eps,
            x_slice,
            len,
            target,
            exec,
            &mut scratch,
        )
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn execute_norm_row_serial<T: RowScalar>(
    spec: NormRow,
    axis_shape: strided_nn::row::AxisShape,
    eps: T,
    x_slice: &[T],
    len: usize,
    target: &mut Target<'_>,
    scratch: &mut Vec<MaybeUninit<T>>,
) -> Result<(), Error> {
    try_write_contiguous_target::<T>(target, |dest| {
        if dest.len() != len {
            return Err(Error::Shape);
        }
        norm_row_forward_retry_serial(spec, axis_shape, eps, x_slice, dest, scratch)
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn norm_row_forward_retry_serial<T: RowScalar>(
    spec: NormRow,
    axis_shape: strided_nn::row::AxisShape,
    eps: T,
    x_slice: &[T],
    dest: &mut [MaybeUninit<T>],
    scratch: &mut Vec<MaybeUninit<T>>,
) -> Result<(), Error> {
    let mut retried = false;
    loop {
        match norm_row_forward(
            spec,
            axis_shape,
            eps,
            x_slice,
            None,
            None,
            dest,
            Option::<NormStats<'_, T>>::None,
            scratch.as_mut_slice(),
            Exec::serial(),
        ) {
            Ok(()) => return Ok(()),
            Err(error @ NormError::ScratchTooSmall { need, .. }) => {
                let required =
                    norm_row_scratch_len::<T>(spec, axis_shape, NormEntry::Forward, 1).max(need);
                if retried || required <= scratch.len() {
                    return Err(map_norm_error(error));
                }
                grow_row_scratch(scratch, required)?;
                retried = true;
            }
            Err(error) => return Err(map_norm_error(error)),
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn execute_norm_row_parallel<T: RowScalar>(
    spec: NormRow,
    axis_shape: strided_nn::row::AxisShape,
    eps: T,
    x_slice: &[T],
    len: usize,
    target: &mut Target<'_>,
    exec: Exec<'_>,
    scratch: &mut Vec<MaybeUninit<T>>,
) -> Result<(), Error> {
    let mut exec = exec;
    try_write_contiguous_target::<T>(target, |dest| {
        if dest.len() != len {
            return Err(Error::Shape);
        }
        let mut retried = false;
        loop {
            match norm_row_forward(
                spec,
                axis_shape,
                eps,
                x_slice,
                None,
                None,
                dest,
                Option::<NormStats<'_, T>>::None,
                scratch.as_mut_slice(),
                exec.reborrow(),
            ) {
                Ok(()) => return Ok(()),
                Err(error @ NormError::ScratchTooSmall { need, .. }) => {
                    let required = norm_row_scratch_len::<T>(
                        spec,
                        axis_shape,
                        NormEntry::Forward,
                        exec.budget().get(),
                    )
                    .max(need);
                    if retried || required <= scratch.len() {
                        return Err(map_norm_error(error));
                    }
                    grow_row_scratch(scratch, required)?;
                    retried = true;
                }
                Err(error) => return Err(map_norm_error(error)),
            }
        }
    })
}

#[inline(never)]
fn run_norm_fallback<T: RowScalar>(
    op: &Norm,
    input: View<'_>,
    weight: Option<View<'_>>,
    bias: Option<View<'_>>,
    target: &mut Target<'_>,
    mut exec: Exec<'_>,
    work: Option<&mut Workspace<'_>>,
) -> Result<(), Error> {
    if !op.eps.is_finite() || op.eps < 0.0 {
        return Err(Error::Unsupported);
    }
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let (axis_shape, len) = axis_shape_inline(view.dims(), op.axis)?;
    let axis_len = axis_shape.axis_len;
    if len == 0 {
        return write_target::<T>(target, |_, _, _| Ok(()));
    }

    let weight_guard = match weight {
        Some(weight) => {
            if weight.dtype() != input.dtype() {
                return Err(Error::Unsupported);
            }
            Some(weight.map()?)
        }
        None => None,
    };
    let bias_guard = match bias {
        Some(bias) => {
            if bias.dtype() != input.dtype() {
                return Err(Error::Unsupported);
            }
            Some(bias.map()?)
        }
        None => None,
    };
    let weight_view = match &weight_guard {
        Some(guard) => Some(guard.host::<T>()?),
        None => None,
    };
    let bias_view = match &bias_guard {
        Some(guard) => Some(guard.host::<T>()?),
        None => None,
    };
    for view in [weight_view.as_ref(), bias_view.as_ref()]
        .into_iter()
        .flatten()
    {
        if view.dims() != [axis_len] {
            return Err(Error::Shape);
        }
    }
    let x_compact = if input.layout().is_contiguous() {
        Some(contiguous_slice(&view, len)?)
    } else {
        None
    };
    let weight_compact = match (weight, &weight_view) {
        (Some(w_in), Some(wv)) if w_in.layout().is_contiguous() => {
            Some(contiguous_slice(wv, axis_len)?)
        }
        _ => None,
    };
    let bias_compact = match (bias, &bias_view) {
        (Some(b_in), Some(bv)) if b_in.layout().is_contiguous() => {
            Some(contiguous_slice(bv, axis_len)?)
        }
        _ => None,
    };
    let spec = NormRow { center: op.center };
    let row_scratch_len =
        norm_row_scratch_len::<T>(spec, axis_shape, NormEntry::Forward, exec.budget().get());
    let mut total_bytes = arena_bytes::<T>(if x_compact.is_none() { len } else { 0 });
    if weight_view.is_some() && weight_compact.is_none() {
        total_bytes = total_bytes.saturating_add(arena_bytes::<T>(axis_len));
    }
    if bias_view.is_some() && bias_compact.is_none() {
        total_bytes = total_bytes.saturating_add(arena_bytes::<T>(axis_len));
    }
    total_bytes = total_bytes.saturating_add(arena_bytes::<T>(row_scratch_len));
    let mut owned = Vec::<u128>::new();
    let mut empty: [MaybeUninit<u8>; 0] = [];
    let bytes: &mut [MaybeUninit<u8>] = if total_bytes == 0 {
        &mut empty[..]
    } else {
        match work {
            Some(work) => work.byte_scratch(total_bytes)?,
            None => {
                owned.resize(total_bytes.div_ceil(16), 0);
                // SAFETY: the vector outlives the arena and is aligned for every scalar.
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
    let x_slice: &[T] = match x_compact {
        Some(slice) => slice,
        None => {
            let slots = arena.take::<T>(len);
            gather(&view, slots, exec.reborrow())?
        }
    };
    let weight_slice: Option<&[T]> = match (&weight_view, weight_compact) {
        (Some(_view), Some(slice)) => Some(slice),
        (Some(view), None) => {
            let slots = arena.take::<T>(axis_len);
            Some(gather(view, slots, exec.reborrow())?)
        }
        (None, _) => None,
    };
    let bias_slice: Option<&[T]> = match (&bias_view, bias_compact) {
        (Some(_view), Some(slice)) => Some(slice),
        (Some(view), None) => {
            let slots = arena.take::<T>(axis_len);
            Some(gather(view, slots, exec.reborrow())?)
        }
        (None, _) => None,
    };
    let row_scratch = arena.take::<T>(row_scratch_len);
    let eps = T::from_f64(op.eps);
    write_target::<T>(target, |dest, _, _| {
        if dest.len() != len {
            return Err(Error::Shape);
        }
        norm_row_forward(
            spec,
            axis_shape,
            eps,
            x_slice,
            weight_slice,
            bias_slice,
            dest,
            Option::<NormStats<'_, T>>::None,
            row_scratch,
            exec,
        )
        .map_err(map_norm_error)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use strided_nn::row::AxisShape;

    #[test]
    fn norm_row_retries_after_scratch_too_small() {
        let values = [1.0_f64, -0.5, 2.0, 0.25, 0.5, 1.5, -1.0, 3.0];
        let shape = AxisShape {
            inner: 2,
            axis_len: 4,
            outer: 1,
        };
        let spec = NormRow { center: true };
        let required = norm_row_scratch_len::<f64>(spec, shape, NormEntry::Forward, 1);
        assert!(required > 0);

        // An empty buffer fails, so the retry helper below must grow and retry.
        let mut raw = [MaybeUninit::<f64>::uninit(); 8];
        let mut empty = Vec::new();
        let error = norm_row_forward(
            spec,
            shape,
            1e-5,
            &values,
            None,
            None,
            &mut raw,
            Option::<NormStats<'_, f64>>::None,
            &mut empty,
            Exec::serial(),
        )
        .unwrap_err();
        assert!(matches!(error, NormError::ScratchTooSmall { .. }));

        let mut got = [MaybeUninit::<f64>::uninit(); 8];
        let mut scratch = Vec::new();
        norm_row_forward_retry_serial(spec, shape, 1e-5, &values, &mut got, &mut scratch).unwrap();
        assert!(scratch.len() >= required);
        let mut want = [MaybeUninit::<f64>::uninit(); 8];
        let mut reference = vec![MaybeUninit::<f64>::uninit(); required];
        norm_row_forward(
            spec,
            shape,
            1e-5,
            &values,
            None,
            None,
            &mut want,
            Option::<NormStats<'_, f64>>::None,
            &mut reference,
            Exec::serial(),
        )
        .unwrap();
        for i in 0..8 {
            // SAFETY: both calls wrote every output slot.
            let (g, w) = unsafe { (got[i].assume_init(), want[i].assume_init()) };
            assert_eq!(g.to_bits(), w.to_bits());
        }
    }
}
