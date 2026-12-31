//! Layer normalization and RMS normalization along one axis.

use std::mem::MaybeUninit;

use strided_kernel::Exec;
use strided_nn::row::{
    norm_row_forward, norm_row_scratch_len, AxisShape, NormEntry, NormRow, NormStats,
};
use strided_nn::NormError;

use crate::host::{
    arena_bytes, compact_slice, gather, read_operand, with_host_workspace, write_target, Arena,
};
use crate::softmax::RowScalar;
use tenferro_core::{
    engine::Workspace,
    op::{Call, Error, Meta, Metas, Op, Operand, Shapes},
    target::Target,
    tensor::{DType, View},
};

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
        NormError::EmptyWidth
        | NormError::UnevenRows { .. }
        | NormError::LengthMismatch { .. } => Error::Shape,
        NormError::ScratchTooSmall { .. } | NormError::SizeOverflow { .. } => Error::Unsupported,
    }
}

impl Op for Norm {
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
        y.push(Meta::new(input.dtype, input.dims.clone()));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        with_host_workspace(&mut e, |exec, work| self.run_host(x, y, exec, work))
    }
}

impl Norm {
    fn run_host(
        &self,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
        exec: Exec<'_>,
        work: Option<&mut Workspace<'_>>,
    ) -> Result<(), Error> {
        let arity = 1 + usize::from(self.weight) + usize::from(self.bias);
        if x.len() != arity {
            return Err(Error::Shape);
        }
        let [target] = y else {
            return Err(Error::Shape);
        };
        let (view, _) = read_operand(x[0])?;
        let mut index = 1;
        let weight = if self.weight {
            let (view, _) = read_operand(x[index])?;
            index += 1;
            Some(view)
        } else {
            None
        };
        let bias = if self.bias {
            let (view, _) = read_operand(x[index])?;
            Some(view)
        } else {
            None
        };
        match view.dtype() {
            DType::F32 => run_norm_typed::<f32>(self, view, weight, bias, target, exec, work),
            DType::F64 => run_norm_typed::<f64>(self, view, weight, bias, target, exec, work),
            _ => Err(Error::Unsupported),
        }
    }
}

fn run_norm_typed<T: RowScalar>(
    op: &Norm,
    input: View<'_>,
    weight: Option<View<'_>>,
    bias: Option<View<'_>>,
    target: &mut Target<'_>,
    mut exec: Exec<'_>,
    work: Option<&mut Workspace<'_>>,
) -> Result<(), Error> {
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let shape = view.dims().to_vec();
    if op.axis >= shape.len() {
        return Err(Error::Shape);
    }
    if !op.eps.is_finite() || op.eps < 0.0 {
        return Err(Error::Unsupported);
    }
    let axis_len = shape[op.axis];
    let len = shape
        .iter()
        .try_fold(1usize, |len, &dim| len.checked_mul(dim))
        .ok_or(Error::Shape)?;
    if len == 0 {
        return write_target::<T>(target, |_, _, _| Ok(()));
    }
    let axis_shape = AxisShape {
        inner: shape[..op.axis].iter().product(),
        axis_len,
        outer: shape[op.axis + 1..].iter().product(),
    };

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
    for view in [weight_view.as_ref(), bias_view.as_ref()].into_iter().flatten() {
        if view.dims() != [axis_len] {
            return Err(Error::Shape);
        }
    }
    let x_compact = compact_slice(&view);
    let weight_compact = weight_view.as_ref().and_then(compact_slice);
    let bias_compact = bias_view.as_ref().and_then(compact_slice);
    let spec = NormRow { center: op.center };
    let row_scratch_len = norm_row_scratch_len::<T>(
        spec,
        axis_shape,
        NormEntry::Forward,
        exec.budget().get(),
    );
    let mut total_bytes = arena_bytes::<T>(if x_compact.is_none() { len } else { 0 });
    if weight_view.is_some() && weight_compact.is_none() {
        total_bytes = total_bytes.saturating_add(arena_bytes::<T>(axis_len));
    }
    if bias_view.is_some() && bias_compact.is_none() {
        total_bytes = total_bytes.saturating_add(arena_bytes::<T>(axis_len));
    }
    total_bytes = total_bytes.saturating_add(arena_bytes::<T>(row_scratch_len));
    let mut owned = Vec::<u128>::new();
    let mut empty = [MaybeUninit::<u8>::uninit(); 0];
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
