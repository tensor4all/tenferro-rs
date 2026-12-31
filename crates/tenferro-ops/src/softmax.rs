//! Softmax, log-softmax and their masked variants for the validated route.

use std::mem::MaybeUninit;

use strided_kernel::{Exec, KernelStorageElement};
use strided_nn::row::{
    softmax_row_forward, softmax_row_scratch_len, AxisShape, Map as RowMap, MaskRef, RowFloat,
    SoftmaxEntry, SoftmaxRow,
};
use strided_nn::SoftmaxError;

use crate::host::{
    arena_bytes, compact_slice, gather, gather_bool_bytes, read_operand, with_host_workspace,
    write_target, Arena,
};
use tenferro_core::{
    engine::Workspace,
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Operand, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};

/// The softmax family over one axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::op::apply;
/// use tenferro_core::tensor::Tensor;
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Softmax;
///
/// let x = Tensor::new([2], &[0.0_f64, 0.0])?;
/// let y = apply(&Softmax::plain(0), &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[0.5, 0.5]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Softmax {
    axis: usize,
    log: bool,
    masked: bool,
}

impl Softmax {
    /// The old core-op names covered by this operation.
    pub const NAMES: &'static [&'static str] = &[
        "softmax",
        "log_softmax",
        "masked_softmax",
        "masked_log_softmax",
    ];

    /// A softmax (`log = false`) or log-softmax (`log = true`) along `axis`.
    pub fn new(axis: usize, log: bool, masked: bool) -> Self {
        Self { axis, log, masked }
    }

    /// Plain softmax along `axis`.
    pub fn plain(axis: usize) -> Self {
        Self::new(axis, false, false)
    }

    /// Log-softmax along `axis`.
    pub fn log(axis: usize) -> Self {
        Self::new(axis, true, false)
    }

    /// Masked softmax along `axis`.
    pub fn masked(axis: usize) -> Self {
        Self::new(axis, false, true)
    }

    /// Masked log-softmax along `axis`.
    pub fn masked_log(axis: usize) -> Self {
        Self::new(axis, true, true)
    }

    /// The canonical operation registered under an old core-op name.
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "softmax" => Self::plain(0),
            "log_softmax" => Self::log(0),
            "masked_softmax" => Self::masked(0),
            "masked_log_softmax" => Self::masked_log(0),
            _ => return None,
        })
    }

    /// The reduced axis.
    pub fn axis(&self) -> usize {
        self.axis
    }

    /// Whether this is log-softmax.
    pub fn is_log(&self) -> bool {
        self.log
    }

    /// Whether a mask operand is present.
    pub fn is_masked(&self) -> bool {
        self.masked
    }
}

pub(crate) trait RowScalar:
    RowFloat + Element + KernelStorageElement + Copy + Send + Sync + 'static
{
    fn from_f64(value: f64) -> Self;
}

impl RowScalar for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }
}

impl RowScalar for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
}

fn map_softmax_error(error: SoftmaxError) -> Error {
    match error {
        SoftmaxError::EmptyAxis
        | SoftmaxError::UnevenColumns { .. }
        | SoftmaxError::ShapeMismatch { .. }
        | SoftmaxError::LengthMismatch { .. } => Error::Shape,
        SoftmaxError::ScratchTooSmall { .. } | SoftmaxError::SizeOverflow { .. } => {
            Error::Unsupported
        }
    }
}

enum MapOwned {
    Linear(usize),
    Table(Vec<usize>),
}

impl MapOwned {
    fn as_map(&self) -> RowMap<'_> {
        match self {
            Self::Linear(stride) => RowMap::Linear(*stride),
            Self::Table(table) => RowMap::Table(table),
        }
    }
}

struct MaskLayout {
    inner: MapOwned,
    axis_stride: usize,
    outer: MapOwned,
}

impl MaskLayout {
    fn build(x_shape: &[usize], axis: usize, mask_shape: &[usize]) -> Self {
        let rank = x_shape.len();
        let mask_rank = mask_shape.len();
        let mut aligned_strides = vec![0usize; rank];
        let mut stride = 1usize;
        let shift = rank - mask_rank;
        for d in 0..mask_rank {
            let extent = mask_shape[d];
            aligned_strides[shift + d] = if extent <= 1 { 0 } else { stride };
            stride = stride.saturating_mul(extent);
        }
        let inner = build_group_map(&x_shape[..axis], &aligned_strides[..axis]);
        let axis_stride = aligned_strides[axis];
        let outer = build_group_map(&x_shape[axis + 1..], &aligned_strides[axis + 1..]);
        Self {
            inner,
            axis_stride,
            outer,
        }
    }

    fn as_ref<'a>(&'a self, data: &'a [u8]) -> MaskRef<'a> {
        MaskRef {
            data,
            inner: self.inner.as_map(),
            axis_stride: self.axis_stride,
            outer: self.outer.as_map(),
        }
    }
}

fn build_group_map(extents: &[usize], strides: &[usize]) -> MapOwned {
    if extents
        .iter()
        .zip(strides)
        .all(|(&ext, &st)| ext <= 1 || st == 0)
    {
        return MapOwned::Linear(0);
    }
    let mut prod = 1usize;
    let mut base: Option<usize> = None;
    let mut linear = true;
    for (&ext, &st) in extents.iter().zip(strides) {
        if ext <= 1 {
            continue;
        }
        match base {
            None => {
                if prod == 1 {
                    base = Some(st);
                } else {
                    linear = false;
                    break;
                }
            }
            Some(b) => {
                if st != b.saturating_mul(prod) {
                    linear = false;
                    break;
                }
            }
        }
        prod = prod.saturating_mul(ext);
    }
    if linear {
        return MapOwned::Linear(base.unwrap_or(0));
    }
    let total: usize = extents.iter().product();
    let mut table = Vec::with_capacity(total);
    for mut flat in 0..total {
        let mut offset = 0usize;
        for (&ext, &st) in extents.iter().zip(strides) {
            let coord = flat % ext;
            flat /= ext;
            offset += coord * st;
        }
        table.push(offset);
    }
    MapOwned::Table(table)
}

fn validate_mask_dims(x_dims: &Dims, mask_dims: &Dims) -> Result<(), Error> {
    if mask_dims.len() > x_dims.len() {
        return Err(Error::Shape);
    }
    let shift = x_dims.len() - mask_dims.len();
    for axis in 0..mask_dims.len() {
        let mask = mask_dims[axis];
        let x = x_dims[shift + axis];
        if mask != x && mask != Dim::new(1) {
            return Err(Error::Shape);
        }
    }
    Ok(())
}

impl Op for Softmax {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let (input, mask) = match (self.masked, x) {
            (false, [input]) => (input, None),
            (true, [input, mask]) => (input, Some(mask)),
            _ => return Err(Error::Shape),
        };
        if !matches!(input.dtype, DType::F32 | DType::F64) || self.axis >= input.dims.len() {
            return Err(Error::Unsupported);
        }
        if let Some(mask) = mask {
            if mask.dtype != DType::Bool {
                return Err(Error::Unsupported);
            }
            validate_mask_dims(&input.dims, &mask.dims)?;
        }
        y.push(Meta::new(input.dtype, input.dims.clone()));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        with_host_workspace(&mut e, |exec, work| self.run_host(x, y, exec, work))
    }
}

impl Softmax {
    fn run_host(
        &self,
        x: &[Operand<'_>],
        y: &mut [Target<'_>],
        exec: Exec<'_>,
        work: Option<&mut Workspace<'_>>,
    ) -> Result<(), Error> {
        let (input, mask) = match (self.masked, x) {
            (false, [input]) => (*input, None),
            (true, [input, mask]) => (*input, Some(*mask)),
            _ => return Err(Error::Shape),
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let (view, _) = read_operand(input)?;
        let mask_view = match mask {
            Some(mask) => Some(read_operand(mask)?.0),
            None => None,
        };
        match view.dtype() {
            DType::F32 => run_softmax_typed::<f32>(self, view, mask_view, target, exec, work),
            DType::F64 => run_softmax_typed::<f64>(self, view, mask_view, target, exec, work),
            _ => Err(Error::Unsupported),
        }
    }
}

fn run_softmax_typed<T: RowScalar>(
    op: &Softmax,
    input: View<'_>,
    mask: Option<View<'_>>,
    target: &mut Target<'_>,
    mut exec: Exec<'_>,
    work: Option<&mut Workspace<'_>>,
) -> Result<(), Error> {
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let shape = view.dims().to_vec();
    let rank = shape.len();
    if op.axis >= rank {
        return Err(Error::Shape);
    }
    let len = shape
        .iter()
        .try_fold(1usize, |len, &dim| len.checked_mul(dim))
        .ok_or(Error::Shape)?;
    if len == 0 {
        return write_target::<T>(target, |_, _, _| Ok(()));
    }
    let axis_shape = AxisShape {
        inner: shape[..op.axis].iter().product(),
        axis_len: shape[op.axis],
        outer: shape[op.axis + 1..].iter().product(),
    };

    let mask_guard = match mask {
        Some(mask) => {
            if mask.dtype() != DType::Bool {
                return Err(Error::Unsupported);
            }
            Some(mask.map()?)
        }
        None => None,
    };
    let mask_view = match &mask_guard {
        Some(guard) => Some(guard.host::<bool>()?),
        None => None,
    };
    let x_compact = compact_slice(&view);
    let mask_compact = mask_view.as_ref().and_then(compact_slice);
    let mask_len = mask_view.as_ref().map_or(0, |view| {
        view.dims().iter().product::<usize>()
    });
    let spec = SoftmaxRow { log: op.log };
    let row_scratch_len = softmax_row_scratch_len::<T>(
        spec,
        axis_shape,
        SoftmaxEntry::Forward,
        exec.budget().get(),
    );
    let total_bytes = arena_bytes::<T>(if x_compact.is_none() { len } else { 0 })
        .saturating_add(arena_bytes::<u8>(if mask_compact.is_none() && mask_view.is_some() {
            mask_len
        } else {
            0
        }))
        .saturating_add(arena_bytes::<T>(row_scratch_len));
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
    let mask_layout;
    let mask_data: Option<&[u8]> = match &mask_view {
        Some(view) => {
            let data = match mask_compact {
                Some(bools) => {
                    // SAFETY: `bool` is one byte with values 0 or 1, valid as `u8`.
                    unsafe { std::slice::from_raw_parts(bools.as_ptr().cast::<u8>(), bools.len()) }
                }
                None => {
                    let slots = arena.take::<u8>(mask_len);
                    gather_bool_bytes(view, slots, exec.reborrow())?
                }
            };
            mask_layout = Some(MaskLayout::build(&shape, op.axis, view.dims()));
            Some(data)
        }
        None => {
            mask_layout = None;
            None
        }
    };
    let mask_arg = match (mask_layout.as_ref(), mask_data) {
        (Some(layout), Some(data)) => Some(layout.as_ref(data)),
        _ => None,
    };
    let row_scratch = arena.take::<T>(row_scratch_len);
    write_target::<T>(target, |dest, _, _| {
        if dest.len() != len {
            return Err(Error::Shape);
        }
        softmax_row_forward(
            spec,
            axis_shape,
            x_slice,
            mask_arg,
            dest,
            row_scratch,
            exec,
        )
        .map_err(map_softmax_error)
    })
}
