//! Softmax, log-softmax and their masked variants for the validated route.

use std::mem::MaybeUninit;

use strided_kernel::{Exec, KernelStorageElement};
use strided_nn::row::{
    softmax_row_forward, softmax_row_scratch_len, AxisShape, Map as RowMap, MaskRef, RowFloat,
    SoftmaxEntry, SoftmaxRow,
};
use strided_nn::SoftmaxError;

use crate::host::{
    arena_bytes, contiguous_slice, element_count, gather, gather_bool_bytes, read,
    try_write_contiguous_target, with_host_exec, with_host_workspace, write_contiguous_target,
    write_target, Arena,
};
use tenferro_core::{
    engine::{Execution, Workspace},
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};
use tenferro_cpu::one_route::CpuExt;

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

pub(crate) const ROW_SCRATCH_SOFTMAX: u8 = 0;
pub(crate) const ROW_SCRATCH_NORM: u8 = 1;

/// Lease key for the direct row-kernel scratch buffer of `Softmax` and `Norm`.
/// The mutable buffer is owned by one engine's lease, not the shared plan cache,
/// and grows on `ScratchTooSmall`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RowScratchKey {
    kind: u8,
    flags: u8,
    dtype: u8,
    inner: usize,
    axis_len: usize,
    outer: usize,
}

impl RowScratchKey {
    #[inline]
    pub(crate) fn new<T: RowScalar>(kind: u8, flag: bool, shape: AxisShape) -> Self {
        Self {
            kind,
            flags: u8::from(flag),
            dtype: u8::from(std::mem::size_of::<T>() != 4),
            inner: shape.inner,
            axis_len: shape.axis_len,
            outer: shape.outer,
        }
    }
}

#[inline]
pub(crate) fn grow_row_scratch<T>(
    scratch: &mut Vec<MaybeUninit<T>>,
    need: usize,
) -> Result<(), Error> {
    if scratch.len() < need {
        scratch
            .try_reserve_exact(need - scratch.len())
            .map_err(|_| Error::Tensor(tenferro_core::tensor::TensorError::HostAllocation))?;
        scratch.resize_with(need, MaybeUninit::uninit);
    }
    Ok(())
}

/// Splits `dims` around `axis` into `(AxisShape, total_len)` without allocating.
#[inline]
pub(crate) fn axis_shape_inline(dims: &[usize], axis: usize) -> Result<(AxisShape, usize), Error> {
    if dims.len() == 1 {
        if axis != 0 {
            return Err(Error::Shape);
        }
        let n = dims[0];
        return Ok((
            AxisShape {
                inner: 1,
                axis_len: n,
                outer: 1,
            },
            n,
        ));
    }
    if axis >= dims.len() {
        return Err(Error::Shape);
    }
    if dims.contains(&0) {
        return Ok((
            AxisShape {
                inner: 0,
                axis_len: dims[axis],
                outer: 0,
            },
            0,
        ));
    }
    let mut inner = 1usize;
    for &dim in &dims[..axis] {
        inner = inner.checked_mul(dim).ok_or(Error::Shape)?;
    }
    let axis_len = dims[axis];
    let mut outer = 1usize;
    for &dim in &dims[axis + 1..] {
        outer = outer.checked_mul(dim).ok_or(Error::Shape)?;
    }
    let len = inner
        .checked_mul(axis_len)
        .and_then(|v| v.checked_mul(outer))
        .ok_or(Error::Shape)?;
    Ok((
        AxisShape {
            inner,
            axis_len,
            outer,
        },
        len,
    ))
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
        let shift = rank - mask_rank;
        if rank <= 8 {
            let mut aligned_strides = [0usize; 8];
            let mut stride = 1usize;
            for (d, &extent) in mask_shape.iter().enumerate() {
                aligned_strides[shift + d] = if extent <= 1 { 0 } else { stride };
                stride = stride.saturating_mul(extent);
            }
            let inner = build_group_map(&x_shape[..axis], &aligned_strides[..axis]);
            let axis_stride = aligned_strides[axis];
            let outer = build_group_map(&x_shape[axis + 1..], &aligned_strides[axis + 1..rank]);
            return Self {
                inner,
                axis_stride,
                outer,
            };
        }
        let mut aligned_strides = vec![0usize; rank];
        let mut stride = 1usize;
        for (d, &extent) in mask_shape.iter().enumerate() {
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

fn validate_mask_dims(cx: &mut Shapes, x_dims: &Dims, mask_dims: &Dims) -> Result<(), Error> {
    if mask_dims.len() > x_dims.len() {
        return Err(Error::Shape);
    }
    let shift = x_dims.len() - mask_dims.len();
    for axis in 0..mask_dims.len() {
        let mask = mask_dims[axis];
        let x = x_dims[shift + axis];
        if mask != Dim::new(1) {
            cx.same(mask, x)?;
        }
    }
    Ok(())
}

impl Op for Softmax {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let (input, mask) = match (self.masked, x) {
            (false, [input]) => (input, None),
            (true, [input, mask]) => (input, Some(mask)),
            _ => return Err(Error::Shape),
        };
        if self.axis >= input.dims.len() {
            return Err(Error::Shape);
        }
        if !matches!(input.dtype, DType::F32 | DType::F64) {
            return Err(Error::Unsupported);
        }
        if let Some(mask) = mask {
            if mask.dtype != DType::Bool {
                return Err(Error::Unsupported);
            }
            validate_mask_dims(cx, &input.dims, &mask.dims)?;
        }
        y.push(Meta::new(input.dtype, input.dims.clone()));
        Ok(())
    }

    #[inline]
    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let (input, mask) = match (self.masked, x) {
            (false, [input]) => (*input, None),
            (true, [input, mask]) => (*input, Some(*mask)),
            _ => return Err(Error::Shape),
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let (view, _) = read(input)?;
        if !self.masked
            && view.layout().is_contiguous()
            && target.layout().is_contiguous()
            && view.layout().dims().len() <= 8
        {
            crate::path_counters::record_softmax_direct();
            if e.cpu().is_none_or(|cpu| cpu.threads() == 1) {
                return match view.dtype() {
                    DType::F32 => run_softmax_direct_serial::<f32>(self, view, target, &mut e),
                    DType::F64 => run_softmax_direct_serial::<f64>(self, view, target, &mut e),
                    _ => Err(Error::Unsupported),
                };
            }
            return match view.dtype() {
                DType::F32 => run_softmax_direct_parallel::<f32>(self, view, target, &mut e),
                DType::F64 => run_softmax_direct_parallel::<f64>(self, view, target, &mut e),
                _ => Err(Error::Unsupported),
            };
        }
        let mask_view = match mask {
            Some(mask) => Some(read(mask)?.0),
            None => None,
        };
        crate::path_counters::record_softmax_fallback();
        with_host_workspace(&mut e, |exec, work| match view.dtype() {
            DType::F32 => run_softmax_fallback::<f32>(self, view, mask_view, target, exec, work),
            DType::F64 => run_softmax_fallback::<f64>(self, view, mask_view, target, exec, work),
            _ => Err(Error::Unsupported),
        })
    }
}

#[inline]
fn run_softmax_direct_serial<T: RowScalar>(
    op: &Softmax,
    input: View<'_>,
    target: &mut Target<'_>,
    e: &mut Execution<'_>,
) -> Result<(), Error> {
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let (axis_shape, len) = axis_shape_inline(view.dims(), op.axis)?;
    crate::path_counters::record_softmax();
    if len == 0 {
        return write_contiguous_target::<T>(target, |_| {});
    }
    // INVARIANT: `input.layout().is_contiguous()` guarantees `view.data()` holds
    // all `len` logical elements consecutively in column-major order from `view.offset()`.
    let x_slice = contiguous_slice(&view, len)?;
    let spec = SoftmaxRow { log: op.log };
    let key = RowScratchKey::new::<T>(ROW_SCRATCH_SOFTMAX, op.log, axis_shape);
    let mut scratch = e.lease(key, || Ok(Vec::new()))?;
    execute_softmax_row_serial(spec, axis_shape, x_slice, len, target, &mut scratch)
}

#[inline(never)]
fn run_softmax_direct_parallel<T: RowScalar>(
    op: &Softmax,
    input: View<'_>,
    target: &mut Target<'_>,
    e: &mut Execution<'_>,
) -> Result<(), Error> {
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let (axis_shape, len) = axis_shape_inline(view.dims(), op.axis)?;
    crate::path_counters::record_softmax();
    if len == 0 {
        return write_contiguous_target::<T>(target, |_| {});
    }
    let x_slice = contiguous_slice(&view, len)?;
    let spec = SoftmaxRow { log: op.log };
    let key = RowScratchKey::new::<T>(ROW_SCRATCH_SOFTMAX, op.log, axis_shape);
    let mut scratch = e.lease(key, || Ok(Vec::new()))?;
    with_host_exec(e, |exec| {
        execute_softmax_row_parallel(spec, axis_shape, x_slice, len, target, exec, &mut scratch)
    })
}

#[inline]
fn execute_softmax_row_serial<T: RowScalar>(
    spec: SoftmaxRow,
    axis_shape: AxisShape,
    x_slice: &[T],
    len: usize,
    target: &mut Target<'_>,
    scratch: &mut Vec<MaybeUninit<T>>,
) -> Result<(), Error> {
    try_write_contiguous_target::<T>(target, |dest| {
        if dest.len() != len {
            return Err(Error::Shape);
        }
        softmax_row_forward_retry_serial(spec, axis_shape, x_slice, dest, scratch)
    })
}

#[inline]
fn softmax_row_forward_retry_serial<T: RowScalar>(
    spec: SoftmaxRow,
    axis_shape: AxisShape,
    x_slice: &[T],
    dest: &mut [MaybeUninit<T>],
    scratch: &mut Vec<MaybeUninit<T>>,
) -> Result<(), Error> {
    let mut retried = false;
    loop {
        match softmax_row_forward(
            spec,
            axis_shape,
            x_slice,
            None,
            dest,
            scratch.as_mut_slice(),
            Exec::serial(),
        ) {
            Ok(()) => return Ok(()),
            Err(error @ SoftmaxError::ScratchTooSmall { need, .. }) => {
                let required =
                    softmax_row_scratch_len::<T>(spec, axis_shape, SoftmaxEntry::Forward, 1)
                        .max(need);
                if retried || required <= scratch.len() {
                    return Err(map_softmax_error(error));
                }
                grow_row_scratch(scratch, required)?;
                retried = true;
            }
            Err(error) => return Err(map_softmax_error(error)),
        }
    }
}

#[inline]
fn execute_softmax_row_parallel<T: RowScalar>(
    spec: SoftmaxRow,
    axis_shape: AxisShape,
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
            match softmax_row_forward(
                spec,
                axis_shape,
                x_slice,
                None,
                dest,
                scratch.as_mut_slice(),
                exec.reborrow(),
            ) {
                Ok(()) => return Ok(()),
                Err(error @ SoftmaxError::ScratchTooSmall { need, .. }) => {
                    let required = softmax_row_scratch_len::<T>(
                        spec,
                        axis_shape,
                        SoftmaxEntry::Forward,
                        exec.budget().get(),
                    )
                    .max(need);
                    if retried || required <= scratch.len() {
                        return Err(map_softmax_error(error));
                    }
                    grow_row_scratch(scratch, required)?;
                    retried = true;
                }
                Err(error) => return Err(map_softmax_error(error)),
            }
        }
    })
}

#[inline(never)]
fn run_softmax_fallback<T: RowScalar>(
    op: &Softmax,
    input: View<'_>,
    mask: Option<View<'_>>,
    target: &mut Target<'_>,
    mut exec: Exec<'_>,
    work: Option<&mut Workspace<'_>>,
) -> Result<(), Error> {
    let input_guard = input.map()?;
    let view = input_guard.host::<T>()?;
    let shape = view.dims();
    let (axis_shape, len) = axis_shape_inline(shape, op.axis)?;
    crate::path_counters::record_softmax();
    if len == 0 {
        return write_target::<T>(target, |_, _, _| Ok(()));
    }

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
    let mask_len = mask_view
        .as_ref()
        .map_or(0, |mv| element_count(mv.dims()).unwrap_or(0));
    let x_compact = if input.layout().is_contiguous() {
        Some(contiguous_slice(&view, len)?)
    } else {
        None
    };
    let mask_compact = match (mask, &mask_view) {
        (Some(mask_in), Some(mv)) if mask_in.layout().is_contiguous() => {
            Some(contiguous_slice(mv, mask_len)?)
        }
        _ => None,
    };
    let spec = SoftmaxRow { log: op.log };
    let row_scratch_len =
        softmax_row_scratch_len::<T>(spec, axis_shape, SoftmaxEntry::Forward, exec.budget().get());
    let total_bytes = arena_bytes::<T>(if x_compact.is_none() { len } else { 0 })
        .saturating_add(arena_bytes::<u8>(
            if mask_compact.is_none() && mask_view.is_some() {
                mask_len
            } else {
                0
            },
        ))
        .saturating_add(arena_bytes::<T>(row_scratch_len));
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
    let mask_layout;
    let mask_data: Option<&[u8]> = match &mask_view {
        Some(mv) => {
            let data = match mask_compact {
                Some(bools) => {
                    // SAFETY: `bool` is one byte with values 0 or 1, valid as `u8`.
                    unsafe { std::slice::from_raw_parts(bools.as_ptr().cast::<u8>(), bools.len()) }
                }
                None => {
                    let slots = arena.take::<u8>(mask_len);
                    gather_bool_bytes(mv, slots, exec.reborrow())?
                }
            };
            mask_layout = Some(MaskLayout::build(shape, op.axis, mv.dims()));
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
        softmax_row_forward(spec, axis_shape, x_slice, mask_arg, dest, row_scratch, exec)
            .map_err(map_softmax_error)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_row_retries_after_scratch_too_small() {
        let values = [1.0_f64, -0.5, 2.0, 0.25, 0.5, 1.5, -1.0, 3.0];
        let shape = AxisShape {
            inner: 2,
            axis_len: 4,
            outer: 1,
        };
        let spec = SoftmaxRow { log: false };
        let required = softmax_row_scratch_len::<f64>(spec, shape, SoftmaxEntry::Forward, 1);
        assert!(required > 0);

        // An empty buffer fails, so the retry helper below must grow and retry.
        let mut raw = [MaybeUninit::<f64>::uninit(); 8];
        let mut empty = Vec::new();
        let error = softmax_row_forward(
            spec,
            shape,
            &values,
            None,
            &mut raw,
            &mut empty,
            Exec::serial(),
        )
        .unwrap_err();
        assert!(matches!(error, SoftmaxError::ScratchTooSmall { .. }));

        let mut got = [MaybeUninit::<f64>::uninit(); 8];
        let mut scratch = Vec::new();
        softmax_row_forward_retry_serial(spec, shape, &values, &mut got, &mut scratch).unwrap();
        assert!(scratch.len() >= required);
        let mut want = [MaybeUninit::<f64>::uninit(); 8];
        let mut reference = vec![MaybeUninit::<f64>::uninit(); required];
        softmax_row_forward(
            spec,
            shape,
            &values,
            None,
            &mut want,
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
