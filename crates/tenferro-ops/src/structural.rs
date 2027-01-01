//! Structural and shape operations.

use std::hash::{Hash, Hasher};
use std::mem::MaybeUninit;
use std::sync::Arc;

use strided_kernel::{
    copy_into_uninit, embed_diagonal_view_into_uninit, triangular_mask_view_into_uninit,
    ErasedConcatenatePlan, ErasedPadPlan, ErasedRawStridedPtr, ErasedRawStridedRef,
    ErasedRawStridedUninitMut, ErasedReversePlan, ErasedSlicePlan, Exec, KernelDType,
    KernelStorageElement, RawStridedRef, StridedView, StridedViewMut,
};

use crate::host::{
    checked_product, col_major_strides_inline, copy_flat_into_target, copy_view_into_target,
    erased_ref, map_strided, normalize_axis, normalize_insert_axis, normalize_permutation, prepare,
    read, try_write_contiguous_target, with_host_exec, write_target,
};
use tenferro_core::{
    engine::Execution,
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};
use tenferro_cpu::one_route::CpuExt;

fn builtin(dtype: DType) -> bool {
    !matches!(dtype, DType::External(_))
}

fn unary(x: &[Meta]) -> Result<&Meta, Error> {
    let [x] = x else {
        return Err(Error::Shape);
    };
    if !builtin(x.dtype) {
        return Err(Error::Unsupported);
    }
    Ok(x)
}

fn output_dims(values: &[Dim]) -> Dims {
    Dims::from(values)
}
#[inline(always)]
fn plain_product(dims: &[usize]) -> usize {
    let mut count = 1usize;
    for &dim in dims {
        count = count.wrapping_mul(dim);
    }
    count
}

/// Reinterprets the logical element order under a new shape.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Reshape;
///
/// let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// let y = apply(&Reshape { shape: vec![3, 2] }, &mut serial(), [&x])?;
/// assert_eq!(y.layout().dims(), &[3, 2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reshape {
    /// New extents.
    pub shape: Vec<usize>,
}

impl Reshape {
    /// A reshape to `shape`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Reshape;
    /// assert_eq!(Reshape::new([2, 2]).shape, vec![2, 2]);
    /// ```
    pub fn new(shape: impl Into<Vec<usize>>) -> Self {
        Self {
            shape: shape.into(),
        }
    }
}

impl Op for Reshape {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let count = checked_product(&self.shape)?;
        let input = cx.product(&x.dims)?;
        cx.same(input, Dim::new(count))?;
        y.push(Meta::new(x.dtype, Dims::new(&self.shape)));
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
        if !conj && view.layout().is_contiguous() && target.layout().is_contiguous() {
            // INVARIANT: the compact layout bounds the input count to `isize`,
            // and `infer` checked the target shape product for overflow.
            let count = plain_product(view.layout().dims());
            if count != plain_product(&self.shape) {
                return Err(Error::Shape);
            }
            crate::path_counters::record_reshape_direct();
            if e.cpu().is_none_or(|cpu| cpu.threads() == 1) {
                return dispatch_view!(view, run_reshape_contiguous, count, target, None);
            }
            return run_reshape_contiguous_parallel(&mut e, view, count, target);
        }
        run_reshape_fallback(&mut e, *operand, &self.shape, target)
    }
}

#[inline(never)]
fn run_reshape_contiguous_parallel(
    e: &mut Execution<'_>,
    view: View<'_>,
    count: usize,
    target: &mut Target<'_>,
) -> Result<(), Error> {
    with_host_exec(e, |mut exec| {
        dispatch_view!(view, run_reshape_contiguous, count, target, Some(&mut exec))
    })
}

#[inline(never)]
fn run_reshape_fallback(
    e: &mut Execution<'_>,
    operand: tenferro_core::op::Operand<'_>,
    shape: &[usize],
    target: &mut Target<'_>,
) -> Result<(), Error> {
    let prepared = prepare(e, operand)?;
    let view = prepared.view();
    // INVARIANT: the compact layout bounds the input count to `isize`, and
    // `infer` checked the target shape product for overflow.
    let count = plain_product(view.layout().dims());
    if count != plain_product(shape) {
        return Err(Error::Shape);
    }
    crate::path_counters::record_reshape_strided();
    with_host_exec(e, |exec| dispatch_view!(view, run_reshape, target, exec))
}

#[inline(never)]
fn run_reshape_contiguous<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    count: usize,
    y: &mut Target<'_>,
    exec: Option<&mut Exec<'_>>,
) -> Result<(), Error> {
    let offset = if count == 0 { 0 } else { raw.offset() };
    try_write_contiguous_target::<T>(y, |dest| {
        if dest.len() != count {
            return Err(Error::Shape);
        }
        let src = StridedView::<T>::new(raw.data(), &[count], &[1], offset).map_err(map_strided)?;
        let mut dst =
            StridedViewMut::<MaybeUninit<T>>::new(dest, &[count], &[1], 0).map_err(map_strided)?;
        let exec = match exec {
            Some(exec) => exec.reborrow(),
            None => Exec::serial(),
        };
        copy_into_uninit(&mut dst, &src, exec).map_err(map_strided)
    })
}

fn run_reshape<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    copy_flat_into_target(raw.data(), raw.dims(), raw.strides(), raw.offset(), y, exec)
}

/// Permutes axes according to `perm`.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Transpose;
///
/// let x = Tensor::new([2, 3], &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])?;
/// let y = apply(&Transpose { perm: vec![1, 0] }, &mut serial(), [&x])?;
/// assert_eq!(y.layout().dims(), &[3, 2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transpose {
    /// Axis permutation; result axis `i` is input axis `perm[i]`. Negative
    /// axes count from the end.
    pub perm: Vec<isize>,
}

impl Transpose {
    /// A transpose with a signed permutation.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Transpose;
    /// assert_eq!(Transpose::new([1, 0]).perm, vec![1, 0]);
    /// ```
    pub fn new(perm: impl Into<Vec<isize>>) -> Self {
        Self { perm: perm.into() }
    }
}

impl Op for Transpose {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let perm = normalize_permutation(&self.perm, x.dims.len())?;
        let dims: Vec<Dim> = perm.iter().map(|&axis| x.dims[axis]).collect();
        y.push(Meta::new(x.dtype, output_dims(&dims)));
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
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        let perm = normalize_permutation(&self.perm, view.layout().dims().len())?;
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_transpose, &perm, target, exec)
        })
    }
}

fn run_transpose<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    perm: &[usize],
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let dims: Vec<usize> = perm.iter().map(|&axis| raw.dims()[axis]).collect();
    let strides: Vec<isize> = perm.iter().map(|&axis| raw.strides()[axis]).collect();
    copy_view_into_target(raw.data(), &dims, &strides, raw.offset(), y, exec, false)
}

/// Repeats elements along new or unit axes.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::BroadcastInDim;
///
/// let x = Tensor::new([3], &[1.0_f64, 2.0, 3.0])?;
/// let op = BroadcastInDim { shape: vec![3, 2], dims: vec![0] };
/// let y = apply(&op, &mut serial(), [&x])?;
/// assert_eq!(y.layout().dims(), &[3, 2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BroadcastInDim {
    /// Output extents.
    pub shape: Vec<usize>,
    /// Output axis of each input axis.
    pub dims: Vec<usize>,
}

impl BroadcastInDim {
    /// A broadcast to `shape` mapping input axes to `dims`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::BroadcastInDim;
    /// assert_eq!(BroadcastInDim::new([3, 2], [0]).dims, vec![0]);
    /// ```
    pub fn new(shape: impl Into<Vec<usize>>, dims: impl Into<Vec<usize>>) -> Self {
        Self {
            shape: shape.into(),
            dims: dims.into(),
        }
    }
}

impl Op for BroadcastInDim {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        if self.dims.len() != x.dims.len() {
            return Err(Error::Shape);
        }
        let mut seen = vec![false; self.shape.len()];
        for (src_axis, &dst_axis) in self.dims.iter().enumerate() {
            if dst_axis >= self.shape.len() || std::mem::replace(&mut seen[dst_axis], true) {
                return Err(Error::Shape);
            }
            let source = x.dims[src_axis];
            let target = self.shape[dst_axis];
            if let Some(extent) = source.concrete() {
                if extent != target && extent != 1 {
                    return Err(Error::Shape);
                }
            } else if target == 1 {
                cx.same(source, Dim::new(1))?;
            }
        }
        y.push(Meta::new(x.dtype, Dims::new(&self.shape)));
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
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_broadcast, &self.shape, &self.dims, target, exec)
        })
    }
}

fn run_broadcast<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    shape: &[usize],
    dims: &[usize],
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if dims.len() != raw.dims().len() {
        return Err(Error::Shape);
    }
    let mut strides = vec![0isize; shape.len()];
    let mut seen = vec![false; shape.len()];
    for (src_axis, &dst_axis) in dims.iter().enumerate() {
        if dst_axis >= shape.len() || std::mem::replace(&mut seen[dst_axis], true) {
            return Err(Error::Shape);
        }
        let source_dim = raw.dims()[src_axis];
        let target_dim = shape[dst_axis];
        if source_dim == target_dim {
            strides[dst_axis] = raw.strides()[src_axis];
        } else if source_dim == 1 {
            strides[dst_axis] = 0;
        } else {
            return Err(Error::Shape);
        }
    }
    copy_view_into_target(raw.data(), shape, &strides, raw.offset(), y, exec, true)
}

/// Inserts unit axes at the signed positions `axes` of the result.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::ExpandDims;
///
/// let x = Tensor::new([2, 3], &[0.0_f64; 6])?;
/// let y = apply(&ExpandDims { axes: vec![0, -1] }, &mut serial(), [&x])?;
/// assert_eq!(y.layout().dims(), &[1, 2, 3, 1]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpandDims {
    /// Signed positions in the result.
    pub axes: Vec<isize>,
}

impl ExpandDims {
    /// An `expand_dims` with signed axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::ExpandDims;
    /// assert_eq!(ExpandDims::new([0]).axes, vec![0]);
    /// ```
    pub fn new(axes: impl Into<Vec<isize>>) -> Self {
        Self { axes: axes.into() }
    }
}

fn expand_dims_shape(input: &[usize], axes: &[isize]) -> Result<Vec<usize>, Error> {
    let out_rank = input.len() + axes.len();
    let mut new = Vec::with_capacity(axes.len());
    for &axis in axes {
        let axis = normalize_axis(axis, out_rank)?;
        if new.contains(&axis) {
            return Err(Error::Shape);
        }
        new.push(axis);
    }
    let mut old = input.iter().copied();
    Ok((0..out_rank)
        .map(|axis| {
            if new.contains(&axis) {
                1
            } else {
                old.next().unwrap_or(1)
            }
        })
        .collect())
}

impl Op for ExpandDims {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let out_rank = x.dims.len() + self.axes.len();
        let mut new = Vec::with_capacity(self.axes.len());
        for &axis in &self.axes {
            let axis = normalize_axis(axis, out_rank)?;
            if new.contains(&axis) {
                return Err(Error::Shape);
            }
            new.push(axis);
        }
        let mut old = x.dims.iter().copied();
        let dims: Vec<Dim> = (0..out_rank)
            .map(|axis| {
                if new.contains(&axis) {
                    Dim::new(1)
                } else {
                    old.next().unwrap_or(Dim::new(1))
                }
            })
            .collect();
        y.push(Meta::new(x.dtype, output_dims(&dims)));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_dim_edit(self, call, &self.axes, true)
    }
}

fn run_dim_edit<O: Op>(op: &O, call: Call<'_>, axes: &[isize], expand: bool) -> Result<(), Error> {
    let (mut e, x, y) = call.open(op)?;
    let [operand] = x else {
        return Err(Error::Shape);
    };
    let [target] = y else {
        return Err(Error::Shape);
    };
    let prepared = prepare(&mut e, *operand)?;
    let view = prepared.view();
    let shape = if expand {
        expand_dims_shape(view.layout().dims(), axes)?
    } else {
        squeeze_shape(view.layout().dims(), axes)?
    };
    with_host_exec(&mut e, |exec| {
        dispatch_view!(view, run_flat_copy, &shape, target, exec)
    })
}

/// Removes listed unit axes.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Squeeze;
///
/// let x = Tensor::new([1, 2, 1], &[1.0_f64, 2.0])?;
/// let y = apply(&Squeeze { axes: vec![0, -1] }, &mut serial(), [&x])?;
/// assert_eq!(y.layout().dims(), &[2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Squeeze {
    /// Signed axes to remove; each must have extent one.
    pub axes: Vec<isize>,
}

impl Squeeze {
    /// A `squeeze` of the listed axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Squeeze;
    /// assert_eq!(Squeeze::new([0]).axes, vec![0]);
    /// ```
    pub fn new(axes: impl Into<Vec<isize>>) -> Self {
        Self { axes: axes.into() }
    }
}

fn squeeze_shape(input: &[usize], axes: &[isize]) -> Result<Vec<usize>, Error> {
    let mut removed = Vec::with_capacity(axes.len());
    for &axis in axes {
        let axis = normalize_axis(axis, input.len())?;
        if removed.contains(&axis) {
            return Err(Error::Shape);
        }
        if input[axis] != 1 {
            return Err(Error::Shape);
        }
        removed.push(axis);
    }
    Ok((0..input.len())
        .filter(|axis| !removed.contains(axis))
        .map(|axis| input[axis])
        .collect())
}

impl Op for Squeeze {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let mut removed = Vec::with_capacity(self.axes.len());
        for &axis in &self.axes {
            let axis = normalize_axis(axis, x.dims.len())?;
            if removed.contains(&axis) {
                return Err(Error::Shape);
            }
            if x.dims[axis].concrete() != Some(1) {
                return Err(Error::Shape);
            }
            removed.push(axis);
        }
        let dims: Vec<Dim> = (0..x.dims.len())
            .filter(|axis| !removed.contains(axis))
            .map(|axis| x.dims[axis])
            .collect();
        y.push(Meta::new(x.dtype, output_dims(&dims)));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_dim_edit(self, call, &self.axes, false)
    }
}

fn run_flat_copy<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    _shape: &[usize],
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    copy_flat_into_target(raw.data(), raw.dims(), raw.strides(), raw.offset(), y, exec)
}

/// Moves axes from `source` to `destination`, keeping the other axes in order.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::MoveAxis;
///
/// let x = Tensor::new([1, 2, 3], &[0.0_f64; 6])?;
/// let op = MoveAxis { source: vec![0], destination: vec![-1] };
/// let y = apply(&op, &mut serial(), [&x])?;
/// assert_eq!(y.layout().dims(), &[2, 3, 1]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoveAxis {
    /// Signed source axes.
    pub source: Vec<isize>,
    /// Signed destination positions.
    pub destination: Vec<isize>,
}

impl MoveAxis {
    /// A `moveaxis` with signed source and destination lists.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::MoveAxis;
    /// assert_eq!(MoveAxis::new([0], [-1]).destination, vec![-1]);
    /// ```
    pub fn new(source: impl Into<Vec<isize>>, destination: impl Into<Vec<isize>>) -> Self {
        Self {
            source: source.into(),
            destination: destination.into(),
        }
    }
}

fn moveaxis_perm(
    rank: usize,
    source: &[isize],
    destination: &[isize],
) -> Result<Vec<usize>, Error> {
    let normalize = |axes: &[isize]| -> Result<Vec<usize>, Error> {
        let mut out = Vec::with_capacity(axes.len());
        for &axis in axes {
            let axis = normalize_axis(axis, rank)?;
            if out.contains(&axis) {
                return Err(Error::Shape);
            }
            out.push(axis);
        }
        Ok(out)
    };
    let source = normalize(source)?;
    let destination = normalize(destination)?;
    if source.len() != destination.len() {
        return Err(Error::Shape);
    }
    let mut order: Vec<usize> = (0..rank).filter(|axis| !source.contains(axis)).collect();
    let mut moves: Vec<(usize, usize)> = destination.into_iter().zip(source).collect();
    moves.sort_unstable();
    for (to, from) in moves {
        order.insert(to, from);
    }
    Ok(order)
}

impl Op for MoveAxis {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let perm = moveaxis_perm(x.dims.len(), &self.source, &self.destination)?;
        let dims: Vec<Dim> = perm.iter().map(|&axis| x.dims[axis]).collect();
        y.push(Meta::new(x.dtype, output_dims(&dims)));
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
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        let perm = moveaxis_perm(view.layout().dims().len(), &self.source, &self.destination)?;
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_transpose, &perm, target, exec)
        })
    }
}

/// Static strided slice along every axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Slice;
///
/// let x = Tensor::new([4], &[1.0_f64, 2.0, 3.0, 4.0])?;
/// let op = Slice { starts: vec![1], limits: vec![4], strides: vec![2] };
/// let y = apply(&op, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[2.0, 4.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slice {
    /// Inclusive starts.
    pub starts: Vec<usize>,
    /// Exclusive limits.
    pub limits: Vec<usize>,
    /// Positive strides.
    pub strides: Vec<usize>,
}

impl Slice {
    /// A slice with one start, limit and stride per axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Slice;
    /// assert_eq!(Slice::new([0], [2], [1]).limits, vec![2]);
    /// ```
    pub fn new(
        starts: impl Into<Vec<usize>>,
        limits: impl Into<Vec<usize>>,
        strides: impl Into<Vec<usize>>,
    ) -> Self {
        Self {
            starts: starts.into(),
            limits: limits.into(),
            strides: strides.into(),
        }
    }
}

/// Compact `Copy` plan key for contiguous `Slice` calls up to rank 8.
#[derive(Clone, Copy)]
struct SliceKey {
    /// Packed `(dtype_bits << 8) | rank`.
    meta: u16,
    src_dims: [usize; 8],
    starts: [usize; 8],
    limits: [usize; 8],
    strides: [usize; 8],
}

impl SliceKey {
    #[inline]
    fn rank(self) -> usize {
        (self.meta & 0xFF) as usize
    }

    #[inline]
    fn kernel_dtype(self) -> KernelDType {
        match (self.meta >> 8) & 0xF {
            0 => KernelDType::F32,
            1 => KernelDType::F64,
            2 => KernelDType::I32,
            3 => KernelDType::I64,
            4 => KernelDType::Bool,
            5 => KernelDType::C32,
            _ => KernelDType::C64,
        }
    }
}

impl PartialEq for SliceKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.meta != other.meta {
            return false;
        }
        let rank = self.rank();
        let mut i = 0;
        while i < rank {
            if self.src_dims[i] != other.src_dims[i]
                || self.starts[i] != other.starts[i]
                || self.limits[i] != other.limits[i]
                || self.strides[i] != other.strides[i]
            {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl Eq for SliceKey {}

impl Hash for SliceKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.meta.hash(state);
        let rank = self.rank();
        self.src_dims[..rank].hash(state);
        self.starts[..rank].hash(state);
        self.limits[..rank].hash(state);
        self.strides[..rank].hash(state);
    }
}

/// Compact `Copy` plan key for rank-1 contiguous `Slice` calls (the common rank).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SliceKey1 {
    /// Packed dtype bits (rank is one).
    meta: u16,
    dim: usize,
    start: usize,
    limit: usize,
    stride: usize,
}

impl SliceKey1 {
    #[inline]
    fn kernel_dtype(self) -> KernelDType {
        match self.meta & 0xF {
            0 => KernelDType::F32,
            1 => KernelDType::F64,
            2 => KernelDType::I32,
            3 => KernelDType::I64,
            4 => KernelDType::Bool,
            5 => KernelDType::C32,
            _ => KernelDType::C64,
        }
    }
}

#[inline]
fn slice_dtype_bits(dtype: DType) -> Option<u16> {
    Some(match dtype {
        DType::F32 => 0,
        DType::F64 => 1,
        DType::I32 => 2,
        DType::I64 => 3,
        DType::Bool => 4,
        DType::C32 => 5,
        DType::C64 => 6,
        _ => return None,
    })
}

#[cold]
#[inline(never)]
fn make_compact_slice_plan(key: SliceKey) -> Result<Arc<ErasedSlicePlan>, Error> {
    let rank = key.rank();
    let src_dims = &key.src_dims[..rank];
    let starts = &key.starts[..rank];
    let limits = &key.limits[..rank];
    let strides = &key.strides[..rank];
    let mut out_dims = [0usize; 8];
    for axis in 0..rank {
        out_dims[axis] = (limits[axis] - starts[axis]).div_ceil(strides[axis]);
    }
    let mut src_strides = [0isize; 8];
    col_major_strides_inline(src_dims, &mut src_strides);
    let mut dst_strides = [0isize; 8];
    col_major_strides_inline(&out_dims[..rank], &mut dst_strides);
    let plan = ErasedSlicePlan::compile(
        key.kernel_dtype(),
        src_dims,
        &src_strides[..rank],
        &out_dims[..rank],
        &dst_strides[..rank],
        starts,
        limits,
        strides,
    )
    .map_err(map_strided)?;
    Ok(Arc::new(plan))
}

#[cold]
#[inline(never)]
fn make_compact_slice_plan1(key: SliceKey1) -> Result<Arc<ErasedSlicePlan>, Error> {
    let out_dim = (key.limit - key.start).div_ceil(key.stride);
    let src_dims = [key.dim];
    let src_strides = [1isize];
    let out_dims = [out_dim];
    let dst_strides = [1isize];
    let starts = [key.start];
    let limits = [key.limit];
    let strides = [key.stride];
    let plan = ErasedSlicePlan::compile(
        key.kernel_dtype(),
        &src_dims,
        &src_strides,
        &out_dims,
        &dst_strides,
        &starts,
        &limits,
        &strides,
    )
    .map_err(map_strided)?;
    Ok(Arc::new(plan))
}

fn slice_output_dims(input: &[Dim], config: &Slice) -> Result<Vec<Dim>, Error> {
    let rank = input.len();
    if config.starts.len() != rank || config.limits.len() != rank || config.strides.len() != rank {
        return Err(Error::Shape);
    }
    let mut out = Vec::with_capacity(rank);
    for (axis, &dim) in input.iter().enumerate() {
        let start = config.starts[axis];
        let limit = config.limits[axis];
        let stride = config.strides[axis];
        if start > limit || stride == 0 {
            return Err(Error::Shape);
        }
        if dim.concrete().is_some_and(|extent| limit > extent) {
            return Err(Error::Shape);
        }
        out.push(Dim::new((limit - start).div_ceil(stride)));
    }
    Ok(out)
}

impl Op for Slice {
    #[inline]
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let rank = x.dims.len();
        if self.starts.len() != rank || self.limits.len() != rank || self.strides.len() != rank {
            return Err(Error::Shape);
        }
        if rank <= 8 {
            let mut out = [Dim::new(0); 8];
            for (axis, &dim) in x.dims.iter().enumerate() {
                let start = self.starts[axis];
                let limit = self.limits[axis];
                let stride = self.strides[axis];
                if start > limit || stride == 0 {
                    return Err(Error::Shape);
                }
                if dim.concrete().is_some_and(|extent| limit > extent) {
                    return Err(Error::Shape);
                }
                out[axis] = Dim::new((limit - start).div_ceil(stride));
            }
            for (axis, dim) in x.dims.iter().enumerate() {
                if dim.concrete().is_none() {
                    cx.at_least(*dim, Dim::new(self.limits[axis]))?;
                }
            }
            y.push(Meta::new(x.dtype, Dims::from(&out[..rank])));
            return Ok(());
        }
        let dims = slice_output_dims(&x.dims, self)?;
        for (axis, dim) in x.dims.iter().enumerate() {
            if dim.concrete().is_none() {
                cx.at_least(*dim, Dim::new(self.limits[axis]))?;
            }
        }
        y.push(Meta::new(x.dtype, output_dims(&dims)));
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
        let in_dims = view.layout().dims();
        let rank = in_dims.len();
        // `infer` already checked the three config lengths, `start <= limit`,
        // `limit <= input extent` and `stride != 0`; the run path checks the
        // one remaining shape condition: that the output matches the target.
        if !conj && view.layout().is_contiguous() && target.layout().is_contiguous() && rank <= 8 {
            if let Some(dtype_bits) = slice_dtype_bits(view.dtype()) {
                if rank == 1 {
                    let start = self.starts[0];
                    let limit = self.limits[0];
                    let stride = self.strides[0];
                    let out_dim = (limit - start).div_ceil(stride);
                    if target.layout().dims() != [out_dim] {
                        return Err(Error::Shape);
                    }
                    let key = SliceKey1 {
                        meta: dtype_bits,
                        dim: in_dims[0],
                        start,
                        limit,
                        stride,
                    };
                    crate::path_counters::record_slice_cached_plan();
                    return run_cached_slice1(&mut e, key, view, out_dim, target);
                }
                let mut out_dims = [0usize; 8];
                for (axis, slot) in out_dims.iter_mut().enumerate().take(rank) {
                    *slot = (self.limits[axis] - self.starts[axis]).div_ceil(self.strides[axis]);
                }
                if &out_dims[..rank] != target.layout().dims() {
                    return Err(Error::Shape);
                }
                let mut key = SliceKey {
                    meta: (dtype_bits << 8) | (rank as u16),
                    src_dims: [0; 8],
                    starts: [0; 8],
                    limits: [0; 8],
                    strides: [0; 8],
                };
                key.src_dims[..rank].copy_from_slice(in_dims);
                key.starts[..rank].copy_from_slice(&self.starts);
                key.limits[..rank].copy_from_slice(&self.limits);
                key.strides[..rank].copy_from_slice(&self.strides);
                crate::path_counters::record_slice_cached_plan();
                return run_cached_slice(&mut e, key, view, &out_dims[..rank], target);
            }
        }
        run_slice_fallback(&mut e, *operand, self, target)
    }
}

#[inline(never)]
fn run_slice_fallback(
    e: &mut Execution<'_>,
    operand: tenferro_core::op::Operand<'_>,
    op: &Slice,
    target: &mut Target<'_>,
) -> Result<(), Error> {
    let prepared = prepare(e, operand)?;
    let view = prepared.view();
    crate::path_counters::record_slice_fallback();
    with_host_exec(e, |exec| {
        dispatch_view!(
            view,
            run_slice,
            &op.starts,
            &op.limits,
            &op.strides,
            target,
            exec
        )
    })
}

#[inline]
fn run_cached_slice(
    e: &mut Execution<'_>,
    key: SliceKey,
    view: View<'_>,
    out_dims: &[usize],
    target: &mut Target<'_>,
) -> Result<(), Error> {
    if e.cpu().is_none_or(|cpu| cpu.threads() == 1) {
        let (plan, _) = e.plan_with_workspace(key, || make_compact_slice_plan(key))?;
        return dispatch_view!(view, execute_cached_slice, &plan, out_dims, target, None);
    }
    run_cached_slice_parallel(e, key, view, out_dims, target)
}

#[inline(never)]
fn run_cached_slice_parallel(
    e: &mut Execution<'_>,
    key: SliceKey,
    view: View<'_>,
    out_dims: &[usize],
    target: &mut Target<'_>,
) -> Result<(), Error> {
    let plan = e.plan(key, || make_compact_slice_plan(key))?;
    with_host_exec(e, |mut exec| {
        dispatch_view!(
            view,
            execute_cached_slice,
            &plan,
            out_dims,
            target,
            Some(&mut exec)
        )
    })
}

#[inline]
fn execute_slice_into_uninit<T: KernelStorageElement + Element>(
    plan: &ErasedSlicePlan,
    operand_ptr: &ErasedRawStridedPtr<'_>,
    dest: &mut [MaybeUninit<T>],
    dims: &[usize],
    target_strides: &[isize],
    exec: Option<&mut Exec<'_>>,
) -> Result<(), Error> {
    let mut dst = ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, target_strides, 0)
        .map_err(map_strided)?;
    let exec = match exec {
        Some(exec) => exec.reborrow(),
        None => Exec::serial(),
    };
    plan.execute_uninit(&mut dst, operand_ptr, exec)
        .map_err(map_strided)
}

#[inline]
fn run_cached_slice1(
    e: &mut Execution<'_>,
    key: SliceKey1,
    view: View<'_>,
    out_dim: usize,
    target: &mut Target<'_>,
) -> Result<(), Error> {
    if e.cpu().is_none_or(|cpu| cpu.threads() == 1) {
        let (plan, _) = e.plan_with_workspace(key, || make_compact_slice_plan1(key))?;
        return dispatch_view!(view, execute_cached_slice1, &plan, out_dim, target, None);
    }
    run_cached_slice1_parallel(e, key, view, out_dim, target)
}

#[inline(never)]
fn run_cached_slice1_parallel(
    e: &mut Execution<'_>,
    key: SliceKey1,
    view: View<'_>,
    out_dim: usize,
    target: &mut Target<'_>,
) -> Result<(), Error> {
    let plan = e.plan(key, || make_compact_slice_plan1(key))?;
    with_host_exec(e, |mut exec| {
        dispatch_view!(
            view,
            execute_cached_slice1,
            &plan,
            out_dim,
            target,
            Some(&mut exec)
        )
    })
}

#[inline(never)]
fn execute_cached_slice1<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    plan: &ErasedSlicePlan,
    out_dim: usize,
    y: &mut Target<'_>,
    exec: Option<&mut Exec<'_>>,
) -> Result<(), Error> {
    let src_dims = raw.dims();
    let operand =
        ErasedRawStridedRef::from_slice::<T>(raw.data(), src_dims, &[1isize], raw.offset())
            .map_err(map_strided)?;
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
    try_write_contiguous_target::<T>(y, |dest| {
        execute_slice_into_uninit::<T>(plan, &operand_ptr, dest, &[out_dim], &[1isize], exec)
    })
}

#[inline(never)]
fn execute_cached_slice<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    plan: &ErasedSlicePlan,
    out_dims: &[usize],
    y: &mut Target<'_>,
    exec: Option<&mut Exec<'_>>,
) -> Result<(), Error> {
    let src_dims = raw.dims();
    let rank = src_dims.len();
    let mut src_strides = [0isize; 8];
    col_major_strides_inline(src_dims, &mut src_strides);
    let mut dst_strides = [0isize; 8];
    col_major_strides_inline(out_dims, &mut dst_strides);
    // INVARIANT: `view.layout().is_contiguous()` guarantees `raw.data()` holds
    // all logical elements consecutively in column-major order from `raw.offset()`.
    let operand = ErasedRawStridedRef::from_slice::<T>(
        raw.data(),
        src_dims,
        &src_strides[..rank],
        raw.offset(),
    )
    .map_err(map_strided)?;
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
    try_write_contiguous_target::<T>(y, |dest| {
        execute_slice_into_uninit::<T>(
            plan,
            &operand_ptr,
            dest,
            out_dims,
            &dst_strides[..rank],
            exec,
        )
    })
}

fn run_slice<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    starts: &[usize],
    limits: &[usize],
    strides: &[usize],
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let rank = raw.dims().len();
    if starts.len() != rank || limits.len() != rank || strides.len() != rank {
        return Err(Error::Shape);
    }
    if rank <= 8 {
        let mut out_dims = [0usize; 8];
        for axis in 0..rank {
            let start = starts[axis];
            let limit = limits[axis];
            let stride = strides[axis];
            if start > limit || limit > raw.dims()[axis] || stride == 0 {
                return Err(Error::Shape);
            }
            out_dims[axis] = (limit - start).div_ceil(stride);
        }
        if &out_dims[..rank] != y.layout().dims() {
            return Err(Error::Shape);
        }
    } else {
        let out_dims: Vec<usize> = (0..rank)
            .map(|axis| {
                let start = starts[axis];
                let limit = limits[axis];
                let stride = strides[axis];
                if start > limit || limit > raw.dims()[axis] || stride == 0 {
                    return Err(Error::Shape);
                }
                Ok((limit - start).div_ceil(stride))
            })
            .collect::<Result<_, _>>()?;
        if out_dims != y.layout().dims() {
            return Err(Error::Shape);
        }
    }
    let plan = ErasedSlicePlan::compile(
        <T as KernelStorageElement>::DTYPE,
        raw.dims(),
        raw.strides(),
        y.layout().dims(),
        y.layout().strides(),
        starts,
        limits,
        strides,
    )
    .map_err(map_strided)?;
    let operand = erased_ref(&raw)?;
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
    let mut exec = exec;
    write_target::<T>(y, |dest, dims, target_strides| {
        execute_slice_into_uninit::<T>(
            &plan,
            &operand_ptr,
            dest,
            dims,
            target_strides,
            Some(&mut exec),
        )
    })
}

/// Slices one signed axis with an exclusive-end range.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::SliceAxis;
///
/// let x = Tensor::new([4], &[1.0_f64, 2.0, 3.0, 4.0])?;
/// let y = apply(&SliceAxis { axis: 0, start: 1, end: 3 }, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[2.0, 3.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceAxis {
    /// Signed axis.
    pub axis: isize,
    /// Inclusive start.
    pub start: usize,
    /// Exclusive end.
    pub end: usize,
}

impl SliceAxis {
    /// A range slice of one signed axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::SliceAxis;
    /// assert_eq!(SliceAxis::new(-1, 1..3).end, 3);
    /// ```
    pub fn new(axis: isize, range: std::ops::Range<usize>) -> Self {
        Self {
            axis,
            start: range.start,
            end: range.end,
        }
    }
}

fn slice_axis_config(dims: &[usize], op: &SliceAxis) -> Result<Slice, Error> {
    let axis = normalize_axis(op.axis, dims.len())?;
    if op.start > op.end || op.end > dims[axis] {
        return Err(Error::Shape);
    }
    let rank = dims.len();
    let mut starts = vec![0; rank];
    let mut limits = dims.to_vec();
    let strides = vec![1; rank];
    starts[axis] = op.start;
    limits[axis] = op.end;
    Ok(Slice {
        starts,
        limits,
        strides,
    })
}

impl Op for SliceAxis {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let axis = normalize_axis(self.axis, x.dims.len())?;
        if self.start > self.end {
            return Err(Error::Shape);
        }
        if x.dims[axis]
            .concrete()
            .is_some_and(|extent| self.end > extent)
        {
            return Err(Error::Shape);
        }
        if x.dims[axis].concrete().is_none() {
            cx.at_least(x.dims[axis], Dim::new(self.end))?;
        }
        let mut dims: Vec<Dim> = x.dims.iter().copied().collect();
        dims[axis] = Dim::new(self.end - self.start);
        y.push(Meta::new(x.dtype, output_dims(&dims)));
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
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        let config = slice_axis_config(view.layout().dims(), self)?;
        with_host_exec(&mut e, |exec| {
            dispatch_view!(
                view,
                run_slice,
                &config.starts,
                &config.limits,
                &config.strides,
                target,
                exec
            )
        })
    }
}

/// Reverses the order of elements along the listed signed axes.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Reverse;
///
/// let x = Tensor::new([3], &[1.0_f64, 2.0, 3.0])?;
/// let y = apply(&Reverse { axes: vec![0] }, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[3.0, 2.0, 1.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reverse {
    /// Signed axes to reverse.
    pub axes: Vec<isize>,
}

impl Reverse {
    /// A reverse along the listed axes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Reverse;
    /// assert_eq!(Reverse::new([0]).axes, vec![0]);
    /// ```
    pub fn new(axes: impl Into<Vec<isize>>) -> Self {
        Self { axes: axes.into() }
    }
}

fn normalize_axes(axes: &[isize], rank: usize) -> Result<Vec<usize>, Error> {
    let mut out = Vec::with_capacity(axes.len());
    for &axis in axes {
        let axis = normalize_axis(axis, rank)?;
        if out.contains(&axis) {
            return Err(Error::Shape);
        }
        out.push(axis);
    }
    Ok(out)
}

impl Op for Reverse {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        normalize_axes(&self.axes, x.dims.len())?;
        y.push_like(x);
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
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        let axes = normalize_axes(&self.axes, view.layout().dims().len())?;
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_reverse, &axes, target, exec)
        })
    }
}

fn run_reverse<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    axes: &[usize],
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let plan = ErasedReversePlan::compile(
        <T as KernelStorageElement>::DTYPE,
        raw.dims(),
        raw.strides(),
        y.layout().strides(),
        axes,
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

/// Concatenates inputs along one signed axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Concatenate;
///
/// let a = Tensor::new([1], &[1.0_f64])?;
/// let b = Tensor::new([1], &[2.0_f64])?;
/// let y = apply(&Concatenate { axis: 0 }, &mut serial(), [&a, &b])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[1.0, 2.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Concatenate {
    /// Signed concatenation axis.
    pub axis: isize,
}

impl Concatenate {
    /// Concatenation along `axis`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Concatenate;
    /// assert_eq!(Concatenate::new(-1).axis, -1);
    /// ```
    pub const fn new(axis: isize) -> Self {
        Self { axis }
    }
}

impl Op for Concatenate {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let Some(first) = x.first() else {
            return Err(Error::Shape);
        };
        if !builtin(first.dtype) {
            return Err(Error::Unsupported);
        }
        let axis = normalize_axis(self.axis, first.dims.len())?;
        let mut axis_dim = first.dims[axis];
        for input in &x[1..] {
            if input.dtype != first.dtype || input.dims.len() != first.dims.len() {
                return Err(Error::Shape);
            }
            for dim in 0..first.dims.len() {
                if dim == axis {
                    axis_dim = cx.add(axis_dim, input.dims[dim])?;
                } else {
                    cx.same(first.dims[dim], input.dims[dim])?;
                }
            }
        }
        let mut dims: Vec<Dim> = first.dims.iter().copied().collect();
        dims[axis] = axis_dim;
        y.push(Meta::new(first.dtype, output_dims(&dims)));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_variadic(self, call, self.axis, false)
    }
}

fn run_variadic<O: Op>(op: &O, call: Call<'_>, axis: isize, stack: bool) -> Result<(), Error> {
    let (mut e, x, y) = call.open(op)?;
    let [target] = y else {
        return Err(Error::Shape);
    };
    if x.is_empty() {
        return Err(Error::Shape);
    }
    let mut prepared = Vec::with_capacity(x.len());
    for operand in x {
        prepared.push(prepare(&mut e, *operand)?);
    }
    let views: Vec<View<'_>> = prepared.iter().map(|p| p.view()).collect();
    let rank = views[0].layout().dims().len();
    let axis = if stack {
        normalize_insert_axis(axis, rank)?
    } else {
        normalize_axis(axis, rank)?
    };
    with_host_exec(&mut e, |exec| {
        if stack {
            dispatch_dtype!(
                views[0].dtype(),
                run_stack_typed,
                &views,
                axis,
                target,
                exec
            )
        } else {
            dispatch_dtype!(
                views[0].dtype(),
                run_concatenate_typed,
                &views,
                axis,
                target,
                exec
            )
        }
    })
}

fn run_concatenate_typed<T: KernelStorageElement + Element>(
    views: &[View<'_>],
    axis: usize,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let guards: Vec<_> = views
        .iter()
        .map(|view| view.map())
        .collect::<Result<_, _>>()?;
    let raws: Vec<RawStridedRef<'_, T>> = guards
        .iter()
        .map(|guard| guard.host::<T>())
        .collect::<Result<_, _>>()?;
    let erased: Vec<_> = raws
        .iter()
        .map(|raw| erased_ref(raw))
        .collect::<Result<_, _>>()?;
    let input_dims: Vec<&[usize]> = raws.iter().map(|raw| raw.dims()).collect();
    let input_strides: Vec<&[isize]> = raws.iter().map(|raw| raw.strides()).collect();
    let plan = ErasedConcatenatePlan::compile(
        <T as KernelStorageElement>::DTYPE,
        &input_dims,
        &input_strides,
        y.layout().dims(),
        y.layout().strides(),
        axis,
    )
    .map_err(map_strided)?;
    let ptrs: Vec<ErasedRawStridedPtr<'_>> =
        erased.iter().map(ErasedRawStridedPtr::from_ref).collect();
    write_target::<T>(y, |dest, dims, target_strides| {
        let mut dst =
            ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, target_strides, 0)
                .map_err(map_strided)?;
        plan.execute_uninit(&mut dst, &ptrs, exec)
            .map_err(map_strided)
    })
}

/// Stacks equally shaped inputs along a new signed axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Stack;
///
/// let a = Tensor::new([2], &[1.0_f64, 2.0])?;
/// let b = Tensor::new([2], &[3.0_f64, 4.0])?;
/// let y = apply(&Stack { axis: -1 }, &mut serial(), [&a, &b])?;
/// assert_eq!(y.layout().dims(), &[2, 2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stack {
    /// Signed position of the inserted axis.
    pub axis: isize,
}

impl Stack {
    /// Stack along `axis`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Stack;
    /// assert_eq!(Stack::new(0).axis, 0);
    /// ```
    pub const fn new(axis: isize) -> Self {
        Self { axis }
    }
}

impl Op for Stack {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let Some(first) = x.first() else {
            return Err(Error::Shape);
        };
        if !builtin(first.dtype) {
            return Err(Error::Unsupported);
        }
        let axis = normalize_insert_axis(self.axis, first.dims.len())?;
        for input in &x[1..] {
            if input.dtype != first.dtype || input.dims.len() != first.dims.len() {
                return Err(Error::Shape);
            }
            for dim in 0..first.dims.len() {
                cx.same(first.dims[dim], input.dims[dim])?;
            }
        }
        let mut dims: Vec<Dim> = first.dims.iter().copied().collect();
        dims.insert(axis, Dim::new(x.len()));
        y.push(Meta::new(first.dtype, output_dims(&dims)));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_variadic(self, call, self.axis, true)
    }
}

fn run_stack_typed<T: KernelStorageElement + Element>(
    views: &[View<'_>],
    axis: usize,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let guards: Vec<_> = views
        .iter()
        .map(|view| view.map())
        .collect::<Result<_, _>>()?;
    let raws: Vec<RawStridedRef<'_, T>> = guards
        .iter()
        .map(|guard| guard.host::<T>())
        .collect::<Result<_, _>>()?;
    let expanded_dims: Vec<Vec<usize>> = raws
        .iter()
        .map(|raw| {
            let mut dims = raw.dims().to_vec();
            dims.insert(axis, 1);
            dims
        })
        .collect();
    let expanded_strides: Vec<Vec<isize>> = raws
        .iter()
        .map(|raw| {
            let mut strides = raw.strides().to_vec();
            strides.insert(axis, 0);
            strides
        })
        .collect();
    let erased: Vec<_> = raws
        .iter()
        .enumerate()
        .map(|(index, raw)| {
            ErasedRawStridedRef::from_slice::<T>(
                raw.data(),
                &expanded_dims[index],
                &expanded_strides[index],
                raw.offset(),
            )
            .map_err(map_strided)
        })
        .collect::<Result<_, _>>()?;
    let input_dims: Vec<&[usize]> = expanded_dims.iter().map(Vec::as_slice).collect();
    let input_strides: Vec<&[isize]> = expanded_strides.iter().map(Vec::as_slice).collect();
    let plan = ErasedConcatenatePlan::compile(
        <T as KernelStorageElement>::DTYPE,
        &input_dims,
        &input_strides,
        y.layout().dims(),
        y.layout().strides(),
        axis,
    )
    .map_err(map_strided)?;
    let ptrs: Vec<ErasedRawStridedPtr<'_>> =
        erased.iter().map(ErasedRawStridedPtr::from_ref).collect();
    write_target::<T>(y, |dest, dims, target_strides| {
        let mut dst =
            ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, target_strides, 0)
                .map_err(map_strided)?;
        plan.execute_uninit(&mut dst, &ptrs, exec)
            .map_err(map_strided)
    })
}

/// Pads with zeros, optionally cropping with negative edge padding.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Pad;
///
/// let x = Tensor::new([2], &[1.0_f64, 2.0])?;
/// let op = Pad {
///     edge_padding_low: vec![1],
///     edge_padding_high: vec![1],
///     interior_padding: vec![0],
/// };
/// let y = apply(&op, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[0.0, 1.0, 2.0, 0.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pad {
    /// Low edge padding per axis; negative values crop.
    pub edge_padding_low: Vec<i64>,
    /// High edge padding per axis; negative values crop.
    pub edge_padding_high: Vec<i64>,
    /// Non-negative spacing between elements per axis.
    pub interior_padding: Vec<i64>,
}

impl Pad {
    /// A pad with one entry per axis.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Pad;
    /// assert_eq!(Pad::new([0], [1], [0]).edge_padding_high, vec![1]);
    /// ```
    pub fn new(
        edge_padding_low: impl Into<Vec<i64>>,
        edge_padding_high: impl Into<Vec<i64>>,
        interior_padding: impl Into<Vec<i64>>,
    ) -> Self {
        Self {
            edge_padding_low: edge_padding_low.into(),
            edge_padding_high: edge_padding_high.into(),
            interior_padding: interior_padding.into(),
        }
    }
}

fn pad_dim(cx: &mut Shapes, dim: Dim, low: i64, high: i64, interior: i64) -> Result<Dim, Error> {
    if interior < 0 {
        return Err(Error::Shape);
    }
    let step = interior.checked_add(1).ok_or(Error::Shape)?;
    if let Some(extent) = dim.concrete() {
        let base = if extent == 0 {
            0i128
        } else {
            (extent as i128 - 1)
                .checked_mul(i128::from(step))
                .and_then(|value| value.checked_add(1))
                .ok_or(Error::Shape)?
        };
        let total = i128::from(low)
            .checked_add(i128::from(high))
            .and_then(|value| value.checked_add(base))
            .ok_or(Error::Shape)?;
        let total = usize::try_from(total).map_err(|_| Error::Shape)?;
        return Ok(Dim::new(total));
    }
    let stretched = if interior == 0 {
        dim
    } else {
        let one = Dim::new(1);
        let inner = cx.sub(dim, one)?;
        let stretched = cx.mul(
            inner,
            Dim::new(usize::try_from(step).map_err(|_| Error::Shape)?),
        )?;
        cx.add(stretched, one)?
    };
    let pad = low.checked_add(high).ok_or(Error::Shape)?;
    if pad >= 0 {
        cx.add(
            stretched,
            Dim::new(usize::try_from(pad).map_err(|_| Error::Shape)?),
        )
    } else {
        let magnitude = pad.checked_neg().ok_or(Error::Shape)?;
        cx.sub(
            stretched,
            Dim::new(usize::try_from(magnitude).map_err(|_| Error::Shape)?),
        )
    }
}

impl Op for Pad {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let rank = x.dims.len();
        if self.edge_padding_low.len() != rank
            || self.edge_padding_high.len() != rank
            || self.interior_padding.len() != rank
        {
            return Err(Error::Shape);
        }
        let mut dims = Vec::with_capacity(rank);
        for axis in 0..rank {
            dims.push(pad_dim(
                cx,
                x.dims[axis],
                self.edge_padding_low[axis],
                self.edge_padding_high[axis],
                self.interior_padding[axis],
            )?);
        }
        y.push(Meta::new(x.dtype, output_dims(&dims)));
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
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_pad_typed, self, target, exec)
        })
    }
}

pub(crate) fn run_pad_typed<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    config: &Pad,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let rank = raw.dims().len();
    if config.edge_padding_low.len() != rank
        || config.edge_padding_high.len() != rank
        || config.interior_padding.len() != rank
    {
        return Err(Error::Shape);
    }
    let plan = ErasedPadPlan::compile(
        <T as KernelStorageElement>::DTYPE,
        raw.dims(),
        raw.strides(),
        y.layout().dims(),
        y.layout().strides(),
        &config.edge_padding_low,
        &config.edge_padding_high,
        &config.interior_padding,
    )
    .map_err(map_strided)?;
    let operand = erased_ref(&raw)?;
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
    let zeros = [0u8; 16];
    let fill = &zeros[..<T as KernelStorageElement>::DTYPE.size_of()];
    write_target::<T>(y, |dest, dims, target_strides| {
        let mut dst =
            ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, target_strides, 0)
                .map_err(map_strided)?;
        plan.execute_uninit(&mut dst, &operand_ptr, fill, exec)
            .map_err(map_strided)
    })
}

/// Extracts the diagonal between two signed axes, removing the second.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::ExtractDiag;
///
/// let x = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])?;
/// let y = apply(&ExtractDiag { axis_a: 0, axis_b: 1 }, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[1.0, 4.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractDiag {
    /// First signed axis.
    pub axis_a: isize,
    /// Second signed axis.
    pub axis_b: isize,
}

impl ExtractDiag {
    /// Extracts the diagonal between `axis_a` and `axis_b`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::ExtractDiag;
    /// assert_eq!(ExtractDiag::new(0, 1).axis_b, 1);
    /// ```
    pub const fn new(axis_a: isize, axis_b: isize) -> Self {
        Self { axis_a, axis_b }
    }
}

impl Op for ExtractDiag {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let a = normalize_axis(self.axis_a, x.dims.len())?;
        let b = normalize_axis(self.axis_b, x.dims.len())?;
        if a == b {
            return Err(Error::Shape);
        }
        let diag_dim = cx.min(x.dims[a], x.dims[b])?;
        let mut dims: Vec<Dim> = x.dims.iter().copied().collect();
        dims.remove(b);
        let out_axis = if a < b { a } else { a - 1 };
        dims[out_axis] = diag_dim;
        y.push(Meta::new(x.dtype, output_dims(&dims)));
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
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        let rank = view.layout().dims().len();
        let a = normalize_axis(self.axis_a, rank)?;
        let b = normalize_axis(self.axis_b, rank)?;
        if a == b {
            return Err(Error::Shape);
        }
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_extract_diag, a, b, target, exec)
        })
    }
}

fn run_extract_diag<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    axis_a: usize,
    axis_b: usize,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let rank = raw.dims().len();
    let src = StridedView::<T>::new(raw.data(), raw.dims(), raw.strides(), raw.offset())
        .map_err(map_strided)?;
    let diag = if axis_a < axis_b {
        src.diagonal_view(&[(axis_a, axis_b)])
            .map_err(map_strided)?
    } else {
        let mut perm: Vec<usize> = (0..rank).filter(|&axis| axis != axis_b).collect();
        perm.push(axis_b);
        let permuted = src.permute(&perm).map_err(map_strided)?;
        permuted
            .diagonal_view(&[(axis_a - 1, rank - 1)])
            .map_err(map_strided)?
    };
    write_target::<T>(y, |dest, dims, strides| {
        let mut dst = StridedViewMut::<std::mem::MaybeUninit<T>>::new(dest, dims, strides, 0)
            .map_err(map_strided)?;
        copy_into_uninit(&mut dst, &diag, exec).map_err(map_strided)
    })
}

/// Embeds an input on the diagonal between an existing and a new signed axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::EmbedDiag;
///
/// let x = Tensor::new([2], &[1.0_f64, 2.0])?;
/// let y = apply(&EmbedDiag { axis_a: 0, axis_b: 1 }, &mut serial(), [&x])?;
/// assert_eq!(y.layout().dims(), &[2, 2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbedDiag {
    /// Existing signed source axis.
    pub axis_a: isize,
    /// Signed insertion position in the result.
    pub axis_b: isize,
}

impl EmbedDiag {
    /// Embeds the input diagonal into a new axis at `axis_b`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::EmbedDiag;
    /// assert_eq!(EmbedDiag::new(0, 1).axis_b, 1);
    /// ```
    pub const fn new(axis_a: isize, axis_b: isize) -> Self {
        Self { axis_a, axis_b }
    }
}

impl Op for EmbedDiag {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let x = unary(x)?;
        let rank = x.dims.len();
        let a = normalize_axis(self.axis_a, rank)?;
        let b = normalize_insert_axis(self.axis_b, rank)?;
        let mut dims: Vec<Dim> = x.dims.iter().copied().collect();
        dims.insert(b, x.dims[a]);
        y.push(Meta::new(x.dtype, output_dims(&dims)));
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
        let prepared = prepare(&mut e, *operand)?;
        let view = prepared.view();
        let rank = view.layout().dims().len();
        let a = normalize_axis(self.axis_a, rank)?;
        let b = normalize_insert_axis(self.axis_b, rank)?;
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_embed_diag, a, b, target, exec)
        })
    }
}

fn run_embed_diag<T: KernelStorageElement + Element + Default>(
    raw: RawStridedRef<'_, T>,
    axis_a: usize,
    axis_b: usize,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if !y.layout().is_compact() {
        return Err(Error::Layout);
    }
    let src = StridedView::<T>::new(raw.data(), raw.dims(), raw.strides(), raw.offset())
        .map_err(map_strided)?;
    write_target::<T>(y, |dest, _, _| {
        embed_diagonal_view_into_uninit(dest, &src, axis_a, axis_b, T::default(), exec)
            .map_err(map_strided)
    })
}

/// Keeps the lower triangle (including diagonal `k`), zeroing the rest.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Tril;
///
/// let x = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])?;
/// let y = apply(&Tril { k: 0 }, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[1.0, 2.0, 0.0, 4.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tril {
    /// Diagonal offset.
    pub k: i64,
}

impl Tril {
    /// Lower-triangular mask with offset `k`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Tril;
    /// assert_eq!(Tril::new(1).k, 1);
    /// ```
    pub const fn new(k: i64) -> Self {
        Self { k }
    }
}

/// Keeps the upper triangle (including diagonal `k`), zeroing the rest.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Triu;
///
/// let x = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])?;
/// let y = apply(&Triu { k: 0 }, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[1.0, 0.0, 3.0, 4.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Triu {
    /// Diagonal offset.
    pub k: i64,
}

impl Triu {
    /// Upper-triangular mask with offset `k`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Triu;
    /// assert_eq!(Triu::new(-1).k, -1);
    /// ```
    pub const fn new(k: i64) -> Self {
        Self { k }
    }
}

fn infer_triangular(x: &[Meta]) -> Result<&Meta, Error> {
    let x = unary(x)?;
    if x.dims.len() < 2 {
        return Err(Error::Shape);
    }
    Ok(x)
}

fn infer_triangular_op(x: &[Meta], y: &mut Metas) -> Result<(), Error> {
    let x = infer_triangular(x)?;
    y.push_like(x);
    Ok(())
}

fn run_triangular_op<O: Op>(op: &O, call: Call<'_>, k: i64, upper: bool) -> Result<(), Error> {
    let (mut e, x, y) = call.open(op)?;
    let [operand] = x else {
        return Err(Error::Shape);
    };
    let [target] = y else {
        return Err(Error::Shape);
    };
    let prepared = prepare(&mut e, *operand)?;
    let view = prepared.view();
    with_host_exec(&mut e, |exec| {
        dispatch_view!(view, run_triangular, k, upper, target, exec)
    })
}

impl Op for Tril {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        infer_triangular_op(x, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_triangular_op(self, call, self.k, false)
    }
}

impl Op for Triu {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        infer_triangular_op(x, y)
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_triangular_op(self, call, self.k, true)
    }
}

fn run_triangular<T: KernelStorageElement + Element + Default>(
    raw: RawStridedRef<'_, T>,
    k: i64,
    upper: bool,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if !y.layout().is_compact() {
        return Err(Error::Layout);
    }
    let src = StridedView::<T>::new(raw.data(), raw.dims(), raw.strides(), raw.offset())
        .map_err(map_strided)?;
    write_target::<T>(y, |dest, _, _| {
        triangular_mask_view_into_uninit(dest, &src, k, upper, T::default(), exec)
            .map_err(map_strided)
    })
}
