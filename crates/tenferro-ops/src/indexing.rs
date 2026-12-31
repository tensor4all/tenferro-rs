//! Indexing operations: gather, scatter, dynamic slices and axis selection.

use strided_kernel::{
    col_major_strides, ErasedDynamicSlicePlan, ErasedDynamicUpdateSlicePlan, ErasedGatherPlan,
    ErasedRawStridedPtr, ErasedRawStridedRef, ErasedRawStridedUninitMut, ErasedScatterPlan, Exec,
    GatherSpec, KernelDType, KernelStorageElement, RawStridedRef, ScatterSpec,
};

use crate::host::{
    checked_product, erased_ref, map_strided, normalize_axis, prepare, with_host_exec, write_target,
};
use tenferro_core::{
    op::{Call, Dim, Dims, Error, Meta, Metas, Op, Shapes},
    target::Target,
    tensor::{DType, Element, View},
};

fn builtin(dtype: DType) -> bool {
    !matches!(dtype, DType::External(_))
}

fn index_dtype_supported(dtype: DType) -> bool {
    matches!(dtype, DType::I32 | DType::I64 | DType::F32 | DType::F64)
}

fn f32_index_to_i64(value: f32) -> Result<i64, Error> {
    const F32_MAX_EXACT_INT: f32 = 16_777_216.0;
    if !value.is_finite() || value.fract() != 0.0 || value.abs() > F32_MAX_EXACT_INT {
        return Err(Error::Shape);
    }
    Ok(value as i64)
}

fn f64_index_to_i64(value: f64) -> Result<i64, Error> {
    const F64_MAX_EXACT_INT: f64 = 9_007_199_254_740_992.0;
    if !value.is_finite() || value.fract() != 0.0 || value.abs() > F64_MAX_EXACT_INT {
        return Err(Error::Shape);
    }
    Ok(value as i64)
}

fn collect_indices<T: Copy>(
    raw: &RawStridedRef<'_, T>,
    convert: impl Fn(T) -> Result<i64, Error>,
) -> Result<Vec<i64>, Error> {
    let dims = raw.dims();
    let count = checked_product(dims)?;
    let mut out = Vec::with_capacity(count);
    if count == 0 {
        return Ok(out);
    }
    let mut coords = vec![0usize; dims.len()];
    let mut offset = raw.offset();
    for _ in 0..count {
        let value = raw.data()[offset as usize];
        out.push(convert(value)?);
        for axis in 0..dims.len() {
            coords[axis] += 1;
            offset += raw.strides()[axis];
            if coords[axis] < dims[axis] {
                break;
            }
            coords[axis] = 0;
            offset -= raw.strides()[axis] * dims[axis] as isize;
        }
    }
    Ok(out)
}

/// Calls `$body` with an erased index descriptor and its kernel dtype.
macro_rules! with_index_ref {
    ($view:expr, |$idx:ident, $dtype:ident| $body:expr) => {{
        let view = $view;
        match view.dtype() {
            DType::I64 => {
                let guard = view.map()?;
                let raw = guard.host::<i64>()?;
                let erased = erased_ref(&raw)?;
                let $idx = &erased;
                let $dtype = KernelDType::I64;
                $body
            }
            DType::I32 => {
                let guard = view.map()?;
                let raw = guard.host::<i32>()?;
                let erased = erased_ref(&raw)?;
                let $idx = &erased;
                let $dtype = KernelDType::I32;
                $body
            }
            DType::F32 => {
                let guard = view.map()?;
                let raw = guard.host::<f32>()?;
                let values = collect_indices(&raw, f32_index_to_i64)?;
                let dims = raw.dims().to_vec();
                let strides = col_major_strides(&dims);
                let erased = ErasedRawStridedRef::from_slice::<i64>(&values, &dims, &strides, 0)
                    .map_err(map_strided)?;
                let $idx = &erased;
                let $dtype = KernelDType::I64;
                $body
            }
            DType::F64 => {
                let guard = view.map()?;
                let raw = guard.host::<f64>()?;
                let values = collect_indices(&raw, f64_index_to_i64)?;
                let dims = raw.dims().to_vec();
                let strides = col_major_strides(&dims);
                let erased = ErasedRawStridedRef::from_slice::<i64>(&values, &dims, &strides, 0)
                    .map_err(map_strided)?;
                let $idx = &erased;
                let $dtype = KernelDType::I64;
                $body
            }
            _ => Err(Error::Unsupported),
        }
    }};
}

/// Gather with StableHLO-style dimension configuration.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Gather;
///
/// let x = Tensor::new([5], &[10.0_f64, 20.0, 30.0, 40.0, 50.0])?.into_dyn();
/// let idx = Tensor::new([3, 1], &[0_i64, 2, 4])?.into_dyn();
/// let op = Gather {
///     offset_dims: vec![],
///     collapsed_slice_dims: vec![0],
///     start_index_map: vec![0],
///     index_vector_dim: 1,
///     slice_sizes: vec![1],
/// };
/// let y = apply(&op, &mut serial(), [&x, &idx])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[10.0, 30.0, 50.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gather {
    /// Output axes that hold window offsets.
    pub offset_dims: Vec<usize>,
    /// Operand axes collapsed to one element.
    pub collapsed_slice_dims: Vec<usize>,
    /// Operand axis controlled by each index vector component.
    pub start_index_map: Vec<usize>,
    /// Index axis holding the index vector; equal to the rank for scalar vectors.
    pub index_vector_dim: usize,
    /// Window extent per operand axis.
    pub slice_sizes: Vec<usize>,
}

impl Gather {
    /// A gather configuration.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Gather;
    /// let op = Gather::new([], [0], [0], 1, [1]);
    /// assert_eq!(op.index_vector_dim, 1);
    /// ```
    pub fn new(
        offset_dims: impl Into<Vec<usize>>,
        collapsed_slice_dims: impl Into<Vec<usize>>,
        start_index_map: impl Into<Vec<usize>>,
        index_vector_dim: usize,
        slice_sizes: impl Into<Vec<usize>>,
    ) -> Self {
        Self {
            offset_dims: offset_dims.into(),
            collapsed_slice_dims: collapsed_slice_dims.into(),
            start_index_map: start_index_map.into(),
            index_vector_dim,
            slice_sizes: slice_sizes.into(),
        }
    }
}

fn validate_unique(axes: &[usize], rank: usize) -> Result<(), Error> {
    let mut seen = vec![false; rank];
    for &axis in axes {
        if axis >= rank || std::mem::replace(&mut seen[axis], true) {
            return Err(Error::Shape);
        }
    }
    Ok(())
}

fn index_vector_size(index_dims: &[usize], index_vector_dim: usize) -> Result<usize, Error> {
    if index_vector_dim > index_dims.len() {
        return Err(Error::Shape);
    }
    Ok(if index_vector_dim == index_dims.len() {
        1
    } else {
        index_dims[index_vector_dim]
    })
}

fn gather_output_dims(
    cx: &mut Shapes,
    operand: &[Dim],
    index: &[Dim],
    config: &Gather,
) -> Result<Vec<Dim>, Error> {
    let rank = operand.len();
    if config.slice_sizes.len() != rank {
        return Err(Error::Shape);
    }
    validate_unique(&config.collapsed_slice_dims, rank)?;
    validate_unique(&config.start_index_map, rank)?;
    for &dim in &config.collapsed_slice_dims {
        if config.slice_sizes[dim] != 1 {
            return Err(Error::Shape);
        }
    }
    let index_dims: Vec<usize> = index
        .iter()
        .map(|dim| dim.concrete().unwrap_or(0))
        .collect();
    let symbolic_index = index.iter().any(|dim| dim.concrete().is_none());
    if !symbolic_index {
        let size = index_vector_size(&index_dims, config.index_vector_dim)?;
        if size != config.start_index_map.len() {
            return Err(Error::Shape);
        }
    } else if config.index_vector_dim > index.len() {
        return Err(Error::Shape);
    }
    for (dim, &slice) in operand.iter().zip(&config.slice_sizes) {
        if dim.concrete().is_some_and(|extent| slice > extent) {
            return Err(Error::Shape);
        }
        if dim.concrete().is_none() {
            cx.at_least(*dim, Dim::new(slice))?;
        }
    }
    let batch_shape: Vec<Dim> = if config.index_vector_dim == index.len() {
        index.to_vec()
    } else if config.index_vector_dim < index.len() {
        index
            .iter()
            .enumerate()
            .filter_map(|(axis, dim)| (axis != config.index_vector_dim).then_some(*dim))
            .collect()
    } else {
        return Err(Error::Shape);
    };
    let window_dims: Vec<usize> = (0..rank)
        .filter(|dim| !config.collapsed_slice_dims.contains(dim))
        .collect();
    if config.offset_dims.len() != window_dims.len() {
        return Err(Error::Shape);
    }
    let out_rank = batch_shape.len() + config.offset_dims.len();
    validate_unique(&config.offset_dims, out_rank)?;
    let mut out = vec![Dim::new(0); out_rank];
    let mut mapped = vec![None; out_rank];
    for (offset_axis, &out_axis) in config.offset_dims.iter().enumerate() {
        mapped[out_axis] = Some(window_dims[offset_axis]);
    }
    let mut batch_axis = 0usize;
    for out_axis in 0..out_rank {
        if let Some(operand_dim) = mapped[out_axis] {
            out[out_axis] = Dim::new(config.slice_sizes[operand_dim]);
        } else {
            out[out_axis] = batch_shape[batch_axis];
            batch_axis += 1;
        }
    }
    Ok(out)
}

impl Op for Gather {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand, indices] = x else {
            return Err(Error::Shape);
        };
        if !builtin(operand.dtype) {
            return Err(Error::Unsupported);
        }
        if !index_dtype_supported(indices.dtype) {
            return Err(Error::Unsupported);
        }
        let dims = gather_output_dims(cx, &operand.dims, &indices.dims, self)?;
        y.push(Meta::new(operand.dtype, Dims::from(&dims[..])));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [operand, indices] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let operand = prepare(&mut e, *operand)?;
        let indices = prepare(&mut e, *indices)?;
        let operand_view = operand.view();
        let index_view = indices.view();
        with_host_exec(&mut e, |exec| {
            dispatch_view!(
                operand_view,
                run_gather_typed,
                index_view,
                self,
                target,
                exec
            )
        })
    }
}

fn execute_gather<T: KernelStorageElement + Element>(
    raw: &RawStridedRef<'_, T>,
    index: &ErasedRawStridedRef<'_>,
    index_dtype: KernelDType,
    config: &Gather,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let out_strides = col_major_strides(y.layout().dims());
    let plan = ErasedGatherPlan::compile(
        <T as KernelStorageElement>::DTYPE,
        index_dtype,
        raw.dims(),
        raw.strides(),
        index.dims(),
        index.strides(),
        y.layout().dims(),
        &out_strides,
        GatherSpec {
            offset_dims: config.offset_dims.clone(),
            collapsed_slice_dims: config.collapsed_slice_dims.clone(),
            start_index_map: config.start_index_map.clone(),
            index_vector_dim: config.index_vector_dim,
            slice_sizes: config.slice_sizes.clone(),
        },
    )
    .map_err(map_strided)?;
    let operand = erased_ref(raw)?;
    let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
    let index_ptr = ErasedRawStridedPtr::from_ref(index);
    write_target::<T>(y, |dest, dims, strides| {
        let mut dst = ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, strides, 0)
            .map_err(map_strided)?;
        plan.execute_uninit(&mut dst, &operand_ptr, &index_ptr, exec)
            .map_err(map_strided)
    })
}

fn run_gather_typed<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    index_view: View<'_>,
    config: &Gather,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    with_index_ref!(index_view, |index, index_dtype| {
        execute_gather(&raw, index, index_dtype, config, y, exec)
    })
}

/// Additive scatter with StableHLO-style dimension configuration.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::Scatter;
///
/// let x = Tensor::new([3], &[1.0_f64, 2.0, 3.0])?.into_dyn();
/// let idx = Tensor::new([1, 1], &[1_i64])?.into_dyn();
/// let upd = Tensor::new([1], &[10.0_f64])?.into_dyn();
/// let op = Scatter {
///     update_window_dims: vec![],
///     inserted_window_dims: vec![0],
///     scatter_dims_to_operand_dims: vec![0],
///     index_vector_dim: 1,
/// };
/// let y = apply(&op, &mut serial(), [&x, &idx, &upd])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[1.0, 12.0, 3.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Scatter {
    /// Update axes that form the window.
    pub update_window_dims: Vec<usize>,
    /// Operand axes replaced by the update window.
    pub inserted_window_dims: Vec<usize>,
    /// Operand axis controlled by each index vector component.
    pub scatter_dims_to_operand_dims: Vec<usize>,
    /// Index axis holding the index vector.
    pub index_vector_dim: usize,
}

impl Scatter {
    /// A scatter configuration.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::Scatter;
    /// let op = Scatter::new([], [0], [0], 1);
    /// assert_eq!(op.index_vector_dim, 1);
    /// ```
    pub fn new(
        update_window_dims: impl Into<Vec<usize>>,
        inserted_window_dims: impl Into<Vec<usize>>,
        scatter_dims_to_operand_dims: impl Into<Vec<usize>>,
        index_vector_dim: usize,
    ) -> Self {
        Self {
            update_window_dims: update_window_dims.into(),
            inserted_window_dims: inserted_window_dims.into(),
            scatter_dims_to_operand_dims: scatter_dims_to_operand_dims.into(),
            index_vector_dim,
        }
    }
}

fn validate_scatter_shapes(
    cx: &mut Shapes,
    operand: &[Dim],
    index: &[Dim],
    updates: &[Dim],
    config: &Scatter,
) -> Result<(), Error> {
    let op_rank = operand.len();
    validate_unique(&config.inserted_window_dims, op_rank)?;
    validate_unique(&config.scatter_dims_to_operand_dims, op_rank)?;
    let index_dims: Vec<usize> = index
        .iter()
        .map(|dim| dim.concrete().unwrap_or(0))
        .collect();
    let symbolic_index = index.iter().any(|dim| dim.concrete().is_none());
    if !symbolic_index {
        let size = index_vector_size(&index_dims, config.index_vector_dim)?;
        if size != config.scatter_dims_to_operand_dims.len() {
            return Err(Error::Shape);
        }
    } else if config.index_vector_dim > index.len() {
        return Err(Error::Shape);
    }
    let batch_dims: Vec<Dim> = if config.index_vector_dim == index.len() {
        index.to_vec()
    } else if config.index_vector_dim < index.len() {
        index
            .iter()
            .enumerate()
            .filter_map(|(axis, dim)| (axis != config.index_vector_dim).then_some(*dim))
            .collect()
    } else {
        return Err(Error::Shape);
    };
    let window_dims: Vec<usize> = (0..op_rank)
        .filter(|dim| !config.inserted_window_dims.contains(dim))
        .collect();
    if config.update_window_dims.len() != window_dims.len() {
        return Err(Error::Shape);
    }
    let update_rank = updates.len();
    let expected_batch_rank = update_rank
        .checked_sub(config.update_window_dims.len())
        .ok_or(Error::Shape)?;
    if expected_batch_rank != batch_dims.len() {
        return Err(Error::Shape);
    }
    validate_unique(&config.update_window_dims, update_rank)?;
    let mut is_window = vec![false; update_rank];
    for &axis in &config.update_window_dims {
        is_window[axis] = true;
    }
    let mut batch_axis = 0usize;
    for axis in 0..update_rank {
        if !is_window[axis] {
            cx.same(updates[axis], batch_dims[batch_axis])?;
            batch_axis += 1;
        }
    }
    let mut window = vec![Dim::new(1); op_rank];
    for (position, &update_axis) in config.update_window_dims.iter().enumerate() {
        let dim = updates[update_axis];
        let operand_dim = window_dims[position];
        if operand[operand_dim]
            .concrete()
            .zip(dim.concrete())
            .is_some_and(|(operand_extent, window_extent)| window_extent > operand_extent)
        {
            return Err(Error::Shape);
        }
        window[operand_dim] = dim;
    }
    for axis in 0..op_rank {
        if operand[axis]
            .concrete()
            .zip(window[axis].concrete())
            .is_some_and(|(operand_extent, window_extent)| window_extent > operand_extent)
        {
            return Err(Error::Shape);
        }
    }
    Ok(())
}

impl Op for Scatter {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand, indices, updates] = x else {
            return Err(Error::Shape);
        };
        if !builtin(operand.dtype)
            || operand.dtype != updates.dtype
            || matches!(operand.dtype, DType::Bool)
        {
            return Err(Error::Unsupported);
        }
        if !index_dtype_supported(indices.dtype) {
            return Err(Error::Unsupported);
        }
        validate_scatter_shapes(cx, &operand.dims, &indices.dims, &updates.dims, self)?;
        y.push_like(operand);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [operand, indices, updates] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let operand = prepare(&mut e, *operand)?;
        let indices = prepare(&mut e, *indices)?;
        let updates = prepare(&mut e, *updates)?;
        let operand_view = operand.view();
        let index_view = indices.view();
        let update_view = updates.view();
        with_host_exec(&mut e, |exec| {
            dispatch_view!(
                operand_view,
                run_scatter_typed,
                index_view,
                update_view,
                self,
                target,
                exec
            )
        })
    }
}

fn run_scatter_typed<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    index_view: View<'_>,
    update_view: View<'_>,
    config: &Scatter,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if matches!(<T as KernelStorageElement>::DTYPE, KernelDType::Bool) {
        return Err(Error::Unsupported);
    }
    let update_guard = update_view.map()?;
    let update_raw = update_guard.host::<T>()?;
    with_index_ref!(index_view, |index, index_dtype| {
        let out_strides = col_major_strides(y.layout().dims());
        let plan = ErasedScatterPlan::compile(
            <T as KernelStorageElement>::DTYPE,
            index_dtype,
            raw.dims(),
            raw.strides(),
            index.dims(),
            index.strides(),
            update_raw.dims(),
            update_raw.strides(),
            y.layout().dims(),
            &out_strides,
            ScatterSpec {
                update_window_dims: config.update_window_dims.clone(),
                inserted_window_dims: config.inserted_window_dims.clone(),
                scatter_dims_to_operand_dims: config.scatter_dims_to_operand_dims.clone(),
                index_vector_dim: config.index_vector_dim,
            },
        )
        .map_err(map_strided)?;
        let operand = erased_ref(&raw)?;
        let update = erased_ref(&update_raw)?;
        let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
        let index_ptr = ErasedRawStridedPtr::from_ref(index);
        let update_ptr = ErasedRawStridedPtr::from_ref(&update);
        write_target::<T>(y, |dest, dims, strides| {
            let mut dst = ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, strides, 0)
                .map_err(map_strided)?;
            plan.execute_uninit(&mut dst, &operand_ptr, &index_ptr, &update_ptr, exec)
                .map_err(map_strided)
        })
    })
}

/// Dynamic slice with run-time starts clamped so the window fits.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::DynamicSlice;
///
/// let x = Tensor::new([4], &[1.0_f64, 2.0, 3.0, 4.0])?.into_dyn();
/// let starts = Tensor::new([1], &[2_i64])?.into_dyn();
/// let y = apply(&DynamicSlice { slice_sizes: vec![2] }, &mut serial(), [&x, &starts])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[3.0, 4.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicSlice {
    /// Window extent per operand axis.
    pub slice_sizes: Vec<usize>,
}

impl DynamicSlice {
    /// A dynamic slice of `slice_sizes`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::DynamicSlice;
    /// assert_eq!(DynamicSlice::new([2]).slice_sizes, vec![2]);
    /// ```
    pub fn new(slice_sizes: impl Into<Vec<usize>>) -> Self {
        Self {
            slice_sizes: slice_sizes.into(),
        }
    }
}

impl Op for DynamicSlice {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand, starts] = x else {
            return Err(Error::Shape);
        };
        if !builtin(operand.dtype) {
            return Err(Error::Unsupported);
        }
        if !index_dtype_supported(starts.dtype) {
            return Err(Error::Unsupported);
        }
        let rank = operand.dims.len();
        if self.slice_sizes.len() != rank {
            return Err(Error::Shape);
        }
        if starts.dims.len() != 1 {
            return Err(Error::Shape);
        }
        if starts.dims[0].concrete().is_some_and(|len| len != rank) {
            return Err(Error::Shape);
        }
        for (dim, &slice) in operand.dims.iter().zip(&self.slice_sizes) {
            if dim.concrete().is_some_and(|extent| slice > extent) {
                return Err(Error::Shape);
            }
            if dim.concrete().is_none() {
                cx.at_least(*dim, Dim::new(slice))?;
            }
        }
        y.push(Meta::new(operand.dtype, Dims::new(&self.slice_sizes)));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [operand, starts] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let operand = prepare(&mut e, *operand)?;
        let starts = prepare(&mut e, *starts)?;
        let operand_view = operand.view();
        let starts_view = starts.view();
        with_host_exec(&mut e, |exec| {
            dispatch_view!(
                operand_view,
                run_dynamic_slice_typed,
                starts_view,
                &self.slice_sizes,
                target,
                exec
            )
        })
    }
}

fn run_dynamic_slice_typed<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    starts_view: View<'_>,
    slice_sizes: &[usize],
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    with_index_ref!(starts_view, |starts, index_dtype| {
        let out_strides = col_major_strides(y.layout().dims());
        let plan = ErasedDynamicSlicePlan::compile(
            <T as KernelStorageElement>::DTYPE,
            index_dtype,
            raw.dims(),
            raw.strides(),
            starts.dims(),
            starts.strides(),
            y.layout().dims(),
            &out_strides,
            slice_sizes,
        )
        .map_err(map_strided)?;
        let operand = erased_ref(&raw)?;
        let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
        let start_ptr = ErasedRawStridedPtr::from_ref(starts);
        write_target::<T>(y, |dest, dims, strides| {
            let mut dst = ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, strides, 0)
                .map_err(map_strided)?;
            plan.execute_uninit(&mut dst, &operand_ptr, &start_ptr, exec)
                .map_err(map_strided)
        })
    })
}

/// Overwrites a clamped dynamic window of an operand with an update.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::DynamicUpdateSlice;
///
/// let x = Tensor::new([4], &[1.0_f64, 2.0, 3.0, 4.0])?.into_dyn();
/// let u = Tensor::new([2], &[8.0_f64, 9.0])?.into_dyn();
/// let starts = Tensor::new([1], &[2_i64])?.into_dyn();
/// let y = apply(&DynamicUpdateSlice, &mut serial(), [&x, &u, &starts])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[1.0, 2.0, 8.0, 9.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicUpdateSlice;

impl Op for DynamicUpdateSlice {
    fn infer(&self, _cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand, update, starts] = x else {
            return Err(Error::Shape);
        };
        if !builtin(operand.dtype) || operand.dtype != update.dtype {
            return Err(Error::Unsupported);
        }
        if !index_dtype_supported(starts.dtype) {
            return Err(Error::Unsupported);
        }
        let rank = operand.dims.len();
        if update.dims.len() != rank || starts.dims.len() != 1 {
            return Err(Error::Shape);
        }
        if starts.dims[0].concrete().is_some_and(|len| len != rank) {
            return Err(Error::Shape);
        }
        for axis in 0..rank {
            if operand.dims[axis]
                .concrete()
                .zip(update.dims[axis].concrete())
                .is_some_and(|(operand_extent, update_extent)| update_extent > operand_extent)
            {
                return Err(Error::Shape);
            }
        }
        y.push_like(operand);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [operand, update, starts] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let operand = prepare(&mut e, *operand)?;
        let update = prepare(&mut e, *update)?;
        let starts = prepare(&mut e, *starts)?;
        let operand_view = operand.view();
        let update_view = update.view();
        let starts_view = starts.view();
        with_host_exec(&mut e, |exec| {
            dispatch_view!(
                operand_view,
                run_dynamic_update_typed,
                update_view,
                starts_view,
                target,
                exec
            )
        })
    }
}

fn run_dynamic_update_typed<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    update_view: View<'_>,
    starts_view: View<'_>,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let update_guard = update_view.map()?;
    let update_raw = update_guard.host::<T>()?;
    with_index_ref!(starts_view, |starts, index_dtype| {
        let out_strides = col_major_strides(y.layout().dims());
        let plan = ErasedDynamicUpdateSlicePlan::compile(
            <T as KernelStorageElement>::DTYPE,
            index_dtype,
            raw.dims(),
            raw.strides(),
            starts.dims(),
            starts.strides(),
            update_raw.dims(),
            update_raw.strides(),
            y.layout().dims(),
            &out_strides,
        )
        .map_err(map_strided)?;
        let operand = erased_ref(&raw)?;
        let update = erased_ref(&update_raw)?;
        let operand_ptr = ErasedRawStridedPtr::from_ref(&operand);
        let update_ptr = ErasedRawStridedPtr::from_ref(&update);
        let start_ptr = ErasedRawStridedPtr::from_ref(starts);
        write_target::<T>(y, |dest, dims, strides| {
            let mut dst = ErasedRawStridedUninitMut::from_uninit_slice::<T>(dest, dims, strides, 0)
                .map_err(map_strided)?;
            plan.execute_uninit(&mut dst, &operand_ptr, &update_ptr, &start_ptr, exec)
                .map_err(map_strided)
        })
    })
}

fn index_select_meta(
    cx: &mut Shapes,
    operand: &Meta,
    axis: isize,
    positions: &[usize],
) -> Result<Meta, Error> {
    if !builtin(operand.dtype) {
        return Err(Error::Unsupported);
    }
    let axis = normalize_axis(axis, operand.dims.len())?;
    let extent = operand.dims[axis];
    if let Some(extent) = extent.concrete() {
        if positions.iter().any(|&position| position >= extent) {
            return Err(Error::Shape);
        }
    } else if let Some(&max) = positions.iter().max() {
        cx.at_least(extent, Dim::new(max.checked_add(1).ok_or(Error::Shape)?))?;
    }
    let mut dims: Vec<Dim> = operand.dims.iter().copied().collect();
    dims[axis] = Dim::new(positions.len());
    Ok(Meta::new(operand.dtype, Dims::from(&dims[..])))
}

fn execute_gather_owned<T: KernelStorageElement + Element>(
    raw: &RawStridedRef<'_, T>,
    values: &[i64],
    index_dims: &[usize],
    config: &Gather,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let strides = col_major_strides(index_dims);
    let index = ErasedRawStridedRef::from_slice::<i64>(values, index_dims, &strides, 0)
        .map_err(map_strided)?;
    execute_gather(raw, &index, KernelDType::I64, config, y, exec)
}

fn index_select_gather(
    dims: &[usize],
    axis: usize,
    positions: &[usize],
) -> Result<(Vec<i64>, Gather), Error> {
    if let Some(&max) = positions.iter().max() {
        if max >= dims[axis] {
            return Err(Error::Shape);
        }
    }
    let mut slice_sizes = dims.to_vec();
    slice_sizes[axis] = 1;
    let offset_dims = (0..dims.len()).filter(|&dim| dim != axis).collect();
    let indices: Vec<i64> = positions
        .iter()
        .map(|&position| i64::try_from(position).map_err(|_| Error::Shape))
        .collect::<Result<_, _>>()?;
    let config = Gather {
        offset_dims,
        collapsed_slice_dims: vec![axis],
        start_index_map: vec![axis],
        index_vector_dim: 1,
        slice_sizes,
    };
    Ok((indices, config))
}

fn run_index_select_typed<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    axis: isize,
    positions: &[usize],
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let axis = normalize_axis(axis, raw.dims().len())?;
    let (indices, config) = index_select_gather(raw.dims(), axis, positions)?;
    execute_gather_owned(&raw, &indices, &[positions.len(), 1], &config, y, exec)
}

/// Selects positions along one signed axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::IndexSelect;
///
/// let x = Tensor::new([3], &[10.0_f64, 20.0, 30.0])?;
/// let op = IndexSelect { axis: 0, positions: vec![2, 0] };
/// let y = apply(&op, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[30.0, 10.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexSelect {
    /// Signed axis.
    pub axis: isize,
    /// Positions along the axis.
    pub positions: Vec<usize>,
}

impl IndexSelect {
    /// Selects `positions` along `axis`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::IndexSelect;
    /// assert_eq!(IndexSelect::new(-1, [0]).positions, vec![0]);
    /// ```
    pub fn new(axis: isize, positions: impl Into<Vec<usize>>) -> Self {
        Self {
            axis,
            positions: positions.into(),
        }
    }
}

impl Op for IndexSelect {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand] = x else {
            return Err(Error::Shape);
        };
        y.push(index_select_meta(cx, operand, self.axis, &self.positions)?);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_axis_selection(self, call, self.axis, &self.positions)
    }
}

fn run_axis_selection<O: Op>(
    op: &O,
    call: Call<'_>,
    axis: isize,
    positions: &[usize],
) -> Result<(), Error> {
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
        dispatch_view!(view, run_index_select_typed, axis, positions, target, exec)
    })
}

/// Alias of [`IndexSelect`] with `indices`.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::TakeAxis;
///
/// let x = Tensor::new([3], &[10.0_f64, 20.0, 30.0])?;
/// let op = TakeAxis { axis: 0, indices: vec![1] };
/// let y = apply(&op, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[20.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TakeAxis {
    /// Signed axis.
    pub axis: isize,
    /// Indices along the axis.
    pub indices: Vec<usize>,
}

impl TakeAxis {
    /// Selects `indices` along `axis`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::TakeAxis;
    /// assert_eq!(TakeAxis::new(0, [1]).indices, vec![1]);
    /// ```
    pub fn new(axis: isize, indices: impl Into<Vec<usize>>) -> Self {
        Self {
            axis,
            indices: indices.into(),
        }
    }
}

impl Op for TakeAxis {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand] = x else {
            return Err(Error::Shape);
        };
        y.push(index_select_meta(cx, operand, self.axis, &self.indices)?);
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        run_axis_selection(self, call, self.axis, &self.indices)
    }
}

/// Selects rows (axis 0) by positions.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::TakeRows;
///
/// let x = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])?;
/// let y = apply(&TakeRows { rows: vec![1] }, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[2.0, 4.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TakeRows {
    /// Row positions along axis 0.
    pub rows: Vec<usize>,
}

impl TakeRows {
    /// Selects the listed rows.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::TakeRows;
    /// assert_eq!(TakeRows::new([0]).rows, vec![0]);
    /// ```
    pub fn new(rows: impl Into<Vec<usize>>) -> Self {
        Self { rows: rows.into() }
    }
}

impl Op for TakeRows {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand] = x else {
            return Err(Error::Shape);
        };
        y.push(index_select_meta(cx, operand, 0, &self.rows)?);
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
            dispatch_view!(view, run_index_select_typed, 0, &self.rows, target, exec)
        })
    }
}

/// Selects columns (axis 1) by positions.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::TakeCols;
///
/// let x = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])?;
/// let y = apply(&TakeCols { cols: vec![1] }, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[3.0, 4.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TakeCols {
    /// Column positions along axis 1.
    pub cols: Vec<usize>,
}

impl TakeCols {
    /// Selects the listed columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::TakeCols;
    /// assert_eq!(TakeCols::new([1]).cols, vec![1]);
    /// ```
    pub fn new(cols: impl Into<Vec<usize>>) -> Self {
        Self { cols: cols.into() }
    }
}

impl Op for TakeCols {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand] = x else {
            return Err(Error::Shape);
        };
        y.push(index_select_meta(cx, operand, 1, &self.cols)?);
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
            dispatch_view!(view, run_index_select_typed, 1, &self.cols, target, exec)
        })
    }
}

/// Selects a matrix block by row and column positions.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::TakeBlock;
///
/// let x = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])?;
/// let op = TakeBlock { rows: vec![1], cols: vec![0] };
/// let y = apply(&op, &mut serial(), [&x])?;
/// assert_eq!(y.map()?.host::<f64>()?.data(), &[2.0]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TakeBlock {
    /// Row positions along axis 0.
    pub rows: Vec<usize>,
    /// Column positions along axis 1.
    pub cols: Vec<usize>,
}

impl TakeBlock {
    /// Selects a block by rows and columns.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::TakeBlock;
    /// assert_eq!(TakeBlock::new([0], [1]).cols, vec![1]);
    /// ```
    pub fn new(rows: impl Into<Vec<usize>>, cols: impl Into<Vec<usize>>) -> Self {
        Self {
            rows: rows.into(),
            cols: cols.into(),
        }
    }
}

impl Op for TakeBlock {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand] = x else {
            return Err(Error::Shape);
        };
        let first = index_select_meta(cx, operand, 0, &self.rows)?;
        let second = index_select_meta(cx, &first, 1, &self.cols)?;
        y.push(second);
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
        let first = e.apply(
            &IndexSelect {
                axis: 0,
                positions: self.rows.clone(),
            },
            [prepared.view()],
        )?;
        let view = first.view();
        with_host_exec(&mut e, |exec| {
            dispatch_view!(view, run_index_select_typed, 1, &self.cols, target, exec)
        })
    }
}

/// NumPy `take_along_axis` along one signed axis.
///
/// # Examples
///
/// ```
/// use tenferro_core::{op::apply, tensor::Tensor};
/// use tenferro_cpu::one_route::serial;
/// use tenferro_route_ops::TakeAlongAxis;
///
/// let x = Tensor::new([2, 2], &[1.0_f64, 2.0, 3.0, 4.0])?.into_dyn();
/// let idx = Tensor::new([1, 2], &[1_i64, 0])?.into_dyn();
/// let y = apply(&TakeAlongAxis { axis: 0 }, &mut serial(), [&x, &idx])?;
/// assert_eq!(y.layout().dims(), &[1, 2]);
/// # Ok::<(), tenferro_core::op::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TakeAlongAxis {
    /// Signed axis.
    pub axis: isize,
}

impl TakeAlongAxis {
    /// Takes along `axis` using the matching indices operand.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_route_ops::TakeAlongAxis;
    /// assert_eq!(TakeAlongAxis::new(-1).axis, -1);
    /// ```
    pub const fn new(axis: isize) -> Self {
        Self { axis }
    }
}

impl Op for TakeAlongAxis {
    fn infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        let [operand, indices] = x else {
            return Err(Error::Shape);
        };
        if !builtin(operand.dtype) {
            return Err(Error::Unsupported);
        }
        if !matches!(indices.dtype, DType::I32 | DType::I64) {
            return Err(Error::Unsupported);
        }
        let rank = operand.dims.len();
        let axis = normalize_axis(self.axis, rank)?;
        if indices.dims.len() != rank {
            return Err(Error::Shape);
        }
        for dim in 0..rank {
            if dim == axis {
                continue;
            }
            let index_dim = indices.dims[dim];
            let operand_dim = operand.dims[dim];
            if index_dim.concrete() == Some(1) {
                continue;
            }
            if index_dim.concrete().is_some()
                && operand_dim.concrete().is_some()
                && index_dim != operand_dim
            {
                return Err(Error::Shape);
            }
            cx.same(index_dim, operand_dim)?;
        }
        if operand.dims[axis].concrete() == Some(0)
            && indices.dims[axis]
                .concrete()
                .is_some_and(|extent| extent > 0)
        {
            return Err(Error::Shape);
        }
        let mut dims: Vec<Dim> = operand.dims.iter().copied().collect();
        dims[axis] = indices.dims[axis];
        y.push(Meta::new(operand.dtype, Dims::from(&dims[..])));
        Ok(())
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let [operand, indices] = x else {
            return Err(Error::Shape);
        };
        let [target] = y else {
            return Err(Error::Shape);
        };
        let operand = prepare(&mut e, *operand)?;
        let indices = prepare(&mut e, *indices)?;
        let operand_view = operand.view();
        let index_view = indices.view();
        let axis = normalize_axis(self.axis, operand_view.layout().dims().len())?;
        with_host_exec(&mut e, |exec| {
            dispatch_view!(
                operand_view,
                run_take_along_axis_typed,
                index_view,
                axis,
                target,
                exec
            )
        })
    }
}

fn run_take_along_axis_typed<T: KernelStorageElement + Element>(
    raw: RawStridedRef<'_, T>,
    index_view: View<'_>,
    axis: usize,
    y: &mut Target<'_>,
    exec: Exec<'_>,
) -> Result<(), Error> {
    let index_guard = index_view.map()?;
    let index_values = match index_view.dtype() {
        DType::I64 => {
            let raw_index = index_guard.host::<i64>()?;
            collect_indices(&raw_index, Ok::<i64, Error>)?
        }
        DType::I32 => {
            let raw_index = index_guard.host::<i32>()?;
            collect_indices(&raw_index, |value| Ok(i64::from(value)))?
        }
        _ => return Err(Error::Unsupported),
    };
    let operand_shape = raw.dims();
    let index_shape = index_view.layout().dims();
    let rank = operand_shape.len();
    if index_shape.len() != rank {
        return Err(Error::Shape);
    }
    let batch_dims: Vec<usize> = (0..rank)
        .filter(|&dim| {
            dim == axis || (index_shape[dim] == operand_shape[dim] && operand_shape[dim] != 1)
        })
        .collect();
    let window_dims: Vec<usize> = (0..rank).filter(|dim| !batch_dims.contains(dim)).collect();
    let batch_shape: Vec<usize> = batch_dims.iter().map(|&dim| index_shape[dim]).collect();
    let batch_elems = checked_product(&batch_shape)?;
    let positions: Vec<usize> = (0..batch_dims.len())
        .filter(|&position| batch_dims[position] != axis)
        .collect();
    let components = positions.len() + 1;
    let mut tuple_shape = batch_shape.clone();
    tuple_shape.push(components);
    let mut tuples = vec![0i64; components * batch_elems];
    if batch_elems > 0 {
        tuples[..batch_elems].copy_from_slice(&index_values[..batch_elems]);
        let mut batch_strides = vec![1usize; batch_shape.len()];
        for position in 1..batch_shape.len() {
            batch_strides[position] = batch_strides[position - 1]
                .checked_mul(batch_shape[position - 1])
                .ok_or(Error::Shape)?;
        }
        for (offset, &position) in positions.iter().enumerate() {
            let component = offset + 1;
            let stride = batch_strides[position];
            let extent = batch_shape[position];
            for linear in 0..batch_elems {
                tuples[component * batch_elems + linear] = ((linear / stride) % extent) as i64;
            }
        }
    }
    let mut start_index_map = vec![axis];
    start_index_map.extend(positions.iter().map(|&position| batch_dims[position]));
    let slice_sizes = (0..rank)
        .map(|dim| {
            if batch_dims.contains(&dim) {
                1
            } else {
                operand_shape[dim]
            }
        })
        .collect();
    let config = Gather {
        offset_dims: window_dims,
        collapsed_slice_dims: batch_dims,
        start_index_map,
        index_vector_dim: batch_shape.len(),
        slice_sizes,
    };
    execute_gather_owned(&raw, &tuples, &tuple_shape, &config, y, exec)
}
