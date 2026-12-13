//! Host-owned CPU contraction validation and the non-floating elementwise path.
//!
//! Numerical plans, scheduling and lane selection belong to cpueinsum/tcontract and
//! tlinalg; tenferro keeps only the tensor-semantic checks it owns plus the
//! integer/all-batch elementwise contraction.

use num_complex::{Complex32, Complex64};
use tenferro_tensor::{
    DType, DotGeneralAccumulation, DotGeneralConfig, ShapeMismatch, Tensor, TensorRead, TensorView,
    TensorViewMut, TensorWrite, TypedTensor, ValidationError,
};

use crate::{Error, Result};

const OP: &str = "dot_general";

/// The typed tensor behind a read or write adapter's tensor, or the refusal this module reports.
fn validated_operand<'a, T: tenferro_tensor::TensorScalar>(
    tensor: &'a Tensor,
    op: &'static str,
    message: &'static str,
) -> crate::Result<&'a TypedTensor<T>> {
    tensor.as_typed::<T>().ok_or_else(|| {
        tenferro_cpu_basic::unsupported_dtype_or_disabled(op, tensor.dtype(), message)
    })
}

// A canonical GEMM operand: the caller's compact view or a packed copy.
// INVARIANT: two stack-local values per canonical contraction; boxing the view
// would add a heap allocation to the path this type exists to make cheaper.

fn validate_axis_ranges(axes: &[usize], rank: usize) -> Result<()> {
    for &axis in axes {
        if axis >= rank {
            return Err(Error::axis_out_of_bounds(OP, axis, rank));
        }
    }
    Ok(())
}

fn role_mask(axes: &[usize], rank: usize, role: &'static str) -> Result<Option<u64>> {
    if rank > 64 {
        for (position, &axis) in axes.iter().enumerate() {
            if axes[..position].contains(&axis) {
                return Err(Error::duplicate_axis(OP, axis, role));
            }
        }
        return Ok(None);
    }

    let mut mask = 0_u64;
    for &axis in axes {
        let bit = 1_u64 << axis;
        if mask & bit != 0 {
            return Err(Error::duplicate_axis(OP, axis, role));
        }
        mask |= bit;
    }
    Ok(Some(mask))
}

fn validate_disjoint(
    first: &[usize],
    first_mask: Option<u64>,
    first_role: &'static str,
    second: &[usize],
    second_mask: Option<u64>,
    second_role: &'static str,
) -> Result<()> {
    let overlap = match (first_mask, second_mask) {
        (Some(first), Some(second)) => first & second,
        _ => 0,
    };
    let conflict = if overlap != 0 || first_mask.is_none() {
        first.iter().copied().find(|axis| second.contains(axis))
    } else {
        None
    };
    if let Some(axis) = conflict {
        return Err(Error::validation(
            OP,
            ValidationError::AxisRoleConflict {
                axis,
                first_role,
                second_role,
            },
        ));
    }
    Ok(())
}

pub(crate) fn validate_axis_groups<'a>(
    lhs_rank: usize,
    rhs_rank: usize,
    config: &'a DotGeneralConfig,
) -> Result<ContractionAxes<'a>> {
    validate_axis_ranges(&config.lhs_contracting_dims, lhs_rank)?;
    validate_axis_ranges(&config.rhs_contracting_dims, rhs_rank)?;
    validate_axis_ranges(&config.lhs_batch_dims, lhs_rank)?;
    validate_axis_ranges(&config.rhs_batch_dims, rhs_rank)?;

    let lhs_contracting_mask = role_mask(
        &config.lhs_contracting_dims,
        lhs_rank,
        "lhs_contracting_dims",
    )?;
    let rhs_contracting_mask = role_mask(
        &config.rhs_contracting_dims,
        rhs_rank,
        "rhs_contracting_dims",
    )?;
    let lhs_batch_mask = role_mask(&config.lhs_batch_dims, lhs_rank, "lhs_batch_dims")?;
    let rhs_batch_mask = role_mask(&config.rhs_batch_dims, rhs_rank, "rhs_batch_dims")?;

    validate_disjoint(
        &config.lhs_contracting_dims,
        lhs_contracting_mask,
        "lhs contracting",
        &config.lhs_batch_dims,
        lhs_batch_mask,
        "lhs batch",
    )?;
    validate_disjoint(
        &config.rhs_contracting_dims,
        rhs_contracting_mask,
        "rhs contracting",
        &config.rhs_batch_dims,
        rhs_batch_mask,
        "rhs batch",
    )?;

    if config.lhs_contracting_dims.len() != config.rhs_contracting_dims.len() {
        return Err(Error::invalid_argument(
            OP,
            "dot_general_config",
            format!(
                "lhs/rhs contracting dim counts differ ({} vs {})",
                config.lhs_contracting_dims.len(),
                config.rhs_contracting_dims.len(),
            ),
        ));
    }
    if config.lhs_batch_dims.len() != config.rhs_batch_dims.len() {
        return Err(Error::invalid_argument(
            OP,
            "dot_general_config",
            format!(
                "lhs/rhs batch dim counts differ ({} vs {})",
                config.lhs_batch_dims.len(),
                config.rhs_batch_dims.len(),
            ),
        ));
    }

    Ok(ContractionAxes::new(
        lhs_rank,
        rhs_rank,
        &config.lhs_contracting_dims,
        &config.rhs_contracting_dims,
        &config.lhs_batch_dims,
        &config.rhs_batch_dims,
        lhs_contracting_mask.zip(lhs_batch_mask).map(|(a, b)| a | b),
        rhs_contracting_mask.zip(rhs_batch_mask).map(|(a, b)| a | b),
    ))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ValidatedDotGeneral<'a> {
    // Read only by the axis-role tests; the numerical contract uses the
    // validation itself, not the retained axis description.
    #[allow(dead_code)]
    axes: ContractionAxes<'a>,
    /// The one dtype of both operands, the output and both accumulation scalars.
    dtype: DType,
    #[cfg(test)]
    output_element_count: usize,
}

impl<'a> ValidatedDotGeneral<'a> {
    /// The dtype every checked operand, output and scalar shares.
    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    #[cfg(test)]
    pub(crate) fn axes(&self) -> &ContractionAxes<'a> {
        &self.axes
    }

    #[cfg(test)]
    pub(crate) fn output_element_count(&self) -> usize {
        self.output_element_count
    }
}

fn validate_paired_extents(
    lhs: &TensorRead<'_>,
    rhs: &TensorRead<'_>,
    axes: &ContractionAxes<'_>,
) -> Result<()> {
    for (lhs_axis, rhs_axis) in axes.contracting_pairs().chain(axes.batch_pairs()) {
        if lhs.shape()[lhs_axis] != rhs.shape()[rhs_axis] {
            return Err(Error::validation(
                OP,
                ShapeMismatch::ContractedDimensions {
                    lhs_axis,
                    lhs_size: lhs.shape()[lhs_axis],
                    rhs_axis,
                    rhs_size: rhs.shape()[rhs_axis],
                }
                .into(),
            ));
        }
    }
    Ok(())
}

fn expected_output_shape(
    lhs: &TensorRead<'_>,
    rhs: &TensorRead<'_>,
    axes: &ContractionAxes<'_>,
) -> Vec<usize> {
    axes.lhs_free_axes()
        .map(|axis| lhs.shape()[axis])
        .chain(axes.rhs_free_axes().map(|axis| rhs.shape()[axis]))
        .chain(
            axes.batch_pairs()
                .map(|(lhs_axis, _)| lhs.shape()[lhs_axis]),
        )
        .collect()
}

fn output_shape_matches(
    lhs: &TensorRead<'_>,
    rhs: &TensorRead<'_>,
    output: &TensorWrite<'_>,
    axes: &ContractionAxes<'_>,
) -> Result<()> {
    let expected_rank =
        axes.lhs_free_axes().count() + axes.rhs_free_axes().count() + axes.batch_pairs().len();
    let mut actual = output.shape().iter().copied();
    let matches = output.shape().len() == expected_rank
        && axes
            .lhs_free_axes()
            .map(|axis| lhs.shape()[axis])
            .chain(axes.rhs_free_axes().map(|axis| rhs.shape()[axis]))
            .chain(
                axes.batch_pairs()
                    .map(|(lhs_axis, _)| lhs.shape()[lhs_axis]),
            )
            .all(|expected| actual.next() == Some(expected));
    if matches {
        return Ok(());
    }

    Err(Error::validation(
        OP,
        ShapeMismatch::ExpectedActual {
            expected: expected_output_shape(lhs, rhs, axes).into_iter().collect(),
            actual: output.shape().iter().copied().collect(),
        }
        .into(),
    ))
}

fn layout_overflow() -> Error {
    Error::validation(OP, ValidationError::IntegerOverflow)
}

pub(crate) fn validate_layout_metadata(
    role: &'static str,
    shape: &[usize],
    strides: &[isize],
    offset: isize,
    storage_len: usize,
) -> Result<usize> {
    if shape.len() != strides.len() {
        return Err(Error::validation(
            OP,
            ValidationError::RankMismatch {
                expected: shape.len(),
                actual: strides.len(),
            },
        ));
    }
    let element_count = tenferro_tensor::validate::checked_shape_product(OP, role, shape)?;

    if shape.contains(&0) {
        let offset = usize::try_from(offset).map_err(|_| {
            Error::invalid_argument(OP, role, "minimum reachable offset is negative")
        })?;
        if offset > storage_len {
            return Err(Error::validation(OP, ValidationError::ViewOutOfBounds));
        }
        return Ok(element_count);
    }

    let mut minimum = offset;
    let mut maximum = offset;
    for (&extent, &stride) in shape.iter().zip(strides) {
        let steps = isize::try_from(extent - 1).map_err(|_| layout_overflow())?;
        let end = stride.checked_mul(steps).ok_or_else(layout_overflow)?;
        let (axis_minimum, axis_maximum) = if end < 0 { (end, 0) } else { (0, end) };
        minimum = minimum
            .checked_add(axis_minimum)
            .ok_or_else(layout_overflow)?;
        maximum = maximum
            .checked_add(axis_maximum)
            .ok_or_else(layout_overflow)?;
    }
    let minimum = usize::try_from(minimum)
        .map_err(|_| Error::invalid_argument(OP, role, "minimum reachable offset is negative"))?;
    let maximum = usize::try_from(maximum)
        .map_err(|_| Error::invalid_argument(OP, role, "maximum reachable offset is negative"))?;
    if minimum > maximum || maximum >= storage_len {
        return Err(Error::validation(OP, ValidationError::ViewOutOfBounds));
    }
    Ok(element_count)
}

macro_rules! validate_owned_layout {
    ($tensor:expr, $role:expr) => {{
        let tensor = $tensor;
        if tensor.backend_buffer().is_some() {
            return Err(crate::cpu_backend_buffer_error(OP));
        }
        // INVARIANT: an owned tensor's layout is compact column-major at offset
        // zero by construction, so the only reachable-range fact to check is
        // that its storage holds every logical element.
        let storage_len = tensor.host_data()?.len();
        let element_count =
            tenferro_tensor::validate::checked_shape_product(OP, $role, tensor.shape())?;
        if element_count > storage_len {
            return Err(Error::validation(OP, ValidationError::ViewOutOfBounds));
        }
        Ok(element_count)
    }};
}

macro_rules! validate_read_view_layout {
    ($view:expr, $role:expr) => {{
        let view = $view;
        let storage_len = view.host_storage()?.len();
        validate_layout_metadata(
            $role,
            view.shape(),
            view.strides(),
            view.offset(),
            storage_len,
        )
    }};
}

macro_rules! validate_write_view_layout {
    ($view:expr, $role:expr) => {{
        let view = $view;
        let storage_len = view.host_storage()?.len();
        validate_layout_metadata(
            $role,
            view.shape(),
            view.strides(),
            view.offset(),
            storage_len,
        )
    }};
}

/// The owned-operand layout table shared by the read and write validators.
///
/// Each arm reads the typed tensor its own dtype guard already selected, so
/// `validated_operand`'s refusal cannot fire from inside an arm. Keeping the table in one
/// macro means both validators share one covered definition instead of two hand-written
/// tables whose per-dtype lines differ only by the operation name and message.
macro_rules! validate_owned_layout_table {
    ($tensor:expr, $op:expr, $message:expr, $role:expr) => {
        match $tensor.dtype() {
            // A caller-owned payload is not a runtime operand.
            DType::External(type_id) => Err(tenferro_cpu_basic::unsupported_dtype_or_disabled(
                $op,
                DType::External(type_id),
                $message,
            )),
            #[cfg(feature = "dtype-f32")]
            DType::F32 => {
                validate_owned_layout!(validated_operand::<f32>($tensor, $op, $message)?, $role)
            }
            #[cfg(feature = "dtype-f64")]
            DType::F64 => {
                validate_owned_layout!(validated_operand::<f64>($tensor, $op, $message)?, $role)
            }
            #[cfg(feature = "dtype-i32")]
            DType::I32 => {
                validate_owned_layout!(validated_operand::<i32>($tensor, $op, $message)?, $role)
            }
            #[cfg(feature = "dtype-i64")]
            DType::I64 => {
                validate_owned_layout!(validated_operand::<i64>($tensor, $op, $message)?, $role)
            }
            #[cfg(feature = "dtype-bool")]
            DType::Bool => {
                validate_owned_layout!(validated_operand::<bool>($tensor, $op, $message)?, $role)
            }
            #[cfg(feature = "dtype-c32")]
            DType::C32 => validate_owned_layout!(
                validated_operand::<Complex32>($tensor, $op, $message)?,
                $role
            ),
            #[cfg(feature = "dtype-c64")]
            DType::C64 => validate_owned_layout!(
                validated_operand::<Complex64>($tensor, $op, $message)?,
                $role
            ),
            #[allow(unreachable_patterns)]
            other => Err(tenferro_cpu_basic::dtype_disabled(
                "validate_layout_metadata",
                other,
            )),
        }
    };
}

fn validate_read_layout(tensor: &TensorRead<'_>, role: &'static str) -> Result<usize> {
    match tensor {
        TensorRead::Tensor(tensor) => validate_owned_layout_table!(
            tensor,
            "validate_read_layout",
            "an externally defined payload is not a runtime operand",
            role
        ),
        TensorRead::View(view) => match view {
            #[cfg(feature = "dtype-f32")]
            TensorView::F32(view) => validate_read_view_layout!(view, role),
            #[cfg(feature = "dtype-f64")]
            TensorView::F64(view) => validate_read_view_layout!(view, role),
            #[cfg(feature = "dtype-i32")]
            TensorView::I32(view) => validate_read_view_layout!(view, role),
            #[cfg(feature = "dtype-i64")]
            TensorView::I64(view) => validate_read_view_layout!(view, role),
            #[cfg(feature = "dtype-bool")]
            TensorView::Bool(view) => validate_read_view_layout!(view, role),
            #[cfg(feature = "dtype-c32")]
            TensorView::C32(view) => validate_read_view_layout!(view, role),
            #[cfg(feature = "dtype-c64")]
            TensorView::C64(view) => validate_read_view_layout!(view, role),
            #[allow(unreachable_patterns)]
            other => Err(tenferro_cpu_basic::dtype_disabled(
                "validate_read_layout",
                other.dtype(),
            )),
        },
    }
}

fn validate_write_layout(tensor: &TensorWrite<'_>, role: &'static str) -> Result<usize> {
    match tensor {
        TensorWrite::Tensor(tensor) => validate_owned_layout_table!(
            tensor,
            "validate_write_layout",
            "an externally defined payload is not a runtime destination",
            role
        ),
        TensorWrite::View(view) => match view {
            #[cfg(feature = "dtype-f32")]
            TensorViewMut::F32(view) => validate_write_view_layout!(view, role),
            #[cfg(feature = "dtype-f64")]
            TensorViewMut::F64(view) => validate_write_view_layout!(view, role),
            #[cfg(feature = "dtype-i32")]
            TensorViewMut::I32(view) => validate_write_view_layout!(view, role),
            #[cfg(feature = "dtype-i64")]
            TensorViewMut::I64(view) => validate_write_view_layout!(view, role),
            #[cfg(feature = "dtype-bool")]
            TensorViewMut::Bool(view) => validate_write_view_layout!(view, role),
            #[cfg(feature = "dtype-c32")]
            TensorViewMut::C32(view) => validate_write_view_layout!(view, role),
            #[cfg(feature = "dtype-c64")]
            TensorViewMut::C64(view) => validate_write_view_layout!(view, role),
            #[allow(unreachable_patterns)]
            other => Err(tenferro_cpu_basic::dtype_disabled(
                "validate_write_layout",
                other.dtype(),
            )),
        },
    }
}

/// Check that a read operand's payload is host memory the CPU engine can address.
///
/// An extension that runs its own CPU kernel on [`TensorRead`] operands calls
/// this before it reads them, so it applies the same admission rule as the
/// built-in CPU operations: the payload decides, never the placement label.
/// A tensor whose storage is a backend (device) buffer is rejected with a
/// runtime-state error naming `op` and `role`; nothing is transferred or
/// synchronized, so the caller must download the operand to host first.
///
/// `op` names the operation in the error (for example `"CPU einsum"`) and
/// `role` names the operand (for example `"input"` or `"lhs"`).
///
/// # Errors
///
/// Returns [`tenferro_tensor::Error::RuntimeState`] with `op` set to `op`
/// when the payload of `read` is not host memory (a backend buffer); the
/// message names `role` and asks for a download to host. A host payload
/// (owned tensor or host view) never fails.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::validate_cpu_host_read;
/// use tenferro_tensor::{
///     BackendStorageHandle, MemoryKind, Placement, StorageBuffer, Tensor, TensorRead,
///     TypedTensor,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let host = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
/// validate_cpu_host_read("my op", "input", &TensorRead::from_tensor(&host))?;
///
/// // A tensor whose payload is a backend buffer is refused, whatever it is labelled.
/// let device = Tensor::from_typed(TypedTensor::<f64>::from_buffer_col_major(
///     vec![2],
///     StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(1, 2))),
///     Placement { memory_kind: MemoryKind::Device, device: None, cpu_affinity: None },
/// )?);
/// let err = validate_cpu_host_read("my op", "input", &TensorRead::from_tensor(&device))
///     .unwrap_err();
/// assert!(err.to_string().contains("host placement"));
/// # Ok(())
/// # }
/// ```
pub fn validate_cpu_host_read(
    op: &'static str,
    role: &'static str,
    read: &TensorRead<'_>,
) -> tenferro_tensor::Result<()> {
    crate::structural::validate_cpu_host_read(op, role, read)
}

/// Check that a write operand's payload is host memory the CPU engine can address.
///
/// The write-side counterpart of [`validate_cpu_host_read`]: an extension
/// that writes its CPU result into a caller-supplied [`TensorWrite`] calls this
/// before writing. The same rule applies: a backend (device) payload is
/// rejected, and nothing is transferred or synchronized.
///
/// # Errors
///
/// Returns [`tenferro_tensor::Error::RuntimeState`] with `op` set to `op`
/// when the payload of `out` is not host memory (a backend buffer); the
/// message names `role` and asks for a download to host. A host payload
/// (owned tensor or host view) never fails.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::validate_cpu_host_write;
/// use tenferro_tensor::{
///     BackendStorageHandle, MemoryKind, Placement, StorageBuffer, Tensor, TensorWrite,
///     TypedTensor,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut host = Tensor::from_vec_col_major(vec![2], vec![0.0_f64; 2])?;
/// validate_cpu_host_write("my op", "output", &TensorWrite::from_tensor(&mut host))?;
///
/// let mut device = Tensor::from_typed(TypedTensor::<f64>::from_buffer_col_major(
///     vec![2],
///     StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(1, 2))),
///     Placement { memory_kind: MemoryKind::Device, device: None, cpu_affinity: None },
/// )?);
/// let err = validate_cpu_host_write("my op", "output", &TensorWrite::from_tensor(&mut device))
///     .unwrap_err();
/// assert!(err.to_string().contains("output host placement"));
/// # Ok(())
/// # }
/// ```
pub fn validate_cpu_host_write(
    op: &'static str,
    role: &'static str,
    out: &TensorWrite<'_>,
) -> tenferro_tensor::Result<()> {
    crate::structural::validate_cpu_host_write(op, role, out)
}

/// Validate host operands and axis groups for an allocating contraction,
/// before any output storage exists.
pub(crate) fn validate_dot_operands(
    lhs: &TensorRead<'_>,
    rhs: &TensorRead<'_>,
    config: &DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
) -> Result<()> {
    crate::structural::validate_cpu_host_read(OP, "lhs", lhs)?;
    crate::structural::validate_cpu_host_read(OP, "rhs", rhs)?;
    if accumulation.alpha.dtype() != lhs.dtype() || accumulation.beta.dtype() != lhs.dtype() {
        return Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
            OP,
            lhs.dtype(),
            accumulation.alpha.dtype(),
        ));
    }
    validate_read_layout(lhs, "lhs")?;
    validate_read_layout(rhs, "rhs")?;
    let axes = validate_axis_groups(lhs.shape().len(), rhs.shape().len(), config)?;
    validate_paired_extents(lhs, rhs, &axes)
}

pub(crate) fn validate_dot_general<'a>(
    lhs: &TensorRead<'_>,
    rhs: &TensorRead<'_>,
    output: &TensorWrite<'_>,
    config: &'a DotGeneralConfig,
    accumulation: DotGeneralAccumulation,
) -> Result<ValidatedDotGeneral<'a>> {
    if lhs.dtype() != rhs.dtype() {
        return Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
            OP,
            lhs.dtype(),
            rhs.dtype(),
        ));
    }
    if output.dtype() != lhs.dtype() {
        return Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
            OP,
            output.dtype(),
            lhs.dtype(),
        ));
    }
    if accumulation.alpha.dtype() != lhs.dtype() {
        return Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
            OP,
            lhs.dtype(),
            accumulation.alpha.dtype(),
        ));
    }
    if accumulation.beta.dtype() != lhs.dtype() {
        return Err(tenferro_cpu_basic::dtype_mismatch_or_disabled(
            OP,
            lhs.dtype(),
            accumulation.beta.dtype(),
        ));
    }

    crate::structural::validate_cpu_host_read(OP, "lhs", lhs)?;
    crate::structural::validate_cpu_host_read(OP, "rhs", rhs)?;
    crate::structural::validate_cpu_host_write(OP, "output", output)?;
    validate_read_layout(lhs, "lhs")?;
    validate_read_layout(rhs, "rhs")?;
    // The element count only feeds a test accessor; the validation is the point.
    let _output_element_count = validate_write_layout(output, "output")?;

    let axes = validate_axis_groups(lhs.shape().len(), rhs.shape().len(), config)?;
    validate_paired_extents(lhs, rhs, &axes)?;
    output_shape_matches(lhs, rhs, output, &axes)?;

    Ok(ValidatedDotGeneral {
        axes,
        dtype: lhs.dtype(),
        #[cfg(test)]
        output_element_count: _output_element_count,
    })
}

/// Validated contraction-axis roles, borrowed from the caller's config.
///
/// This is the host-side description of `dot_general`'s axis groups; the lower
/// numerical libraries never see it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ContractionAxes<'a> {
    lhs_rank: usize,
    rhs_rank: usize,
    lhs_contracting: &'a [usize],
    rhs_contracting: &'a [usize],
    lhs_batch: &'a [usize],
    rhs_batch: &'a [usize],
    lhs_role_mask: Option<u64>,
    rhs_role_mask: Option<u64>,
}

impl<'a> ContractionAxes<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        lhs_rank: usize,
        rhs_rank: usize,
        lhs_contracting: &'a [usize],
        rhs_contracting: &'a [usize],
        lhs_batch: &'a [usize],
        rhs_batch: &'a [usize],
        lhs_role_mask: Option<u64>,
        rhs_role_mask: Option<u64>,
    ) -> Self {
        Self {
            lhs_rank,
            rhs_rank,
            lhs_contracting,
            rhs_contracting,
            lhs_batch,
            rhs_batch,
            lhs_role_mask,
            rhs_role_mask,
        }
    }

    fn contracting_pairs(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        self.lhs_contracting
            .iter()
            .copied()
            .zip(self.rhs_contracting.iter().copied())
    }

    fn batch_pairs(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        self.lhs_batch
            .iter()
            .copied()
            .zip(self.rhs_batch.iter().copied())
    }

    fn lhs_free_axes(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.lhs_rank).filter(move |&axis| !self.lhs_axis_has_role(axis))
    }

    fn rhs_free_axes(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.rhs_rank).filter(move |&axis| !self.rhs_axis_has_role(axis))
    }

    fn lhs_axis_has_role(&self, axis: usize) -> bool {
        self.lhs_role_mask.map_or_else(
            || self.lhs_contracting.contains(&axis) || self.lhs_batch.contains(&axis),
            |mask| mask & (1_u64 << axis) != 0,
        )
    }

    fn rhs_axis_has_role(&self, axis: usize) -> bool {
        self.rhs_role_mask.map_or_else(
            || self.rhs_contracting.contains(&axis) || self.rhs_batch.contains(&axis),
            |mask| mask & (1_u64 << axis) != 0,
        )
    }
}

#[cfg(test)]
mod tests;
