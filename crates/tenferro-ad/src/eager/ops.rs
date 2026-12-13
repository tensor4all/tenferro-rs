use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;

use computegraph::GraphOperation;
use tenferro_ops::broadcast::{
    broadcast_error_to_validation, broadcast_in_dim_extent_error, broadcast_input_plan,
    broadcast_shape, broadcast_shapes,
};
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_tensor::{SliceConfig, TensorRead};

use crate::eager::{
    eager_capture_active, eager_grad_recording_enabled, eager_op_profile_start,
    maybe_print_eager_op_profile, record_eager_op_profile, record_eager_outputs_in_session,
    record_eager_retained_outputs_in_session, AdValueRecord, EagerSession, EagerTensor,
};
use crate::eager_exec::exec_standard_op_on_tensor_reads_with_session;
use crate::error::{Error, Result};
use tenferro_runtime::ad_support::RetainedValue;

/// Whether an untracked fast path may skip AD recording for `tensors`.
///
/// Mirrors the eligibility test in [`EagerTensor::nary_op_in_session`]: a fused
/// kernel may run directly only when no gradient or semantic-trace recording
/// would be lost. Tracked operands, or active semantic capture, keep the
/// recorded primitive path.
pub(super) fn untracked_fast_path_allowed(tensors: &[&EagerTensor]) -> bool {
    !eager_grad_recording_enabled()
        || (!eager_capture_active() && !tensors.iter().any(|tensor| tensor.requires_grad))
}

/// Whether `read` lives on a GPU, where the elementwise entries read a zero-stride view in place.
fn gpu_resident(read: &tenferro_tensor::TensorRead<'_>) -> bool {
    matches!(
        read.placement().device.as_ref().map(|device| &device.kind),
        Some(tenferro_tensor::DeviceKind::Gpu(_))
    )
}

/// `read` broadcast to `shape` as a zero-stride view, its axes aligned with the trailing axes of
/// `shape` (the eager surface's implicit-broadcast rule).
pub(super) fn trailing_broadcast_view<'a>(
    read: tenferro_tensor::TensorRead<'a>,
    shape: &[usize],
) -> Result<tenferro_tensor::TensorRead<'a>> {
    if read.shape() == shape {
        return Ok(read);
    }
    let offset = shape.len().saturating_sub(read.shape().len());
    let dims: Vec<usize> = (0..read.shape().len()).map(|axis| axis + offset).collect();
    read.broadcast_in_dim_view(shape, &dims)
        .map_err(Error::TensorRuntime)
}

/// Whether an untracked op over `tensors` may read broadcast operands as zero-stride views.
///
/// Only with no gradient or semantic recording to keep (the untracked fast path), and only on a
/// GPU: the CUDA elementwise entries read such a view in place, so the operation runs without the
/// explicit eager `broadcast_in_dim`, which duplicates its base (#2701). Other engines keep the
/// recorded broadcast.
pub(super) fn broadcast_views_allowed(tensors: &[&EagerTensor]) -> bool {
    untracked_fast_path_allowed(tensors)
        && tensors
            .iter()
            .all(|tensor| gpu_resident(&tensor.tensor_read()))
}

impl EagerTensor {
    /// Run `op` untracked on `reads` and bind its single output to `ctx`.
    pub(super) fn untracked_op_on_reads(
        ctx: Arc<crate::eager::EagerRuntime>,
        op: &StdTensorOp,
        reads: &[TensorRead<'_>],
        session: &mut dyn tenferro_tensor::Engine,
    ) -> Result<Self> {
        let output = exec_standard_op_on_tensor_reads_with_session(op, reads, session)?;
        Self::new_untracked_result(ctx, output)
    }
}

/// An untracked elementwise op whose operands differ in shape, read through zero-stride views
/// instead of explicit eager broadcasts, or `None` when the recorded path must run.
pub(super) fn untracked_broadcast_op(
    name: &'static str,
    tensors: &[&EagerTensor],
    op: &StdTensorOp,
    session: &mut dyn tenferro_tensor::Engine,
) -> Result<Option<EagerTensor>> {
    let Some(first) = tensors.first() else {
        return Ok(None);
    };
    if tensors.iter().all(|tensor| tensor.shape() == first.shape())
        || !broadcast_views_allowed(tensors)
    {
        return Ok(None);
    }
    for tensor in &tensors[1..] {
        ensure_same_context(first, tensor)?;
    }
    let shape = broadcast_shapes(tensors.iter().map(|tensor| tensor.shape()))
        .map_err(|err| broadcast_error(name, err))?;
    match tensors {
        [a, b] => {
            let reads = [
                trailing_broadcast_view(a.tensor_read(), &shape)?,
                trailing_broadcast_view(b.tensor_read(), &shape)?,
            ];
            EagerTensor::untracked_op_on_reads(Arc::clone(&first.ctx), op, &reads, session)
                .map(Some)
        }
        [a, b, c] => {
            let reads = [
                trailing_broadcast_view(a.tensor_read(), &shape)?,
                trailing_broadcast_view(b.tensor_read(), &shape)?,
                trailing_broadcast_view(c.tensor_read(), &shape)?,
            ];
            EagerTensor::untracked_op_on_reads(Arc::clone(&first.ctx), op, &reads, session)
                .map(Some)
        }
        _ => {
            let reads = tensors
                .iter()
                .map(|tensor| trailing_broadcast_view(tensor.tensor_read(), &shape))
                .collect::<Result<Vec<_>>>()?;
            EagerTensor::untracked_op_on_reads(Arc::clone(&first.ctx), op, &reads, session)
                .map(Some)
        }
    }
}

pub(super) fn broadcast_binary_in_session<'a>(
    op: &'static str,
    lhs: &'a EagerTensor,
    rhs: &'a EagerTensor,
    session: &mut EagerSession<'_>,
) -> Result<(Cow<'a, EagerTensor>, Cow<'a, EagerTensor>)> {
    ensure_same_context(lhs, rhs)?;
    // The equal-shape case is what a decode loop hits, and it needs neither a
    // broadcast plan nor a clone of either operand: the caller only reads them.
    // Returning borrows keeps two `EagerTensor` clones (each bumping several
    // `Arc`s) and one shape `Vec` out of every decode-sized op (#2079).
    if lhs.shape() == rhs.shape() {
        return Ok((Cow::Borrowed(lhs), Cow::Borrowed(rhs)));
    }
    let shape =
        broadcast_shape(lhs.shape(), rhs.shape()).map_err(|err| broadcast_error(op, err))?;
    Ok((
        Cow::Owned(broadcast_to_in_session(op, lhs, &shape, session)?),
        Cow::Owned(broadcast_to_in_session(op, rhs, &shape, session)?),
    ))
}

pub(super) fn broadcast_ternary_in_session<'a>(
    op: &'static str,
    first: &'a EagerTensor,
    second: &'a EagerTensor,
    third: &'a EagerTensor,
    session: &mut EagerSession<'_>,
) -> Result<(
    Cow<'a, EagerTensor>,
    Cow<'a, EagerTensor>,
    Cow<'a, EagerTensor>,
)> {
    ensure_same_context(first, second)?;
    ensure_same_context(first, third)?;
    // Match `broadcast_binary_in_session`: equal-shape ternary ops (`where_select`,
    // `clamp`) borrow all three operands without computing a broadcast shape or
    // cloning three eager handles (#2635).
    if first.shape() == second.shape() && first.shape() == third.shape() {
        return Ok((
            Cow::Borrowed(first),
            Cow::Borrowed(second),
            Cow::Borrowed(third),
        ));
    }
    let shape = broadcast_shapes([first.shape(), second.shape(), third.shape()])
        .map_err(|err| broadcast_error(op, err))?;
    Ok((
        Cow::Owned(broadcast_to_in_session(op, first, &shape, session)?),
        Cow::Owned(broadcast_to_in_session(op, second, &shape, session)?),
        Cow::Owned(broadcast_to_in_session(op, third, &shape, session)?),
    ))
}

fn broadcast_to_in_session(
    op: &'static str,
    input: &EagerTensor,
    shape: &[usize],
    session: &mut EagerSession<'_>,
) -> Result<EagerTensor> {
    if input.shape() == shape {
        return Ok(input.clone());
    }
    let plan =
        broadcast_input_plan(input.shape(), shape).map_err(|err| broadcast_error(op, err))?;
    let source = if plan.source_shape == input.shape() {
        input.clone()
    } else {
        session.reshape(input, &plan.source_shape)?
    };
    session.broadcast_in_dim(&source, shape, &plan.dims)
}

fn broadcast_error(op: &'static str, err: tenferro_ops::broadcast::BroadcastError) -> Error {
    tenferro_tensor::Error::validation(op, broadcast_error_to_validation(err)).into()
}

fn ensure_same_context(lhs: &EagerTensor, rhs: &EagerTensor) -> Result<()> {
    if !lhs.same_context(rhs) {
        return Err(Error::ContextMismatch {
            lhs: lhs.ctx_id(),
            rhs: rhs.ctx_id(),
        });
    }
    Ok(())
}

impl EagerTensor {
    pub(super) fn reduce_sum_in_session(
        &self,
        axes: Option<&[usize]>,
        session: &mut dyn tenferro_tensor::Engine,
    ) -> Result<Self> {
        let axes = axes.map_or_else(|| (0..self.shape().len()).collect(), <[usize]>::to_vec);
        validate_eager_axes("EagerTensor::reduce_sum", self.shape().len(), &axes)?;
        Self::nary_op_in_session(&[self], StdTensorOp::ReduceSum { axes }, session)
    }

    pub(super) fn transpose_in_session(
        &self,
        perm: &[usize],
        session: &mut dyn tenferro_tensor::Engine,
    ) -> Result<Self> {
        // A transpose is a new layout over the same retained container, so the
        // source is shared rather than copied (tenferro-rs#2779 item 2).
        let value = self.shared_view(|record| record.transpose(perm))?;
        Self::nary_retained_op_in_session(
            &[self],
            StdTensorOp::Transpose {
                perm: perm.to_vec(),
            },
            value,
            session,
        )
    }

    pub(super) fn reshape_in_session(
        &self,
        shape: &[usize],
        session: &mut dyn tenferro_tensor::Engine,
    ) -> Result<Self> {
        let op = StdTensorOp::Reshape {
            to_shape: DimExpr::from_concrete(shape),
        };
        // A reshape the retained layout can express is a new layout over the
        // same container; any other reshape runs the op, which is the explicit
        // materialization boundary (tenferro-rs#2779 item 2).
        if let Ok(value) = self.shared_view(|record| record.reshape(shape)) {
            return Self::nary_retained_op_in_session(&[self], op, value, session);
        }
        Self::nary_op_in_session(&[self], op, session)
    }

    pub(super) fn slice_in_session(
        &self,
        config: SliceConfig,
        session: &mut dyn tenferro_tensor::Engine,
    ) -> Result<Self> {
        // A slice is a new layout over the same retained container, so no
        // elements are copied (tenferro-rs#2779 item 2).
        let value = self.shared_view(|record| record.slice(&config))?;
        Self::nary_retained_op_in_session(&[self], StdTensorOp::Slice(config), value, session)
    }

    pub(super) fn broadcast_in_dim_in_session(
        &self,
        shape: &[usize],
        dims: &[usize],
        session: &mut dyn tenferro_tensor::Engine,
    ) -> Result<Self> {
        if let Some(error) = broadcast_in_dim_extent_error(self.shape(), shape, dims) {
            return Err(broadcast_error("EagerTensor::broadcast_in_dim", error));
        }
        let op = StdTensorOp::BroadcastInDim {
            shape: DimExpr::from_concrete(shape),
            dims: dims.to_vec(),
        };
        // A broadcast is a stride-0 layout over the same retained container, so
        // no elements are copied (tenferro-rs#2779 item 2).
        let value = self.shared_view(|record| record.broadcast_in_dim(shape, dims))?;
        Self::nary_retained_op_in_session(&[self], op, value, session)
    }

    /// Present this value's retained container through one structural layout.
    ///
    /// The result shares the same retained container, so no elements are copied
    /// (tenferro-rs#2779 item 2). `build` receives the record and returns the
    /// shared view, or the typed refusal when the retained layout cannot express
    /// it.
    fn shared_view(
        &self,
        build: impl FnOnce(&AdValueRecord) -> Result<RetainedValue>,
    ) -> Result<RetainedValue> {
        build(self.retained_record())
    }

    pub(super) fn nary_retained_op_in_session(
        tensors: &[&Self],
        op: StdTensorOp,
        value: RetainedValue,
        session: &mut dyn tenferro_tensor::Engine,
    ) -> Result<Self> {
        let Some(first) = tensors.first() else {
            return Err(empty_nary_input_error(&op));
        };
        let ctx = Arc::clone(&first.ctx);
        for tensor in tensors.iter().skip(1) {
            if !first.same_context(tensor) {
                return Err(Error::ContextMismatch {
                    lhs: first.ctx_id(),
                    rhs: tensor.ctx_id(),
                });
            }
        }

        if !eager_grad_recording_enabled()
            || (!eager_capture_active() && !tensors.iter().any(|tensor| tensor.requires_grad))
        {
            return Ok(Self::new_untracked_retained_result(ctx, value));
        }

        let value = Arc::new(value);
        let mut recorded = record_eager_retained_outputs_in_session(
            &op,
            &[value.layout()],
            &[value.dtype()],
            tensors,
            session,
        )?;
        let trace = recorded.traces.pop().ok_or_else(|| {
            Error::Internal(format!("expected one eager trace for {:?}, got 0", op))
        })?;
        let semantic = recorded.semantic_values.pop().flatten();

        let result = Self::new_result_retained(
            ctx,
            trace.key,
            value,
            trace.requires_grad,
            trace.trace,
            semantic,
        )?;
        crate::eager::finish_residuals(&op, tensors, &[&result])?;
        Ok(result)
    }

    pub(super) fn nary_op_in_session(
        tensors: &[&Self],
        op: StdTensorOp,
        session: &mut dyn tenferro_tensor::Engine,
    ) -> Result<Self> {
        let total_started = eager_op_profile_start();
        let profile = total_started.is_some();
        let Some(first) = tensors.first() else {
            return Err(empty_nary_input_error(&op));
        };
        let expected = op.input_count();
        if tensors.len() != expected {
            return Err(wrong_nary_input_count_error(&op, expected, tensors.len()));
        }

        let ctx = Arc::clone(&first.ctx);
        profile_section_if(profile, "nary_op.context_check", || -> Result<()> {
            for tensor in tensors.iter().skip(1) {
                if !first.same_context(tensor) {
                    return Err(Error::ContextMismatch {
                        lhs: first.ctx_id(),
                        rhs: tensor.ctx_id(),
                    });
                }
            }
            Ok(())
        })?;

        let any_requires_grad = profile_section_if(profile, "nary_op.requires_grad_scan", || {
            eager_grad_recording_enabled()
                && (eager_capture_active() || tensors.iter().any(|tensor| tensor.requires_grad))
        });
        if !any_requires_grad {
            let output = with_collected_reads(
                tensors,
                profile,
                "nary_op.exec_single_output_read",
                |input_reads| {
                    exec_standard_op_on_tensor_reads_with_session(&op, input_reads, session)
                },
            )?;
            let result = profile_section_if(profile, "nary_op.new_untracked_result", || {
                Self::new_untracked_result(ctx, output)
            });
            if let Some(total_started) = total_started {
                record_eager_op_profile("nary_op.total", total_started.elapsed());
                maybe_print_eager_op_profile();
            }
            return result;
        }

        // Tracked ops read their inputs in place, like the untracked path: eager
        // values are immutable, residuals retain `Arc<AdValueRecord>` and never
        // these borrows, so a copy would guard nothing (tenferro-rs#2778).
        let output = with_collected_reads(
            tensors,
            profile,
            "nary_op.exec_single_output",
            |input_reads| exec_standard_op_on_tensor_reads_with_session(&op, input_reads, session),
        )?;

        let outputs = [&output];
        let mut recorded = profile_section_if(profile, "nary_op.record_outputs", || {
            record_eager_outputs_in_session(&op, &outputs, tensors, session)
        })?;
        let trace = recorded.traces.pop().ok_or_else(|| {
            Error::Internal(format!("expected one eager trace for {:?}, got 0", op))
        })?;
        let semantic = recorded.semantic_values.pop().flatten();

        let result = profile_section_if(profile, "nary_op.new_tracked_result", || {
            Self::new_result_with_semantic(
                ctx,
                trace.key,
                output,
                trace.requires_grad,
                trace.trace,
                semantic,
            )
        })?;
        crate::eager::finish_residuals(&op, tensors, &[&result])?;
        if let Some(total_started) = total_started {
            record_eager_op_profile("nary_op.total", total_started.elapsed());
            maybe_print_eager_op_profile();
        }
        Ok(result)
    }
}

#[inline]
fn profile_section_if<T>(profile: bool, section: &'static str, f: impl FnOnce() -> T) -> T {
    if !profile {
        return f();
    }
    let started = Instant::now();
    let result = f();
    record_eager_op_profile(section, started.elapsed());
    result
}

/// Collect `TensorRead` handles on the stack for arity 1–3, falling back to a
/// `Vec` only for wider variadic ops (`Concatenate` with >3 inputs).
#[inline]
fn with_collected_reads<'a, R>(
    tensors: &'a [&'a EagerTensor],
    profile: bool,
    exec_section: &'static str,
    f: impl FnOnce(&[TensorRead<'a>]) -> R,
) -> R {
    let collect_started = profile.then(Instant::now);
    match tensors {
        [a] => {
            let reads = [a.tensor_read()];
            if let Some(started) = collect_started {
                record_eager_op_profile("nary_op.collect_input_reads", started.elapsed());
            }
            profile_section_if(profile, exec_section, || f(&reads))
        }
        [a, b] => {
            let reads = [a.tensor_read(), b.tensor_read()];
            if let Some(started) = collect_started {
                record_eager_op_profile("nary_op.collect_input_reads", started.elapsed());
            }
            profile_section_if(profile, exec_section, || f(&reads))
        }
        [a, b, c] => {
            let reads = [a.tensor_read(), b.tensor_read(), c.tensor_read()];
            if let Some(started) = collect_started {
                record_eager_op_profile("nary_op.collect_input_reads", started.elapsed());
            }
            profile_section_if(profile, exec_section, || f(&reads))
        }
        _ => {
            let reads: Vec<TensorRead<'a>> =
                tensors.iter().map(|tensor| tensor.tensor_read()).collect();
            if let Some(started) = collect_started {
                record_eager_op_profile("nary_op.collect_input_reads", started.elapsed());
            }
            profile_section_if(profile, exec_section, || f(&reads))
        }
    }
}

pub(super) fn validate_eager_axes(op: &'static str, rank: usize, axes: &[usize]) -> Result<()> {
    tenferro_tensor::validate::validate_unique_axes(op, "axes", rank, axes)
        .map_err(Error::TensorRuntime)
}

fn empty_nary_input_error(op: &StdTensorOp) -> Error {
    Error::TensorRuntime(tenferro_tensor::Error::invalid_argument(
        eager_validation_op_name(op),
        "inputs",
        "operation requires at least one input tensor",
    ))
}

fn wrong_nary_input_count_error(op: &StdTensorOp, expected: usize, actual: usize) -> Error {
    Error::TensorRuntime(tenferro_tensor::Error::invalid_argument(
        eager_validation_op_name(op),
        "inputs",
        format!("operation expects {expected} inputs, got {actual}"),
    ))
}

fn eager_validation_op_name(op: &StdTensorOp) -> &'static str {
    match op {
        StdTensorOp::Concatenate { .. } => "concatenate",
        _ => "eager_nary_op",
    }
}
