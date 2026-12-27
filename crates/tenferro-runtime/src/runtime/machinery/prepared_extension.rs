//! Prepared-extension dispatch for the runtime's scheduled executor.
//!
//! The execution IR in `exec` does not know prepared operations; the runtime
//! executor routes `ExecOp::Extension` instructions through this module.

use std::sync::Arc;

use tenferro_ops::ext_op::{invoke_extension_shape_inference_with_subprograms, ExtensionOp};
use tenferro_ops::SymDim;
use tenferro_tensor::{
    DType, Dest, DestMode, Engine, Tensor, TensorRead, TensorWrite, ValidationError,
};

use crate::error::{Error, ErrorPhase, Result};
use crate::exec::{
    collect_tensor_reads, is_exec_session_ffi_instruction, is_ffi_instruction, ExecInstruction,
    ExecOp, ExecSlot,
};
use crate::extension_cache::ExtensionCacheStore;
use crate::runtime::machinery::preparation::{CalleeOutputMetas, PreparedSubprograms};
use crate::runtime::{
    ErasedExecutionContext, PreparedOperationExecutor, PreparedOperationExecutorHandle,
    PreparedOperationPlan,
};

/// Only the owner entry carries sub-programs: a provider that ran the operation
/// without them would return a wrong result.
fn reject_subprograms(ext: &dyn ExtensionOp) -> Result<()> {
    if ext.subprogram_count() == 0 {
        return Ok(());
    }
    Err(Error::unsupported(
        "extension",
        ErrorPhase::Execution,
        format!(
            "extension family_id {:?} carries sub-programs, which this entry cannot run",
            ext.family_id()
        ),
    ))
}

pub(crate) struct ExtensionExecutionDispatch<'a> {
    operations: &'a [PreparedOperationPlan],
    caches: &'a mut ExtensionCacheStore,
}

impl<'a> ExtensionExecutionDispatch<'a> {
    pub(crate) fn new(
        operations: &'a [PreparedOperationPlan],
        caches: &'a mut ExtensionCacheStore,
    ) -> Self {
        Self { operations, caches }
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "prepared extension operation for family_id {family_id:?} at semantic operation {operation_index} has no executor bridge"
)]
pub(crate) struct MissingPreparedOperationExecutorError {
    pub(crate) family_id: &'static str,
    pub(crate) operation_index: usize,
}

fn is_borrowed_engine_compatible_instruction(
    inst: &ExecInstruction,
    extension_dispatch: Option<&ExtensionExecutionDispatch<'_>>,
) -> bool {
    if !is_ffi_instruction(inst) || is_exec_session_ffi_instruction(inst) {
        return true;
    }
    let ExecOp::Extension(_) = &inst.op else {
        return false;
    };
    let Some(dispatch) = extension_dispatch else {
        return false;
    };
    let Some(operation_index) = inst.semantic_operation_index else {
        return false;
    };
    dispatch
        .operations
        .get(operation_index)
        .and_then(PreparedOperationPlan::executor)
        .is_some_and(|executor| executor.supports_borrowed_engine())
}

/// True when `inst` cannot run inside a session and needs the extension owner
/// fallback, which forms the session itself.
///
/// `is_borrowed_engine_compatible_instruction` returns `true` for every non-FFI op and
/// for the session-capable FFI ops, so a `false` result can only come from an
/// extension whose `supports_borrowed_engine()` is false.
pub(crate) fn needs_owner_extension_fallback(
    inst: &ExecInstruction,
    extension_dispatch: Option<&ExtensionExecutionDispatch<'_>>,
) -> bool {
    !is_borrowed_engine_compatible_instruction(inst, extension_dispatch)
}

/// Run one non-session-compatible extension instruction through its owner entry.
///
/// The entry is the extension runtime's own `execute`, which forms the session
/// and runs the operation through it; no operation runs on the owner.
pub(crate) fn execute_owner_extension_fallback<'input>(
    engine: &mut dyn std::any::Any,
    identity: crate::runtime::ExecutionContextIdentity,
    slots: &mut [Option<ExecSlot<'input>>],
    inst: &ExecInstruction,
    extension_dispatch: Option<&mut ExtensionExecutionDispatch<'_>>,
) -> Result<()> {
    let ExecOp::Extension(ext) = &inst.op else {
        return Err(Error::Internal(format!(
            "non-session-compatible instruction is not an extension op: {:?}",
            inst.op
        )));
    };
    execute_extension_instruction(
        engine,
        identity,
        slots,
        inst,
        ext.as_ref(),
        extension_dispatch,
    )
}

/// Run one `ExecOp::Extension` instruction inside the scheduler-owned engine
/// session and write its outputs into `slots`.
pub(crate) fn execute_extension_instruction_in_session<'input>(
    exec: &mut dyn Engine,
    slots: &mut [Option<ExecSlot<'input>>],
    inst: &ExecInstruction,
    dispatch: &mut ExtensionExecutionDispatch<'_>,
) -> Result<()> {
    let ExecOp::Extension(ext) = &inst.op else {
        return Err(Error::Internal(format!(
            "unsupported single-session FFI op: {:?}",
            inst.op
        )));
    };
    let outputs = execute_prepared_extension_instruction_in_session(
        exec,
        slots,
        inst,
        ext.as_ref(),
        dispatch.operations,
        dispatch.caches,
    )?;
    if outputs.len() != inst.output_slots.len() {
        return Err(Error::validation(
            "extension",
            ErrorPhase::Execution,
            ValidationError::InvalidArgument {
                argument: "outputs",
                message: format!(
                    "family_id={:?}: extension runtime returned {} outputs for {} slots",
                    ext.family_id(),
                    outputs.len(),
                    inst.output_slots.len()
                ),
            },
        ));
    }
    for (slot, tensor) in inst.output_slots.iter().copied().zip(outputs) {
        slots[slot] = Some(ExecSlot::Owned(tensor));
    }
    Ok(())
}

pub(in crate::runtime) fn execute_prepared_extension_instruction_in_session<'input>(
    session: &mut dyn Engine,
    slots: &[Option<ExecSlot<'input>>],
    inst: &ExecInstruction,
    ext: &dyn ExtensionOp,
    operations: &[PreparedOperationPlan],
    caches: &mut ExtensionCacheStore,
) -> Result<Vec<Tensor>> {
    reject_subprograms(ext)?;
    let operation_index = inst.semantic_operation_index.ok_or_else(|| {
        Error::runtime_state(
            "extension",
            ErrorPhase::Execution,
            format!(
                "extension instruction for family_id {:?} is missing semantic operation origin",
                ext.family_id()
            ),
        )
    })?;
    let operation = operations.get(operation_index).ok_or_else(|| {
        Error::runtime_state(
            "extension",
            ErrorPhase::Execution,
            format!(
                "extension instruction for family_id {:?} references semantic operation {operation_index}, but prepared program has {} operations",
                ext.family_id(),
                operations.len()
            ),
        )
    })?;
    let executor = operation.executor().ok_or_else(|| {
        Error::runtime_state_source(
            "extension",
            ErrorPhase::Execution,
            MissingPreparedOperationExecutorError {
                family_id: ext.family_id(),
                operation_index,
            },
        )
    })?;
    if !executor.supports_borrowed_engine() {
        return Err(Error::unsupported(
            "extension",
            ErrorPhase::Execution,
            format!(
                "prepared extension family_id {:?} does not support the scheduler-owned backend session",
                ext.family_id()
            ),
        ));
    }
    let inputs = collect_tensor_reads(slots, inst)?;
    let outputs = executor.execute_on_borrowed_engine(session, caches, &inputs)?;
    validate_extension_outputs(ext, &inputs, &outputs, &[])?;
    Ok(outputs)
}

/// Dispatch a compiled `ExecOp::Extension` instruction.
///
/// Per spec Section 8, the compiled pipeline owns metadata lowering and
/// input resolution; the extension runtime owns the actual forward computation.
/// Errors are wrapped in [`Error::BackendFailure`] with `op: "extension"`
/// and the `family_id` included in the message.
fn execute_extension_instruction<'input>(
    engine: &mut dyn std::any::Any,
    identity: crate::runtime::ExecutionContextIdentity,
    slots: &mut [Option<ExecSlot<'input>>],
    inst: &ExecInstruction,
    ext: &dyn ExtensionOp,
    extension_dispatch: Option<&mut ExtensionExecutionDispatch<'_>>,
) -> Result<()> {
    let Some(extension_dispatch) = extension_dispatch else {
        return Err(Error::validation(
            "extension",
            ErrorPhase::Execution,
            ValidationError::InvalidArgument {
                argument: "prepared_operation",
                message: format!(
                    "extension instruction for family_id {:?} requires a prepared operation execution handle",
                    ext.family_id()
                ),
            },
        ));
    };
    let outputs = execute_prepared_extension_instruction(
        engine,
        identity,
        slots,
        inst,
        ext,
        extension_dispatch.operations,
        extension_dispatch.caches,
    )?;
    if outputs.len() != inst.output_slots.len() {
        return Err(Error::validation(
            "extension",
            ErrorPhase::Execution,
            ValidationError::InvalidArgument {
                argument: "outputs",
                message: format!(
                    "family_id={:?}: extension runtime returned {} outputs for {} slots",
                    ext.family_id(),
                    outputs.len(),
                    inst.output_slots.len()
                ),
            },
        ));
    }
    for (slot, tensor) in inst.output_slots.iter().copied().zip(outputs) {
        slots[slot] = Some(ExecSlot::Owned(tensor));
    }
    Ok(())
}

pub(in crate::runtime) fn execute_prepared_extension_instruction<'input>(
    engine: &mut dyn std::any::Any,
    identity: crate::runtime::ExecutionContextIdentity,
    slots: &[Option<ExecSlot<'input>>],
    inst: &ExecInstruction,
    ext: &dyn ExtensionOp,
    operations: &[PreparedOperationPlan],
    caches: &mut ExtensionCacheStore,
) -> Result<Vec<Tensor>> {
    let operation_index = inst.semantic_operation_index.ok_or_else(|| {
        Error::runtime_state(
            "extension",
            ErrorPhase::Execution,
            format!(
                "extension instruction for family_id {:?} is missing semantic operation origin",
                ext.family_id()
            ),
        )
    })?;
    let operation = operations.get(operation_index).ok_or_else(|| {
        Error::runtime_state(
            "extension",
            ErrorPhase::Execution,
            format!(
                "extension instruction for family_id {:?} references semantic operation {operation_index}, but prepared program has {} operations",
                ext.family_id(),
                operations.len()
            ),
        )
    })?;
    let mut context = ErasedExecutionContext::from_dyn(identity, engine);
    if operation.binding().context_identity() != context.identity() {
        return Err(Error::runtime_state(
            "extension",
            ErrorPhase::Execution,
            format!(
                "prepared operation context {:?} does not match execution context {:?}",
                operation.binding().context_identity(),
                context.identity()
            ),
        ));
    }
    let executor = operation.executor().ok_or_else(|| {
        Error::runtime_state_source(
            "extension",
            ErrorPhase::Execution,
            MissingPreparedOperationExecutorError {
                family_id: ext.family_id(),
                operation_index,
            },
        )
    })?;
    let inputs = collect_tensor_reads(slots, inst)?;
    if ext.subprogram_count() > 0 {
        // Preparation admits only an executor that runs them.
        let Some(subprograms) = operation
            .subprograms()
            .filter(|_| executor.supports_subprograms())
        else {
            return reject_subprograms(ext).map(|()| Vec::new());
        };
        context.set_subprograms(subprograms.clone());
    }
    let outputs = executor.execute(&mut context, caches, &inputs)?;
    let subprogram_outputs = operation
        .subprograms()
        .map_or(&[][..], PreparedSubprograms::output_metas);
    validate_extension_outputs(ext, &inputs, &outputs, subprogram_outputs)?;
    Ok(outputs)
}

/// Validate that every tensor returned by an extension kernel matches
/// [`ExtensionOp::infer_output_meta`] evaluated on the concrete input metadata.
///
/// Reads only host-side `dtype()` and `shape()` metadata; never triggers device
/// access or copies.
///
/// For an operation with sub-programs, `subprogram_outputs` is their output
/// metadata as prepared, and `inputs` holds the operation's own operands
/// followed by the captures, which inference does not take. Otherwise
/// `subprogram_outputs` is empty.
pub(in crate::runtime) fn validate_extension_outputs(
    ext: &dyn ExtensionOp,
    inputs: &[TensorRead<'_>],
    outputs: &[Tensor],
    subprogram_outputs: &[CalleeOutputMetas],
) -> Result<()> {
    let expected_count = ext.output_count();
    if outputs.len() != expected_count {
        return Err(Error::validation(
            "extension",
            ErrorPhase::Execution,
            ValidationError::InvalidArgument {
                argument: "outputs",
                message: format!(
                    "family_id={:?}: extension runtime returned {} outputs for {} declared outputs",
                    ext.family_id(),
                    outputs.len(),
                    expected_count,
                ),
            },
        ));
    }

    let inputs = if ext.subprogram_count() > 0 {
        &inputs[..ext.input_count().min(inputs.len())]
    } else {
        inputs
    };
    let input_dtypes: Vec<DType> = inputs.iter().map(TensorRead::dtype).collect();
    let input_shapes: Vec<Vec<SymDim>> = inputs
        .iter()
        .map(|input| input.shape().iter().copied().map(SymDim::from).collect())
        .collect();
    let input_shape_refs: Vec<&[SymDim]> = input_shapes.iter().map(Vec::as_slice).collect();
    let inferred = invoke_extension_shape_inference_with_subprograms(
        ext,
        &input_dtypes,
        &input_shape_refs,
        subprogram_outputs,
    )?;

    for (index, constraint) in inferred.constraints.iter().enumerate() {
        if let (Some(lhs), Some(rhs)) = (
            constraint.lhs().constant_value(),
            constraint.rhs().constant_value(),
        ) && lhs != rhs
        {
            return Err(Error::validation(
                "extension",
                ErrorPhase::Execution,
                ValidationError::InvalidArgument {
                    argument: "inputs",
                    message: format!(
                        "family_id={:?}: shape constraint {index} failed on concrete inputs: {lhs} != {rhs}",
                        ext.family_id(),
                    ),
                },
            ));
        }
    }

    for (output_idx, ((expected_dtype, expected_shape), tensor)) in
        inferred.output_metas.iter().zip(outputs).enumerate()
    {
        if tensor.dtype() != *expected_dtype {
            return Err(Error::validation(
                "extension",
                ErrorPhase::Execution,
                ValidationError::InvalidArgument {
                    argument: "outputs",
                    message: format!(
                        "family_id={:?}: output {output_idx} dtype mismatch: expected {expected_dtype:?}, got {:?}",
                        ext.family_id(),
                        tensor.dtype(),
                    ),
                },
            ));
        }
        let actual_shape = tensor.shape();
        if actual_shape.len() != expected_shape.len() {
            return Err(Error::validation(
                "extension",
                ErrorPhase::Execution,
                ValidationError::InvalidArgument {
                    argument: "outputs",
                    message: format!(
                        "family_id={:?}: output {output_idx} shape mismatch: expected {}, got {actual_shape:?}",
                        ext.family_id(),
                        format_expected_shape(expected_shape),
                    ),
                },
            ));
        }
        for (axis, expected_dim) in expected_shape.iter().enumerate() {
            if let Some(expected_extent) = expected_dim.constant_value()
                && actual_shape[axis] != expected_extent
            {
                return Err(Error::validation(
                    "extension",
                    ErrorPhase::Execution,
                    ValidationError::InvalidArgument {
                        argument: "outputs",
                        message: format!(
                            "family_id={:?}: output {output_idx} shape mismatch: expected {}, got {actual_shape:?}",
                            ext.family_id(),
                            format_expected_shape(expected_shape),
                        ),
                    },
                ));
            }
        }
    }
    Ok(())
}

fn format_expected_shape(shape: &[SymDim]) -> String {
    let dims: Vec<String> = shape
        .iter()
        .map(|dim| match dim.constant_value() {
            Some(value) => value.to_string(),
            None => format!("{dim:?}"),
        })
        .collect();
    format!("[{}]", dims.join(", "))
}

/// Executor wrapper used by immediate extension preparation so eager and direct
/// immediate callers share the same output metadata check as `Runtime::run`.
/// That preparation refuses operations with sub-programs, so none reaches it.
#[derive(Debug)]
struct ValidatedExtensionExecutor {
    op: Arc<dyn ExtensionOp>,
    inner: PreparedOperationExecutorHandle,
}

pub(in crate::runtime) fn validated_extension_executor(
    op: Arc<dyn ExtensionOp>,
    inner: PreparedOperationExecutorHandle,
) -> PreparedOperationExecutorHandle {
    Arc::new(ValidatedExtensionExecutor { op, inner })
}

impl PreparedOperationExecutor for ValidatedExtensionExecutor {
    fn execute(
        &self,
        context: &mut ErasedExecutionContext<'_>,
        extension_caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> Result<Vec<Tensor>> {
        let outputs = self.inner.execute(context, extension_caches, inputs)?;
        validate_extension_outputs(self.op.as_ref(), inputs, &outputs, &[])?;
        Ok(outputs)
    }

    fn destination_modes(&self) -> &[DestMode] {
        self.inner.destination_modes()
    }

    fn execute_into(
        &self,
        context: &mut ErasedExecutionContext<'_>,
        extension_caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
        dest: Dest<TensorWrite<'_>>,
    ) -> Result<()> {
        self.inner
            .execute_into(context, extension_caches, inputs, dest)
    }

    fn supports_borrowed_engine(&self) -> bool {
        self.inner.supports_borrowed_engine()
    }

    fn execute_on_borrowed_engine(
        &self,
        session: &mut dyn Engine,
        extension_caches: &mut ExtensionCacheStore,
        inputs: &[TensorRead<'_>],
    ) -> Result<Vec<Tensor>> {
        let outputs = self
            .inner
            .execute_on_borrowed_engine(session, extension_caches, inputs)?;
        validate_extension_outputs(self.op.as_ref(), inputs, &outputs, &[])?;
        Ok(outputs)
    }
}
