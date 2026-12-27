use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::Arc;

use tenferro_ops::ext_op::invoke_extension_shape_inference;
use tenferro_tensor::backend::validate_read_into_destination;
use tenferro_tensor::{
    DType, Dest, DestMode, MemoryKind, Placement, ShapeMismatch, ShapeVec, TensorRead, TensorWrite,
};

use super::engine::ensure_engine_usable;
use super::execution::validate_prepared_epoch;
use super::handle::Runtime;
use super::preparation::prepare_extension_in_snapshot;
use super::snapshot::ExecutableEngineSnapshot;
use crate::extension::ExtensionOp;
use crate::runtime::{
    EngineTarget, ErasedExecutionContext, ExecutionEngine, InputSignature, PrepareCapability,
    PreparedOperationExecutorHandle, RuntimeEpoch, RuntimeId, StorageClass,
};
use crate::{Error, ErrorPhase, Result, SymDim};

const PREPARE: &str = "Runtime::prepare_extension_destination";
const RUN: &str = "Runtime::run_extension_into";

/// A prepared single-extension call that accumulates into caller-owned host storage.
///
/// The handle retains the engine target, provider and tensor metadata. Each
/// invocation borrows its input and destination buffers for that call.
///
/// # Examples
///
#[doc = include_str!("extension_destination/example.md")]
#[derive(Debug)]
pub struct PreparedExtensionDestination {
    runtime_id: RuntimeId,
    epoch: RuntimeEpoch,
    target: EngineTarget,
    engine: Arc<ExecutableEngineSnapshot>,
    storage_class: StorageClass,
    executor: PreparedOperationExecutorHandle,
    signature: InputSignature,
    dtype: DType,
    shape: ShapeVec,
}

impl Runtime {
    /// Prepare a registered single-output extension for an accumulating CPU call.
    ///
    /// The signature describes the read operands. The extension's shape
    /// inference determines the destination dtype and shape. Prepare again
    /// when the input signature or runtime configuration changes.
    ///
    /// # Examples
    ///
    #[doc = include_str!("extension_destination/example.md")]
    ///
    /// # Errors
    ///
    /// Returns Unsupported for engines without a host execution placement,
    /// unregistered extensions, extensions without an accumulating callback,
    /// multiple outputs, or unsupported tensor storage and layouts. Returns
    /// validation errors for invalid input or inferred output metadata, and
    /// RuntimeState for snapshot or provider preparation failures.
    pub fn prepare_extension_destination(
        &self,
        target: &EngineTarget,
        op: &dyn ExtensionOp,
        signature: &InputSignature,
    ) -> Result<PreparedExtensionDestination> {
        if !signature
            .entries()
            .iter()
            .all(|entry| entry.is_compact_host())
        {
            return Err(unsupported(
                PREPARE,
                "inputs must use compact column-major host storage",
            ));
        }
        let snapshot = self.snapshot().map_err(|source| {
            Error::runtime_state_source(PREPARE, ErrorPhase::Execution, source)
        })?;
        let engine = snapshot
            .engine(target.engine_id())
            .filter(|engine| engine.context_identity() == target.context_identity())
            .ok_or_else(|| unsupported(PREPARE, "the engine target is not registered"))?;
        let executable = engine
            .executable_witness()
            .ok_or_else(|| unsupported(PREPARE, "the engine target is preparation-only"))?;
        let storage_class = engine.default_storage_class();
        if !executable.accepts_input_placement(&Placement::default(), storage_class) {
            return Err(unsupported(
                PREPARE,
                "destination execution requires a host engine",
            ));
        }
        if op.subprogram_count() > 0 {
            return Err(unsupported(
                PREPARE,
                "destination execution of an extension with sub-programs is not supported",
            ));
        }
        let (dtype, shape) = infer_destination(op, signature)?;
        let capability =
            prepare_extension_in_snapshot(&snapshot, target.engine_id(), op, signature).map_err(
                |source| Error::runtime_state_source(PREPARE, ErrorPhase::Execution, source),
            )?;
        let PrepareCapability::Prepared(plan) = capability else {
            return Err(unsupported(
                PREPARE,
                "the extension cannot be prepared for this engine and input signature",
            ));
        };
        let executor = plan
            .executor()
            .filter(|executor| executor.destination_modes().contains(&DestMode::Accumulate))
            .ok_or_else(|| {
                unsupported(
                    PREPARE,
                    "the prepared extension does not support accumulation",
                )
            })?;
        Ok(PreparedExtensionDestination {
            runtime_id: plan.binding().runtime_id(),
            epoch: plan.binding().epoch(),
            target: target.clone(),
            engine: Arc::clone(executable),
            storage_class: storage_class.clone(),
            executor: Arc::clone(executor),
            signature: signature.clone(),
            dtype,
            shape,
        })
    }

    /// Accumulate the prepared extension's contribution into an initialized destination.
    ///
    /// Each call checks the engine target, input signature, and destination
    /// before entering the callback. Compact column-major host views may have
    /// a nonzero offset. The destination's borrowed storage must be disjoint
    /// from every input's borrowed storage. All work completes before return.
    ///
    /// # Examples
    ///
    #[doc = include_str!("extension_destination/example.md")]
    ///
    /// # Errors
    ///
    /// Returns Unsupported for update modes other than Accumulate or for
    /// unsupported destination storage or layout. Returns a validation
    /// error for a mismatched engine or input signature, invalid destination
    /// dtype, shape or placement, or overlapping storage. An input whose
    /// layout differs from the prepared signature returns
    /// [`Error::Validation`] with `InvalidArgument`; a strided destination
    /// returns [`Error::Unsupported`]. A broken engine
    /// ([`ExecutionEngine::is_broken`]) and a foreign or stale prepared handle
    /// return [`Error::RuntimeState`]. These checks precede any write.
    /// An error from the extension callback can leave the destination partially
    /// updated.
    pub fn run_extension_into(
        &self,
        engine: &mut dyn ExecutionEngine,
        prepared: &PreparedExtensionDestination,
        inputs: &[TensorRead<'_>],
        dest: Dest<TensorWrite<'_>>,
    ) -> Result<()> {
        ensure_engine_usable(engine, RUN)?;
        if dest.mode() != DestMode::Accumulate {
            return Err(unsupported(
                RUN,
                "use Dest::accumulate for prepared extensions",
            ));
        }
        if self.id() != prepared.runtime_id {
            return Err(Error::runtime_state(
                RUN,
                ErrorPhase::Execution,
                "prepared extension belongs to a different runtime",
            ));
        }
        validate_prepared_epoch(self.core(), prepared.epoch, RUN)?;
        let target = engine.target();
        if target != prepared.target {
            return Err(Error::invalid_argument(
                RUN,
                ErrorPhase::Execution,
                "engine",
                "engine target differs from the prepared target",
            ));
        }
        prepared.validate_inputs(inputs)?;
        prepared.validate_destination(dest.target())?;
        validate_read_into_destination(RUN, inputs, dest.target())?;

        let mut caches = engine.take_extension_caches();
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut context =
                ErasedExecutionContext::from_dyn(target.context_identity(), engine.as_any_mut());
            prepared
                .executor
                .execute_into(&mut context, &mut caches, inputs, dest)
        }));
        engine.restore_extension_caches(caches);
        match result {
            Ok(result) => result,
            Err(payload) => {
                engine.mark_broken();
                resume_unwind(payload)
            }
        }
    }
}

impl PreparedExtensionDestination {
    fn validate_inputs(&self, inputs: &[TensorRead<'_>]) -> Result<()> {
        if !self.signature.matches_reads(inputs) {
            for (expected, input) in self.signature.entries().iter().zip(inputs) {
                validate_dtype_shape(
                    RUN,
                    expected.dtype(),
                    expected.shape(),
                    input.dtype(),
                    input.shape(),
                )?;
            }
            return Err(Error::invalid_argument(
                RUN,
                ErrorPhase::Execution,
                "inputs",
                "inputs must match the prepared signature",
            ));
        }
        for input in inputs {
            if !input.is_host_memory()
                || !self
                    .engine
                    .accepts_runtime_input(input, &self.storage_class)
            {
                return Err(Error::invalid_argument(
                    RUN,
                    ErrorPhase::Execution,
                    "inputs",
                    "the prepared engine cannot read this host placement",
                ));
            }
        }
        Ok(())
    }

    fn validate_destination(&self, out: &TensorWrite<'_>) -> Result<()> {
        validate_dtype_shape(RUN, self.dtype, &self.shape, out.dtype(), out.shape())?;
        if !out.is_host_memory() || !out.is_col_major_contiguous()? {
            return Err(unsupported(
                RUN,
                "destination must use compact column-major host storage",
            ));
        }
        let read = out.as_read();
        if !matches!(
            read.placement().memory_kind,
            MemoryKind::PinnedHost | MemoryKind::UnpinnedHost
        ) || !self.engine.owns_resident_tensor(&read, &self.storage_class)
        {
            return Err(Error::invalid_argument(
                RUN,
                ErrorPhase::Execution,
                "destination",
                "destination placement is incompatible with the prepared host engine",
            ));
        }
        Ok(())
    }
}

fn infer_destination(
    op: &dyn ExtensionOp,
    signature: &InputSignature,
) -> Result<(DType, ShapeVec)> {
    let dtypes: Vec<_> = signature
        .entries()
        .iter()
        .map(|entry| entry.dtype())
        .collect();
    let shapes: Vec<Vec<_>> = signature
        .entries()
        .iter()
        .map(|entry| entry.shape().iter().copied().map(SymDim::from).collect())
        .collect();
    let shapes: Vec<_> = shapes.iter().map(Vec::as_slice).collect();
    let inferred = invoke_extension_shape_inference(op, &dtypes, &shapes)?;
    for constraint in inferred.constraints {
        let lhs = concrete_extent(constraint.lhs())?;
        let rhs = concrete_extent(constraint.rhs())?;
        validate_shape(PREPARE, &[lhs], &[rhs])?;
    }
    let [(dtype, shape)] = inferred.output_metas.as_slice() else {
        return Err(unsupported(
            PREPARE,
            "destination execution requires one output",
        ));
    };
    if matches!(dtype, DType::External(_)) {
        return Err(unsupported(
            PREPARE,
            "the extension must produce a preset tensor dtype",
        ));
    }
    let shape = shape.iter().map(concrete_extent).collect::<Result<_>>()?;
    Ok((*dtype, shape))
}

fn concrete_extent(dim: &SymDim) -> Result<usize> {
    dim.constant_value().ok_or_else(|| {
        Error::invalid_argument(
            PREPARE,
            ErrorPhase::Execution,
            "inferred dimensions",
            "extension dimensions must evaluate to concrete extents",
        )
    })
}

fn validate_dtype_shape(
    op: &'static str,
    expected_dtype: DType,
    expected_shape: &[usize],
    dtype: DType,
    shape: &[usize],
) -> Result<()> {
    if expected_dtype != dtype {
        return Err(Error::dtype_mismatch(
            op,
            ErrorPhase::Execution,
            expected_dtype,
            dtype,
        ));
    }
    validate_shape(op, expected_shape, shape)
}

fn validate_shape(op: &'static str, expected: &[usize], actual: &[usize]) -> Result<()> {
    if expected != actual {
        return Err(Error::validation(
            op,
            ErrorPhase::Execution,
            ShapeMismatch::ExpectedActual {
                expected: expected.iter().copied().collect(),
                actual: actual.iter().copied().collect(),
            }
            .into(),
        ));
    }
    Ok(())
}

fn unsupported(op: &'static str, message: &'static str) -> Error {
    Error::unsupported(op, ErrorPhase::Execution, message)
}
