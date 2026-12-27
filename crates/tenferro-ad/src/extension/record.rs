//! Record an eager extension op from outputs the caller already computed.
//!
//! See [`record_eager_in_session`] for the contract and
//! `docs/design/eager-extension-recording.md` for the design notes.

use std::sync::Arc;

use tenferro_ops::ext_op::{
    invoke_extension_shape_inference, ExtensionAliasDeclaration, ExtensionEffectDeclaration,
};
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_ops::SymDim;
use tenferro_runtime::{
    EngineId, Error, ErrorPhase, InputSignature, Result, RuntimeConfigError, RuntimeConfigSnapshot,
};
use tenferro_tensor::{DType, ErrorKind, Placement, Tensor, TensorRead, ValidationKind};

use super::{
    ensure_session_runtime, finish_eager_outputs, validate_eager_extension_input_signature,
    validate_eager_extension_inputs, EagerExtensionTarget, ExtensionOp,
};
use crate::eager::{eager_capture_active, eager_grad_recording_enabled, EagerSession, EagerTensor};

const OP: &str = "extension::record_eager_in_session";

/// Why [`record_eager_in_session`] refused a caller-computed output set.
///
/// The entry wraps each value in [`Error::Extension`] whose `family` names the
/// op's family, so a caller can match on the family and then downcast the
/// source to this type for the output index and the expected and actual
/// metadata.
///
/// # Examples
///
/// ```rust
/// use tenferro_ad::extension::RecordEagerExtensionError;
/// use tenferro_tensor::DType;
///
/// let error = RecordEagerExtensionError::OutputDType {
///     output: 1,
///     expected: DType::F64,
///     actual: DType::F32,
/// };
/// assert!(error.to_string().contains("output 1"));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RecordEagerExtensionError {
    /// The op does not explicitly declare itself free of effects.
    #[error(
        "recording requires an explicitly empty effect declaration; return `ExtensionEffectDeclaration::Declared(&[])` from `semantic_effects`"
    )]
    EffectsNotPure,
    /// The op does not explicitly declare every output fresh.
    #[error(
        "recording requires every output to be declared fresh; return `ExtensionAliasDeclaration::AllFresh` from `semantic_aliases`"
    )]
    AliasesNotAllFresh,
    /// The op carries sub-programs, which an eager record cannot hold.
    #[error("recording does not support an op that carries sub-programs")]
    Subprograms,
    /// The caller passed a different number of outputs than the op declares.
    #[error("op declares {expected} outputs, got {actual}")]
    OutputCount {
        /// [`ExtensionOp::output_count`].
        expected: usize,
        /// Number of caller outputs.
        actual: usize,
    },
    /// An output's dtype differs from the inferred dtype.
    #[error("output {output}: inferred dtype {expected:?}, got {actual:?}")]
    OutputDType {
        /// Output slot.
        output: usize,
        /// Dtype from [`ExtensionOp::infer_output_meta`].
        expected: DType,
        /// Dtype of the caller's output.
        actual: DType,
    },
    /// An output's shape differs from the inferred shape.
    #[error("output {output}: inferred shape {expected:?}, got {actual:?}")]
    OutputShape {
        /// Output slot.
        output: usize,
        /// Concrete shape from [`ExtensionOp::infer_output_meta`].
        expected: Vec<usize>,
        /// Shape of the caller's output.
        actual: Vec<usize>,
    },
    /// An inferred output extent did not resolve to a concrete value from the
    /// concrete input shapes.
    #[error("output {output}: inferred extent of axis {axis} is not concrete")]
    UnresolvedOutputExtent {
        /// Output slot.
        output: usize,
        /// Axis of that output.
        axis: usize,
    },
    /// A shape constraint recorded by the metadata callback does not hold, or
    /// does not resolve, on the concrete input shapes.
    #[error("shape constraint {index} does not hold on the input shapes: {lhs:?} != {rhs:?}")]
    ShapeConstraint {
        /// Position of the constraint in the callback's record.
        index: usize,
        /// Left extent, `None` when it did not resolve.
        lhs: Option<usize>,
        /// Right extent, `None` when it did not resolve.
        rhs: Option<usize>,
    },
    /// The session's engine cannot consume an output at its placement.
    #[error("output {output} at placement {placement:?} is not accepted by engine {engine_id:?}")]
    OutputPlacement {
        /// Output slot.
        output: usize,
        /// Placement of the caller's output.
        placement: Placement,
        /// Session engine.
        engine_id: EngineId,
    },
    /// No installed extension module registers the family for the session's
    /// engine, so the recorded op could not be replayed by a derivative.
    #[error(
        "no installed extension module serves the family on engine {engine_id:?}; install the family's module for this engine before recording"
    )]
    MissingRegistration {
        /// Session engine.
        engine_id: EngineId,
    },
}

impl RecordEagerExtensionError {
    fn kind(&self) -> ErrorKind {
        match self {
            Self::OutputDType { .. } => ErrorKind::Validation(ValidationKind::DTypeMismatch),
            Self::OutputShape { .. } | Self::ShapeConstraint { .. } => {
                ErrorKind::Validation(ValidationKind::ShapeMismatch)
            }
            Self::OutputCount { .. }
            | Self::OutputPlacement { .. }
            | Self::UnresolvedOutputExtent { .. } => {
                ErrorKind::Validation(ValidationKind::InvalidArgument)
            }
            Self::EffectsNotPure | Self::AliasesNotAllFresh | Self::Subprograms => {
                ErrorKind::Unsupported
            }
            Self::MissingRegistration { .. } => ErrorKind::RuntimeState,
        }
    }

    fn into_error(self, family: &'static str) -> Error {
        Error::extension(OP, ErrorPhase::Execution, family, self.kind(), self)
    }
}

/// Record `op` as applied to `inputs`, with `outputs` the caller computed on
/// `session`'s engine, without executing it.
///
/// This entry is for an op whose output extents depend on input values, such
/// as a truncated factorization or a tolerance-based selection: the caller
/// runs the kernel once, learns the extents and the choice it made, and
/// records the op with those outputs so AD sees an ordinary extension node.
/// Pass a data-dependent choice, such as selected indices, as an ordinary
/// untracked input tensor (for example `I64`), not as payload: the payload
/// then holds only static settings, derivative programs cached for one input
/// shape are reused for every choice of that shape, and differentiation holds
/// the recorded choice fixed.
///
/// **Caller contract.** The entry checks metadata, not values. The caller
/// guarantees that `outputs` are what executing `op` on `inputs` produces on
/// this engine, that they are fresh (no output aliases an input or another
/// output), that executing `op` again on the same inputs reproduces them,
/// since later derivative programs may legitimately replay the op through its
/// installed module, and that the AD rules registered for the family are
/// correct for the frozen choice. None of these can be established from
/// metadata.
///
/// Before anything is recorded, the entry checks that `inputs` is nonempty,
/// matches [`ExtensionOp::input_count`] and belongs to one runtime, the
/// session's; that the session's engine accepts every input; that the op
/// declares an empty effect list and all-fresh outputs; that `outputs` has
/// [`ExtensionOp::output_count`] entries whose dtypes and concrete shapes
/// equal [`ExtensionOp::infer_output_meta`] evaluated on the input metadata,
/// and that the callback's shape constraints hold; and that the session's
/// engine accepts every output's placement. When the call will record (a
/// tracked input or an active trace capture, outside `no_grad`), it also
/// requires an installed extension module for the family on the session's
/// engine. Otherwise the outputs come back untracked and no module is needed.
///
/// # Examples
///
/// ```rust
/// # use std::any::Any;
/// use std::sync::Arc;
/// use tenferro_ad::extension::{record_eager_in_session, ExtensionOp};
/// use tenferro_ad::{EagerRuntime, Tensor};
/// use tenferro_cpu::CpuEngine;
/// use tenferro_runtime::extension::{
///     ExtensionAliasDeclaration, ExtensionEffectDeclaration, ExtensionShapeContext,
/// };
/// use tenferro_runtime::SymDim;
/// use tenferro_tensor::DType;
///
/// // Copies its input; the output has the input's metadata.
/// # #[derive(Clone, Debug)]
/// # struct CopyExt;
/// # impl ExtensionOp for CopyExt {
/// #     fn family_id(&self) -> &'static str { "example.copy.v1" }
/// #     fn payload_hash(&self, _hasher: &mut dyn std::hash::Hasher) {}
/// #     fn payload_eq(&self, other: &dyn ExtensionOp) -> bool {
/// #         other.as_any().downcast_ref::<CopyExt>().is_some()
/// #     }
/// #     fn clone_arc(&self) -> Arc<dyn ExtensionOp> { Arc::new(self.clone()) }
/// #     fn as_any(&self) -> &dyn Any { self }
/// #     fn input_count(&self) -> usize { 1 }
/// #     fn output_count(&self) -> usize { 1 }
/// #     fn infer_output_meta(
/// #         &self,
/// #         ctx: &mut ExtensionShapeContext<'_>,
/// #     ) -> tenferro_tensor::Result<Vec<(DType, Vec<SymDim>)>> {
/// #         Ok(vec![(ctx.input_dtype(0)?, ctx.input_shape(0)?.to_vec())])
/// #     }
/// #     fn semantic_effects(&self) -> ExtensionEffectDeclaration<'_> {
/// #         ExtensionEffectDeclaration::Declared(&[])
/// #     }
/// #     fn semantic_aliases(&self) -> ExtensionAliasDeclaration<'_> {
/// #         ExtensionAliasDeclaration::AllFresh
/// #     }
/// # }
///
/// let runtime = EagerRuntime::new()?;
/// let x = runtime.constant_from(Tensor::from_vec_col_major([2], vec![1.0_f64, 2.0])?)?;
/// let op: Arc<dyn ExtensionOp> = Arc::new(CopyExt);
/// let outputs = runtime.with_eager_session(&mut CpuEngine::serial(), |session| {
///     // The caller's kernel ran already; the untracked input needs no module.
///     let computed = Tensor::from_vec_col_major([2], vec![1.0_f64, 2.0])?;
///     record_eager_in_session(session, Arc::clone(&op), &[&x], vec![computed])
/// })?;
/// assert!(!outputs[0].tracks_grad());
/// assert_eq!(outputs[0].value()?.as_slice::<f64>()?, &[1.0, 2.0]);
///
/// // A shape that disagrees with the inferred metadata is refused.
/// let error = runtime
///     .with_eager_session(&mut CpuEngine::serial(), |session| {
///         let wrong = Tensor::from_vec_col_major([3], vec![0.0_f64; 3])?;
///         record_eager_in_session(session, Arc::clone(&op), &[&x], vec![wrong])
///     })
///     .unwrap_err();
/// assert!(error.to_string().contains("output 0"));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Returns an input-count error for an empty or wrong-length `inputs`,
/// [`Error::ContextMismatch`] when the inputs belong to different runtimes or
/// not to the session's runtime, an input-ingress error when the session's
/// engine cannot accept an input, the metadata callback's own error, and
/// [`Error::Extension`] carrying the op's family and a
/// [`RecordEagerExtensionError`] for undeclared or non-pure effects,
/// non-fresh aliases, an output count, dtype, shape, constraint or placement
/// mismatch, and a missing module registration. Nothing is recorded on error.
pub fn record_eager_in_session(
    session: &mut EagerSession<'_>,
    op: Arc<dyn ExtensionOp>,
    inputs: &[&EagerTensor],
    outputs: Vec<Tensor>,
) -> Result<Vec<EagerTensor>> {
    let ctx = validate_eager_extension_inputs(op.as_ref(), inputs)?;
    ensure_session_runtime(session, &ctx)?;
    let family = op.family_id();
    let target = ctx.eager_extension_target(session.engine())?;
    let input_reads: Vec<_> = inputs.iter().map(|tensor| tensor.tensor_read()).collect();
    validate_eager_extension_input_signature(&ctx, &target, &input_reads)?;
    validate_recording_semantics(op.as_ref()).map_err(|error| error.into_error(family))?;
    validate_recorded_output_meta(op.as_ref(), inputs, &outputs)?;

    let snapshot = ctx
        .runtime()
        .snapshot()
        .map_err(|source| Error::runtime_state_source(OP, ErrorPhase::Execution, source))?;
    validate_recorded_output_placement(&snapshot, &target, family, &outputs)?;
    let records = eager_grad_recording_enabled()
        && (eager_capture_active() || inputs.iter().any(|input| input.requires_grad));
    if records && !snapshot.has_extension_engine(family, &target.engine_id) {
        return Err(RecordEagerExtensionError::MissingRegistration {
            engine_id: target.engine_id.clone(),
        }
        .into_error(family));
    }
    finish_eager_outputs(ctx, StdTensorOp::Extension(op), inputs, outputs, session)
}

fn validate_recording_semantics(
    op: &dyn ExtensionOp,
) -> std::result::Result<(), RecordEagerExtensionError> {
    if !matches!(
        op.semantic_effects(),
        ExtensionEffectDeclaration::Declared([])
    ) {
        return Err(RecordEagerExtensionError::EffectsNotPure);
    }
    if !matches!(op.semantic_aliases(), ExtensionAliasDeclaration::AllFresh) {
        return Err(RecordEagerExtensionError::AliasesNotAllFresh);
    }
    if op.subprogram_count() > 0 {
        return Err(RecordEagerExtensionError::Subprograms);
    }
    Ok(())
}

fn validate_recorded_output_meta(
    op: &dyn ExtensionOp,
    inputs: &[&EagerTensor],
    outputs: &[Tensor],
) -> Result<()> {
    let family = op.family_id();
    if outputs.len() != op.output_count() {
        return Err(RecordEagerExtensionError::OutputCount {
            expected: op.output_count(),
            actual: outputs.len(),
        }
        .into_error(family));
    }
    let input_dtypes: Vec<DType> = inputs.iter().map(|input| input.dtype()).collect();
    let input_shapes: Vec<Vec<SymDim>> = inputs
        .iter()
        .map(|input| input.shape().iter().copied().map(SymDim::from).collect())
        .collect();
    let input_shape_refs: Vec<&[SymDim]> = input_shapes.iter().map(Vec::as_slice).collect();
    // The callback validates arity, so `output_metas.len() == output_count()`.
    let inferred = invoke_extension_shape_inference(op, &input_dtypes, &input_shape_refs)?;
    for (index, constraint) in inferred.constraints.iter().enumerate() {
        let lhs = constraint.lhs().constant_value();
        let rhs = constraint.rhs().constant_value();
        if lhs.is_none() || lhs != rhs {
            return Err(
                RecordEagerExtensionError::ShapeConstraint { index, lhs, rhs }.into_error(family),
            );
        }
    }
    for (output, ((dtype, shape), tensor)) in inferred.output_metas.iter().zip(outputs).enumerate()
    {
        let expected = shape
            .iter()
            .enumerate()
            .map(|(axis, dim)| {
                dim.constant_value().ok_or_else(|| {
                    RecordEagerExtensionError::UnresolvedOutputExtent { output, axis }
                        .into_error(family)
                })
            })
            .collect::<Result<Vec<usize>>>()?;
        if tensor.dtype() != *dtype {
            return Err(RecordEagerExtensionError::OutputDType {
                output,
                expected: *dtype,
                actual: tensor.dtype(),
            }
            .into_error(family));
        }
        if tensor.shape() != expected.as_slice() {
            return Err(RecordEagerExtensionError::OutputShape {
                output,
                expected,
                actual: tensor.shape().to_vec(),
            }
            .into_error(family));
        }
    }
    Ok(())
}

fn validate_recorded_output_placement(
    snapshot: &RuntimeConfigSnapshot,
    target: &EagerExtensionTarget,
    family: &'static str,
    outputs: &[Tensor],
) -> Result<()> {
    let engine = snapshot.engine(&target.engine_id).ok_or_else(|| {
        Error::runtime_state_source(
            OP,
            ErrorPhase::Execution,
            RuntimeConfigError::MissingEngine {
                engine_id: target.engine_id.clone(),
            },
        )
    })?;
    let reads: Vec<_> = outputs.iter().map(TensorRead::from_tensor).collect();
    let signature = InputSignature::from_reads(&reads)
        .map_err(|source| Error::runtime_state_source(OP, ErrorPhase::Execution, source))?;
    for (output, entry) in signature.entries().iter().enumerate() {
        if !engine.accepts_input_signature(entry) {
            return Err(RecordEagerExtensionError::OutputPlacement {
                output,
                placement: entry.placement().clone(),
                engine_id: target.engine_id.clone(),
            }
            .into_error(family));
        }
    }
    Ok(())
}
