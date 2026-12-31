//! Closed, shape-generic programs that an operation can carry.
//!
//! See `docs/design/subprograms.md` for the representation and identity
//! contract.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::mem::size_of;
use std::sync::Arc;

use super::{
    FrozenProgram, ProgramBindings, ProgramBuildError, ProgramFinishError, ProgramImport,
    ProgramQueryError, ProgramValueMetadata, SemanticFingerprint, SemanticProgram,
    SemanticProgramBuilder,
};
use crate::trace_record::RecordedProgram;

mod attach;

pub use attach::SubprogramCallError;
pub(crate) use attach::{attach_calls, check_inline_inputs, AttachedCalls};

fn metadata_error(source: crate::Error) -> ProgramBuildError {
    ProgramBuildError::Metadata {
        source: Box::new(source),
    }
}

/// A frozen callee lists its own values, so a failed lookup is a broken
/// program rather than a caller mistake.
fn invalid_callee(source: ProgramQueryError) -> ProgramBuildError {
    metadata_error(crate::Error::runtime_state_source(
        "add_extension_with_subprograms",
        crate::ErrorPhase::GraphBuild,
        source,
    ))
}

/// An immutable, closed, shape-generic semantic program.
///
/// A sub-program has no tensor bindings. Its inputs are the `parameter_count`
/// declared parameters, in declaration order, followed by
/// [`capture_count`](Self::capture_count) trailing inputs. Captures are
/// tensors the recorded closure referenced; they travel beside the program as
/// operands, so the identity never depends on tensor data.
///
/// Equality and hashing are structural: two recordings of the same closure are
/// equal even though they are different allocations, so caches keyed by a
/// sub-program hit across recordings.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::{DType, TraceContext};
///
/// let square = || {
///     TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
///         Ok(vec![inputs[0].mul(&inputs[0])?])
///     })
/// };
/// let first = square()?;
/// let second = square()?;
///
/// let program = first.subprogram();
/// assert_eq!(program.parameter_count(), 1);
/// assert_eq!(program.capture_count(), 0);
/// assert_eq!(program, second.subprogram());
/// assert_eq!(
///     program.semantic_fingerprint(),
///     second.subprogram().semantic_fingerprint(),
/// );
/// # Ok::<(), tenferro_runtime::Error>(())
/// ```
#[derive(Clone)]
pub struct Subprogram {
    program: Arc<SemanticProgram>,
    parameters: usize,
    fingerprint: SemanticFingerprint,
}

impl Subprogram {
    /// Wrap a frozen program whose first `parameters` inputs are parameters
    /// and whose remaining inputs are captures.
    pub(crate) fn new(program: Arc<SemanticProgram>, parameters: usize) -> Self {
        debug_assert!(parameters <= program.inputs().len());
        let fingerprint = program
            .semantic_fingerprint()
            .with_parameter_split(parameters);
        Self {
            program,
            parameters,
            fingerprint,
        }
    }

    /// Close a frozen program, such as a derivative program, as a sub-program.
    ///
    /// Inputs without a tensor binding become the parameters, in program order.
    /// Bound inputs become trailing captures and their tensors are returned
    /// beside the sub-program.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::program::{
    ///     CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder, Subprogram,
    /// };
    /// use tenferro_runtime::DType;
    ///
    /// let mut builder = SemanticProgramBuilder::new();
    /// let x = builder.input(ProgramInputSpec::new(DType::F64, [3.into()]))?;
    /// let y = builder.add_op(CoreSemanticOp::Neg, &[x])?[0];
    /// let closed = Subprogram::close(builder.finish(&[y])?)?;
    /// assert_eq!(closed.subprogram().parameter_count(), 1);
    /// assert_eq!(closed.captures().len(), 0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ProgramFinishError`] when a program with bound inputs cannot be
    /// rebuilt with those inputs last.
    pub fn close(frozen: FrozenProgram) -> Result<RecordedProgram, ProgramFinishError> {
        if frozen.bindings.is_empty() {
            let parameters = frozen.program.inputs().len();
            return Ok(RecordedProgram::new(
                Self::new(frozen.program, parameters),
                Vec::new(),
            ));
        }
        let inputs = frozen.program.inputs();
        let roots: Vec<_> = inputs
            .iter()
            .chain(frozen.program.outputs())
            .copied()
            .collect();
        let mut builder = SemanticProgramBuilder::new();
        let imported = builder
            .import(ProgramImport {
                program: &frozen.program,
                bindings: Some(&frozen.bindings),
                roots: &roots,
                input_map: &[],
            })
            .map_err(|source| ProgramFinishError::SnapshotRebuild { source })?;
        let is_bound = |index: &usize| {
            frozen
                .bindings
                .tensor_ref_for_input(inputs[*index])
                .is_some()
        };
        let (bound, unbound): (Vec<usize>, Vec<usize>) = (0..inputs.len()).partition(is_bound);
        let parameters = unbound.len();
        let order: Vec<usize> = unbound.into_iter().chain(bound).collect();
        let (closed, _) =
            builder.snapshot_pruned_keeping_inputs(&imported.roots()[inputs.len()..], &order)?;
        let captures = closed.program.inputs()[parameters..]
            .iter()
            .filter_map(|&input| closed.bindings.tensor_for_input(input))
            .collect();
        Ok(RecordedProgram::new(
            Self::new(closed.program, parameters),
            captures,
        ))
    }

    /// This program as a frozen program. It binds nothing: captures are inputs.
    pub(crate) fn to_frozen(&self) -> FrozenProgram {
        FrozenProgram {
            bindings: ProgramBindings::freeze(self.program.owner, Vec::new()),
            program: Arc::clone(&self.program),
        }
    }

    /// Borrow the immutable semantic program.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let recorded = TraceContext::record(&[(DType::F64, 2)], |_, inputs| {
    ///     Ok(vec![inputs[0].neg()?])
    /// })?;
    /// let program = recorded.subprogram().program();
    /// assert_eq!(program.inputs().len(), 1);
    /// assert_eq!(program.outputs().len(), 1);
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    pub fn program(&self) -> &SemanticProgram {
        &self.program
    }

    /// Return the number of declared parameters, the leading program inputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let recorded = TraceContext::record(&[(DType::F64, 1), (DType::F64, 1)], |_, inputs| {
    ///     Ok(vec![inputs[0].add(&inputs[1])?])
    /// })?;
    /// assert_eq!(recorded.subprogram().parameter_count(), 2);
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    pub fn parameter_count(&self) -> usize {
        self.parameters
    }

    /// Return the number of trailing capture inputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let recorded = TraceContext::record(&[(DType::F64, 1)], |trace, inputs| {
    ///     let weight = trace.from_vec_col_major(vec![1], vec![3.0_f64])?;
    ///     Ok(vec![inputs[0].mul(&weight)?])
    /// })?;
    /// assert_eq!(recorded.subprogram().capture_count(), 1);
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    pub fn capture_count(&self) -> usize {
        // `new` keeps `parameters <= inputs`; saturate rather than wrap if a
        // future producer breaks that.
        self.program.inputs().len().saturating_sub(self.parameters)
    }

    /// Return the cached structural fingerprint of this sub-program.
    ///
    /// It covers the program structure and the parameter/capture split, the
    /// same facts equality compares, so unequal sub-programs differ here
    /// except by hash collision. It differs from
    /// [`program().semantic_fingerprint()`](SemanticProgram::semantic_fingerprint),
    /// which ignores the split.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::{DType, TraceContext};
    ///
    /// let recorded = TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
    ///     Ok(vec![inputs[0].exp()?])
    /// })?;
    /// assert_eq!(recorded.subprogram().semantic_fingerprint().as_bytes().len(), 16);
    /// # Ok::<(), tenferro_runtime::Error>(())
    /// ```
    pub fn semantic_fingerprint(&self) -> SemanticFingerprint {
        self.fingerprint
    }
}

impl PartialEq for Subprogram {
    fn eq(&self, other: &Self) -> bool {
        self.parameters == other.parameters
            && (Arc::ptr_eq(&self.program, &other.program)
                || self.program.semantic_eq(&other.program))
    }
}

impl Eq for Subprogram {}

impl Hash for Subprogram {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.fingerprint.hash(state);
    }
}

impl fmt::Debug for Subprogram {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Subprogram")
            .field("parameters", &self.parameters)
            .field("captures", &self.capture_count())
            .field("operations", &self.program.operations.len())
            .field("semantic_fingerprint", &self.semantic_fingerprint())
            .finish()
    }
}

/// One use of a sub-program inside an operation.
///
/// `input_meta` states the callee's inputs in the *operation-local* symbols of
/// the carrying operation: an `InputDim` names one of that operation's own
/// inputs, as operation payloads do. Snapshots and imports renumber program
/// inputs but never an operation's own inputs, so a call is copied through them
/// unchanged.
#[derive(Clone)]
pub(crate) struct SubprogramCall {
    pub(crate) program: Subprogram,
    pub(crate) input_meta: Box<[ProgramValueMetadata]>,
    /// The callee's outputs for `input_meta`, in the same operation-local
    /// symbols. It follows from the other two fields, so identity ignores it.
    pub(crate) output_meta: Box<[ProgramValueMetadata]>,
}

impl SubprogramCall {
    pub(crate) fn new(
        program: Subprogram,
        input_meta: Box<[ProgramValueMetadata]>,
        output_meta: Box<[ProgramValueMetadata]>,
    ) -> Self {
        Self {
            program,
            input_meta,
            output_meta,
        }
    }
}

impl SubprogramCall {
    pub(crate) fn exact_eq(&self, other: &Self) -> bool {
        self.program == other.program && self.input_meta == other.input_meta
    }

    /// Bytes this call retains beyond its slot, including the callee.
    ///
    /// The callee is an `Arc` that several calls may share; it is counted at
    /// every call, so the total over-estimates shared callees and never
    /// under-counts what a program keeps alive.
    pub(crate) fn logical_retained_bytes(&self) -> Option<usize> {
        let count = self.input_meta.len().checked_add(self.output_meta.len())?;
        let metadata = count.checked_mul(size_of::<ProgramValueMetadata>())?;
        let metadata = self
            .input_meta
            .iter()
            .chain(self.output_meta.iter())
            .try_fold(metadata, |sum, meta| {
                sum.checked_add(meta.logical_retained_bytes()?)
            })?;
        metadata.checked_add(self.program.program.logical_retained_bytes()?)
    }
}

#[cfg(test)]
mod tests;
