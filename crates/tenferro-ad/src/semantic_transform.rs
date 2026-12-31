//! Whole-program automatic differentiation over semantic SSA programs.

mod core_dynamic;
mod core_indexing;
mod core_norm;
mod core_reductions;
mod core_softmax;
mod core_structural;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use tidu::walk::{jvp_walk, ReverseWalk, WalkGraph};

use tenferro_ops::{dim_expr::DimExpr, ShapeExtent};
use tenferro_runtime::program::{
    CoreSemanticOp, FrozenProgram, ProgramBuildError, ProgramFinishError, ProgramImport,
    ProgramInputSpec, ProgramQueryError, ProgramValue, ProgramValueMetadata, SemanticOpRef,
    SemanticOperationView, SemanticProgramBuilder, Subprogram,
};
use tenferro_runtime::{CompareDir, DType, DotGeneralConfig, RecordedProgram};

use crate::ad_emitter::AdEmitter;
use crate::semantic_extension::{AdValue, SemanticAdError, SemanticExtensionRuleSet, SubprogramAd};
use core_dynamic::{dynamic_shape_vjp, linearize_dynamic_shape};
use core_indexing::{indexing_vjp, linearize_indexing};
use core_norm::{NormBackward, NormForward};
use core_reductions::{linearize_nonlinear_reduction, nonlinear_reduction_vjp};
use core_softmax::{
    linearize_softmax, linearize_softmax_vjp, softmax_vjp, softmax_vjp_vjp, SoftmaxRow,
};
use core_structural::{concatenate_vjp, linearize_concatenate, pad_vjp, slice_vjp};

/// Semantic AD transform role used by typed diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemanticTransformRole {
    /// Forward-mode linearization.
    Jvp,
    /// Reverse-mode transposition.
    Vjp,
}

/// Failures produced by whole-program semantic AD.
#[derive(Debug, thiserror::Error)]
pub enum SemanticAdTransformError {
    /// An activity mask did not match the corresponding ordered value list.
    #[error("semantic {role:?} {field} expects {expected} entries, got {actual}")]
    ActivityArity {
        /// Transform role.
        role: SemanticTransformRole,
        /// Invalid mask.
        field: &'static str,
        /// Required entry count.
        expected: usize,
        /// Supplied entry count.
        actual: usize,
    },
    /// An active core operation has not yet been admitted to semantic AD.
    #[error("semantic {role:?} does not support active core operation {op}")]
    UnsupportedCore {
        /// Transform role.
        role: SemanticTransformRole,
        /// Bounded operation diagnostic.
        op: String,
    },
    /// A future semantic operation variant is unknown to this transform.
    #[error("semantic {role:?} does not support this semantic operation variant")]
    UnsupportedOperationVariant {
        /// Transform role.
        role: SemanticTransformRole,
    },
    /// Active derivative metadata is outside the admitted exact-shape subset.
    #[error("semantic {role:?} does not support derivative metadata: {message}")]
    UnsupportedMetadata {
        /// Transform role.
        role: SemanticTransformRole,
        /// Bounded metadata diagnostic.
        message: String,
    },
    /// Source-program metadata could not be queried.
    #[error("semantic AD source-program query failed: {0}")]
    Query(#[from] ProgramQueryError),
    /// Destination semantic-program construction failed.
    #[error("semantic AD program construction failed: {0}")]
    Build(#[from] ProgramBuildError),
    /// An extension-owned semantic AD rule failed.
    #[error("semantic extension AD failed: {0}")]
    Extension(#[from] SemanticAdError),
    /// The transformed program could not be frozen atomically.
    #[error("semantic AD program finalization failed: {0}")]
    Finish(#[from] ProgramFinishError),
    /// The semantic AD transform cache could not be accessed.
    #[error("semantic AD transform cache failed: {0}")]
    Cache(#[source] tenferro_runtime::Error),
}

/// One frozen derivative program plus ordered derivative input/output maps.
///
/// Original primal inputs retain their source order. Active derivative seed
/// inputs are appended in source order. Program outputs contain only active
/// derivative values, also in source order; `None` records an inactive value.
#[derive(Clone, Debug)]
pub struct SemanticAdProgram {
    frozen: FrozenProgram,
    derivative_input_indices: Box<[Option<usize>]>,
    derivative_output_indices: Box<[Option<usize>]>,
}

/// A pair of optional AD values, e.g. the two halves of a split cotangent.
type AdPair<V> = (AdValue<V>, AdValue<V>);

struct ValueShapePlan {
    shape: Vec<DimExpr>,
    dynamic_axes: Vec<usize>,
}

impl SemanticAdProgram {
    /// Borrow the frozen derivative program.
    pub const fn frozen(&self) -> &FrozenProgram {
        &self.frozen
    }

    /// Return transformed-program input indices for ordered derivative seeds.
    pub fn derivative_input_indices(&self) -> &[Option<usize>] {
        &self.derivative_input_indices
    }

    /// Return transformed-program output indices for ordered derivatives.
    pub fn derivative_output_indices(&self) -> &[Option<usize>] {
        &self.derivative_output_indices
    }

    /// Consume this result and return the frozen derivative program.
    pub fn into_frozen(self) -> FrozenProgram {
        self.frozen
    }

    /// Close the derivative program as a sub-program.
    ///
    /// Its parameters are the derivative program's inputs without a tensor
    /// binding, in order. An operation can carry the result, and
    /// [`SemanticProgramBuilder::inline`] applies it once.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
    /// use tenferro_ad::semantic_transform::semantic_vjp;
    /// use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
    /// use tenferro_runtime::DType;
    ///
    /// let mut builder = SemanticProgramBuilder::new();
    /// let x = builder.input(ProgramInputSpec::new(DType::F64, [3.into()]))?;
    /// let y = builder.add_op(CoreSemanticOp::Neg, &[x])?[0];
    /// let source = builder.finish(&[y])?;
    /// let vjp = semantic_vjp(&source, &[true], &[true], &SemanticExtensionRuleSet::new())?;
    /// let pullback = vjp.into_subprogram()?;
    /// assert_eq!(pullback.subprogram().parameter_count(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ProgramFinishError::SnapshotRebuild`] when a derivative program
    /// with bound inputs cannot be rebuilt with those inputs last, and otherwise
    /// the errors of
    /// [`Subprogram::close`](tenferro_runtime::program::Subprogram::close).
    pub fn into_subprogram(self) -> Result<RecordedProgram, ProgramFinishError> {
        Subprogram::close(self.frozen)
    }

    pub(crate) fn with_input_prefix_bindings_from(
        &self,
        source: &FrozenProgram,
    ) -> Result<Self, ProgramFinishError> {
        Ok(Self {
            frozen: self.frozen.with_input_prefix_bindings_from(source)?,
            derivative_input_indices: self.derivative_input_indices.clone(),
            derivative_output_indices: self.derivative_output_indices.clone(),
        })
    }
}

/// Build a forward-mode derivative program.
///
/// `active_inputs` follows source-program input order. Each active input gets
/// one appended tangent seed. The result maps source outputs to compact
/// derivative-program outputs.
///
/// # Errors
///
/// Returns [`SemanticAdTransformError::ActivityArity`] for a mask-length
/// mismatch, [`SemanticAdTransformError::Extension`] for a rejected extension
/// rule, or the corresponding `Query`, `Build`, `Finish`, or unsupported
/// operation/metadata variant for failures encountered during transformation.
pub fn semantic_jvp(
    input: &FrozenProgram,
    active_inputs: &[bool],
    rules: &SemanticExtensionRuleSet,
) -> Result<SemanticAdProgram, SemanticAdTransformError> {
    semantic_jvp_in(input, active_inputs, SubprogramAd::new(rules, None))
}

/// [`semantic_jvp`] inside a transform that may have a cache.
pub(crate) fn semantic_jvp_in(
    input: &FrozenProgram,
    active_inputs: &[bool],
    ad: SubprogramAd<'_>,
) -> Result<SemanticAdProgram, SemanticAdTransformError> {
    let active_outputs = vec![true; input.program.outputs().len()];
    semantic_jvp_with_saved_outputs(input, active_inputs, &active_outputs, ad, &[])
        .map(|(program, _)| program)
}

/// Forward-mode derivative program that binds declared saved primal outputs as
/// extra inputs, pruning the imported primal operation when nothing else reads
/// it.
///
/// Mirrors [`semantic_vjp_with_saved_outputs`]: `active_outputs` selects the
/// source outputs whose tangents are requested; the others get none.
/// `saved_outputs` lists source output indices whose concrete values are
/// already retained by the eager trace. Returns the pruned derivative program
/// and the derivative-program input index of each saved output (in
/// `saved_outputs` order).
pub(crate) fn semantic_jvp_with_saved_outputs(
    input: &FrozenProgram,
    active_inputs: &[bool],
    active_outputs: &[bool],
    ad: SubprogramAd<'_>,
    saved_outputs: &[usize],
) -> Result<(SemanticAdProgram, Vec<usize>), SemanticAdTransformError> {
    let (program, saved_input_indices, _) = semantic_jvp_inner(
        input,
        active_inputs,
        active_outputs,
        ad,
        None,
        saved_outputs,
        false,
    )?;
    Ok((program, saved_input_indices))
}

/// Forward-mode derivative program that also returns the requested primal outputs,
/// before dead-operation pruning.
///
/// `derivative_output_indices()` has one entry per source output for the
/// tangents, followed by one entry per source output for the primal values
/// (`None` where `primal_outputs` is false, so the program does not compute a
/// primal nobody reads).
/// The eager per-variant forward walk (tenferro-rs#2786) uses this to carry
/// primal values from node to node without a stored residual. The unpruned
/// program lets the residual audit identify the imported primal operation among
/// all matching operations, which pruning would hide.
#[cfg(test)]
pub(crate) fn semantic_jvp_with_primal_outputs_and_unpruned(
    input: &FrozenProgram,
    active_inputs: &[bool],
    primal_outputs: &[bool],
    ad: SubprogramAd<'_>,
) -> Result<(SemanticAdProgram, FrozenProgram), SemanticAdTransformError> {
    let active_outputs = vec![true; input.program.outputs().len()];
    let (program, _, unpruned) = semantic_jvp_inner(
        input,
        active_inputs,
        &active_outputs,
        ad,
        Some(primal_outputs),
        &[],
        true,
    )?;
    Ok((program, unpruned.expect("unpruned derivative requested")))
}

fn semantic_jvp_inner(
    input: &FrozenProgram,
    active_inputs: &[bool],
    active_outputs: &[bool],
    ad: SubprogramAd<'_>,
    primal_mask: Option<&[bool]>,
    saved_outputs: &[usize],
    keep_unpruned: bool,
) -> Result<(SemanticAdProgram, Vec<usize>, Option<FrozenProgram>), SemanticAdTransformError> {
    validate_activity(
        SemanticTransformRole::Jvp,
        "active_inputs",
        input.program.inputs().len(),
        active_inputs.len(),
    )?;
    let mut builder = SemanticProgramBuilder::new();
    let mut values = import_source(input, &mut builder)?;
    let mut next_input = input.program.inputs().len();
    let mut saved_input_indices = Vec::with_capacity(saved_outputs.len());
    for &output_index in saved_outputs {
        let source = input.program.outputs()[output_index];
        let imported = values[&source];
        let saved = builder.input(ProgramInputSpec::from_metadata(
            builder.value_metadata(imported)?.clone(),
        ))?;
        saved_input_indices.push(next_input);
        next_input += 1;
        values.insert(source, saved);
    }
    let builder = RefCell::new(builder);
    let mut derivative_input_indices = vec![None; input.program.inputs().len()];
    let operations: Vec<_> = input.program.operations().collect();
    // The walk derives output liveness from the outputs it is given.
    let requested_outputs: Vec<_> = input
        .program
        .outputs()
        .iter()
        .zip(active_outputs)
        .filter_map(|(&output, &active)| active.then_some(output))
        .collect();
    let graph = WalkGraph {
        inputs: input.program.inputs(),
        outputs: &requested_outputs,
        operations: &operations,
        operation_inputs: |operation: &SemanticOperationView<'_>| operation.inputs(),
        operation_outputs: |operation: &SemanticOperationView<'_>| operation.outputs(),
    };
    let mut requested_tangents = jvp_walk(
        &graph,
        active_inputs,
        |index, source| {
            let mut builder = builder.borrow_mut();
            let imported_source = values[&source];
            let metadata = builder.value_metadata(imported_source)?.clone();
            let tangent = builder.input(ProgramInputSpec::from_metadata(metadata))?;
            derivative_input_indices[index] = Some(next_input);
            next_input += 1;
            Ok::<_, SemanticAdTransformError>(tangent)
        },
        |operation, tangent_inputs, live_outputs| {
            let mut builder = builder.borrow_mut();
            let tangent_inputs: Vec<_> = tangent_inputs
                .iter()
                .map(|value| value.map_or(AdValue::Absent, AdValue::Value))
                .collect();
            let tangent_outputs = match operation.op() {
                SemanticOpRef::Extension(_) => SemanticExtensionRuleSet::linearize_operation_with(
                    ad,
                    *operation,
                    &mapped_values(operation.inputs(), &values),
                    &mapped_values(operation.outputs(), &values),
                    &tangent_inputs,
                    live_outputs,
                    &mut builder,
                )?
                .tangent_outputs()
                .into(),
                SemanticOpRef::Core(op) => linearize_core(
                    op,
                    &mapped_values(operation.inputs(), &values),
                    &mapped_values(operation.outputs(), &values),
                    &tangent_inputs,
                    &mut *builder,
                )?,
                _ => {
                    return Err(SemanticAdTransformError::UnsupportedOperationVariant {
                        role: SemanticTransformRole::Jvp,
                    });
                }
            };
            Ok(tangent_outputs
                .iter()
                .map(|value| value.value())
                .collect::<Vec<_>>())
        },
    )?
    .into_iter();
    let mut outputs: Vec<AdValue> = active_outputs
        .iter()
        .map(|&active| {
            let tangent = if active {
                requested_tangents.next().flatten()
            } else {
                None
            };
            tangent.map_or(AdValue::Absent, AdValue::Value)
        })
        .collect();
    if let Some(mask) = primal_mask {
        outputs.extend(
            input
                .program
                .outputs()
                .iter()
                .enumerate()
                .map(|(index, source)| {
                    if mask.get(index).copied().unwrap_or(false) {
                        AdValue::Value(values[source])
                    } else {
                        AdValue::Absent
                    }
                }),
        );
    }
    let (program, unpruned) = finish_derivative_with_unpruned(
        builder.into_inner(),
        derivative_input_indices,
        outputs,
        keep_unpruned,
    )?;
    Ok((program, saved_input_indices, unpruned))
}

/// Build a reverse-mode derivative program using extension semantic rules.
///
/// `active_inputs` selects requested source-input cotangents and
/// `active_outputs` selects source outputs that receive appended cotangent
/// seeds. Both masks follow source order.
///
/// # Errors
///
/// Returns [`SemanticAdTransformError::ActivityArity`] for a mask-length
/// mismatch, [`SemanticAdTransformError::Extension`] for a rejected extension
/// rule, or the corresponding `Query`, `Build`, `Finish`, or unsupported
/// operation/metadata variant for failures encountered during transformation.
pub fn semantic_vjp(
    input: &FrozenProgram,
    active_inputs: &[bool],
    active_outputs: &[bool],
    rules: &SemanticExtensionRuleSet,
) -> Result<SemanticAdProgram, SemanticAdTransformError> {
    semantic_vjp_in(
        input,
        active_inputs,
        active_outputs,
        SubprogramAd::new(rules, None),
    )
}

/// [`semantic_vjp`] inside a transform that may have a cache.
pub(crate) fn semantic_vjp_in(
    input: &FrozenProgram,
    active_inputs: &[bool],
    active_outputs: &[bool],
    ad: SubprogramAd<'_>,
) -> Result<SemanticAdProgram, SemanticAdTransformError> {
    semantic_vjp_with_saved_outputs(input, active_inputs, active_outputs, ad, &[])
        .map(|(program, _)| program)
}

// Execution-only specialization: saved primal values are coefficients of the
// VJP, not new differentiation targets. Keep the unspecialized derivative
// program for functional gradients so higher-order AD retains their producers.
pub(crate) fn semantic_vjp_with_saved_outputs(
    input: &FrozenProgram,
    active_inputs: &[bool],
    active_outputs: &[bool],
    ad: SubprogramAd<'_>,
    saved_outputs: &[usize],
) -> Result<(SemanticAdProgram, Vec<usize>), SemanticAdTransformError> {
    let emitted = emit_semantic_vjp(input, active_inputs, active_outputs, ad, saved_outputs)?;
    Ok((
        finish_derivative(
            emitted.builder,
            emitted.derivative_input_indices,
            emitted.outputs,
        )?,
        emitted.saved_input_indices,
    ))
}

/// A reverse-mode derivative program as the rules emitted it, before
/// [`finish_derivative`] prunes dead operations.
struct EmittedVjp {
    builder: SemanticProgramBuilder,
    derivative_input_indices: Vec<Option<usize>>,
    outputs: Vec<AdValue>,
    saved_input_indices: Vec<usize>,
}

fn emit_semantic_vjp(
    input: &FrozenProgram,
    active_inputs: &[bool],
    active_outputs: &[bool],
    ad: SubprogramAd<'_>,
    saved_outputs: &[usize],
) -> Result<EmittedVjp, SemanticAdTransformError> {
    validate_activity(
        SemanticTransformRole::Vjp,
        "active_inputs",
        input.program.inputs().len(),
        active_inputs.len(),
    )?;
    validate_activity(
        SemanticTransformRole::Vjp,
        "active_outputs",
        input.program.outputs().len(),
        active_outputs.len(),
    )?;
    let mut builder = SemanticProgramBuilder::new();
    let mut values = import_source(input, &mut builder)?;
    let operations: Vec<_> = input.program.operations().collect();
    let graph = WalkGraph {
        inputs: input.program.inputs(),
        outputs: input.program.outputs(),
        operations: &operations,
        operation_inputs: |operation: &SemanticOperationView<'_>| operation.inputs(),
        operation_outputs: |operation: &SemanticOperationView<'_>| operation.outputs(),
    };
    let mut walk = ReverseWalk::new(&graph, active_inputs);
    let mut derivative_input_indices = vec![None; input.program.outputs().len()];
    let mut next_input = input.program.inputs().len();
    for (index, source) in input.program.outputs().iter().copied().enumerate() {
        if active_outputs[index] {
            let imported_source = values[&source];
            let cotangent = builder.input(ProgramInputSpec::from_metadata(
                builder.value_metadata(imported_source)?.clone(),
            ))?;
            derivative_input_indices[index] = Some(next_input);
            next_input += 1;
            walk.accumulate(source, cotangent, |existing, new| {
                add_cotangents(&mut builder, existing, new)
            })?;
        }
    }

    let mut saved_input_indices = Vec::with_capacity(saved_outputs.len());
    for &output_index in saved_outputs {
        // INVARIANT: the eager caller supplies indices of the residual roots it
        // appended to this source program, never user-provided indices.
        let source = input.program.outputs()[output_index];
        let imported = values[&source];
        let saved = builder.input(ProgramInputSpec::from_metadata(
            builder.value_metadata(imported)?.clone(),
        ))?;
        saved_input_indices.push(next_input);
        next_input += 1;
        values.insert(source, saved);
    }

    let builder = RefCell::new(builder);
    walk.run(
        |operation, cotangent_outputs, active_operation_inputs| {
            let mut builder = builder.borrow_mut();
            let cotangent_outputs: Vec<_> = cotangent_outputs
                .iter()
                .map(|value| value.map_or(AdValue::Absent, AdValue::Value))
                .collect();
            let cotangent_inputs = match operation.op() {
                SemanticOpRef::Extension(op) => {
                    if ad.rules.lookup_primal_vjp(op.family_id()).is_some() {
                        SemanticExtensionRuleSet::primal_vjp_operation_with(
                            ad,
                            *operation,
                            &mapped_values(operation.inputs(), &values),
                            &mapped_values(operation.outputs(), &values),
                            &cotangent_outputs,
                            active_operation_inputs,
                            &mut builder,
                        )?
                    } else {
                        // Linearize runs only for its residuals: every tangent is
                        // absent, so a rule that emits tangent ops only for present
                        // tangents emits nothing else here, and the transpose rule
                        // receives `active_operation_inputs` to emit cotangents for
                        // the active inputs only (#2783).
                        let inactive_tangents = vec![AdValue::Absent; operation.inputs().len()];
                        let active_operation_outputs: Vec<_> = cotangent_outputs
                            .iter()
                            .map(|value| matches!(value, AdValue::Value(_)))
                            .collect();
                        let linearized = SemanticExtensionRuleSet::linearize_operation_with(
                            ad,
                            *operation,
                            &mapped_values(operation.inputs(), &values),
                            &mapped_values(operation.outputs(), &values),
                            &inactive_tangents,
                            &active_operation_outputs,
                            &mut builder,
                        )?;
                        SemanticExtensionRuleSet::linear_transpose_operation_with(
                            ad,
                            *operation,
                            &mapped_values(operation.inputs(), &values),
                            &mapped_values(operation.outputs(), &values),
                            &cotangent_outputs,
                            active_operation_inputs,
                            linearized.residuals(),
                            &mut builder,
                        )?
                    }
                }
                SemanticOpRef::Core(op) => vjp_core(
                    op,
                    &mapped_values(operation.inputs(), &values),
                    &mapped_values(operation.outputs(), &values),
                    &cotangent_outputs,
                    active_operation_inputs,
                    &mut *builder,
                )?,
                _ => {
                    return Err(SemanticAdTransformError::UnsupportedOperationVariant {
                        role: SemanticTransformRole::Vjp,
                    });
                }
            };
            Ok::<_, SemanticAdTransformError>(
                cotangent_inputs
                    .iter()
                    .map(|value| value.value())
                    .collect::<Vec<_>>(),
            )
        },
        |existing, new| add_cotangents(&mut *builder.borrow_mut(), existing, new),
    )?;
    let builder = builder.into_inner();
    let outputs = walk
        .finish(active_inputs)
        .into_iter()
        .map(|value| value.map_or(AdValue::Absent, AdValue::Value))
        .collect();
    Ok(EmittedVjp {
        builder,
        derivative_input_indices,
        outputs,
        saved_input_indices,
    })
}

fn import_source(
    input: &FrozenProgram,
    builder: &mut SemanticProgramBuilder,
) -> Result<HashMap<ProgramValue, ProgramValue>, SemanticAdTransformError> {
    let mut source_values = input.program.inputs().to_vec();
    source_values.extend(
        input
            .program
            .operations()
            .flat_map(|operation| operation.outputs().iter().copied()),
    );
    // The import keeps the source's symbolic extents and only re-attaches the
    // bindings, so a rule that emits a literal length (pad, slice, concatenate)
    // reads it from the binding rather than making the whole derivative program
    // concrete. `Reshape`/`BroadcastInDim` payloads therefore stay symbolic, and the
    // final import maps these inputs back onto the live traced values.
    let imported = builder.import(ProgramImport {
        program: input.program.as_ref(),
        bindings: Some(&input.bindings),
        roots: &source_values,
        input_map: &[],
    })?;
    Ok(source_values
        .into_iter()
        .zip(imported.roots().iter().copied())
        .collect())
}

fn mapped_values(
    source: &[ProgramValue],
    values: &HashMap<ProgramValue, ProgramValue>,
) -> Vec<ProgramValue> {
    source.iter().map(|value| values[value]).collect()
}

/// Merge two cotangent contributions with a semantic `Add`; tidu decides when.
fn add_cotangents<E: AdEmitter>(
    builder: &mut E,
    existing: E::Value,
    new: E::Value,
) -> Result<E::Value, SemanticAdTransformError> {
    Ok(builder.add_op(CoreSemanticOp::Add, &[existing, new])?[0])
}

pub(crate) fn linearize_core<E: AdEmitter>(
    op: &CoreSemanticOp,
    primal_inputs: &[E::Value],
    primal_outputs: &[E::Value],
    tangent_inputs: &[AdValue<E::Value>],
    builder: &mut E,
) -> Result<Box<[AdValue<E::Value>]>, SemanticAdTransformError> {
    let output = match op {
        CoreSemanticOp::Add => add_ad_values(builder, tangent_inputs[0], tangent_inputs[1])?,
        CoreSemanticOp::Sub => sub_ad_values(builder, tangent_inputs[0], tangent_inputs[1])?,
        CoreSemanticOp::Mul => {
            let lhs = multiply_ad_value(builder, tangent_inputs[0], primal_inputs[1])?;
            let rhs = multiply_ad_value(builder, tangent_inputs[1], primal_inputs[0])?;
            add_ad_values(builder, lhs, rhs)?
        }
        CoreSemanticOp::Div => {
            let lhs = divide_ad_value(builder, tangent_inputs[0], primal_inputs[1])?;
            let rhs = div_denominator_term(
                builder,
                tangent_inputs[1],
                primal_inputs[0],
                primal_inputs[1],
            )?;
            sub_ad_values(builder, lhs, rhs)?
        }
        CoreSemanticOp::Pow => {
            let lhs = if matches!(tangent_inputs[0], AdValue::Value(_)) {
                let one = one_like(builder, primal_inputs[1], SemanticTransformRole::Jvp)?;
                let exponent_minus_one =
                    builder.add_op(CoreSemanticOp::Sub, &[primal_inputs[1], one])?[0];
                let power = builder
                    .add_op(CoreSemanticOp::Pow, &[primal_inputs[0], exponent_minus_one])?[0];
                let coefficient =
                    builder.add_op(CoreSemanticOp::Mul, &[primal_inputs[1], power])?[0];
                multiply_ad_value(builder, tangent_inputs[0], coefficient)?
            } else {
                AdValue::Absent
            };
            let rhs = if matches!(tangent_inputs[1], AdValue::Value(_)) {
                let log = builder.add_op(CoreSemanticOp::Log, &[primal_inputs[0]])?[0];
                let power =
                    builder.add_op(CoreSemanticOp::Pow, &[primal_inputs[0], primal_inputs[1]])?[0];
                let coefficient = builder.add_op(CoreSemanticOp::Mul, &[log, power])?[0];
                multiply_ad_value(builder, tangent_inputs[1], coefficient)?
            } else {
                AdValue::Absent
            };
            add_ad_values(builder, lhs, rhs)?
        }
        CoreSemanticOp::Xlogy => {
            // Partials are intentionally asymmetric at (a = 0, b = 0):
            // - d/da = log(b), evaluated via `xlogy(da, b)` so `da = 0` yields `0`, while
            //   non-zero `da` at `b = 0` preserves `da * (-inf)`.
            // - d/db = where(a == 0, 0, a / b), so `a = 0` overrides `0 / 0 = NaN` with `0`.
            let lhs = match tangent_inputs[0] {
                AdValue::Value(da) => AdValue::Value(
                    builder.add_op(CoreSemanticOp::Xlogy, &[da, primal_inputs[1]])?[0],
                ),
                AdValue::Absent => AdValue::Absent,
            };
            let rhs = match tangent_inputs[1] {
                AdValue::Value(db) => {
                    let zero =
                        zero_constant_like(builder, primal_inputs[0], SemanticTransformRole::Jvp)?;
                    let a_is_zero = builder.add_op(
                        CoreSemanticOp::Compare(CompareDir::Eq),
                        &[primal_inputs[0], zero],
                    )?[0];
                    let scaled = builder.add_op(CoreSemanticOp::Mul, &[db, primal_inputs[0]])?[0];
                    let quotient =
                        builder.add_op(CoreSemanticOp::Div, &[scaled, primal_inputs[1]])?[0];
                    // Relies on `Select` broadcasting `a_is_zero` and `zero` (shaped like
                    // `primal_inputs[0]`) to the shape of `quotient`.
                    AdValue::Value(
                        builder.add_op(CoreSemanticOp::Select, &[a_is_zero, zero, quotient])?[0],
                    )
                }
                AdValue::Absent => AdValue::Absent,
            };
            add_ad_values(builder, lhs, rhs)?
        }
        CoreSemanticOp::DotGeneral { config } => {
            linearize_dot_general(builder, primal_inputs, tangent_inputs, config)?
        }
        CoreSemanticOp::Abs => {
            let input_dtype = builder.value_metadata(primal_inputs[0])?.dtype();
            let sign = builder.add_op(CoreSemanticOp::Sign, &[primal_inputs[0]])?[0];
            let coefficient = if is_complex_dtype(input_dtype) {
                builder.add_op(CoreSemanticOp::Conj, &[sign])?[0]
            } else {
                sign
            };
            let tangent = multiply_ad_value(builder, tangent_inputs[0], coefficient)?;
            convert_ad_value(builder, tangent, input_dtype, abs_output_dtype(input_dtype))?
        }
        CoreSemanticOp::Sign => linearize_sign(builder, primal_inputs[0], tangent_inputs[0])?,
        CoreSemanticOp::Maximum | CoreSemanticOp::Minimum => {
            linearize_extrema(builder, op, primal_inputs, tangent_inputs)?
        }
        CoreSemanticOp::Select => select_ad_values(
            builder,
            primal_inputs[0],
            tangent_inputs[1],
            tangent_inputs[2],
        )?,
        CoreSemanticOp::Clamp => linearize_clamp(builder, primal_inputs, tangent_inputs)?,
        CoreSemanticOp::Neg | CoreSemanticOp::Conj => {
            unary_ad_value(builder, op.clone(), tangent_inputs[0])?
        }
        CoreSemanticOp::Exp
        | CoreSemanticOp::Log
        | CoreSemanticOp::Sin
        | CoreSemanticOp::Cos
        | CoreSemanticOp::Tanh
        | CoreSemanticOp::Sqrt
        | CoreSemanticOp::Rsqrt
        | CoreSemanticOp::Expm1
        | CoreSemanticOp::Log1p
        | CoreSemanticOp::Erf
        | CoreSemanticOp::Erfc
        | CoreSemanticOp::Sigmoid
        | CoreSemanticOp::Silu
        | CoreSemanticOp::Softplus
        | CoreSemanticOp::Gelu
        | CoreSemanticOp::GeluTanh => linearize_analytic_unary(
            builder,
            op,
            primal_inputs[0],
            primal_outputs[0],
            tangent_inputs[0],
        )?,
        CoreSemanticOp::Transpose { .. }
        | CoreSemanticOp::Reshape { .. }
        | CoreSemanticOp::BroadcastInDim { .. }
        | CoreSemanticOp::ReduceSum { .. }
        | CoreSemanticOp::ExtractDiag { .. }
        | CoreSemanticOp::EmbedDiag { .. }
        | CoreSemanticOp::Tril { .. }
        | CoreSemanticOp::Triu { .. }
        | CoreSemanticOp::Slice(_)
        | CoreSemanticOp::Pad(_)
        | CoreSemanticOp::Reverse { .. } => {
            linearize_unary_core(builder, op.clone(), primal_inputs, tangent_inputs[0])?
        }
        CoreSemanticOp::ReduceSumSquares { axes } => core_reductions::linearize_sum_squares(
            builder,
            primal_inputs[0],
            tangent_inputs[0],
            axes,
        )?,
        CoreSemanticOp::Concatenate { axis, input_count } => {
            linearize_concatenate(builder, primal_inputs, tangent_inputs, *axis, *input_count)?
        }
        CoreSemanticOp::Gather(_)
        | CoreSemanticOp::GatherDynamicSliceSizes { .. }
        | CoreSemanticOp::Scatter(_)
        | CoreSemanticOp::DynamicSlice { .. }
        | CoreSemanticOp::DynamicUpdateSlice => {
            linearize_indexing(builder, op, primal_inputs, tangent_inputs)?
        }
        CoreSemanticOp::DynamicTruncate { .. } | CoreSemanticOp::PadToMatch { .. } => {
            linearize_dynamic_shape(builder, op, primal_inputs, tangent_inputs[0])?
        }
        CoreSemanticOp::Convert { from, to } => {
            if is_differentiable_dtype(*from) && is_differentiable_dtype(*to) {
                linearize_unary_core(builder, op.clone(), primal_inputs, tangent_inputs[0])?
            } else {
                AdValue::Absent
            }
        }
        CoreSemanticOp::Softmax { axis, log, .. } => {
            let row = SoftmaxRow::new(*axis, *log, primal_inputs.get(1).copied());
            linearize_softmax(builder, row, primal_outputs[0], tangent_inputs[0])?
        }
        CoreSemanticOp::SoftmaxVjp { axis, log, .. } => {
            let row = SoftmaxRow::new(*axis, *log, primal_inputs.get(2).copied());
            linearize_softmax_vjp(builder, row, primal_inputs, tangent_inputs)?
        }
        CoreSemanticOp::NormRow {
            axis,
            center,
            weight,
            bias,
            ..
        } => {
            let affine = (*weight, *bias);
            let node = NormForward::new(*axis, *center, affine, primal_inputs, primal_outputs);
            let outputs = node.linearize(builder, primal_inputs, tangent_inputs)?;
            return Ok(outputs.into_boxed_slice());
        }
        CoreSemanticOp::NormRowVjpInput {
            axis,
            center,
            weight,
        } => {
            let weight = weight.then(|| primal_inputs[primal_inputs.len() - 1]);
            let node = NormBackward::new(*axis, *center, primal_inputs);
            node.linearize_input(builder, weight, tangent_inputs)?
        }
        CoreSemanticOp::NormRowVjpParams {
            axis,
            center,
            weight,
            bias,
        } => {
            let node = NormBackward::new(*axis, *center, primal_inputs);
            let outputs = node.linearize_params(builder, (*weight, *bias), tangent_inputs)?;
            return Ok(outputs.into_boxed_slice());
        }
        CoreSemanticOp::ReduceProd { .. }
        | CoreSemanticOp::ReduceMax { .. }
        | CoreSemanticOp::ReduceMin { .. } => {
            linearize_nonlinear_reduction(builder, op, primal_inputs, tangent_inputs[0])?
        }
        CoreSemanticOp::Rem => linearize_rem(builder, primal_inputs, tangent_inputs)?,
        CoreSemanticOp::Compare(_)
        | CoreSemanticOp::ShapeOf { .. }
        | CoreSemanticOp::Constant { .. } => AdValue::Absent,
        _ => return Err(unsupported_core(SemanticTransformRole::Jvp, op)),
    };
    Ok([output].into())
}

// These direct semantic VJPs consume outputs, unlike the lower-level linear
// transpose adapters, whose residual contract exposes only their inputs.
pub(crate) fn eager_core_residual_spec(
    op: &tenferro_ops::std_tensor_op::StdTensorOp,
) -> crate::semantic_extension::ResidualSpec {
    tenferro_ops::ad::primitive_residual_spec(op).unwrap_or_default()
}

pub(crate) fn vjp_core<E: AdEmitter>(
    op: &CoreSemanticOp,
    primal_inputs: &[E::Value],
    primal_outputs: &[E::Value],
    cotangent_outputs: &[AdValue<E::Value>],
    active_inputs: &[bool],
    builder: &mut E,
) -> Result<Box<[AdValue<E::Value>]>, SemanticAdTransformError> {
    let cotangent = cotangent_outputs[0];
    let inputs = match op {
        CoreSemanticOp::Add => vec![
            active_cotangent(builder, cotangent, active_inputs[0], primal_inputs[0])?,
            active_cotangent(builder, cotangent, active_inputs[1], primal_inputs[1])?,
        ],
        // The multi-input rules below emit the ops of input `i`'s cotangent only
        // when `active_inputs[i]` holds. An inactive side is `Absent` with no
        // op behind it, so op-by-op (eager) execution never runs work whose
        // result is discarded, with or without dead-op pruning (#2783).
        CoreSemanticOp::Sub => {
            let rhs = if active_inputs[1] {
                let negated = unary_ad_value(builder, CoreSemanticOp::Neg, cotangent)?;
                normalize_ad_value(builder, negated, true, primal_inputs[1])?
            } else {
                AdValue::Absent
            };
            vec![
                active_cotangent(builder, cotangent, active_inputs[0], primal_inputs[0])?,
                rhs,
            ]
        }
        CoreSemanticOp::Mul => {
            // Coefficients first, then products, as before gating: each is
            // emitted only for an active side.
            let rhs_coefficient = if active_inputs[0] {
                Some(conjugate_if_complex(builder, primal_inputs[1])?)
            } else {
                None
            };
            let lhs_coefficient = if active_inputs[1] {
                Some(conjugate_if_complex(builder, primal_inputs[0])?)
            } else {
                None
            };
            let lhs = match rhs_coefficient {
                Some(coefficient) => {
                    let lhs = multiply_ad_value(builder, cotangent, coefficient)?;
                    normalize_ad_value(builder, lhs, true, primal_inputs[0])?
                }
                None => AdValue::Absent,
            };
            let rhs = match lhs_coefficient {
                Some(coefficient) => {
                    let rhs = multiply_ad_value(builder, cotangent, coefficient)?;
                    normalize_ad_value(builder, rhs, true, primal_inputs[1])?
                }
                None => AdValue::Absent,
            };
            vec![lhs, rhs]
        }
        CoreSemanticOp::Div => {
            // Both sides read `conj(b)`, and the walk calls a rule only when
            // some input is active, so it is emitted once and always used.
            let rhs_coefficient = conjugate_if_complex(builder, primal_inputs[1])?;
            let lhs = if active_inputs[0] {
                let lhs = divide_ad_value(builder, cotangent, rhs_coefficient)?;
                normalize_ad_value(builder, lhs, true, primal_inputs[0])?
            } else {
                AdValue::Absent
            };
            let rhs = if active_inputs[1] {
                let lhs_coefficient = conjugate_if_complex(builder, primal_inputs[0])?;
                let rhs =
                    div_denominator_term(builder, cotangent, lhs_coefficient, rhs_coefficient)?;
                let rhs = unary_ad_value(builder, CoreSemanticOp::Neg, rhs)?;
                normalize_ad_value(builder, rhs, true, primal_inputs[1])?
            } else {
                AdValue::Absent
            };
            vec![lhs, rhs]
        }
        CoreSemanticOp::Pow => {
            let lhs = if active_inputs[0] {
                let one = one_like(builder, primal_inputs[1], SemanticTransformRole::Vjp)?;
                let exponent_minus_one =
                    builder.add_op(CoreSemanticOp::Sub, &[primal_inputs[1], one])?[0];
                let power = builder
                    .add_op(CoreSemanticOp::Pow, &[primal_inputs[0], exponent_minus_one])?[0];
                let coefficient =
                    builder.add_op(CoreSemanticOp::Mul, &[primal_inputs[1], power])?[0];
                let coefficient = conjugate_if_complex(builder, coefficient)?;
                multiply_ad_value(builder, cotangent, coefficient)?
            } else {
                AdValue::Absent
            };
            let rhs = if active_inputs[1] {
                let log = builder.add_op(CoreSemanticOp::Log, &[primal_inputs[0]])?[0];
                let coefficient =
                    builder.add_op(CoreSemanticOp::Mul, &[log, primal_outputs[0]])?[0];
                let coefficient = conjugate_if_complex(builder, coefficient)?;
                multiply_ad_value(builder, cotangent, coefficient)?
            } else {
                AdValue::Absent
            };
            vec![
                normalize_ad_value(builder, lhs, active_inputs[0], primal_inputs[0])?,
                normalize_ad_value(builder, rhs, active_inputs[1], primal_inputs[1])?,
            ]
        }
        CoreSemanticOp::Xlogy => {
            // Same asymmetric zero convention as `linearize_core` at (a = 0, b = 0):
            // `d/da = xlogy(g, b)` gives `g * (-inf)` for non-zero `g` (0 when `g = 0`),
            // while `d/db = where(a == 0, 0, g * a / b)` returns `0` instead of `NaN`.
            let lhs = if active_inputs[0] {
                match cotangent {
                    AdValue::Value(g) => AdValue::Value(
                        builder.add_op(CoreSemanticOp::Xlogy, &[g, primal_inputs[1]])?[0],
                    ),
                    AdValue::Absent => AdValue::Absent,
                }
            } else {
                AdValue::Absent
            };
            let rhs = if active_inputs[1] {
                match cotangent {
                    AdValue::Value(g) => {
                        let zero = zero_constant_like(
                            builder,
                            primal_inputs[0],
                            SemanticTransformRole::Vjp,
                        )?;
                        let a_is_zero = builder.add_op(
                            CoreSemanticOp::Compare(CompareDir::Eq),
                            &[primal_inputs[0], zero],
                        )?[0];
                        let scaled =
                            builder.add_op(CoreSemanticOp::Mul, &[g, primal_inputs[0]])?[0];
                        let quotient =
                            builder.add_op(CoreSemanticOp::Div, &[scaled, primal_inputs[1]])?[0];
                        // Relies on `Select` broadcasting `a_is_zero` and `zero` (shaped like
                        // `primal_inputs[0]`) to the shape of `quotient`.
                        AdValue::Value(
                            builder.add_op(CoreSemanticOp::Select, &[a_is_zero, zero, quotient])?
                                [0],
                        )
                    }
                    AdValue::Absent => AdValue::Absent,
                }
            } else {
                AdValue::Absent
            };
            vec![
                normalize_ad_value(builder, lhs, active_inputs[0], primal_inputs[0])?,
                normalize_ad_value(builder, rhs, active_inputs[1], primal_inputs[1])?,
            ]
        }
        CoreSemanticOp::DotGeneral { config } => {
            dot_general_vjp(builder, primal_inputs, cotangent, active_inputs, config)?
        }
        CoreSemanticOp::Abs => {
            let input_dtype = builder.value_metadata(primal_inputs[0])?.dtype();
            let output_dtype = abs_output_dtype(input_dtype);
            let cotangent = convert_ad_value(builder, cotangent, output_dtype, input_dtype)?;
            let sign = builder.add_op(CoreSemanticOp::Sign, &[primal_inputs[0]])?[0];
            let cotangent = multiply_ad_value(builder, cotangent, sign)?;
            vec![normalize_ad_value(
                builder,
                cotangent,
                active_inputs[0],
                primal_inputs[0],
            )?]
        }
        CoreSemanticOp::Sign => vec![AdValue::Absent],
        CoreSemanticOp::Maximum | CoreSemanticOp::Minimum => extrema_vjp(
            builder,
            primal_inputs,
            primal_outputs[0],
            cotangent,
            active_inputs,
        )?,
        CoreSemanticOp::Select => {
            let (on_true, on_false) = split_select_cotangent(
                builder,
                primal_inputs[0],
                cotangent,
                active_inputs[1],
                active_inputs[2],
            )?;
            vec![
                AdValue::Absent,
                normalize_ad_value(builder, on_true, active_inputs[1], primal_inputs[1])?,
                normalize_ad_value(builder, on_false, active_inputs[2], primal_inputs[2])?,
            ]
        }
        CoreSemanticOp::Clamp => clamp_vjp(builder, primal_inputs, cotangent, active_inputs)?,
        CoreSemanticOp::Neg => {
            let negated = unary_ad_value(builder, CoreSemanticOp::Neg, cotangent)?;
            vec![normalize_ad_value(
                builder,
                negated,
                active_inputs[0],
                primal_inputs[0],
            )?]
        }
        CoreSemanticOp::Conj => {
            let conjugated = unary_ad_value(builder, CoreSemanticOp::Conj, cotangent)?;
            vec![normalize_ad_value(
                builder,
                conjugated,
                active_inputs[0],
                primal_inputs[0],
            )?]
        }
        CoreSemanticOp::Exp
        | CoreSemanticOp::Log
        | CoreSemanticOp::Sin
        | CoreSemanticOp::Cos
        | CoreSemanticOp::Tanh
        | CoreSemanticOp::Sqrt
        | CoreSemanticOp::Rsqrt
        | CoreSemanticOp::Expm1
        | CoreSemanticOp::Log1p
        | CoreSemanticOp::Erf
        | CoreSemanticOp::Erfc
        | CoreSemanticOp::Sigmoid
        | CoreSemanticOp::Silu
        | CoreSemanticOp::Softplus
        | CoreSemanticOp::Gelu
        | CoreSemanticOp::GeluTanh => {
            let coefficient = match op {
                CoreSemanticOp::Exp => primal_outputs[0],
                CoreSemanticOp::Tanh => {
                    let y = primal_outputs[0];
                    let square = builder.add_op(CoreSemanticOp::Mul, &[y, y])?[0];
                    let one = one_like(builder, y, SemanticTransformRole::Vjp)?;
                    builder.add_op(CoreSemanticOp::Sub, &[one, square])?[0]
                }
                CoreSemanticOp::Sqrt => {
                    // 1 / (2 sqrt(x)), from the saved output.
                    let y = primal_outputs[0];
                    let twice = builder.add_op(CoreSemanticOp::Add, &[y, y])?[0];
                    let one = one_like(builder, y, SemanticTransformRole::Vjp)?;
                    builder.add_op(CoreSemanticOp::Div, &[one, twice])?[0]
                }
                CoreSemanticOp::Rsqrt => {
                    // -rsqrt(x) / (2 x), from the saved output and input.
                    let negated = builder.add_op(CoreSemanticOp::Neg, &[primal_outputs[0]])?[0];
                    let twice = builder
                        .add_op(CoreSemanticOp::Add, &[primal_inputs[0], primal_inputs[0]])?[0];
                    builder.add_op(CoreSemanticOp::Div, &[negated, twice])?[0]
                }
                CoreSemanticOp::Sigmoid => {
                    // sigmoid(x) * sigmoid(-x), from the saved output and input.
                    sigmoid_slope_from_output(builder, primal_inputs[0], primal_outputs[0])?
                }
                _ => analytic_unary_coefficient(
                    builder,
                    op,
                    primal_inputs[0],
                    SemanticTransformRole::Vjp,
                )?,
            };
            let coefficient = conjugate_if_complex(builder, coefficient)?;
            let cotangent = multiply_ad_value(builder, cotangent, coefficient)?;
            vec![normalize_ad_value(
                builder,
                cotangent,
                active_inputs[0],
                primal_inputs[0],
            )?]
        }
        CoreSemanticOp::Transpose { perm } => {
            let transposed = unary_ad_value(
                builder,
                CoreSemanticOp::Transpose {
                    perm: inverse_permutation(perm),
                },
                cotangent,
            )?;
            primary_cotangent(builder, transposed, active_inputs, primal_inputs, false)?
        }
        CoreSemanticOp::Reshape { .. } => {
            let reshaped = reshape_ad_value_to_input(builder, cotangent, primal_inputs[0])?;
            primary_cotangent(builder, reshaped, active_inputs, primal_inputs, false)?
        }
        CoreSemanticOp::BroadcastInDim { dims, .. } => {
            let reduced =
                transpose_broadcast(builder, cotangent, primal_inputs[0], dims.as_slice())?;
            primary_cotangent(builder, reduced, active_inputs, primal_inputs, false)?
        }
        CoreSemanticOp::Convert { from, to } => {
            let converted = if is_differentiable_dtype(*from) && is_differentiable_dtype(*to) {
                unary_ad_value(
                    builder,
                    CoreSemanticOp::Convert {
                        from: *to,
                        to: *from,
                    },
                    cotangent,
                )?
            } else {
                AdValue::Absent
            };
            primary_cotangent(builder, converted, active_inputs, primal_inputs, false)?
        }
        CoreSemanticOp::ReduceSum { axes } => {
            let input_shape = value_shape_plan(
                builder,
                primal_inputs[0],
                SemanticTransformRole::Vjp,
                "reduce-sum input",
            )?;
            let dims: Vec<usize> = (0..input_shape.shape.len())
                .filter(|axis| !axes.contains(axis))
                .collect();
            let broadcast = broadcast_ad_value_in_dim_to_shape(
                builder,
                cotangent,
                &input_shape,
                dims,
                primal_inputs[0],
            )?;
            let broadcast = truncate_ad_value_to_dynamic_axes(
                builder,
                broadcast,
                primal_inputs[0],
                &input_shape.dynamic_axes,
            )?;
            primary_cotangent(builder, broadcast, active_inputs, primal_inputs, false)?
        }
        CoreSemanticOp::ReduceSumSquares { axes } => core_reductions::sum_squares_vjp(
            builder,
            primal_inputs[0],
            cotangent,
            active_inputs[0],
            axes,
        )?,
        CoreSemanticOp::ExtractDiag { axis_a, axis_b } => {
            let embedded = unary_ad_value(
                builder,
                CoreSemanticOp::EmbedDiag {
                    axis_a: if axis_a < axis_b { *axis_a } else { axis_a - 1 },
                    axis_b: *axis_b,
                },
                cotangent,
            )?;
            let padded = match embedded {
                AdValue::Absent => AdValue::Absent,
                AdValue::Value(value) => {
                    let value = builder.add_op(
                        CoreSemanticOp::PadToMatch { axis: *axis_a },
                        &[value, primal_inputs[0]],
                    )?[0];
                    AdValue::Value(
                        builder.add_op(
                            CoreSemanticOp::PadToMatch { axis: *axis_b },
                            &[value, primal_inputs[0]],
                        )?[0],
                    )
                }
            };
            primary_cotangent(builder, padded, active_inputs, primal_inputs, false)?
        }
        CoreSemanticOp::EmbedDiag { axis_a, axis_b } => {
            let source_axis = if axis_b <= axis_a {
                axis_a + 1
            } else {
                *axis_a
            };
            let extracted = unary_ad_value(
                builder,
                CoreSemanticOp::ExtractDiag {
                    axis_a: source_axis,
                    axis_b: *axis_b,
                },
                cotangent,
            )?;
            primary_cotangent(builder, extracted, active_inputs, primal_inputs, false)?
        }
        CoreSemanticOp::Tril { .. }
        | CoreSemanticOp::Triu { .. }
        | CoreSemanticOp::Reverse { .. } => {
            let transformed = unary_ad_value(builder, op.clone(), cotangent)?;
            primary_cotangent(builder, transformed, active_inputs, primal_inputs, false)?
        }
        CoreSemanticOp::Slice(config) => slice_vjp(
            builder,
            primal_inputs[0],
            cotangent,
            active_inputs[0],
            config,
        )?,
        CoreSemanticOp::Pad(config) => pad_vjp(
            builder,
            primal_inputs[0],
            cotangent,
            active_inputs[0],
            config,
        )?,
        CoreSemanticOp::Concatenate { axis, input_count } => concatenate_vjp(
            builder,
            primal_inputs,
            cotangent,
            active_inputs,
            *axis,
            *input_count,
        )?,
        CoreSemanticOp::Gather(_)
        | CoreSemanticOp::GatherDynamicSliceSizes { .. }
        | CoreSemanticOp::Scatter(_)
        | CoreSemanticOp::DynamicSlice { .. }
        | CoreSemanticOp::DynamicUpdateSlice => {
            indexing_vjp(builder, op, primal_inputs, cotangent, active_inputs)?
        }
        CoreSemanticOp::DynamicTruncate { .. } | CoreSemanticOp::PadToMatch { .. } => {
            dynamic_shape_vjp(builder, op, primal_inputs, cotangent, active_inputs)?
        }
        CoreSemanticOp::Softmax { axis, log, .. } => {
            let row = SoftmaxRow::new(*axis, *log, primal_inputs.get(1).copied());
            let output = primal_outputs[0];
            softmax_vjp(
                builder,
                row,
                primal_inputs,
                output,
                cotangent,
                active_inputs,
            )?
        }
        CoreSemanticOp::SoftmaxVjp { axis, log, .. } => {
            let row = SoftmaxRow::new(*axis, *log, primal_inputs.get(2).copied());
            softmax_vjp_vjp(builder, row, primal_inputs, cotangent, active_inputs)?
        }
        CoreSemanticOp::NormRow {
            axis,
            center,
            weight,
            bias,
            ..
        } => {
            let affine = (*weight, *bias);
            let node = NormForward::new(*axis, *center, affine, primal_inputs, primal_outputs);
            node.vjp(builder, primal_inputs, cotangent_outputs, active_inputs)?
        }
        CoreSemanticOp::NormRowVjpInput {
            axis,
            center,
            weight,
        } => {
            let weight = weight.then(|| primal_inputs[primal_inputs.len() - 1]);
            let node = NormBackward::new(*axis, *center, primal_inputs);
            node.vjp_input(builder, weight, primal_inputs, cotangent, active_inputs)?
        }
        CoreSemanticOp::NormRowVjpParams {
            axis,
            center,
            weight,
            bias,
        } => {
            let node = NormBackward::new(*axis, *center, primal_inputs);
            node.vjp_params(
                builder,
                (*weight, *bias),
                primal_inputs,
                cotangent_outputs,
                active_inputs,
            )?
        }
        CoreSemanticOp::ReduceProd { .. }
        | CoreSemanticOp::ReduceMax { .. }
        | CoreSemanticOp::ReduceMin { .. } => nonlinear_reduction_vjp(
            builder,
            op,
            primal_inputs,
            primal_outputs[0],
            cotangent,
            active_inputs[0],
        )?,
        CoreSemanticOp::Rem => rem_vjp(builder, primal_inputs, cotangent, active_inputs)?,
        CoreSemanticOp::Compare(_) => vec![AdValue::Absent, AdValue::Absent],
        CoreSemanticOp::ShapeOf { .. } => vec![AdValue::Absent],
        CoreSemanticOp::Constant { .. } => Vec::new(),
        _ => return Err(unsupported_core(SemanticTransformRole::Vjp, op)),
    };
    Ok(inputs.into_boxed_slice())
}

fn linearize_unary_core<E: AdEmitter>(
    builder: &mut E,
    op: CoreSemanticOp,
    primal_inputs: &[E::Value],
    tangent: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    let AdValue::Value(tangent) = tangent else {
        return Ok(AdValue::Absent);
    };
    let mut inputs = Vec::with_capacity(primal_inputs.len());
    inputs.push(tangent);
    inputs.extend_from_slice(&primal_inputs[1..]);
    Ok(AdValue::Value(builder.add_op(op, &inputs)?[0]))
}

fn linearize_dot_general<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    tangent_inputs: &[AdValue<E::Value>],
    config: &DotGeneralConfig,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    validate_dot_general_metadata(builder, primal_inputs, config, SemanticTransformRole::Jvp)?;
    let mut terms = Vec::with_capacity(2);
    if let AdValue::Value(tangent) = tangent_inputs[0] {
        terms.push(
            builder.add_op(
                CoreSemanticOp::DotGeneral {
                    config: config.clone(),
                },
                &[tangent, primal_inputs[1]],
            )?[0],
        );
    }
    if let AdValue::Value(tangent) = tangent_inputs[1] {
        terms.push(
            builder.add_op(
                CoreSemanticOp::DotGeneral {
                    config: config.clone(),
                },
                &[primal_inputs[0], tangent],
            )?[0],
        );
    }
    let mut terms = terms.into_iter();
    let Some(mut result) = terms.next() else {
        return Ok(AdValue::Absent);
    };
    for term in terms {
        result = builder.add_op(CoreSemanticOp::Add, &[result, term])?[0];
    }
    Ok(AdValue::Value(result))
}

fn dot_general_vjp<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    cotangent: AdValue<E::Value>,
    active_inputs: &[bool],
    config: &DotGeneralConfig,
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    let (lhs_rank, rhs_rank) =
        validate_dot_general_metadata(builder, primal_inputs, config, SemanticTransformRole::Vjp)?;
    let lhs_free = dot_general_free_dims(
        lhs_rank,
        &config.lhs_contracting_dims,
        &config.lhs_batch_dims,
        SemanticTransformRole::Vjp,
    )?;
    let rhs_free = dot_general_free_dims(
        rhs_rank,
        &config.rhs_contracting_dims,
        &config.rhs_batch_dims,
        SemanticTransformRole::Vjp,
    )?;
    let AdValue::Value(cotangent) = cotangent else {
        return Ok(vec![AdValue::Absent, AdValue::Absent]);
    };
    let mut result = vec![AdValue::Absent, AdValue::Absent];

    if active_inputs[0] {
        let rhs = conjugate_if_complex(builder, primal_inputs[1])?;
        let (transpose_config, perm) =
            dot_general_transpose_plan_for_lhs(config, lhs_rank, rhs_rank, &lhs_free, &rhs_free)?;
        let value = builder.add_op(
            CoreSemanticOp::DotGeneral {
                config: transpose_config,
            },
            &[cotangent, rhs],
        )?[0];
        let value = transpose_if_needed(builder, value, &perm)?;
        result[0] = normalize_ad_value(builder, AdValue::Value(value), true, primal_inputs[0])?;
    }
    if active_inputs[1] {
        let lhs = conjugate_if_complex(builder, primal_inputs[0])?;
        let (transpose_config, perm) =
            dot_general_transpose_plan_for_rhs(config, lhs_rank, rhs_rank, &lhs_free, &rhs_free)?;
        let value = builder.add_op(
            CoreSemanticOp::DotGeneral {
                config: transpose_config,
            },
            &[lhs, cotangent],
        )?[0];
        let value = transpose_if_needed(builder, value, &perm)?;
        result[1] = normalize_ad_value(builder, AdValue::Value(value), true, primal_inputs[1])?;
    }
    Ok(result)
}

fn validate_dot_general_metadata<E: AdEmitter>(
    builder: &E,
    primal_inputs: &[E::Value],
    config: &DotGeneralConfig,
    role: SemanticTransformRole,
) -> Result<(usize, usize), SemanticAdTransformError> {
    let lhs_rank = builder.value_metadata(primal_inputs[0])?.shape().len();
    let rhs_rank = builder.value_metadata(primal_inputs[1])?.shape().len();
    config
        .validate_dims_with_ranks(lhs_rank, rhs_rank)
        .map_err(|error| SemanticAdTransformError::UnsupportedMetadata {
            role,
            message: format!(
                "invalid dot_general dimensions for ranks {lhs_rank} and {rhs_rank}: {error}"
            ),
        })?;
    Ok((lhs_rank, rhs_rank))
}

fn dot_general_free_dims(
    rank: usize,
    contracting: &[usize],
    batch: &[usize],
    role: SemanticTransformRole,
) -> Result<Vec<usize>, SemanticAdTransformError> {
    let mut bound = vec![false; rank];
    for &axis in batch.iter().chain(contracting) {
        let Some(slot) = bound.get_mut(axis) else {
            return Err(SemanticAdTransformError::UnsupportedMetadata {
                role,
                message: format!("dot_general axis {axis} is out of bounds for rank {rank}"),
            });
        };
        *slot = true;
    }
    Ok((0..rank).filter(|axis| !bound[*axis]).collect())
}

fn dot_general_transpose_plan_for_lhs(
    config: &DotGeneralConfig,
    lhs_rank: usize,
    rhs_rank: usize,
    lhs_free: &[usize],
    rhs_free: &[usize],
) -> Result<(DotGeneralConfig, Vec<usize>), SemanticAdTransformError> {
    let batch_count = config.lhs_batch_dims.len();
    let output_rank = lhs_free.len() + rhs_free.len() + batch_count;
    let rhs_free_positions = (lhs_free.len()..lhs_free.len() + rhs_free.len()).collect();
    let rhs_contracting_order = dot_general_free_dims(
        rhs_rank,
        rhs_free,
        &config.rhs_batch_dims,
        SemanticTransformRole::Vjp,
    )?;
    let mut result_order = lhs_free.to_vec();
    for rhs_axis in rhs_contracting_order {
        let Some(pair) = config
            .rhs_contracting_dims
            .iter()
            .position(|&axis| axis == rhs_axis)
        else {
            return Err(dot_general_transpose_metadata_error(format!(
                "rhs contracting axis {rhs_axis} has no lhs pair"
            )));
        };
        result_order.push(config.lhs_contracting_dims[pair]);
    }
    result_order.extend(config.lhs_batch_dims.iter().copied());
    Ok((
        DotGeneralConfig {
            lhs_contracting_dims: rhs_free_positions,
            rhs_contracting_dims: rhs_free.into(),
            lhs_batch_dims: (lhs_free.len() + rhs_free.len()..output_rank).collect(),
            rhs_batch_dims: config.rhs_batch_dims.clone(),
        },
        permutation_to_original_order(lhs_rank, &result_order)?,
    ))
}

fn dot_general_transpose_plan_for_rhs(
    config: &DotGeneralConfig,
    lhs_rank: usize,
    rhs_rank: usize,
    lhs_free: &[usize],
    rhs_free: &[usize],
) -> Result<(DotGeneralConfig, Vec<usize>), SemanticAdTransformError> {
    let batch_count = config.lhs_batch_dims.len();
    let lhs_contracting_order = dot_general_free_dims(
        lhs_rank,
        lhs_free,
        &config.lhs_batch_dims,
        SemanticTransformRole::Vjp,
    )?;
    let mut result_order = Vec::with_capacity(rhs_rank);
    for lhs_axis in lhs_contracting_order {
        let Some(pair) = config
            .lhs_contracting_dims
            .iter()
            .position(|&axis| axis == lhs_axis)
        else {
            return Err(dot_general_transpose_metadata_error(format!(
                "lhs contracting axis {lhs_axis} has no rhs pair"
            )));
        };
        result_order.push(config.rhs_contracting_dims[pair]);
    }
    result_order.extend(rhs_free.iter().copied());
    result_order.extend(config.rhs_batch_dims.iter().copied());
    let output_rank = lhs_free.len() + rhs_free.len() + batch_count;
    Ok((
        DotGeneralConfig {
            lhs_contracting_dims: lhs_free.into(),
            rhs_contracting_dims: (0..lhs_free.len()).collect(),
            lhs_batch_dims: config.lhs_batch_dims.clone(),
            rhs_batch_dims: (lhs_free.len() + rhs_free.len()..output_rank).collect(),
        },
        permutation_to_original_order(rhs_rank, &result_order)?,
    ))
}

fn permutation_to_original_order(
    rank: usize,
    result_order: &[usize],
) -> Result<Vec<usize>, SemanticAdTransformError> {
    let mut permutation = vec![0; rank];
    for (result_axis, &original_axis) in result_order.iter().enumerate() {
        let Some(slot) = permutation.get_mut(original_axis) else {
            return Err(dot_general_transpose_metadata_error(format!(
                "dot_general transpose axis {original_axis} is out of bounds for rank {rank}"
            )));
        };
        *slot = result_axis;
    }
    Ok(permutation)
}

fn transpose_if_needed<E: AdEmitter>(
    builder: &mut E,
    value: E::Value,
    permutation: &[usize],
) -> Result<E::Value, ProgramBuildError> {
    if permutation
        .iter()
        .enumerate()
        .all(|(axis, &mapped)| axis == mapped)
    {
        Ok(value)
    } else {
        Ok(builder.add_op(
            CoreSemanticOp::Transpose {
                perm: permutation.to_vec(),
            },
            &[value],
        )?[0])
    }
}

fn dot_general_transpose_metadata_error(message: String) -> SemanticAdTransformError {
    SemanticAdTransformError::UnsupportedMetadata {
        role: SemanticTransformRole::Vjp,
        message,
    }
}

fn primary_cotangent<E: AdEmitter>(
    builder: &mut E,
    cotangent: AdValue<E::Value>,
    active_inputs: &[bool],
    primal_inputs: &[E::Value],
    normalize: bool,
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    let mut result = vec![AdValue::Absent; primal_inputs.len()];
    if active_inputs.first().copied().unwrap_or(false) {
        result[0] = if normalize {
            normalize_ad_value(builder, cotangent, true, primal_inputs[0])?
        } else {
            cotangent
        };
    }
    Ok(result)
}

fn inverse_permutation(perm: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; perm.len()];
    for (axis, mapped) in perm.iter().copied().enumerate() {
        inverse[mapped] = axis;
    }
    inverse
}

fn reshape_ad_value_to_input<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    primal_input: E::Value,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let shape = value_shape_plan(
        builder,
        primal_input,
        SemanticTransformRole::Vjp,
        "reshape input",
    )?;
    let reshaped = reshape_ad_value_to_shape(builder, value, primal_input, &shape)?;
    truncate_ad_value_to_dynamic_axes(builder, reshaped, primal_input, &shape.dynamic_axes)
}

/// Whether `value`'s `axis` is bounded by the singleton extent.
///
/// The rule has to decide whether a broadcast expanded a singleton axis, so it
/// needs the length itself. A program imported for the transform keeps its symbolic
/// extents, so the answer comes from the binding when the declaration is symbolic;
/// the emitted payload still uses the symbolic expression. An `UpperBound(1)` can
/// be runtime-zero; its reduced cotangent is reshaped through one element and then
/// truncated back to the primal extent.
fn axis_is_known_singleton<E: AdEmitter>(builder: &E, value: E::Value, axis: usize) -> bool {
    builder.resolved_extents(value).is_ok_and(|extents| {
        matches!(
            extents.get(axis),
            Some(
                ShapeExtent::Exact(DimExpr::Const(1)) | ShapeExtent::UpperBound(DimExpr::Const(1))
            )
        )
    })
}

fn transpose_broadcast<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    primal_input: E::Value,
    dims: &[usize],
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let AdValue::Value(mut value) = value else {
        return Ok(AdValue::Absent);
    };
    let input_shape = value_shape_plan(
        builder,
        primal_input,
        SemanticTransformRole::Vjp,
        "broadcast input",
    )?;
    let output_shape = value_shape_plan(
        builder,
        value,
        SemanticTransformRole::Vjp,
        "broadcast cotangent",
    )?;
    let input_rank = input_shape.shape.len();
    let output_rank = output_shape.shape.len();
    let metadata_error = |message| SemanticAdTransformError::UnsupportedMetadata {
        role: SemanticTransformRole::Vjp,
        message,
    };
    if dims.len() != input_rank {
        return Err(metadata_error(format!(
            "broadcast dims length {} does not match input rank {input_rank}",
            dims.len()
        )));
    }
    let mut seen = HashSet::with_capacity(dims.len());
    for (input_axis, &output_axis) in dims.iter().enumerate() {
        if output_axis >= output_rank {
            return Err(metadata_error(format!(
                "broadcast dims[{input_axis}] = {output_axis} is out of bounds for output rank {output_rank}"
            )));
        }
        if !seen.insert(output_axis) {
            return Err(metadata_error(format!(
                "broadcast dims[{input_axis}] = {output_axis} duplicates an earlier output axis"
            )));
        }
    }
    // INVARIANT: these repeated membership and position scans are bounded by tensor rank;
    // replace them with axis maps only if unusually high-rank tensors make this measurable.
    let mut reduce_axes: Vec<_> = (0..output_rank)
        .filter(|axis| !dims.contains(axis))
        .collect();
    let reduced_singleton_input_axes: Vec<_> = dims
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(input_axis, output_axis)| {
            (input_shape.shape[input_axis] != output_shape.shape[output_axis]
                && axis_is_known_singleton(builder, primal_input, input_axis))
            .then_some(input_axis)
        })
        .collect();
    reduce_axes.extend(
        reduced_singleton_input_axes
            .iter()
            .map(|&input_axis| dims[input_axis]),
    );
    reduce_axes.sort_unstable();
    reduce_axes.dedup();
    if !reduce_axes.is_empty() {
        value = builder.add_op(
            CoreSemanticOp::ReduceSum {
                axes: reduce_axes.clone(),
            },
            &[value],
        )?[0];
    }

    let remaining_output_axes: Vec<_> = (0..output_rank)
        .filter(|axis| !reduce_axes.contains(axis))
        .collect();
    let perm: Vec<_> = dims
        .iter()
        .copied()
        .filter(|axis| !reduce_axes.contains(axis))
        .map(|axis| {
            remaining_output_axes
                .iter()
                .position(|candidate| *candidate == axis)
                .ok_or_else(|| {
                    metadata_error(format!(
                        "broadcast output axis {axis} did not survive cotangent reduction"
                    ))
                })
        })
        .collect::<Result<_, _>>()?;
    if perm.iter().copied().ne(0..perm.len()) {
        value = builder.add_op(CoreSemanticOp::Transpose { perm }, &[value])?[0];
    }
    let value_shape_after_reduction = value_shape_plan(
        builder,
        value,
        SemanticTransformRole::Vjp,
        "broadcast cotangent after reduction",
    )?;
    // A bounded input can make an operation mark every output axis UpperBound,
    // even when an axis's extent expression is unchanged. That precision loss
    // does not require reshaping the runtime value to the bound.
    if value_shape_after_reduction.shape != input_shape.shape {
        value = reshape_broadcast_cotangent_to_input_shape(
            builder,
            value,
            primal_input,
            &input_shape,
            &reduced_singleton_input_axes,
        )?;
    }
    value =
        truncate_value_to_dynamic_axes(builder, value, primal_input, &input_shape.dynamic_axes)?;
    Ok(AdValue::Value(value))
}

fn exact_value_shape<E: AdEmitter>(
    builder: &E,
    value: E::Value,
    role: SemanticTransformRole,
    field: &'static str,
) -> Result<Vec<tenferro_ops::dim_expr::DimExpr>, SemanticAdTransformError> {
    exact_shape(builder.value_metadata(value)?.shape(), role, field)
}

fn is_differentiable_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64)
}

fn is_complex_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::C32 | DType::C64)
}

fn abs_output_dtype(dtype: DType) -> DType {
    match dtype {
        DType::C32 => DType::F32,
        DType::C64 => DType::F64,
        other => other,
    }
}

fn add_ad_values<E: AdEmitter>(
    builder: &mut E,
    lhs: AdValue<E::Value>,
    rhs: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    match (lhs, rhs) {
        (AdValue::Absent, value) | (value, AdValue::Absent) => Ok(value),
        (AdValue::Value(lhs), AdValue::Value(rhs)) => Ok(AdValue::Value(
            builder.add_op(CoreSemanticOp::Add, &[lhs, rhs])?[0],
        )),
    }
}

fn sub_ad_values<E: AdEmitter>(
    builder: &mut E,
    lhs: AdValue<E::Value>,
    rhs: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    match (lhs, rhs) {
        (AdValue::Absent, AdValue::Absent) => Ok(AdValue::Absent),
        (value, AdValue::Absent) => Ok(value),
        (AdValue::Absent, AdValue::Value(rhs)) => Ok(AdValue::Value(
            builder.add_op(CoreSemanticOp::Neg, &[rhs])?[0],
        )),
        (AdValue::Value(lhs), AdValue::Value(rhs)) => Ok(AdValue::Value(
            builder.add_op(CoreSemanticOp::Sub, &[lhs, rhs])?[0],
        )),
    }
}

fn unary_ad_value<E: AdEmitter>(
    builder: &mut E,
    op: CoreSemanticOp,
    value: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    match value {
        AdValue::Absent => Ok(AdValue::Absent),
        AdValue::Value(value) => Ok(AdValue::Value(builder.add_op(op, &[value])?[0])),
    }
}

fn multiply_ad_value<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    coefficient: E::Value,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    match value {
        AdValue::Absent => Ok(AdValue::Absent),
        AdValue::Value(value) => Ok(AdValue::Value(
            builder.add_op(CoreSemanticOp::Mul, &[value, coefficient])?[0],
        )),
    }
}

// The unsigned denominator contribution to d(a/b), with conjugated
// coefficients supplied by the reverse rule.
fn div_denominator_term<E: AdEmitter>(
    builder: &mut E,
    seed: AdValue<E::Value>,
    a: E::Value,
    b: E::Value,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    if matches!(seed, AdValue::Absent) {
        return Ok(AdValue::Absent);
    }
    // Squaring `b` underflows or overflows for extreme denominators. The
    // regularized f32 spectrum denominator has `b = 1 + eps^2` on the
    // diagonal, where `eps^2 = 1e-24`. Divide sequentially for every dtype
    // so a representable `b` is never squared.
    let numerator = multiply_ad_value(builder, seed, a)?;
    let scaled = divide_ad_value(builder, numerator, b)?;
    divide_ad_value(builder, scaled, b)
}

fn divide_ad_value<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    denominator: E::Value,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    match value {
        AdValue::Absent => Ok(AdValue::Absent),
        AdValue::Value(value) => Ok(AdValue::Value(
            builder.add_op(CoreSemanticOp::Div, &[value, denominator])?[0],
        )),
    }
}

fn convert_ad_value<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    from: DType,
    to: DType,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    if from == to {
        return Ok(value);
    }
    unary_ad_value(builder, CoreSemanticOp::Convert { from, to }, value)
}

fn select_ad_values<E: AdEmitter>(
    builder: &mut E,
    condition: E::Value,
    on_true: AdValue<E::Value>,
    on_false: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    match (on_true, on_false) {
        (AdValue::Absent, AdValue::Absent) => Ok(AdValue::Absent),
        (AdValue::Value(on_true), AdValue::Value(on_false)) => Ok(AdValue::Value(
            builder.add_op(CoreSemanticOp::Select, &[condition, on_true, on_false])?[0],
        )),
        (AdValue::Value(on_true), AdValue::Absent) => {
            let zero = zero_constant_like(builder, on_true, SemanticTransformRole::Jvp)?;
            Ok(AdValue::Value(
                builder.add_op(CoreSemanticOp::Select, &[condition, on_true, zero])?[0],
            ))
        }
        (AdValue::Absent, AdValue::Value(on_false)) => {
            let zero = zero_constant_like(builder, on_false, SemanticTransformRole::Jvp)?;
            Ok(AdValue::Value(
                builder.add_op(CoreSemanticOp::Select, &[condition, zero, on_false])?[0],
            ))
        }
    }
}

fn split_select_cotangent<E: AdEmitter>(
    builder: &mut E,
    condition: E::Value,
    cotangent: AdValue<E::Value>,
    true_active: bool,
    false_active: bool,
) -> Result<AdPair<E::Value>, SemanticAdTransformError> {
    if !true_active && !false_active {
        return Ok((AdValue::Absent, AdValue::Absent));
    }
    let AdValue::Value(cotangent) = cotangent else {
        return Ok((AdValue::Absent, AdValue::Absent));
    };
    let zero = zero_constant_like(builder, cotangent, SemanticTransformRole::Vjp)?;
    let on_true = if true_active {
        AdValue::Value(builder.add_op(CoreSemanticOp::Select, &[condition, cotangent, zero])?[0])
    } else {
        AdValue::Absent
    };
    let on_false = if false_active {
        AdValue::Value(builder.add_op(CoreSemanticOp::Select, &[condition, zero, cotangent])?[0])
    } else {
        AdValue::Absent
    };
    Ok((on_true, on_false))
}

fn linearize_extrema<E: AdEmitter>(
    builder: &mut E,
    op: &CoreSemanticOp,
    primal_inputs: &[E::Value],
    tangent_inputs: &[AdValue<E::Value>],
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let output = builder.add_op(op.clone(), primal_inputs)?[0];
    let lhs_eq_output = builder.add_op(
        CoreSemanticOp::Compare(CompareDir::Eq),
        &[primal_inputs[0], output],
    )?[0];
    let rhs_eq_output = builder.add_op(
        CoreSemanticOp::Compare(CompareDir::Eq),
        &[primal_inputs[1], output],
    )?[0];
    let lhs = balanced_extrema_contribution(
        builder,
        tangent_inputs[0],
        lhs_eq_output,
        rhs_eq_output,
        SemanticTransformRole::Jvp,
    )?;
    let rhs = balanced_extrema_contribution(
        builder,
        tangent_inputs[1],
        rhs_eq_output,
        lhs_eq_output,
        SemanticTransformRole::Jvp,
    )?;
    Ok(add_ad_values(builder, lhs, rhs)?)
}

fn extrema_vjp<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    output: E::Value,
    cotangent: AdValue<E::Value>,
    active_inputs: &[bool],
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    let lhs_eq_output = builder.add_op(
        CoreSemanticOp::Compare(CompareDir::Eq),
        &[primal_inputs[0], output],
    )?[0];
    let rhs_eq_output = builder.add_op(
        CoreSemanticOp::Compare(CompareDir::Eq),
        &[primal_inputs[1], output],
    )?[0];
    // Each side's tie split reads both equality masks, so the masks are shared;
    // the contribution itself is emitted only for an active side.
    let lhs = if active_inputs[0] {
        let lhs = balanced_extrema_contribution(
            builder,
            cotangent,
            lhs_eq_output,
            rhs_eq_output,
            SemanticTransformRole::Vjp,
        )?;
        normalize_ad_value(builder, lhs, true, primal_inputs[0])?
    } else {
        AdValue::Absent
    };
    let rhs = if active_inputs[1] {
        let rhs = balanced_extrema_contribution(
            builder,
            cotangent,
            rhs_eq_output,
            lhs_eq_output,
            SemanticTransformRole::Vjp,
        )?;
        normalize_ad_value(builder, rhs, true, primal_inputs[1])?
    } else {
        AdValue::Absent
    };
    Ok(vec![lhs, rhs])
}

fn balanced_extrema_contribution<E: AdEmitter>(
    builder: &mut E,
    active: AdValue<E::Value>,
    self_eq_output: E::Value,
    other_eq_output: E::Value,
    role: SemanticTransformRole,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let AdValue::Value(active) = active else {
        return Ok(AdValue::Absent);
    };
    let zero = zero_constant_like(builder, active, role)?;
    let selected = builder.add_op(CoreSemanticOp::Select, &[self_eq_output, active, zero])?[0];
    let one = one_like(builder, active, role)?;
    let two = builder.add_op(CoreSemanticOp::Add, &[one, one])?[0];
    let half = builder.add_op(CoreSemanticOp::Div, &[selected, two])?[0];
    Ok(AdValue::Value(
        builder.add_op(CoreSemanticOp::Select, &[other_eq_output, half, selected])?[0],
    ))
}

/// `rem(x, y) = x - trunc(x / y) * y`, so away from its discontinuities (`y == 0`, and an exact
/// integer quotient, where the derivative jumps) it is linear in `x` with slope `1` and in `y`
/// with slope `-trunc(x / y)`. The discontinuities are a measure-zero set and are left
/// undefined rather than given a one-sided value.
fn linearize_rem<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    tangent_inputs: &[AdValue<E::Value>],
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    if !rem_has_real_derivative(builder, primal_inputs)? {
        return Ok(AdValue::Absent);
    }
    let lhs = tangent_inputs[0];
    let rhs = if matches!(tangent_inputs[1], AdValue::Value(_)) {
        let coefficient = trunc_quotient(builder, primal_inputs)?;
        let scaled = multiply_ad_value(builder, tangent_inputs[1], coefficient)?;
        unary_ad_value(builder, CoreSemanticOp::Neg, scaled)?
    } else {
        AdValue::Absent
    };
    Ok(add_ad_values(builder, lhs, rhs)?)
}

/// The reverse rule of `rem`: `d/dx = 1`, `d/dy = -trunc(x / y)`.
fn rem_vjp<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    cotangent: AdValue<E::Value>,
    active_inputs: &[bool],
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    if !rem_has_real_derivative(builder, primal_inputs)? {
        return Ok(vec![AdValue::Absent, AdValue::Absent]);
    }
    let lhs = active_cotangent(builder, cotangent, active_inputs[0], primal_inputs[0])?;
    let rhs = if active_inputs[1] {
        let coefficient = trunc_quotient(builder, primal_inputs)?;
        let scaled = multiply_ad_value(builder, cotangent, coefficient)?;
        unary_ad_value(builder, CoreSemanticOp::Neg, scaled)?
    } else {
        AdValue::Absent
    };
    Ok(vec![
        normalize_ad_value(builder, lhs, active_inputs[0], primal_inputs[0])?,
        normalize_ad_value(builder, rhs, active_inputs[1], primal_inputs[1])?,
    ])
}

/// Whether `rem`'s inputs carry a differentiable dtype.
///
/// `rem` is defined for the real and integer dtypes only (`SameNumeric` minus complex), so a
/// float input differentiates and an integer input takes the non-differentiable branch instead
/// of a derivative that has no dtype to live in.
fn rem_has_real_derivative<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
) -> Result<bool, SemanticAdTransformError> {
    Ok(matches!(
        builder.value_metadata(primal_inputs[0])?.dtype(),
        DType::F32 | DType::F64
    ))
}

/// `trunc(x / y)` in the core vocabulary: `rem(q, 1.0)` is `q`'s fractional part (the remainder
/// takes the dividend's sign), so `q - rem(q, 1.0)` truncates toward zero.
fn trunc_quotient<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
) -> Result<E::Value, SemanticAdTransformError> {
    let quotient = builder.add_op(CoreSemanticOp::Div, &[primal_inputs[0], primal_inputs[1]])?[0];
    let one = one_like(builder, quotient, SemanticTransformRole::Jvp)?;
    let fraction = builder.add_op(CoreSemanticOp::Rem, &[quotient, one])?[0];
    Ok(builder.add_op(CoreSemanticOp::Sub, &[quotient, fraction])?[0])
}

fn linearize_clamp<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    tangent_inputs: &[AdValue<E::Value>],
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let input = clamp_contribution(
        builder,
        primal_inputs,
        tangent_inputs[0],
        ClampOperand::Input,
        SemanticTransformRole::Jvp,
    )?;
    let lower = clamp_contribution(
        builder,
        primal_inputs,
        tangent_inputs[1],
        ClampOperand::Lower,
        SemanticTransformRole::Jvp,
    )?;
    let upper = clamp_contribution(
        builder,
        primal_inputs,
        tangent_inputs[2],
        ClampOperand::Upper,
        SemanticTransformRole::Jvp,
    )?;
    let input_and_lower = add_ad_values(builder, input, lower)?;
    Ok(add_ad_values(builder, input_and_lower, upper)?)
}

fn clamp_vjp<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    cotangent: AdValue<E::Value>,
    active_inputs: &[bool],
) -> Result<Vec<AdValue<E::Value>>, SemanticAdTransformError> {
    let operands = [
        ClampOperand::Input,
        ClampOperand::Lower,
        ClampOperand::Upper,
    ];
    operands
        .into_iter()
        .enumerate()
        .map(|(index, operand)| {
            if !active_inputs[index] {
                return Ok(AdValue::Absent);
            }
            let value = clamp_contribution(
                builder,
                primal_inputs,
                cotangent,
                operand,
                SemanticTransformRole::Vjp,
            )?;
            normalize_ad_value(builder, value, true, primal_inputs[index])
        })
        .collect()
}

/// The operand of `clamp(input, lower, upper)` a derivative flows to.
#[derive(Clone, Copy)]
enum ClampOperand {
    Input,
    Lower,
    Upper,
}

/// `value` masked to where `operand` is the one `clamp` returns.
///
/// Each operand builds only its own masks, so an absent tangent or an inactive
/// cotangent side emits no op: the input passes where `lower < input < upper`,
/// the lower bound where `input < lower < upper`, the upper bound where
/// `upper < max(input, lower)`.
fn clamp_contribution<E: AdEmitter>(
    builder: &mut E,
    primal_inputs: &[E::Value],
    value: AdValue<E::Value>,
    operand: ClampOperand,
    role: SemanticTransformRole,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    if matches!(value, AdValue::Absent) {
        return Ok(AdValue::Absent);
    }
    let input = primal_inputs[0];
    let lower = primal_inputs[1];
    let upper = primal_inputs[2];
    let gt = CoreSemanticOp::Compare(CompareDir::Gt);
    let lt = CoreSemanticOp::Compare(CompareDir::Lt);
    let conditions = match operand {
        ClampOperand::Input => vec![
            builder.add_op(gt, &[input, lower])?[0],
            builder.add_op(lt, &[input, upper])?[0],
        ],
        ClampOperand::Lower => vec![
            builder.add_op(gt, &[lower, input])?[0],
            builder.add_op(lt, &[lower, upper])?[0],
        ],
        ClampOperand::Upper => {
            let max_input_lower = builder.add_op(CoreSemanticOp::Maximum, &[input, lower])?[0];
            vec![builder.add_op(lt, &[upper, max_input_lower])?[0]]
        }
    };
    mask_ad_value(builder, value, &conditions, role)
}

fn mask_ad_value<E: AdEmitter>(
    builder: &mut E,
    active: AdValue<E::Value>,
    conditions: &[E::Value],
    role: SemanticTransformRole,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let AdValue::Value(active) = active else {
        return Ok(AdValue::Absent);
    };
    let zero = zero_constant_like(builder, active, role)?;
    let mut value = active;
    for condition in conditions {
        value = builder.add_op(CoreSemanticOp::Select, &[*condition, value, zero])?[0];
    }
    Ok(AdValue::Value(value))
}

fn linearize_analytic_unary<E: AdEmitter>(
    builder: &mut E,
    op: &CoreSemanticOp,
    primal_input: E::Value,
    primal_output: E::Value,
    tangent: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    if matches!(tangent, AdValue::Absent) {
        return Ok(AdValue::Absent);
    }
    // Mirror the VJP coefficients: exp, tanh, sqrt and rsqrt read the saved
    // primal output instead of emitting the primal operation a second time.
    let coefficient = match op {
        CoreSemanticOp::Exp => primal_output,
        CoreSemanticOp::Tanh => {
            let square = builder.add_op(CoreSemanticOp::Mul, &[primal_output, primal_output])?[0];
            let one = one_like(builder, primal_output, SemanticTransformRole::Jvp)?;
            builder.add_op(CoreSemanticOp::Sub, &[one, square])?[0]
        }
        CoreSemanticOp::Sqrt => {
            let twice = builder.add_op(CoreSemanticOp::Add, &[primal_output, primal_output])?[0];
            let one = one_like(builder, primal_output, SemanticTransformRole::Jvp)?;
            builder.add_op(CoreSemanticOp::Div, &[one, twice])?[0]
        }
        CoreSemanticOp::Rsqrt => {
            let negated = builder.add_op(CoreSemanticOp::Neg, &[primal_output])?[0];
            let twice = builder.add_op(CoreSemanticOp::Add, &[primal_input, primal_input])?[0];
            builder.add_op(CoreSemanticOp::Div, &[negated, twice])?[0]
        }
        CoreSemanticOp::Sigmoid => sigmoid_slope_from_output(builder, primal_input, primal_output)?,
        _ => analytic_unary_coefficient(builder, op, primal_input, SemanticTransformRole::Jvp)?,
    };
    Ok(multiply_ad_value(builder, tangent, coefficient)?)
}

fn linearize_sign<E: AdEmitter>(
    builder: &mut E,
    primal_input: E::Value,
    tangent: AdValue<E::Value>,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let AdValue::Value(tangent_value) = tangent else {
        return Ok(AdValue::Absent);
    };
    let input_dtype = builder.value_metadata(primal_input)?.dtype();
    if !is_complex_dtype(input_dtype) {
        return Ok(AdValue::Absent);
    }

    let zero = zero_constant_like(builder, primal_input, SemanticTransformRole::Jvp)?;
    let zero_mask = builder.add_op(
        CoreSemanticOp::Compare(CompareDir::Eq),
        &[primal_input, zero],
    )?[0];
    let sign = builder.add_op(CoreSemanticOp::Sign, &[primal_input])?[0];
    let abs = builder.add_op(CoreSemanticOp::Abs, &[primal_input])?[0];
    let output_dtype = abs_output_dtype(input_dtype);
    let complex_abs = builder.add_op(
        CoreSemanticOp::Convert {
            from: output_dtype,
            to: input_dtype,
        },
        &[abs],
    )?[0];
    let one = one_like(builder, complex_abs, SemanticTransformRole::Jvp)?;
    let safe_abs = builder.add_op(CoreSemanticOp::Select, &[zero_mask, one, complex_abs])?[0];
    let safe_sign = builder.add_op(CoreSemanticOp::Select, &[zero_mask, zero, sign])?[0];
    let conj_sign = builder.add_op(CoreSemanticOp::Conj, &[safe_sign])?[0];

    let abs_tangent_complex = multiply_ad_value(builder, AdValue::Value(tangent_value), conj_sign)?;
    let abs_tangent = convert_ad_value(builder, abs_tangent_complex, input_dtype, output_dtype)?;
    let abs_tangent = convert_ad_value(builder, abs_tangent, output_dtype, input_dtype)?;
    let tangent_over_abs = divide_ad_value(builder, AdValue::Value(tangent_value), safe_abs)?;
    let sign_times_abs_tangent = multiply_ad_value(builder, abs_tangent, safe_sign)?;
    let correction = divide_ad_value(builder, sign_times_abs_tangent, safe_abs)?;
    let derivative = sub_ad_values(builder, tangent_over_abs, correction)?;
    let zero_derivative = zero_constant_like(builder, tangent_value, SemanticTransformRole::Jvp)?;
    select_ad_values(
        builder,
        zero_mask,
        AdValue::Value(zero_derivative),
        derivative,
    )
}

fn analytic_unary_coefficient<E: AdEmitter>(
    builder: &mut E,
    op: &CoreSemanticOp,
    primal_input: E::Value,
    role: SemanticTransformRole,
) -> Result<E::Value, SemanticAdTransformError> {
    let coefficient = match op {
        CoreSemanticOp::Exp | CoreSemanticOp::Expm1 => {
            builder.add_op(CoreSemanticOp::Exp, &[primal_input])?[0]
        }
        CoreSemanticOp::Log => {
            let one = one_like(builder, primal_input, role)?;
            builder.add_op(CoreSemanticOp::Div, &[one, primal_input])?[0]
        }
        CoreSemanticOp::Sin => builder.add_op(CoreSemanticOp::Cos, &[primal_input])?[0],
        CoreSemanticOp::Cos => {
            let sin = builder.add_op(CoreSemanticOp::Sin, &[primal_input])?[0];
            builder.add_op(CoreSemanticOp::Neg, &[sin])?[0]
        }
        CoreSemanticOp::Tanh => {
            let tanh = builder.add_op(CoreSemanticOp::Tanh, &[primal_input])?[0];
            let square = builder.add_op(CoreSemanticOp::Mul, &[tanh, tanh])?[0];
            let one = one_like(builder, primal_input, role)?;
            builder.add_op(CoreSemanticOp::Sub, &[one, square])?[0]
        }
        CoreSemanticOp::Sqrt => {
            let sqrt = builder.add_op(CoreSemanticOp::Sqrt, &[primal_input])?[0];
            let twice = builder.add_op(CoreSemanticOp::Add, &[sqrt, sqrt])?[0];
            let one = one_like(builder, primal_input, role)?;
            builder.add_op(CoreSemanticOp::Div, &[one, twice])?[0]
        }
        CoreSemanticOp::Rsqrt => {
            let rsqrt = builder.add_op(CoreSemanticOp::Rsqrt, &[primal_input])?[0];
            let negated = builder.add_op(CoreSemanticOp::Neg, &[rsqrt])?[0];
            let twice = builder.add_op(CoreSemanticOp::Add, &[primal_input, primal_input])?[0];
            builder.add_op(CoreSemanticOp::Div, &[negated, twice])?[0]
        }
        CoreSemanticOp::Log1p => {
            let one = one_like(builder, primal_input, role)?;
            let denominator = builder.add_op(CoreSemanticOp::Add, &[primal_input, one])?[0];
            builder.add_op(CoreSemanticOp::Div, &[one, denominator])?[0]
        }
        CoreSemanticOp::Erf => {
            // d erf(x) = 2/sqrt(pi) * exp(-x^2)
            let square = builder.add_op(CoreSemanticOp::Mul, &[primal_input, primal_input])?[0];
            let negated = builder.add_op(CoreSemanticOp::Neg, &[square])?[0];
            let gaussian = builder.add_op(CoreSemanticOp::Exp, &[negated])?[0];
            let scale = real_float_constant_like(
                builder,
                primal_input,
                std::f64::consts::FRAC_2_SQRT_PI,
                role,
            )?;
            builder.add_op(CoreSemanticOp::Mul, &[scale, gaussian])?[0]
        }
        CoreSemanticOp::Erfc => {
            // d erfc(x) = -2/sqrt(pi) * exp(-x^2)
            let square = builder.add_op(CoreSemanticOp::Mul, &[primal_input, primal_input])?[0];
            let negated = builder.add_op(CoreSemanticOp::Neg, &[square])?[0];
            let gaussian = builder.add_op(CoreSemanticOp::Exp, &[negated])?[0];
            let scale = real_float_constant_like(
                builder,
                primal_input,
                -std::f64::consts::FRAC_2_SQRT_PI,
                role,
            )?;
            builder.add_op(CoreSemanticOp::Mul, &[scale, gaussian])?[0]
        }
        // The five activations are single semantic ops whose derivative is written here
        // over primitives (and the activations themselves), from the saved input `x` only
        // (`ResidualSpec::input(0)`); higher derivatives linearize this graph again.
        CoreSemanticOp::Sigmoid => {
            // sigmoid'(x) = sigmoid(x) * sigmoid(-x); no `1 - sigmoid(x)` cancellation
            // for large positive x, and finite for every x.
            sigmoid_times_sigmoid_neg(builder, primal_input)?
        }
        CoreSemanticOp::Softplus => {
            // softplus'(x) = sigmoid(x)
            builder.add_op(CoreSemanticOp::Sigmoid, &[primal_input])?[0]
        }
        CoreSemanticOp::Silu => {
            // silu'(x) = sigmoid(x) + x * sigmoid'(x)
            let sigmoid = builder.add_op(CoreSemanticOp::Sigmoid, &[primal_input])?[0];
            let slope = sigmoid_times_sigmoid_neg(builder, primal_input)?;
            let scaled = builder.add_op(CoreSemanticOp::Mul, &[primal_input, slope])?[0];
            builder.add_op(CoreSemanticOp::Add, &[sigmoid, scaled])?[0]
        }
        CoreSemanticOp::Gelu => {
            // gelu'(x) = (1 + erf(x / sqrt 2)) / 2 + x * exp(-x^2 / 2) / sqrt(2 pi)
            let inv_sqrt2 = real_float_constant_like(
                builder,
                primal_input,
                std::f64::consts::FRAC_1_SQRT_2,
                role,
            )?;
            let scaled = builder.add_op(CoreSemanticOp::Mul, &[primal_input, inv_sqrt2])?[0];
            let erf = builder.add_op(CoreSemanticOp::Erf, &[scaled])?[0];
            let one = one_like(builder, primal_input, role)?;
            let gate = builder.add_op(CoreSemanticOp::Add, &[one, erf])?[0];
            let half = real_float_constant_like(builder, primal_input, 0.5, role)?;
            let half_gate = builder.add_op(CoreSemanticOp::Mul, &[gate, half])?[0];
            let square = builder.add_op(CoreSemanticOp::Mul, &[primal_input, primal_input])?[0];
            let neg_half = real_float_constant_like(builder, primal_input, -0.5, role)?;
            let exponent = builder.add_op(CoreSemanticOp::Mul, &[square, neg_half])?[0];
            let gaussian = builder.add_op(CoreSemanticOp::Exp, &[exponent])?[0];
            let inv_sqrt_2pi = real_float_constant_like(
                builder,
                primal_input,
                std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2 * 0.5,
                role,
            )?;
            let density = builder.add_op(CoreSemanticOp::Mul, &[gaussian, inv_sqrt_2pi])?[0];
            let tail = builder.add_op(CoreSemanticOp::Mul, &[primal_input, density])?[0];
            builder.add_op(CoreSemanticOp::Add, &[half_gate, tail])?[0]
        }
        CoreSemanticOp::GeluTanh => {
            // With u = k (x + c x^3) and t = tanh(u):
            // gelu_tanh'(x) = (1 + t) / 2 + x (1 - t^2) k (1 + 3 c x^2) / 2
            let square = builder.add_op(CoreSemanticOp::Mul, &[primal_input, primal_input])?[0];
            let cube = builder.add_op(CoreSemanticOp::Mul, &[square, primal_input])?[0];
            let cubic = real_float_constant_like(builder, primal_input, GELU_TANH_CUBIC, role)?;
            let cube_term = builder.add_op(CoreSemanticOp::Mul, &[cube, cubic])?[0];
            let polynomial = builder.add_op(CoreSemanticOp::Add, &[primal_input, cube_term])?[0];
            let scale = real_float_constant_like(builder, primal_input, SQRT_2_OVER_PI, role)?;
            let inner = builder.add_op(CoreSemanticOp::Mul, &[polynomial, scale])?[0];
            let tanh = builder.add_op(CoreSemanticOp::Tanh, &[inner])?[0];
            let one = one_like(builder, primal_input, role)?;
            let gate = builder.add_op(CoreSemanticOp::Add, &[one, tanh])?[0];
            let tanh_square = builder.add_op(CoreSemanticOp::Mul, &[tanh, tanh])?[0];
            let sech_square = builder.add_op(CoreSemanticOp::Sub, &[one, tanh_square])?[0];
            let triple_cubic =
                real_float_constant_like(builder, primal_input, 3.0 * GELU_TANH_CUBIC, role)?;
            let slope_term = builder.add_op(CoreSemanticOp::Mul, &[square, triple_cubic])?[0];
            let slope = builder.add_op(CoreSemanticOp::Add, &[one, slope_term])?[0];
            let inner_slope = builder.add_op(CoreSemanticOp::Mul, &[slope, scale])?[0];
            let chain = builder.add_op(CoreSemanticOp::Mul, &[sech_square, inner_slope])?[0];
            let tail = builder.add_op(CoreSemanticOp::Mul, &[primal_input, chain])?[0];
            let sum = builder.add_op(CoreSemanticOp::Add, &[gate, tail])?[0];
            let half = real_float_constant_like(builder, primal_input, 0.5, role)?;
            builder.add_op(CoreSemanticOp::Mul, &[sum, half])?[0]
        }
        _ => return Err(unsupported_core(role, op)),
    };
    Ok(coefficient)
}

/// `sqrt(2 / pi)`, the GELU tanh-approximation scale (`tenferro_runtime::composite`'s).
const SQRT_2_OVER_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
/// Cubic coefficient of the GELU tanh approximation (`tenferro_runtime::composite`'s).
const GELU_TANH_CUBIC: f64 = 0.044_715;

/// `y * sigmoid(-x)` for the saved output `y = sigmoid(x)`: the sigmoid derivative
/// without the `1 - y` cancellation at large positive `x`.
fn sigmoid_slope_from_output<E: AdEmitter>(
    builder: &mut E,
    primal_input: E::Value,
    primal_output: E::Value,
) -> Result<E::Value, SemanticAdTransformError> {
    let negated = builder.add_op(CoreSemanticOp::Neg, &[primal_input])?[0];
    let mirrored = builder.add_op(CoreSemanticOp::Sigmoid, &[negated])?[0];
    Ok(builder.add_op(CoreSemanticOp::Mul, &[primal_output, mirrored])?[0])
}

/// `sigmoid(x) * sigmoid(-x)`, the sigmoid derivative without cancellation.
fn sigmoid_times_sigmoid_neg<E: AdEmitter>(
    builder: &mut E,
    primal_input: E::Value,
) -> Result<E::Value, SemanticAdTransformError> {
    let sigmoid = builder.add_op(CoreSemanticOp::Sigmoid, &[primal_input])?[0];
    let negated = builder.add_op(CoreSemanticOp::Neg, &[primal_input])?[0];
    let mirrored = builder.add_op(CoreSemanticOp::Sigmoid, &[negated])?[0];
    Ok(builder.add_op(CoreSemanticOp::Mul, &[sigmoid, mirrored])?[0])
}

fn one_like<E: AdEmitter>(
    builder: &mut E,
    anchor: E::Value,
    role: SemanticTransformRole,
) -> Result<E::Value, SemanticAdTransformError> {
    let metadata = builder.value_metadata(anchor)?.clone();
    let dtype = metadata.dtype();
    let bytes = match dtype {
        DType::F32 => 1.0_f32.to_le_bytes().to_vec(),
        DType::F64 => 1.0_f64.to_le_bytes().to_vec(),
        DType::C32 => {
            let mut bytes = 1.0_f32.to_le_bytes().to_vec();
            bytes.extend_from_slice(&0.0_f32.to_le_bytes());
            bytes
        }
        DType::C64 => {
            let mut bytes = 1.0_f64.to_le_bytes().to_vec();
            bytes.extend_from_slice(&0.0_f64.to_le_bytes());
            bytes
        }
        _ => {
            return Err(SemanticAdTransformError::UnsupportedMetadata {
                role,
                message: format!("cannot construct a differentiable one for {dtype:?}"),
            });
        }
    };
    let scalar = builder.add_op(CoreSemanticOp::Constant { dtype, bytes }, &[])?[0];
    broadcast_scalar_like(builder, scalar, anchor, &metadata, role, "one-like anchor")
}

/// Broadcast a rank-0 `scalar` to `anchor`'s (possibly dynamic) shape.
fn broadcast_scalar_like<E: AdEmitter>(
    builder: &mut E,
    scalar: E::Value,
    anchor: E::Value,
    metadata: &ProgramValueMetadata,
    role: SemanticTransformRole,
    what: &'static str,
) -> Result<E::Value, SemanticAdTransformError> {
    if metadata.shape().is_empty() {
        Ok(scalar)
    } else {
        let shape = shape_plan(metadata.shape(), role, what)?;
        let value = broadcast_value_in_dim_to_shape(builder, scalar, &shape, Vec::new(), anchor)?;
        Ok(truncate_value_to_dynamic_axes(
            builder,
            value,
            anchor,
            &shape.dynamic_axes,
        )?)
    }
}

/// Build the real constant `value` shaped like a real floating `anchor`.
fn real_float_constant_like<E: AdEmitter>(
    builder: &mut E,
    anchor: E::Value,
    value: f64,
    role: SemanticTransformRole,
) -> Result<E::Value, SemanticAdTransformError> {
    let metadata = builder.value_metadata(anchor)?.clone();
    let scalar = real_float_scalar(builder, metadata.dtype(), value, role)?;
    broadcast_scalar_like(
        builder,
        scalar,
        anchor,
        &metadata,
        role,
        "real-constant anchor",
    )
}

/// The rank-0 constant `value` of a real floating `dtype`.
fn real_float_scalar<E: AdEmitter>(
    builder: &mut E,
    dtype: DType,
    value: f64,
    role: SemanticTransformRole,
) -> Result<E::Value, SemanticAdTransformError> {
    let bytes = match dtype {
        DType::F32 => (value as f32).to_le_bytes().to_vec(),
        DType::F64 => value.to_le_bytes().to_vec(),
        _ => {
            return Err(SemanticAdTransformError::UnsupportedMetadata {
                role,
                message: format!("cannot construct a real floating constant for {dtype:?}"),
            });
        }
    };
    Ok(builder.add_op(CoreSemanticOp::Constant { dtype, bytes }, &[])?[0])
}

/// Build a true dtype-aware zero shaped like `anchor`.
///
/// A zero synthesized as `x - x` or `x + (-x)` evaluates to `NaN` when `x` is
/// non-finite, so emission sites that need an additive identity for masked-out
/// values must materialize a `Constant` zero instead of deriving it from the
/// active value.
fn zero_constant_like<E: AdEmitter>(
    builder: &mut E,
    anchor: E::Value,
    role: SemanticTransformRole,
) -> Result<E::Value, SemanticAdTransformError> {
    let metadata = builder.value_metadata(anchor)?.clone();
    let dtype = metadata.dtype();
    let bytes = match dtype {
        DType::F32 => 0.0_f32.to_le_bytes().to_vec(),
        DType::F64 => 0.0_f64.to_le_bytes().to_vec(),
        DType::I32 => 0_i32.to_le_bytes().to_vec(),
        DType::I64 => 0_i64.to_le_bytes().to_vec(),
        DType::Bool => vec![0],
        DType::C32 => {
            let mut bytes = 0.0_f32.to_le_bytes().to_vec();
            bytes.extend_from_slice(&0.0_f32.to_le_bytes());
            bytes
        }
        DType::C64 => {
            let mut bytes = 0.0_f64.to_le_bytes().to_vec();
            bytes.extend_from_slice(&0.0_f64.to_le_bytes());
            bytes
        }
        // INVARIANT: the semantic AD catalog is closed to the preset scalars,
        // so an externally defined dtype cannot reach a constant emission.
        DType::External(_) => unreachable!("the AD catalog is closed to the presets"),
    };
    let scalar = builder.add_op(CoreSemanticOp::Constant { dtype, bytes }, &[])?[0];
    if metadata.shape().is_empty() {
        return Ok(scalar);
    }
    let shape = shape_plan(metadata.shape(), role, "zero-like anchor")?;
    let zero = broadcast_value_in_dim_to_shape(builder, scalar, &shape, Vec::new(), anchor)?;
    Ok(truncate_value_to_dynamic_axes(
        builder,
        zero,
        anchor,
        &shape.dynamic_axes,
    )?)
}

fn active_cotangent<E: AdEmitter>(
    builder: &mut E,
    cotangent: AdValue<E::Value>,
    active: bool,
    primal_input: E::Value,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    normalize_ad_value(builder, cotangent, active, primal_input)
}

fn normalize_ad_value<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    active: bool,
    primal_input: E::Value,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    if !active {
        return Ok(AdValue::Absent);
    }
    let AdValue::Value(mut value) = value else {
        return Ok(AdValue::Absent);
    };
    let target_metadata = builder.value_metadata(primal_input)?.clone();
    let value_metadata = builder.value_metadata(value)?.clone();
    let target_shape = shape_plan(
        target_metadata.shape(),
        SemanticTransformRole::Vjp,
        "primal input",
    )?;
    let value_shape = shape_plan(
        value_metadata.shape(),
        SemanticTransformRole::Vjp,
        "cotangent",
    )?;
    if value_shape.shape.len() < target_shape.shape.len() {
        return Err(SemanticAdTransformError::UnsupportedMetadata {
            role: SemanticTransformRole::Vjp,
            message: "cotangent rank is smaller than its primal-input rank".into(),
        });
    }
    let leading = value_shape.shape.len() - target_shape.shape.len();
    let mut axes: Vec<_> = (0..leading).collect();
    let reduced_singleton_input_axes: Vec<_> = target_shape
        .shape
        .iter()
        .zip(value_shape.shape.iter().skip(leading))
        .enumerate()
        .filter_map(|(axis, (target, actual))| {
            // `axis` indexes the primal input; `axis + leading` is the cotangent
            // axis it was broadcast into.
            (target != actual && axis_is_known_singleton(builder, primal_input, axis))
                .then_some(axis)
        })
        .collect();
    axes.extend(
        reduced_singleton_input_axes
            .iter()
            .map(|&axis| axis + leading),
    );
    if !axes.is_empty() {
        value = builder.add_op(CoreSemanticOp::ReduceSum { axes }, &[value])?[0];
    }
    let value_shape_after_reduction = value_shape_plan(
        builder,
        value,
        SemanticTransformRole::Vjp,
        "cotangent after reduction",
    )?;
    // UpperBound and Exact are precision tags. Equal extent expressions mean
    // there is no shape transformation to perform; dynamic axes are truncated
    // to the primal's runtime size below.
    if value_shape_after_reduction.shape != target_shape.shape {
        value = reshape_broadcast_cotangent_to_input_shape(
            builder,
            value,
            primal_input,
            &target_shape,
            &reduced_singleton_input_axes,
        )?;
    }
    value =
        truncate_value_to_dynamic_axes(builder, value, primal_input, &target_shape.dynamic_axes)?;
    Ok(AdValue::Value(convert_to_dtype_of(
        builder,
        value,
        primal_input,
    )?))
}

/// Finish a cotangent that already has the run-time shape of `primal_input`.
///
/// [`normalize_ad_value`] compares extent expressions and uses runtime extents
/// for bounded axes when it reshapes. At this point only a dtype conversion may
/// still be needed.
fn convert_to_dtype_of<E: AdEmitter>(
    builder: &mut E,
    value: E::Value,
    primal_input: E::Value,
) -> Result<E::Value, ProgramBuildError> {
    let from = builder.value_metadata(value)?.dtype();
    let to = builder.value_metadata(primal_input)?.dtype();
    if from == to {
        return Ok(value);
    }
    Ok(builder.add_op(CoreSemanticOp::Convert { from, to }, &[value])?[0])
}

fn exact_shape(
    shape: &[tenferro_ops::ShapeExtent<tenferro_ops::dim_expr::DimExpr>],
    role: SemanticTransformRole,
    field: &'static str,
) -> Result<Vec<tenferro_ops::dim_expr::DimExpr>, SemanticAdTransformError> {
    shape
        .iter()
        .map(|extent| {
            extent.as_exact().cloned().ok_or_else(|| {
                SemanticAdTransformError::UnsupportedMetadata {
                    role,
                    message: format!("{field} has a bounded or unknown extent"),
                }
            })
        })
        .collect()
}

fn value_shape_plan<E: AdEmitter>(
    builder: &E,
    value: E::Value,
    role: SemanticTransformRole,
    field: &'static str,
) -> Result<ValueShapePlan, SemanticAdTransformError> {
    shape_plan(builder.value_metadata(value)?.shape(), role, field)
}

fn shape_plan(
    shape: &[ShapeExtent<DimExpr>],
    role: SemanticTransformRole,
    field: &'static str,
) -> Result<ValueShapePlan, SemanticAdTransformError> {
    let mut planned_shape = Vec::with_capacity(shape.len());
    let mut dynamic_axes = Vec::new();
    for (axis, extent) in shape.iter().enumerate() {
        match extent {
            ShapeExtent::Exact(expression) => planned_shape.push(expression.clone()),
            ShapeExtent::UpperBound(expression) => {
                planned_shape.push(expression.clone());
                dynamic_axes.push(axis);
            }
            ShapeExtent::Unknown => {
                return Err(SemanticAdTransformError::UnsupportedMetadata {
                    role,
                    message: format!("{field} has an unknown extent without an upper bound"),
                });
            }
        }
    }
    Ok(ValueShapePlan {
        shape: planned_shape,
        dynamic_axes,
    })
}

/// The axis lengths, when every one of them is exact and constant.
///
/// Pass [`AdEmitter::resolved_extents`]: programs imported for the transform keep
/// their symbolic extents, so a value that carries a binding reads its concrete
/// shape from the binding instead of forcing the whole transformed program to
/// become concrete.
pub(super) fn concrete_lengths(extents: &[ShapeExtent<DimExpr>]) -> Option<Vec<usize>> {
    extents
        .iter()
        .map(|extent| match extent {
            ShapeExtent::Exact(DimExpr::Const(length)) => Some(*length),
            _ => None,
        })
        .collect()
}

fn reshape_ad_value_to_shape<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    shape_source: E::Value,
    shape: &ValueShapePlan,
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    match value {
        AdValue::Absent => Ok(AdValue::Absent),
        AdValue::Value(value) => Ok(AdValue::Value(reshape_value_to_input_shape(
            builder,
            value,
            shape_source,
            shape,
        )?)),
    }
}

fn reshape_value_to_input_shape<E: AdEmitter>(
    builder: &mut E,
    value: E::Value,
    shape_source: E::Value,
    shape: &ValueShapePlan,
) -> Result<E::Value, SemanticAdTransformError> {
    let mut inputs = vec![value];
    let shape_input_index = if !shape.dynamic_axes.is_empty() {
        // Dynamic target axes read their actual dimensions from a shape-only
        // operand. Keeping it at input 1 makes the payload independent of
        // symbolic dimensions translated from other program inputs.
        inputs.push(shape_source);
        Some(1)
    } else {
        None
    };
    let to_shape = translate_shape_plan_payload(builder, shape, &mut inputs, shape_input_index);
    Ok(builder.add_op(CoreSemanticOp::Reshape { to_shape }, &inputs)?[0])
}

fn reshape_broadcast_cotangent_to_input_shape<E: AdEmitter>(
    builder: &mut E,
    value: E::Value,
    shape_source: E::Value,
    shape: &ValueShapePlan,
    reduced_singleton_axes: &[usize],
) -> Result<E::Value, SemanticAdTransformError> {
    let padded_singleton_axes: HashSet<_> = reduced_singleton_axes.iter().copied().collect();
    let mut reshape_dims = shape.shape.clone();
    for &axis in reduced_singleton_axes {
        if let Some(extent) = reshape_dims.get_mut(axis) {
            *extent = DimExpr::Const(1);
        }
    }
    let reshape_shape = ValueShapePlan {
        shape: reshape_dims,
        dynamic_axes: shape
            .dynamic_axes
            .iter()
            .copied()
            .filter(|axis| !padded_singleton_axes.contains(axis))
            .collect(),
    };
    reshape_value_to_input_shape(builder, value, shape_source, &reshape_shape)
}

fn broadcast_ad_value_in_dim_to_shape<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    shape: &ValueShapePlan,
    dims: Vec<usize>,
    shape_source: E::Value,
) -> Result<AdValue<E::Value>, ProgramBuildError> {
    match value {
        AdValue::Absent => Ok(AdValue::Absent),
        AdValue::Value(value) => Ok(AdValue::Value(broadcast_value_in_dim_to_shape(
            builder,
            value,
            shape,
            dims,
            shape_source,
        )?)),
    }
}

fn broadcast_value_in_dim_to_shape<E: AdEmitter>(
    builder: &mut E,
    value: E::Value,
    shape: &ValueShapePlan,
    dims: Vec<usize>,
    shape_source: E::Value,
) -> Result<E::Value, ProgramBuildError> {
    let mut inputs = vec![value];
    let shape_input_index = if !shape.dynamic_axes.is_empty() {
        inputs.push(shape_source);
        Some(1)
    } else {
        None
    };
    let output_shape = translate_shape_plan_payload(builder, shape, &mut inputs, shape_input_index);
    Ok(builder.add_op(
        CoreSemanticOp::BroadcastInDim {
            shape: output_shape,
            dims,
        },
        &inputs,
    )?[0])
}

fn translate_shape_plan_payload<E: AdEmitter>(
    builder: &E,
    shape: &ValueShapePlan,
    operation_inputs: &mut Vec<E::Value>,
    runtime_shape_input_index: Option<usize>,
) -> Vec<DimExpr> {
    shape
        .shape
        .iter()
        .enumerate()
        .map(|(axis, extent)| {
            if shape.dynamic_axes.contains(&axis) {
                DimExpr::InputDim {
                    input_idx: runtime_shape_input_index
                        .expect("dynamic shape axes have a shape-source input"),
                    axis,
                }
            } else {
                let mut translated = builder
                    .translate_input_shape_payload(std::slice::from_ref(extent), operation_inputs);
                translated.remove(0)
            }
        })
        .collect()
}

fn truncate_ad_value_to_dynamic_axes<E: AdEmitter>(
    builder: &mut E,
    value: AdValue<E::Value>,
    shape_source: E::Value,
    dynamic_axes: &[usize],
) -> Result<AdValue<E::Value>, SemanticAdTransformError> {
    let AdValue::Value(value) = value else {
        return Ok(AdValue::Absent);
    };
    Ok(AdValue::Value(truncate_value_to_dynamic_axes(
        builder,
        value,
        shape_source,
        dynamic_axes,
    )?))
}

fn truncate_value_to_dynamic_axes<E: AdEmitter>(
    builder: &mut E,
    mut value: E::Value,
    shape_source: E::Value,
    dynamic_axes: &[usize],
) -> Result<E::Value, ProgramBuildError> {
    for &axis in dynamic_axes {
        let size = builder.add_op(CoreSemanticOp::ShapeOf { axis }, &[shape_source])?[0];
        value = builder.add_op(CoreSemanticOp::DynamicTruncate { axis }, &[value, size])?[0];
    }
    Ok(value)
}

fn conjugate_if_complex<E: AdEmitter>(
    builder: &mut E,
    value: E::Value,
) -> Result<E::Value, ProgramBuildError> {
    if matches!(
        builder.value_metadata(value)?.dtype(),
        DType::C32 | DType::C64
    ) {
        Ok(builder.add_op(CoreSemanticOp::Conj, &[value])?[0])
    } else {
        Ok(value)
    }
}

fn finish_derivative(
    builder: SemanticProgramBuilder,
    derivative_input_indices: Vec<Option<usize>>,
    values: Vec<AdValue>,
) -> Result<SemanticAdProgram, SemanticAdTransformError> {
    finish_derivative_with_unpruned(builder, derivative_input_indices, values, false)
        .map(|(program, _)| program)
}

fn finish_derivative_with_unpruned(
    builder: SemanticProgramBuilder,
    derivative_input_indices: Vec<Option<usize>>,
    values: Vec<AdValue>,
    keep_unpruned: bool,
) -> Result<(SemanticAdProgram, Option<FrozenProgram>), SemanticAdTransformError> {
    let mut outputs = Vec::new();
    let derivative_output_indices = values
        .into_iter()
        .map(|value| match value {
            AdValue::Absent => None,
            AdValue::Value(value) => {
                let index = outputs.len();
                outputs.push(value);
                Some(index)
            }
        })
        .collect();
    let frozen = builder.finish(&outputs)?;
    let unpruned = keep_unpruned.then(|| frozen.clone());
    let frozen = prune_dead_derivative_operations(frozen)?;
    let frozen = cancel_double_neg_derivative_operations(frozen)?;
    Ok((
        SemanticAdProgram {
            frozen,
            derivative_input_indices: derivative_input_indices.into_boxed_slice(),
            derivative_output_indices,
        },
        unpruned,
    ))
}

fn prune_dead_derivative_operations(
    frozen: FrozenProgram,
) -> Result<FrozenProgram, SemanticAdTransformError> {
    let mut roots = frozen.program.inputs().to_vec();
    let output_offset = roots.len();
    roots.extend_from_slice(frozen.program.outputs());

    let mut builder = SemanticProgramBuilder::new();
    let imported = builder.import(ProgramImport {
        program: frozen.program.as_ref(),
        bindings: Some(&frozen.bindings),
        input_map: &[],
        roots: &roots,
    })?;
    let outputs = imported.roots()[output_offset..].to_vec();
    Ok(builder.finish(&outputs)?)
}

fn cancel_double_neg_derivative_operations(
    frozen: FrozenProgram,
) -> Result<FrozenProgram, SemanticAdTransformError> {
    let operations = frozen.program.operations().collect::<Vec<_>>();
    if operations.iter().any(|operation| {
        !operation.effects().is_empty()
            || !operation.shape_guards().is_empty()
            || !matches!(operation.op(), SemanticOpRef::Core(_))
    }) {
        return Ok(frozen);
    }

    let mut builder = SemanticProgramBuilder::new();
    let imported = builder.import(ProgramImport {
        program: frozen.program.as_ref(),
        bindings: Some(&frozen.bindings),
        input_map: &[],
        roots: frozen.program.inputs(),
    })?;
    let mut values = frozen
        .program
        .inputs()
        .iter()
        .copied()
        .zip(imported.roots().iter().copied())
        .collect::<HashMap<_, _>>();
    let mut neg_inputs = HashMap::<ProgramValue, ProgramValue>::new();
    let mut changed = false;

    for operation in operations {
        let inputs = operation
            .inputs()
            .iter()
            .copied()
            .map(|value| {
                values.get(&value).copied().ok_or_else(|| {
                    SemanticAdTransformError::UnsupportedMetadata {
                        role: SemanticTransformRole::Jvp,
                        message: "derivative simplifier saw an unmapped value".into(),
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let SemanticOpRef::Core(op) = operation.op() else {
            unreachable!("non-core operations returned above");
        };

        if matches!(op, CoreSemanticOp::Neg) {
            let input = inputs[0];
            if let Some(inner) = neg_inputs.get(&input).copied() {
                values.insert(operation.outputs()[0], inner);
                changed = true;
                continue;
            }
            let output = builder.add_op(CoreSemanticOp::Neg, &[input])?[0];
            neg_inputs.insert(output, input);
            values.insert(operation.outputs()[0], output);
            continue;
        }

        let outputs = builder.add_op(op.clone(), &inputs)?;
        for (source, output) in operation
            .outputs()
            .iter()
            .copied()
            .zip(outputs.iter().copied())
        {
            values.insert(source, output);
        }
    }

    if !changed {
        return Ok(frozen);
    }

    let outputs = frozen
        .program
        .outputs()
        .iter()
        .copied()
        .map(|value| {
            values.get(&value).copied().ok_or_else(|| {
                SemanticAdTransformError::UnsupportedMetadata {
                    role: SemanticTransformRole::Jvp,
                    message: "derivative simplifier saw an unmapped output".into(),
                }
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    prune_dead_derivative_operations(builder.finish(&outputs)?)
}

fn validate_activity(
    role: SemanticTransformRole,
    field: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), SemanticAdTransformError> {
    if expected == actual {
        Ok(())
    } else {
        Err(SemanticAdTransformError::ActivityArity {
            role,
            field,
            expected,
            actual,
        })
    }
}

fn unsupported_core(role: SemanticTransformRole, op: &CoreSemanticOp) -> SemanticAdTransformError {
    SemanticAdTransformError::UnsupportedCore {
        role,
        op: format!("{op:?}"),
    }
}
