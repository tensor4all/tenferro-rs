use computegraph::compile::CompiledProgram;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_ops::ShapeExtent;
use tenferro_tensor::{DType, DotGeneralConfig};
use tinyvec::TinyVec;

use crate::program::SubprogramCall;
use crate::shape_constraint::{discharge, LocalShapeConstraint, SlotScopedShapeConstraint};
use crate::shape_infer::{
    infer_extension_output_meta, infer_extension_output_meta_with_constraints, infer_output_dtype,
    infer_output_extents, infer_output_shapes,
};
use crate::{Error, Result};

use super::exec::{ExecInstruction, ExecOp, ExecProgram};

mod optimizer;
mod options;
pub(crate) mod semantic_staging;

pub use options::{CompilerOptions, OptimizerConfig};

struct PendingShapeConstraints {
    origin_output_slots: Vec<usize>,
    fallback_provenance_slots: Vec<usize>,
    family_id: &'static str,
    constraints: Vec<LocalShapeConstraint>,
    missing_origin: MissingConstraintOrigin,
    require_extension_family: bool,
}

#[derive(Clone, Copy)]
enum MissingConstraintOrigin {
    Prune,
    Preserve,
}

/// Compile a standard operation program into executable instructions.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::extension::compile_std_to_exec;
/// let _compile = compile_std_to_exec;
/// ```
///
/// # Errors
///
/// Returns [`Error::Internal`] when input counts disagree with the program or
/// a slot is missing/out of bounds or has duplicate producers,
/// [`Error::Validation`] with `DTypeMismatch`, `ShapeMismatch`,
/// `RankMismatch`, `AxisOutOfBounds`, `DuplicateAxis`, or `InvalidArgument`
/// for operation metadata and discharged shape constraints, and
/// [`Error::Unsupported`] when an extension cannot be lowered or dispatched.
#[cfg(test)]
pub(crate) fn compile_std_to_exec(
    prog: &CompiledProgram<StdTensorOp>,
    input_dtypes: &[DType],
    input_shapes: &[Vec<DimExpr>],
) -> Result<ExecProgram> {
    compile_std_to_exec_with_effects(
        prog,
        input_dtypes,
        input_shapes,
        CompilerOptions::default(),
        &[],
        input_shapes,
        true,
        &[],
        &[],
    )
}

/// Compile a standard operation program with explicit compiler options.
///
/// # Examples
///
/// ```
/// use tenferro_runtime::extension::compile_std_to_exec_with_options;
/// let _compile = compile_std_to_exec_with_options;
/// ```
///
/// # Errors
///
/// Returns [`Error::Internal`] when input counts disagree with the program or
/// a slot is missing/out of bounds or has duplicate producers,
/// [`Error::Validation`] with `DTypeMismatch`, `ShapeMismatch`,
/// `RankMismatch`, `AxisOutOfBounds`, `DuplicateAxis`, or `InvalidArgument`
/// for operation metadata and discharged shape constraints, and
/// [`Error::Unsupported`] when an extension cannot be lowered or dispatched.
#[cfg(test)]
pub(crate) fn compile_std_to_exec_with_options(
    prog: &CompiledProgram<StdTensorOp>,
    input_dtypes: &[DType],
    input_shapes: &[Vec<DimExpr>],
    options: CompilerOptions,
) -> Result<ExecProgram> {
    compile_std_to_exec_with_effects(
        prog,
        input_dtypes,
        input_shapes,
        options,
        &[],
        input_shapes,
        true,
        &[],
        &[],
    )
}

/// Compile a standard operation program, marking which instructions are observable.
///
/// `subprogram_calls` also runs parallel to `prog.instructions`, or is empty
/// when no instruction carries sub-programs.
///
/// `effectful` runs parallel to `prog.instructions`; an instruction marked there
/// performs an effect, so dead-code elimination keeps it even when nothing consumes
/// its outputs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_std_to_exec_with_effects(
    prog: &CompiledProgram<StdTensorOp>,
    input_dtypes: &[DType],
    input_shapes: &[Vec<DimExpr>],
    options: CompilerOptions,
    scoped_constraints: &[SlotScopedShapeConstraint],
    analysis_input_shapes: &[Vec<DimExpr>],
    infer_extension_constraints: bool,
    effectful: &[bool],
    subprogram_calls: &[&[SubprogramCall]],
) -> Result<ExecProgram> {
    validate_unique_output_producers(prog)?;
    if prog.input_slots.len() != input_dtypes.len() {
        return Err(invalid_compiled_graph(format!(
            "input dtype count {} must match input slot count {}",
            input_dtypes.len(),
            prog.input_slots.len()
        )));
    }
    if prog.input_slots.len() != input_shapes.len() {
        return Err(invalid_compiled_graph(format!(
            "input shape count {} must match input slot count {}",
            input_shapes.len(),
            prog.input_slots.len()
        )));
    }
    if prog.input_slots.len() != analysis_input_shapes.len() {
        return Err(invalid_compiled_graph(format!(
            "analysis input shape count {} must match input slot count {}",
            analysis_input_shapes.len(),
            prog.input_slots.len()
        )));
    }

    let mut slot_dtypes: Vec<Option<DType>> = vec![None; prog.n_slots];
    let mut slot_shapes: Vec<Option<Vec<DimExpr>>> = vec![None; prog.n_slots];
    let mut slot_extents: Vec<Option<Vec<ShapeExtent<DimExpr>>>> = vec![None; prog.n_slots];
    let mut analysis_slot_shapes: Vec<Option<Vec<DimExpr>>> = vec![None; prog.n_slots];
    let mut pending_constraints = Vec::new();

    for (index, &slot) in prog.input_slots.iter().enumerate() {
        slot_dtypes[slot] = Some(input_dtypes[index]);
        slot_shapes[slot] = Some(input_shapes[index].clone());
        slot_extents[slot] = Some(exact_extents_from_shape(&input_shapes[index]));
        analysis_slot_shapes[slot] = Some(analysis_input_shapes[index].clone());
    }

    let instructions = prog
        .instructions
        .iter()
        .enumerate()
        .map(|(semantic_operation_index, instr)| {
            let input_dtypes: Vec<DType> = instr
                .inputs
                .iter()
                .map(|&slot| {
                    slot_dtypes
                        .get(slot)
                        .and_then(|dtype| *dtype)
                        .ok_or_else(|| missing_slot_meta("dtype", slot))
                })
                .collect::<Result<_>>()?;
            let input_shapes_refs: Vec<&[DimExpr]> = instr
                .inputs
                .iter()
                .map(|&slot| {
                    slot_shapes
                        .get(slot)
                        .and_then(|shape| shape.as_deref())
                        .ok_or_else(|| missing_slot_meta("shape", slot))
                })
                .collect::<Result<_>>()?;
            let input_extents_refs: Vec<&[ShapeExtent<DimExpr>]> = instr
                .inputs
                .iter()
                .map(|&slot| {
                    slot_extents
                        .get(slot)
                        .and_then(|extents| extents.as_deref())
                        .ok_or_else(|| missing_slot_meta("extents", slot))
                })
                .collect::<Result<_>>()?;
            let analysis_input_shape_refs: Vec<&[DimExpr]> = instr
                .inputs
                .iter()
                .map(|&slot| {
                    analysis_slot_shapes
                        .get(slot)
                        .and_then(|shape| shape.as_deref())
                        .ok_or_else(|| missing_slot_meta("analysis shape", slot))
                })
                .collect::<Result<_>>()?;

            let (output_dtypes, output_shapes, output_extents, analysis_output_shapes) =
                if let StdTensorOp::Extension(ext) = &instr.operation {
                    let local_input_shapes: Vec<_> = analysis_input_shape_refs
                        .iter()
                        .enumerate()
                        .map(|(input_idx, shape)| DimExpr::input_shape(input_idx, shape.len()))
                        .collect();
                    let local_input_shape_refs: Vec<_> =
                        local_input_shapes.iter().map(Vec::as_slice).collect();
                    let inferred = infer_extension_output_meta_with_constraints(
                        ext.as_ref(),
                        &input_dtypes,
                        &local_input_shape_refs,
                        subprogram_calls
                            .get(semantic_operation_index)
                            .copied()
                            .unwrap_or_default(),
                    )?;
                    let mut inferred_constraints = inferred.constraints;
                    for local in &mut inferred_constraints {
                        local.lhs = lower_scoped_dim_expr(
                            &local.lhs,
                            &instr.inputs,
                            &analysis_slot_shapes,
                            local,
                        )?;
                        local.rhs = lower_scoped_dim_expr(
                            &local.rhs,
                            &instr.inputs,
                            &analysis_slot_shapes,
                            local,
                        )?;
                    }
                    if infer_extension_constraints && !inferred_constraints.is_empty() {
                        pending_constraints.push(PendingShapeConstraints {
                            origin_output_slots: instr.outputs.clone(),
                            fallback_provenance_slots: Vec::new(),
                            family_id: ext.family_id(),
                            constraints: inferred_constraints,
                            missing_origin: MissingConstraintOrigin::Prune,
                            require_extension_family: true,
                        });
                    }
                    let metas = inferred.output_metas;
                    if metas.len() != instr.outputs.len() {
                        return Err(invalid_compiled_graph(format!(
                            "extension family_id={:?} inferred {} output metas for {} output slots",
                            ext.family_id(),
                            metas.len(),
                            instr.outputs.len()
                        )));
                    }
                    let dtypes: Vec<DType> = metas.iter().map(|(dtype, _)| *dtype).collect();
                    let local_shapes: Vec<Vec<DimExpr>> =
                        metas.into_iter().map(|(_dtype, shape)| shape).collect();
                    let shapes = resolve_shapes(&local_shapes, &input_shapes_refs)?;
                    let analysis_shapes =
                        resolve_shapes(&local_shapes, &analysis_input_shape_refs)?;
                    let extents = resolve_withheld_exactness(
                        exact_extents_from_shapes(&shapes),
                        &input_extents_refs,
                    );
                    (dtypes, shapes, extents, analysis_shapes)
                } else {
                    let dtype = infer_output_dtype(&instr.operation, &input_dtypes)?;
                    let shapes = infer_output_shapes(&instr.operation, &input_shapes_refs)?;
                    let extents = infer_output_extents(&instr.operation, &input_shapes_refs)?;
                    if shapes.len() != instr.outputs.len() {
                        return Err(invalid_compiled_graph(format!(
                            "{:?} inferred {} output shapes for {} output slots",
                            instr.operation,
                            shapes.len(),
                            instr.outputs.len()
                        )));
                    }
                    if extents.len() != instr.outputs.len() {
                        return Err(invalid_compiled_graph(format!(
                            "{:?} inferred {} output extents for {} output slots",
                            instr.operation,
                            extents.len(),
                            instr.outputs.len()
                        )));
                    }
                    let resolved_extents =
                        resolve_output_extents(extents, &input_shapes_refs, &input_extents_refs)?;
                    let analysis_shapes =
                        infer_output_shapes(&instr.operation, &analysis_input_shape_refs)?;
                    let analysis_shapes = if matches!(
                        instr.operation,
                        StdTensorOp::Reshape { .. } | StdTensorOp::BroadcastInDim { .. }
                    ) {
                        match resolve_shapes(&analysis_shapes, &analysis_input_shape_refs) {
                            Ok(resolved) => resolved,
                            // This parallel analysis is best-effort: expressions such as a
                            // deliberately unresolved `InputDim` must stay symbolic here. The
                            // executable output-shape path above remains authoritative and keeps
                            // its typed validation.
                            Err(_) => analysis_shapes,
                        }
                    } else {
                        analysis_shapes
                    };
                    (
                        vec![dtype; instr.outputs.len()],
                        shapes,
                        resolved_extents,
                        analysis_shapes,
                    )
                };

            let instruction_dtype = output_dtypes
                .first()
                .copied()
                .ok_or_else(|| invalid_compiled_graph("instruction has no outputs"))?;
            for (((slot, dtype), shape), extents) in instr
                .outputs
                .iter()
                .zip(output_dtypes.iter())
                .zip(output_shapes.iter())
                .zip(output_extents.iter())
            {
                let Some(slot_dtype) = slot_dtypes.get_mut(*slot) else {
                    return Err(invalid_compiled_graph(format!(
                        "output slot {} is outside slot table of length {}",
                        slot, prog.n_slots
                    )));
                };
                *slot_dtype = Some(*dtype);
                slot_shapes[*slot] = Some(shape.clone());
                slot_extents[*slot] = Some(extents.clone());
            }
            for (&slot, shape) in instr.outputs.iter().zip(analysis_output_shapes.iter()) {
                analysis_slot_shapes[slot] = Some(shape.clone());
            }

            Ok(ExecInstruction {
                op: ExecOp::from_std_tensor_op(&instr.operation),
                semantic_operation_index: Some(semantic_operation_index),
                input_slots: instr.inputs.clone(),
                output_slots: instr.outputs.clone(),
                dtype: instruction_dtype,
                output_shapes: output_shapes.into_iter().collect(),
                output_extents: output_extents.into_iter().collect(),
                last_use: Vec::new(),
                input_views: Vec::new(),
                effectful: effectful
                    .get(semantic_operation_index)
                    .copied()
                    .unwrap_or(false),
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut pre_optimizer_producer_by_slot = vec![None; prog.n_slots];
    for (instruction_index, instruction) in instructions.iter().enumerate() {
        for &slot in &instruction.output_slots {
            pre_optimizer_producer_by_slot[slot] = Some(instruction_index);
        }
    }
    for scoped in scoped_constraints {
        let mut local = scoped.local.clone();
        local.lhs = lower_scoped_dim_expr(
            &local.lhs,
            &scoped.input_slots,
            &analysis_slot_shapes,
            &local,
        )?;
        local.rhs = lower_scoped_dim_expr(
            &local.rhs,
            &scoped.input_slots,
            &analysis_slot_shapes,
            &local,
        )?;
        let fallback_provenance_slots = scoped
            .origin_slots
            .iter()
            .filter_map(|&slot| {
                pre_optimizer_producer_by_slot
                    .get(slot)
                    .copied()
                    .flatten()
                    .and_then(|index| instructions.get(index))
                    .map(|instruction| instruction.input_slots.as_slice())
            })
            .flatten()
            .copied()
            .collect();
        pending_constraints.push(PendingShapeConstraints {
            origin_output_slots: scoped.origin_slots.clone(),
            fallback_provenance_slots,
            family_id: local.source.family_id,
            constraints: vec![local],
            missing_origin: MissingConstraintOrigin::Preserve,
            require_extension_family: false,
        });
    }

    let mut program = ExecProgram {
        instructions,
        input_slots: prog.input_slots.clone(),
        output_slots: prog.output_slots.clone(),
        n_slots: prog.n_slots,
        shape_guards: Vec::new(),
    };
    optimizer::optimize_exec_program(&mut program, input_dtypes, input_shapes, options.optimizer)?;
    hoist_constants(&mut program);
    // Build the final SSA index once. Provenance resolution below is then
    // O(total constraint-origin outputs), rather than rescanning all final
    // instructions for every constraint-bearing extension.
    let producer_by_slot = producer_index_by_slot(&program)?;
    let mut constraints = Vec::new();
    for pending in pending_constraints {
        let instruction_index = pending.origin_output_slots.iter().find_map(|&slot| {
            let index = producer_by_slot.get(slot).copied().flatten()?;
            program.instructions.get(index).and_then(|instruction| {
                (!pending.require_extension_family
                    || matches!(
                        &instruction.op,
                        ExecOp::Extension(extension)
                            if extension.family_id() == pending.family_id
                    ))
                .then_some(index)
            })
        });
        let instruction_index = instruction_index.or_else(|| {
            pending
                .fallback_provenance_slots
                .iter()
                .find_map(|&slot| producer_by_slot.get(slot).copied().flatten())
        });
        if instruction_index.is_none()
            && matches!(pending.missing_origin, MissingConstraintOrigin::Prune)
        {
            continue;
        }
        constraints.extend(pending.constraints.into_iter().map(|mut constraint| {
            constraint.source.instruction_index = instruction_index;
            constraint
        }));
    }
    program.shape_guards = discharge(constraints)?;
    Ok(program)
}

pub(crate) fn lower_scoped_dim_expr(
    expr: &DimExpr,
    input_slots: &[usize],
    slot_shapes: &[Option<Vec<DimExpr>>],
    constraint: &LocalShapeConstraint,
) -> Result<DimExpr> {
    let evaluation_error = |cause| Error::ShapeConstraintEvaluation {
        family: constraint.source.family_id,
        instruction_index: constraint.source.instruction_index,
        relation: constraint.relation,
        expression: format!("{expr:?}"),
        cause,
    };
    match expr {
        DimExpr::Const(value) => Ok(DimExpr::Const(*value)),
        DimExpr::InputDim { input_idx, axis } => {
            let slot = input_slots.get(*input_idx).copied().ok_or_else(|| {
                evaluation_error(crate::ShapeConstraintEvalError::MissingInput {
                    input_idx: *input_idx,
                    input_count: input_slots.len(),
                })
            })?;
            let shape = slot_shapes
                .get(slot)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    evaluation_error(crate::ShapeConstraintEvalError::MissingInput {
                        input_idx: *input_idx,
                        input_count: input_slots.len(),
                    })
                })?;
            shape.get(*axis).cloned().ok_or_else(|| {
                evaluation_error(crate::ShapeConstraintEvalError::AxisOutOfBounds {
                    input_idx: *input_idx,
                    axis: *axis,
                    rank: shape.len(),
                })
            })
        }
        DimExpr::Add(lhs, rhs) => Ok(DimExpr::add(
            lower_scoped_dim_expr(lhs, input_slots, slot_shapes, constraint)?,
            lower_scoped_dim_expr(rhs, input_slots, slot_shapes, constraint)?,
        )),
        DimExpr::Sub(lhs, rhs) => Ok(DimExpr::sub(
            lower_scoped_dim_expr(lhs, input_slots, slot_shapes, constraint)?,
            lower_scoped_dim_expr(rhs, input_slots, slot_shapes, constraint)?,
        )),
        DimExpr::Mul(lhs, rhs) => Ok(DimExpr::mul(
            lower_scoped_dim_expr(lhs, input_slots, slot_shapes, constraint)?,
            lower_scoped_dim_expr(rhs, input_slots, slot_shapes, constraint)?,
        )),
        DimExpr::FloorDiv(lhs, rhs) => Ok(DimExpr::floor_div(
            lower_scoped_dim_expr(lhs, input_slots, slot_shapes, constraint)?,
            lower_scoped_dim_expr(rhs, input_slots, slot_shapes, constraint)?,
        )),
        DimExpr::Min(lhs, rhs) => Ok(DimExpr::min(
            lower_scoped_dim_expr(lhs, input_slots, slot_shapes, constraint)?,
            lower_scoped_dim_expr(rhs, input_slots, slot_shapes, constraint)?,
        )),
        DimExpr::Max(lhs, rhs) => Ok(DimExpr::max(
            lower_scoped_dim_expr(lhs, input_slots, slot_shapes, constraint)?,
            lower_scoped_dim_expr(rhs, input_slots, slot_shapes, constraint)?,
        )),
    }
}

fn invalid_compiled_graph(message: impl Into<String>) -> Error {
    Error::Internal(message.into())
}

fn missing_slot_meta(kind: &'static str, slot: usize) -> Error {
    invalid_compiled_graph(format!("missing {kind} for slot {slot}"))
}

fn validate_unique_output_producers(prog: &CompiledProgram<StdTensorOp>) -> Result<()> {
    let mut producer_by_slot = vec![None; prog.n_slots];
    for (instruction_index, instruction) in prog.instructions.iter().enumerate() {
        for &slot in &instruction.outputs {
            let Some(producer) = producer_by_slot.get_mut(slot) else {
                return Err(invalid_compiled_graph(format!(
                    "output slot {slot} is outside slot table of length {}",
                    prog.n_slots
                )));
            };
            if let Some(previous_instruction_index) = producer.replace(instruction_index) {
                return Err(invalid_compiled_graph(format!(
                    "output slot {slot} has duplicate producers at instructions \
                     {previous_instruction_index} and {instruction_index}"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn exact_extents_from_shape(shape: &[DimExpr]) -> Vec<ShapeExtent<DimExpr>> {
    shape.iter().cloned().map(ShapeExtent::exact).collect()
}

fn exact_extents_from_shapes(shapes: &[Vec<DimExpr>]) -> Vec<Vec<ShapeExtent<DimExpr>>> {
    shapes
        .iter()
        .map(|shape| exact_extents_from_shape(shape))
        .collect()
}

fn resolve_shapes(
    shapes: &[Vec<DimExpr>],
    input_shapes: &[&[DimExpr]],
) -> Result<Vec<Vec<DimExpr>>> {
    shapes
        .iter()
        .map(|shape| {
            shape
                .iter()
                .map(|dim| resolve_dim_expr(dim, input_shapes))
                .collect()
        })
        .collect()
}

/// Withhold exactness the inputs do not justify.
///
/// The rule itself lives in [`crate::shape_infer`]; this only adapts it to the
/// per-instruction input extents the lowering has at hand, so a core operation and an
/// extension cannot disagree about what they may publish.
fn resolve_withheld_exactness(
    extents: Vec<Vec<ShapeExtent<DimExpr>>>,
    input_extents: &[&[ShapeExtent<DimExpr>]],
) -> Vec<Vec<ShapeExtent<DimExpr>>> {
    let precision =
        crate::shape_infer::extent_precision(input_extents.iter().flat_map(|shape| shape.iter()));
    extents
        .into_iter()
        .map(|shape_extents| {
            crate::shape_infer::withhold_unproved_exactness(shape_extents, precision).collect()
        })
        .collect()
}

fn resolve_output_extents(
    extents: Vec<Vec<ShapeExtent<DimExpr>>>,
    input_shapes: &[&[DimExpr]],
    input_extents: &[&[ShapeExtent<DimExpr>]],
) -> Result<Vec<Vec<ShapeExtent<DimExpr>>>> {
    let resolved = extents
        .into_iter()
        .map(|shape_extents| {
            shape_extents
                .into_iter()
                .map(|extent| resolve_extent(extent, input_shapes, input_extents))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(resolve_withheld_exactness(resolved, input_extents))
}

fn resolve_extent(
    extent: ShapeExtent<DimExpr>,
    input_shapes: &[&[DimExpr]],
    input_extents: &[&[ShapeExtent<DimExpr>]],
) -> Result<ShapeExtent<DimExpr>> {
    match extent {
        ShapeExtent::Exact(dim) => match dim_expr_extent_kind(&dim, input_extents) {
            ExtentKind::Exact => Ok(ShapeExtent::exact(resolve_dim_expr(&dim, input_shapes)?)),
            ExtentKind::UpperBound => Ok(ShapeExtent::upper_bound(resolve_dim_expr(
                &dim,
                input_shapes,
            )?)),
            ExtentKind::Unknown => Ok(ShapeExtent::unknown()),
        },
        ShapeExtent::UpperBound(dim) => match dim_expr_extent_kind(&dim, input_extents) {
            ExtentKind::Unknown => Ok(ShapeExtent::unknown()),
            ExtentKind::Exact | ExtentKind::UpperBound => Ok(ShapeExtent::upper_bound(
                resolve_dim_expr(&dim, input_shapes)?,
            )),
        },
        ShapeExtent::Unknown => Ok(ShapeExtent::unknown()),
    }
}

fn resolve_dim_expr(expr: &DimExpr, input_shapes: &[&[DimExpr]]) -> Result<DimExpr> {
    match expr {
        DimExpr::Const(value) => Ok(DimExpr::Const(*value)),
        DimExpr::InputDim { input_idx, axis } => input_shapes
            .get(*input_idx)
            .and_then(|shape| shape.get(*axis))
            .cloned()
            .ok_or_else(|| {
                invalid_compiled_graph(format!(
                    "InputDim({}, {}) cannot be resolved from {} input shapes",
                    input_idx,
                    axis,
                    input_shapes.len()
                ))
            }),
        DimExpr::Add(a, b) => Ok(DimExpr::add(
            resolve_dim_expr(a, input_shapes)?,
            resolve_dim_expr(b, input_shapes)?,
        )),
        DimExpr::Sub(a, b) => Ok(DimExpr::sub(
            resolve_dim_expr(a, input_shapes)?,
            resolve_dim_expr(b, input_shapes)?,
        )),
        DimExpr::Mul(a, b) => Ok(DimExpr::mul(
            resolve_dim_expr(a, input_shapes)?,
            resolve_dim_expr(b, input_shapes)?,
        )),
        DimExpr::FloorDiv(a, b) => Ok(DimExpr::floor_div(
            resolve_dim_expr(a, input_shapes)?,
            resolve_dim_expr(b, input_shapes)?,
        )),
        DimExpr::Min(a, b) => Ok(DimExpr::min(
            resolve_dim_expr(a, input_shapes)?,
            resolve_dim_expr(b, input_shapes)?,
        )),
        DimExpr::Max(a, b) => Ok(DimExpr::max(
            resolve_dim_expr(a, input_shapes)?,
            resolve_dim_expr(b, input_shapes)?,
        )),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExtentKind {
    Exact,
    UpperBound,
    Unknown,
}

fn dim_expr_extent_kind(expr: &DimExpr, input_extents: &[&[ShapeExtent<DimExpr>]]) -> ExtentKind {
    match expr {
        DimExpr::Const(_) => ExtentKind::Exact,
        DimExpr::InputDim { input_idx, axis } => input_extents
            .get(*input_idx)
            .and_then(|shape| shape.get(*axis))
            .map(extent_kind)
            .unwrap_or(ExtentKind::Unknown),
        DimExpr::Add(a, b) | DimExpr::Mul(a, b) | DimExpr::Min(a, b) | DimExpr::Max(a, b) => {
            combine_monotonic_kinds(
                dim_expr_extent_kind(a, input_extents),
                dim_expr_extent_kind(b, input_extents),
            )
        }
        DimExpr::FloorDiv(a, b) => match (
            dim_expr_extent_kind(a, input_extents),
            dim_expr_extent_kind(b, input_extents),
        ) {
            (ExtentKind::Exact, ExtentKind::Exact) => ExtentKind::Exact,
            (ExtentKind::UpperBound, ExtentKind::Exact) => ExtentKind::UpperBound,
            _ => ExtentKind::Unknown,
        },
        DimExpr::Sub(a, b) => match (
            dim_expr_extent_kind(a, input_extents),
            dim_expr_extent_kind(b, input_extents),
        ) {
            (ExtentKind::Exact, ExtentKind::Exact) => ExtentKind::Exact,
            _ => ExtentKind::Unknown,
        },
    }
}

fn extent_kind(extent: &ShapeExtent<DimExpr>) -> ExtentKind {
    match extent {
        ShapeExtent::Exact(_) => ExtentKind::Exact,
        ShapeExtent::UpperBound(_) => ExtentKind::UpperBound,
        ShapeExtent::Unknown => ExtentKind::Unknown,
    }
}

fn combine_monotonic_kinds(lhs: ExtentKind, rhs: ExtentKind) -> ExtentKind {
    match (lhs, rhs) {
        (ExtentKind::Unknown, _) | (_, ExtentKind::Unknown) => ExtentKind::Unknown,
        (ExtentKind::Exact, ExtentKind::Exact) => ExtentKind::Exact,
        _ => ExtentKind::UpperBound,
    }
}

#[derive(Clone, Copy)]
struct SlotMeta {
    dtype: DType,
    source: SlotMetaSource,
}

#[derive(Clone, Copy)]
enum SlotMetaSource {
    Input(usize),
    InstructionOutput { instruction: usize, output: usize },
}

type AxisVec = TinyVec<[usize; 4]>;

// ============================================================================
// Pass 0: ConjSinking
// ============================================================================
//
// Move `Conj` through single-use non-contraction commuting standard ops so
// layout passes can still see through Transpose/Reshape and `dot_conj_folding`
// can fold input conjugation into `DotGeneralWithConj` without cloning
// multi-use or contraction producers.

/// Sink `Conj` through commuting standard ops.
///
/// `input_dtypes` and `input_shapes` are the program-input metadata matching
/// `program.input_slots`. They are required because `ExecProgram` stores
/// metadata on instruction outputs, but not on program inputs.
pub(crate) fn conj_sinking(
    program: &mut ExecProgram,
    input_dtypes: &[DType],
    input_shapes: &[Vec<DimExpr>],
) -> Result<()> {
    if program.input_slots.len() != input_dtypes.len() {
        return Err(invalid_compiled_graph(format!(
            "conj_sinking input dtype count {} must match input slot count {}",
            input_dtypes.len(),
            program.input_slots.len()
        )));
    }
    if program.input_slots.len() != input_shapes.len() {
        return Err(invalid_compiled_graph(format!(
            "conj_sinking input shape count {} must match input slot count {}",
            input_shapes.len(),
            program.input_slots.len()
        )));
    }

    // The pass re-infers extension output dtypes from the payload alone, which
    // cannot be done without the sub-programs of an operation. It is only an
    // optimization, so a program that carries any is left as it is.
    if program
        .instructions
        .iter()
        .any(|instr| matches!(&instr.op, ExecOp::Extension(ext) if ext.subprogram_count() > 0))
    {
        return Ok(());
    }
    loop {
        if !conj_sinking_one_pass(program, input_dtypes, input_shapes)? {
            break;
        }
    }
    Ok(())
}

fn conj_sinking_one_pass(
    program: &mut ExecProgram,
    input_dtypes: &[DType],
    input_shapes: &[Vec<DimExpr>],
) -> Result<bool> {
    let mut slot_meta = collect_input_slot_meta(program, input_dtypes)?;
    let live_use_counts = live_slot_use_counts(program)?;
    let mut redirect: Vec<usize> = (0..program.n_slots).collect();
    let mut conj_cache: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut new_instructions = Vec::with_capacity(program.instructions.len());
    let mut changed = false;

    let instructions = std::mem::take(&mut program.instructions);
    for mut instr in instructions {
        for slot in &mut instr.input_slots {
            *slot = resolve_slot_redirect(*slot, &redirect)?;
        }

        if matches!(instr.op, ExecOp::Conj) && instr.input_slots.len() == 1 {
            let input_slot = instr.input_slots[0];
            if let Some(producer) = producer_for_slot(&slot_meta, &new_instructions, input_slot) {
                if matches!(producer.op, ExecOp::Conj) && producer.input_slots.len() == 1 {
                    let replacement = resolve_slot_redirect(producer.input_slots[0], &redirect)?;
                    for &slot in &instr.output_slots {
                        redirect[slot] = replacement;
                    }
                    changed = true;
                    continue;
                }

                let is_live_conj = instr.effectful
                    || instr
                        .output_slots
                        .iter()
                        .any(|&slot| live_use_counts.get(slot).copied().is_some_and(|c| c > 0));
                if is_live_conj
                    && producer.output_slots.len() == 1
                    && !producer.effectful
                    && live_use_counts.get(input_slot).copied() == Some(1)
                    && let Some(commuting_inputs) = conj_commuting_input_indices(
                        producer,
                        producer.input_slots.len(),
                        &slot_meta,
                    )
                {
                    let mut input_slots = producer.input_slots.clone();
                    let op = producer.op.clone();
                    for input_idx in commuting_inputs {
                        let input_slot = input_slots[input_idx];
                        input_slots[input_idx] = ConjSinkingState {
                            slot_meta: &mut slot_meta,
                            input_shapes,
                            conj_cache: &mut conj_cache,
                            new_instructions: &mut new_instructions,
                            n_slots: &mut program.n_slots,
                            redirect: &mut redirect,
                        }
                        .ensure_conj_slot(input_slot)?;
                    }
                    instr.op = op;
                    instr.input_slots = input_slots;
                    changed = true;
                }
            }
        }

        record_producer(
            &mut slot_meta,
            &instr,
            new_instructions.len(),
            &new_instructions,
            input_shapes,
        )?;
        new_instructions.push(instr);
    }

    for slot in &mut program.output_slots {
        *slot = resolve_slot_redirect(*slot, &redirect)?;
    }
    program.instructions = new_instructions;
    Ok(changed)
}

fn live_slot_use_counts(program: &ExecProgram) -> Result<Vec<usize>> {
    let mut live_slots = vec![false; program.n_slots];
    let mut counts = vec![0usize; program.n_slots];
    for &slot in &program.output_slots {
        let (Some(live), Some(count)) = (live_slots.get_mut(slot), counts.get_mut(slot)) else {
            return Err(invalid_compiled_graph(format!(
                "live-use output slot {slot} is outside slot table of length {}",
                program.n_slots
            )));
        };
        *live = true;
        *count += 1;
    }
    for instr in program.instructions.iter().rev() {
        let mut has_live_output = instr.effectful;
        for &slot in &instr.output_slots {
            let Some(&is_live) = live_slots.get(slot) else {
                return Err(invalid_compiled_graph(format!(
                    "live-use instruction output slot {slot} is outside slot table of length {}",
                    program.n_slots
                )));
            };
            has_live_output |= is_live;
        }
        for &slot in &instr.input_slots {
            let (Some(live), Some(count)) = (live_slots.get_mut(slot), counts.get_mut(slot)) else {
                return Err(invalid_compiled_graph(format!(
                    "live-use instruction input slot {slot} is outside slot table of length {}",
                    program.n_slots
                )));
            };
            if has_live_output {
                *live = true;
                *count += 1;
            }
        }
    }
    Ok(counts)
}

fn collect_input_slot_meta(
    program: &ExecProgram,
    input_dtypes: &[DType],
) -> Result<Vec<Option<SlotMeta>>> {
    let mut slot_meta = vec![None; program.n_slots];
    for (index, &slot) in program.input_slots.iter().enumerate() {
        let Some(meta_slot) = slot_meta.get_mut(slot) else {
            return Err(invalid_compiled_graph(format!(
                "input slot {} is outside slot table of length {}",
                slot, program.n_slots
            )));
        };
        *meta_slot = Some(SlotMeta {
            dtype: input_dtypes[index],
            source: SlotMetaSource::Input(index),
        });
    }
    Ok(slot_meta)
}

fn slot_shape<'a>(
    slot: usize,
    slot_meta: &[Option<SlotMeta>],
    instructions: &'a [ExecInstruction],
    input_shapes: &'a [Vec<DimExpr>],
) -> Result<&'a [DimExpr]> {
    let shape = match slot_meta
        .get(slot)
        .and_then(Option::as_ref)
        .map(|meta| meta.source)
    {
        Some(SlotMetaSource::Input(input)) => input_shapes.get(input),
        Some(SlotMetaSource::InstructionOutput {
            instruction,
            output,
        }) => instructions
            .get(instruction)
            .and_then(|instr| instr.output_shapes.get(output)),
        None => None,
    };
    shape
        .map(Vec::as_slice)
        .ok_or_else(|| missing_slot_meta("shape", slot))
}

fn instruction_output_dtypes(
    instr: &ExecInstruction,
    slot_meta: &[Option<SlotMeta>],
    instructions: &[ExecInstruction],
    input_shapes: &[Vec<DimExpr>],
) -> Result<Vec<DType>> {
    let ExecOp::Extension(ext) = &instr.op else {
        return Ok(vec![instr.dtype; instr.output_slots.len()]);
    };
    let input_dtypes: Vec<DType> = instr
        .input_slots
        .iter()
        .map(|&slot| {
            slot_meta
                .get(slot)
                .and_then(Option::as_ref)
                .ok_or_else(|| missing_slot_meta("dtype", slot))
                .map(|meta| meta.dtype)
        })
        .collect::<Result<_>>()?;
    let input_shape_refs: Vec<&[DimExpr]> = instr
        .input_slots
        .iter()
        .map(|&slot| slot_shape(slot, slot_meta, instructions, input_shapes))
        .collect::<Result<_>>()?;
    let metas = infer_extension_output_meta(ext.as_ref(), &input_dtypes, &input_shape_refs)?;
    if metas.len() != instr.output_slots.len() {
        return Err(invalid_compiled_graph(format!(
            "extension family_id={:?} inferred {} output metas for {} output slots",
            ext.family_id(),
            metas.len(),
            instr.output_slots.len()
        )));
    }
    Ok(metas.into_iter().map(|(dtype, _shape)| dtype).collect())
}

struct ConjSinkingState<'a> {
    slot_meta: &'a mut Vec<Option<SlotMeta>>,
    input_shapes: &'a [Vec<DimExpr>],
    conj_cache: &'a mut std::collections::HashMap<usize, usize>,
    new_instructions: &'a mut Vec<ExecInstruction>,
    n_slots: &'a mut usize,
    redirect: &'a mut Vec<usize>,
}

impl ConjSinkingState<'_> {
    fn ensure_conj_slot(&mut self, slot: usize) -> Result<usize> {
        let slot = resolve_slot_redirect(slot, self.redirect)?;
        if let Some(producer) = producer_for_slot(self.slot_meta, self.new_instructions, slot)
            && matches!(producer.op, ExecOp::Conj)
            && producer.input_slots.len() == 1
        {
            return resolve_slot_redirect(producer.input_slots[0], self.redirect);
        }
        if let Some(&conj_slot) = self.conj_cache.get(&slot) {
            return Ok(conj_slot);
        }

        let meta = self
            .slot_meta
            .get(slot)
            .and_then(Option::as_ref)
            .copied()
            .ok_or_else(|| missing_slot_meta("metadata", slot))?;
        let shape = slot_shape(
            slot,
            self.slot_meta,
            self.new_instructions,
            self.input_shapes,
        )?
        .to_vec();
        let extents = match meta.source {
            SlotMetaSource::Input(_) => exact_extents_from_shape(&shape),
            SlotMetaSource::InstructionOutput {
                instruction,
                output,
            } => self
                .new_instructions
                .get(instruction)
                .and_then(|instr| instr.output_extents.get(output))
                .cloned()
                .ok_or_else(|| missing_slot_meta("extents", slot))?,
        };
        let output_slot = *self.n_slots;
        *self.n_slots += 1;
        self.redirect.push(output_slot);
        self.slot_meta.push(None);

        let instr = ExecInstruction {
            op: ExecOp::Conj,
            semantic_operation_index: None,
            input_slots: vec![slot],
            output_slots: vec![output_slot],
            dtype: meta.dtype,
            output_shapes: vec![shape].into_iter().collect(),
            output_extents: vec![extents].into_iter().collect(),
            last_use: Vec::new(),
            input_views: Vec::new(),
            effectful: false,
        };
        record_producer(
            self.slot_meta,
            &instr,
            self.new_instructions.len(),
            self.new_instructions,
            self.input_shapes,
        )?;
        self.new_instructions.push(instr);
        self.conj_cache.insert(slot, output_slot);
        Ok(output_slot)
    }
}

fn record_producer(
    slot_meta: &mut [Option<SlotMeta>],
    instr: &ExecInstruction,
    instruction: usize,
    instructions: &[ExecInstruction],
    input_shapes: &[Vec<DimExpr>],
) -> Result<()> {
    let output_dtypes = instruction_output_dtypes(instr, slot_meta, instructions, input_shapes)?;
    for (output, (&slot, dtype)) in instr.output_slots.iter().zip(output_dtypes).enumerate() {
        if slot >= slot_meta.len() {
            return Err(invalid_compiled_graph(format!(
                "producer output slot {slot} is outside producer map of length {}",
                slot_meta.len()
            )));
        }
        slot_meta[slot] = Some(SlotMeta {
            dtype,
            source: SlotMetaSource::InstructionOutput {
                instruction,
                output,
            },
        });
    }
    Ok(())
}

fn producer_for_slot<'a>(
    slot_meta: &[Option<SlotMeta>],
    instructions: &'a [ExecInstruction],
    slot: usize,
) -> Option<&'a ExecInstruction> {
    match slot_meta.get(slot).and_then(Option::as_ref)?.source {
        SlotMetaSource::Input(_) => None,
        SlotMetaSource::InstructionOutput { instruction, .. } => instructions.get(instruction),
    }
}

fn resolve_slot_redirect(mut slot: usize, redirect: &[usize]) -> Result<usize> {
    let origin = slot;
    // INVARIANT: ConjSinking writes resolved targets and appends identity entries, so production needs at most one hop.
    let mut remaining = redirect.len();
    while slot < redirect.len() && redirect[slot] != slot {
        if remaining == 0 {
            return Err(invalid_compiled_graph(format!(
                "redirect cycle while resolving slot {origin}: revisited slot {slot}"
            )));
        }
        remaining -= 1;
        slot = redirect[slot];
    }
    Ok(slot)
}

fn conj_commuting_input_indices(
    producer: &ExecInstruction,
    input_len: usize,
    slot_meta: &[Option<SlotMeta>],
) -> Option<Vec<usize>> {
    match &producer.op {
        ExecOp::Add | ExecOp::Multiply | ExecOp::Divide => Some((0..input_len).collect()),
        ExecOp::Convert { .. } => {
            let input_dtype = producer
                .input_slots
                .first()
                .and_then(|&slot| slot_meta.get(slot))
                .and_then(Option::as_ref)
                .map(|meta| meta.dtype)?;
            (dtype_supports_conj(input_dtype) && dtype_supports_conj(producer.dtype))
                .then_some(vec![0])
        }
        ExecOp::Negate
        | ExecOp::ReduceSum { .. }
        | ExecOp::ReduceSumSquares { .. }
        | ExecOp::ReduceProd { .. }
        | ExecOp::Transpose { .. }
        | ExecOp::Reshape { .. }
        | ExecOp::BroadcastInDim { .. }
        | ExecOp::Slice(_)
        | ExecOp::DynamicSlice { .. }
        | ExecOp::Pad(_)
        | ExecOp::Reverse { .. }
        | ExecOp::ExtractDiag { .. }
        | ExecOp::EmbedDiag { .. }
        | ExecOp::Tril { .. }
        | ExecOp::Triu { .. }
        | ExecOp::Gather(_) => Some(vec![0]),
        ExecOp::Concatenate { .. } => Some((0..input_len).collect()),
        _ => None,
    }
}

fn dtype_supports_conj(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::C32 | DType::C64)
}

pub(crate) fn populate_last_use(program: &mut ExecProgram) -> Result<()> {
    let mut output_slot = vec![false; program.n_slots];
    for &slot in &program.output_slots {
        if slot >= output_slot.len() {
            return Err(invalid_compiled_graph(format!(
                "last-use output slot {slot} is outside slot table of length {}",
                program.n_slots
            )));
        }
        output_slot[slot] = true;
    }

    let mut last_user: Vec<Option<usize>> = vec![None; program.n_slots];
    for (idx, instr) in program.instructions.iter().enumerate() {
        for &slot in &instr.input_slots {
            if slot >= last_user.len() {
                return Err(invalid_compiled_graph(format!(
                    "last-use input slot {slot} is outside slot table of length {}",
                    program.n_slots
                )));
            }
            last_user[slot] = Some(idx);
        }
    }

    for (idx, instr) in program.instructions.iter_mut().enumerate() {
        instr.last_use = instr
            .input_slots
            .iter()
            .map(|&slot| !output_slot[slot] && last_user[slot] == Some(idx))
            .collect();
    }
    Ok(())
}

// ============================================================================
// Pass 1: DotDimensionSorter
// ============================================================================
//
// Sort contracting dimensions of DotGeneral so that downstream execution sees
// a stable canonical ordering.

/// Sort contracting dimensions of all DotGeneral instructions in place.
pub(crate) fn dot_dimension_sorter(program: &mut ExecProgram) {
    for instr in &mut program.instructions {
        match &mut instr.op {
            ExecOp::DotGeneral(config) | ExecOp::DotGeneralWithConj { config, .. } => {
                sort_contracting_dims(config);
            }
            _ => {}
        }
    }
}

fn sort_contracting_dims(config: &mut DotGeneralConfig) {
    let lhs = &config.lhs_contracting_dims;
    let rhs = &config.rhs_contracting_dims;

    if lhs.is_empty() {
        return;
    }

    if consecutive_if_sorted(lhs) && !is_sorted(lhs) {
        let perm = argsort(lhs);
        config.lhs_contracting_dims = apply_perm(lhs, &perm).into_iter().collect();
        config.rhs_contracting_dims = apply_perm(rhs, &perm).into_iter().collect();
    } else if consecutive_if_sorted(rhs) && !is_sorted(rhs) {
        let perm = argsort(rhs);
        config.lhs_contracting_dims = apply_perm(lhs, &perm).into_iter().collect();
        config.rhs_contracting_dims = apply_perm(rhs, &perm).into_iter().collect();
    }
}

fn consecutive_if_sorted(dims: &[usize]) -> bool {
    let Some((&first, rest)) = dims.split_first() else {
        return true;
    };
    let (min_val, max_val) = rest
        .iter()
        .fold((first, first), |(min_val, max_val), &dim| {
            (min_val.min(dim), max_val.max(dim))
        });
    max_val - min_val == dims.len() - 1
}

fn is_sorted(dims: &[usize]) -> bool {
    dims.windows(2).all(|w| w[0] <= w[1])
}

fn argsort(dims: &[usize]) -> AxisVec {
    let mut indices: AxisVec = (0..dims.len()).collect();
    indices.sort_by_key(|&i| dims[i]);
    indices
}

fn apply_perm(source: &[usize], perm: &[usize]) -> Vec<usize> {
    perm.iter().map(|&p| source[p]).collect()
}

// ============================================================================
// Pass 2: AlgebraicLayoutSimplifier
// ============================================================================
//
// Remove layout operations that are algebraically equivalent to identity.
// This pass is intentionally small; more layout algebra belongs here as it is
// split out of the fixed compile pipeline.

/// Simplify algebraically redundant layout operations in place.
pub(crate) fn algebraic_layout_simplifier(
    program: &mut ExecProgram,
    input_shapes: &[Vec<DimExpr>],
) -> Result<()> {
    algebraic_layout_simplifier_one_pass(program, input_shapes)?;
    Ok(())
}

fn algebraic_layout_simplifier_one_pass(
    program: &mut ExecProgram,
    input_shapes: &[Vec<DimExpr>],
) -> Result<bool> {
    let producer_by_slot = producer_indices_by_slot(program);
    let slot_shapes = collect_slot_shapes(program, input_shapes)?;
    let use_counts = slot_use_counts(program)?;
    let mut canonical_slots: Vec<usize> = (0..program.n_slots).collect();
    let mut changed = false;

    for index in 0..program.instructions.len() {
        // INVARIANT: lowering emits inputs before outputs, so each alias already names its canonical source.
        for slot in &mut program.instructions[index].input_slots {
            if let Some(producer) = producer_by_slot.get(*slot).copied().flatten() {
                debug_assert!(
                    producer < index,
                    "algebraic_layout_simplifier requires SSA order: instruction {index} reads \
                     slot {} produced by instruction {producer}",
                    *slot
                );
            }
            *slot = canonical_slots[*slot];
        }
        if program.instructions[index].input_slots.len() != 1
            || program.instructions[index].output_slots.len() != 1
        {
            continue;
        }
        let output_slot = program.instructions[index].output_slots[0];
        if use_counts.get(output_slot).copied().unwrap_or(0) == 0 {
            continue;
        }

        match program.instructions[index].op.clone() {
            ExecOp::Transpose { perm } if is_identity_perm(&perm) => {
                canonical_slots[output_slot] = program.instructions[index].input_slots[0];
                changed = true;
            }
            ExecOp::Reshape { shape }
                if is_identity_reshape_shape(
                    &shape,
                    slot_shapes
                        .get(program.instructions[index].input_slots[0])
                        .and_then(Option::as_deref),
                ) =>
            {
                canonical_slots[output_slot] = program.instructions[index].input_slots[0];
                changed = true;
            }
            ExecOp::Transpose { perm } => {
                let input_slot = program.instructions[index].input_slots[0];
                let Some(producer_idx) = producer_by_slot.get(input_slot).copied().flatten() else {
                    continue;
                };
                if producer_idx == index || use_counts.get(input_slot).copied().unwrap_or(0) != 1 {
                    continue;
                }
                let Some(first_perm) =
                    single_output_transpose_perm(&program.instructions[producer_idx])
                else {
                    continue;
                };
                let Some(composed) = compose_transpose_perms(first_perm, &perm) else {
                    continue;
                };
                let source_slot = program.instructions[producer_idx].input_slots[0];
                if is_identity_perm(&composed) {
                    canonical_slots[output_slot] = source_slot;
                } else {
                    program.instructions[index].input_slots[0] = source_slot;
                    program.instructions[index].op = ExecOp::Transpose {
                        perm: composed.into_vec(),
                    };
                }
                changed = true;
            }
            _ => {}
        }
    }

    for slot in &mut program.output_slots {
        *slot = canonical_slots[*slot];
    }

    Ok(changed)
}

fn collect_slot_shapes(
    program: &ExecProgram,
    input_shapes: &[Vec<DimExpr>],
) -> Result<Vec<Option<Vec<DimExpr>>>> {
    if program.input_slots.len() != input_shapes.len() {
        return Err(invalid_compiled_graph(format!(
            "algebraic_layout_simplifier input shape count {} must match input slot count {}",
            input_shapes.len(),
            program.input_slots.len()
        )));
    }
    let mut slot_shapes = vec![None; program.n_slots];
    for (index, &slot) in program.input_slots.iter().enumerate() {
        let Some(shape) = slot_shapes.get_mut(slot) else {
            return Err(invalid_compiled_graph(format!(
                "input slot {} is outside slot table of length {}",
                slot, program.n_slots
            )));
        };
        *shape = Some(input_shapes[index].clone());
    }
    for instr in &program.instructions {
        for (&slot, shape) in instr.output_slots.iter().zip(instr.output_shapes.iter()) {
            let Some(slot_shape) = slot_shapes.get_mut(slot) else {
                return Err(invalid_compiled_graph(format!(
                    "output slot {} is outside slot table of length {}",
                    slot, program.n_slots
                )));
            };
            *slot_shape = Some(shape.clone());
        }
    }
    Ok(slot_shapes)
}

fn is_identity_perm(perm: &[usize]) -> bool {
    perm.iter()
        .enumerate()
        .all(|(axis, &mapped)| axis == mapped)
}

fn is_identity_reshape_shape(shape: &[DimExpr], input_shape: Option<&[DimExpr]>) -> bool {
    let Some(input_shape) = input_shape else {
        return false;
    };
    if shape.is_empty() || shape.len() != input_shape.len() {
        return false;
    }
    shape.iter().enumerate().all(|(axis, dim)| {
        matches!(
            dim,
            DimExpr::InputDim {
                input_idx: 0,
                axis: dim_axis
            } if *dim_axis == axis
        )
    })
}

fn single_output_transpose_perm(instr: &ExecInstruction) -> Option<&[usize]> {
    if instr.input_slots.len() != 1 || instr.output_slots.len() != 1 {
        return None;
    }
    match &instr.op {
        ExecOp::Transpose { perm } => Some(perm),
        _ => None,
    }
}

fn compose_transpose_perms(first: &[usize], second: &[usize]) -> Option<AxisVec> {
    if first.len() != second.len()
        || !is_valid_permutation(first, first.len())
        || !is_valid_permutation(second, second.len())
    {
        return None;
    }
    Some(second.iter().map(|&axis| first[axis]).collect())
}

// ============================================================================
// Pass 3: TransposeFolding
// ============================================================================
//
// Absorb Transpose instructions that feed directly into DotGeneral by
// adjusting the DotGeneral dimension numbers and bypassing the Transpose.

// ============================================================================
// Metadata view folding (#2226)
// ============================================================================
//
// A metadata-only operation (transpose, reshape, broadcast_in_dim, slice)
// moves no bytes, yet as a scheduled command it costs a full dispatch and, on
// an owned intermediate, a full copy. When its result has one consumer that
// reads the operand as a `TensorRead`, the transform becomes an input view on
// that consumer's command and the instruction disappears.

/// Input axes whose extents a symbolic `BroadcastInDim` of `program` reads from
/// a program input (#2884).
///
/// Returns one sorted axis list per program input. These are the dimensions
/// [`resolve_symbolic_broadcast_shapes`] bakes into the program, so a prepared
/// program that used it must be specialized on them.
pub(crate) fn symbolic_broadcast_input_axes(program: &ExecProgram) -> Vec<Vec<u32>> {
    let mut axes = vec![Vec::new(); program.input_slots.len()];
    for instruction in &program.instructions {
        let Some(shape) = symbolic_broadcast_shape(instruction) else {
            continue;
        };
        let mut references = Vec::new();
        for dim in shape {
            collect_input_dims(dim, &mut references);
        }
        // Resolvable only when every referenced slot is a program input.
        let resolvable = references.iter().all(|&(position, _)| {
            instruction
                .input_slots
                .get(position)
                .is_some_and(|slot| program.input_slots.contains(slot))
        });
        if !resolvable {
            continue;
        }
        for (position, axis) in references {
            let slot = instruction.input_slots[position];
            if let Some(input) = program.input_slots.iter().position(|&s| s == slot)
                && let Ok(axis) = u32::try_from(axis)
                && !axes[input].contains(&axis)
            {
                axes[input].push(axis);
            }
        }
    }
    for input in &mut axes {
        input.sort_unstable();
    }
    axes
}

fn symbolic_broadcast_shape(instruction: &ExecInstruction) -> Option<&[DimExpr]> {
    match &instruction.op {
        ExecOp::BroadcastInDim { shape, .. }
            if instruction.input_slots.len() > 1
                && instruction.output_slots.len() == 1
                && instruction.input_views.is_empty() =>
        {
            Some(shape)
        }
        _ => None,
    }
}

fn collect_input_dims(expr: &DimExpr, out: &mut Vec<(usize, usize)>) {
    match expr {
        DimExpr::Const(_) => {}
        DimExpr::InputDim { input_idx, axis } => out.push((*input_idx, *axis)),
        DimExpr::Add(a, b)
        | DimExpr::Sub(a, b)
        | DimExpr::Mul(a, b)
        | DimExpr::FloorDiv(a, b)
        | DimExpr::Min(a, b)
        | DimExpr::Max(a, b) => {
            collect_input_dims(a, out);
            collect_input_dims(b, out);
        }
    }
}

/// Resolve symbolic `BroadcastInDim` shapes against the prepare-time shapes of
/// the program inputs (#2884).
///
/// `Runtime::prepare` receives concrete input reads, so an `InputDim` that names
/// a program input has a known extent. The broadcast then carries a constant
/// shape and the shape-source slot is no longer a data input: it is dropped, so
/// the instruction has one input and folds into its consumer
/// ([`fold_metadata_views`]) or joins an elementwise region. A broadcast whose
/// shape reads an intermediate value, or cannot be evaluated, is left as it is.
///
/// The result is valid only for inputs of these shapes; see
/// [`symbolic_broadcast_input_axes`].
pub(crate) fn resolve_symbolic_broadcast_shapes(
    program: &mut ExecProgram,
    input_shapes: &[&[usize]],
) {
    if input_shapes.len() != program.input_slots.len() {
        return;
    }
    let input_slots = program.input_slots.clone();
    for instruction in &mut program.instructions {
        let Some(shape) = symbolic_broadcast_shape(instruction) else {
            continue;
        };
        // Shapes by instruction input position; an operand that is not a
        // program input has no known shape, so referencing it fails to evaluate.
        let operand_shapes: Vec<&[usize]> = instruction
            .input_slots
            .iter()
            .map(|slot| {
                input_slots
                    .iter()
                    .position(|input| input == slot)
                    .map_or(&[][..], |position| input_shapes[position])
            })
            .collect();
        let mut references = Vec::new();
        for dim in shape {
            collect_input_dims(dim, &mut references);
        }
        if references.iter().any(|&(position, _)| {
            !instruction
                .input_slots
                .get(position)
                .is_some_and(|slot| input_slots.contains(slot))
        }) {
            continue;
        }
        let Ok(resolved) = DimExpr::eval_all(shape, &operand_shapes) else {
            continue;
        };
        if let ExecOp::BroadcastInDim { shape, .. } = &mut instruction.op {
            *shape = resolved.into_iter().map(DimExpr::Const).collect();
        }
        instruction.input_slots.truncate(1);
        instruction.last_use.truncate(1);
    }
}

/// Fold metadata-only instructions into the consumer that reads their result.
///
/// An instruction is folded when it is a view (`InputView::from_op`), has one
/// input and one output, its dtype is not `DType::External`, its output is not
/// a program output, exactly one instruction uses the output at exactly one
/// input position, that consumer reads the input through a view
/// (`reads_input_view`), and `same_placement` holds for the pair: a view
/// derived on another engine would make the schedule transfer the source
/// instead of the (possibly smaller) result, so a value that crosses a
/// transfer boundary keeps materializing. A `Reshape` is folded only when its
/// source is the result of an instruction that is not itself a view (an owned,
/// compact engine result) and it carries no pending view, because a reshape of
/// a strided view has no view form in general.
///
/// One forward pass over the program suffices: a folded instruction's pending
/// views move to its consumer ahead of its own transform, and the consumer is
/// visited later in the same pass, so chains fold in turn. The pass is linear
/// in the instruction count plus the folded views.
pub(crate) fn fold_metadata_views(
    program: &mut ExecProgram,
    same_placement: impl Fn(&ExecInstruction, &ExecInstruction) -> bool,
) {
    let n_slots = program.n_slots;
    let mut use_count = vec![0usize; n_slots];
    let mut consumer = vec![None; n_slots];
    for (index, instruction) in program.instructions.iter().enumerate() {
        for (position, &slot) in instruction.input_slots.iter().enumerate() {
            let Some(count) = use_count.get_mut(slot) else {
                return;
            };
            *count += 1;
            consumer[slot] = Some((index, position));
        }
    }
    let mut is_output = vec![false; n_slots];
    for &slot in &program.output_slots {
        match is_output.get_mut(slot) {
            Some(output) => *output = true,
            None => return,
        }
    }
    let producer_by_slot = producer_indices_by_slot(program);
    let mut folded = Vec::new();

    for index in 0..program.instructions.len() {
        let instruction = &program.instructions[index];
        let Some(view) = crate::exec::InputView::from_op(&instruction.op) else {
            continue;
        };
        if instruction.input_slots.len() != 1 || instruction.output_slots.len() != 1 {
            continue;
        }
        // A caller-owned payload has no borrowed view (`InputView::apply`), so
        // it keeps the engine's materializing entry.
        if matches!(instruction.dtype, DType::External(_)) {
            continue;
        }
        let source = instruction.input_slots[0];
        let output = instruction.output_slots[0];
        if is_output[output] || use_count[output] != 1 {
            continue;
        }
        let Some((consumer_index, position)) = consumer[output] else {
            continue;
        };
        // SSA order: the consumer follows the producer.
        if consumer_index <= index {
            continue;
        }
        // A compact source is an engine result: the output of an instruction
        // that is not itself a view (a kept metadata command with a borrowed
        // input yields a strided `ExecSlot::Read`, and a program input may be
        // any view) and that carries no pending view of its own.
        if view.requires_compact_source() {
            let compact_producer =
                producer_by_slot
                    .get(source)
                    .copied()
                    .flatten()
                    .is_some_and(|producer| {
                        crate::exec::InputView::from_op(&program.instructions[producer].op)
                            .is_none()
                    });
            if !compact_producer || !instruction.input_views.is_empty() {
                continue;
            }
        }
        let consumer_instruction = &program.instructions[consumer_index];
        if !crate::exec::reads_input_view(&consumer_instruction.op, position)
            || !same_placement(instruction, consumer_instruction)
        {
            continue;
        }

        let pending = std::mem::take(&mut program.instructions[index].input_views);
        let consumer_instruction = &mut program.instructions[consumer_index];
        consumer_instruction.input_slots[position] = source;
        consumer_instruction
            .input_views
            .extend(pending.into_iter().map(|(_, pending)| (position, pending)));
        consumer_instruction.input_views.push((position, view));
        folded.push(index);
    }

    if !folded.is_empty() {
        let mut keep = vec![true; program.instructions.len()];
        for index in folded {
            keep[index] = false;
        }
        let mut keep = keep.into_iter();
        program.instructions.retain(|_| keep.next().unwrap_or(true));
    }
}

/// Fold Transpose instructions into DotGeneral dimension numbers.
pub(crate) fn transpose_folding(program: &mut ExecProgram) {
    loop {
        let producer_by_slot = producer_indices_by_slot(program);
        let changed = transpose_fold_one_pass(program, &producer_by_slot);
        if !changed {
            break;
        }
    }
}

fn transpose_fold_one_pass(program: &mut ExecProgram, producer_by_slot: &[Option<usize>]) -> bool {
    let mut changed = false;

    for index in 0..program.instructions.len() {
        if !matches!(
            program.instructions[index].op,
            ExecOp::DotGeneral(_) | ExecOp::DotGeneralWithConj { .. }
        ) {
            continue;
        }

        if try_fold_operand(program, producer_by_slot, index, 0) {
            changed = true;
        }
        if program.instructions[index].input_slots.len() > 1
            && try_fold_operand(program, producer_by_slot, index, 1)
        {
            changed = true;
        }
    }

    changed
}

fn try_fold_operand(
    program: &mut ExecProgram,
    producer_by_slot: &[Option<usize>],
    dot_idx: usize,
    operand_idx: usize,
) -> bool {
    let input_slot = program.instructions[dot_idx].input_slots[operand_idx];
    let Some(producer_idx) = producer_by_slot.get(input_slot).copied().flatten() else {
        return false;
    };

    let perm = match &program.instructions[producer_idx].op {
        ExecOp::Transpose { perm } => perm.clone(),
        _ => return false,
    };

    let (config, existing_conj) = match &program.instructions[dot_idx].op {
        ExecOp::DotGeneral(config) => (config.clone(), None),
        ExecOp::DotGeneralWithConj {
            config,
            lhs_conj,
            rhs_conj,
        } => (config.clone(), Some((*lhs_conj, *rhs_conj))),
        _ => return false,
    };

    if !is_transpose_foldable(&config, operand_idx, &perm) {
        return false;
    }

    let new_config = fold_transpose_into_dot(&config, operand_idx, &perm);
    let original_input = program.instructions[producer_idx].input_slots[0];
    program.instructions[dot_idx].op = match existing_conj {
        Some((lhs_conj, rhs_conj)) => ExecOp::DotGeneralWithConj {
            config: new_config,
            lhs_conj,
            rhs_conj,
        },
        None => ExecOp::DotGeneral(new_config),
    };
    program.instructions[dot_idx].input_slots[operand_idx] = original_input;
    true
}

fn producer_indices_by_slot(program: &ExecProgram) -> Vec<Option<usize>> {
    let mut producer_by_slot = vec![None; program.n_slots];
    for (idx, instr) in program.instructions.iter().enumerate() {
        for &slot in &instr.output_slots {
            if slot >= producer_by_slot.len() {
                producer_by_slot.resize(slot + 1, None);
            }
            producer_by_slot[slot] = Some(idx);
        }
    }
    producer_by_slot
}

fn is_transpose_foldable(config: &DotGeneralConfig, operand_idx: usize, perm: &[usize]) -> bool {
    let (contracting_dims, batch_dims) = if operand_idx == 0 {
        (
            config.lhs_contracting_dims.as_slice(),
            config.lhs_batch_dims.as_slice(),
        )
    } else {
        (
            config.rhs_contracting_dims.as_slice(),
            config.rhs_batch_dims.as_slice(),
        )
    };
    let rank = perm.len();

    if !is_valid_permutation(perm, rank) {
        return false;
    }

    let Some(free_dims) = free_axes(rank, contracting_dims, batch_dims) else {
        return false;
    };

    is_role_group_order_preserved(&free_dims, perm)
        && is_role_group_order_preserved(contracting_dims, perm)
        && is_role_group_order_preserved(batch_dims, perm)
}

fn free_axes(rank: usize, contracting_dims: &[usize], batch_dims: &[usize]) -> Option<AxisVec> {
    let mut used = vec![false; rank];
    for &axis in contracting_dims.iter().chain(batch_dims.iter()) {
        if axis >= rank || used[axis] {
            return None;
        }
        used[axis] = true;
    }

    Some((0..rank).filter(|&axis| !used[axis]).collect())
}

fn is_valid_permutation(perm: &[usize], rank: usize) -> bool {
    let mut seen = vec![false; rank];
    for &axis in perm {
        if axis >= rank || seen[axis] {
            return false;
        }
        seen[axis] = true;
    }
    true
}

fn map_axes(axes: &[usize], perm: &[usize]) -> Option<AxisVec> {
    axes.iter().map(|&axis| perm.get(axis).copied()).collect()
}

fn is_role_group_order_preserved(axes: &[usize], perm: &[usize]) -> bool {
    let Some(mapped_axes) = map_axes(axes, perm) else {
        return false;
    };
    is_strictly_increasing(&mapped_axes)
}

fn is_strictly_increasing(values: &[usize]) -> bool {
    values.windows(2).all(|pair| pair[0] < pair[1])
}

fn fold_transpose_into_dot(
    config: &DotGeneralConfig,
    operand_idx: usize,
    perm: &[usize],
) -> DotGeneralConfig {
    let mut new_config = config.clone();
    if operand_idx == 0 {
        new_config.lhs_contracting_dims = config
            .lhs_contracting_dims
            .iter()
            .map(|&dim| perm[dim])
            .collect();
        new_config.lhs_batch_dims = config.lhs_batch_dims.iter().map(|&dim| perm[dim]).collect();
    } else {
        new_config.rhs_contracting_dims = config
            .rhs_contracting_dims
            .iter()
            .map(|&dim| perm[dim])
            .collect();
        new_config.rhs_batch_dims = config.rhs_batch_dims.iter().map(|&dim| perm[dim]).collect();
    }
    new_config
}

mod dot_decomposer;

pub(crate) use dot_decomposer::{dot_decomposer, rewrite_degenerate_dots};

// ============================================================================
// Pass 4: DotConjFolding
// ============================================================================
//
// After layout canonicalization, fold `Conj` producers on DotGeneral operands
// into backend-visible conjugation flags. This also handles layout-only chains
// such as `Reshape(Transpose(Conj(x)))` by rewiring the layout chain to consume
// `x` and marking the DotGeneral operand as conjugated.

/// Fold `Conj` inputs into `DotGeneralWithConj`.
pub(crate) fn dot_conj_folding(program: &mut ExecProgram) -> Result<()> {
    let producer_by_slot = producer_index_by_slot(program)?;
    let use_counts = slot_use_counts(program)?;
    let mut layout_rewrites: Vec<(usize, usize)> = Vec::new();
    let mut shape_input_rewrites: Vec<(usize, usize)> = Vec::new();
    let mut dot_updates: Vec<DotConjUpdate> = Vec::new();

    for (dot_idx, instr) in program.instructions.iter().enumerate() {
        if instr.input_slots.len() < 2 {
            continue;
        }

        let (config, mut lhs_conj, mut rhs_conj) = match instr.op.clone() {
            ExecOp::DotGeneral(config) => (config, false, false),
            ExecOp::DotGeneralWithConj {
                config,
                lhs_conj,
                rhs_conj,
            } => (config, lhs_conj, rhs_conj),
            _ => continue,
        };

        let mut input_replacements = [None, None];
        if let Some(fold) = find_dot_operand_conj_fold(
            program,
            instr.input_slots[0],
            &producer_by_slot,
            &use_counts,
        ) {
            lhs_conj = !lhs_conj;
            input_replacements[0] = fold.dot_input_replacement;
            if let Some(rewrite) = fold.layout_input_rewrite {
                layout_rewrites.push(rewrite);
            }
            shape_input_rewrites.push(fold.shape_input_rewrite);
        }
        if let Some(fold) = find_dot_operand_conj_fold(
            program,
            instr.input_slots[1],
            &producer_by_slot,
            &use_counts,
        ) {
            rhs_conj = !rhs_conj;
            input_replacements[1] = fold.dot_input_replacement;
            if let Some(rewrite) = fold.layout_input_rewrite {
                layout_rewrites.push(rewrite);
            }
            shape_input_rewrites.push(fold.shape_input_rewrite);
        }

        dot_updates.push(DotConjUpdate {
            dot_idx,
            config,
            lhs_conj,
            rhs_conj,
            input_replacements,
        });
    }

    for (layout_idx, new_input_slot) in layout_rewrites {
        program.instructions[layout_idx].input_slots[0] = new_input_slot;
    }
    for instr in &mut program.instructions {
        if !matches!(instr.op, ExecOp::Reshape { .. }) || instr.input_slots.len() <= 1 {
            continue;
        }
        for slot in &mut instr.input_slots[1..] {
            for &(from, to) in &shape_input_rewrites {
                if *slot == from {
                    *slot = to;
                }
            }
        }
    }

    for update in dot_updates {
        let instr = &mut program.instructions[update.dot_idx];
        for (operand_idx, replacement) in update.input_replacements.into_iter().enumerate() {
            if let Some(slot) = replacement {
                instr.input_slots[operand_idx] = slot;
            }
        }
        instr.op = if update.lhs_conj || update.rhs_conj {
            ExecOp::DotGeneralWithConj {
                config: update.config,
                lhs_conj: update.lhs_conj,
                rhs_conj: update.rhs_conj,
            }
        } else {
            ExecOp::DotGeneral(update.config)
        };
    }
    Ok(())
}

struct DotConjUpdate {
    dot_idx: usize,
    config: DotGeneralConfig,
    lhs_conj: bool,
    rhs_conj: bool,
    input_replacements: [Option<usize>; 2],
}

struct DotOperandConjFold {
    dot_input_replacement: Option<usize>,
    layout_input_rewrite: Option<(usize, usize)>,
    shape_input_rewrite: (usize, usize),
}

fn producer_index_by_slot(program: &ExecProgram) -> Result<Vec<Option<usize>>> {
    let mut producer_by_slot = vec![None; program.n_slots];
    for (idx, instr) in program.instructions.iter().enumerate() {
        for &slot in &instr.output_slots {
            let Some(producer) = producer_by_slot.get_mut(slot) else {
                return Err(invalid_compiled_graph(format!(
                    "producer output slot {slot} is outside slot table of length {}",
                    program.n_slots
                )));
            };
            if let Some(previous_idx) = *producer {
                return Err(invalid_compiled_graph(format!(
                    "producer output slot {slot} has duplicate producers at instructions \
                     {previous_idx} and {idx}"
                )));
            }
            *producer = Some(idx);
        }
    }
    Ok(producer_by_slot)
}

fn slot_use_counts(program: &ExecProgram) -> Result<Vec<usize>> {
    let mut counts = vec![0usize; program.n_slots];
    for instr in &program.instructions {
        for &slot in &instr.input_slots {
            if slot >= counts.len() {
                return Err(invalid_compiled_graph(format!(
                    "use-count input slot {slot} is outside slot table of length {}",
                    program.n_slots
                )));
            }
            counts[slot] += 1;
        }
    }
    for &slot in &program.output_slots {
        if slot >= counts.len() {
            return Err(invalid_compiled_graph(format!(
                "use-count output slot {slot} is outside slot table of length {}",
                program.n_slots
            )));
        }
        counts[slot] += 1;
    }
    Ok(counts)
}

fn find_dot_operand_conj_fold(
    program: &ExecProgram,
    mut slot: usize,
    producer_by_slot: &[Option<usize>],
    use_counts: &[usize],
) -> Option<DotOperandConjFold> {
    let mut layout_chain = Vec::new();
    let mut seen = std::collections::HashSet::new();
    while seen.insert(slot) {
        let producer_idx = producer_by_slot.get(slot).copied().flatten()?;
        let producer = &program.instructions[producer_idx];

        if matches!(producer.op, ExecOp::Conj) && producer.input_slots.len() == 1 {
            let source_slot = producer.input_slots[0];
            return Some(if let Some(&layout_idx) = layout_chain.last() {
                DotOperandConjFold {
                    dot_input_replacement: None,
                    layout_input_rewrite: Some((layout_idx, source_slot)),
                    shape_input_rewrite: (slot, source_slot),
                }
            } else {
                DotOperandConjFold {
                    dot_input_replacement: Some(source_slot),
                    layout_input_rewrite: None,
                    shape_input_rewrite: (slot, source_slot),
                }
            });
        }

        if !is_conj_transparent_layout_op(&producer.op)
            || producer.input_slots.len() != 1
            || producer.output_slots.len() != 1
            || use_counts.get(slot).copied().unwrap_or(0) != 1
        {
            return None;
        }
        layout_chain.push(producer_idx);
        slot = producer.input_slots[0];
    }
    None
}

fn is_conj_transparent_layout_op(op: &ExecOp) -> bool {
    // These ops are transparent only for elementwise Conj movement; the Dot input
    // remains the layout op output, so rank-changing reshapes are not bypassed.
    matches!(
        op,
        ExecOp::Transpose { .. }
            | ExecOp::Reshape { .. }
            | ExecOp::BroadcastInDim { .. }
            | ExecOp::Slice(_)
            | ExecOp::DynamicSlice { .. }
            | ExecOp::Pad(_)
            | ExecOp::Reverse { .. }
            | ExecOp::ExtractDiag { .. }
            | ExecOp::EmbedDiag { .. }
            | ExecOp::Tril { .. }
            | ExecOp::Triu { .. }
            | ExecOp::Gather(_)
    )
}

// ============================================================================
// Pass 5: DeadCodeElimination
// ============================================================================
//
// Remove instructions whose outputs are never consumed by a program output
// or by a later instruction. `transpose_folding` + `dot_decomposer` can leave
// dead `Transpose` instructions (the folded-out producer is bypassed but
// remains in the program), and DCE reclaims that wasted runtime work.

/// Drop instructions with no downstream consumer.
///
/// An observable-effect instruction stays even when none of its outputs is
/// consumed: the effect is why it is in the program.
pub(crate) fn eliminate_dead_code(program: &mut ExecProgram) {
    let mut live_slots = vec![false; program.n_slots];
    for &slot in &program.output_slots {
        if slot >= live_slots.len() {
            live_slots.resize(slot + 1, false);
        }
        live_slots[slot] = true;
    }
    let mut keep = vec![false; program.instructions.len()];
    for idx in (0..program.instructions.len()).rev() {
        let instr = &program.instructions[idx];
        let has_live_output = instr.effectful
            || instr
                .output_slots
                .iter()
                .any(|&slot| live_slots.get(slot).copied().unwrap_or(false));
        if has_live_output {
            keep[idx] = true;
            for &slot in &instr.input_slots {
                if slot >= live_slots.len() {
                    live_slots.resize(slot + 1, false);
                }
                live_slots[slot] = true;
            }
        }
    }
    let instructions = std::mem::take(&mut program.instructions);
    program.instructions = instructions
        .into_iter()
        .enumerate()
        .filter_map(|(i, instr)| keep[i].then_some(instr))
        .collect();
}

#[cfg(test)]
mod tests;

/// Move every `Constant` (a rank-0 scalar with no inputs) to the front of the
/// program, keeping the relative order of everything else (#2884).
///
/// A constant is a host instruction, so left between two elementwise
/// instructions it ends the fused region there. Hoisted, it runs first and the
/// region reads its slot as an ordinary external input, so one region covers the
/// whole elementwise chain. A constant has no inputs, so moving it earlier
/// changes no value, and its scalar slot is live a little longer.
fn hoist_constants(program: &mut ExecProgram) {
    let is_constant = |inst: &ExecInstruction| matches!(inst.op, ExecOp::Constant { .. });
    if program.instructions.iter().all(|inst| !is_constant(inst)) {
        return;
    }
    let (mut hoisted, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut program.instructions)
        .into_iter()
        .partition(|inst| is_constant(inst));
    hoisted.extend(rest);
    program.instructions = hoisted;
}
