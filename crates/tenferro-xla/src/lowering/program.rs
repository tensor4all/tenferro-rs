use std::collections::HashMap;
use std::sync::Arc;

use computegraph::compile::compile;
use computegraph::graph::GraphBuilder;
use computegraph::materialize::materialize_merge;
use computegraph::resolve::resolve;
use computegraph::types::{ValueKey, ValueRef};
use tenferro_ops::dim_expr::DimExpr;
use tenferro_ops::ext_op::ExtensionStandardLowering;
use tenferro_ops::input_key::TensorInputKey;
use tenferro_ops::shape_extent::ShapeExtent;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_ops::sym_dim::SymDim;
use tenferro_runtime::program::{
    CoreSemanticOp, ProgramInputSpec, ProgramValue, SemanticOpRef, SemanticOperationView,
    SemanticProgram, SemanticProgramBuilder,
};
use tenferro_tensor::{DType, DotGeneralConfig};

use crate::{Error, Result, StableHloModule};

use super::emit::{format_usize_list, Emitter};
use super::types::{format_tensor_type, validate_dtype, TensorType};

#[derive(Clone, Debug)]
struct Value {
    name: String,
    ty: TensorType,
}

pub(crate) fn lower_semantic_program(program: &SemanticProgram) -> Result<StableHloModule> {
    let mut inputs = Vec::with_capacity(program.inputs().len());
    let mut args = Vec::with_capacity(program.inputs().len());
    for (index, &input) in program.inputs().iter().enumerate() {
        let ty = semantic_value_type(program, input, "Input", 0, "program input")?;
        let value = Value {
            name: format!("%arg{index}"),
            ty: ty.clone(),
        };
        args.push(format!("%arg{index}: {}", format_tensor_type(&ty)));
        inputs.push(value);
    }

    let mut emitter = Emitter::default();
    let outputs = lower_semantic_operations(program, &inputs, &mut emitter)?;

    let return_types = outputs
        .iter()
        .map(|value| format_tensor_type(&value.ty))
        .collect::<Vec<_>>();
    let signature_return = match return_types.as_slice() {
        [] => "()".to_string(),
        [single] => single.clone(),
        many => format!("({})", many.join(", ")),
    };

    let mut text = String::new();
    text.push_str("module {\n");
    text.push_str(&format!(
        "  func.func @main({}) -> {} {{\n",
        args.join(", "),
        signature_return
    ));
    for line in emitter.finish() {
        text.push_str("    ");
        text.push_str(&line);
        text.push('\n');
    }
    match outputs.as_slice() {
        [] => text.push_str("    return\n"),
        [single] => text.push_str(&format!(
            "    return {} : {}\n",
            single.name,
            format_tensor_type(&single.ty)
        )),
        many => {
            let names = many
                .iter()
                .map(|value| value.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            text.push_str(&format!(
                "    return {names} : {}\n",
                return_types.join(", ")
            ));
        }
    }
    text.push_str("  }\n");
    text.push_str("}\n");
    Ok(StableHloModule::new(text))
}

fn lower_semantic_operations(
    program: &SemanticProgram,
    inputs: &[Value],
    emitter: &mut Emitter,
) -> Result<Vec<Value>> {
    if program.inputs().len() != inputs.len() {
        return Err(Error::InvalidProgram {
            message: format!(
                "semantic input count {} does not match supplied value count {}",
                program.inputs().len(),
                inputs.len()
            ),
        });
    }
    let mut values = HashMap::with_capacity(program.inputs().len());
    for (&input, value) in program.inputs().iter().zip(inputs) {
        if values.insert(input, value.clone()).is_some() {
            return Err(Error::InvalidProgram {
                message: "semantic input appears more than once".to_string(),
            });
        }
    }
    for operation in program.operations() {
        lower_semantic_operation(program, operation, &mut values, emitter)?;
    }
    program
        .outputs()
        .iter()
        .map(|output| {
            values
                .get(output)
                .cloned()
                .ok_or_else(|| Error::InvalidProgram {
                    message: "semantic program output is unavailable".to_string(),
                })
        })
        .collect()
}

fn lower_semantic_operation(
    program: &SemanticProgram,
    operation: SemanticOperationView<'_>,
    values: &mut HashMap<ProgramValue, Value>,
    emitter: &mut Emitter,
) -> Result<()> {
    let input_values = operation
        .inputs()
        .iter()
        .map(|input| {
            values
                .get(input)
                .cloned()
                .ok_or_else(|| Error::InvalidProgram {
                    message: "semantic operation input is unavailable".to_string(),
                })
        })
        .collect::<Result<Vec<_>>>()?;
    // The standard-op expansion below sees only the operands, so it would drop
    // a sub-program silently.
    if operation.subprogram_count() > 0 {
        return Err(Error::UnsupportedOp {
            op: "Extension",
            reason: "sub-programs are not supported",
        });
    }
    if let SemanticOpRef::Extension(extension) = operation.op() {
        let outputs =
            lower_extension_operation(program, extension, operation, &input_values, emitter)?;
        for (&output, value) in operation.outputs().iter().zip(outputs) {
            if values.insert(output, value).is_some() {
                return Err(Error::InvalidProgram {
                    message: "semantic value has more than one producer".to_string(),
                });
            }
        }
        return Ok(());
    }

    if let SemanticOpRef::Core(
        op @ (CoreSemanticOp::NormRow { .. }
        | CoreSemanticOp::NormRowVjpInput { .. }
        | CoreSemanticOp::NormRowVjpParams { .. }),
    ) = operation.op()
    {
        let lowered = lower_norm_row(op, &input_values, emitter)?;
        let op_name = semantic_op_name(operation.op());
        for (index, (&output, value)) in operation.outputs().iter().zip(lowered).enumerate() {
            let declared =
                semantic_value_type(program, output, op_name, index, "instruction output")?;
            if declared != value.ty {
                return Err(Error::InvalidProgram {
                    message: format!("{op_name} output {index} does not match its declared type"),
                });
            }
            if values.insert(output, value).is_some() {
                return Err(Error::InvalidProgram {
                    message: "semantic value has more than one producer".to_string(),
                });
            }
        }
        return Ok(());
    }

    if operation.outputs().len() != 1 {
        return Err(Error::UnsupportedOp {
            op: semantic_op_name(operation.op()),
            reason: "multiple outputs are not part of the initial XLA subset",
        });
    }

    let output = operation.outputs()[0];
    let op_name = semantic_op_name(operation.op());
    let output_ty = semantic_value_type(program, output, op_name, 0, "instruction output")?;
    let value = match operation.op() {
        SemanticOpRef::Core(CoreSemanticOp::Constant { dtype, bytes }) => {
            lower_constant(*dtype, bytes, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Add) => {
            lower_same_type_binary("stablehlo.add", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Sub) => {
            lower_same_type_binary("stablehlo.subtract", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Mul) => {
            lower_same_type_binary("stablehlo.multiply", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Maximum) => {
            lower_same_type_binary("stablehlo.maximum", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Neg) => {
            lower_unary("stablehlo.negate", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Div) => {
            lower_same_type_binary("stablehlo.divide", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Abs) => {
            lower_unary("stablehlo.abs", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Exp) => {
            lower_unary("stablehlo.exponential", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Log) => {
            lower_unary("stablehlo.log", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Sin) => {
            lower_unary("stablehlo.sine", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Cos) => {
            lower_unary("stablehlo.cosine", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Tanh) => {
            lower_unary("stablehlo.tanh", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Sqrt) => {
            lower_unary("stablehlo.sqrt", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Rsqrt) => {
            lower_unary("stablehlo.rsqrt", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Pow) => {
            lower_same_type_binary("stablehlo.power", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Expm1) => lower_unary(
            "stablehlo.exponential_minus_one",
            &input_values,
            &output_ty,
            emitter,
        )?,
        SemanticOpRef::Core(CoreSemanticOp::Log1p) => {
            lower_unary("stablehlo.log_plus_one", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Erf) => {
            // StableHLO has no erf; it lives in the CHLO dialect, which this
            // StableHLO-only emitter does not produce.
            return Err(Error::UnsupportedOp {
                op: op_name,
                reason:
                    "erf is a CHLO operation (chlo.erf); the StableHLO lowering does not emit CHLO",
            });
        }
        SemanticOpRef::Core(CoreSemanticOp::Erfc) => {
            // StableHLO has no erfc; it lives in the CHLO dialect, which this
            // StableHLO-only emitter does not produce.
            return Err(Error::UnsupportedOp {
                op: op_name,
                reason:
                    "erfc is a CHLO operation (chlo.erfc); the StableHLO lowering does not emit CHLO",
            });
        }
        SemanticOpRef::Core(CoreSemanticOp::Xlogy) => {
            return Err(Error::UnsupportedOp {
                op: op_name,
                reason:
                    "xlogy is outside the initial StableHLO lowering subset (requires compare/select lowering)",
            });
        }
        SemanticOpRef::Core(CoreSemanticOp::Sigmoid) => {
            lower_unary("stablehlo.logistic", &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Silu) => {
            let gate = lower_unary("stablehlo.logistic", &input_values, &output_ty, emitter)?;
            lower_same_type_binary(
                "stablehlo.multiply",
                &[input_values[0].clone(), gate],
                &output_ty,
                emitter,
            )?
        }
        SemanticOpRef::Core(CoreSemanticOp::GeluTanh) => {
            lower_gelu_tanh(&input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Softplus) => {
            return Err(Error::UnsupportedOp {
                op: op_name,
                reason: "softplus is outside the initial StableHLO lowering subset",
            });
        }
        SemanticOpRef::Core(CoreSemanticOp::Gelu) => {
            return Err(Error::UnsupportedOp {
                op: op_name,
                reason:
                    "gelu needs erf, a CHLO operation (chlo.erf); the StableHLO lowering does not emit CHLO",
            });
        }
        SemanticOpRef::Core(CoreSemanticOp::Convert { to, .. }) => {
            lower_convert(*to, &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Reshape { .. }) => {
            lower_reshape(&input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::BroadcastInDim { dims, .. }) => {
            lower_broadcast_in_dim(dims, &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Transpose { perm }) => {
            lower_transpose(perm, &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::ReduceSum { axes }) => {
            lower_reduce_sum(axes, &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::ReduceSumSquares { axes }) => {
            lower_reduce_sum_squares(axes, &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::ReduceMax { axes }) => {
            require_nonempty_reduced_axes("reduce_max", axes, &input_values)?;
            lower_reduce_max(axes, &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Core(CoreSemanticOp::Softmax {
            axis,
            log,
            masked: false,
        }) => lower_softmax(*axis, *log, &input_values, &output_ty, emitter)?,
        SemanticOpRef::Core(CoreSemanticOp::SoftmaxVjp {
            axis,
            log,
            masked: false,
        }) => lower_softmax_vjp(*axis, *log, &input_values, &output_ty, emitter)?,
        SemanticOpRef::Core(CoreSemanticOp::DotGeneral { config }) => {
            lower_dot_general(config, &input_values, &output_ty, emitter)?
        }
        SemanticOpRef::Extension(_) => {
            return Err(Error::InvalidProgram {
                message: "extension semantic operation reached builtin lowering arm".to_string(),
            });
        }
        SemanticOpRef::Core(_) => {
            return Err(Error::UnsupportedOp {
                op: op_name,
                reason: "operation is outside the initial StableHLO lowering subset",
            });
        }
        _ => {
            return Err(Error::UnsupportedOp {
                op: op_name,
                reason: "operation is outside the initial StableHLO lowering subset",
            });
        }
    };

    if values.insert(output, value).is_some() {
        return Err(Error::InvalidProgram {
            message: "semantic value has more than one producer".to_string(),
        });
    }
    Ok(())
}

fn lower_extension_operation(
    program: &SemanticProgram,
    op: &dyn tenferro_ops::ext_op::ExtensionOp,
    operation: SemanticOperationView<'_>,
    input_values: &[Value],
    emitter: &mut Emitter,
) -> Result<Vec<Value>> {
    let input_dtypes = input_values
        .iter()
        .map(|value| value.ty.dtype)
        .collect::<Vec<_>>();
    let input_sym_shapes = input_values
        .iter()
        .map(|value| {
            value
                .ty
                .shape
                .iter()
                .copied()
                .map(SymDim::from)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let input_sym_shape_refs = input_sym_shapes
        .iter()
        .map(Vec::as_slice)
        .collect::<Vec<_>>();

    let mut builder = GraphBuilder::<StdTensorOp>::new();
    let input_refs = (0..input_values.len())
        .map(|input_idx| {
            let local = builder.add_input(TensorInputKey::User {
                id: input_idx as u64,
            });
            ValueRef::Local(local)
        })
        .collect::<Vec<_>>();

    let output_refs = match op
        .lower_to_standard_ops(
            &mut builder,
            &input_refs,
            &input_dtypes,
            &input_sym_shape_refs,
        )
        .map_err(|source| Error::ExtensionLowering { source })?
    {
        ExtensionStandardLowering::Lowered(outputs) => outputs,
        ExtensionStandardLowering::Unsupported => {
            return Err(Error::UnsupportedOp {
                op: op.family_id(),
                reason: "extension does not provide a standard-op lowering for exact static shapes",
            });
        }
    };

    if output_refs.len() != operation.outputs().len() {
        return Err(Error::InvalidProgram {
            message: format!(
                "extension family {:?} standard-op lowering returned {} outputs for {} semantic values",
                op.family_id(),
                output_refs.len(),
                operation.outputs().len()
            ),
        });
    }

    let mut output_locals = Vec::with_capacity(output_refs.len());
    for output in output_refs {
        let ValueRef::Local(local) = output else {
            return Err(Error::InvalidProgram {
                message: format!(
                    "extension family {:?} standard-op lowering returned an external output",
                    op.family_id()
                ),
            });
        };
        output_locals.push(local);
    }
    builder.set_outputs(output_locals.clone());
    let graph = Arc::new(builder.build());
    let output_keys = output_locals
        .iter()
        .map(|&local| graph.values()[local].key.clone())
        .collect::<Vec<_>>();
    let view = resolve(vec![graph]);
    let graph = materialize_merge(&view, &output_keys);
    let compiled = compile(&graph);

    let mut sub_input_indices = Vec::with_capacity(graph.inputs.len());
    let mut sub_input_dtypes = Vec::with_capacity(graph.inputs.len());
    let mut sub_input_shapes = Vec::with_capacity(graph.inputs.len());
    for key in &graph.inputs {
        let ValueKey::Input(TensorInputKey::User { id }) = key else {
            return Err(Error::InvalidProgram {
                message: format!(
                    "extension family {:?} standard-op lowering produced unexpected input key: {key:?}",
                    op.family_id()
                ),
            });
        };
        let input_idx = usize::try_from(*id).map_err(|_| Error::InvalidProgram {
            message: format!(
                "extension family {:?} standard-op lowering referenced oversized input id {id}",
                op.family_id()
            ),
        })?;
        let Some(input_value) = input_values.get(input_idx) else {
            return Err(Error::InvalidProgram {
                message: format!(
                    "extension family {:?} standard-op lowering referenced missing input {input_idx}",
                    op.family_id()
                ),
            });
        };
        sub_input_indices.push(input_idx);
        sub_input_dtypes.push(input_value.ty.dtype);
        sub_input_shapes.push(DimExpr::from_concrete(&input_value.ty.shape));
    }

    let sub_semantic =
        build_standard_semantic_subprogram(&compiled, &sub_input_dtypes, &sub_input_shapes)?;
    let sub_inputs = sub_input_indices
        .iter()
        .map(|&input_idx| input_values[input_idx].clone())
        .collect::<Vec<_>>();
    let sub_outputs = lower_semantic_operations(&sub_semantic, &sub_inputs, emitter)?;
    if sub_outputs.len() != operation.outputs().len() {
        return Err(Error::InvalidProgram {
            message: format!(
                "extension family {:?} standard-op lowering produced {} semantic outputs for {} outputs",
                op.family_id(),
                sub_outputs.len(),
                operation.outputs().len()
            ),
        });
    }

    for (output_idx, (&output, value)) in operation.outputs().iter().zip(&sub_outputs).enumerate() {
        let expected = semantic_value_type(
            program,
            output,
            op.family_id(),
            output_idx,
            "extension output",
        )?;
        if value.ty != expected {
            return Err(Error::InvalidProgram {
                message: format!(
                    "extension family {:?} standard-op lowering output {output_idx} type {:?} does not match expected {:?}",
                    op.family_id(),
                    value.ty,
                    expected
                ),
            });
        }
    }
    Ok(sub_outputs)
}

fn build_standard_semantic_subprogram(
    compiled: &computegraph::compile::CompiledProgram<StdTensorOp>,
    input_dtypes: &[DType],
    input_shapes: &[Vec<DimExpr>],
) -> Result<Arc<SemanticProgram>> {
    if compiled.input_slots.len() != input_dtypes.len()
        || compiled.input_slots.len() != input_shapes.len()
    {
        return Err(Error::InvalidProgram {
            message: "extension standard-op input metadata count mismatch".to_string(),
        });
    }
    let mut builder = SemanticProgramBuilder::new();
    let mut values = vec![None; compiled.n_slots];
    for (index, &slot) in compiled.input_slots.iter().enumerate() {
        let value = builder
            .input(ProgramInputSpec::new(
                input_dtypes[index],
                input_shapes[index].clone(),
            ))
            .map_err(semantic_build_error)?;
        let Some(entry) = values.get_mut(slot) else {
            return Err(Error::InvalidProgram {
                message: "extension standard-op input slot is out of bounds".to_string(),
            });
        };
        *entry = Some(value);
    }
    for instruction in &compiled.instructions {
        let inputs = instruction
            .inputs
            .iter()
            .map(|&slot| {
                values
                    .get(slot)
                    .and_then(|value| *value)
                    .ok_or_else(|| Error::InvalidProgram {
                        message: "extension standard-op input is unavailable".to_string(),
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let core = CoreSemanticOp::try_from(&instruction.operation).map_err(|source| {
            Error::InvalidProgram {
                message: format!(
                    "extension standard-op lowering returned a nested extension: {source}"
                ),
            }
        })?;
        let outputs = builder
            .add_op(core, &inputs)
            .map_err(semantic_build_error)?;
        if outputs.len() != instruction.outputs.len() {
            return Err(Error::InvalidProgram {
                message: "extension standard-op output count mismatch".to_string(),
            });
        }
        for (&slot, &output) in instruction.outputs.iter().zip(outputs.iter()) {
            let Some(entry) = values.get_mut(slot) else {
                return Err(Error::InvalidProgram {
                    message: "extension standard-op output slot is out of bounds".to_string(),
                });
            };
            if entry.replace(output).is_some() {
                return Err(Error::InvalidProgram {
                    message: "extension standard-op slot has multiple producers".to_string(),
                });
            }
        }
    }
    let outputs = compiled
        .output_slots
        .iter()
        .map(|&slot| {
            values
                .get(slot)
                .and_then(|value| *value)
                .ok_or_else(|| Error::InvalidProgram {
                    message: "extension standard-op output is unavailable".to_string(),
                })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(builder
        .finish(&outputs)
        .map_err(|source| Error::InvalidProgram {
            message: format!("extension semantic subprogram freeze failed: {source}"),
        })?
        .program)
}

fn semantic_build_error(source: tenferro_runtime::program::ProgramBuildError) -> Error {
    Error::InvalidProgram {
        message: format!("extension semantic subprogram build failed: {source}"),
    }
}

fn semantic_value_type(
    program: &SemanticProgram,
    value: ProgramValue,
    op: &'static str,
    output_index: usize,
    context: &'static str,
) -> Result<TensorType> {
    let metadata = program
        .value_metadata(value)
        .map_err(|source| Error::InvalidProgram {
            message: format!("semantic value metadata is unavailable: {source}"),
        })?;
    validate_dtype(metadata.dtype(), context)?;
    let shape = metadata
        .shape()
        .iter()
        .enumerate()
        .map(|(axis, extent)| match extent {
            ShapeExtent::Exact(DimExpr::Const(value)) => Ok(*value),
            ShapeExtent::Exact(_) => Err(Error::NonStaticShape {
                op,
                output_index,
                axis,
                kind: "symbolic",
            }),
            ShapeExtent::UpperBound(_) => Err(Error::NonStaticShape {
                op,
                output_index,
                axis,
                kind: "an upper bound",
            }),
            ShapeExtent::Unknown => Err(Error::NonStaticShape {
                op,
                output_index,
                axis,
                kind: "unknown",
            }),
        })
        .collect::<Result<Vec<_>>>()?;
    TensorType::new(shape, metadata.dtype(), context)
}

fn semantic_op_name(op: SemanticOpRef<'_>) -> &'static str {
    match op {
        SemanticOpRef::Extension(extension) => extension.family_id(),
        SemanticOpRef::Core(core) => match core {
            CoreSemanticOp::Add => "Add",
            CoreSemanticOp::Sub => "Sub",
            CoreSemanticOp::Mul => "Multiply",
            CoreSemanticOp::Neg => "Negate",
            CoreSemanticOp::Conj => "Conj",
            CoreSemanticOp::DotGeneral { .. } => "DotGeneral",
            CoreSemanticOp::Transpose { .. } => "Transpose",
            CoreSemanticOp::Reshape { .. } => "Reshape",
            CoreSemanticOp::BroadcastInDim { .. } => "BroadcastInDim",
            CoreSemanticOp::Convert { .. } => "Convert",
            CoreSemanticOp::Constant { .. } => "Constant",
            CoreSemanticOp::ReduceSum { .. } => "ReduceSum",
            CoreSemanticOp::ReduceSumSquares { .. } => "ReduceSumSquares",
            CoreSemanticOp::Div => "Divide",
            CoreSemanticOp::Rem => "Remainder",
            CoreSemanticOp::Abs => "Abs",
            CoreSemanticOp::Sign => "Sign",
            CoreSemanticOp::Maximum => "Maximum",
            CoreSemanticOp::Minimum => "Minimum",
            CoreSemanticOp::Compare(_) => "Compare",
            CoreSemanticOp::Select => "Select",
            CoreSemanticOp::Clamp => "Clamp",
            CoreSemanticOp::Exp => "Exp",
            CoreSemanticOp::Log => "Log",
            CoreSemanticOp::Sin => "Sin",
            CoreSemanticOp::Cos => "Cos",
            CoreSemanticOp::Tanh => "Tanh",
            CoreSemanticOp::Sqrt => "Sqrt",
            CoreSemanticOp::Rsqrt => "Rsqrt",
            CoreSemanticOp::Pow => "Pow",
            CoreSemanticOp::Expm1 => "Expm1",
            CoreSemanticOp::Log1p => "Log1p",
            CoreSemanticOp::Erf => "Erf",
            CoreSemanticOp::Erfc => "Erfc",
            CoreSemanticOp::Xlogy => "Xlogy",
            CoreSemanticOp::Sigmoid => "Sigmoid",
            CoreSemanticOp::Silu => "Silu",
            CoreSemanticOp::Softplus => "Softplus",
            CoreSemanticOp::Gelu => "Gelu",
            CoreSemanticOp::GeluTanh => "GeluTanh",
            CoreSemanticOp::Softmax { masked: false, .. } => "Softmax",
            CoreSemanticOp::Softmax { masked: true, .. } => "MaskedSoftmax",
            CoreSemanticOp::SoftmaxVjp { masked: false, .. } => "SoftmaxVjp",
            CoreSemanticOp::SoftmaxVjp { masked: true, .. } => "MaskedSoftmaxVjp",
            CoreSemanticOp::NormRow { .. } => "NormRow",
            CoreSemanticOp::NormRowVjpInput { .. } => "NormRowVjpInput",
            CoreSemanticOp::NormRowVjpParams { .. } => "NormRowVjpParams",
            CoreSemanticOp::ExtractDiag { .. } => "ExtractDiag",
            CoreSemanticOp::EmbedDiag { .. } => "EmbedDiag",
            CoreSemanticOp::Tril { .. } => "Tril",
            CoreSemanticOp::Triu { .. } => "Triu",
            CoreSemanticOp::Gather(_) => "Gather",
            CoreSemanticOp::GatherDynamicSliceSizes { .. } => "GatherDynamicSliceSizes",
            CoreSemanticOp::Scatter(_) => "Scatter",
            CoreSemanticOp::Slice(_) => "Slice",
            CoreSemanticOp::DynamicSlice { .. } => "DynamicSlice",
            CoreSemanticOp::DynamicUpdateSlice => "DynamicUpdateSlice",
            CoreSemanticOp::Pad(_) => "Pad",
            CoreSemanticOp::Concatenate { .. } => "Concatenate",
            CoreSemanticOp::Reverse { .. } => "Reverse",
            CoreSemanticOp::ShapeOf { .. } => "ShapeOf",
            CoreSemanticOp::DynamicTruncate { .. } => "DynamicTruncate",
            CoreSemanticOp::PadToMatch { .. } => "PadToMatch",
            CoreSemanticOp::ReduceProd { .. } => "ReduceProd",
            CoreSemanticOp::ReduceMax { .. } => "ReduceMax",
            CoreSemanticOp::ReduceMin { .. } => "ReduceMin",
            _ => "UnknownCoreSemanticOp",
        },
        _ => "UnknownSemanticOp",
    }
}

fn lower_constant(
    dtype: DType,
    bytes: &[u8],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    validate_dtype(dtype, "constant")?;
    if !output_ty.shape.is_empty() {
        return Err(Error::InvalidProgram {
            message: "ExecOp::Constant must lower as a scalar tensor".to_string(),
        });
    }
    let literal = match dtype {
        DType::F32 => {
            let bytes: [u8; 4] = bytes.try_into().map_err(|_| Error::InvalidProgram {
                message: format!("F32 constant expected 4 bytes, got {}", bytes.len()),
            })?;
            format_f32(f32::from_le_bytes(bytes))
        }
        DType::F64 => {
            let bytes: [u8; 8] = bytes.try_into().map_err(|_| Error::InvalidProgram {
                message: format!("F64 constant expected 8 bytes, got {}", bytes.len()),
            })?;
            format_f64(f64::from_le_bytes(bytes))
        }
        other => {
            return Err(Error::UnsupportedDType {
                dtype: other,
                context: "constant",
            });
        }
    };
    let name = emitter.value();
    emitter.line(format!(
        "{name} = stablehlo.constant dense<{literal}> : {}",
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

fn lower_same_type_binary(
    op: &'static str,
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count(op, inputs, 2)?;
    let name = emitter.value();
    emitter.line(format!(
        "{name} = {op} {}, {} : {}",
        inputs[0].name,
        inputs[1].name,
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

fn lower_unary(
    op: &'static str,
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count(op, inputs, 1)?;
    let name = emitter.value();
    emitter.line(format!(
        "{name} = {op} {} : {}",
        inputs[0].name,
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

/// A constant of `output_ty`'s shape and dtype with every element `value` (a splat).
///
/// The literal round-trips exactly, so the constant is the same `f64` (or the same rounded
/// `f32`) the CPU and CUDA kernels use.
fn splat_constant(value: f64, output_ty: &TensorType, emitter: &mut Emitter) -> Result<Value> {
    let literal = match output_ty.dtype {
        DType::F32 => format_f32(value as f32),
        DType::F64 => format_f64(value),
        other => {
            return Err(Error::UnsupportedDType {
                dtype: other,
                context: "activation constant",
            });
        }
    };
    let name = emitter.value();
    emitter.line(format!(
        "{name} = stablehlo.constant dense<{literal}> : {}",
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

/// GELU tanh approximation in `tenferro_runtime::composite::gelu_tanh`'s order:
/// `((x * (1 + tanh((x + (x * x * x) * c) * k))) * 0.5`.
fn lower_gelu_tanh(
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("GeluTanh", inputs, 1)?;
    let x = inputs[0].clone();
    let binary = |op: &'static str, lhs: &Value, rhs: &Value, emitter: &mut Emitter| {
        lower_same_type_binary(op, &[lhs.clone(), rhs.clone()], output_ty, emitter)
    };
    let square = binary("stablehlo.multiply", &x, &x, emitter)?;
    let cube = binary("stablehlo.multiply", &square, &x, emitter)?;
    let cubic = splat_constant(0.044_715, output_ty, emitter)?;
    let cube_term = binary("stablehlo.multiply", &cube, &cubic, emitter)?;
    let polynomial = binary("stablehlo.add", &x, &cube_term, emitter)?;
    let scale = splat_constant(
        std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2,
        output_ty,
        emitter,
    )?;
    let inner = binary("stablehlo.multiply", &polynomial, &scale, emitter)?;
    let tanh = lower_unary("stablehlo.tanh", &[inner], output_ty, emitter)?;
    let one = splat_constant(1.0, output_ty, emitter)?;
    let gate = binary("stablehlo.add", &one, &tanh, emitter)?;
    let gated = binary("stablehlo.multiply", &x, &gate, emitter)?;
    let half = splat_constant(0.5, output_ty, emitter)?;
    binary("stablehlo.multiply", &gated, &half, emitter)
}

fn lower_convert(
    to: DType,
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("stablehlo.convert", inputs, 1)?;
    validate_dtype(to, "convert target")?;
    let name = emitter.value();
    emitter.line(format!(
        "{name} = stablehlo.convert {} : ({}) -> {}",
        inputs[0].name,
        format_tensor_type(&inputs[0].ty),
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

fn lower_reshape(inputs: &[Value], output_ty: &TensorType, emitter: &mut Emitter) -> Result<Value> {
    require_input_count("stablehlo.reshape", inputs, 1)?;
    let name = emitter.value();
    emitter.line(format!(
        "{name} = stablehlo.reshape {} : ({}) -> {}",
        inputs[0].name,
        format_tensor_type(&inputs[0].ty),
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

fn lower_broadcast_in_dim(
    dims: &[usize],
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("stablehlo.broadcast_in_dim", inputs, 1)?;
    let name = emitter.value();
    emitter.line(format!(
        "{name} = stablehlo.broadcast_in_dim {}, dims = {} : ({}) -> {}",
        inputs[0].name,
        format_usize_list(dims),
        format_tensor_type(&inputs[0].ty),
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

fn lower_transpose(
    perm: &[usize],
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("stablehlo.transpose", inputs, 1)?;
    emit_transpose(&inputs[0], perm, output_ty, emitter)
}

fn lower_reduce(
    combiner: &'static str,
    init_literal: &str,
    axes: &[usize],
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("stablehlo.reduce", inputs, 1)?;
    let init_ty = TensorType::scalar(output_ty.dtype, "reduce init")?;
    let init = emitter.value();
    emitter.line(format!(
        "{init} = stablehlo.constant dense<{init_literal}> : {}",
        format_tensor_type(&init_ty)
    ));
    let name = emitter.value();
    emitter.line(format!(
        "{name} = stablehlo.reduce({} init: {init}) applies {combiner} across dimensions = {} : ({}, {}) -> {}",
        inputs[0].name,
        format_usize_list(axes),
        format_tensor_type(&inputs[0].ty),
        format_tensor_type(&init_ty),
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

fn lower_reduce_sum(
    axes: &[usize],
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    lower_reduce(
        "stablehlo.add",
        &format_f64(0.0),
        axes,
        inputs,
        output_ty,
        emitter,
    )
}

fn lower_reduce_sum_squares(
    axes: &[usize],
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("reduce_sum_squares", inputs, 1)?;
    let squared = lower_same_type_binary(
        "stablehlo.multiply",
        &[inputs[0].clone(), inputs[0].clone()],
        &inputs[0].ty,
        emitter,
    )?;
    lower_reduce_sum(axes, &[squared], output_ty, emitter)
}

/// An extremum has no value over an empty domain, so a zero-length reduced axis
/// is refused with the native CPU backend's error instead of returning the
/// `-inf` init. This is not part of [`lower_reduce_max`]: softmax reduces an
/// empty axis into statistics that no element of its empty output reads.
fn require_nonempty_reduced_axes(op: &'static str, axes: &[usize], inputs: &[Value]) -> Result<()> {
    require_input_count(op, inputs, 1)?;
    match axes
        .iter()
        .find(|&&axis| inputs[0].ty.shape.get(axis) == Some(&0))
    {
        Some(axis) => Err(Error::Tensor(tenferro_tensor::Error::invalid_argument(
            op,
            "configuration",
            format!("cannot reduce over zero-length axis {axis}"),
        ))),
        None => Ok(()),
    }
}

/// `ReduceMax` lowers to a `stablehlo.reduce` with `stablehlo.maximum`, which
/// propagates NaN (IEEE-754 `maximum`). The identity is `-inf` for the real
/// float dtypes this lowering accepts, so an all-`-inf` slice stays `-inf` and
/// a participating NaN wins over the identity.
fn lower_reduce_max(
    axes: &[usize],
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    let init_literal = match output_ty.dtype {
        DType::F32 => format_f32(f32::NEG_INFINITY),
        DType::F64 => format_f64(f64::NEG_INFINITY),
        other => {
            return Err(Error::UnsupportedDType {
                dtype: other,
                context: "reduce max init",
            });
        }
    };
    lower_reduce(
        "stablehlo.maximum",
        &init_literal,
        axes,
        inputs,
        output_ty,
        emitter,
    )
}

/// Softmax / log-softmax along `axis` in the order of
/// `tenferro_runtime::composite::softmax`: max (clamped to the lowest finite
/// value), shift, `exp`, sum (clamped to the smallest positive normal), then
/// divide or subtract the log.
fn lower_softmax(
    axis: usize,
    log: bool,
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("Softmax", inputs, 1)?;
    let x = &inputs[0];
    let (lowest, smallest_positive) = match output_ty.dtype {
        DType::F32 => (f64::from(f32::MIN), f64::from(f32::MIN_POSITIVE)),
        _ => (f64::MIN, f64::MIN_POSITIVE),
    };
    let mut reduced = output_ty.shape.clone();
    if axis >= reduced.len() {
        return Err(Error::InvalidProgram {
            message: "softmax axis is outside the input rank".to_string(),
        });
    }
    reduced.remove(axis);
    let reduced_ty = TensorType::new(reduced, output_ty.dtype, "softmax statistic")?;
    let keep: Vec<usize> = (0..output_ty.shape.len())
        .filter(|&dim| dim != axis)
        .collect();
    let binary = |op: &'static str, lhs: &Value, rhs: &Value, emitter: &mut Emitter| {
        lower_same_type_binary(op, &[lhs.clone(), rhs.clone()], &lhs.ty, emitter)
    };

    // A scalar constant broadcast to the statistic's shape, as the composite's
    // splat lowers, so both routes give one op count.
    let scalar_ty = TensorType::scalar(output_ty.dtype, "softmax constant")?;
    let splat = |value: f64, emitter: &mut Emitter| {
        let scalar = splat_constant(value, &scalar_ty, emitter)?;
        lower_broadcast_in_dim(&[], &[scalar], &reduced_ty, emitter)
    };

    let max = lower_reduce_max(&[axis], inputs, &reduced_ty, emitter)?;
    let floor = splat(lowest, emitter)?;
    let max = binary("stablehlo.maximum", &max, &floor, emitter)?;
    let max = lower_broadcast_in_dim(&keep, &[max], output_ty, emitter)?;
    let shifted = binary("stablehlo.subtract", x, &max, emitter)?;
    let exp = lower_unary(
        "stablehlo.exponential",
        std::slice::from_ref(&shifted),
        output_ty,
        emitter,
    )?;
    let sum = lower_reduce_sum(&[axis], std::slice::from_ref(&exp), &reduced_ty, emitter)?;
    let tiny = splat(smallest_positive, emitter)?;
    let sum = binary("stablehlo.maximum", &sum, &tiny, emitter)?;
    if log {
        let log_sum = lower_unary("stablehlo.log", &[sum], &reduced_ty, emitter)?;
        let log_sum = lower_broadcast_in_dim(&keep, &[log_sum], output_ty, emitter)?;
        binary("stablehlo.subtract", &shifted, &log_sum, emitter)
    } else {
        let sum = lower_broadcast_in_dim(&keep, &[sum], output_ty, emitter)?;
        binary("stablehlo.divide", &exp, &sum, emitter)
    }
}

/// VJP of (log-)softmax from its output `y` and cotangent `dy`:
/// `y * (dy - sum(y * dy))`, or `dy - exp(y) * sum(dy)` for log-softmax.
fn lower_softmax_vjp(
    axis: usize,
    log: bool,
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("SoftmaxVjp", inputs, 2)?;
    let (y, dy) = (&inputs[0], &inputs[1]);
    let mut reduced = output_ty.shape.clone();
    if axis >= reduced.len() {
        return Err(Error::InvalidProgram {
            message: "softmax axis is outside the input rank".to_string(),
        });
    }
    reduced.remove(axis);
    let reduced_ty = TensorType::new(reduced, output_ty.dtype, "softmax statistic")?;
    let keep: Vec<usize> = (0..output_ty.shape.len())
        .filter(|&dim| dim != axis)
        .collect();
    let binary = |op: &'static str, lhs: &Value, rhs: &Value, emitter: &mut Emitter| {
        lower_same_type_binary(op, &[lhs.clone(), rhs.clone()], output_ty, emitter)
    };
    let summand = if log {
        dy.clone()
    } else {
        binary("stablehlo.multiply", y, dy, emitter)?
    };
    let sum = lower_reduce_sum(&[axis], &[summand], &reduced_ty, emitter)?;
    let sum = lower_broadcast_in_dim(&keep, &[sum], output_ty, emitter)?;
    if log {
        let probability = lower_unary(
            "stablehlo.exponential",
            std::slice::from_ref(y),
            output_ty,
            emitter,
        )?;
        let scaled = binary("stablehlo.multiply", &probability, &sum, emitter)?;
        binary("stablehlo.subtract", dy, &scaled, emitter)
    } else {
        let centered = binary("stablehlo.subtract", dy, &sum, emitter)?;
        binary("stablehlo.multiply", y, &centered, emitter)
    }
}

/// Emission context of one `NormRow`-family node over `[.., n, ..]`.
struct NormLowering<'e> {
    axis: usize,
    /// Every axis but the normalized one.
    keep: Vec<usize>,
    ty: TensorType,
    reduced_ty: TensorType,
    emitter: &'e mut Emitter,
}

impl NormLowering<'_> {
    fn binary(&mut self, op: &'static str, lhs: &Value, rhs: &Value) -> Result<Value> {
        lower_same_type_binary(op, &[lhs.clone(), rhs.clone()], &lhs.ty, self.emitter)
    }

    fn mul(&mut self, lhs: &Value, rhs: &Value) -> Result<Value> {
        self.binary("stablehlo.multiply", lhs, rhs)
    }

    fn sub(&mut self, lhs: &Value, rhs: &Value) -> Result<Value> {
        self.binary("stablehlo.subtract", lhs, rhs)
    }

    /// A row statistic broadcast to the shape of the input.
    fn wide(&mut self, stat: &Value) -> Result<Value> {
        let stat = std::slice::from_ref(stat);
        lower_broadcast_in_dim(&self.keep, stat, &self.ty, self.emitter)
    }

    /// One value per axis position broadcast to the shape of the input.
    fn along_axis(&mut self, param: &Value) -> Result<Value> {
        let param = std::slice::from_ref(param);
        lower_broadcast_in_dim(&[self.axis], param, &self.ty, self.emitter)
    }

    fn splat(&mut self, value: f64) -> Result<Value> {
        let scalar_ty = TensorType::scalar(self.ty.dtype, "norm constant")?;
        let scalar = splat_constant(value, &scalar_ty, self.emitter)?;
        lower_broadcast_in_dim(&[], &[scalar], &self.reduced_ty, self.emitter)
    }

    /// Row mean of `value`, in the shape of the statistics.
    fn row_mean(&mut self, value: &Value) -> Result<Value> {
        let value = std::slice::from_ref(value);
        let sum = lower_reduce_sum(&[self.axis], value, &self.reduced_ty, self.emitter)?;
        let scale = self.splat(1.0 / self.ty.shape[self.axis] as f64)?;
        self.mul(&sum, &scale)
    }

    /// Sum over all rows, one value per axis position.
    fn sum_rows(&mut self, value: &Value) -> Result<Value> {
        if self.keep.is_empty() {
            return Ok(value.clone());
        }
        let extent = vec![self.ty.shape[self.axis]];
        let ty = TensorType::new(extent, self.ty.dtype, "norm parameter gradient")?;
        let value = std::slice::from_ref(value);
        lower_reduce_sum(&self.keep, value, &ty, self.emitter)
    }

    /// `(x - mean) * inv`, or `x * inv`, with `inv` broadcast to the input shape.
    fn normalized(
        &mut self,
        x: &Value,
        mean: Option<&Value>,
        inv: &Value,
    ) -> Result<(Value, Value)> {
        let inv = self.wide(inv)?;
        let xhat = match mean {
            Some(mean) => {
                let mean = self.wide(mean)?;
                let centered = self.sub(x, &mean)?;
                self.mul(&centered, &inv)?
            }
            None => self.mul(x, &inv)?,
        };
        Ok((xhat, inv))
    }

    /// `y[, mean], inv` in the order of `tenferro_runtime::composite::layer_norm`.
    fn forward(
        &mut self,
        x: &Value,
        weight: Option<&Value>,
        bias: Option<&Value>,
        eps: f64,
        center: bool,
    ) -> Result<Vec<Value>> {
        if self.ty.shape[self.axis] == 0 {
            // The CPU and composite paths return zero statistics for empty rows.
            let zero = self.splat(0.0)?;
            let mut outputs = vec![x.clone()];
            if center {
                outputs.push(zero.clone());
            }
            outputs.push(zero);
            return Ok(outputs);
        }
        let mean = center.then(|| self.row_mean(x)).transpose()?;
        let centered = match &mean {
            Some(mean) => {
                let mean = self.wide(mean)?;
                self.sub(x, &mean)?
            }
            None => x.clone(),
        };
        let squares = self.mul(&centered, &centered)?;
        let variance = self.row_mean(&squares)?;
        let eps = self.splat(eps)?;
        let shifted = self.binary("stablehlo.add", &variance, &eps)?;
        let inv = lower_unary(
            "stablehlo.rsqrt",
            &[shifted],
            &self.reduced_ty,
            self.emitter,
        )?;
        let wide = self.wide(&inv)?;
        let mut output = self.mul(&centered, &wide)?;
        if let Some(weight) = weight {
            let weight = self.along_axis(weight)?;
            output = self.mul(&output, &weight)?;
        }
        if let Some(bias) = bias {
            let bias = self.along_axis(bias)?;
            output = self.binary("stablehlo.add", &output, &bias)?;
        }
        Ok([Some(output), mean, Some(inv)]
            .into_iter()
            .flatten()
            .collect())
    }

    /// `inv * (g_c - mean(g_c))` with `g = dy * weight` and
    /// `g_c = g - xhat * mean(g * xhat)`, without `mean(g_c)` for `rms_norm`.
    fn vjp_input(
        &mut self,
        x: &Value,
        dy: &Value,
        mean: Option<&Value>,
        inv: &Value,
        weight: Option<&Value>,
    ) -> Result<Value> {
        if self.ty.shape[self.axis] == 0 {
            return Ok(dy.clone());
        }
        let (xhat, inv) = self.normalized(x, mean, inv)?;
        let g = match weight {
            Some(weight) => {
                let weight = self.along_axis(weight)?;
                self.mul(dy, &weight)?
            }
            None => dy.clone(),
        };
        let product = self.mul(&g, &xhat)?;
        let projection = self.row_mean(&product)?;
        let projection = self.wide(&projection)?;
        let along = self.mul(&xhat, &projection)?;
        let corrected = self.sub(&g, &along)?;
        let residual = if mean.is_some() {
            let mean = self.row_mean(&corrected)?;
            let mean = self.wide(&mean)?;
            self.sub(&corrected, &mean)?
        } else {
            corrected
        };
        self.mul(&residual, &inv)
    }
}

/// Lower one `NormRow`-family node through standard ops, as the composite does.
fn lower_norm_row(
    op: &CoreSemanticOp,
    inputs: &[Value],
    emitter: &mut Emitter,
) -> Result<Vec<Value>> {
    let (axis, expected) = match op {
        CoreSemanticOp::NormRow {
            axis, weight, bias, ..
        } => (*axis, 1 + usize::from(*weight) + usize::from(*bias)),
        CoreSemanticOp::NormRowVjpInput {
            axis,
            center,
            weight,
        } => (*axis, 3 + usize::from(*center) + usize::from(*weight)),
        CoreSemanticOp::NormRowVjpParams { axis, center, .. } => (*axis, 3 + usize::from(*center)),
        _ => {
            return Err(Error::InvalidProgram {
                message: "operation is not a member of the NormRow family".to_string(),
            });
        }
    };
    require_input_count("NormRow", inputs, expected)?;
    let ty = inputs[0].ty.clone();
    if axis >= ty.shape.len() {
        return Err(Error::InvalidProgram {
            message: "normalized axis is outside the input rank".to_string(),
        });
    }
    let mut reduced = ty.shape.clone();
    reduced.remove(axis);
    let mut lowering = NormLowering {
        axis,
        keep: (0..ty.shape.len()).filter(|&dim| dim != axis).collect(),
        reduced_ty: TensorType::new(reduced, ty.dtype, "row statistic")?,
        ty,
        emitter,
    };
    let x = &inputs[0];
    match op {
        CoreSemanticOp::NormRow {
            eps,
            center,
            weight,
            bias,
            ..
        } => {
            if !eps.is_finite() || *eps < 0.0 {
                return Err(Error::InvalidProgram {
                    message: format!("NormRow eps must be finite and non-negative, got {eps}"),
                });
            }
            let weight_value = weight.then(|| &inputs[1]);
            let bias_value = bias.then(|| &inputs[1 + usize::from(*weight)]);
            lowering.forward(x, weight_value, bias_value, *eps, *center)
        }
        CoreSemanticOp::NormRowVjpInput { center, weight, .. } => {
            let inv = 2 + usize::from(*center);
            let mean = center.then(|| &inputs[2]);
            let weight = weight.then(|| &inputs[inv + 1]);
            let dx = lowering.vjp_input(x, &inputs[1], mean, &inputs[inv], weight)?;
            Ok(vec![dx])
        }
        CoreSemanticOp::NormRowVjpParams {
            center,
            weight,
            bias,
            ..
        } => {
            let mut outputs = Vec::with_capacity(2);
            if *weight {
                let mean = center.then(|| &inputs[2]);
                let inv = &inputs[2 + usize::from(*center)];
                let (xhat, _) = lowering.normalized(x, mean, inv)?;
                let product = lowering.mul(&inputs[1], &xhat)?;
                outputs.push(lowering.sum_rows(&product)?);
            }
            if *bias {
                outputs.push(lowering.sum_rows(&inputs[1])?);
            }
            Ok(outputs)
        }
        _ => Ok(Vec::new()),
    }
}

fn lower_dot_general(
    config: &DotGeneralConfig,
    inputs: &[Value],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    require_input_count("stablehlo.dot_general", inputs, 2)?;
    let lhs = &inputs[0];
    let rhs = &inputs[1];
    let stable_shape = stablehlo_dot_shape(&lhs.ty.shape, &rhs.ty.shape, config)?;
    let stable_ty = TensorType::new(stable_shape, output_ty.dtype, "dot_general output")?;
    let dot = emitter.value();
    let batching = if config.lhs_batch_dims.is_empty() {
        String::new()
    } else {
        format!(
            "batching_dims = {} x {}, ",
            format_usize_list(&config.lhs_batch_dims),
            format_usize_list(&config.rhs_batch_dims)
        )
    };
    emitter.line(format!(
        "{dot} = stablehlo.dot_general {}, {}, {batching}contracting_dims = {} x {}, precision = [DEFAULT, DEFAULT] : ({}, {}) -> {}",
        lhs.name,
        rhs.name,
        format_usize_list(&config.lhs_contracting_dims),
        format_usize_list(&config.rhs_contracting_dims),
        format_tensor_type(&lhs.ty),
        format_tensor_type(&rhs.ty),
        format_tensor_type(&stable_ty)
    ));
    let dot_value = Value {
        name: dot,
        ty: stable_ty,
    };

    let lhs_free = free_dims(
        lhs.ty.shape.len(),
        &config.lhs_contracting_dims,
        &config.lhs_batch_dims,
    );
    let rhs_free = free_dims(
        rhs.ty.shape.len(),
        &config.rhs_contracting_dims,
        &config.rhs_batch_dims,
    );
    let batch_count = config.lhs_batch_dims.len();
    let mut perm = Vec::with_capacity(dot_value.ty.shape.len());
    perm.extend(batch_count..batch_count + lhs_free.len());
    perm.extend(batch_count + lhs_free.len()..batch_count + lhs_free.len() + rhs_free.len());
    perm.extend(0..batch_count);
    let identity_perm = perm
        .iter()
        .enumerate()
        .all(|(axis, &mapped)| axis == mapped);
    if identity_perm && dot_value.ty.shape == output_ty.shape {
        return Ok(dot_value);
    }
    emit_transpose(&dot_value, &perm, output_ty, emitter)
}

fn emit_transpose(
    input: &Value,
    perm: &[usize],
    output_ty: &TensorType,
    emitter: &mut Emitter,
) -> Result<Value> {
    if perm.len() != input.ty.shape.len() || perm.len() != output_ty.shape.len() {
        return Err(Error::InvalidProgram {
            message: format!(
                "transpose permutation length {} does not match input rank {} and output rank {}",
                perm.len(),
                input.ty.shape.len(),
                output_ty.shape.len()
            ),
        });
    }
    let mut seen = vec![false; input.ty.shape.len()];
    for &axis in perm {
        if axis >= input.ty.shape.len() || seen[axis] {
            return Err(Error::InvalidProgram {
                message: format!(
                    "transpose permutation must be a bijection over rank {}, got {perm:?}",
                    input.ty.shape.len()
                ),
            });
        }
        seen[axis] = true;
    }
    let name = emitter.value();
    emitter.line(format!(
        "{name} = stablehlo.transpose {}, dims = {} : ({}) -> {}",
        input.name,
        format_usize_list(perm),
        format_tensor_type(&input.ty),
        format_tensor_type(output_ty)
    ));
    Ok(Value {
        name,
        ty: output_ty.clone(),
    })
}

fn stablehlo_dot_shape(
    lhs_shape: &[usize],
    rhs_shape: &[usize],
    config: &DotGeneralConfig,
) -> Result<Vec<usize>> {
    config
        .validate_dims_with_ranks(lhs_shape.len(), rhs_shape.len())
        .map_err(Error::from)?;
    let lhs_free = free_dims(
        lhs_shape.len(),
        &config.lhs_contracting_dims,
        &config.lhs_batch_dims,
    );
    let rhs_free = free_dims(
        rhs_shape.len(),
        &config.rhs_contracting_dims,
        &config.rhs_batch_dims,
    );
    let mut shape = Vec::new();
    shape.extend(config.lhs_batch_dims.iter().map(|&axis| lhs_shape[axis]));
    shape.extend(lhs_free.into_iter().map(|axis| lhs_shape[axis]));
    shape.extend(rhs_free.into_iter().map(|axis| rhs_shape[axis]));
    Ok(shape)
}

fn free_dims(rank: usize, contracting: &[usize], batch: &[usize]) -> Vec<usize> {
    (0..rank)
        .filter(|axis| !contracting.contains(axis) && !batch.contains(axis))
        .collect()
}

fn require_input_count(op: &'static str, inputs: &[Value], expected: usize) -> Result<()> {
    if inputs.len() == expected {
        return Ok(());
    }
    Err(Error::InvalidProgram {
        message: format!("{op} expected {expected} inputs, got {}", inputs.len()),
    })
}

/// MLIR float literal for a finite value, from Rust's `{:e}` form of it.
///
/// `{:e}` without a precision is the shortest text that parses back to the same bits, but it
/// omits the decimal point for a one-digit mantissa (`1e0`). MLIR requires the point: it
/// lexes `1e0` as the integer `1` followed by an identifier.
fn mlir_float_literal(mut scientific: String) -> String {
    if !scientific.contains('.') {
        if let Some(exponent) = scientific.find('e') {
            scientific.insert_str(exponent, ".0");
        }
    }
    scientific
}

fn format_f32(value: f32) -> String {
    if value.is_finite() {
        mlir_float_literal(format!("{value:e}"))
    } else if value.is_nan() {
        format!("0x{:08x}", value.to_bits())
    } else if value.is_sign_negative() {
        "0xff800000".to_string()
    } else {
        "0x7f800000".to_string()
    }
}

fn format_f64(value: f64) -> String {
    if value.is_finite() {
        mlir_float_literal(format!("{value:e}"))
    } else if value.is_nan() {
        format!("0x{:016x}", value.to_bits())
    } else if value.is_sign_negative() {
        "0xfff0000000000000".to_string()
    } else {
        "0x7ff0000000000000".to_string()
    }
}

#[cfg(test)]
mod tests;
