//! #1793's bf16 einsum row: f32 accumulation with a single output rounding.
//!
//! The row asks for a contraction whose result distinguishes f32 accumulation from repeated
//! bfloat16 rounding, compared against an independent reference with the specified output rounding.
//! The first test is that comparison: summing three hundred stored ones by contraction gives three
//! hundred through the promised accumulation, while the same sum rounded at every step stalls where
//! bfloat16 spacing above one becomes two.

use std::sync::Arc;

use tenferro_bf16_proof::einsum::{module, Bf16Einsum};
use tenferro_bf16_proof::Bf16;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension::apply;
use tenferro_runtime::TraceContext;
use tenferro_runtime::{CompiledGraph, Error, ExecutionEngine, GraphCompiler, Runtime};
use tenferro_tensor::{DType, Error as TensorError, Tensor, ValidationError};
use tenferro_tensor::{DynRank, ErasedHostTensor, Host, TypedTensor};

fn runtime_with_module() -> Runtime {
    let engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).expect("engine"))
        .expect("register the CPU engine");
    builder
        .install_extension_module(module().expect("module"))
        .expect("install the bf16 module");
    builder.build().expect("runtime with the module")
}

fn run_compiled(
    runtime: &Runtime,
    program: &CompiledGraph,
    inputs: &[&Tensor],
) -> tenferro_runtime::Result<Vec<Tensor>> {
    let mut engine = CpuEngine::serial();
    let reads: Vec<tenferro_tensor::TensorRead<'_>> = inputs
        .iter()
        .map(|t| tenferro_tensor::TensorRead::from_tensor(t))
        .collect();
    let target = engine.target();
    let prepared = runtime.prepare(program, &reads, std::slice::from_ref(&target))?;
    let outputs = runtime.run(&mut [&mut engine], &prepared, &reads)?;
    outputs
        .into_iter()
        .map(|output| {
            output
                .into_tensor(&mut engine)
                .map_err(tenferro_runtime::Error::from)
        })
        .collect()
}

fn external(values: &[f32], shape: Vec<usize>) -> Tensor {
    Tensor::external(ErasedHostTensor::new(
        TypedTensor::<_, DynRank, Host>::from_host_vec_col_major(
            shape,
            values.iter().copied().map(Bf16::from_f32).collect(),
        )
        .expect("shape matches data"),
    ))
}

fn values(tensor: &Tensor) -> Vec<f32> {
    match tensor.external_payload() {
        Some(payload) => payload
            .downcast_ref::<Bf16>()
            .expect("bfloat16 payload")
            .as_slice()
            .iter()
            .map(|value| value.to_f32())
            .collect(),
        None => panic!("expected an external payload"),
    }
}

/// Contract two bfloat16 operands through the runtime and return the result's elements.
fn contract(lhs: &[f32], lhs_shape: [usize; 2], rhs: &[f32], rhs_shape: [usize; 2]) -> Vec<f32> {
    run_pattern((&[0, 1], &[1, 2], &[0, 2]), lhs, lhs_shape, rhs, rhs_shape)
        .expect("contraction execution")
}

/// Run one pattern through every public layer: constructor, trace, compile, execute.
fn run_pattern(
    pattern: (&[u32], &[u32], &[u32]),
    lhs: &[f32],
    lhs_shape: [usize; 2],
    rhs: &[f32],
    rhs_shape: [usize; 2],
) -> tenferro_runtime::Result<Vec<f32>> {
    let (lhs_labels, rhs_labels, out_labels) = pattern;
    let op = Bf16Einsum::new(lhs_labels, rhs_labels, out_labels)?;
    let trace = tenferro_runtime::TraceContext::new();
    let lhs_leaf = trace.from_tensor_concrete_shape_declaring_scalar(
        external(lhs, lhs_shape.to_vec()),
        tenferro_bf16_proof::einsum::BF16_SCALAR_IDENTITY,
    )?;
    let rhs_leaf = trace.from_tensor_concrete_shape_declaring_scalar(
        external(rhs, rhs_shape.to_vec()),
        tenferro_bf16_proof::einsum::BF16_SCALAR_IDENTITY,
    )?;
    let output = apply(Arc::new(op), &[&lhs_leaf, &rhs_leaf])?;

    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&output[0]], &[])?;
    let results = run_compiled(
        &runtime_with_module(),
        &program,
        &[
            &external(lhs, lhs_shape.to_vec()),
            &external(rhs, rhs_shape.to_vec()),
        ],
    )?;
    let result = results.first().expect("the contraction returns one output");
    Ok(values(result))
}

#[test]
fn the_contraction_accumulates_in_f32_rather_than_rounding_at_every_step() {
    let count = 300usize;
    let lhs = vec![1.0_f32; count];
    let rhs = vec![1.0_f32; count];

    let result = contract(&lhs, [1, count], &rhs, [count, 1]);
    assert_eq!(result.len(), 1);
    assert_eq!(
        result[0], 300.0,
        "f32 accumulation must carry the sum; rounding at every step would stall at 256"
    );

    // The independent reference: the same sum with the storage type's own addition, which rounds
    // once per step. It is a different number, which is what makes the promise testable.
    let per_step = (0..count).fold(Bf16::from_f32(0.0), |total, _| total + Bf16::from_f32(1.0));
    assert_eq!(per_step.to_f32(), 256.0);
    assert_ne!(result[0], per_step.to_f32());
}

#[test]
fn the_ordinary_matrix_contraction_matches_the_expected_product() {
    // A = [[1, 2], [3, 4]] and B = [[5, 6], [7, 8]] in column-major order contract to
    // [[19, 22], [43, 50]], whose entries are exactly representable in bfloat16.
    let result = contract(&[1.0, 3.0, 2.0, 4.0], [2, 2], &[5.0, 7.0, 6.0, 8.0], [2, 2]);
    assert_eq!(result, vec![19.0, 43.0, 22.0, 50.0]);
}

#[test]
fn the_output_is_rounded_once_to_the_storage_type() {
    // Ten stored values of 1 + 2^-7 — the spacing of bfloat16 on [1, 2), so it survives storage —
    // sum to ten times that in f32 and round once on the way out.
    let stored = Bf16::from_f32(1.0 + 2f32.powi(-7)).to_f32();
    assert_eq!(stored, 1.0 + 2f32.powi(-7));
    let lhs = vec![stored; 10];
    let rhs = vec![1.0_f32; 10];
    let result = contract(&lhs, [1, 10], &rhs, [10, 1]);
    let exact = stored * 10.0;
    assert_eq!(result.len(), 1);
    assert_eq!(
        result[0],
        Bf16::from_f32(exact).to_f32(),
        "the output is the rounded accumulation, not an accumulation of rounded values"
    );
}

#[test]
fn the_operation_refuses_a_preset_scalar() {
    let trace = TraceContext::new();
    // The body is defined for the externally defined scalar, so a preset dtype fails explicitly.
    let op = Bf16Einsum::new(&[0, 1], &[1, 2], &[0, 2]).expect("a contraction");
    let lhs = trace
        .input_concrete_shape(DType::F32, &[1, 2])
        .expect("traced operand");
    let rhs = trace
        .input_concrete_shape(DType::F32, &[2, 1])
        .expect("traced operand");
    let error = apply(Arc::new(op), &[&lhs, &rhs])
        .expect_err("the body is defined for the externally defined scalar only");
    assert!(
        error.to_string().contains("externally defined"),
        "the failure must say why the dtype is unsupported: {error}"
    );
}

#[test]
fn the_pattern_validator_refuses_a_repeated_label() {
    assert!(
        Bf16Einsum::new(&[0, 0], &[0, 2], &[0, 2]).is_err(),
        "a trace is not part of this module's pattern surface"
    );
    assert!(Bf16Einsum::new(&[], &[1, 2], &[0, 2]).is_err());
}

/// The refusal both repeat sites produce: one typed invalid-argument pattern error.
fn assert_typed_pattern_rejection(error: &Error) {
    assert!(
        matches!(
            error,
            Error::TensorRuntime(TensorError::Validation {
                op: "bf16_einsum",
                source: ValidationError::InvalidArgument {
                    argument: "pattern",
                    ..
                },
                ..
            })
        ),
        "the refusal is the typed pattern error: {error:?}"
    );
}

#[test]
fn the_pattern_validator_refuses_a_repeated_output_label() {
    // `AB,BC->AA` is not a pairwise contraction: `offset_for` resolves every occurrence of a label
    // through the first output position, so the second output axis would never be read and the
    // contraction would answer a different pattern's question. Refuse it where the input side is
    // refused instead.
    let repeated_output = Bf16Einsum::new(&[0, 1], &[1, 2], &[0, 0])
        .expect_err("a repeated output label is not a pairwise contraction");
    assert_typed_pattern_rejection(&repeated_output);

    // The same typed error as a label repeated inside one operand.
    let repeated_input = Bf16Einsum::new(&[0, 0], &[0, 2], &[0, 2])
        .expect_err("a trace is not a pairwise contraction");
    assert_typed_pattern_rejection(&repeated_input);
}

#[test]
fn the_pairwise_surface_accepts_a_pair_with_no_contracted_label() {
    // `new` refuses an empty operand, a trace, a repeated output label and an output label no
    // operand names; it does not refuse operands that share no label, which is the outer product
    // the shape inference and body already handle. Pin the `# Errors` list to that surface.
    let result = run_pattern(
        (&[0, 1], &[2, 3], &[0, 1, 2, 3]),
        &[2.0],
        [1, 1],
        &[3.0],
        [1, 1],
    )
    .expect("an outer product is a pairwise contraction");
    assert_eq!(result, vec![6.0]);
}

#[test]
fn no_public_execution_path_accepts_a_repeated_output_label() {
    // `Bf16Einsum::new` is the operation's only public constructor, so every execution path -
    // `apply`, the compiler, the runtime - can only receive a pattern it accepted. Drive all of
    // them with the invalid pattern anyway: the run must stop at the constructor. The same helper
    // with the valid spelling does reach execution, so the refusal is the pattern's and not a dead
    // path's.
    let lhs = [1.0_f32, 2.0];
    let rhs = [3.0_f32, 4.0];
    let refused = run_pattern((&[0, 1], &[1, 2], &[0, 0]), &lhs, [1, 2], &rhs, [2, 1]);
    let error = refused.expect_err("a repeated output label must not produce a tensor");
    assert_typed_pattern_rejection(&error);

    let accepted = run_pattern((&[0, 1], &[1, 2], &[0, 2]), &lhs, [1, 2], &rhs, [2, 1])
        .expect("the valid spelling runs through the same helper");
    assert_eq!(accepted, vec![11.0]);
}
