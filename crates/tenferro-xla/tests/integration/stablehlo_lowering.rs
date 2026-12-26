use tenferro_runtime::program::SemanticProgramBuilder;
use tenferro_runtime::{DType, DotGeneralConfig, GraphCompiler, TraceContext};
use tenferro_xla::lower_to_stablehlo;

#[test]
fn lowers_elementwise_reduce_and_static_shapes() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let y = (&x + &x).unwrap().reduce_sum(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("func.func @main(%arg0: tensor<2x3xf64>) -> tensor<3xf64>"));
    assert!(text.contains("stablehlo.add %arg0, %arg0 : tensor<2x3xf64>"));
    assert!(text.contains("stablehlo.reduce("));
    assert!(text.contains("applies stablehlo.add across dimensions = [0]"));
    assert!(text.contains("return %"));
}

#[test]
fn lowers_sum_squares_to_multiply_then_reduce() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let y = x.reduce_sum_squares(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.multiply %arg0, %arg0 : tensor<2x3xf64>"));
    assert!(text.contains("applies stablehlo.add across dimensions = [0]"));
    assert!(text.contains("-> tensor<3xf64>"));
}

#[test]
fn lowers_phase_one_real_elementwise_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[4]).unwrap();
    let unary = x
        .abs()
        .unwrap()
        .exp()
        .unwrap()
        .log()
        .unwrap()
        .sin()
        .unwrap()
        .cos()
        .unwrap()
        .tanh()
        .unwrap()
        .sqrt()
        .unwrap()
        .rsqrt()
        .unwrap()
        .expm1()
        .unwrap()
        .log1p()
        .unwrap();
    let divided = unary.div(&x).unwrap();
    let powered = divided.pow(&x).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&powered], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.abs %arg0 : tensor<4xf64>"));
    assert!(text.contains("stablehlo.exponential %"));
    assert!(text.contains("stablehlo.log %"));
    assert!(text.contains("stablehlo.sine %"));
    assert!(text.contains("stablehlo.cosine %"));
    assert!(text.contains("stablehlo.tanh %"));
    assert!(text.contains("stablehlo.sqrt %"));
    assert!(text.contains("stablehlo.rsqrt %"));
    assert!(text.contains("stablehlo.exponential_minus_one %"));
    assert!(text.contains("stablehlo.log_plus_one %"));
    assert!(text.contains("stablehlo.divide %"));
    assert!(text.contains("stablehlo.power %"));
    assert!(text.contains("-> tensor<4xf64>"));
}

#[test]
fn lowers_structural_ops_and_convert() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F32, &[3]).unwrap();
    let y = x
        .broadcast_in_dim(&[2, 3], &[1])
        .unwrap()
        .transpose(&[1, 0])
        .unwrap()
        .reshape([6])
        .unwrap()
        .convert(DType::F64)
        .unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.broadcast_in_dim %arg0, dims = [1]"));
    assert!(text.contains("stablehlo.transpose"));
    assert!(text.contains("dims = [1, 0]"));
    assert!(text.contains("stablehlo.reshape"));
    assert!(text.contains("stablehlo.convert"));
    assert!(text.contains("return %"));
    assert!(text.contains("tensor<6xf64>"));
}

#[test]
fn lowers_unbatched_dot_general() {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[3, 4]).unwrap();
    let product = lhs
        .dot_general(
            &rhs,
            DotGeneralConfig {
                lhs_contracting_dims: [1].as_slice().into(),
                rhs_contracting_dims: [0].as_slice().into(),
                lhs_batch_dims: [].as_slice().into(),
                rhs_batch_dims: [].as_slice().into(),
            },
        )
        .unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&product], &[&lhs, &rhs]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.dot_general %arg0, %arg1"));
    assert!(text.contains("contracting_dims = [1] x [0]"));
    assert!(text.contains("-> tensor<2x4xf64>"));
}

#[test]
fn lowers_chained_matmul_as_two_dot_generals() {
    let trace = TraceContext::new();
    let [lhs, mid, rhs] = [[2, 3], [3, 4], [4, 2]]
        .map(|shape| trace.input_concrete_shape(DType::F64, &shape).unwrap());
    let product = lhs.matmul(&mid).unwrap().matmul(&rhs).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&product], &[&lhs, &mid, &rhs]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert_eq!(text.matches("stablehlo.dot_general").count(), 2);
    assert!(text.contains("-> tensor<2x2xf64>"));
}

#[test]
fn batched_dot_general_transposes_stablehlo_batch_first_result() {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[5, 2, 3]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[5, 3, 4]).unwrap();
    let product = lhs
        .dot_general(
            &rhs,
            DotGeneralConfig {
                lhs_contracting_dims: [2].as_slice().into(),
                rhs_contracting_dims: [1].as_slice().into(),
                lhs_batch_dims: [0].as_slice().into(),
                rhs_batch_dims: [0].as_slice().into(),
            },
        )
        .unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&product], &[&lhs, &rhs]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("batching_dims = [0] x [0]"));
    assert!(text.contains("-> tensor<5x2x4xf64>"));
    assert!(text.contains("stablehlo.transpose"));
    assert!(text.contains("dims = [1, 2, 0]"));
    assert!(text.contains("-> tensor<2x4x5xf64>"));
}

#[test]
fn equal_extent_batched_dot_general_still_transposes_batch_last_result() {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[2, 2, 2]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[2, 2, 2]).unwrap();
    let product = lhs
        .dot_general(
            &rhs,
            DotGeneralConfig {
                lhs_contracting_dims: [2].as_slice().into(),
                rhs_contracting_dims: [1].as_slice().into(),
                lhs_batch_dims: [0].as_slice().into(),
                rhs_batch_dims: [0].as_slice().into(),
            },
        )
        .unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&product], &[&lhs, &rhs]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.dot_general"));
    assert!(text.contains("stablehlo.transpose"));
    assert!(text.contains("dims = [1, 2, 0]"));
}

#[test]
fn lowers_multi_output_program_and_special_scalar_constants() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let scaled_nan = x.scale_real(f64::NAN).unwrap();
    let scaled_neg_inf = x.scale_real(f64::NEG_INFINITY).unwrap();
    let scaled_pos_inf = x.scale_real(f64::INFINITY).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&scaled_nan, &scaled_neg_inf, &scaled_pos_inf], &[])
        .unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains(
        "func.func @main(%arg0: tensor<2xf64>) -> (tensor<2xf64>, tensor<2xf64>, tensor<2xf64>)"
    ));
    assert!(text.contains("stablehlo.constant dense<0x7ff8000000000000> : tensor<f64>"));
    assert!(text.contains("stablehlo.constant dense<0xfff0000000000000> : tensor<f64>"));
    assert!(text.contains("stablehlo.constant dense<0x7ff0000000000000> : tensor<f64>"));
    assert_eq!(text.matches("stablehlo.multiply").count(), 3);
    assert!(text.contains("return %"));
    assert!(text.contains(": tensor<2xf64>, tensor<2xf64>, tensor<2xf64>"));
}

#[test]
fn lowers_f32_scalar_constant() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f32, 2.0])
        .unwrap();
    let scaled = x.scale_real(2.5).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&scaled], &[]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.constant dense<2.5e0> : tensor<f32>"));
    assert!(text.contains("stablehlo.multiply"));
}

#[test]
fn lowers_empty_output_program_to_unit_return() {
    // `GraphCompiler::compile` requires at least one output because it takes
    // the trace from the first value, so a zero-output program is built directly.
    let program = SemanticProgramBuilder::new().finish(&[]).unwrap();

    let module = lower_to_stablehlo(&program.program).unwrap();
    let text = module.as_str();

    assert!(text.contains("func.func @main() -> ()"));
    assert!(text.contains("    return\n"));
}

#[test]
fn lowers_sub_maximum_and_reduce_max_as_standard_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let difference = lhs.sub(&rhs).unwrap();
    let maximum = lhs.maximum(&rhs).unwrap();
    let reduced = lhs.reduce_max(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&difference, &maximum, &reduced], &[&lhs, &rhs])
        .unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.subtract %arg0, %arg1 : tensor<2x3xf64>"));
    assert!(text.contains("stablehlo.maximum %arg0, %arg1 : tensor<2x3xf64>"));
    // StableHLO `maximum` is IEEE-754 maximum and propagates NaN.
    assert!(!text.contains("stablehlo.compare"));
    assert!(!text.contains("stablehlo.select"));
    assert!(text.contains("stablehlo.constant dense<0xfff0000000000000> : tensor<f64>"));
    assert!(text.contains("applies stablehlo.maximum across dimensions = [0]"));
    assert!(text.contains(": (tensor<2x3xf64>, tensor<f64>) -> tensor<3xf64>"));
}

#[test]
fn lowers_f32_reduce_max_with_f32_negative_infinity_identity() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F32, &[2, 3]).unwrap();
    let y = x.reduce_max(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.constant dense<0xff800000> : tensor<f32>"));
    assert!(text.contains("applies stablehlo.maximum across dimensions = [0]"));
    assert!(text.contains(": (tensor<2x3xf32>, tensor<f32>) -> tensor<3xf32>"));
}

/// The native CPU backend rejects `reduce_max` over a zero-length axis, so the
/// lowering refuses it too instead of returning its `-inf` init.
#[test]
fn rejects_reduce_max_over_a_zero_length_axis() {
    for dtype in [DType::F32, DType::F64] {
        for (shape, axis) in [([0, 2], 0), ([2, 0], 1), ([0, 0], 0)] {
            let trace = TraceContext::new();
            let x = trace.input_concrete_shape(dtype, &shape).unwrap();
            let y = x.reduce_max(Some(&[axis])).unwrap();
            let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();

            let error = lower_to_stablehlo(program.program()).unwrap_err();

            assert_eq!(
                error.kind(),
                tenferro_tensor::ErrorKind::Validation(
                    tenferro_tensor::ValidationKind::InvalidArgument
                ),
                "{dtype:?} {shape:?}: {error}"
            );
            let message = format!("cannot reduce over zero-length axis {axis}");
            assert!(error.to_string().contains(&message), "{error}");
        }
    }
}

/// Only the reduced extent matters: an empty result over a non-empty axis lowers.
#[test]
fn lowers_reduce_max_with_a_zero_length_kept_axis() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 0]).unwrap();
    let y = x.reduce_max(Some(&[0])).unwrap();
    let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();

    assert!(module
        .as_str()
        .contains(": (tensor<2x0xf64>, tensor<f64>) -> tensor<0xf64>"));
}

/// Softmax along an empty axis is an empty tensor on CPU; its internal maximum
/// is not the user's `reduce_max` and must not be refused.
#[test]
fn lowers_softmax_along_a_zero_length_axis() {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[0, 3]).unwrap();
    let y = x.softmax(0).unwrap();
    let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();

    lower_to_stablehlo(program.program()).unwrap();
}

#[test]
fn lowers_stable_softmax_through_standard_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let y = x.softmax(0).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&x]).unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("applies stablehlo.maximum across dimensions = [0]"));
    assert!(text.contains("applies stablehlo.add across dimensions = [0]"));
    assert!(text.contains("stablehlo.maximum"));
    assert!(text.contains("stablehlo.subtract"));
    assert!(text.contains("stablehlo.exponential"));
    assert!(text.contains("stablehlo.divide"));
    assert!(text.contains("stablehlo.constant dense<0xfff0000000000000> : tensor<f64>"));
    assert!(text.contains(&format!(
        "stablehlo.constant dense<{:e}> : tensor<f64>",
        f64::MIN
    )));
    assert!(text.contains(&format!(
        "stablehlo.constant dense<{:e}> : tensor<f64>",
        f64::MIN_POSITIVE
    )));
}

/// The gradient of (log-)softmax records one `SoftmaxVjp` node and lowers through
/// standard ops; the masked form is refused at its `Bool` mask, before any op is emitted.
#[test]
fn lowers_softmax_vjp_through_standard_ops_and_refuses_masks() {
    use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec};

    let lower = |log: bool, masked: bool| {
        let mut builder = SemanticProgramBuilder::new();
        let mut inputs = Vec::new();
        for _ in 0..2 {
            inputs.push(add_input(&mut builder, DType::F64));
        }
        if masked {
            inputs.push(add_input(&mut builder, DType::Bool));
        }
        let op = CoreSemanticOp::SoftmaxVjp {
            axis: 1,
            log,
            masked,
        };
        let outputs = builder.add_op(op, &inputs).unwrap().to_vec();
        let program = builder.finish(&outputs).unwrap();
        lower_to_stablehlo(&program.program).map(|module| module.as_str().to_string())
    };
    fn add_input(
        builder: &mut SemanticProgramBuilder,
        dtype: DType,
    ) -> tenferro_runtime::program::ProgramValue {
        builder
            .input(ProgramInputSpec::new(dtype, vec![2.into(), 3.into()]))
            .unwrap()
    }

    let softmax = lower(false, false).unwrap();
    assert!(softmax.contains("applies stablehlo.add across dimensions = [1]"));
    assert_eq!(softmax.matches("stablehlo.multiply").count(), 2);
    assert_eq!(softmax.matches("stablehlo.subtract").count(), 1);
    assert!(!softmax.contains("stablehlo.exponential"));

    let log_softmax = lower(true, false).unwrap();
    assert!(log_softmax.contains("applies stablehlo.add across dimensions = [1]"));
    assert_eq!(log_softmax.matches("stablehlo.multiply").count(), 1);
    assert_eq!(log_softmax.matches("stablehlo.exponential").count(), 1);

    let masked = lower(false, true).unwrap_err();
    assert!(
        matches!(
            masked,
            tenferro_xla::Error::UnsupportedDType {
                dtype: DType::Bool,
                ..
            }
        ),
        "{masked:?}"
    );
}

/// The normalizations and their backward pass record `NormRow`-family nodes, some
/// with several outputs, and lower through standard ops.
#[test]
fn lowers_norms_and_their_gradients_through_standard_ops() {
    use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec};

    let lower = |op: CoreSemanticOp, shapes: &[&[usize]]| {
        let mut builder = SemanticProgramBuilder::new();
        let inputs: Vec<_> = shapes
            .iter()
            .map(|shape| {
                let shape = shape.iter().map(|&extent| extent.into());
                builder
                    .input(ProgramInputSpec::new(DType::F64, shape.collect::<Vec<_>>()))
                    .unwrap()
            })
            .collect();
        let outputs = builder.add_op(op, &inputs).unwrap().to_vec();
        let program = builder.finish(&outputs).unwrap();
        let text = lower_to_stablehlo(&program.program).unwrap();
        (outputs.len(), text.as_str().to_string())
    };
    let count = |text: &str, op: &str| text.matches(op).count();
    let (matrix, stat, param): (&[usize], &[usize], &[usize]) = (&[2, 3], &[2], &[3]);

    for center in [true, false] {
        let extra = usize::from(center);
        let op = CoreSemanticOp::NormRow {
            axis: 1,
            eps: 1e-5,
            center,
            weight: true,
            bias: true,
        };
        let (outputs, text) = lower(op, &[matrix, param, param]);
        assert_eq!(outputs, 2 + extra, "{text}");
        let sum = "applies stablehlo.add across dimensions = [1]";
        assert_eq!(count(&text, sum), 1 + extra, "{text}");
        assert_eq!(count(&text, "stablehlo.rsqrt"), 1, "{text}");
        assert_eq!(count(&text, "stablehlo.subtract"), extra, "{text}");
        assert!(text.contains("dense<1.0e-5>"), "{text}");

        let mut shapes = vec![matrix, matrix];
        shapes.extend(center.then_some(stat));
        shapes.push(stat);
        let op = CoreSemanticOp::NormRowVjpParams {
            axis: 1,
            center,
            weight: true,
            bias: true,
        };
        let (outputs, text) = lower(op, &shapes);
        assert_eq!(outputs, 2, "{text}");
        let sum = "applies stablehlo.add across dimensions = [0]";
        assert_eq!(count(&text, sum), 2, "{text}");

        shapes.push(param);
        let op = CoreSemanticOp::NormRowVjpInput {
            axis: 1,
            center,
            weight: true,
        };
        let (outputs, text) = lower(op, &shapes);
        assert_eq!(outputs, 1, "{text}");
        let sum = "applies stablehlo.add across dimensions = [1]";
        assert_eq!(count(&text, sum), 1 + extra, "{text}");
        assert_eq!(count(&text, "stablehlo.subtract"), 1 + 2 * extra, "{text}");
    }

    // A vector has one row: its parameter gradients are elementwise.
    let vector: &[usize] = &[3];
    let op = CoreSemanticOp::NormRowVjpParams {
        axis: 0,
        center: false,
        weight: true,
        bias: false,
    };
    let (_, text) = lower(op, &[vector, vector, &[]]);
    assert!(!text.contains("stablehlo.reduce"), "{text}");
}

#[test]
fn rejects_negative_rms_norm_epsilon_from_semantic_builder() {
    use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec};

    let mut builder = SemanticProgramBuilder::new();
    let x = builder
        .input(ProgramInputSpec::new(DType::F64, [2usize.into()]))
        .unwrap();
    let outputs = builder
        .add_op(
            CoreSemanticOp::NormRow {
                axis: 0,
                eps: -1.0,
                center: false,
                weight: false,
                bias: false,
            },
            &[x],
        )
        .unwrap();
    let program = builder.finish(&outputs).unwrap();
    assert!(matches!(
        lower_to_stablehlo(&program.program),
        Err(tenferro_xla::Error::InvalidProgram { message })
            if message.contains("eps must be finite and non-negative")
    ));
}

#[test]
fn lowers_empty_norm_axis_to_zero_statistics() {
    use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec};

    for (shape, axis, tensor_ty) in [([0, 2], 0, "0x2"), ([2, 0], 1, "2x0")] {
        for center in [true, false] {
            let mut builder = SemanticProgramBuilder::new();
            let shape = shape.map(|extent: usize| extent.into());
            let x = builder
                .input(ProgramInputSpec::new(DType::F32, shape.to_vec()))
                .unwrap();
            let outputs = builder
                .add_op(
                    CoreSemanticOp::NormRow {
                        axis,
                        eps: 1e-5,
                        center,
                        weight: false,
                        bias: false,
                    },
                    &[x],
                )
                .unwrap()
                .to_vec();
            let program = builder.finish(&outputs).unwrap();
            let module = lower_to_stablehlo(&program.program).unwrap();
            let text = module.as_str();

            // Follow the returned statistics back to the broadcast of +0,
            // matching the CPU and composite empty-axis contract.
            let constant = text
                .lines()
                .find_map(|line| {
                    line.trim()
                        .strip_suffix(" = stablehlo.constant dense<0.0e0> : tensor<f32>")
                })
                .unwrap_or_else(|| panic!("missing zero statistic:\n{text}"));
            let broadcast = format!(" = stablehlo.broadcast_in_dim {constant}, dims = [] : (tensor<f32>) -> tensor<2xf32>");
            let stat = text
                .lines()
                .find_map(|line| line.trim().strip_suffix(&broadcast))
                .unwrap_or_else(|| panic!("missing row statistic broadcast:\n{text}"));
            let mut names = format!("%arg0, {stat}");
            let mut types = format!("tensor<{tensor_ty}xf32>, tensor<2xf32>");
            if center {
                names.push_str(&format!(", {stat}"));
                types.push_str(", tensor<2xf32>");
            }
            assert!(
                text.lines()
                    .any(|line| line.trim() == format!("return {names} : {types}")),
                "{text}"
            );

            // The empty-axis input VJP is the dy passthrough, for both norms.
            let mut builder = SemanticProgramBuilder::new();
            let x = builder
                .input(ProgramInputSpec::new(DType::F32, shape.to_vec()))
                .unwrap();
            let dy = builder
                .input(ProgramInputSpec::new(DType::F32, shape.to_vec()))
                .unwrap();
            let reduced: Vec<_> = if axis == 0 {
                vec![shape[1].clone()]
            } else {
                vec![shape[0].clone()]
            };
            let mut inputs = vec![x, dy];
            if center {
                inputs.push(
                    builder
                        .input(ProgramInputSpec::new(DType::F32, reduced.clone()))
                        .unwrap(),
                );
            }
            inputs.push(
                builder
                    .input(ProgramInputSpec::new(DType::F32, reduced))
                    .unwrap(),
            );
            let outputs = builder
                .add_op(
                    CoreSemanticOp::NormRowVjpInput {
                        axis,
                        center,
                        weight: false,
                    },
                    &inputs,
                )
                .unwrap()
                .to_vec();
            let program = builder.finish(&outputs).unwrap();
            let module = lower_to_stablehlo(&program.program).unwrap();
            let text = module.as_str();
            assert!(
                text.lines()
                    .any(|line| line.trim() == format!("return %arg1 : tensor<{tensor_ty}xf32>")),
                "{text}"
            );
            assert!(!text.contains("stablehlo.subtract"), "{text}");
        }
    }
}

#[test]
fn lowers_sigmoid_silu_and_gelu_tanh_as_single_semantic_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let sigmoid = x.sigmoid().unwrap();
    let silu = x.silu().unwrap();
    let gelu_tanh = x.gelu_tanh().unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&sigmoid, &silu, &gelu_tanh], &[&x])
        .unwrap();

    let module = lower_to_stablehlo(program.program()).unwrap();
    let text = module.as_str();

    assert!(text.contains("stablehlo.logistic %arg0 : tensor<3xf64>"));
    assert!(text.contains("stablehlo.tanh"));
    // The tanh-approximation constants are emitted at full f64 precision.
    assert!(text.contains(&format!(
        "dense<{:e}>",
        std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2
    )));
    assert!(text.contains("dense<4.4715e-2> : tensor<3xf64>"));
    // The StableHLO parser needs a decimal point in a float literal (`1.0e0`, not `1e0`).
    for literal in text.split("dense<").skip(1) {
        let (literal, _) = literal.split_once('>').unwrap();
        assert!(
            literal.contains('.'),
            "unparsable literal {literal} in:\n{text}"
        );
    }
    assert!(text.contains("dense<1.0e0> : tensor<3xf64>"));
    assert!(text.contains("dense<5.0e-1> : tensor<3xf64>"));
    // No compare/select: the activations are not decomposed by the trace.
    assert!(!text.contains("stablehlo.compare"));
    assert!(!text.contains("stablehlo.select"));
}

#[test]
fn lowers_log_softmax_layer_norm_and_rms_norm_through_standard_ops() {
    let trace = tenferro_runtime::TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[2, 3]).unwrap();
    let log_sm = x.log_softmax(0).unwrap();
    let ln = x.layer_norm(0, None, None, 1e-5).unwrap();
    let rn = x.rms_norm(0, None, None, 1e-6).unwrap();
    let mut compiler = GraphCompiler::new();

    let log_sm_module =
        lower_to_stablehlo(compiler.compile(&[&log_sm], &[&x]).unwrap().program()).unwrap();
    let log_sm_text = log_sm_module.as_str();
    assert!(log_sm_text.contains("applies stablehlo.maximum across dimensions = [0]"));
    assert!(log_sm_text.contains("stablehlo.log"));
    assert_eq!(log_sm_text.matches("stablehlo.subtract").count(), 2);

    let ln_module = lower_to_stablehlo(compiler.compile(&[&ln], &[&x]).unwrap().program()).unwrap();
    let ln_text = ln_module.as_str();
    assert_eq!(
        ln_text
            .matches("applies stablehlo.add across dimensions = [0]")
            .count(),
        2
    );
    assert!(ln_text.contains("stablehlo.subtract"));
    assert!(ln_text.contains("stablehlo.rsqrt"));

    let rn_module = lower_to_stablehlo(compiler.compile(&[&rn], &[&x]).unwrap().program()).unwrap();
    let rn_text = rn_module.as_str();
    assert_eq!(
        rn_text
            .matches("applies stablehlo.add across dimensions = [0]")
            .count(),
        1
    );
    assert!(rn_text.contains("stablehlo.rsqrt"));
    assert!(!rn_text.contains("stablehlo.subtract"));
}
