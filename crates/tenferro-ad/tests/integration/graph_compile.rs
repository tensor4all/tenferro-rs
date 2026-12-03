use tenferro_ops::{dim_expr::DimExpr, shape_extent::ShapeExtent};
use tenferro_runtime::{CompilerOptions, OptimizerConfig, TraceContext};
use tenferro_runtime::{DType, GraphCompiler};

#[test]
fn graph_compiler_compiles_without_backend() {
    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let y = (&x + &x).unwrap();

    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&y).unwrap();

    assert_eq!(program.input_count(), 1);
    assert_eq!(program.output_count(), 1);
}

#[test]
fn graph_compiler_default_inputs_use_concrete_extent_identity() {
    let trace = TraceContext::new();
    let x2 = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let y2 = (&x2 + &x2).unwrap();
    let x3 = trace
        .from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0])
        .unwrap();
    let y3 = (&x3 + &x3).unwrap();

    let mut compiler = GraphCompiler::new();
    let program2 = compiler.compile(&y2).unwrap();
    let program3 = compiler.compile(&y3).unwrap();

    assert_ne!(
        program2.program().semantic_fingerprint(),
        program3.program().semantic_fingerprint()
    );
    assert!(!program2.program().semantic_eq(program3.program()));

    let input = program2.program().inputs()[0];
    let metadata = program2.program().value_metadata(input).unwrap();
    assert_eq!(metadata.shape(), &[ShapeExtent::Exact(DimExpr::Const(2))]);
    let input = program3.program().inputs()[0];
    let metadata = program3.program().value_metadata(input).unwrap();
    assert_eq!(metadata.shape(), &[ShapeExtent::Exact(DimExpr::Const(3))]);
    assert_eq!(program2.bindings().iter().next().unwrap().1.shape(), &[2]);
    assert_eq!(program3.bindings().iter().next().unwrap().1.shape(), &[3]);
}

#[test]
fn graph_compiler_validates_placeholder_specs() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = (&x + &x).unwrap();

    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile_with_input_specs(&y, &[(&x, DType::F64, &[3])])
        .unwrap();

    assert_eq!(program.input_count(), 1);
    let input = program.program().inputs()[0];
    let metadata = program.program().value_metadata(input).unwrap();
    assert_eq!(metadata.shape(), &[ShapeExtent::Exact(DimExpr::Const(3))]);

    let err = compiler
        .compile_with_input_specs(&y, &[(&x, DType::F32, &[3])])
        .unwrap_err();
    assert!(format!("{err}").contains("dtype"));

    let z = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let err = compiler
        .compile_with_input_specs(&z.neg().unwrap(), &[(&z, DType::F64, &[2])])
        .unwrap_err();
    assert!(format!("{err}").contains("shape"));
}

#[test]
fn graph_program_input_accessors_report_compiled_contract() {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1).unwrap();
    let y = x.neg().unwrap();

    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile_with_input_specs(&y, &[(&x, DType::F64, &[4])])
        .unwrap();
    let program = std::hint::black_box(program);
    let input = std::hint::black_box(program.program().inputs()[0]);
    let metadata = program.program().value_metadata(input).unwrap();

    assert_eq!(std::hint::black_box(&program).input_count(), 1);
    assert_eq!(std::hint::black_box(&program).output_count(), 1);
    assert_eq!(metadata.dtype(), DType::F64);
    assert_eq!(metadata.shape(), &[ShapeExtent::Exact(DimExpr::Const(4))]);
}

#[test]
fn graph_compiler_compiler_options_setter_updates_options() {
    let trace = TraceContext::new();
    let mut compiler = GraphCompiler::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let _ = compiler.compile(&x.neg().unwrap()).unwrap();

    let options = CompilerOptions {
        optimizer: OptimizerConfig {
            dot_decomposer: true,
            ..OptimizerConfig::default()
        },
    };
    compiler.set_compiler_options(options);

    assert_eq!(compiler.compiler_options(), options);
}

#[test]
fn graph_compiler_compile_many_returns_multi_output_program() {
    let trace = TraceContext::new();
    let x = trace
        .from_vec_col_major(vec![2], vec![1.0_f64, 2.0])
        .unwrap();
    let y = (&x + &x).unwrap();
    let z = x.neg().unwrap();

    let mut compiler = GraphCompiler::new();
    let program = compiler.compile_many(&[&y, &z]).unwrap();

    assert_eq!(program.input_count(), 1);
    assert_eq!(program.output_count(), 2);
}

#[test]
fn compile_with_inputs_puts_loss_and_gradients_in_one_program_with_parameters_first() {
    use tenferro_ad::TracedTensorAdExt;
    use tenferro_runtime::Tensor;

    let trace = TraceContext::new();
    // Data first in the context, parameters first in the program.
    let x = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let t = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let w = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let b = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    let residual = (&(&(&w * &x).unwrap() + &b).unwrap() - &t).unwrap();
    let loss = (&residual * &residual).unwrap().reduce_sum(None).unwrap();
    let (loss, grads) = loss.value_and_grad(&[&w, &b]).unwrap();
    let (gw, gb) = (grads[0].clone().unwrap(), grads[1].clone().unwrap());

    let program = GraphCompiler::new()
        .compile_with_inputs(&[&loss, &gw, &gb], &[&w, &b, &x, &t])
        .unwrap();
    let values = [[1.0, 2.0], [0.5, 0.5], [3.0, 4.0], [1.0, 1.0]]
        .map(|v| Tensor::from_vec_col_major(vec![2], v.to_vec()).unwrap());
    let outputs = crate::support::run_on_cpu(
        &crate::support::cpu_runtime(),
        &program,
        &values.iter().collect::<Vec<_>>(),
    )
    .unwrap();
    // residual = w x + b - t = [2.5, 7.5]; loss = Σ r², ∂w = 2 r x, ∂b = 2 r.
    let got: Vec<Vec<f64>> = outputs
        .iter()
        .map(|o| o.as_slice::<f64>().unwrap().to_vec())
        .collect();
    assert_eq!(got, [vec![62.5], vec![15.0, 60.0], vec![5.0, 15.0]]);
}

/// #2789: a data-less placeholder cotangent is the seed itself and keeps its key,
/// so the compiled program has exactly the placeholders and no hidden seed slot.
#[test]
fn vjp_many_with_a_placeholder_seed_compiles_once_and_reruns_with_new_seeds() {
    use tenferro_runtime::Tensor;

    let ad = tenferro_ad::AdContext::builder().build().unwrap();
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let w = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let seed = trace.input_concrete_shape(DType::F64, &[]).unwrap();
    let out = (&x * &w).unwrap().reduce_sum(None).unwrap();
    let grads = ad.vjp_many(&out, &[&x, &w], &seed).unwrap();
    let (gx, gw) = (grads[0].clone().unwrap(), grads[1].clone().unwrap());

    let program = GraphCompiler::new()
        .compile_with_inputs(&[&gx, &gw], &[&x, &w, &seed])
        .unwrap();
    assert_eq!(
        program.input_count(),
        3,
        "inputs are the placeholders, no hidden seed"
    );

    let xs = Tensor::from_vec_col_major(vec![3], vec![1.0_f64, 2.0, 3.0]).unwrap();
    let ws = Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).unwrap();
    let runtime = crate::support::cpu_runtime();
    for scale in [1.0_f64, 2.5] {
        let seed_value = Tensor::from_vec_col_major(Vec::<usize>::new(), vec![scale]).unwrap();
        let outputs =
            crate::support::run_on_cpu(&runtime, &program, &[&xs, &ws, &seed_value]).unwrap();
        // d(sum(x w))/dx = seed * w, d/dw = seed * x.
        assert_eq!(
            outputs[0].as_slice::<f64>().unwrap(),
            [4.0 * scale, 5.0 * scale, 6.0 * scale]
        );
        assert_eq!(
            outputs[1].as_slice::<f64>().unwrap(),
            [scale, 2.0 * scale, 3.0 * scale]
        );
    }
}

/// #2789: the same rule holds for a forward-mode tangent, so the JVP program
/// names the tangent placeholder and reruns with new tangent values.
#[test]
fn jvp_with_a_placeholder_tangent_compiles_once_and_reruns_with_new_tangents() {
    use tenferro_runtime::Tensor;

    let ad = tenferro_ad::AdContext::builder().build().unwrap();
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let w = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let tangent = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let out = (&x * &w).unwrap().reduce_sum(None).unwrap();
    let dx = ad.jvp(&out, &x, &tangent).unwrap();

    // The output tangent is sum(tangent * w), so these two placeholders are read.
    let program = GraphCompiler::new()
        .compile_with_inputs(&[&dx], &[&w, &tangent])
        .unwrap();
    assert_eq!(
        program.input_count(),
        2,
        "inputs are the placeholders, no hidden tangent"
    );

    let ws = Tensor::from_vec_col_major(vec![3], vec![4.0_f64, 5.0, 6.0]).unwrap();
    let runtime = crate::support::cpu_runtime();
    for scale in [1.0_f64, 2.5] {
        let tangent_value =
            Tensor::from_vec_col_major(vec![3], vec![scale, -scale, 0.5 * scale]).unwrap();
        let outputs =
            crate::support::run_on_cpu(&runtime, &program, &[&ws, &tangent_value]).unwrap();
        // Forward mode maps the output, so the tangent is sum(tangent * w).
        assert_eq!(outputs[0].as_slice::<f64>().unwrap(), [2.0 * scale]);
    }
}

#[test]
fn vjp_many_rejects_a_cotangent_that_is_neither_data_nor_a_placeholder() {
    let ad = tenferro_ad::AdContext::builder().build().unwrap();
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let out = (&x * &x).unwrap().reduce_sum(None).unwrap();
    // A derived value is not an input: it has no key to keep.
    let derived = x.neg().unwrap().reduce_sum(None).unwrap();
    assert!(ad.vjp_many(&out, &[&x], &derived).is_err());
    // A placeholder of the wrong shape is rejected.
    let wrong = trace.input_concrete_shape(DType::F64, &[2]).unwrap();
    assert!(ad.vjp_many(&out, &[&x], &wrong).is_err());
}
