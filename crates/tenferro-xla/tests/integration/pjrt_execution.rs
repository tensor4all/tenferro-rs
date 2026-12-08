#![cfg(feature = "pjrt")]

use std::sync::MutexGuard;

use tenferro_einsum::TracedEinsumOps;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec};
use tenferro_runtime::{CompiledGraph, DType, GraphCompiler, TraceContext};
use tenferro_tensor::Tensor;
use tenferro_xla::{lower_compiled_to_stablehlo, XlaExecutor, TENFERRO_PJRT_PLUGIN_ENV};

#[test]
fn pjrt_programs_lower_to_stablehlo_without_plugin() {
    let phase_one = compile_phase_one_elementwise();
    let phase_one_module = lower_compiled_to_stablehlo(&phase_one).unwrap();
    assert!(phase_one_module
        .as_str()
        .contains("func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32>"));

    let einsum = compile_nary_einsum(false);
    let einsum_module = lower_compiled_to_stablehlo(&einsum).unwrap();
    assert!(einsum_module.as_str().contains("stablehlo.dot_general"));

    let einsum_post = compile_nary_einsum(true);
    let einsum_post_module = lower_compiled_to_stablehlo(&einsum_post).unwrap();
    assert!(einsum_post_module
        .as_str()
        .contains("stablehlo.exponential"));
}

#[test]
fn pjrt_executes_phase_one_elementwise_from_rust_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_phase_one_elementwise();
    let input_values = vec![-1.0_f32, 0.25, 0.5, 1.25];
    let input = Tensor::from_vec_col_major(vec![4], input_values.clone()).unwrap();
    let output = executor
        .run_compiled_with_inputs(&program, &[&input])
        .unwrap();

    let expected = input_values
        .into_iter()
        .map(|x| {
            let positive = x.abs().exp();
            let analytic = positive.ln().sqrt().sqrt().recip().exp_m1().ln_1p();
            let trig = positive.sin().cos().tanh();
            ((analytic + trig) / positive).abs().powf(positive)
        })
        .collect::<Vec<_>>();
    assert_close_f32(output.as_slice::<f32>().unwrap(), &expected, 1.0e-4);
}

#[test]
fn pjrt_executes_nary_einsum_from_rust_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_nary_einsum(false);

    let lhs_values = vec![1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0];
    let mid_values = vec![
        1.0_f32, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 4.0, 8.0, 12.0,
    ];
    let rhs_values = vec![1.0_f32, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0];
    let lhs_input = Tensor::from_vec_col_major(vec![2, 3], lhs_values.clone()).unwrap();
    let mid_input = Tensor::from_vec_col_major(vec![3, 4], mid_values.clone()).unwrap();
    let rhs_input = Tensor::from_vec_col_major(vec![4, 2], rhs_values.clone()).unwrap();

    let output = executor
        .run_compiled_with_inputs(&program, &[&lhs_input, &mid_input, &rhs_input])
        .unwrap();
    let expected = expected_ij_jk_kl_to_il(&lhs_values, &mid_values, &rhs_values);
    assert_eq!(output.shape(), &[2, 2]);
    assert_close_f32(output.as_slice::<f32>().unwrap(), &expected, 1.0e-4);
}

#[test]
fn pjrt_executes_nary_einsum_plus_elementwise_from_rust_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_nary_einsum(true);

    let lhs_values = vec![1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0];
    let mid_values = vec![
        1.0_f32, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0, 4.0, 8.0, 12.0,
    ];
    let rhs_values = vec![1.0_f32, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0];
    let lhs_input = Tensor::from_vec_col_major(vec![2, 3], lhs_values.clone()).unwrap();
    let mid_input = Tensor::from_vec_col_major(vec![3, 4], mid_values.clone()).unwrap();
    let rhs_input = Tensor::from_vec_col_major(vec![4, 2], rhs_values.clone()).unwrap();

    let output = executor
        .run_compiled_with_inputs(&program, &[&lhs_input, &mid_input, &rhs_input])
        .unwrap();
    let expected = expected_ij_jk_kl_to_il(&lhs_values, &mid_values, &rhs_values)
        .into_iter()
        .map(|value| value.abs().sqrt().ln_1p().exp())
        .collect::<Vec<_>>();
    assert_eq!(output.shape(), &[2, 2]);
    assert_close_f32(output.as_slice::<f32>().unwrap(), &expected, 1.0e-3);
}

fn compile_phase_one_elementwise() -> CompiledGraph {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F32, &[4]).unwrap();
    let positive = x.abs().unwrap().exp().unwrap();
    let analytic = positive
        .log()
        .unwrap()
        .sqrt()
        .unwrap()
        .rsqrt()
        .unwrap()
        .expm1()
        .unwrap()
        .log1p()
        .unwrap();
    let trig = positive.sin().unwrap().cos().unwrap().tanh().unwrap();
    let combined = (&analytic + &trig).unwrap();
    let divided = combined.div(&positive).unwrap();
    let y = divided.abs().unwrap().pow(&positive).unwrap();

    let mut compiler = GraphCompiler::new();
    compiler.compile(&[&y], &[&x]).unwrap()
}

fn compile_nary_einsum(postprocess: bool) -> CompiledGraph {
    let trace = TraceContext::new();
    let inputs = [[2, 3], [3, 4], [4, 2]].map(|shape| {
        trace
            .input(ProgramInputSpec::new(
                DType::F32,
                DimExpr::from_concrete(&shape),
            ))
            .unwrap()
    });
    let inputs = inputs.map(|value| trace.derive_tensor(value).unwrap());
    let mut output = trace
        .einsum(&[&inputs[0], &inputs[1], &inputs[2]], "ij,jk,kl->il")
        .unwrap()
        .trace_value();
    if postprocess {
        for op in [
            CoreSemanticOp::Abs,
            CoreSemanticOp::Sqrt,
            CoreSemanticOp::Log1p,
            CoreSemanticOp::Exp,
        ] {
            output = trace.add_op(op, &[output]).unwrap()[0];
        }
    }
    let graph = trace.finish(&[output]).unwrap();
    GraphCompiler::new().compile_traced_graph(&graph).unwrap()
}

fn configured_executor() -> Option<(MutexGuard<'static, ()>, XlaExecutor)> {
    let guard = super::pjrt_env_lock();
    if std::env::var_os(TENFERRO_PJRT_PLUGIN_ENV).is_none_or(|path| path.is_empty()) {
        assert!(
            std::env::var_os("TENFERRO_REQUIRE_GPU").is_none(),
            "required PJRT execution needs {TENFERRO_PJRT_PLUGIN_ENV}"
        );
        eprintln!("skipping PJRT execution check; set {TENFERRO_PJRT_PLUGIN_ENV}");
        return None;
    }
    Some((guard, XlaExecutor::from_env().unwrap()))
}

fn expected_ij_jk_kl_to_il(lhs: &[f32], mid: &[f32], rhs: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; 4];
    for i in 0..2 {
        for l in 0..2 {
            let mut sum = 0.0_f32;
            for j in 0..3 {
                for k in 0..4 {
                    let lhs_ij = lhs[i + 2 * j];
                    let mid_jk = mid[j + 3 * k];
                    let rhs_kl = rhs[k + 4 * l];
                    sum += lhs_ij * mid_jk * rhs_kl;
                }
            }
            out[i + 2 * l] = sum;
        }
    }
    out
}

fn assert_close_f32(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let residual = (actual - expected).abs();
        assert!(
            residual <= tolerance,
            "value {index} differs: actual={actual}, expected={expected}, residual={residual}"
        );
    }
}
