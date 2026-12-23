#![cfg(feature = "pjrt")]

use std::sync::MutexGuard;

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

    let matmul = compile_chained_matmul(false);
    let matmul_module = lower_compiled_to_stablehlo(&matmul).unwrap();
    assert!(matmul_module.as_str().contains("stablehlo.dot_general"));

    let matmul_post = compile_chained_matmul(true);
    let matmul_post_module = lower_compiled_to_stablehlo(&matmul_post).unwrap();
    assert!(matmul_post_module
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
fn pjrt_executes_maximum_and_stable_softmax_nan_cases_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let max_program = compile_maximum();
    let lhs =
        Tensor::from_vec_col_major(vec![4], vec![f32::NAN, 1.0, 2.0, f32::NEG_INFINITY]).unwrap();
    let rhs =
        Tensor::from_vec_col_major(vec![4], vec![1.0, f32::NAN, 2.0, f32::NEG_INFINITY]).unwrap();
    for (first, second) in [(&lhs, &rhs), (&rhs, &lhs)] {
        let output = executor
            .run_compiled_with_inputs(&max_program, &[first, second])
            .unwrap();
        let values = output.as_slice::<f32>().unwrap();
        assert!(values[0].is_nan());
        assert!(values[1].is_nan());
        assert_eq!(values[2], 2.0);
        assert_eq!(values[3], f32::NEG_INFINITY);
    }

    let softmax_program = compile_softmax_axis0();
    let input = Tensor::from_vec_col_major(
        vec![2, 4],
        vec![
            1000.0_f32,
            1000.0,
            1.0,
            2.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.0,
        ],
    )
    .unwrap();
    let output = executor
        .run_compiled_with_inputs(&softmax_program, &[&input])
        .unwrap();
    let values = output.as_slice::<f32>().unwrap();
    assert_eq!(values[0], 0.5);
    assert_eq!(values[1], 0.5);
    let e1 = 1.0_f32.exp();
    let e2 = 2.0_f32.exp();
    let expected = [e1 / (e1 + e2), e2 / (e1 + e2)];
    assert!((values[2] - expected[0]).abs() < 1.0e-6);
    assert!((values[3] - expected[1]).abs() < 1.0e-6);
    assert_eq!(values[4], 0.0);
    assert_eq!(values[5], 0.0);
    assert!(values[6].is_nan());
    assert!(values[7].is_nan());

    let reduce_max_program = compile_reduce_max_axis0();
    let reduce_out = executor
        .run_compiled_with_inputs(&reduce_max_program, &[&input])
        .unwrap();
    let reduced = reduce_out.as_slice::<f32>().unwrap();
    assert_eq!(reduced[0], 1000.0);
    assert_eq!(reduced[1], 2.0);
    assert_eq!(reduced[2], f32::NEG_INFINITY);
    assert!(reduced[3].is_nan());
}

/// Every lane is all-NaN, so the `-inf` init is the only non-NaN operand the
/// reducer sees and must not win.
#[test]
fn pjrt_executes_reduce_max_of_all_nan_lanes_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    for dtype in [DType::F32, DType::F64] {
        let trace = TraceContext::new();
        let x = trace.input_concrete_shape(dtype, &[2, 2]).unwrap();
        let y = x.reduce_max(Some(&[0])).unwrap();
        let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();
        let input = match dtype {
            DType::F32 => Tensor::from_vec_col_major(vec![2, 2], vec![f32::NAN; 4]).unwrap(),
            _ => Tensor::from_vec_col_major(vec![2, 2], vec![f64::NAN; 4]).unwrap(),
        };

        let output = executor
            .run_compiled_with_inputs(&program, &[&input])
            .unwrap();

        match dtype {
            DType::F32 => assert!(output.as_slice::<f32>().unwrap().iter().all(|v| v.is_nan())),
            _ => assert!(output.as_slice::<f64>().unwrap().iter().all(|v| v.is_nan())),
        }
        assert_eq!(output.shape(), &[2]);
    }
}

#[test]
fn pjrt_compiled_executable_runs_repeatedly_without_recompiling_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_softmax_axis0();
    let mut executable = executor.compile_compiled(&program).unwrap();
    assert!(executable
        .stablehlo()
        .as_str()
        .contains("applies stablehlo.maximum across dimensions = [0]"));

    let first_input =
        Tensor::from_vec_col_major(vec![2, 4], vec![0.0_f32, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
            .unwrap();
    let first_out = executable.run(&[&first_input]).unwrap();
    assert_close_f32(first_out.as_slice::<f32>().unwrap(), &[0.5; 8], 1.0e-6);

    let second_input = Tensor::from_vec_col_major(
        vec![2, 4],
        vec![
            100.0_f32,
            100.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.0,
            0.0,
            0.0,
        ],
    )
    .unwrap();
    let second_out = executable.run(&[&second_input]).unwrap();
    let values = second_out.as_slice::<f32>().unwrap();
    assert_eq!(values[0], 0.5);
    assert_eq!(values[1], 0.5);
    assert_eq!(values[2], 0.0);
    assert_eq!(values[3], 0.0);
    assert!(values[4].is_nan());
    assert!(values[5].is_nan());
    assert_eq!(values[6], 0.5);
    assert_eq!(values[7], 0.5);
}

/// PJRT hands the module text to XLA's StableHLO parser, so this also parses the
/// scalar constants of the `gelu_tanh` lowering.
#[test]
fn pjrt_parses_and_executes_gelu_tanh_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_gelu_tanh();
    let input = Tensor::from_vec_col_major(vec![3], vec![-1.0_f64, 0.0, 2.0]).unwrap();
    let output = executor
        .run_compiled_with_inputs(&program, &[&input])
        .unwrap();

    // 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    let expected = [-1.0_f64, 0.0, 2.0].map(|x| {
        let scale = (2.0 / std::f64::consts::PI).sqrt();
        0.5 * x * (1.0 + (scale * (x + 0.044_715 * x * x * x)).tanh())
    });
    for (&actual, expected) in output.as_slice::<f64>().unwrap().iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1.0e-12,
            "gelu_tanh: actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn pjrt_executes_chained_matmul_from_rust_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_chained_matmul(false);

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
fn pjrt_executes_chained_matmul_plus_elementwise_from_rust_when_configured() {
    let Some((_guard, executor)) = configured_executor() else {
        return;
    };

    let program = compile_chained_matmul(true);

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

fn compile_gelu_tanh() -> CompiledGraph {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[3]).unwrap();
    let y = x.gelu_tanh().unwrap();
    let mut compiler = GraphCompiler::new();
    compiler.compile(&[&y], &[&x]).unwrap()
}

fn compile_maximum() -> CompiledGraph {
    let trace = TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F32, &[4]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F32, &[4]).unwrap();
    let y = lhs.maximum(&rhs).unwrap();
    let mut compiler = GraphCompiler::new();
    compiler.compile(&[&y], &[&lhs, &rhs]).unwrap()
}

fn compile_softmax_axis0() -> CompiledGraph {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F32, &[2, 4]).unwrap();
    let y = x.softmax(0).unwrap();
    let mut compiler = GraphCompiler::new();
    compiler.compile(&[&y], &[&x]).unwrap()
}

fn compile_reduce_max_axis0() -> CompiledGraph {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F32, &[2, 4]).unwrap();
    let y = x.reduce_max(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    compiler.compile(&[&y], &[&x]).unwrap()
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

fn compile_chained_matmul(postprocess: bool) -> CompiledGraph {
    let trace = TraceContext::new();
    let [lhs, mid, rhs] = [[2, 3], [3, 4], [4, 2]]
        .map(|shape| trace.input_concrete_shape(DType::F32, &shape).unwrap());
    let mut output = lhs.matmul(&mid).unwrap().matmul(&rhs).unwrap();
    if postprocess {
        output = output
            .abs()
            .unwrap()
            .sqrt()
            .unwrap()
            .log1p()
            .unwrap()
            .exp()
            .unwrap();
    }
    let mut compiler = GraphCompiler::new();
    compiler.compile(&[&output], &[&lhs, &mid, &rhs]).unwrap()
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
