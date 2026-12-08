use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use tenferro_einsum::TracedEinsumOps;

use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::ProgramInputSpec;
use tenferro_runtime::{DType, DotGeneralConfig, GraphCompiler, TraceContext};
use tenferro_xla::lower_to_stablehlo;

const RUN_HLO_MODULE_ENV: &str = "TENFERRO_XLA_RUN_HLO_MODULE";
const RUN_HLO_PLATFORM_ENV: &str = "TENFERRO_XLA_RUN_HLO_PLATFORM";

#[test]
fn xla_tool_modules_lower_to_stablehlo_without_tool() {
    let dot_add_reduce = stablehlo_dot_add_reduce_module();
    assert!(dot_add_reduce
        .as_str()
        .contains("func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>)"));

    let nary_einsum = stablehlo_nary_einsum_module();
    assert_eq!(
        nary_einsum
            .as_str()
            .matches("stablehlo.dot_general")
            .count(),
        2
    );

    let phase_one = stablehlo_phase_one_elementwise_module();
    assert!(phase_one
        .as_str()
        .contains("func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32>"));
}

#[test]
fn generated_stablehlo_executes_with_xla_run_hlo_module_when_configured() {
    let Some(config) = XlaToolConfig::from_env() else {
        return;
    };
    let module = stablehlo_dot_add_reduce_module();

    run_hlo_module(&config, "tenferro-xla-dot-add-reduce", &module);
}

#[test]
fn nary_einsum_extension_stablehlo_executes_with_xla_run_hlo_module_when_configured() {
    let Some(config) = XlaToolConfig::from_env() else {
        return;
    };
    let module = stablehlo_nary_einsum_module();
    let text = module.as_str();
    assert_eq!(text.matches("stablehlo.dot_general").count(), 2);
    assert!(!text.contains("tenferro.einsum"));

    run_hlo_module(&config, "tenferro-xla-nary-einsum", &module);
}

#[test]
fn phase_one_elementwise_stablehlo_executes_with_xla_run_hlo_module_when_configured() {
    let Some(config) = XlaToolConfig::from_env() else {
        return;
    };
    let module = stablehlo_phase_one_elementwise_module();
    let text = module.as_str();
    for op in [
        "stablehlo.abs",
        "stablehlo.exponential",
        "stablehlo.log",
        "stablehlo.sine",
        "stablehlo.cosine",
        "stablehlo.tanh",
        "stablehlo.sqrt",
        "stablehlo.rsqrt",
        "stablehlo.exponential_minus_one",
        "stablehlo.log_plus_one",
        "stablehlo.divide",
        "stablehlo.power",
    ] {
        assert!(text.contains(op), "StableHLO did not contain {op}:\n{text}");
    }

    run_hlo_module(&config, "tenferro-xla-phase-one-elementwise", &module);
}

struct XlaToolConfig {
    run_hlo_module: PathBuf,
    platform: String,
}

impl XlaToolConfig {
    fn from_env() -> Option<Self> {
        let Some(run_hlo_module) = std::env::var_os(RUN_HLO_MODULE_ENV).map(PathBuf::from) else {
            eprintln!("skipping XLA execution check; set {RUN_HLO_MODULE_ENV} to run_hlo_module");
            return None;
        };
        let platform = std::env::var(RUN_HLO_PLATFORM_ENV).unwrap_or_else(|_| "Host".to_string());
        Some(Self {
            run_hlo_module,
            platform,
        })
    }
}

fn run_hlo_module(config: &XlaToolConfig, prefix: &str, module: &tenferro_xla::StableHloModule) {
    let module_path = write_temp_stablehlo(prefix, module.as_str());

    let output = Command::new(&config.run_hlo_module)
        .arg(&module_path)
        .arg("--input_format=stablehlo")
        .arg(format!("--platform={}", config.platform))
        .arg("--iterations=1")
        .output()
        .unwrap_or_else(|err| panic!("failed to run {:?}: {err}", config.run_hlo_module));

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "run_hlo_module failed with status {:?}\nstdout:\n{}\nstderr:\n{}\nStableHLO:\n{}",
        output.status,
        stdout,
        stderr,
        module.as_str()
    );
    assert!(
        stderr.contains("Results on") || stderr.contains("Skipping reference runner"),
        "run_hlo_module did not report execution success\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

fn stablehlo_dot_add_reduce_module() -> tenferro_xla::StableHloModule {
    let trace = tenferro_runtime::TraceContext::new();
    let lhs = trace.input_concrete_shape(DType::F32, &[2, 3]).unwrap();
    let rhs = trace.input_concrete_shape(DType::F32, &[3, 4]).unwrap();
    let dot = lhs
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
    let y = (&dot + &dot).unwrap().reduce_sum(Some(&[0])).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&y], &[&lhs, &rhs]).unwrap();
    lower_to_stablehlo(program.program()).unwrap()
}

fn stablehlo_nary_einsum_module() -> tenferro_xla::StableHloModule {
    let trace = TraceContext::new();
    let lhs = trace
        .input(ProgramInputSpec::new(
            DType::F32,
            DimExpr::from_concrete(&[2, 3]),
        ))
        .unwrap();
    let mid = trace
        .input(ProgramInputSpec::new(
            DType::F32,
            DimExpr::from_concrete(&[3, 4]),
        ))
        .unwrap();
    let rhs = trace
        .input(ProgramInputSpec::new(
            DType::F32,
            DimExpr::from_concrete(&[4, 2]),
        ))
        .unwrap();
    let [lhs, mid, rhs] = [lhs, mid, rhs].map(|value| trace.derive_tensor(value).unwrap());
    let product = trace.einsum(&[&lhs, &mid, &rhs], "ij,jk,kl->il").unwrap();
    let graph = trace.finish(&[product.trace_value()]).unwrap();
    let program = GraphCompiler::new().compile_traced_graph(&graph).unwrap();
    lower_to_stablehlo(program.program()).unwrap()
}

fn stablehlo_phase_one_elementwise_module() -> tenferro_xla::StableHloModule {
    let trace = tenferro_runtime::TraceContext::new();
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
    let powered = divided.abs().unwrap().pow(&positive).unwrap();
    let mut compiler = GraphCompiler::new();
    let program = compiler.compile(&[&powered], &[&x]).unwrap();
    lower_to_stablehlo(program.program()).unwrap()
}

fn write_temp_stablehlo(prefix: &str, text: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time must be after UNIX_EPOCH")
        .as_nanos();
    path.push(format!("{prefix}-{}-{timestamp}.mlir", std::process::id()));
    std::fs::write(&path, text).unwrap_or_else(|err| {
        panic!(
            "failed to write StableHLO module to {}: {err}",
            display_path(&path)
        )
    });
    path
}

fn display_path(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}
