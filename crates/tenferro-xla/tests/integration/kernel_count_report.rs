//! Unfused ("before") kernel counts of the NN chains that the #3183 XLA fusion
//! report covers. The optimized ("after") side needs a PJRT GPU plugin; see
//! `docs/design/xla-backend.md`.

use tenferro_runtime::{DType, GraphCompiler, TraceContext, TracedTensor};
use tenferro_xla::kernel_count::count_unfused_stablehlo_ops;
use tenferro_xla::lower_compiled_to_stablehlo;

type Chain = fn(&TracedTensor) -> TracedTensor;

/// The NN chains of the report, on a fixed `[4, 8]` f64 input, reduced over
/// axis 0 (the contiguous axis in column-major order).
const NN_CHAINS: &[(&str, Chain)] = &[
    ("sigmoid", |x| x.sigmoid().unwrap()),
    ("silu", |x| x.silu().unwrap()),
    ("gelu_tanh", |x| x.gelu_tanh().unwrap()),
    ("softmax", |x| x.softmax(0).unwrap()),
    ("log_softmax", |x| x.log_softmax(0).unwrap()),
    ("layer_norm", |x| x.layer_norm(0, None, None, 1e-5).unwrap()),
    ("rms_norm", |x| x.rms_norm(0, None, None, 1e-6).unwrap()),
    ("neg_softmax_tanh", |x| {
        x.tanh().unwrap().softmax(0).unwrap().neg().unwrap()
    }),
];

fn lowered_chain(chain: Chain) -> tenferro_xla::StableHloModule {
    let trace = TraceContext::new();
    let x = trace.input_concrete_shape(DType::F64, &[4, 8]).unwrap();
    let y = chain(&x);
    let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();
    lower_compiled_to_stablehlo(&program).unwrap()
}

#[test]
fn nn_chains_have_fixed_unfused_kernel_counts() {
    let counts: Vec<(&str, usize)> = NN_CHAINS
        .iter()
        .map(|(name, chain)| (*name, count_unfused_stablehlo_ops(&lowered_chain(*chain))))
        .collect();
    // One kernel per non-constant StableHLO op, scalar broadcasts included.
    // softmax (11): reduce(max), broadcast + maximum (finite floor), broadcast
    // + subtract, exponential, reduce(add), broadcast + maximum (tiny floor),
    // broadcast + divide.
    assert_eq!(
        counts,
        vec![
            ("sigmoid", 1),
            ("silu", 2),
            ("gelu_tanh", 9),
            ("softmax", 11),
            ("log_softmax", 12),
            ("layer_norm", 14),
            ("rms_norm", 9),
            ("neg_softmax_tanh", 13),
        ]
    );
}

/// The optimized ("after") side of the report: a static estimate read from the
/// HLO text (not a measured GPU launch count), plus compile-once vs steady-state
/// execution timings separated via [`tenferro_xla::XlaExecutable`]. Runs only
/// when a PJRT plugin is configured and XLA dumps the optimized HLO as text
/// into `TENFERRO_XLA_KERNEL_REPORT_DUMP`:
///
/// ```text
/// TENFERRO_PJRT_PLUGIN=<plugin.so> TENFERRO_XLA_KERNEL_REPORT_DUMP=<dir> \
/// XLA_FLAGS="--xla_dump_to=<dir> --xla_dump_hlo_as_text" \
/// cargo test -p tenferro-xla --features pjrt --test integration \
///   optimized_kernel_counts -- --nocapture
/// ```
#[cfg(feature = "pjrt")]
#[test]
fn optimized_kernel_counts_report_when_configured() {
    use std::path::PathBuf;
    use std::time::Instant;
    use tenferro_tensor::Tensor;
    use tenferro_xla::kernel_count::count_optimized_hlo_kernels;
    use tenferro_xla::{XlaExecutor, TENFERRO_PJRT_PLUGIN_ENV};

    const STEADY_ITERS: usize = 5;

    let _guard = super::pjrt_env_lock();
    let plugin = std::env::var_os(TENFERRO_PJRT_PLUGIN_ENV).filter(|v| !v.is_empty());
    let dump = std::env::var_os("TENFERRO_XLA_KERNEL_REPORT_DUMP").filter(|v| !v.is_empty());
    let (Some(_), Some(dump)) = (plugin, dump) else {
        eprintln!(
            "skipping XLA kernel report; set {TENFERRO_PJRT_PLUGIN_ENV} and \
             TENFERRO_XLA_KERNEL_REPORT_DUMP"
        );
        return;
    };
    let dump = PathBuf::from(dump);
    let executor = XlaExecutor::from_env().unwrap();
    let values: Vec<f64> = (0..32).map(|i| f64::from(i) * 0.25 - 4.0).collect();
    let input = Tensor::from_vec_col_major(vec![4, 8], values).unwrap();

    for (name, chain) in NN_CHAINS {
        let trace = TraceContext::new();
        let x = trace.input_concrete_shape(DType::F64, &[4, 8]).unwrap();
        let y = chain(&x);
        let program = GraphCompiler::new().compile(&[&y], &[&x]).unwrap();

        let existing = after_optimization_dumps(&dump);
        let compile_start = Instant::now();
        let mut executable = executor.compile_compiled(&program).unwrap();
        let compile_ms = compile_start.elapsed().as_secs_f64() * 1.0e3;
        let before = count_unfused_stablehlo_ops(executable.stablehlo());

        let new_dumps: Vec<PathBuf> = after_optimization_dumps(&dump)
            .into_iter()
            .filter(|path| !existing.contains(path))
            .collect();
        assert_eq!(
            new_dumps.len(),
            1,
            "{name}: expected one new *after_optimizations.txt in {}; is XLA_FLAGS set?",
            dump.display()
        );
        let text = std::fs::read_to_string(&new_dumps[0]).unwrap();
        let after = count_optimized_hlo_kernels(&text).unwrap();

        // Warm up once, then measure steady-state execution separate from compilation.
        let _warmup = executable.run(&[&input]).unwrap();
        let mut steady_us = Vec::with_capacity(STEADY_ITERS);
        for _ in 0..STEADY_ITERS {
            let run_start = Instant::now();
            let _out = executable.run(&[&input]).unwrap();
            steady_us.push(run_start.elapsed().as_secs_f64() * 1.0e6);
        }
        steady_us.sort_by(f64::total_cmp);
        let median_steady_us = steady_us[STEADY_ITERS / 2];

        eprintln!(
            "{name}: unfused {before} -> optimized {} kernels, static HLO estimate ({} fusions, {} custom calls; {:?}); compile {compile_ms:.2} ms, steady-state median {median_steady_us:.1} us ({STEADY_ITERS} runs); HLO {}",
            after.kernels,
            after.fusions,
            after.custom_calls,
            after.opcodes,
            new_dumps[0].display()
        );
    }
}

#[cfg(feature = "pjrt")]
fn after_optimization_dumps(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with("after_optimizations.txt"))
        })
        .collect()
}
