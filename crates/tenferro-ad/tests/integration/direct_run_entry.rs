//! tenferro-rs#2874 stage 2: `Runtime::run_direct` skips the event-domain
//! envelope on a host engine and returns exactly what `run_cached` returns.
//!
//! Counted at the source: `run_direct_count` (ran inline) and
//! `run_direct_fallback_count` (took the `run_cached` envelope).

use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    run_direct_count as direct, run_direct_fallback_count as fallback, DType, ExecutionEngine,
    GraphCompiler, Runtime, Tensor, TensorRead,
};

fn runtime() -> Runtime {
    let mut rb = Runtime::builder();
    rb.register_engine(
        tenferro_cpu::runtime_engine_registration(&tenferro_cpu::CpuEngine::serial()).unwrap(),
    )
    .unwrap();
    rb.build().unwrap()
}

/// `tanh(x*x + x)` over 8 elements: an elementwise region plus a command.
fn graph() -> tenferro_runtime::CompiledGraph {
    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(8)]))
        .unwrap();
    let sq = b.add_op(CoreSemanticOp::Mul, &[x, x]).unwrap()[0];
    let sum = b.add_op(CoreSemanticOp::Add, &[sq, x]).unwrap()[0];
    let t = b.add_op(CoreSemanticOp::Tanh, &[sum]).unwrap()[0];
    let frozen = b.finish(&[t]).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap()
}

#[test]
fn run_direct_is_bitwise_equal_to_run_cached_and_skips_the_envelope() {
    let rt = runtime();
    let g = graph();
    let x = Tensor::from_vec_col_major(vec![8], vec![0.1f64, -0.2, 0.3, 0.4, 1.5, -2.5, 0.0, 7.0])
        .unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let target = engine.target();
    let prepared = rt
        .prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();

    let (d0, f0) = (direct(), fallback());
    let via_cached = rt.run_cached(&mut engine, &prepared, &reads).unwrap();
    assert_eq!(
        (direct(), fallback()),
        (d0, f0),
        "run_cached is not counted"
    );
    let via_direct = rt.run_direct(&mut engine, &prepared, &reads).unwrap();
    assert_eq!(direct() - d0, 1, "the host engine takes the direct entry");
    assert_eq!(fallback() - f0, 0, "no envelope for this call");

    let a = via_cached[0].read().as_tensor().unwrap();
    let b = via_direct[0].read().as_tensor().unwrap();
    let a = a.as_slice::<f64>().unwrap();
    let b = b.as_slice::<f64>().unwrap();
    assert_eq!(a.len(), 8);
    for (u, v) in a.iter().zip(b) {
        assert_eq!(u.to_bits(), v.to_bits());
    }
}
