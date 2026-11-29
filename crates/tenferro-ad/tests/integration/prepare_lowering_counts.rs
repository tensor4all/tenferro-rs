//! tenferro-rs#2788: `prepare` lowers and optimizes a program once.
//!
//! Lowerings are counted at the lowering itself (`prepare_lowering_count`).

use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    prepare_lowering_count as lowerings, DType, ExecutionEngine, GraphCompiler, Runtime, Tensor,
    TensorRead,
};

fn graph() -> tenferro_runtime::CompiledGraph {
    let mut b = SemanticProgramBuilder::new();
    let x = b
        .input(ProgramInputSpec::new(DType::F64, [DimExpr::Const(4)]))
        .unwrap();
    let sq = b.add_op(CoreSemanticOp::Mul, &[x, x]).unwrap()[0];
    let t = b.add_op(CoreSemanticOp::Tanh, &[sq]).unwrap()[0];
    let frozen = b.finish(&[t]).unwrap();
    GraphCompiler::new()
        .compile_frozen_program(&frozen)
        .unwrap()
}

fn runtime() -> Runtime {
    let mut rb = Runtime::builder();
    rb.register_engine(
        tenferro_cpu::runtime_engine_registration(&tenferro_cpu::CpuEngine::serial()).unwrap(),
    )
    .unwrap();
    rb.build().unwrap()
}

#[test]
fn a_second_prepare_of_the_same_graph_does_not_lower_again() {
    let rt = runtime();
    let g = graph();
    let x = Tensor::from_vec_col_major(vec![4], vec![0.1f64, 0.2, 0.3, 0.4]).unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let target = tenferro_cpu::CpuEngine::serial().target();

    let before = lowerings();
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();
    let first = lowerings() - before;
    assert_eq!(first, 1, "the first prepare lowers exactly once");

    let before = lowerings();
    for _ in 0..5 {
        rt.prepare(&g, &reads, std::slice::from_ref(&target))
            .unwrap();
    }
    assert_eq!(lowerings() - before, 0, "repeat prepares of the same graph");
}

#[test]
fn clearing_the_prepared_cache_does_not_force_a_relowering_of_the_same_program() {
    let rt = runtime();
    let g = graph();
    let x = Tensor::from_vec_col_major(vec![4], vec![0.1f64, 0.2, 0.3, 0.4]).unwrap();
    let reads = [TensorRead::from_tensor(&x)];
    let target = tenferro_cpu::CpuEngine::serial().target();
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();
    rt.clear_prepared_cache().unwrap();
    let before = lowerings();
    rt.prepare(&g, &reads, std::slice::from_ref(&target))
        .unwrap();
    assert_eq!(lowerings() - before, 0);
}
