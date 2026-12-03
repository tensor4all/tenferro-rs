//! tenferro-rs#2884: a symbolic `BroadcastInDim` shape no longer blocks
//! elementwise region planning, because `Runtime::prepare` resolves the
//! extent against the concrete input shapes.

use tenferro_ad::AdContext;
use tenferro_ops::dim_expr::DimExpr;
use tenferro_runtime::program::{CoreSemanticOp, ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{DType, ExecutionEngine, GraphCompiler, Tensor, TensorRead};

use crate::support::runtime_from_cpu_backend;

const N: usize = 1 << 20;

/// Prepare the tanh VJP program whose input extent is `extent`, run it once and
/// return `(planned regions, executed (fused, fallback), outputs)`.
fn tanh_vjp(extent: DimExpr, n: usize) -> ((usize, usize), (usize, usize), Vec<f32>) {
    let mut builder = SemanticProgramBuilder::new();
    let x = builder
        .input(ProgramInputSpec::new(DType::F32, [extent]))
        .unwrap();
    let y = builder.add_op(CoreSemanticOp::Tanh, &[x]).unwrap()[0];
    let source = builder.finish(&[y]).unwrap();
    let vjp = AdContext::builder()
        .build()
        .unwrap()
        .vjp_program(&source, &[true], &[true])
        .unwrap();
    let graph = GraphCompiler::new()
        .compile_frozen_program(vjp.frozen())
        .unwrap();

    let x: Vec<f32> = (0..n).map(|i| (i % 17) as f32 * 0.1 - 0.8).collect();
    let seed: Vec<f32> = (0..n).map(|i| 1.0 + (i % 5) as f32 * 0.25).collect();
    let x = Tensor::from_vec_col_major(vec![n], x).unwrap();
    let seed = Tensor::from_vec_col_major(vec![n], seed).unwrap();
    let reads = [TensorRead::from_tensor(&x), TensorRead::from_tensor(&seed)];
    let mut engine = tenferro_cpu::CpuEngine::serial();
    let runtime = runtime_from_cpu_backend(&engine);
    let prepared = runtime
        .prepare(&graph, &reads, std::slice::from_ref(&engine.target()))
        .unwrap();
    let planned = prepared.elementwise_region_summary();
    let mut outputs = runtime.run(&mut [&mut engine], &prepared, &reads).unwrap();
    let executed = prepared.elementwise_region_execution_counts();
    let out = outputs.remove(0).into_tensor(&mut engine).unwrap();
    (planned, executed, out.as_slice::<f32>().unwrap().to_vec())
}

#[test]
fn symbolic_and_fixed_shape_tanh_vjp_plan_the_same_regions() {
    let (fixed_planned, fixed_executed, fixed_out) = tanh_vjp(DimExpr::Const(N), N);
    let (symbolic_planned, symbolic_executed, symbolic_out) = tanh_vjp(
        DimExpr::InputDim {
            input_idx: 0,
            axis: 0,
        },
        N,
    );

    eprintln!("fixed {fixed_planned:?}/{fixed_executed:?}, symbolic {symbolic_planned:?}/{symbolic_executed:?}");
    assert_eq!(symbolic_planned, fixed_planned);
    assert!(
        symbolic_planned.1 > 2,
        "the symbolic fragment plans more than the old (1, 2) region: {symbolic_planned:?}"
    );
    assert_eq!(
        symbolic_executed,
        (symbolic_planned.0, 0),
        "every planned region executes fused"
    );
    assert_eq!(
        symbolic_out, fixed_out,
        "resolving the shape at prepare time changes no bit"
    );
}

/// One symbolic program prepared at two extents: each entry bakes its own
/// shape, so the second prepare is not served by the first.
#[test]
fn symbolic_tanh_vjp_prepared_at_two_extents_matches_fixed_shape() {
    let symbolic = DimExpr::InputDim {
        input_idx: 0,
        axis: 0,
    };
    for n in [N, N / 2 + 3] {
        let (planned, executed, out) = tanh_vjp(symbolic.clone(), n);
        let (fixed_planned, _, fixed_out) = tanh_vjp(DimExpr::Const(n), n);
        assert_eq!(planned, fixed_planned, "extent {n}");
        assert_eq!(executed.1, 0, "extent {n}");
        assert_eq!(out, fixed_out, "extent {n}");
    }
}
