use std::collections::HashSet;
use std::sync::Arc;

use computegraph::graph::GraphBuilder;
use computegraph::types::{OperationRole, ValueKey};
use tenferro_ad::extension::{ShapeGuardContext, TensorMeta};
use tenferro_ad::AdContext;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::program::{ProgramInputSpec, SemanticProgramBuilder};
use tenferro_runtime::{
    DimExpr, ExecutionEngine, GraphCompiler, Runtime, StdTensorOp, SymDim, Tensor, TensorInputKey,
};
use tenferro_tensor::{DType, Error as TensorError, TensorRead, TypedTensor, ValidationError};

use crate::ad::semantic_ad_rules;
use crate::extension::{LinalgExtensionOp, LinalgOp};
use crate::options::{SvdDriver, SvdGauge, DEFAULT_DECOMPOSITION_DERIVATIVE_EPS};

use super::linearize_svd;

fn svd_shape_context(
    shape: &[usize],
    active_output_indices: &[usize],
) -> (
    ShapeGuardContext,
    ValueKey<StdTensorOp>,
    Vec<ValueKey<StdTensorOp>>,
) {
    let mut ctx = ShapeGuardContext::default();
    let input = ValueKey::Input(TensorInputKey::User { id: 101 });
    let outputs = vec![
        ValueKey::Input(TensorInputKey::User { id: 102 }),
        ValueKey::Input(TensorInputKey::User { id: 103 }),
        ValueKey::Input(TensorInputKey::User { id: 104 }),
    ];
    let k = shape[0].min(shape[1]);
    let insert = |ctx: &mut ShapeGuardContext, key: ValueKey<StdTensorOp>, dims: &[usize]| {
        ctx.insert_metadata(
            key,
            TensorMeta::exact(DType::F64, dims.iter().copied().map(SymDim::from).collect()),
        );
    };
    insert(&mut ctx, input.clone(), shape);
    insert(&mut ctx, outputs[0].clone(), &[shape[0], k]);
    insert(&mut ctx, outputs[1].clone(), &[k]);
    insert(&mut ctx, outputs[2].clone(), &[k, shape[1]]);

    let active_values: HashSet<_> = active_output_indices
        .iter()
        .map(|&idx| outputs[idx].clone())
        .collect();
    let ctx = ctx.with_linearize_active_values(Arc::new(active_values));
    (ctx, input, outputs)
}

#[test]
fn svd_linearize_emits_s_inv_only_when_u_or_wide_vt_complement_is_active() {
    let (mut tall_ctx, tall_in, tall_out) = svd_shape_context(&[5, 3], &[2]);
    let mut tall_builder = GraphBuilder::<StdTensorOp>::new();
    let tall_da = tall_builder.add_input(TensorInputKey::User { id: 201 });
    let tall_res = linearize_svd(
        &mut tall_builder,
        &[tall_in],
        &tall_out,
        &[Some(tall_da)],
        DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
        &mut tall_ctx,
    )
    .expect("tall vt-only linearize_svd should succeed");
    assert_eq!(
        tall_res.iter().map(Option::is_some).collect::<Vec<_>>(),
        vec![false, false, true]
    );
    let tall_graph = tall_builder.build();
    // Four normalizations (d, two products, sqrt(eps)), two divisions
    // for the Lorentzian and one for the weighted rotation coefficient.
    let tall_divs = tall_graph
        .operations()
        .iter()
        .filter(|op| matches!(op.operation, StdTensorOp::Div))
        .count();
    assert_eq!(
        tall_divs, 7,
        "tall vt-only SVD JVP should emit only the scaled F-matrix divisions and skip unused s_inv"
    );

    let (mut wide_ctx, wide_in, wide_out) = svd_shape_context(&[3, 5], &[2]);
    let mut wide_builder = GraphBuilder::<StdTensorOp>::new();
    let wide_da = wide_builder.add_input(TensorInputKey::User { id: 202 });
    let wide_res = linearize_svd(
        &mut wide_builder,
        &[wide_in],
        &wide_out,
        &[Some(wide_da)],
        DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
        &mut wide_ctx,
    )
    .expect("wide vt-only linearize_svd should succeed");
    assert_eq!(
        wide_res.iter().map(Option::is_some).collect::<Vec<_>>(),
        vec![false, false, true]
    );
    let wide_graph = wide_builder.build();
    // The vector reciprocal adds two normalizations and two divisions.
    let wide_primary_divs = wide_graph
        .operations()
        .iter()
        .filter(|op| {
            matches!(op.operation, StdTensorOp::Div) && matches!(op.role, OperationRole::Primary)
        })
        .count();
    let wide_linear_divs = wide_graph
        .operations()
        .iter()
        .filter(|op| {
            matches!(op.operation, StdTensorOp::Div)
                && matches!(op.role, OperationRole::Linearized { .. })
        })
        .count();
    assert_eq!(
        wide_primary_divs, 11,
        "wide vt-only SVD JVP should emit primary Div ops for F and regularized s_inv"
    );
    assert_eq!(
        wide_linear_divs, 0,
        "wide vt-only SVD JVP must not emit unregularized linear Div by singular values"
    );
}

#[test]
fn svd_linearize_zero_derivative_eps_injects_no_hidden_epsilon_and_runtime_rejects_zero() {
    // 1. At the rule level, eps == 0.0 must emit exact 0.0 constants for both
    //    F-matrix and s_inv denominators — never a hidden nonzero floor.
    let (mut ctx, input, outputs) = svd_shape_context(&[5, 3], &[0, 2]);
    let mut graph_builder = GraphBuilder::<StdTensorOp>::new();
    let da = graph_builder.add_input(TensorInputKey::User { id: 203 });
    linearize_svd(
        &mut graph_builder,
        &[input],
        &outputs,
        &[Some(da)],
        0.0,
        &mut ctx,
    )
    .expect("linearize_svd at eps = 0.0 should emit unregularized graph");
    let graph = graph_builder.build();
    let zero_const = StdTensorOp::constant(0.0_f64);
    let one_const = StdTensorOp::constant(1.0_f64);
    let half_const = StdTensorOp::constant(0.5_f64);
    let zero_count = graph
        .operations()
        .iter()
        .filter(|op| op.operation == zero_const)
        .count();
    assert_eq!(
        zero_count, 2,
        "linearize_svd(eps = 0.0) should emit exact 0.0 for both F and s_inv width terms"
    );
    for op in graph.operations() {
        if matches!(op.operation, StdTensorOp::Constant { .. }) {
            assert!(
                op.operation == zero_const
                    || op.operation == one_const
                    || op.operation == half_const,
                "linearize_svd(eps = 0.0) must not inject any hidden regularization constant; saw {:?}",
                op.operation
            );
        }
    }

    // 2. At execution time, derivative_eps = 0.0 is rejected explicitly rather
    //    than silently clamped, while DEFAULT_DECOMPOSITION_DERIVATIVE_EPS succeeds.
    let ad = AdContext::builder()
        .with_semantic_extension_rules(
            semantic_ad_rules().expect("build linalg semantic AD rules for zero-eps test"),
        )
        .expect("register linalg semantic AD rules for zero-eps test")
        .build()
        .expect("finalize AD context for zero-eps test");

    let mut engine = CpuEngine::serial();
    let mut rt_builder = Runtime::builder();
    rt_builder
        .register_engine(
            tenferro_cpu::runtime_engine_registration(&engine)
                .expect("build serial CPU engine registration for zero-eps test"),
        )
        .expect("register serial CPU engine for zero-eps SVD test");
    rt_builder
        .install_extension_module(
            crate::extension::extension_module::<CpuEngine>(
                tenferro_cpu::runtime_engine_id()
                    .expect("resolve CPU runtime engine id for zero-eps test"),
            )
            .expect("build linalg CPU extension module for zero-eps test"),
        )
        .expect("install linalg extension runtime for zero-eps SVD test");
    let runtime = rt_builder
        .build()
        .expect("build CPU runtime for zero-eps SVD test");

    let matrix = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(
            vec![5, 3],
            vec![
                1.9, 1.1, 1.8, 2.5, 3.2, // col 0
                0.1, 2.3, 1.5, 2.2, 2.9, // col 1
                0.0, 0.0, 0.0, 0.0, 0.0, // col 2 (exact zero)
            ],
        )
        .expect("construct 5x3 rank-2 test matrix"),
    );
    let cot_u = Tensor::from_typed::<f64>(
        TypedTensor::from_vec_col_major(
            vec![5, 3],
            vec![
                0.3, -0.5, 0.2, 0.7, -0.1, // col 0
                -0.4, 0.6, -0.2, 0.1, 0.5, // col 1
                0.0, 0.0, 0.0, 0.0, 0.0, // col 2 (truncated away)
            ],
        )
        .expect("construct 5x3 U cotangent tensor"),
    );

    let run_vjp_for_eps =
        |eps: f64, engine: &mut CpuEngine| -> tenferro_runtime::Result<Vec<f64>> {
            let mut builder = SemanticProgramBuilder::new();
            let a = builder
                .input(ProgramInputSpec::new(
                    DType::F64,
                    [DimExpr::Const(5), DimExpr::Const(3)],
                ))
                .expect("add 5x3 SVD matrix input");
            let outs = builder
                .add_extension(
                    Arc::new(LinalgExtensionOp::new(LinalgOp::Svd {
                        derivative_eps: eps,
                        gauge: SvdGauge::Raw,
                        driver: SvdDriver::Auto,
                    })),
                    &[a],
                )
                .expect("emit SVD op for zero-eps check");
            let source = builder
                .finish(&[outs[0]])
                .expect("finish SVD primal program");
            let vjp = ad
                .vjp_program(&source, &[true], &[true])
                .expect("derive SVD VJP program");
            let compiled = GraphCompiler::new()
                .compile_frozen_program(vjp.frozen())
                .expect("compile SVD VJP program");
            let reads = [
                TensorRead::from_tensor(&matrix),
                TensorRead::from_tensor(&cot_u),
            ];
            let prepared = runtime
                .prepare(&compiled, &reads, &[engine.target()])
                .expect("prepare SVD VJP program");
            let mut outputs = {
                let mut engines: [&mut dyn ExecutionEngine; 1] = [engine];
                runtime.run(&mut engines, &prepared, &reads)?
            };
            let out_tensor = outputs
                .remove(0)
                .into_tensor(engine)
                .expect("materialize SVD VJP output tensor");
            Ok(out_tensor
                .as_slice::<f64>()
                .expect("extract f64 SVD VJP output")
                .to_vec())
        };

    let err = run_vjp_for_eps(0.0, &mut engine)
        .expect_err("explicit derivative_eps = 0.0 must be rejected at SVD execution");
    assert!(
        matches!(
            err,
            tenferro_runtime::Error::TensorRuntime(TensorError::Validation {
                source: ValidationError::InvalidArgument {
                    argument: "derivative_eps",
                    ..
                },
                ..
            })
        ),
        "expected derivative_eps InvalidArgument validation error, got {err:?}"
    );

    let grad_default_eps = run_vjp_for_eps(DEFAULT_DECOMPOSITION_DERIVATIVE_EPS, &mut engine)
        .expect("default derivative_eps = 1e-12 must succeed on exact-zero sigma");
    assert!(
        grad_default_eps.iter().all(|v| v.is_finite()),
        "default derivative_eps = 1e-12 must yield finite gradients on exact-zero sigma; got {grad_default_eps:?}"
    );
}
