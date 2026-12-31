use std::collections::HashSet;
use std::sync::Arc;

use computegraph::graph::GraphBuilder;
use computegraph::types::{OperationRole, ValueKey};
use num_complex::Complex64;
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
use crate::flags::Uplo;
use crate::options::{
    EighBatchPolicy, EighDriver, EighGauge, SvdDriver, SvdGauge,
    DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
};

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

#[test]
fn svd_and_eigh_linearize_broadcast_spectrum_without_primary_dot_general() {
    use tenferro_runtime::program::{CoreSemanticOp, SemanticOpRef};

    let ad = AdContext::builder()
        .with_semantic_extension_rules(semantic_ad_rules().unwrap())
        .unwrap()
        .build()
        .unwrap();
    let svd = LinalgOp::Svd {
        derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
        gauge: SvdGauge::Raw,
        driver: SvdDriver::Auto,
    };
    let eigh = LinalgOp::Eigh {
        derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
        gauge: EighGauge::Raw,
        driver: EighDriver::Auto,
        batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
        uplo: Uplo::Lower,
    };
    // Two projections plus one product per factor. A rectangular SVD
    // also needs three products for its orthogonal complement.
    for (op, dtype, shape, spectrum_index, expected_dots) in [
        (svd, DType::F64, &[3, 3][..], 1, 4),
        (svd, DType::F64, &[5, 3], 1, 7),
        (svd, DType::F64, &[3, 5], 1, 7),
        (svd, DType::F64, &[4, 3, 2], 1, 7),
        (eigh, DType::F64, &[4, 4], 0, 3),
        (eigh, DType::F64, &[4, 4, 3], 0, 3),
        (eigh, DType::C64, &[2, 2, 2], 0, 3),
    ] {
        let mut builder = SemanticProgramBuilder::new();
        let a = builder
            .input(ProgramInputSpec::new(
                dtype,
                shape
                    .iter()
                    .copied()
                    .map(DimExpr::Const)
                    .collect::<Vec<_>>(),
            ))
            .unwrap();
        let outputs = builder
            .add_extension(Arc::new(LinalgExtensionOp::new(op)), &[a])
            .unwrap();
        let source = builder.finish(&outputs).unwrap();
        let jvp = ad.jvp_program(&source, &[true]).unwrap();
        let vjp = ad
            .vjp_program(&source, &[true], &vec![true; outputs.len()])
            .unwrap();
        for (mode, derivative) in [("JVP", jvp), ("VJP", vjp)] {
            let program = &derivative.frozen().program;
            let spectrum = program
                .operations()
                .find(|node| matches!(node.op(), SemanticOpRef::Extension(_)))
                .unwrap()
                .outputs()[spectrum_index];
            let mut dots = 0;
            let mut broadcasts = Vec::new();
            for node in program.operations() {
                match node.op() {
                    SemanticOpRef::Core(CoreSemanticOp::DotGeneral { .. }) => dots += 1,
                    SemanticOpRef::Core(CoreSemanticOp::BroadcastInDim { dims, .. })
                        if node.inputs() == [spectrum] =>
                    {
                        broadcasts.push(dims.clone())
                    }
                    // The diagonal mask embeds ones, never the spectrum itself.
                    SemanticOpRef::Core(CoreSemanticOp::EmbedDiag { .. }) => {
                        assert_ne!(node.inputs(), [spectrum], "{mode} {op:?} {shape:?}")
                    }
                    _ => {}
                }
            }
            assert_eq!(dots, expected_dots, "{mode} {op:?} {shape:?}");
            broadcasts.sort();
            let expected = [0, 1].map(|axis| {
                std::iter::once(axis)
                    .chain(2..shape.len())
                    .collect::<Vec<_>>()
            });
            assert_eq!(broadcasts, expected, "{mode} {op:?} {shape:?}");
        }
    }
}

fn build_cpu_runtime(engine: &CpuEngine) -> Runtime {
    let mut rt_builder = Runtime::builder();
    rt_builder
        .register_engine(
            tenferro_cpu::runtime_engine_registration(engine)
                .expect("build CPU engine registration for symbolic spectrum test"),
        )
        .expect("register CPU engine for symbolic spectrum test");
    rt_builder
        .install_extension_module(
            crate::extension::extension_module::<CpuEngine>(
                tenferro_cpu::runtime_engine_id()
                    .expect("resolve CPU engine id for symbolic spectrum test"),
            )
            .expect("build linalg CPU extension module for symbolic spectrum test"),
        )
        .expect("install linalg extension module for symbolic spectrum test");
    rt_builder
        .build()
        .expect("finalize CPU runtime for symbolic spectrum test")
}

fn run_compiled(
    runtime: &Runtime,
    engine: &mut CpuEngine,
    compiled: &tenferro_runtime::CompiledGraph,
    inputs: &[&Tensor],
) -> Vec<Tensor> {
    let reads: Vec<TensorRead<'_>> = inputs
        .iter()
        .map(|tensor| TensorRead::from_tensor(tensor))
        .collect();
    let prepared = runtime
        .prepare(compiled, &reads, &[engine.target()])
        .expect("prepare symbolic spectrum AD graph");
    let outputs = {
        let mut engines: [&mut dyn ExecutionEngine; 1] = [engine];
        runtime
            .run(&mut engines, &prepared, &reads)
            .expect("run symbolic spectrum AD graph")
    };
    outputs
        .into_iter()
        .map(|out| {
            out.into_tensor(engine)
                .expect("materialize symbolic spectrum AD output")
        })
        .collect()
}

#[test]
fn symbolic_eigh_and_svd_jvp_vjp_match_exact_analytical_derivatives() {
    let ad = AdContext::builder()
        .with_semantic_extension_rules(
            semantic_ad_rules().expect("build linalg semantic AD rules for symbolic parity"),
        )
        .expect("register linalg semantic AD rules for symbolic parity")
        .build()
        .expect("finalize AD context for symbolic parity");

    let mut engine = CpuEngine::serial();
    let runtime = build_cpu_runtime(&engine);

    // 1. Symbolic batched Eigh [n, n, b] -> JVP & VJP verified on F64 diagonal matrix
    //    where exact analytical dV[i, j] = dA[i, j] / (w[j] - w[i]).
    {
        let mut builder = SemanticProgramBuilder::new();
        let a = builder
            .input(ProgramInputSpec::new(
                DType::F64,
                [
                    DimExpr::InputDim {
                        input_idx: 0,
                        axis: 0,
                    },
                    DimExpr::InputDim {
                        input_idx: 0,
                        axis: 0,
                    },
                    DimExpr::InputDim {
                        input_idx: 0,
                        axis: 2,
                    },
                ],
            ))
            .expect("add symbolic batched eigh input");
        let outs = builder
            .add_extension(
                Arc::new(LinalgExtensionOp::new(LinalgOp::Eigh {
                    derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
                    gauge: EighGauge::Raw,
                    driver: EighDriver::Auto,
                    batch_policy: EighBatchPolicy::AllowPerMatrixFallback,
                    uplo: Uplo::Lower,
                })),
                &[a],
            )
            .expect("emit symbolic batched eigh op");
        let source = builder
            .finish(&outs)
            .expect("finish symbolic batched eigh program");

        let jvp = ad
            .jvp_program(&source, &[true])
            .expect("derive symbolic batched eigh JVP");
        let vjp = ad
            .vjp_program(&source, &[true], &[true, true])
            .expect("derive symbolic batched eigh VJP");
        let compiled_jvp = GraphCompiler::new()
            .compile_frozen_program(jvp.frozen())
            .expect("compile symbolic batched eigh JVP");
        let compiled_vjp = GraphCompiler::new()
            .compile_frozen_program(vjp.frozen())
            .expect("compile symbolic batched eigh VJP");

        let n = 3usize;
        let b = 2usize;
        let evals = [[1.0, 3.0, 7.0], [2.0, 5.0, 11.0]];
        let mut a_data = vec![0.0; n * n * b];
        let mut da_data = vec![0.0; n * n * b];
        for batch in 0..b {
            for i in 0..n {
                a_data[i + n * i + n * n * batch] = evals[batch][i];
                for j in 0..n {
                    let sym = 0.1
                        * ((i + j + 1 + batch) as f64)
                        * if (i + j) % 2 == 0 { 1.0 } else { -0.7 };
                    da_data[i + n * j + n * n * batch] = sym;
                }
            }
        }
        let a_tensor = Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![n, n, b], a_data).expect("eigh A tensor"),
        );
        let da_tensor = Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![n, n, b], da_data.clone())
                .expect("eigh dA tensor"),
        );

        let jvp_outs = run_compiled(
            &runtime,
            &mut engine,
            &compiled_jvp,
            &[&a_tensor, &da_tensor],
        );
        let dw = jvp_outs[0].as_slice::<f64>().expect("eigh dw f64 slice");
        let dv = jvp_outs[1].as_slice::<f64>().expect("eigh dv f64 slice");

        // Compare against exact closed-form dW and dV at V = I (< 1e-13).
        for (batch, batch_evals) in evals.iter().enumerate() {
            for (i, &w_i) in batch_evals.iter().enumerate() {
                let expected_dw = da_data[i + n * i + n * n * batch];
                assert!(
                    (dw[i + n * batch] - expected_dw).abs() < 1.0e-13,
                    "symbolic batched eigh dw mismatch at batch={batch} i={i}: got {}, expected {expected_dw}",
                    dw[i + n * batch]
                );
                for (j, &w_j) in batch_evals.iter().enumerate() {
                    let expected_dv = if i == j {
                        0.0
                    } else {
                        da_data[i + n * j + n * n * batch] / (w_j - w_i)
                    };
                    let got_dv = dv[i + n * j + n * n * batch];
                    assert!(
                        (got_dv - expected_dv).abs() < 1.0e-13,
                        "symbolic batched eigh dv mismatch at batch={batch} ({i},{j}): got {got_dv}, expected {expected_dv}"
                    );
                }
            }
        }

        // Verify VJP inner-product identity <cot_w, dw> + <cot_v, dv> == <grad_a, dA> to < 1e-13.
        let cot_w_data: Vec<f64> = (0..n * b).map(|k| 0.3 * (k as f64 + 1.0)).collect();
        let cot_v_data: Vec<f64> = (0..n * n * b)
            .map(|k| ((k * 7 + 1) % 11) as f64 * 0.2 - 0.9)
            .collect();
        let cot_w = Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![n, b], cot_w_data.clone())
                .expect("eigh cot_w tensor"),
        );
        let cot_v = Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![n, n, b], cot_v_data.clone())
                .expect("eigh cot_v tensor"),
        );
        let vjp_outs = run_compiled(
            &runtime,
            &mut engine,
            &compiled_vjp,
            &[&a_tensor, &cot_w, &cot_v],
        );
        let grad_a = vjp_outs[0]
            .as_slice::<f64>()
            .expect("eigh grad_a f64 slice");
        let lhs: f64 = cot_w_data.iter().zip(dw).map(|(c, d)| c * d).sum::<f64>()
            + cot_v_data.iter().zip(dv).map(|(c, d)| c * d).sum::<f64>();
        let rhs: f64 = grad_a.iter().zip(&da_data).map(|(g, d)| g * d).sum();
        assert!(
            (lhs - rhs).abs() < 1.0e-13,
            "symbolic batched eigh VJP-JVP pairing mismatch: lhs={lhs}, rhs={rhs}, diff={}",
            (lhs - rhs).abs()
        );
    }

    // 2. Symbolic C64 SVD [m, n] -> JVP & VJP verified on diagonal matrix A = diag(7, 3, 1)
    //    where exact analytical dU, ds, dVh are known to < 1e-13!
    {
        let mut builder = SemanticProgramBuilder::new();
        let a = builder
            .input(ProgramInputSpec::new(
                DType::C64,
                [
                    DimExpr::InputDim {
                        input_idx: 0,
                        axis: 0,
                    },
                    DimExpr::InputDim {
                        input_idx: 0,
                        axis: 1,
                    },
                ],
            ))
            .expect("add symbolic c64 svd input");
        let outs = builder
            .add_extension(
                Arc::new(LinalgExtensionOp::new(LinalgOp::Svd {
                    derivative_eps: DEFAULT_DECOMPOSITION_DERIVATIVE_EPS,
                    gauge: SvdGauge::Raw,
                    driver: SvdDriver::Auto,
                })),
                &[a],
            )
            .expect("emit symbolic c64 svd op");
        let source = builder
            .finish(&outs)
            .expect("finish symbolic c64 svd program");

        let jvp = ad
            .jvp_program(&source, &[true])
            .expect("derive symbolic c64 svd JVP");
        let vjp = ad
            .vjp_program(&source, &[true], &[true, true, true])
            .expect("derive symbolic c64 svd VJP");
        let compiled_jvp = GraphCompiler::new()
            .compile_frozen_program(jvp.frozen())
            .expect("compile symbolic c64 svd JVP");
        let compiled_vjp = GraphCompiler::new()
            .compile_frozen_program(vjp.frozen())
            .expect("compile symbolic c64 svd VJP");

        let n = 3usize;
        let svs = [7.0, 3.0, 1.0];
        let mut a_data = vec![Complex64::new(0.0, 0.0); n * n];
        let mut da_data = vec![Complex64::new(0.0, 0.0); n * n];
        for (i, &sv) in svs.iter().enumerate() {
            a_data[i + n * i] = Complex64::new(sv, 0.0);
            for j in 0..n {
                da_data[i + n * j] = Complex64::new(
                    0.15 * (i as f64 + 1.0) - 0.1 * (j as f64 + 1.0),
                    0.07 * (i as f64 - 2.0 * j as f64 + 0.5),
                );
            }
        }
        let a_tensor = Tensor::from_typed::<Complex64>(
            TypedTensor::from_vec_col_major(vec![n, n], a_data).expect("c64 svd A tensor"),
        );
        let da_tensor = Tensor::from_typed::<Complex64>(
            TypedTensor::from_vec_col_major(vec![n, n], da_data.clone())
                .expect("c64 svd dA tensor"),
        );

        let jvp_outs = run_compiled(
            &runtime,
            &mut engine,
            &compiled_jvp,
            &[&a_tensor, &da_tensor],
        );
        let du = jvp_outs[0]
            .as_slice::<Complex64>()
            .expect("svd du c64 slice");
        let ds = jvp_outs[1].as_slice::<f64>().expect("svd ds f64 slice");
        let dvh = jvp_outs[2]
            .as_slice::<Complex64>()
            .expect("svd dvh c64 slice");

        // Compare against exact closed-form dU, ds, dVh at U = I, Vh = I (< 1e-13).
        for (i, &s_i) in svs.iter().enumerate() {
            assert!(
                (ds[i] - da_data[i + n * i].re).abs() < 1.0e-13,
                "symbolic c64 svd ds mismatch at i={i}: got {}, expected {}",
                ds[i],
                da_data[i + n * i].re
            );
            for (j, &s_j) in svs.iter().enumerate() {
                let expected_du = if i == j {
                    Complex64::new(0.0, da_data[i + n * i].im / s_i)
                } else {
                    (da_data[i + n * j] * s_j + da_data[j + n * i].conj() * s_i)
                        / (s_j * s_j - s_i * s_i)
                };
                let expected_dv_ji = if i == j {
                    Complex64::new(0.0, 0.0)
                } else {
                    (da_data[j + n * i] * s_j + da_data[i + n * j].conj() * s_i)
                        / (s_i * s_i - s_j * s_j)
                };
                let expected_dvh = expected_dv_ji.conj();
                assert!(
                    (du[i + n * j] - expected_du).norm() < 1.0e-13,
                    "symbolic c64 svd du mismatch at ({i},{j}): got {}, expected {expected_du}",
                    du[i + n * j]
                );
                assert!(
                    (dvh[i + n * j] - expected_dvh).norm() < 1.0e-13,
                    "symbolic c64 svd dvh mismatch at ({i},{j}): got {}, expected {expected_dvh}",
                    dvh[i + n * j]
                );
            }
        }

        // Verify VJP inner-product identity Re(<cot_u, du> + <cot_vh, dvh>) + <cot_s, ds> == Re(<grad_a, dA>).
        let cot_u_data: Vec<Complex64> = (0..n * n)
            .map(|k| Complex64::new(0.2 * k as f64 - 0.7, -0.15 * k as f64 + 0.4))
            .collect();
        let cot_s_data: Vec<f64> = vec![1.2, -0.5, 0.8];
        let cot_vh_data: Vec<Complex64> = (0..n * n)
            .map(|k| Complex64::new(-0.1 * k as f64 + 0.5, 0.25 * k as f64 - 0.6))
            .collect();
        let cot_u = Tensor::from_typed::<Complex64>(
            TypedTensor::from_vec_col_major(vec![n, n], cot_u_data.clone())
                .expect("c64 svd cot_u tensor"),
        );
        let cot_s = Tensor::from_typed::<f64>(
            TypedTensor::from_vec_col_major(vec![n], cot_s_data.clone())
                .expect("c64 svd cot_s tensor"),
        );
        let cot_vh = Tensor::from_typed::<Complex64>(
            TypedTensor::from_vec_col_major(vec![n, n], cot_vh_data.clone())
                .expect("c64 svd cot_vh tensor"),
        );
        let vjp_outs = run_compiled(
            &runtime,
            &mut engine,
            &compiled_vjp,
            &[&a_tensor, &cot_u, &cot_s, &cot_vh],
        );
        let grad_a = vjp_outs[0]
            .as_slice::<Complex64>()
            .expect("svd grad_a c64 slice");
        let real_inner = |x: &[Complex64], y: &[Complex64]| -> f64 {
            x.iter()
                .zip(y)
                .map(|(a, b)| a.re * b.re + a.im * b.im)
                .sum()
        };
        let lhs = real_inner(&cot_u_data, du)
            + cot_s_data.iter().zip(ds).map(|(c, d)| c * d).sum::<f64>()
            + real_inner(&cot_vh_data, dvh);
        let rhs = real_inner(grad_a, &da_data);
        assert!(
            (lhs - rhs).abs() < 1.0e-13,
            "symbolic c64 svd VJP-JVP pairing mismatch: lhs={lhs}, rhs={rhs}, diff={}",
            (lhs - rhs).abs()
        );
    }
}
