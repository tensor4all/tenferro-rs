use std::collections::HashSet;
use std::sync::Arc;

use crate::eager::EagerTensor;
use crate::{EagerRuntime, Tensor};
use computegraph::graph::{Graph, GraphBuilder};
use computegraph::{OperationRole, ValueRef};
use tenferro_ops::input_key::TensorInputKey;
use tenferro_ops::std_tensor_op::StdTensorOp;
use tenferro_runtime::ad_support::RetainedIntoError;
use tenferro_runtime::program::{CoreSemanticOp, SemanticOpRef};

fn assert_no_live_transcendental(ctx: &EagerRuntime) {
    let cache = ctx.lock_prepared_derivative_cache().unwrap();
    for (_, entry) in cache.entries.iter() {
        let program = entry.value.execution_program.program();
        let mut live: HashSet<_> = program.outputs().iter().copied().collect();
        for operation in program.operations().collect::<Vec<_>>().into_iter().rev() {
            if operation
                .outputs()
                .iter()
                .any(|output| live.contains(output))
            {
                assert!(
                    !matches!(
                        operation.op(),
                        SemanticOpRef::Core(CoreSemanticOp::Exp | CoreSemanticOp::Tanh)
                    ),
                    "backward must consume the saved output, not recompute it"
                );
                live.extend(operation.inputs().iter().copied());
            }
        }
    }
}

#[test]
fn exp_tanh_reuse_saved_outputs_with_dropped_handles_and_correct_higher_derivatives() {
    for tanh in [false, true] {
        let ctx = EagerRuntime::new().unwrap();
        for values in [vec![0.3_f64, -0.4], vec![0.7_f64, -0.2]] {
            let x = ctx
                .variable_from(Tensor::from_vec_col_major(vec![2], values.clone()).unwrap())
                .unwrap();
            let y = ctx
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                    if tanh {
                        session.tanh(&x)
                    } else {
                        session.exp(&x)
                    }
                })
                .unwrap();
            let loss = ctx
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                    session.reduce_sum(&y, Some(&[0]))
                })
                .unwrap();
            let saved = loss.trace.as_ref().unwrap().collect();
            assert_eq!(saved.len(), 1);
            let retained = saved[0].value.clone();
            drop(saved);
            drop(y);
            let retained = match retained.try_into_tensor() {
                Err(RetainedIntoError::Shared(retained)) => retained,
                Ok(_) => panic!("residual payload must still be retained by loss"),
                Err(RetainedIntoError::Extract { .. }) => {
                    panic!("shared residual payload must refuse with Shared")
                }
            };
            let first = ctx
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.grad(&loss, &x)
                })
                .unwrap();
            let expected = values
                .iter()
                .map(|&x| {
                    if tanh {
                        1.0 - x.tanh().powi(2)
                    } else {
                        x.exp()
                    }
                })
                .collect::<Vec<_>>();
            for (actual, expected) in first
                .value()
                .unwrap()
                .as_slice::<f64>()
                .unwrap()
                .iter()
                .zip(expected)
            {
                assert!((actual - expected).abs() < 1e-12);
            }
            // Only inspect first-order execution plans; higher-order programs
            // retain the complete mathematical producer graph deliberately.
            assert_no_live_transcendental(&ctx);
            let first_sum = ctx
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                    session.reduce_sum(&first, Some(&[0]))
                })
                .unwrap();
            let second = ctx
                .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                    s.grad(&first_sum, &x)
                })
                .unwrap();
            for (actual, &x) in second
                .value()
                .unwrap()
                .as_slice::<f64>()
                .unwrap()
                .iter()
                .zip(&values)
            {
                let expected = if tanh {
                    -2.0 * x.tanh() * (1.0 - x.tanh().powi(2))
                } else {
                    x.exp()
                };
                assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
            }
            drop(second);
            drop(first_sum);
            drop(first);
            drop(loss);
            assert!(
                retained.try_into_tensor().is_ok(),
                "program caches must not retain residual payloads"
            );
            ctx.clear_prepared_derivative_cache().unwrap();
        }
    }
}

#[test]
fn cached_execution_rebinds_residuals_for_each_forward() {
    let ctx = EagerRuntime::new().unwrap();
    for (iteration, value) in [0.2_f64, 0.8].into_iter().enumerate() {
        let x = ctx
            .variable_from(Tensor::from_vec_col_major(vec![1], vec![value]).unwrap())
            .unwrap();
        let loss = ctx
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
                let y = session.exp(&x)?;
                session.reduce_sum(&y, Some(&[0]))
            })
            .unwrap();
        let gradient = ctx
            .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
                s.grad(&loss, &x)
            })
            .unwrap();
        assert!(
            (gradient.value().unwrap().as_slice::<f64>().unwrap()[0] - value.exp()).abs() < 1e-12
        );
        let stats = ctx.cache_stats().unwrap();
        assert_eq!(stats.prepared_derivatives.entries, 0);
        assert_eq!(stats.variant_fragments.entries, 2);
        assert_eq!(stats.variant_fragments.misses, 2);
        assert_eq!(stats.variant_fragments.hits, (iteration * 2) as u64);
    }
}

#[test]
fn intermediate_inputs_are_retained_without_retaining_all_outputs() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![2.0_f64, 3.0]).unwrap())
        .unwrap();
    let square = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.mul(&x, &x))
        .unwrap();
    assert!(square.trace.as_ref().unwrap().collect().is_empty());
    let fourth = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.mul(&square, &square)
        })
        .unwrap();
    assert_eq!(fourth.trace.as_ref().unwrap().collect().len(), 1);
    let loss = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |session| {
            session.reduce_sum(&fourth, Some(&[0]))
        })
        .unwrap();
    drop(square);
    drop(fourth);
    let gradient = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| {
            s.grad(&loss, &x)
        })
        .unwrap();
    assert_eq!(
        gradient.value().unwrap().as_slice::<f64>().unwrap(),
        &[32.0, 108.0]
    );
}

/// Graph used by the detached-trace tests: one `Exp` over the single input.
fn exp_graph(keys: &[TensorInputKey]) -> Arc<Graph<StdTensorOp>> {
    let mut builder = GraphBuilder::<StdTensorOp>::new();
    let x = builder.add_input(keys[0].clone());
    let y = builder.add_operation(
        StdTensorOp::Exp,
        vec![ValueRef::Local(x)],
        OperationRole::Primary,
    )[0];
    builder.set_outputs(vec![y]);
    Arc::new(builder.build())
}

#[test]
fn eager_trace_debug_names_the_variant() {
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let semantic = ctx
        .with_eager_session(&mut tenferro_cpu::CpuEngine::serial(), |s| s.exp(&x))
        .unwrap();
    let rendered = format!("{:?}", semantic.trace.as_ref().unwrap());
    assert!(rendered.starts_with("EagerTrace::Semantic"), "{rendered}");

    let detached =
        EagerTensor::standard_graph_op(&mut tenferro_cpu::CpuEngine::serial(), &[&x], |keys| {
            Ok(exp_graph(keys))
        })
        .unwrap();
    let rendered = format!("{:?}", detached[0].trace.as_ref().unwrap());
    assert!(rendered.starts_with("EagerTrace::Detached"), "{rendered}");
}

#[test]
fn finish_residuals_accepts_an_empty_output_list_and_untraced_outputs() {
    let ctx = EagerRuntime::new().unwrap();
    let plain = ctx
        .constant_from(Tensor::from_vec_col_major(vec![1], vec![1.0_f64]).unwrap())
        .unwrap();

    crate::eager::finish_residuals(&StdTensorOp::Exp, &[], &[]).unwrap();
    crate::eager::finish_residuals(&StdTensorOp::Exp, &[], &[&plain]).unwrap();
    assert!(plain.trace.is_none());
}

#[test]
fn detached_trace_records_and_collects_the_declared_residual() {
    // `standard_graph_op` is the test-only detached fallback: its output carries
    // a `Detached` trace, which `finish_residuals` fills for a declared residual.
    let ctx = EagerRuntime::new().unwrap();
    let x = ctx
        .variable_from(Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0]).unwrap())
        .unwrap();
    let mut outputs =
        EagerTensor::standard_graph_op(&mut tenferro_cpu::CpuEngine::serial(), &[&x], |keys| {
            Ok(exp_graph(keys))
        })
        .unwrap();
    let y = outputs.pop().expect("one output");
    assert!(y.trace.as_ref().unwrap().collect().is_empty());

    crate::eager::finish_residuals(&StdTensorOp::Exp, &[&x], &[&y]).unwrap();

    let saved = y.trace.as_ref().unwrap().collect();
    assert_eq!(saved.len(), 1, "exp declares its output as the residual");
    let output = y
        .semantic
        .as_ref()
        .expect("the output carries a semantic value");
    assert_eq!(
        saved[0].semantic.identity(),
        output.identity(),
        "the saved residual must be the declared output, not one of the inputs"
    );
    assert_eq!(y.trace.as_ref().unwrap().collect().len(), 1);
}
