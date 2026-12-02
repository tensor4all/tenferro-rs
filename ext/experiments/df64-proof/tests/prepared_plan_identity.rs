//! The prepared-plan cache compares the contribution's identity, not the program object.
//!
//! A repeated prepare of one program is answered before the resolution (tenferro-rs#2772), so
//! the extension's identity is compared only when the cache itself has to match a candidate.
//! Two programs compiled separately from the same traced graph are distinct
//! `Arc<SemanticProgram>` objects, so the second prepare still resolves and the cache compares
//! `ExtensionOp::payload_eq`, `ExtensionPlanningConfig::payload_eq` and its own exact key
//! equality against the entry the first prepare retained. This test pins that the comparison
//! runs, that the second program is served by that one entry, and that both plans run.

use std::sync::Arc;

use support::{prepare_for_engine, run_prepared};
use tenferro_cpu::CpuEngine;
use tenferro_df64_proof::extension::{module, Df64QrVjp, DF64_SCALAR_IDENTITY};
use tenferro_df64_proof::Df64;
use tenferro_runtime::extension::apply;
use tenferro_runtime::{GraphCompiler, Runtime, TraceContext, TracedTensor};
use tenferro_tensor::Tensor;
use tenferro_tensor::{DynRank, ErasedHostTensor, Host, TypedTensor};

mod support;

fn external(values: Vec<Df64>, shape: Vec<usize>) -> Tensor {
    Tensor::external(ErasedHostTensor::new(
        TypedTensor::<_, DynRank, Host>::from_host_vec_col_major(shape, values)
            .expect("shape matches data"),
    ))
}

fn runtime() -> (Runtime, CpuEngine) {
    let backend = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&backend).expect("engine"))
        .expect("register the CPU engine");
    builder
        .install_extension_module(module().expect("module"))
        .expect("install the Df64 module");
    (builder.build().expect("runtime with the module"), backend)
}

fn leaf(trace: &TraceContext, values: Vec<Df64>, shape: Vec<usize>) -> TracedTensor {
    trace
        .from_tensor_concrete_shape_declaring_scalar(external(values, shape), DF64_SCALAR_IDENTITY)
        .expect("traced leaf")
}

fn payload(tensor: &Tensor) -> Vec<Df64> {
    match tensor.external_payload() {
        Some(value) => value
            .downcast_ref::<Df64>()
            .expect("external element type")
            .as_slice()
            .to_vec(),
        None => panic!("expected an externally defined payload"),
    }
}

#[test]
fn two_equivalent_programs_are_served_by_one_prepared_plan() {
    let trace = TraceContext::new();
    let order = 4;
    let elements = order * order;
    let q_leaf = leaf(
        &trace,
        vec![Df64::from_f64(0.5); elements],
        vec![order, order],
    );
    let r_leaf = leaf(
        &trace,
        vec![Df64::from_f64(2.0); elements],
        vec![order, order],
    );
    let cotangent_leaf = leaf(
        &trace,
        vec![Df64::from_f64(1.0); elements],
        vec![order, order],
    );
    let adjoint = apply(
        Arc::new(Df64QrVjp::of(false, true)),
        &[&q_leaf, &r_leaf, &cotangent_leaf],
    )
    .expect("traced adjoint");

    // One graph, two compiler instances: the same program twice, as two distinct objects.
    let mut first_compiler = GraphCompiler::new();
    let first = first_compiler
        .compile(&adjoint[0])
        .expect("first compilation");
    let mut second_compiler = GraphCompiler::new();
    let second = second_compiler
        .compile(&adjoint[0])
        .expect("second compilation");

    let q_value = external(vec![Df64::from_f64(0.5); elements], vec![order, order]);
    let r_value = external(vec![Df64::from_f64(2.0); elements], vec![order, order]);
    let cotangent_value = external(vec![Df64::from_f64(1.0); elements], vec![order, order]);
    let inputs = [&q_value, &r_value, &cotangent_value];

    let (runtime, mut engine) = runtime();
    let first_plan =
        prepare_for_engine(&runtime, &engine, &first, &inputs).expect("first prepared plan");
    let after_first = runtime
        .cache_stats()
        .expect("cache statistics")
        .prepared_plans;
    assert_eq!(
        after_first.misses, 1,
        "the first prepare did not start one producer: {after_first:?}"
    );

    let second_plan =
        prepare_for_engine(&runtime, &engine, &second, &inputs).expect("second prepared plan");
    let after_second = runtime
        .cache_stats()
        .expect("cache statistics")
        .prepared_plans;
    assert_eq!(
        after_second.misses, 1,
        "the second program started its own producer instead of matching the retained identity: \
         {after_second:?}"
    );
    assert!(
        after_second.hits >= 1,
        "the second program was not served by the retained plan, so the cache never compared the \
         contribution's identity: {after_second:?}"
    );
    assert_eq!(
        after_second.entries, 1,
        "the two equivalent programs retained more than one plan: {after_second:?}"
    );

    let first_output =
        run_prepared(&runtime, &mut engine, &first_plan, &inputs).expect("first run");
    let second_output =
        run_prepared(&runtime, &mut engine, &second_plan, &inputs).expect("second run");
    assert_eq!(
        payload(&first_output[0]),
        payload(&second_output[0]),
        "the plan shared by two equivalent programs produced two different results"
    );
}
