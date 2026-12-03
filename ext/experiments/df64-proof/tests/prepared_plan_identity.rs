//! The prepared-plan cache compares the contribution's identity, not the program object.
//!
//! Two programs compiled separately from the same traced graph are distinct
//! `Arc<SemanticProgram>` objects, so a repeat prepare cannot be answered by the program the
//! first prepare named and the extension's identity has to be compared instead: the memo
//! confirms the candidate with `SemanticIdentity::exact_eq`, which compares
//! `ExtensionOp::payload_eq` for the contributing operations. This test pins that the comparison
//! runs, that the second program is served by that one entry, and that both plans run.
//!
//! The same comparison is what the prepared-plan cache relies on when it matches a retained entry
//! instead of starting a producer, so the payload identity of the remaining operations, whose
//! repeat prepares the memo answers from the same program object, is pinned directly below.

use std::collections::hash_map::DefaultHasher;
use std::hash::Hasher;
use std::sync::Arc;

use support::{prepare_for_engine, run_prepared};
use tenferro_ad::extension::ExtensionOp;
use tenferro_cpu::CpuEngine;
use tenferro_df64_proof::extension::{
    module, Df64Einsum, Df64EinsumJvp, Df64EinsumVjp, Df64Expand, Df64FromF64, Df64Qr, Df64QrJvp,
    Df64QrVjp, Df64ToF64, Df64Total, DF64_OPS_FAMILY, DF64_SCALAR_IDENTITY,
};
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

fn payload_fingerprint(operation: &dyn ExtensionOp) -> u64 {
    let mut hasher = DefaultHasher::new();
    operation.payload_hash(&mut hasher);
    hasher.finish()
}

/// Equal payloads stay interchangeable and unequal ones never are, for every operation the
/// prepared-plan cache can match.
///
/// A cache hit replaces one prepared program with another, so the payload comparison is the only
/// thing that keeps two different contributions apart. The parameterless operations carry no
/// payload and are equal exactly when the operation type is; the parameterised ones compare their
/// parameters, and every operation reports the one shared family.
#[test]
fn operation_payload_identity_is_exact() {
    // The parameterless operations are equal to themselves and to no other operation.
    assert!(Df64Total.payload_eq(&Df64Total));
    assert!(!Df64Total.payload_eq(&Df64FromF64));
    assert!(Df64FromF64.payload_eq(&Df64FromF64));
    assert!(!Df64FromF64.payload_eq(&Df64ToF64));
    assert!(Df64ToF64.payload_eq(&Df64ToF64));
    assert!(!Df64ToF64.payload_eq(&Df64FromF64));
    assert!(Df64Qr.payload_eq(&Df64Qr));
    assert!(!Df64Qr.payload_eq(&Df64QrJvp));
    assert!(Df64QrJvp.payload_eq(&Df64QrJvp));
    assert!(!Df64QrJvp.payload_eq(&Df64Qr));
    for operation in [
        &Df64Total as &dyn ExtensionOp,
        &Df64FromF64,
        &Df64ToF64,
        &Df64Qr,
        &Df64QrJvp,
    ] {
        assert_eq!(operation.family_id(), DF64_OPS_FAMILY);
    }

    // An expansion carries its output shape: the same shape is one contribution, a transposed
    // one is another, and neither is the parameterless total it shares a family with.
    let expand = Df64Expand::new(vec![2, 3]);
    assert!(expand.payload_eq(&Df64Expand::new(vec![2, 3])));
    assert!(!expand.payload_eq(&Df64Expand::new(vec![3, 2])));
    assert!(!expand.payload_eq(&Df64Total));
    assert_eq!(
        payload_fingerprint(&expand),
        payload_fingerprint(&Df64Expand::new(vec![2, 3]))
    );

    // An einsum carries its labels, the adjoint its operand labels, and the tangent its operand
    // labels and its tangent mask: two contributions differ when any of those differ.
    let einsum = Df64Einsum::new(&[0, 1], &[1, 2], &[0, 2]).expect("a contraction");
    assert!(einsum.payload_eq(&Df64Einsum::new(&[0, 1], &[1, 2], &[0, 2]).expect("a contraction")));
    assert!(!einsum.payload_eq(&Df64Einsum::new(&[0, 1], &[1, 2], &[2, 0]).expect("a contraction")));
    assert!(
        !einsum.payload_eq(&Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 2]).expect("an adjoint"))
    );
    assert_eq!(
        payload_fingerprint(&einsum),
        payload_fingerprint(&Df64Einsum::new(&[0, 1], &[1, 2], &[0, 2]).expect("a contraction"))
    );

    let adjoint = Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 2]).expect("an adjoint");
    assert!(
        adjoint.payload_eq(&Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 2]).expect("an adjoint"))
    );
    assert!(
        !adjoint.payload_eq(&Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[1, 0]).expect("an adjoint"))
    );
    assert_eq!(
        payload_fingerprint(&adjoint),
        payload_fingerprint(&Df64EinsumVjp::of(&[&[0, 1], &[1, 2]], &[0, 2]).expect("an adjoint"))
    );

    let tangent =
        Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[true, false]).expect("a tangent");
    assert!(tangent.payload_eq(
        &Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[true, false]).expect("a tangent")
    ));
    assert!(!tangent.payload_eq(
        &Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[false, true]).expect("a tangent")
    ));
    assert_eq!(
        payload_fingerprint(&tangent),
        payload_fingerprint(
            &Df64EinsumJvp::of(&[&[0, 1], &[1, 2]], &[0, 2], &[true, false]).expect("a tangent")
        )
    );

    // The factorization adjoint compares which of its two outputs the caller wants.
    assert!(Df64QrVjp::of(false, true).payload_eq(&Df64QrVjp::of(false, true)));
    assert!(!Df64QrVjp::of(false, true).payload_eq(&Df64QrVjp::of(true, true)));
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
