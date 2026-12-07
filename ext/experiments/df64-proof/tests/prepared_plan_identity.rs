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
//! repeat prepares the memo answers from the same program object, is pinned directly below, and
//! `prepare_keeps_payloads_apart_and_shares_the_plan_of_an_equal_retrace` drives the same
//! comparison through the public `prepare` entry instead of calling it on two payload values.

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

/// Two programs whose extension payloads hash the same but are unequal are still two plans.
///
/// The family's payload encoding is not injective at this one point: `Df64Total` writes nothing to
/// the hasher and so does `Df64Expand::new(vec![])` (an empty extent list writes no extent), and
/// the two operations agree on family, arity and output metadata, so the semantic fingerprint and
/// the prepared-plan key digest cannot tell them apart. Only `ExtensionOp::payload_eq` separates
/// them — and they must be separated, because the total sums every element of the input while the
/// empty broadcast keeps the first one. A cache that trusted the fingerprint, or that stopped
/// calling `payload_eq`, answers the second program with the first program's plan and the two
/// results become the same number.
#[test]
fn prepare_separates_payloads_that_hash_the_same() {
    let trace = TraceContext::new();
    // A rank-3 input, so `[2, 3, 4]` summed and its first element are different numbers.
    let shape = vec![2, 3, 4];
    let elements = 2 * 3 * 4;
    let scalar = leaf(
        &trace,
        (0..elements)
            .map(|index| Df64::from_f64(index as f64 + 1.0))
            .collect(),
        shape.clone(),
    );
    let total = apply(Arc::new(Df64Total), &[&scalar]).expect("traced total");
    let first =
        apply(Arc::new(Df64Expand::new(Vec::new())), &[&scalar]).expect("traced empty broadcast");

    let mut total_compiler = GraphCompiler::new();
    let total_program = total_compiler
        .compile(&[&total[0]], &[])
        .expect("compiled total");
    let mut first_compiler = GraphCompiler::new();
    let first_program = first_compiler
        .compile(&[&first[0]], &[])
        .expect("compiled broadcast");

    let value = external(
        (0..elements)
            .map(|index| Df64::from_f64(index as f64 + 1.0))
            .collect(),
        shape,
    );
    let inputs = [&value];
    let (runtime, mut engine) = runtime();
    let stats = || {
        runtime
            .cache_stats()
            .expect("cache statistics")
            .prepared_plans
    };

    let total_plan =
        prepare_for_engine(&runtime, &engine, &total_program, &inputs).expect("total plan");
    let first_plan =
        prepare_for_engine(&runtime, &engine, &first_program, &inputs).expect("broadcast plan");
    let after_both = stats();
    assert_eq!(
        after_both.misses, 2,
        "the two programs collided on their fingerprint and were answered by one plan: \
         {after_both:?}"
    );
    assert_eq!(
        after_both.entries, 2,
        "the two programs retained one plan, so `payload_eq` was never consulted: {after_both:?}"
    );

    let total_output =
        run_prepared(&runtime, &mut engine, &total_plan, &inputs).expect("total run");
    let first_output =
        run_prepared(&runtime, &mut engine, &first_plan, &inputs).expect("first run");
    assert_eq!(total_output[0].shape(), &[] as &[usize]);
    assert_eq!(first_output[0].shape(), &[] as &[usize]);
    // `1 + 2 + ... + 24` against the first element `1`.
    assert_eq!(payload(&total_output[0]), vec![Df64::from_f64(300.0)]);
    assert_eq!(
        payload(&first_output[0]),
        vec![Df64::from_f64(1.0)],
        "the empty broadcast ran the total's plan, so the two payloads were conflated"
    );
}

/// Two programs that differ only in an extension payload get two plans, and a re-trace of one of
/// them gets the plan that program already has.
///
/// This is the half of the identity that [`operation_payload_identity_is_exact`] cannot reach: it
/// compares payload values, so it would still pass if `prepare` never consulted the comparison or
/// answered a program from an entry of another payload. The two programs here are the same graph
/// shape and the same input signature, and differ only in `Df64Expand`'s shape, so the plan of one
/// is not a possible answer for the other; the third program is a re-trace of the first, so its
/// answer is the retained plan only after the comparison confirms it — which is what the
/// exact-equality counter records.
#[test]
fn prepare_keeps_payloads_apart_and_shares_the_plan_of_an_equal_retrace() {
    // Every call freezes its own context, so these are three distinct program allocations: the
    // first and the third are structurally equal, the second is not.
    let trace_broadcast = |shape: Vec<usize>| {
        let trace = TraceContext::new();
        let scalar = leaf(&trace, vec![Df64::from_f64(3.0)], vec![1]);
        let broadcast =
            apply(Arc::new(Df64Expand::new(shape)), &[&scalar]).expect("traced broadcast");
        GraphCompiler::new()
            .compile(&[&broadcast[0]], &[])
            .expect("compiled broadcast")
    };
    let wide = trace_broadcast(vec![2, 3]);
    let transposed = trace_broadcast(vec![3, 2]);
    let retraced = trace_broadcast(vec![2, 3]);

    let scalar_value = external(vec![Df64::from_f64(3.0)], vec![1]);
    let inputs = [&scalar_value];
    let (runtime, mut engine) = runtime();
    let stats = || {
        runtime
            .cache_stats()
            .expect("cache statistics")
            .prepared_plans
    };

    let wide_plan = prepare_for_engine(&runtime, &engine, &wide, &inputs).expect("first plan");
    let after_wide = stats();
    assert_eq!(
        after_wide.misses, 1,
        "the first payload did not start one producer: {after_wide:?}"
    );
    assert_eq!(
        after_wide.entries, 1,
        "the first payload retained more than one plan: {after_wide:?}"
    );

    // The second program carries another payload. Neither the memo nor the cache may answer it
    // from the first plan: a conflation shows up as one entry whose plan broadcasts to `[2, 3]`.
    let transposed_plan =
        prepare_for_engine(&runtime, &engine, &transposed, &inputs).expect("second plan");
    let after_transposed = stats();
    assert_eq!(
        after_transposed.misses, 2,
        "the payload-different program was answered by the plan of another payload: \
         {after_transposed:?}"
    );
    assert_eq!(
        after_transposed.entries, 2,
        "the two payloads were conflated into one retained plan: {after_transposed:?}"
    );

    // A re-trace of the first program is a second allocation with the same payload, so it is
    // served by the retained plan: no producer starts, no entry is added, and the semantic
    // comparison that confirms the candidate runs.
    let comparisons = tenferro_runtime::prepare_exact_eq_count();
    let retraced_plan =
        prepare_for_engine(&runtime, &engine, &retraced, &inputs).expect("third plan");
    let after_retrace = stats();
    assert_eq!(
        after_retrace.misses, 2,
        "the re-trace of an equal payload started its own producer: {after_retrace:?}"
    );
    assert_eq!(
        after_retrace.entries, 2,
        "the re-trace of an equal payload was retained as a third plan: {after_retrace:?}"
    );
    assert!(
        after_retrace.hits > after_transposed.hits,
        "the re-trace was not served by the retained plan of its payload: {after_retrace:?}"
    );
    assert!(
        tenferro_runtime::prepare_exact_eq_count() > comparisons,
        "the re-trace was answered without comparing the extension payload"
    );

    // Each of the two payloads runs the plan it was prepared for.
    let wide_output = run_prepared(&runtime, &mut engine, &wide_plan, &inputs).expect("first run");
    assert_eq!(
        wide_output[0].shape(),
        &[2, 3],
        "the first plan broadcast to another shape"
    );
    assert_eq!(payload(&wide_output[0]), vec![Df64::from_f64(3.0); 6]);

    let transposed_output =
        run_prepared(&runtime, &mut engine, &transposed_plan, &inputs).expect("second run");
    assert_eq!(
        transposed_output[0].shape(),
        &[3, 2],
        "the second plan was the first payload's plan"
    );
    assert_eq!(payload(&transposed_output[0]), vec![Df64::from_f64(3.0); 6]);

    let retraced_output =
        run_prepared(&runtime, &mut engine, &retraced_plan, &inputs).expect("third run");
    assert_eq!(
        retraced_output[0].shape(),
        &[2, 3],
        "the shared plan did not produce the first payload's shape"
    );
    assert_eq!(
        payload(&retraced_output[0]),
        payload(&wide_output[0]),
        "the plan shared by two equal payloads produced two different results"
    );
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
        .compile(&[&adjoint[0]], &[])
        .expect("first compilation");
    let mut second_compiler = GraphCompiler::new();
    let second = second_compiler
        .compile(&[&adjoint[0]], &[])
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
