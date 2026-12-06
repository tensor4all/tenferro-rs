//! #1790's "later backward" checkpoint, survival half.
//!
//! A forward program's factors must outlive the runtime that produced them and still serve
//! a later program. The forward runtime is dropped before the later program is built, so
//! nothing can recompute them, and the test writes to the retained storage to show that the
//! later program reads those factors rather than a fresh factorization.

use std::sync::Arc;

use tenferro_ad::semantic_extension::SemanticExtensionRuleSet;
use tenferro_cpu::CpuEngine;
use tenferro_df64_proof::ad::Df64VjpRule;
use tenferro_df64_proof::extension::{module, Df64Qr, Df64QrVjp, DF64_SCALAR_IDENTITY};
use tenferro_df64_proof::Df64;
use tenferro_runtime::extension::apply;
use tenferro_runtime::{GraphCompiler, Runtime};
use tenferro_tensor::{DType, Tensor, TensorStructural};
use tenferro_tensor::{DynRank, ErasedHostTensor, Host, TypedTensor};

mod support;
use support::run_on_engine;

fn external(values: Vec<Df64>, shape: Vec<usize>) -> Tensor {
    Tensor::external(ErasedHostTensor::new(
        TypedTensor::<_, DynRank, Host>::from_host_vec_col_major(shape, values)
            .expect("shape matches data"),
    ))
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

/// A runtime that composes the CPU engine with the contribution's module.
fn runtime() -> (Runtime, CpuEngine) {
    let engine = CpuEngine::serial();
    let mut builder = Runtime::builder();
    builder
        .register_engine(tenferro_cpu::runtime_engine_registration(&engine).expect("engine"))
        .expect("register the CPU engine");
    builder
        .install_extension_module(module().expect("module"))
        .expect("install the Df64 module");
    (builder.build().expect("runtime with the module"), engine)
}

/// Overwrite one element of a caller-owned payload, which only the storage's owner can do.
fn overwrite(tensor: &mut Tensor, index: usize, value: Df64) {
    match tensor.external_payload_mut() {
        Some(payload) => {
            payload
                .downcast_mut::<Df64>()
                .expect("external element type")
                .host_data_mut()[index] = value;
        }
        None => panic!("expected an externally defined payload"),
    }
}

#[test]
fn the_factors_outlive_the_forward_runtime_and_still_serve_a_later_program() {
    let trace = tenferro_runtime::TraceContext::new();
    // 1. The forward program runs in its own runtime and its factors leave with it.
    let (forward_runtime, mut forward_engine) = runtime();
    let input = trace
        .from_tensor_concrete_shape_declaring_scalar(
            external(vec![Df64::from_f64(3.0), Df64::from_f64(4.0)], vec![2, 1]),
            DF64_SCALAR_IDENTITY,
        )
        .expect("traced input");
    let outputs = apply(Arc::new(Df64Qr), &[&input]).expect("traced QR");

    let mut compiler = GraphCompiler::new();
    let forward = compiler
        .compile(&[&outputs[0], &outputs[1]], &[])
        .expect("compiled QR");
    let mut factors = run_on_engine(&forward_runtime, &mut forward_engine, &forward, &[])
        .expect("executed QR")
        .into_iter();
    let mut q = factors.next().expect("the factor");
    let r = factors.next().expect("the triangular factor");
    assert_eq!(payload(&r)[0].hi, 5.0);

    // The forward session ends: its runtime and engine handles are gone.
    drop(forward_runtime);

    // 2. The retained factors are still the caller's storage, so a write to one of them is
    // what the later program reads.
    overwrite(&mut q, 0, Df64::from_f64(0.3));
    overwrite(&mut q, 1, Df64::from_f64(0.4));

    // 3. A later program consumes the retained factors in a new runtime. The adjoint is
    // `Q (R R_bar^T) R^{-T}`, which for one column is `Q R_bar`, so the retained factor's
    // written values are exactly what the later program must produce.
    let q_leaf = trace
        .from_tensor_concrete_shape_declaring_scalar(q, DF64_SCALAR_IDENTITY)
        .expect("traced factor");
    let r_leaf = trace
        .from_tensor_concrete_shape_declaring_scalar(r, DF64_SCALAR_IDENTITY)
        .expect("traced triangular factor");
    let cotangent = trace
        .from_tensor_concrete_shape_declaring_scalar(
            external(vec![Df64::from_f64(1.0)], vec![1, 1]),
            DF64_SCALAR_IDENTITY,
        )
        .expect("traced cotangent");
    let adjoint = apply(
        Arc::new(Df64QrVjp::of(false, true)),
        &[&q_leaf, &r_leaf, &cotangent],
    )
    .expect("traced adjoint");

    let (later_runtime, mut later_engine) = runtime();
    let mut compiler = GraphCompiler::new();
    let program = compiler
        .compile(&[&adjoint[0]], &[])
        .expect("compiled the later program");
    let results = run_on_engine(&later_runtime, &mut later_engine, &program, &[])
        .expect("executed the later program");
    let gradient = payload(&results[0]);
    assert_eq!(gradient.len(), 2);
    assert!(
        (gradient[0] - Df64::from_f64(0.3)).abs_hi() < 1e-30,
        "the later program did not read the retained factor: {gradient:?}"
    );
    assert!(
        (gradient[1] - Df64::from_f64(0.4)).abs_hi() < 1e-30,
        "{gradient:?}"
    );

    // The extension's AD rules are what a consumer installs for the later backward pass.
    let rules = SemanticExtensionRuleSet::new()
        .with_primal_vjp(Arc::new(Df64VjpRule))
        .expect("one rule per family");
    assert!(rules
        .lookup_primal_vjp("tenferro-df64-proof.df64_ops.v1")
        .is_some());
}

#[test]
fn a_retained_value_survives_an_eager_session_it_was_computed_in() {
    // The eager path retains the same caller-owned storage, so a value computed inside an
    // admitted session is still usable after the session borrow ends.
    use tenferro_ad::EagerRuntime;

    let mut engine = CpuEngine::serial();
    let values = external(vec![Df64::from_f64(1.0), Df64::from_f64(2.0)], vec![2]);
    let retained = engine
        .to_contiguous_read(tenferro_tensor::TensorRead::from_tensor(&values))
        .expect("a contiguous read on the engine");
    assert_eq!(
        retained.dtype(),
        DType::External(std::any::TypeId::of::<Df64>())
    );
    assert_eq!(
        payload(&retained),
        vec![Df64::from_f64(1.0), Df64::from_f64(2.0)]
    );

    // And the eager runtime's own retention keeps an external payload alive the same way.
    let runtime = EagerRuntime::new().expect("cpu runtime");
    let leaf = runtime
        .with_eager_session(&mut engine, |session| {
            session.constant_from(external(vec![Df64::from_f64(7.0)], vec![1]))
        })
        .expect("eager tensor");
    drop(runtime);
    assert_eq!(
        payload(
            &leaf
                .runtime()
                .with_eager_session(&mut engine, |s| s.duplicate_value(&leaf))
                .expect("round trip")
        ),
        vec![Df64::from_f64(7.0)]
    );
}
