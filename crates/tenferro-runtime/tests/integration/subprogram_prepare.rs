//! Preparing the sub-programs of an operation together with the program that
//! carries it (`docs/design/subprograms.md`).

use std::{error::Error as StdError, sync::Arc};

use tenferro_cpu::CpuEngine;
use tenferro_runtime::extension;
use tenferro_runtime::{
    assemble_executable_engine_registration, CoreCapabilityBundle, DType, EngineId,
    EngineRegistrationMetadata, EngineTarget, ExecutableEngineRegistrationConfig,
    ExecutionContextIdentity, ExecutionEngine, GraphCompiler, HardwareClassId,
    InputIngressContract, InputPlacementContract, InputSignatureContract, Prepared,
    ProviderDeviceIdentity, ProviderId, RecordedProgram, ResidentOutputContract, Runtime,
    RuntimeInputContract, StorageClass, Tensor, TensorRead, TraceContext,
};

use super::subprogram_calls::{extension_module, runtime, Apply};

/// Prepare `y = op(x, callee)` for a vector of length `len`.
fn prepare(
    runtime: &Runtime,
    engine: &CpuEngine,
    callee: &RecordedProgram,
    len: usize,
) -> Result<Prepared, Box<dyn StdError>> {
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1)?;
    let outputs = trace.add_extension_with_subprograms(
        Arc::new(Apply::Same),
        &[x.trace_value()],
        &[callee],
    )?;
    let y = trace.derive_tensor(outputs[0])?;
    let graph = GraphCompiler::new().compile(&[&y], &[&x])?;
    let tensor = Tensor::from_vec_col_major(vec![len], vec![1.0_f64; len])?;
    Ok(runtime.prepare(
        &graph,
        &[TensorRead::from_tensor(&tensor)],
        &[engine.target()],
    )?)
}

/// Returns `x`, through an extension that needs no layout specialization, so
/// its plan is a single cache entry.
fn identity() -> RecordedProgram {
    TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        Ok(extension::apply(
            Arc::new(Apply::Match),
            &[&inputs[0], &inputs[0]],
        )?)
    })
    .unwrap()
}

/// `apply(x, identity)`: a sub-program that itself has a call.
fn nested() -> RecordedProgram {
    let inner = identity();
    TraceContext::record(&[(DType::F64, 1)], |trace, inputs| {
        let outputs = trace
            .add_extension_with_subprograms(
                Arc::new(Apply::Same),
                &[inputs[0].trace_value()],
                &[&inner],
            )
            .unwrap();
        Ok(vec![trace.derive_tensor(outputs[0])?])
    })
    .unwrap()
}

#[test]
fn preparing_a_call_prepares_its_callee() -> Result<(), Box<dyn StdError>> {
    let engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let callee = identity();

    prepare(&runtime, &engine, &callee, 2)?;
    let first = runtime.cache_stats()?.prepared_plans;
    assert_eq!(first.entries, 2, "the outer plan and the callee plan");

    prepare(&runtime, &engine, &callee, 2)?;
    let second = runtime.cache_stats()?.prepared_plans;
    assert_eq!(second.entries, 2);
    assert_eq!(second.preparations, first.preparations);
    Ok(())
}

/// The plan of a program with calls belongs to one set of extents: sharing it
/// between two sizes would run the second with callees prepared for the first.
#[test]
fn every_outer_size_gets_its_own_plan() -> Result<(), Box<dyn StdError>> {
    let engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let callee = identity();

    prepare(&runtime, &engine, &callee, 2)?;
    let first = runtime.cache_stats()?.prepared_plans.preparations;
    prepare(&runtime, &engine, &callee, 3)?;

    // A second outer plan; the callee's plan does not depend on the size.
    let second = runtime.cache_stats()?.prepared_plans.preparations;
    assert_eq!(second, first + 1);
    Ok(())
}

#[test]
fn callees_of_callees_are_prepared() -> Result<(), Box<dyn StdError>> {
    let engine = CpuEngine::serial();
    let runtime = runtime(&engine);

    prepare(&runtime, &engine, &nested(), 2)?;

    assert_eq!(runtime.cache_stats()?.prepared_plans.entries, 3);
    Ok(())
}

/// A plan keeps its callees alive, so the cache charges it for them.
#[test]
fn a_plan_is_charged_for_the_callees_it_keeps() -> Result<(), Box<dyn StdError>> {
    let engine = CpuEngine::serial();
    let large = TraceContext::record(&[(DType::F64, 1)], |_, inputs| {
        let mut value = inputs[0].clone();
        for _ in 0..64 {
            value = extension::apply(Arc::new(Apply::Match), &[&value, &inputs[0]])?.remove(0);
        }
        Ok(vec![value])
    })?;
    let retained = |callee: &RecordedProgram| -> Result<(usize, usize), Box<dyn StdError>> {
        let runtime = runtime(&engine);
        prepare(&runtime, &engine, callee, 2)?;
        let with_outer = runtime.cache_stats()?.prepared_plans.retained_bytes;
        Ok((with_outer, prepare_alone(&engine, callee, 2)?))
    };
    let (small_total, small_alone) = retained(&identity())?;
    let (large_total, large_alone) = retained(&large)?;

    // Both totals hold the callee's own entry. The outer plan adds it again.
    assert!(
        large_total - small_total > (large_alone - small_alone) * 3 / 2,
        "totals {small_total} {large_total}, alone {small_alone} {large_alone}"
    );
    Ok(())
}

/// Retained bytes of the callee's program prepared on its own.
fn prepare_alone(
    engine: &CpuEngine,
    callee: &RecordedProgram,
    len: usize,
) -> Result<usize, Box<dyn StdError>> {
    let runtime = runtime(engine);
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1)?;
    let mut value = x.clone();
    for _ in callee.subprogram().program().operations() {
        value = extension::apply(Arc::new(Apply::Match), &[&value, &x])?.remove(0);
    }
    let graph = GraphCompiler::new().compile(&[&value], &[&x])?;
    let tensor = Tensor::from_vec_col_major(vec![len], vec![1.0_f64; len])?;
    runtime.prepare(
        &graph,
        &[TensorRead::from_tensor(&tensor)],
        &[engine.target()],
    )?;
    Ok(runtime.cache_stats()?.prepared_plans.retained_bytes)
}

/// Nothing about preparing a program without calls changes: one plan serves
/// every size.
#[test]
fn programs_without_calls_keep_their_specialization() -> Result<(), Box<dyn StdError>> {
    let engine = CpuEngine::serial();
    let runtime = runtime(&engine);
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1)?;
    let y = extension::apply(Arc::new(Apply::Match), &[&x, &x])?.remove(0);
    let graph = GraphCompiler::new().compile(&[&y], &[&x])?;
    for len in [2, 3] {
        let tensor = Tensor::from_vec_col_major(vec![len], vec![1.0_f64; len])?;
        runtime.prepare(
            &graph,
            &[TensorRead::from_tensor(&tensor)],
            &[engine.target()],
        )?;
    }
    assert_eq!(runtime.cache_stats()?.prepared_plans.entries, 1);
    Ok(())
}

/// Sub-programs run on the outer engine from inside an extension command, which
/// an engine that does not take host tensors cannot do.
#[test]
fn an_engine_that_does_not_take_host_tensors_is_rejected() -> Result<(), Box<dyn StdError>> {
    let (runtime, target) = device_like_runtime()?;
    let trace = TraceContext::new();
    let x = trace.input_symbolic_shape(DType::F64, 1)?;
    let outputs = trace.add_extension_with_subprograms(
        Arc::new(Apply::Same),
        &[x.trace_value()],
        &[&identity()],
    )?;
    let y = trace.derive_tensor(outputs[0])?;
    let graph = GraphCompiler::new().compile(&[&y], &[&x])?;
    let tensor = Tensor::from_vec_col_major(vec![2], vec![1.0_f64; 2])?;

    let error = runtime
        .prepare(&graph, &[TensorRead::from_tensor(&tensor)], &[target])
        .map(drop)
        .unwrap_err();

    assert!(
        error.to_string().contains("does not take host tensors"),
        "{error:?}"
    );
    Ok(())
}

/// A runtime whose one engine accepts the signature of a host tensor but not
/// the default host placement, which is how a device engine answers.
fn device_like_runtime() -> Result<(Runtime, EngineTarget), Box<dyn StdError>> {
    let engine_id = EngineId::new("tenferro.test.subprogram.device")?;
    let storage = StorageClass::new("tenferro.test.subprogram.storage")?;
    let identity = ExecutionContextIdentity::of::<CpuEngine>();
    let metadata = EngineRegistrationMetadata::new(
        engine_id.clone(),
        ProviderDeviceIdentity::new(ProviderId::new("tenferro.test.subprogram")?, "device:0")?,
        HardwareClassId::new("tenferro.test.subprogram")?,
        Arc::from(vec![storage.clone()]),
        storage,
        CoreCapabilityBundle::default(),
    );
    let ingress = InputIngressContract::new(
        InputPlacementContract::new(|_, _| false),
        InputSignatureContract::new(|_, _, _, _| true),
        RuntimeInputContract::new(|_, _| true),
        ResidentOutputContract::new(|_, _| true),
    );
    let mut builder = Runtime::builder();
    builder.register_engine(assemble_executable_engine_registration(
        ExecutableEngineRegistrationConfig::new(metadata, identity, ingress),
    )?)?;
    builder.install_extension_module(extension_module::<CpuEngine>(engine_id.clone())?)?;
    let target = EngineTarget::new(engine_id, identity, None);
    Ok((builder.build()?, target))
}
