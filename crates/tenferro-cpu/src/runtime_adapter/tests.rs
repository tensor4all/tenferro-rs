use tenferro_runtime::program::CoreSemanticOp;
use tenferro_runtime::{
    CompareDir, DType, DotGeneralConfig, LayoutSpecialization, MinimumInputRequirements,
};
use tenferro_tensor::{GatherConfig, PadConfig, Placement, ScatterConfig, SliceConfig};

use super::{cpu_operation_kind, minimum_input_requirements, CpuPreparedKind};

#[test]
fn managed_ingress_requires_a_registered_matching_allocation_domain() {
    use tenferro_tensor::{AllocationDomainId, MemoryKind};
    let own = AllocationDomainId::fresh();
    let foreign = AllocationDomainId::fresh();
    let mut placement = Placement {
        memory_kind: MemoryKind::Managed,
        device: None,
        cpu_affinity: None,
    };
    assert!(super::cpu_input_signature(
        &placement,
        Some("managed"),
        Some(own),
        Some(own)
    ));
    for (family, input, registered) in [
        (Some("managed"), Some(foreign), Some(own)),
        (Some("managed"), None, Some(own)),
        (Some("managed"), Some(own), None),
        (None, Some(own), Some(own)),
        (None, None, Some(own)),
    ] {
        assert!(!super::cpu_input_signature(
            &placement, family, input, registered
        ));
    }
    placement.memory_kind = MemoryKind::Device;
    assert!(!super::cpu_input_signature(
        &placement,
        Some("managed"),
        Some(own),
        Some(own)
    ));
}

#[test]
fn public_cpu_runtime_registration_exposes_complete_preparation_capabilities() {
    let backend = crate::CpuEngine::serial();

    let registration = crate::runtime_engine_registration(&backend).expect("CPU registration");

    assert_eq!(registration.engine_id().as_str(), "tenferro-cpu.default.v1");
    let capabilities = registration.capabilities();
    assert!(capabilities.elementwise().is_some());
    assert!(capabilities.reduction().is_some());
    assert!(capabilities.indexing().is_some());
    assert!(capabilities.dot_general().is_some());
    assert!(capabilities.layout().is_some());
    assert_eq!(
        registration
            .provider_device_identity()
            .provider_id()
            .as_str(),
        crate::cpu_provider_id()
    );
    assert_eq!(
        registration.provider_device_identity().target_identity(),
        "host"
    );
}

// A build compiles exactly one CPU backend, so a single backend is registered
// under the caller's engine IDs and reports the compiled provider identity.
#[test]
fn public_cpu_runtime_registration_uses_the_compiled_provider_under_caller_engine_ids() {
    use tenferro_runtime::{EngineId, Runtime};

    let backend = crate::test_support::cpu_engine(1).expect("CPU backend");
    let primary = crate::runtime_engine_registration_with_id(
        &backend,
        EngineId::new("tenferro-cpu.primary.identity.v1").expect("primary engine ID"),
    )
    .expect("primary CPU registration");
    let secondary = crate::runtime_engine_registration_with_id(
        &backend,
        EngineId::new("tenferro-cpu.secondary.identity.v1").expect("secondary engine ID"),
    )
    .expect("secondary CPU registration");

    assert_eq!(
        primary.provider_device_identity().provider_id().as_str(),
        crate::cpu_provider_id()
    );
    assert_eq!(
        primary.provider_device_identity(),
        secondary.provider_device_identity()
    );

    let mut builder = Runtime::builder();
    builder
        .register_engine(primary)
        .expect("register primary CPU engine");
    // One compiled provider owns one device target, so a second registration of
    // the same provider is rejected rather than aliased.
    let duplicate = builder.register_engine(secondary);
    assert!(
        matches!(
            duplicate,
            Err(tenferro_runtime::RuntimeConfigError::DuplicateProviderDeviceTarget { .. })
        ),
        "a second engine for one compiled provider must be rejected: {duplicate:?}"
    );
    assert_eq!(
        builder
            .build()
            .expect("runtime")
            .snapshot()
            .unwrap()
            .engine_count(),
        1
    );
}

#[test]
fn cpu_family_minimum_specialization_matches_adapter_contract() {
    let metadata = MinimumInputRequirements::new().with_dtype().with_rank();
    let shapes = metadata.with_concrete_dimensions();
    for (kind, expected) in [
        (CpuPreparedKind::Elementwise, metadata),
        (CpuPreparedKind::Reduction, metadata),
        (CpuPreparedKind::Indexing, shapes),
        (
            CpuPreparedKind::DotGeneral,
            shapes.with_layout(LayoutSpecialization::Class),
        ),
        (CpuPreparedKind::Layout, metadata),
    ] {
        assert_eq!(minimum_input_requirements(kind), expected, "{kind}");
    }
}

#[test]
fn current_core_vocabulary_has_explicit_cpu_family_classification() {
    let cases = all_current_core_variants();
    assert_eq!(cases.len(), 50);
    for (operation, expected) in cases {
        assert_eq!(
            cpu_operation_kind(&operation),
            Some(expected),
            "{operation:?}"
        );
    }
}

fn all_current_core_variants() -> Vec<(CoreSemanticOp, CpuPreparedKind)> {
    use CpuPreparedKind::{DotGeneral, Elementwise, Indexing, Layout, Reduction};

    vec![
        (CoreSemanticOp::Add, Elementwise),
        (CoreSemanticOp::Sub, Elementwise),
        (CoreSemanticOp::Mul, Elementwise),
        (CoreSemanticOp::Neg, Elementwise),
        (CoreSemanticOp::Conj, Elementwise),
        (
            CoreSemanticOp::DotGeneral {
                config: DotGeneralConfig {
                    lhs_contracting_dims: [1].as_slice().into(),
                    rhs_contracting_dims: [0].as_slice().into(),
                    lhs_batch_dims: [].as_slice().into(),
                    rhs_batch_dims: [].as_slice().into(),
                },
            },
            DotGeneral,
        ),
        (CoreSemanticOp::Transpose { perm: vec![1, 0] }, Layout),
        (
            CoreSemanticOp::Reshape {
                to_shape: vec![1_usize.into()],
            },
            Layout,
        ),
        (
            CoreSemanticOp::BroadcastInDim {
                shape: vec![1_usize.into()],
                dims: vec![0],
            },
            Layout,
        ),
        (
            CoreSemanticOp::Convert {
                from: DType::F32,
                to: DType::F64,
            },
            Layout,
        ),
        (
            CoreSemanticOp::Constant {
                dtype: DType::F64,
                bytes: vec![0; 8],
            },
            Layout,
        ),
        (CoreSemanticOp::ReduceSum { axes: vec![0] }, Reduction),
        (CoreSemanticOp::Div, Elementwise),
        (CoreSemanticOp::Rem, Elementwise),
        (CoreSemanticOp::Abs, Elementwise),
        (CoreSemanticOp::Sign, Elementwise),
        (CoreSemanticOp::Maximum, Elementwise),
        (CoreSemanticOp::Minimum, Elementwise),
        (CoreSemanticOp::Compare(CompareDir::Eq), Elementwise),
        (CoreSemanticOp::Select, Elementwise),
        (CoreSemanticOp::Clamp, Elementwise),
        (CoreSemanticOp::Exp, Elementwise),
        (CoreSemanticOp::Log, Elementwise),
        (CoreSemanticOp::Sin, Elementwise),
        (CoreSemanticOp::Cos, Elementwise),
        (CoreSemanticOp::Tanh, Elementwise),
        (CoreSemanticOp::Sqrt, Elementwise),
        (CoreSemanticOp::Rsqrt, Elementwise),
        (CoreSemanticOp::Pow, Elementwise),
        (CoreSemanticOp::Expm1, Elementwise),
        (CoreSemanticOp::Log1p, Elementwise),
        (
            CoreSemanticOp::ExtractDiag {
                axis_a: 0,
                axis_b: 1,
            },
            Layout,
        ),
        (
            CoreSemanticOp::EmbedDiag {
                axis_a: 0,
                axis_b: 1,
            },
            Layout,
        ),
        (CoreSemanticOp::Tril { k: 0 }, Layout),
        (CoreSemanticOp::Triu { k: 0 }, Layout),
        (
            CoreSemanticOp::Gather(GatherConfig {
                offset_dims: vec![1],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                index_vector_dim: 1,
                slice_sizes: vec![1],
            }),
            Indexing,
        ),
        (
            CoreSemanticOp::GatherDynamicSliceSizes {
                offset_dims: vec![1],
                collapsed_slice_dims: vec![0],
                start_index_map: vec![0],
                index_vector_dim: 1,
                slice_sizes: vec![1_usize.into()],
            },
            Indexing,
        ),
        (
            CoreSemanticOp::Scatter(ScatterConfig {
                update_window_dims: vec![0],
                inserted_window_dims: vec![0],
                scatter_dims_to_operand_dims: vec![0],
                index_vector_dim: 1,
            }),
            Indexing,
        ),
        (
            CoreSemanticOp::Slice(SliceConfig {
                starts: vec![0],
                limits: vec![1],
                strides: vec![1],
            }),
            Indexing,
        ),
        (
            CoreSemanticOp::DynamicSlice {
                slice_sizes: vec![1],
            },
            Indexing,
        ),
        (CoreSemanticOp::DynamicUpdateSlice, Indexing),
        (
            CoreSemanticOp::Pad(PadConfig {
                edge_padding_low: vec![0],
                edge_padding_high: vec![0],
                interior_padding: vec![0],
            }),
            Indexing,
        ),
        (
            CoreSemanticOp::Concatenate {
                axis: 0,
                input_count: 2,
            },
            Indexing,
        ),
        (CoreSemanticOp::Reverse { axes: vec![0] }, Indexing),
        (CoreSemanticOp::ShapeOf { axis: 0 }, Indexing),
        (CoreSemanticOp::DynamicTruncate { axis: 0 }, Indexing),
        (CoreSemanticOp::PadToMatch { axis: 0 }, Indexing),
        (CoreSemanticOp::ReduceProd { axes: vec![0] }, Reduction),
        (CoreSemanticOp::ReduceMax { axes: vec![0] }, Reduction),
        (CoreSemanticOp::ReduceMin { axes: vec![0] }, Reduction),
    ]
}

#[test]
fn extension_store_round_trip_moves_the_store_without_a_placeholder() {
    use tenferro_runtime::{ExecutionEngine, ExtensionCacheKey};

    let mut engine = crate::CpuEngine::serial();
    let key = ExtensionCacheKey::new("tenferro-cpu.test.extension-round-trip.v1", "entries", 3);
    let mut caches = engine.take_extension_caches();
    assert!(
        engine.extension_caches.is_none(),
        "a lent-out store leaves no placeholder store in the engine"
    );
    caches.put(key, 11_u64, 0);
    engine.restore_extension_caches(caches);

    let mut caches = engine.take_extension_caches();
    assert_eq!(caches.get::<u64>(&key), Some(&11));
    engine.restore_extension_caches(caches);
    assert_eq!(engine.runtime_cache_stats().entries, 1);
}

#[test]
fn event_domain_driver_is_the_engines_one_driver() {
    use std::sync::Arc;
    use tenferro_runtime::ExecutionEngine;
    let engine = crate::CpuEngine::serial();
    let first = engine.event_domain_driver();
    let second = engine.event_domain_driver();
    assert!(
        Arc::ptr_eq(&first, &second),
        "a run takes a clone of the engine's driver instead of building one (#2834)"
    );
}
