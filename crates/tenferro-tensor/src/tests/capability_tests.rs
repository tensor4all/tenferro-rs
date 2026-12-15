use std::any::TypeId;

use tenferro_core_ops::PrimitiveOpKind;

use crate::{
    capability_output_dtype, BackendId, CapabilityAxis, CapabilityQuery, DType,
    OperationCapability, SupportLevel, TensorBackendCapability,
};

struct DescriptorBackend;

const CAPABILITIES: &[OperationCapability] = &[
    OperationCapability {
        backend: BackendId::Cpu,
        op: PrimitiveOpKind::Add,
        dtype: DType::I32,
        output_dtype: DType::I32,
        result: SupportLevel::Native,
        read_inputs: SupportLevel::Native,
        write_output: SupportLevel::Native,
        strided_output: SupportLevel::Native,
        accumulation: SupportLevel::Unsupported,
    },
    OperationCapability {
        backend: BackendId::Cpu,
        op: PrimitiveOpKind::DotGeneral,
        dtype: DType::F64,
        output_dtype: DType::F64,
        result: SupportLevel::Native,
        read_inputs: SupportLevel::FallbackCopy,
        write_output: SupportLevel::FallbackCopy,
        strided_output: SupportLevel::Unsupported,
        accumulation: SupportLevel::FallbackCopy,
    },
    OperationCapability {
        backend: BackendId::Cpu,
        op: PrimitiveOpKind::Mul,
        dtype: DType::External(TypeId::of::<u8>()),
        output_dtype: DType::External(TypeId::of::<u8>()),
        result: SupportLevel::Native,
        read_inputs: SupportLevel::Native,
        write_output: SupportLevel::Native,
        strided_output: SupportLevel::Unsupported,
        accumulation: SupportLevel::Unsupported,
    },
];

impl TensorBackendCapability for DescriptorBackend {
    fn backend_id(&self) -> BackendId {
        BackendId::Cpu
    }

    fn capabilities(&self) -> &'static [OperationCapability] {
        CAPABILITIES
    }
}

#[test]
fn support_levels_order_copy_fallback_between_unsupported_and_native() {
    assert!(!SupportLevel::Unsupported.is_supported());
    assert!(SupportLevel::FallbackCopy.is_supported());
    assert!(SupportLevel::Native.is_supported());
    assert!(SupportLevel::Native > SupportLevel::FallbackCopy);
    assert!(SupportLevel::FallbackCopy > SupportLevel::Unsupported);
}

#[test]
fn backend_capability_query_reports_axis_specific_support() {
    let backend = DescriptorBackend;
    let add = backend
        .capability(CapabilityQuery::new(PrimitiveOpKind::Add, DType::I32))
        .expect("add/i32 entry should exist");

    assert_eq!(add.backend, BackendId::Cpu);
    assert_eq!(add.axis(CapabilityAxis::OwnedResult), SupportLevel::Native);
    assert_eq!(add.axis(CapabilityAxis::ReadInputs), SupportLevel::Native);
    assert_eq!(add.axis(CapabilityAxis::WriteOutput), SupportLevel::Native);
    assert_eq!(
        add.axis(CapabilityAxis::StridedOutput),
        SupportLevel::Native
    );
    assert_eq!(
        add.axis(CapabilityAxis::Accumulation),
        SupportLevel::Unsupported
    );

    let dot = backend
        .capability(CapabilityQuery::new(
            PrimitiveOpKind::DotGeneral,
            DType::F64,
        ))
        .expect("dot/f64 entry should exist");
    assert_eq!(
        dot.axis(CapabilityAxis::ReadInputs),
        SupportLevel::FallbackCopy
    );
    assert_eq!(
        dot.axis(CapabilityAxis::WriteOutput),
        SupportLevel::FallbackCopy
    );
    assert_eq!(
        dot.axis(CapabilityAxis::Accumulation),
        SupportLevel::FallbackCopy
    );

    assert!(
        backend
            .capability(CapabilityQuery::new(PrimitiveOpKind::Add, DType::Bool))
            .is_none(),
        "missing descriptor entries remain explicit rather than guessed"
    );
}

#[test]
fn backend_ids_report_stable_names() {
    assert_eq!(BackendId::Cpu.as_str(), "cpu");
    assert_eq!(BackendId::Cuda.as_str(), "cuda");
    assert_eq!(BackendId::WebGpu.as_str(), "webgpu");
    assert_eq!(BackendId::Other("custom").as_str(), "custom");
    assert_eq!(BackendId::Other("custom").to_string(), "custom");
}

#[test]
fn capability_output_dtype_reuses_catalog_dtype_policy() {
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Compare, DType::I64),
        Some(DType::Bool)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Abs, DType::C32),
        Some(DType::F32)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Add, DType::C64),
        Some(DType::C64)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Compare, DType::Bool),
        Some(DType::Bool)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Div, DType::I32),
        Some(DType::I32)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Rem, DType::I64),
        Some(DType::I64)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Pow, DType::I32),
        Some(DType::I32)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Add, DType::Bool),
        None
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Sqrt, DType::F32),
        Some(DType::F32)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Sqrt, DType::I32),
        None
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Exp, DType::C64),
        Some(DType::C64)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Exp, DType::I64),
        None
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Abs, DType::F32),
        Some(DType::F32)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Abs, DType::F64),
        Some(DType::F64)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Abs, DType::I32),
        Some(DType::I32)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Abs, DType::I64),
        Some(DType::I64)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Abs, DType::C64),
        Some(DType::F64)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Abs, DType::Bool),
        None
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Compare, DType::C64),
        None
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Select, DType::C32),
        Some(DType::C32)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Convert, DType::Bool),
        Some(DType::Bool)
    );
    assert_eq!(
        capability_output_dtype(PrimitiveOpKind::Constant, DType::I64),
        Some(DType::I64)
    );
}

#[test]
fn static_indexed_capability_lookup_matches_linear_scan_across_all_ops_and_dtypes() {
    use tenferro_core_ops::all_primitive_descriptors;

    let dtypes = [
        DType::F32,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::Bool,
        DType::C32,
        DType::C64,
        DType::External(TypeId::of::<u8>()),
    ];
    let backend = DescriptorBackend;
    for desc in all_primitive_descriptors() {
        for dtype in dtypes {
            let query = CapabilityQuery::new(desc.kind, dtype);
            let expected = crate::capability_entry(CAPABILITIES, BackendId::Cpu, query, None);
            assert_eq!(
                backend.capability(query),
                expected,
                "indexed capability mismatch for ({:?}, {dtype:?})",
                desc.kind
            );
        }
    }
}

#[test]
fn external_dtype_capability_matches_the_linear_scan() {
    // An externally defined scalar has no row in the static dtype table, so the
    // indexed lookup has to hand this query back to the scan.
    let query = CapabilityQuery::new(PrimitiveOpKind::Mul, DType::External(TypeId::of::<u8>()));
    let expected = crate::capability_entry(CAPABILITIES, BackendId::Cpu, query, None)
        .expect("the fixture must declare an External row, or this test is vacuous");
    assert_eq!(DescriptorBackend.capability(query), Some(expected));
}
