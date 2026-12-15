use std::any::TypeId;

use tenferro_core_ops::all_primitive_descriptors;
use tenferro_tensor::{
    capability_entry, BackendId, CapabilityQuery, DType, OperationCapability,
    TensorBackendCapability,
};

use super::*;

#[test]
fn indexed_metal_capability_lookup_matches_linear_scan_exhaustively() {
    struct MetalTableBackend;
    impl TensorBackendCapability for MetalTableBackend {
        fn backend_id(&self) -> BackendId {
            METAL_BACKEND
        }
        fn capabilities(&self) -> &'static [OperationCapability] {
            metal_capabilities()
        }
    }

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

    let backend = MetalTableBackend;
    for desc in all_primitive_descriptors() {
        for dtype in dtypes {
            let query = CapabilityQuery::new(desc.kind, dtype);
            let linear = capability_entry(metal_capabilities(), METAL_BACKEND, query, None);
            let indexed = backend.capability(query);
            assert_eq!(
                indexed, linear,
                "TensorBackendCapability::capability mismatch for Metal ({:?}, {dtype:?})",
                desc.kind
            );
        }
    }
}
