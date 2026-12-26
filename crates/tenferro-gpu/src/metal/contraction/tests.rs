use tenferro_core_ops::PrimitiveOpKind;
use tenferro_tensor::validate::checked_shape_product;
use tenferro_tensor::{
    capability_entry, AllocationId, BackendStorage, CapabilityAxis, CapabilityQuery,
    ContractionScalar, DType, Error, MemoryKind, Placement, StorageBuffer, Tensor, TensorScalar,
    TensorViewMut, TypedTensor, TypedTensorViewMut,
};

use super::super::capability::{metal_capabilities, METAL_BACKEND};
use super::*;

/// Backend storage with a domain and no reachable elements: any host access through it is an
/// error, so a test that gets the expected refusal has also shown that nothing was touched.
#[derive(Debug)]
struct Untouchable {
    domain: AllocationDomainId,
    len: usize,
    read_only: bool,
}

impl<T: 'static> BackendStorage<T> for Untouchable {
    fn backend_family(&self) -> &'static str {
        "test-untouchable"
    }
    fn len(&self) -> usize {
        self.len
    }
    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        Some(self.domain)
    }
    fn allocation_id(&self) -> Option<AllocationId> {
        Some(AllocationId::from_backend_id(1))
    }
    fn is_read_only(&self) -> bool {
        self.read_only
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn shared<T>(domain: AllocationDomainId, shape: &[usize], read_only: bool) -> Tensor
where
    T: TensorScalar + Copy + Send + Sync + 'static,
{
    let storage = Untouchable {
        domain,
        len: checked_shape_product("test", "shape", shape).expect("a small test shape"),
        read_only,
    };
    let placement = Placement {
        memory_kind: MemoryKind::Managed,
        device: None,
        cpu_affinity: None,
    };
    Tensor::from_typed(
        TypedTensor::<T>::from_buffer_col_major(
            shape.to_vec(),
            StorageBuffer::Backend(Box::new(storage)),
            placement,
        )
        .expect("a compact shared tensor"),
    )
}

fn matmul() -> DotGeneralConfig {
    DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: Default::default(),
        rhs_batch_dims: Default::default(),
    }
}

/// The refusal of a 2x2 product of `T` operands in `domain`.
fn refusal<T>(
    domain: AllocationDomainId,
    accumulation: DotGeneralAccumulation,
    out: TensorWrite<'_>,
) -> Error
where
    T: TensorScalar + Copy + Send + Sync + 'static,
{
    let lhs = shared::<T>(domain, &[2, 2], false);
    let rhs = shared::<T>(domain, &[2, 2], false);
    refuse_destination(
        domain,
        &TensorRead::from_tensor(&lhs),
        &TensorRead::from_tensor(&rhs),
        &matmul(),
        accumulation,
        &out,
    )
    .expect_err("Metal admits no destination contraction")
}

fn assert_unsupported(error: &Error, needle: &str) {
    assert!(matches!(error, Error::Unsupported { .. }), "got {error}");
    assert!(error.to_string().contains(needle), "got {error}");
}

fn overwrite(dtype: DType) -> DotGeneralAccumulation {
    DotGeneralAccumulation::overwrite(dtype).expect("a contraction dtype")
}

#[test]
fn the_table_separates_allocating_from_destination_support() {
    let supported = |op, dtype, axis| {
        capability_entry(
            metal_capabilities(),
            METAL_BACKEND,
            CapabilityQuery::new(op, dtype),
            Some(axis),
        )
        .is_some()
    };
    let writing = [
        CapabilityAxis::WriteOutput,
        CapabilityAxis::StridedOutput,
        CapabilityAxis::Accumulation,
    ];
    // An allocating row implies nothing about destinations.
    assert!(supported(
        PrimitiveOpKind::Add,
        DType::F32,
        CapabilityAxis::OwnedResult
    ));
    for axis in writing {
        assert!(!supported(PrimitiveOpKind::Add, DType::F32, axis));
    }
    // A contraction is served on no axis for any dtype.
    for dtype in [DType::F32, DType::C32, DType::F64, DType::C64] {
        for axis in [CapabilityAxis::OwnedResult, CapabilityAxis::ReadInputs]
            .into_iter()
            .chain(writing)
        {
            assert!(
                !supported(PrimitiveOpKind::DotGeneral, dtype, axis),
                "{dtype:?} {axis:?}"
            );
        }
    }
}

#[test]
fn every_coefficient_and_conjugation_is_refused_for_the_gpu_dtypes() {
    let domain = AllocationDomainId::fresh();
    let mut real = shared::<f32>(domain, &[2, 2], false);
    let mut complex = shared::<num_complex::Complex32>(domain, &[2, 2], false);
    let c32 = |re, im| ContractionScalar::C32(num_complex::Complex32::new(re, im));
    for (lhs_conj, rhs_conj) in [(false, false), (true, false), (false, true), (true, true)] {
        for (alpha, beta) in [(1.0, 0.0), (1.0, 1.0), (0.5, -2.0), (0.0, 1.0)] {
            let accumulation = |alpha, beta| DotGeneralAccumulation {
                lhs_conj,
                rhs_conj,
                alpha,
                beta,
            };
            let error = refusal::<f32>(
                domain,
                accumulation(ContractionScalar::F32(alpha), ContractionScalar::F32(beta)),
                TensorWrite::from_tensor(&mut real),
            );
            assert_unsupported(&error, "contractions");
            let error = refusal::<num_complex::Complex32>(
                domain,
                accumulation(c32(alpha, 0.5), c32(beta, 0.0)),
                TensorWrite::from_tensor(&mut complex),
            );
            assert_unsupported(&error, "contractions");
        }
    }
}

#[test]
fn double_precision_names_the_paired_cpu_engine() {
    let domain = AllocationDomainId::fresh();
    let mut out = shared::<f64>(domain, &[2, 2], false);
    let error = refusal::<f64>(
        domain,
        overwrite(DType::F64),
        TensorWrite::from_tensor(&mut out),
    );
    assert_unsupported(&error, "CpuEngine");
    let mut out = shared::<num_complex::Complex64>(domain, &[2, 2], false);
    let error = refusal::<num_complex::Complex64>(
        domain,
        overwrite(DType::C64),
        TensorWrite::from_tensor(&mut out),
    );
    assert_unsupported(&error, "CpuEngine");
}

#[test]
fn a_strided_shared_destination_is_refused() {
    let domain = AllocationDomainId::fresh();
    let mut root = shared::<f32>(domain, &[8], false);
    let region = root
        .as_typed_mut::<f32>()
        .expect("an f32 root")
        .backend_region_view_mut(vec![2, 2], vec![2, 4], 1)
        .expect("a strided region of the root");
    let error = refusal::<f32>(
        domain,
        overwrite(DType::F32),
        TensorWrite::from_view(TensorViewMut::F32(region)),
    );
    assert_unsupported(&error, "contractions");
}

#[test]
fn a_destination_outside_the_domain_is_refused() {
    let domain = AllocationDomainId::fresh();
    let mut foreign = shared::<f32>(AllocationDomainId::fresh(), &[2, 2], false);
    let error = refusal::<f32>(
        domain,
        overwrite(DType::F32),
        TensorWrite::from_tensor(&mut foreign),
    );
    assert!(matches!(error, Error::RuntimeState { .. }), "got {error}");
    assert!(error.to_string().contains("another Metal context"));

    // Host destinations, compact and strided: the sentinels survive.
    let mut values = [7.0_f32; 8];
    for strides in [vec![1, 2], vec![2, 4]] {
        let view = TypedTensorViewMut::from_slice(vec![2, 2], strides, 0, &mut values)
            .expect("a host destination view");
        let error = refusal::<f32>(
            domain,
            DotGeneralAccumulation::add_to(DType::F32).expect("an f32 accumulation"),
            TensorWrite::from_view(TensorViewMut::F32(view)),
        );
        assert_unsupported(&error, "not a shared allocation");
    }
    assert_eq!(values, [7.0; 8]);
}

#[test]
fn metadata_and_read_only_errors_come_before_the_capability_refusal() {
    let domain = AllocationDomainId::fresh();
    let mut wrong_shape = shared::<f32>(domain, &[2, 3], false);
    let error = refusal::<f32>(
        domain,
        overwrite(DType::F32),
        TensorWrite::from_tensor(&mut wrong_shape),
    );
    assert!(matches!(error, Error::Validation { .. }), "got {error}");

    let mut wrong_dtype = shared::<num_complex::Complex32>(domain, &[2, 2], false);
    let error = refusal::<f32>(
        domain,
        overwrite(DType::F32),
        TensorWrite::from_tensor(&mut wrong_dtype),
    );
    assert!(matches!(error, Error::Validation { .. }), "got {error}");

    let mut out = shared::<f32>(domain, &[2, 2], false);
    let error = refusal::<f32>(
        domain,
        overwrite(DType::C32),
        TensorWrite::from_tensor(&mut out),
    );
    assert!(matches!(error, Error::Validation { .. }), "got {error}");

    let mut read_only = shared::<f32>(domain, &[2, 2], true);
    let error = refusal::<f32>(
        domain,
        overwrite(DType::F32),
        TensorWrite::from_tensor(&mut read_only),
    );
    assert!(
        matches!(error, Error::ReadOnlyStorage { .. }),
        "got {error}"
    );
}
