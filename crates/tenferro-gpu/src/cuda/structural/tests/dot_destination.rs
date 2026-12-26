//! Device-free admission tests for contraction destinations (#3368).

use tenferro_tensor::validate::checked_shape_product;
use tenferro_tensor::{
    AllocationDomainId, AllocationId, BackendStorage, DType, Error, MemoryKind, Placement,
    StorageBuffer, Tensor, TensorScalar, TensorViewMut, TensorWrite, TypedTensor,
    TypedTensorViewMut,
};

use crate::cuda::structural::admit_dot_destination;

const OP: &str = "dot_general_read_into";

#[derive(Debug)]
struct TestStorage {
    domain: Option<AllocationDomainId>,
    len: usize,
    read_only: bool,
}

impl<T: 'static> BackendStorage<T> for TestStorage {
    fn backend_family(&self) -> &'static str {
        "test-cuda-destination"
    }

    fn len(&self) -> usize {
        self.len
    }

    fn allocation_domain(&self) -> Option<AllocationDomainId> {
        self.domain
    }

    fn allocation_id(&self) -> Option<AllocationId> {
        self.domain.map(|_| AllocationId::from_backend_id(7))
    }

    fn is_read_only(&self) -> bool {
        self.read_only
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

fn backend_tensor<T>(domain: Option<AllocationDomainId>, shape: &[usize], read_only: bool) -> Tensor
where
    T: TensorScalar + Copy + Send + Sync + 'static,
{
    let storage = TestStorage {
        domain,
        len: checked_shape_product("test", "shape", shape).expect("a small test shape"),
        read_only,
    };
    let placement = Placement {
        memory_kind: MemoryKind::Device,
        device: None,
        cpu_affinity: None,
    };
    Tensor::from_typed(
        TypedTensor::<T>::from_buffer_col_major(
            shape.to_vec(),
            StorageBuffer::Backend(Box::new(storage)),
            placement,
        )
        .expect("a compact backend tensor"),
    )
}

fn assert_unsupported(error: &Error, needle: &str) {
    assert!(matches!(error, Error::Unsupported { .. }), "got {error}");
    assert!(error.to_string().contains(needle), "got {error}");
}

#[test]
fn host_destinations_are_unsupported_without_an_implicit_transfer() {
    let domain = AllocationDomainId::fresh();
    let sentinel = [7.0_f64; 8];
    let mut owned = Tensor::from_vec_col_major(vec![2, 4], sentinel.to_vec()).expect("host tensor");
    let error = admit_dot_destination(
        domain,
        DType::F64,
        &TensorWrite::from_tensor(&mut owned),
        OP,
    )
    .expect_err("a host owned destination must be refused");
    assert_unsupported(&error, "host tensor would need an implicit transfer");
    assert!(
        error.to_string().contains("CUDA device"),
        "the refusal must name the device it refused: {error}"
    );
    assert_eq!(owned.as_slice::<f64>().expect("f64"), sentinel.as_slice());

    let mut values = sentinel;
    let view = TypedTensorViewMut::from_slice(vec![2, 2], vec![2, 4], 1, &mut values)
        .expect("a strided host destination view");
    let error = admit_dot_destination(
        domain,
        DType::F64,
        &TensorWrite::from_view(TensorViewMut::F64(view)),
        OP,
    )
    .expect_err("a host destination view must be refused");
    assert_unsupported(&error, "host view would need an implicit transfer");
    assert_eq!(values, sentinel);
}

#[test]
fn read_only_foreign_and_unsupported_dtype_destinations_are_explicit() {
    let domain = AllocationDomainId::fresh();

    let mut read_only = backend_tensor::<f64>(Some(domain), &[2, 2], true);
    let error = admit_dot_destination(
        domain,
        DType::F64,
        &TensorWrite::from_tensor(&mut read_only),
        OP,
    )
    .expect_err("a read-only destination must be refused");
    assert!(
        matches!(error, Error::ReadOnlyStorage { .. }),
        "got {error}"
    );

    let mut foreign = backend_tensor::<f64>(Some(AllocationDomainId::fresh()), &[2, 2], false);
    let error = admit_dot_destination(
        domain,
        DType::F64,
        &TensorWrite::from_tensor(&mut foreign),
        OP,
    )
    .expect_err("a foreign allocation must be refused");
    assert!(matches!(error, Error::RuntimeState { .. }), "got {error}");
    assert!(error.to_string().contains("this runtime"), "got {error}");

    let mut integer = backend_tensor::<i32>(Some(domain), &[2, 2], false);
    let error = admit_dot_destination(
        domain,
        DType::I32,
        &TensorWrite::from_tensor(&mut integer),
        OP,
    )
    .expect_err("an integer contraction destination must be refused");
    assert_unsupported(&error, "a contraction serves F32, F64, C32 and C64");
}

#[test]
fn destination_views_are_admitted_up_to_the_copy_abi_rank_limit() {
    let domain = AllocationDomainId::fresh();
    let limit = t4a_cuda_kernels::MAX_RANK;

    let mut root = backend_tensor::<f64>(Some(domain), &[8], false);
    let view = root
        .as_typed_mut::<f64>()
        .expect("f64")
        .backend_region_view_mut(vec![2, 2], vec![2, 4], 1)
        .expect("a strided view");
    admit_dot_destination(
        domain,
        DType::F64,
        &TensorWrite::from_view(TensorViewMut::F64(view)),
        OP,
    )
    .expect("a strided view within the rank limit is admitted through the same-device scratch");

    let mut single = backend_tensor::<f64>(Some(domain), &[1], false);
    let accepted = single
        .as_typed_mut::<f64>()
        .expect("f64")
        .backend_region_view_mut(vec![1; limit], vec![1; limit], 0)
        .expect("a rank-limit view");
    admit_dot_destination(
        domain,
        DType::F64,
        &TensorWrite::from_view(TensorViewMut::F64(accepted)),
        OP,
    )
    .expect("the rank limit itself is admitted");

    let mut wide_root = backend_tensor::<f64>(Some(domain), &[1], false);
    let wide = wide_root
        .as_typed_mut::<f64>()
        .expect("f64")
        .backend_region_view_mut(vec![1; limit + 1], vec![1; limit + 1], 0)
        .expect("a view past the rank limit");
    let error = admit_dot_destination(
        domain,
        DType::F64,
        &TensorWrite::from_view(TensorViewMut::F64(wide)),
        OP,
    )
    .expect_err("a destination view past the copy ABI rank must be refused");
    assert_unsupported(&error, &format!("destination view rank {}", limit + 1));
    assert!(
        error.to_string().contains("owned Tensor destination"),
        "got {error}"
    );
}
