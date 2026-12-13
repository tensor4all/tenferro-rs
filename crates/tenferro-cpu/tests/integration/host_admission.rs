//! The public CPU host-admission checks (#2694): an extension applies the
//! same payload rule as the built-in CPU operations through
//! `tenferro_cpu::validate_cpu_host_read` / `validate_cpu_host_write`.

use tenferro_cpu::{validate_cpu_host_read, validate_cpu_host_write};
use tenferro_tensor::{
    BackendStorageHandle, Error, MemoryKind, Placement, StorageBuffer, Tensor, TensorRead,
    TensorView, TensorViewMut, TensorWrite, TypedTensor,
};

fn host_tensor() -> Tensor {
    Tensor::from_vec_col_major(vec![2, 2], vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap()
}

fn backend_tensor() -> Tensor {
    Tensor::from_typed(
        TypedTensor::<f64>::from_buffer_col_major(
            vec![2, 2],
            StorageBuffer::Backend(Box::new(BackendStorageHandle::<f64>::new_with_len(11, 4))),
            Placement {
                memory_kind: MemoryKind::Device,
                device: None,
                cpu_affinity: None,
            },
        )
        .unwrap(),
    )
}

#[test]
fn host_tensor_read_and_write_are_admitted() {
    let mut host = host_tensor();
    validate_cpu_host_read("ext op", "input", &TensorRead::from_tensor(&host)).unwrap();
    validate_cpu_host_write("ext op", "output", &TensorWrite::from_tensor(&mut host)).unwrap();
}

#[test]
fn host_views_are_admitted() {
    let mut host =
        TypedTensor::<f64>::from_vec_col_major(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    validate_cpu_host_read(
        "ext op",
        "input",
        &TensorRead::from_view(TensorView::F64(host.as_view())),
    )
    .unwrap();
    validate_cpu_host_write(
        "ext op",
        "output",
        &TensorWrite::from_view(TensorViewMut::F64(host.as_view_mut())),
    )
    .unwrap();
}

#[test]
fn backend_read_is_rejected_naming_op_and_role() {
    let device = backend_tensor();
    let err =
        validate_cpu_host_read("ext op", "lhs", &TensorRead::from_tensor(&device)).unwrap_err();
    match &err {
        Error::RuntimeState { op, message } => {
            assert_eq!(*op, "ext op");
            assert!(message.contains("lhs host placement"), "{message}");
        }
        other => panic!("expected a runtime-state error, got {other:?}"),
    }
}

#[test]
fn backend_write_is_rejected_naming_op_and_role() {
    let mut device = backend_tensor();
    let err = validate_cpu_host_write("ext op", "output", &TensorWrite::from_tensor(&mut device))
        .unwrap_err();
    match &err {
        Error::RuntimeState { op, message } => {
            assert_eq!(*op, "ext op");
            assert!(message.contains("output host placement"), "{message}");
        }
        other => panic!("expected a runtime-state error, got {other:?}"),
    }
}
