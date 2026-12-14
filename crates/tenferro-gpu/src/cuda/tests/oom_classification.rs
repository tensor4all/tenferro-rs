//! tenferro-rs #3126: a device out-of-memory from `t4a-cuda-runtime` must surface as
//! `ErrorKind::OutOfMemory` with the requested size, and every other source must keep the
//! runtime-state classification. These tests build the t4a errors directly; they allocate nothing.

use std::error::Error as _;

use tenferro_tensor::ErrorKind;

use crate::cuda::error::runtime_source;

#[test]
fn a_pool_out_of_memory_is_typed_with_its_size() {
    let error = runtime_source(
        "cuda allocate",
        t4a_cuda_runtime::Error::OutOfMemory { bytes: 3 << 30 },
    );
    assert_eq!(error.kind(), ErrorKind::OutOfMemory);
    assert_eq!(error.requested_bytes(), Some(3 << 30));
    assert!(matches!(
        error,
        crate::Error::OutOfMemory {
            op: "cuda allocate",
            ..
        }
    ));
    // The t4a error stays reachable for diagnostics.
    let source = error.source().expect("the t4a error is the source");
    assert!(matches!(
        source.downcast_ref::<t4a_cuda_runtime::Error>(),
        Some(t4a_cuda_runtime::Error::OutOfMemory { bytes }) if *bytes == 3 << 30
    ));
}

#[test]
fn backpressure_and_other_t4a_failures_stay_runtime_state() {
    for source in [
        t4a_cuda_runtime::Error::Backpressure { bytes: 1024 },
        t4a_cuda_runtime::Error::Closed,
        t4a_cuda_runtime::Error::ForeignDomain,
    ] {
        let error = runtime_source("cuda allocate", source);
        assert_eq!(error.kind(), ErrorKind::RuntimeState, "{error}");
        assert_eq!(error.requested_bytes(), None);
    }
}

#[test]
fn a_non_t4a_source_stays_runtime_state() {
    let error = runtime_source("cuda pending", std::io::Error::other("out of memory"));
    assert_eq!(error.kind(), ErrorKind::RuntimeState);
    assert_eq!(error.requested_bytes(), None);
}

#[test]
fn cutensor_workspace_out_of_memory_takes_the_oom_path() {
    let gpu_error =
        crate::cuda::cutensor::map_pool_alloc_error(t4a_cuda_runtime::Error::OutOfMemory {
            bytes: 2 << 30,
        });
    assert_eq!(gpu_error.kind(), crate::gpu::SeamError::OutOfMemory);
    let error = runtime_source("dot_general_read", gpu_error);
    assert_eq!(error.kind(), ErrorKind::OutOfMemory);
    assert_eq!(error.requested_bytes(), Some(2 << 30));
    assert!(error
        .source()
        .and_then(|source| source.downcast_ref::<crate::gpu::GpuError>())
        .is_some());

    let backpressure =
        crate::cuda::cutensor::map_pool_alloc_error(t4a_cuda_runtime::Error::Backpressure {
            bytes: 1024,
        });
    assert_eq!(backpressure.kind(), crate::gpu::SeamError::Unavailable);
    let non_oom = runtime_source("dot_general_read", backpressure);
    assert_eq!(non_oom.kind(), ErrorKind::RuntimeState);
    assert_eq!(non_oom.requested_bytes(), None);
}
