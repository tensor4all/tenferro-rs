//! Host unit tests for raw CUDA session helpers, and the device test that pins what a scratch
//! request charges (issue #3093).

use super::{checked_output_bytes, Session};

#[test]
fn checked_output_bytes_accepts_scalars_empty_shapes_and_rejects_overflow() {
    assert_eq!(
        checked_output_bytes::<f32>(&[], "raw_unit_scalar").expect("scalar f32 byte count"),
        std::mem::size_of::<f32>()
    );
    assert_eq!(
        checked_output_bytes::<f32>(&[2, 3], "raw_unit_matrix").expect("2x3 f32 byte count"),
        24
    );
    assert_eq!(
        checked_output_bytes::<f64>(&[0, 3], "raw_unit_empty").expect("empty f64 byte count"),
        0
    );
    assert!(
        checked_output_bytes::<f32>(&[usize::MAX, 2], "raw_unit_count_overflow").is_err(),
        "element-count overflow must be rejected before allocating"
    );
    assert!(
        checked_output_bytes::<f64>(&[usize::MAX / 4], "raw_unit_byte_overflow").is_err(),
        "byte-length overflow must be rejected before allocating"
    );
    assert!(
        checked_output_bytes::<bool>(&[0, isize::MAX as usize + 1], "raw_unit_layout_overflow")
            .is_err(),
        "an extent that overflows column-major metadata must be rejected even for zero-byte shapes"
    );
}

/// The device scratch requests below are larger than the whole pending host budget.
const PENDING_HOST_BUDGET: usize = 1 << 20;
const SCRATCH_BYTES: usize = 4 << 20;

fn runtime_with_a_small_pending_budget() -> Option<crate::cuda::CudaRuntime> {
    if !crate::cuda::gpu_available() {
        return None;
    }
    let config = t4a_cuda_runtime::Config {
        max_chunk_bytes: PENDING_HOST_BUDGET,
        max_idle_pinned_bytes: PENDING_HOST_BUDGET,
        pending_host_budget: PENDING_HOST_BUDGET,
        ..t4a_cuda_runtime::Config::default()
    };
    Some(
        crate::cuda::CudaRuntime::with_config(crate::cuda::CudaDeviceId::from_ordinal(0), config)
            .expect("runtime with a small pending host budget"),
    )
}

/// Device scratch is not a host lease: a request above the pending host budget still succeeds.
///
/// The session is built here, rather than through an engine, because only a crate-internal test can
/// open the runtime with the small `pending_host_budget` this case needs.
#[test]
#[ignore = "requires CUDA"]
fn device_scratch_above_the_pending_host_budget_is_handed_out() {
    let Some(runtime) = runtime_with_a_small_pending_budget() else {
        return;
    };
    let caches = std::cell::RefCell::new(tenferro_runtime::ExtensionCacheStore::default());
    let resource_inits = std::cell::Cell::new(0u64);
    // SAFETY: the closure only allocates scratch in this runtime's domain and registers it with
    // this scope; it enqueues no work that reads or writes bytes.
    let observed = unsafe {
        runtime.with_raw_locked(Vec::new(), |scope| {
            let session = Session {
                runtime: runtime.clone(),
                scope,
                caches: &caches,
                resource_inits: &resource_inits,
            };
            let zeroed = session.alloc_bytes(SCRATCH_BYTES, "raw scratch budget")?;
            let uninit = session.alloc_bytes_uninit(SCRATCH_BYTES, "raw scratch budget")?;
            assert_eq!(zeroed.byte_len(), SCRATCH_BYTES);
            assert_eq!(uninit.byte_len(), SCRATCH_BYTES);
            let mut addresses = Vec::new();
            zeroed.with_ptr(|pointer| addresses.push(pointer as usize));
            uninit.with_ptr(|pointer| addresses.push(pointer as usize));
            Ok(addresses)
        })
    }
    .and_then(|result| result)
    .expect("a device scratch request larger than the pending host budget must not be refused");
    assert!(
        observed.iter().all(|address| *address != 0),
        "each scratch request has a device address: {observed:?}"
    );
    runtime.synchronize().expect("synchronize after the scope");
    let stats = runtime.stats().expect("runtime stats");
    assert_eq!(
        stats.retirement.pending_records, 0,
        "the scratch keepalives retire with the scope"
    );
    assert_eq!(
        stats.live_allocations, 0,
        "the stream-ordered free releases both scratch buffers"
    );
}
