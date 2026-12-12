//! The `TENFERRO_CUDA_ALLOCATOR` switch, trace formatting, and device tests for tensor storage
//! routed through `t4a_cuda_runtime::CachingAllocator` (#3030).

use std::ffi::OsStr;

use super::{choice_from, format_stats, AllocatorChoice};

#[test]
fn the_old_pool_stays_the_default_and_only_vmm_selects_the_caching_allocator() {
    assert_eq!(choice_from(None), AllocatorChoice::Pool);
    for value in ["", "pool", "0", "1", "on", "vmm2", "cuda"] {
        assert_eq!(
            choice_from(Some(OsStr::new(value))),
            AllocatorChoice::Pool,
            "{value:?}"
        );
    }
    for value in ["vmm", "VMM", " vmm\n"] {
        assert_eq!(
            choice_from(Some(OsStr::new(value))),
            AllocatorChoice::Vmm,
            "{value:?}"
        );
    }
}

#[test]
fn caching_allocator_stats_format_names_every_counter() {
    let stats = t4a_cuda_runtime::CachingAllocatorStats {
        allocated_bytes: 1024,
        reserved_bytes: 2_097_152,
        active_bytes: 1536,
        segments: 2,
        num_alloc_retries: 1,
        num_ooms: 0,
        num_sync_all_streams: 1,
        num_device_alloc: 3,
        num_device_free: 1,
    };
    let line = format_stats(&stats);
    assert_eq!(
        line,
        "allocated_bytes 1024 reserved_bytes 2097152 active_bytes 1536 segments 2 \
         num_alloc_retries 1 num_ooms 0 num_sync_all_streams 1 \
         num_device_alloc 3 num_device_free 1"
    );
}

/// With `AllocatorChoice::Vmm`, tensor uploads and allocations come from `CachingAllocator`
/// (no `CUmemoryPool`), freed blocks are reused without new physical mappings, and `trim_pool(0)`
/// returns cached pages to the driver.
#[test]
#[ignore = "requires CUDA"]
fn tensor_storage_uses_the_caching_allocator_and_reuses_freed_blocks() {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaRuntime};

    assert!(gpu_available(), "CUDA test requires an available device");
    let runtime = CudaRuntime::with_allocator(
        CudaDeviceId::from_ordinal(0),
        t4a_cuda_runtime::Config::default(),
        AllocatorChoice::Vmm,
    )
    .expect("open runtime with caching allocator for storage reuse test");
    assert!(runtime.caching_allocator_enabled());
    assert_eq!(runtime.stats().expect("runtime stats").pool_id, 0);

    let payload = vec![0x5au8; 3 << 20];
    let first_buf = runtime
        .upload_bytes(&payload)
        .expect("upload tensor payload through caching allocator");
    let first_stats = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats present under vmm");
    assert!(first_stats.allocated_bytes >= payload.len() as u64);
    assert!(first_stats.reserved_bytes >= first_stats.allocated_bytes);
    assert!(first_stats.num_device_alloc >= 1);
    // Two separate snapshots (`CachingAllocator::stats()` vs `Runtime::stats()` /
    // `DeviceAllocator::usage()`), compared only on the two usage fields the test verifies.
    // Safe without a flake because this test owns `runtime` exclusively, `first_buf` stays live
    // across both reads, and no other allocation, drop, or background reclamation touches this
    // runtime's `CachingAllocator` in between.
    let runtime_stats = runtime.stats().expect("runtime stats");
    assert_eq!(runtime_stats.pool_used_bytes, first_stats.allocated_bytes);
    assert_eq!(
        runtime_stats.pool_reserved_bytes,
        first_stats.reserved_bytes
    );

    let readback = runtime
        .download_bytes(&first_buf)
        .expect("download tensor payload from caching allocator");
    assert_eq!(readback, payload);

    drop(first_buf);
    let after_free = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats after free");
    assert_eq!(after_free.allocated_bytes, 0);
    assert!(after_free.reserved_bytes >= payload.len() as u64);

    let second_buf = runtime
        .upload_bytes(&payload)
        .expect("re-upload tensor payload into reused caching block");
    let second_stats = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats after reuse");
    assert_eq!(second_stats.num_device_alloc, first_stats.num_device_alloc);
    assert_eq!(second_stats.num_device_free, 0);

    drop(second_buf);
    assert!(
        runtime.trim_pool(1024).is_err(),
        "non-zero keep_bytes must be rejected under CachingAllocator"
    );
    runtime
        .trim_pool(0)
        .expect("empty caching allocator cache via trim_pool(0)");
    let trimmed = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats after trim_pool(0)");
    assert_eq!(trimmed.allocated_bytes, 0);
    assert_eq!(trimmed.reserved_bytes, 0);
}

/// Two tensor allocations split an expandable segment and coalesce back when freed so a combined
/// 24 MiB request (larger than either 12 MiB freed block or the 16 MiB tail) reuses the merged
/// range with no new segment and no growth in `reserved_bytes` (the property under test:
/// `after_coalesce.segments == peak.segments` and
/// `after_coalesce.reserved_bytes == peak.reserved_bytes`).
///
/// The exact segment count (`peak.segments == 1`), 20 MiB expandable-page arithmetic, and
/// address equalities (`second_ptr == first_ptr + 12 MiB`, `combined_ptr == first_ptr`) are
/// layout facts of the pinned `t4a-cuda-runtime` revision
/// `aa4fbc892b657b366209231893fc6e1bfe81579a`.
#[test]
#[ignore = "requires CUDA"]
fn tensor_blocks_split_and_coalesce_in_the_caching_allocator() {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaRuntime};
    use t4a_cuda_runtime::RawResource;

    assert!(gpu_available(), "CUDA test requires an available device");
    let runtime = CudaRuntime::with_allocator(
        CudaDeviceId::from_ordinal(0),
        t4a_cuda_runtime::Config::default(),
        AllocatorChoice::Vmm,
    )
    .expect("open runtime with caching allocator for split/coalesce test");

    // Large-pool expandable pages are 20 MiB: two 12 MiB blocks require two mapped pages (40 MiB
    // total) and leave a 16 MiB remainder. Neither 12 MiB block nor the 16 MiB remainder fits a
    // 24 MiB request on its own, so serving 24 MiB from the same segment without new mappings
    // proves coalescing.
    let half_bytes = 12 << 20;
    let first = runtime
        .submit()
        .alloc_zeroed(half_bytes, 256)
        .expect("allocate first 12 MiB tensor block");
    let second = runtime
        .submit()
        .alloc_zeroed(half_bytes, 256)
        .expect("allocate second 12 MiB tensor block");
    // SAFETY: `with_raw_locked` only queries the registered device pointers and enqueues nothing.
    let (first_ptr, second_ptr) = unsafe {
        runtime
            .with_raw_locked(
                vec![RawResource::Buffer(&first), RawResource::Buffer(&second)],
                |raw| {
                    (
                        raw.device_ptr(&first)
                            .expect("device pointer for first 12 MiB block"),
                        raw.device_ptr(&second)
                            .expect("device pointer for second 12 MiB block"),
                    )
                },
            )
            .expect("query pointers of first and second 12 MiB blocks")
    };
    let peak = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats with two live blocks");
    assert!(peak.allocated_bytes >= (2 * half_bytes) as u64);
    assert_eq!(
        peak.segments, 1,
        "both 12 MiB blocks on one stream should occupy one expandable segment"
    );
    assert_eq!(second_ptr, first_ptr + half_bytes as u64);

    drop(first);
    drop(second);

    let combined = runtime
        .submit()
        .alloc_zeroed(2 * half_bytes, 256)
        .expect("allocate coalesced 24 MiB tensor block");
    // SAFETY: `with_raw_locked` only queries the registered device pointer and enqueues nothing.
    let combined_ptr = unsafe {
        runtime
            .with_raw_locked(vec![RawResource::Buffer(&combined)], |raw| {
                raw.device_ptr(&combined)
                    .expect("device pointer for coalesced 24 MiB block")
            })
            .expect("query pointer of coalesced 24 MiB block")
    };
    let after_coalesce = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats after coalesced allocation");
    assert_eq!(after_coalesce.segments, peak.segments);
    assert_eq!(after_coalesce.reserved_bytes, peak.reserved_bytes);
    assert_eq!(combined_ptr, first_ptr);
    drop(combined);
}
