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
    assert_eq!(runtime.stats().pool_id, 0);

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
    let runtime_stats = runtime.stats();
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
    runtime
        .trim_pool(0)
        .expect("empty caching allocator cache via trim_pool(0)");
    let trimmed = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats after trim_pool(0)");
    assert_eq!(trimmed.allocated_bytes, 0);
    assert_eq!(trimmed.reserved_bytes, 0);
}

/// Two tensor allocations split one large expandable segment and coalesce back when freed so a
/// combined request reuses the merged block without mapping new physical memory.
#[test]
#[ignore = "requires CUDA"]
fn tensor_blocks_split_and_coalesce_in_the_caching_allocator() {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaRuntime};

    assert!(gpu_available(), "CUDA test requires an available device");
    let runtime = CudaRuntime::with_allocator(
        CudaDeviceId::from_ordinal(0),
        t4a_cuda_runtime::Config::default(),
        AllocatorChoice::Vmm,
    )
    .expect("open runtime with caching allocator for split/coalesce test");

    let half_bytes = 4 << 20;
    let first = runtime
        .submit()
        .alloc_zeroed(half_bytes, 256)
        .expect("allocate first 4 MiB tensor block");
    let second = runtime
        .submit()
        .alloc_zeroed(half_bytes, 256)
        .expect("allocate second 4 MiB tensor block");
    let peak = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats with two live blocks");
    assert!(peak.allocated_bytes >= (2 * half_bytes) as u64);

    drop(first);
    drop(second);

    let combined = runtime
        .submit()
        .alloc_zeroed(2 * half_bytes, 256)
        .expect("allocate coalesced 8 MiB tensor block");
    let after_coalesce = runtime
        .caching_allocator_stats()
        .expect("caching allocator stats after coalesced allocation");
    assert_eq!(after_coalesce.num_device_alloc, peak.num_device_alloc);
    assert_eq!(after_coalesce.reserved_bytes, peak.reserved_bytes);
    drop(combined);
}
