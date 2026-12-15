//! The `TENFERRO_CUDA_ALLOCATOR` switch, VMM-unavailable fallback, trace formatting, and device
//! tests for tensor storage routed through `t4a_cuda_runtime::CachingAllocator` (#3030).

use std::ffi::OsStr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Once;

use crate::cuda::{CudaDeviceError, CudaDeviceId, CudaRuntime};

use super::{
    choice_from, format_stats, invalid_choice_error, query_vmm_supported_attr, resolve_allocator,
    write_vmm_unavailable_warning, AllocatorBackend, AllocatorChoice, ALLOCATOR_ENV,
    VMM_UNAVAILABLE_WARNING,
};

impl CudaRuntime {
    /// Whether this runtime opened with `t4a_cuda_runtime::CachingAllocator` (`vmm`).
    fn caching_allocator_enabled(&self) -> bool {
        self.inner.caching_allocator.is_some()
    }
}

#[test]
fn vmm_is_the_default_pool_opts_out_and_unknown_values_are_refused() {
    assert_eq!(choice_from(None), Ok(AllocatorChoice::Default));
    for empty in ["", "   ", "\t\n"] {
        assert_eq!(
            choice_from(Some(OsStr::new(empty))),
            Ok(AllocatorChoice::Default),
            "expected empty/whitespace {empty:?} to behave like unset"
        );
    }
    for value in ["vmm", "VMM", " vmm\n"] {
        assert_eq!(
            choice_from(Some(OsStr::new(value))),
            Ok(AllocatorChoice::Vmm),
            "expected explicit vmm for {value:?}"
        );
    }
    for value in ["pool", "POOL", " pool\n"] {
        assert_eq!(
            choice_from(Some(OsStr::new(value))),
            Ok(AllocatorChoice::Pool),
            "expected pool for {value:?}"
        );
    }
    for bad in ["vm", "0", "1", "on", "vmm2", "cuda"] {
        let error = choice_from(Some(OsStr::new(bad)))
            .expect_err("unknown allocator value must be refused");
        let rendered = error.to_string();
        assert!(
            rendered.contains(ALLOCATOR_ENV),
            "error for {bad:?} must name {ALLOCATOR_ENV}: {rendered}"
        );
        assert!(
            rendered.contains("vmm") && rendered.contains("pool"),
            "error for {bad:?} must name accepted values vmm and pool: {rendered}"
        );
        let init_error = invalid_choice_error(CudaDeviceId::from_ordinal(0), error);
        assert!(
            matches!(init_error, CudaDeviceError::Initialization { .. }),
            "invalid allocator value must produce CudaDeviceError::Initialization: {init_error:?}"
        );
        let init_rendered = init_error.to_string();
        assert!(
            init_rendered.contains("vmm") && init_rendered.contains("pool"),
            "initialization error for {bad:?} must name accepted values: {init_rendered}"
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let non_utf8 = OsStr::from_bytes(b"vmm\xff");
        let error =
            choice_from(Some(non_utf8)).expect_err("non-UTF-8 allocator value must be refused");
        let rendered = error.to_string();
        assert!(
            rendered.contains("vmm") && rendered.contains("pool"),
            "non-UTF-8 error must name accepted values: {rendered}"
        );
    }
}

#[test]
fn allocator_resolution_covers_vmm_fallback_pool_and_typo_rows() {
    let device = CudaDeviceId::from_ordinal(0);
    let make_query_error = || CudaDeviceError::Initialization {
        device,
        operation: "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)",
        source: Box::new(std::io::Error::other("simulated driver attribute failure")),
    };

    // Row 1: unset + VMM supported -> vmm, no warning.
    let once_supported = Once::new();
    let warnings_supported = AtomicUsize::new(0);
    let unset = choice_from(None).expect("unset selects default");
    assert_eq!(unset, AllocatorChoice::Default);
    assert_eq!(
        resolve_allocator(device, unset, Ok(1), &once_supported, || {
            warnings_supported.fetch_add(1, Ordering::Relaxed);
        })
        .expect("unset with VMM supported must succeed"),
        AllocatorBackend::Vmm
    );
    assert_eq!(warnings_supported.load(Ordering::Relaxed), 0);

    // Row 2a: unset + VMM unsupported (0) -> pool, warning emitted exactly once across 1000 opens.
    let once_unsupported = Once::new();
    let warnings_unsupported = AtomicUsize::new(0);
    let mut warning_bytes = Vec::new();
    for _ in 0..1000 {
        let chosen = resolve_allocator(device, unset, Ok(0), &once_unsupported, || {
            warnings_unsupported.fetch_add(1, Ordering::Relaxed);
            write_vmm_unavailable_warning(&mut warning_bytes, device, None);
        })
        .expect("unset with VMM unsupported must fall back to pool");
        assert_eq!(chosen, AllocatorBackend::Pool);
    }
    assert_eq!(
        warnings_unsupported.load(Ordering::Relaxed),
        1,
        "VMM-unavailable fallback must warn exactly once per process"
    );
    let warning_text = String::from_utf8(warning_bytes).expect("warning is valid UTF-8");
    assert_eq!(
        warning_text.lines().count(),
        1,
        "VMM-unavailable fallback must emit one warning line: {warning_text:?}"
    );
    assert!(
        warning_text.contains("CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED")
            && warning_text.contains("CUmemoryPool")
            && warning_text.contains("TENFERRO_CUDA_ALLOCATOR=pool"),
        "fallback warning must explain attribute, fallback, and opt-out: {warning_text:?}"
    );

    // Row 2b: unset + attribute query error -> pool, warning emitted exactly once across 1000 opens.
    let once_query_err = Once::new();
    let warnings_query_err = AtomicUsize::new(0);
    let mut query_warning_bytes = Vec::new();
    for _ in 0..1000 {
        let err = make_query_error();
        let detail = err.to_string();
        let chosen = resolve_allocator(device, unset, Err(err), &once_query_err, || {
            warnings_query_err.fetch_add(1, Ordering::Relaxed);
            write_vmm_unavailable_warning(&mut query_warning_bytes, device, Some(&detail));
        })
        .expect("unset with VMM query failure must fall back to pool");
        assert_eq!(chosen, AllocatorBackend::Pool);
    }
    assert_eq!(
        warnings_query_err.load(Ordering::Relaxed),
        1,
        "attribute-query fallback must warn exactly once per process"
    );
    let query_warning_text =
        String::from_utf8(query_warning_bytes).expect("query fallback warning is valid UTF-8");
    assert_eq!(
        query_warning_text.lines().count(),
        1,
        "attribute-query fallback must emit one warning line: {query_warning_text:?}"
    );
    assert!(
        query_warning_text.contains("CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED")
            && query_warning_text.contains("simulated driver attribute failure")
            && query_warning_text.contains("CUmemoryPool")
            && query_warning_text.contains("TENFERRO_CUDA_ALLOCATOR=pool"),
        "attribute-query fallback warning must include error, fallback, and opt-out: \
         {query_warning_text:?}"
    );

    // Row 3: explicit `pool` + VMM supported, unsupported, or query error -> pool, no warning.
    let once_pool = Once::new();
    let warnings_pool = AtomicUsize::new(0);
    let pool = choice_from(Some(OsStr::new("pool"))).expect("pool selects CUmemoryPool");
    for attr in [Ok(1), Ok(0), Err(make_query_error())] {
        assert_eq!(
            resolve_allocator(device, pool, attr, &once_pool, || {
                warnings_pool.fetch_add(1, Ordering::Relaxed);
            })
            .expect("explicit pool must succeed regardless of VMM attribute"),
            AllocatorBackend::Pool
        );
    }
    assert_eq!(warnings_pool.load(Ordering::Relaxed), 0);

    // Row 4: explicit `vmm` -> succeeds on VMM-capable device, errors (no downgrade) on 0 or error.
    let once_explicit_vmm = Once::new();
    let warnings_explicit_vmm = AtomicUsize::new(0);
    let explicit_vmm = choice_from(Some(OsStr::new("vmm"))).expect("explicit vmm parses");
    assert_eq!(
        resolve_allocator(device, explicit_vmm, Ok(1), &once_explicit_vmm, || {
            warnings_explicit_vmm.fetch_add(1, Ordering::Relaxed);
        })
        .expect("explicit vmm with VMM supported must succeed"),
        AllocatorBackend::Vmm
    );
    let unsupported_err =
        resolve_allocator(device, explicit_vmm, Ok(0), &once_explicit_vmm, || {
            warnings_explicit_vmm.fetch_add(1, Ordering::Relaxed);
        })
        .expect_err("explicit vmm on a VMM-less device must error instead of downgrading");
    assert!(
        matches!(unsupported_err, CudaDeviceError::Initialization { .. }),
        "explicit vmm on VMM-less device must return CudaDeviceError::Initialization: \
         {unsupported_err:?}"
    );
    let unsupported_rendered = unsupported_err.to_string();
    assert!(
        unsupported_rendered.contains("CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED")
            && unsupported_rendered.contains("TENFERRO_CUDA_ALLOCATOR=vmm"),
        "explicit vmm refusal must name the env var and attribute: {unsupported_rendered}"
    );
    let query_err = resolve_allocator(
        device,
        explicit_vmm,
        Err(make_query_error()),
        &once_explicit_vmm,
        || {
            warnings_explicit_vmm.fetch_add(1, Ordering::Relaxed);
        },
    )
    .expect_err("explicit vmm must propagate attribute-query failure");
    assert!(
        matches!(query_err, CudaDeviceError::Initialization { .. }),
        "explicit vmm query failure must return CudaDeviceError::Initialization: {query_err:?}"
    );
    assert_eq!(
        warnings_explicit_vmm.load(Ordering::Relaxed),
        0,
        "explicit vmm errors must not emit the default-path fallback warning"
    );

    // Row 5: typo `vm` -> refused loudly with accepted values named.
    let typo = choice_from(Some(OsStr::new("vm"))).expect_err("typo `vm` must be refused");
    let typo_rendered = typo.to_string();
    assert!(
        typo_rendered.contains("\"vm\"")
            && typo_rendered.contains("vmm")
            && typo_rendered.contains("pool"),
        "typo error must name the bad value and accepted values: {typo_rendered}"
    );
}

/// On a real VMM-capable CUDA device, (a) `query_vmm_supported_attr(0)` returns non-zero and
/// (b) opening `CudaRuntime::new(0)` with `TENFERRO_CUDA_ALLOCATOR` unset opens the caching
/// allocator (`caching_allocator_enabled() == true`, `stats().pool_id == 0`) with no fallback
/// warning.
#[test]
#[ignore = "requires CUDA"]
fn default_allocator_opens_caching_allocator_when_device_supports_vmm() {
    use crate::cuda::gpu_available;

    const CHILD_ENV: &str = "TENFERRO_VMM_DEFAULT_TEST_CHILD";
    const TEST_NAME: &str =
        "cuda::vmm::tests::default_allocator_opens_caching_allocator_when_device_supports_vmm";

    assert!(gpu_available(), "CUDA test requires an available device");
    if std::env::var_os(CHILD_ENV).is_some() {
        let device = CudaDeviceId::from_ordinal(0);
        let attr = query_vmm_supported_attr(device)
            .expect("query CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED on device 0");
        assert_ne!(
            attr, 0,
            "expected CUDA device 0 to report CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED != 0"
        );
        assert!(
            std::env::var_os(ALLOCATOR_ENV).is_none(),
            "child test process must run with {ALLOCATOR_ENV} unset"
        );
        let runtime = CudaRuntime::new(device)
            .expect("open default CUDA runtime with TENFERRO_CUDA_ALLOCATOR unset");
        assert!(
            runtime.caching_allocator_enabled(),
            "default path must open CachingAllocator when VMM is supported"
        );
        assert_eq!(
            runtime.stats().expect("default allocator stats").pool_id,
            0,
            "default CachingAllocator runtime must not create a CUmemoryPool"
        );
        assert!(
            !VMM_UNAVAILABLE_WARNING.is_completed(),
            "default path on a VMM-capable device must not trigger the fallback warning"
        );
        return;
    }

    let exe = std::env::current_exe().expect("locate tenferro-gpu unit test binary");
    let output = std::process::Command::new(&exe)
        .args([
            "--exact",
            TEST_NAME,
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_ENV, "1")
        .env_remove(ALLOCATOR_ENV)
        .output()
        .expect("spawn default-allocator verification child");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "default-allocator child failed ({:?})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        stderr
    );
    assert!(
        !stderr.contains("CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED")
            && !stderr.contains("falling back to the stream-ordered CUmemoryPool allocator"),
        "default path on a VMM-capable device must emit no fallback warning, got stderr:\n{stderr}"
    );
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
