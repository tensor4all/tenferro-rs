//! The opened runtime's pool budget follows the device, and a trim gives memory back (#2381).
//!
//! Pinned to `TENFERRO_CUDA_ALLOCATOR=pool` so it continues to exercise the `CUmemoryPool`
//! retention threshold and trim path even when `vmm` is the default allocator (#3030).
//!
//! Run with: `cargo test -p tenferro-gpu --features cuda --test pool_retention -- --ignored`

#![cfg(feature = "cuda")]

use tenferro_gpu::cuda::{gpu_available, CudaDeviceId, CudaEngine};

#[test]
#[ignore = "requires CUDA 12.8+ GPU"]
fn an_opened_runtime_keeps_a_device_scaled_pool_budget() {
    const CHILD_ENV: &str = "TENFERRO_POOL_RETENTION_TEST_CHILD";
    const TEST_NAME: &str = "an_opened_runtime_keeps_a_device_scaled_pool_budget";

    assert!(gpu_available(), "CUDA test requires an available device");
    if std::env::var_os(CHILD_ENV).is_none() {
        let exe = std::env::current_exe().expect("locate pool_retention integration test binary");
        let output = std::process::Command::new(&exe)
            .args([
                "--exact",
                TEST_NAME,
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, "1")
            .env("TENFERRO_CUDA_ALLOCATOR", "pool")
            .output()
            .expect("spawn pool_retention child with TENFERRO_CUDA_ALLOCATOR=pool");
        assert!(
            output.status.success(),
            "pool_retention child failed ({:?})\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA engine");
    let runtime = engine.runtime();
    assert_ne!(
        runtime
            .stats()
            .expect("pool retention allocator stats")
            .pool_id,
        0,
        "pool_retention test must run against CUmemoryPool (TENFERRO_CUDA_ALLOCATOR=pool)"
    );

    let total = runtime.device_info().total_memory_bytes();
    let configured = runtime.pool_release_threshold_bytes();
    // 90 % of the device, floored at 256 MiB, with no upper clamp (#2777).
    let share = usize::try_from(u128::from(total) * 9 / 10).unwrap_or(usize::MAX);
    assert_eq!(
        configured,
        share.max(256 << 20),
        "the budget must be 90 % of a {total} byte device, floored"
    );
    // The default budget covers the working set of one large eager operation, which the driver's
    // own 256 MiB default did not: 6 live 72 MiB buffers were enough to force a re-map per call.
    assert!(
        configured >= 512 << 20,
        "the budget must cover a several-hundred-MiB working set, got {configured}"
    );

    // The explicit clear path exists and drains to the requested floor.
    runtime.trim_pool(0).expect("trim the pool to nothing");
}
