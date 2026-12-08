//! The plan-cache bound (#2777).

use super::{plan_cache_bound, LARGE_DEVICE_BYTES, MAX_CACHED_PLANS, SMALL_DEVICE_CACHED_PLANS};

const GIB: u64 = 1 << 30;

#[test]
fn a_large_device_caches_128_plans_and_a_small_one_32() {
    assert_eq!(MAX_CACHED_PLANS, 128);
    assert_eq!(SMALL_DEVICE_CACHED_PLANS, 32);
    for gib in [64_u64, 80, 141] {
        assert_eq!(plan_cache_bound(gib * GIB), 128, "{gib} GiB");
    }
    for gib in [8_u64, 16, 24, 40, 48, 63] {
        assert_eq!(plan_cache_bound(gib * GIB), 32, "{gib} GiB");
    }
    assert_eq!(plan_cache_bound(LARGE_DEVICE_BYTES - 1), 32);
    // An unknown size takes the small bound.
    assert_eq!(plan_cache_bound(0), 32);
}

/// The handle takes the bound of the device it was opened on (#2777).
#[test]
#[ignore = "requires CUDA"]
fn a_handle_takes_the_bound_of_its_device() {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaEngine};

    assert!(gpu_available(), "CUDA test requires an available device");
    let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA engine");
    let runtime = engine.runtime().clone();
    let cutensor = super::Cutensor::new(&runtime).expect("cuTENSOR");
    assert_eq!(
        cutensor.max_cached_plans(),
        plan_cache_bound(runtime.device_info().total_memory_bytes())
    );
}

/// A fresh handle has no allocated contraction workspace yet (#2998).
#[test]
#[ignore = "requires CUDA"]
fn a_fresh_handle_reports_zero_workspace_bytes() {
    use crate::cuda::{gpu_available, CudaDeviceId, CudaEngine};

    assert!(gpu_available(), "CUDA test requires an available device");
    let engine = CudaEngine::open(CudaDeviceId::from_ordinal(0)).expect("open CUDA engine");
    let runtime = engine.runtime().clone();
    let cutensor = super::Cutensor::new(&runtime).expect("cuTENSOR");
    assert_eq!(cutensor.workspace_bytes(), 0);
}
