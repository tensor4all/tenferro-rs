//! The plan-cache bound (#2777).

use super::{
    bounded_workspace, plan_cache_bound, workspace_cap_bytes, LARGE_DEVICE_BYTES, MAX_CACHED_PLANS,
    SMALL_DEVICE_CACHED_PLANS,
};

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

/// The workspace cap (#2998): 1/16 of the device by default, `0` removes it.
#[test]
fn the_workspace_cap_defaults_to_a_sixteenth_of_the_device() {
    assert_eq!(workspace_cap_bytes(None, 80 * GIB), Some(5 * GIB));
    assert_eq!(workspace_cap_bytes(None, 32 * GIB), Some(2 * GIB));
    assert_eq!(workspace_cap_bytes(None, 0), None);
    assert_eq!(workspace_cap_bytes(Some(0), 80 * GIB), None);
    assert_eq!(workspace_cap_bytes(Some(512), 80 * GIB), Some(512 << 20));
}

/// A plan keeps the recommended workspace under the cap, falls back to the cap above it and
/// never goes below the library's minimum.
#[test]
fn a_bounded_workspace_stays_between_the_minimum_and_the_recommendation() {
    let cap = Some(5 * GIB);
    assert_eq!(bounded_workspace(GIB, 0, cap), GIB);
    assert_eq!(bounded_workspace(8 * GIB, 0, cap), 5 * GIB);
    assert_eq!(bounded_workspace(8 * GIB, 6 * GIB, cap), 6 * GIB);
    assert_eq!(bounded_workspace(8 * GIB, 0, None), 8 * GIB);
    assert_eq!(bounded_workspace(0, 0, cap), 0);
}
