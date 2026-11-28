//! The plan-cache bound (#2777).

use super::{
    plan_cache_bound, LARGE_DEVICE_BYTES, MAX_CACHED_PLANS, MAX_RETIRING_PLANS,
    SMALL_DEVICE_CACHED_PLANS,
};

const GIB: u64 = 1 << 30;

#[test]
fn a_large_device_caches_128_plans_and_a_small_one_32() {
    assert_eq!(MAX_CACHED_PLANS, 128);
    assert_eq!(SMALL_DEVICE_CACHED_PLANS, 32);
    for gib in [48_u64, 80, 141] {
        assert_eq!(plan_cache_bound(gib * GIB), 128, "{gib} GiB");
    }
    for gib in [8_u64, 16, 24, 40, 47] {
        assert_eq!(plan_cache_bound(gib * GIB), 32, "{gib} GiB");
    }
    assert_eq!(plan_cache_bound(LARGE_DEVICE_BYTES - 1), 32);
    // An unknown size takes the small bound.
    assert_eq!(plan_cache_bound(0), 32);
}

#[test]
fn retirement_keeps_its_own_bound() {
    assert_eq!(MAX_RETIRING_PLANS, 32);
}
