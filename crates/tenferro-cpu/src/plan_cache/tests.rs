use super::CpuPlanCache;

#[test]
fn lock_free_capacity_follows_the_setter_through_clones() {
    let plans = CpuPlanCache::new();
    let other = plans.clone();
    let default = plans.contraction_capacity();
    assert_eq!(default, plans.lock().gemm.capacity());
    plans.set_contraction_capacity(3);
    assert_eq!(other.contraction_capacity(), 3);
    assert_eq!(other.lock().gemm.capacity(), 3);
}
