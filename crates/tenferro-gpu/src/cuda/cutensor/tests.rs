//! The plan-cache bound (#2777) and the contraction-workspace budget (#2998).

use super::{
    bounded_workspace, plan_cache_bound, CONTRACTION_WORKSPACE_BUDGET_BYTES, LARGE_DEVICE_BYTES,
    MAX_CACHED_PLANS, SMALL_DEVICE_CACHED_PLANS,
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

/// The budget is 1 GiB, above every recommendation the A100 trace saw on an ordinary plan and far
/// below the one plan that recommended an operand-sized workspace (#2998).
#[test]
fn the_workspace_budget_sits_above_the_measured_plans_and_below_the_outlier() {
    // The traced steps 67, 112 and 113 of artensor's n30m14 on the A100 recommended 0.60-0.61 GB;
    // this is the larger of the two, in bytes, above which every ordinary plan would lose its own
    // recommendation.
    let largest_ordinary_plan_measured: u64 = 610_000_000;
    // Step 118's six-qubit-block contraction of 2^30 complex64 elements: 8 657 076 992 B.
    let outlier_measured: u64 = 8_657_076_992;

    assert_eq!(CONTRACTION_WORKSPACE_BUDGET_BYTES, GIB);
    // An ordinary plan keeps exactly its own recommendation.
    let kept = bounded_workspace(
        largest_ordinary_plan_measured,
        0,
        CONTRACTION_WORKSPACE_BUDGET_BYTES,
    );
    assert_eq!(kept, largest_ordinary_plan_measured);
    // The outlier is planned with the budget instead, and what it gives up is more than 7 GiB,
    // which is the operand-sized scratch this change removes from the peak.
    let replaced = bounded_workspace(outlier_measured, 0, CONTRACTION_WORKSPACE_BUDGET_BYTES);
    assert_eq!(replaced, CONTRACTION_WORKSPACE_BUDGET_BYTES);
    assert!(
        replaced + 7 * GIB < outlier_measured,
        "{replaced} keeps the outlier under 7 GiB of relief"
    );
}

/// A plan keeps its recommendation under the budget, gets the budget above it, and never goes
/// below the library's minimum (#2998).
#[test]
fn a_bounded_workspace_stays_between_the_minimum_and_the_recommendation() {
    let budget = CONTRACTION_WORKSPACE_BUDGET_BYTES;
    // Under the budget: unchanged, which is every ordinary plan of the measured workload.
    assert_eq!(bounded_workspace(610_000_000, 0, budget), 610_000_000);
    assert_eq!(bounded_workspace(budget, 0, budget), budget);
    assert_eq!(bounded_workspace(0, 0, budget), 0);
    // Above the budget: the budget, not the recommendation.
    assert_eq!(bounded_workspace(8_657_076_992, 0, budget), budget);
    assert_eq!(bounded_workspace(2 * budget, 0, budget), budget);
    // A minimum above the budget wins, because the library cannot plan under it.
    assert_eq!(
        bounded_workspace(8_657_076_992, 2 * budget, budget),
        2 * budget
    );
    // A minimum above the recommendation cannot happen and must not grow the plan past it.
    assert_eq!(bounded_workspace(1024, 4096, budget), 1024);
    assert_eq!(bounded_workspace(0, 4096, budget), 0);
    // The two invariants the plan builder relies on, over a fixed grid: the limit never exceeds
    // what the library recommended, and it never falls under a minimum the recommendation can
    // hold.
    for recommended in [0, 1024, 610_000_000, budget, 8_657_076_992] {
        for minimum in [0, 4096, budget, 2 * budget] {
            let limit = bounded_workspace(recommended, minimum, budget);
            assert!(
                limit <= recommended,
                "{limit} exceeds the recommendation {recommended}"
            );
            if minimum <= recommended {
                assert!(
                    limit >= minimum,
                    "{limit} falls under the minimum {minimum} for recommendation {recommended}"
                );
            }
        }
    }
}
