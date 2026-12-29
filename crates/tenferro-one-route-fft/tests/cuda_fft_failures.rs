//! cuFFT plans when a launch fails or its completion cannot be proven (E3, E5,
//! E5a).
//!
//! Run each allocator once:
//!
//! ```text
//! TENFERRO_CUDA_ALLOCATOR=<vmm|pool> cargo test --locked -j4 -p tenferro-one-route-fft \
//!   --features cuda,test-hooks --test cuda_fft_failures -- --ignored --nocapture --test-threads=1
//! ```
//!
//! A test fails without a device; it never skips itself.

#![cfg(all(feature = "cuda", feature = "test-hooks"))]

mod device;

use device::{close, inspect, on_device, plans, stats, tensor};
use tenferro_core::op::{apply, Error};
use tenferro_cpu::one_route::serial;
use tenferro_gpu::cuda::one_route::Cuda;
use tenferro_one_route_fft::{
    cuda::{fail_launch, plan_stats},
    C2c, Direction, Normalisation,
};

/// Two launches of one plan for the extents `[3, 5, 2]`, and then a scaling.
const OP: C2c = C2c {
    axis: 1,
    direction: Direction::Forward,
    normalisation: Normalisation::Ortho,
};

#[test]
#[ignore = "requires CUDA"]
fn a_launch_that_fails_after_another_one_waits_once_and_returns_the_plan() {
    on_device(|mut gpu| {
        let x = tensor(&[3, 5, 2]);
        let cpu = apply(&OP, &mut serial(), [&x]).unwrap();
        let there = x.to_device(&mut gpu).unwrap();
        drop(apply(&OP, &mut gpu, [&there]).unwrap());
        let (before, idle) = (plan_stats(), stats(&mut gpu));
        for nth in [1, 2] {
            let warm = stats(&mut gpu);
            fail_launch(nth);
            let failed = apply(&OP, &mut gpu, [&there]).unwrap_err();
            assert!(
                matches!(&failed, Error::Device(text) if text.contains("EXEC_FAILED")),
                "{failed}"
            );
            let after = stats(&mut gpu);
            println!("launch {nth}: {failed}; {after:?}");
            assert_eq!(after.barriers, warm.barriers + 1);
            assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
            assert_eq!(after.live_allocations, idle.live_allocations);
            // The engine is usable, and so is the plan.
            let y = apply(&OP, &mut gpu, [&there]).unwrap();
            close(&y.to_host(&mut gpu).unwrap(), &cpu);
        }
        assert_eq!(plans(before), [0, 0, 0]);
        assert_eq!(gpu.lease_stats().hits, 4);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_plan_whose_work_is_not_proven_complete_is_never_used_or_destroyed() {
    on_device(|mut gpu| {
        let x = tensor(&[3, 5, 2]);
        let cpu = apply(&OP, &mut serial(), [&x]).unwrap();
        let there = x.to_device(&mut gpu).unwrap();
        let before = plan_stats();
        drop(apply(&OP, &mut gpu, [&there]).unwrap());
        assert_eq!(plans(before), [1, 0, 0]);

        inspect(&mut gpu, |e| {
            let cuda = e.device_mut::<Cuda>().unwrap();
            cuda.fail_next_proofs(1, "event is lost");
        });
        let failed = apply(&OP, &mut gpu, [&there]).unwrap_err();
        println!("{failed}");
        assert!(matches!(&failed, Error::EngineBroken(cause) if cause.ends_with("event is lost")));
        assert_eq!(plans(before), [1, 0, 1]);

        gpu.recover().unwrap();
        let y = apply(&OP, &mut gpu, [&there]).unwrap();
        close(&y.to_host(&mut gpu).unwrap(), &cpu);
        assert_eq!(plans(before), [2, 0, 1], "the lost plan is not found");
        drop(gpu);
        assert_eq!(plans(before), [2, 1, 1], "nor is it destroyed");
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_warm_transform_waits_once_and_nothing_else_does() {
    on_device(|mut gpu| {
        let there = tensor(&[3, 5, 2]).to_device(&mut gpu).unwrap();
        drop(apply(&OP, &mut gpu, [&there]).unwrap());
        let (before, warm) = (plan_stats(), stats(&mut gpu));
        for _ in 0..100 {
            drop(apply(&OP, &mut gpu, [&there]).unwrap());
        }
        let after = stats(&mut gpu);
        println!("wait form, 100 calls: {warm:?} -> {after:?}");
        assert_eq!(after.barriers, warm.barriers + 100);
        assert_eq!(after.host_waits, warm.host_waits + 100);
        assert_eq!(after.pressure_polls, warm.pressure_polls);
        assert_eq!((after.direct_copies, after.staged_copies), (0, 0));
        assert_eq!(after.live_bytes, warm.live_bytes);
        assert_eq!(after.reserved_bytes, warm.reserved_bytes);
        assert_eq!(plans(before), [0, 0, 0]);
    });
}
