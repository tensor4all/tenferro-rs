//! cuFFT plans when a launch panics, its completion cannot be proven, or its
//! charge does not fit (E3, S5, E5, E5a). A launch that fails is in
//! `cuda_retire.rs`.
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
use tenferro_core::{
    engine::Engine,
    op::{apply, Error},
};
use tenferro_cpu::one_route::serial;
use tenferro_gpu::cuda::one_route::{Cuda, CudaExt};
use tenferro_one_route_fft::{
    cuda::{fail_launch, panic_at_launch, plan_stats},
    C2c, Direction, Normalisation,
};

/// Two launches of one plan for the extents `[3, 5, 2]`, and then a scaling.
const OP: C2c = C2c {
    axis: 1,
    direction: Direction::Forward,
    normalisation: Normalisation::Ortho,
};

/// A launch whose completion is lost: the plan stays until a recovery proves the
/// work complete, and is then destroyed once, with its work area. `fail` arms
/// the failure of the next call of `op`.
fn is_reclaimed_after_the_proof(op: &C2c, fail: fn(&mut Engine), failed_proofs: usize) {
    on_device(|mut gpu| {
        let x = tensor(&[3, 5, 2]);
        let cpu = apply(op, &mut serial(), [&x]).unwrap();
        let there = x.to_device(&mut gpu).unwrap();
        // Loads the kernel, whose memory then counts as idle.
        drop(apply(op, &mut gpu, [&there]).unwrap());
        inspect(&mut gpu, |e| e.wait().unwrap());
        gpu.clear_caches();
        let watch = inspect(&mut gpu, |e| {
            e.device_mut::<Cuda>().unwrap().quarantine_watch()
        });
        let (before, idle) = (plan_stats(), stats(&mut gpu));
        assert_eq!(watch.plans(), 0);

        drop(apply(op, &mut gpu, [&there]).unwrap());
        inspect(&mut gpu, |e| e.wait().unwrap());
        let warm = stats(&mut gpu);
        assert_eq!(warm.live_allocations, idle.live_allocations + 1);
        assert!(warm.live_bytes > idle.live_bytes, "no work area");

        fail(&mut gpu);
        let failed = apply(op, &mut gpu, [&there]).unwrap_err();
        println!("{failed}");
        assert!(matches!(&failed, Error::EngineBroken(_)));
        for _ in 0..failed_proofs {
            let refused = gpu.recover().unwrap_err();
            assert!(matches!(&refused, Error::RecoveryFailed { .. }));
            assert_eq!(plans(before), [1, 0, 0], "nothing is proven");
            assert_eq!(watch.plans(), 1);
            let (allocations, bytes) = watch.read();
            assert!(allocations >= 1, "the work area is not counted");
            assert!(bytes >= warm.live_bytes - idle.live_bytes);
        }
        assert_eq!(plans(before), [1, 0, 0]);

        gpu.recover().unwrap();
        assert_eq!(plans(before), [1, 1, 0], "destroyed by the recovery");
        assert_eq!((watch.plans(), watch.read()), (0, (0, 0)));
        let after = stats(&mut gpu);
        println!("{idle:?}\n{warm:?}\n{after:?}");
        assert_eq!(after.live_allocations, idle.live_allocations);
        assert_eq!(after.live_bytes, idle.live_bytes);
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));

        let y = apply(op, &mut gpu, [&there]).unwrap();
        close(&y.to_host(&mut gpu).unwrap(), &cpu);
        assert_eq!(plans(before), [2, 1, 0], "the old plan is not found");
        drop(gpu);
        assert_eq!(plans(before), [2, 2, 0], "each is destroyed once");
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_plan_is_reclaimed_after_a_panic_between_two_launches() {
    let fail = |_: &mut Engine| panic_at_launch(2);
    is_reclaimed_after_the_proof(&OP, fail, 0);
}

#[test]
#[ignore = "requires CUDA"]
fn a_plan_is_kept_after_a_panic_until_the_proof_succeeds() {
    // A panic asks for no proof, so the one that fails is that of the recovery.
    let fail = |gpu: &mut Engine| {
        inspect(gpu, |e| {
            let cuda = e.device_mut::<Cuda>().unwrap();
            cuda.fail_next_proofs(1, "event is lost");
        });
        panic_at_launch(2);
    };
    is_reclaimed_after_the_proof(&OP, fail, 1);
}

/// The charge of the plan is admitted up to the exact limit. One byte more is
/// refused before the first launch, without a wait.
#[test]
#[ignore = "requires CUDA"]
fn the_charge_of_a_plan_is_reserved_before_the_first_launch() {
    // Without a scaling, the launches are the only submission of the call.
    let op = &C2c {
        normalisation: Normalisation::Backward,
        ..OP
    };
    on_device(|mut gpu| {
        let x = tensor(&[3, 5, 2]);
        let cpu = apply(op, &mut serial(), [&x]).unwrap();
        let there = x.to_device(&mut gpu).unwrap();
        drop(apply(op, &mut gpu, [&there]).unwrap());
        inspect(&mut gpu, |e| e.wait().unwrap());
        let (made, idle) = (plan_stats(), stats(&mut gpu));
        assert_eq!((idle.pending_bytes, idle.pending_records), (0, 0));
        let limit = idle.pending_bytes_limit - idle.module_bytes;
        let charge = |gpu: &mut Engine, bytes| {
            inspect(gpu, move |e| {
                e.device_mut::<Cuda>().unwrap().charge_plans(bytes);
            })
        };

        charge(&mut gpu, Some(limit));
        let y = apply(op, &mut gpu, [&there]).unwrap();
        assert_eq!(stats(&mut gpu).barriers, idle.barriers);
        close(&y.to_host(&mut gpu).unwrap(), &cpu);
        drop(y);

        charge(&mut gpu, Some(limit + 1));
        let before = stats(&mut gpu);
        assert_eq!((before.pending_bytes, before.pending_records), (0, 0));
        // The first launch from here on fails.
        fail_launch(1);
        let refused = apply(op, &mut gpu, [&there]).unwrap_err();
        println!("limit {limit}: {refused}");
        assert!(matches!(&refused, Error::Device(text) if !text.contains("EXEC_FAILED")));
        let after = stats(&mut gpu);
        assert_eq!(after.barriers, before.barriers);
        assert_eq!(after.host_waits, before.host_waits);
        assert_eq!(after.launches, before.launches);
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
        assert_eq!(after.live_allocations, idle.live_allocations);

        charge(&mut gpu, None);
        let armed = apply(op, &mut gpu, [&there]).unwrap_err();
        assert!(
            matches!(&armed, Error::Device(text) if text.contains("EXEC_FAILED")),
            "the refused call had launched: {armed}"
        );
        // The engine is usable, and so is the plan.
        let y = apply(op, &mut gpu, [&there]).unwrap();
        close(&y.to_host(&mut gpu).unwrap(), &cpu);
        assert_eq!(plans(made), [0, 0, 0]);
    });
}
