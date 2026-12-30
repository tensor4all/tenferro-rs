//! The FFT does not wait: its plans are used again, evicted and destroyed
//! while and after their work is queued (E3, E3a, S5).
//!
//! Run each allocator once:
//!
//! ```text
//! TENFERRO_CUDA_ALLOCATOR=<vmm|pool> cargo test --locked -j4 -p tenferro-one-route-fft \
//!   --features cuda,test-hooks --test cuda_retire -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The counters of plans belong to the process, so the tests need one thread. A
//! test fails without a device; it never skips itself.
//!
//! Nothing makes a plan while a gate is closed, because cuFFT may wait for the
//! device then.

#![cfg(feature = "cuda")]

mod device;

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use device::{close, compact, inspect, on_device, plans, stats, tensor, values, Gate};
use num_complex::{Complex, Complex32, Complex64};
use tenferro_core::{
    engine::Engine,
    op::{apply, run_into_with_modes, Combine, Input},
    target::{Coeff, TargetMode},
    tensor::Tensor,
};
use tenferro_cpu::one_route::serial;
use tenferro_gpu::cuda::{
    cudarc::driver::sys::{self, CUresult},
    one_route::{CudaExt, Keepalive, Memory},
};
use tenferro_one_route_fft::{
    cuda::{plan_stats, PlanStats},
    C2c, Direction, Normalisation,
};

fn op(axis: isize, direction: Direction, normalisation: Normalisation) -> C2c {
    C2c {
        axis,
        direction,
        normalisation,
    }
}

/// A transform with a scaling. Four of them are the identity.
const ORTHO: C2c = C2c {
    axis: 0,
    direction: Direction::Forward,
    normalisation: Normalisation::Ortho,
};

fn ops(axis: isize) -> impl Iterator<Item = C2c> {
    [Direction::Forward, Direction::Inverse]
        .into_iter()
        .flat_map(move |direction| {
            [
                Normalisation::Forward,
                Normalisation::Backward,
                Normalisation::Ortho,
            ]
            .map(|normalisation| op(axis, direction, normalisation))
        })
}

fn input(x: &Tensor, conj: bool) -> Input<'_> {
    if conj {
        Input::from(x).conj()
    } else {
        Input::from(x)
    }
}

fn open_later(gate: &Arc<Gate>) -> thread::JoinHandle<()> {
    let gate = Arc::clone(gate);
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(300));
        gate.open();
    })
}

/// Asks the driver until the stream is idle, without telling the engine.
fn until_idle(gpu: &mut Engine) {
    inspect(gpu, |e| {
        // SAFETY: this only asks the driver, and enqueues nothing.
        unsafe {
            e.with_raw(Vec::new(), |scope| {
                while sys::cuStreamQuery(scope.stream()) == CUresult::CUDA_ERROR_NOT_READY {
                    thread::sleep(Duration::from_millis(1));
                }
                Ok(())
            })
        }
        .unwrap();
    });
}

/// Where the memory of `x` is on the device.
fn address(gpu: &mut Engine, x: &Tensor) -> u64 {
    let x = x.view().to_tensor();
    inspect(gpu, move |e| {
        let memory = x.device::<Memory>().unwrap();
        // SAFETY: nothing is enqueued.
        unsafe { e.with_raw(Vec::new(), |scope| scope.read(memory)) }.unwrap()
    })
}

#[test]
#[ignore = "requires CUDA"]
fn every_operand_and_normalisation_agrees_with_the_cpu_without_a_wait() {
    on_device(|mut gpu| {
        for dims in [[8, 3, 2], [3, 5, 2], [2, 7, 4], [1, 5, 3]] {
            let double = tensor(&dims);
            let single: Vec<Complex32> = values::<Complex64>(&double)
                .iter()
                .map(|v| Complex::new(v.re as f32, v.im as f32))
                .collect();
            for x in [compact(&dims, &single), double] {
                let there = x.to_device(&mut gpu).unwrap();
                let whole = (x.view().to_tensor(), there.view().to_tensor());
                let turned = [&x, &there].map(|x| x.permute(&[2, 0, 1]).unwrap());
                for (x, there) in [whole, turned.into()] {
                    for (op, conj) in (0..3)
                        .flat_map(ops)
                        .flat_map(|op| [(op, false), (op, true)])
                    {
                        let expected = apply(&op, &mut serial(), [input(&x, conj)]).unwrap();
                        let before = stats(&mut gpu).barriers;
                        let y = apply(&op, &mut gpu, [input(&there, conj)]).unwrap();
                        // A donated operand is transformed in place.
                        let copy = apply(&Combine, &mut gpu, [&there]).unwrap();
                        let copy = Input::from(copy);
                        let copy = if conj { copy.conj() } else { copy };
                        let z = apply(&op, &mut gpu, [copy]).unwrap();
                        assert_eq!(stats(&mut gpu).barriers, before, "{op:?}");
                        close(&y.to_host(&mut gpu).unwrap(), &expected);
                        close(&z.to_host(&mut gpu).unwrap(), &expected);
                    }
                }
            }
        }
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_target_with_gaps_is_combined_with_the_transform() {
    on_device(|mut gpu| {
        let x = tensor(&[4, 6]);
        let there = x.to_device(&mut gpu).unwrap();
        let old = tensor(&[7, 13]);
        let part = |y: &Tensor| y.slice(0, 2..6, 1).unwrap().slice(1, 1..13, 2).unwrap();
        let combine = TargetMode::Combine {
            alpha: Coeff::complex(-1.5, 0.5),
            beta: Coeff::complex(0.25, 3.0),
        };
        for mode in [TargetMode::Overwrite, combine] {
            for op in (0..2).flat_map(ops) {
                let mut cpu_y = part(&compact(&[7, 13], &values::<Complex64>(&old)));
                let out = std::slice::from_mut(&mut cpu_y);
                run_into_with_modes(&op, &mut serial(), [&x], out, &[mode]).unwrap();
                let expected = apply(&Combine, &mut serial(), [&cpu_y]).unwrap();
                let mut y = part(&old.to_device(&mut gpu).unwrap());
                let out = std::slice::from_mut(&mut y);
                run_into_with_modes(&op, &mut gpu, [&there], out, &[mode]).unwrap();
                close(&y.to_host(&mut gpu).unwrap(), &expected);
            }
        }
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_thousand_queued_transforms_outlive_their_operands_and_their_evicted_plan() {
    on_device(|mut gpu| {
        let len = 1 << 10;
        let of = |case: usize| {
            let scale = 1.0 + case as f64;
            let wave = values::<Complex64>(&tensor(&[len]));
            compact(&[len], &wave.iter().map(|v| v * scale).collect::<Vec<_>>())
        };
        // Loads the kernels, whose memory then counts as idle.
        let warm = of(0).to_device(&mut gpu).unwrap();
        let warm = apply(&ORTHO, &mut gpu, [&warm]).unwrap();
        drop((apply(&Combine, &mut gpu, [&warm]).unwrap(), warm));
        inspect(&mut gpu, |e| e.wait().unwrap());
        gpu.clear_caches();
        let (start, idle) = (plan_stats(), stats(&mut gpu));
        for round in 0..10 {
            let cases: Vec<(Tensor, Tensor)> = (100 * round..100 * (round + 1))
                .map(|case| {
                    let x = of(case);
                    let y = apply(&ORTHO, &mut serial(), [&x]).unwrap();
                    (x.to_device(&mut gpu).unwrap(), y)
                })
                .collect();
            // Makes the plan, before the gate.
            drop(apply(&ORTHO, &mut gpu, [&cases[0].0]).unwrap());
            until_idle(&mut gpu);
            let before = (plan_stats(), stats(&mut gpu));

            let gate = Gate::close(&mut gpu);
            let mut results = Vec::new();
            for (x, expected) in cases {
                let y = apply(&ORTHO, &mut gpu, [&x]).unwrap();
                drop(x);
                results.push((y, expected));
            }
            gpu.clear_caches();
            // New memory, perhaps that of an operand which has just gone.
            let copies: Vec<(Tensor, Tensor)> = results
                .into_iter()
                .map(|(y, expected)| (apply(&Combine, &mut gpu, [&y]).unwrap(), expected))
                .collect();
            let queued = stats(&mut gpu);
            assert_eq!(queued.barriers, before.1.barriers);
            assert!(queued.pending_records >= 100, "nothing is queued");
            assert_eq!(queued.stream_plans, 1, "kept by its work alone");
            assert_eq!(plans(before.0), [0, 0, 0]);
            assert!(!gate.gave_up());
            gate.open();
            for (y, expected) in copies {
                close(&y.to_host(&mut gpu).unwrap(), &expected);
            }
            let after = stats(&mut gpu);
            assert_eq!(plans(before.0), [0, 1, 0]);
            assert_eq!((after.stream_plans, after.pending_records), (0, 0));
        }
        println!("plans {:?}, {:?}", plans(start), stats(&mut gpu));
        assert_eq!(plans(start), [10, 10, 0]);
        assert_eq!(stats(&mut gpu).live_bytes, idle.live_bytes);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_hundred_dependent_calls_are_queued_on_one_plan() {
    on_device(|mut gpu| {
        let x = tensor(&[16, 8]);
        // Makes the plan of the transform in place and loads the kernel.
        let warm = Input::from(x.to_device(&mut gpu).unwrap());
        drop(apply(&ORTHO, &mut gpu, [warm]).unwrap());
        let mut y = x.to_device(&mut gpu).unwrap();
        until_idle(&mut gpu);
        let place = address(&mut gpu, &y);
        let hits = gpu.lease_stats().hits;
        let (made, before) = (plan_stats(), stats(&mut gpu));

        let gate = Gate::close(&mut gpu);
        let held = stats(&mut gpu);
        for _ in 0..100 {
            y = apply(&ORTHO, &mut gpu, [Input::from(y)]).unwrap();
            assert_eq!(address(&mut gpu, &y), place, "a new output");
        }
        let queued = stats(&mut gpu);
        assert!(!gate.gave_up(), "the calls were not queued");
        println!("before {before:?}\nqueued {queued:?}");
        assert_eq!(plans(made), [0, 0, 0]);
        assert_eq!(gpu.lease_stats().hits, hits + 100);
        assert_eq!(queued.barriers, before.barriers);
        assert_eq!(queued.host_waits, before.host_waits);
        assert_eq!(queued.pressure_polls, before.pressure_polls);
        assert_eq!(queued.live_allocations, before.live_allocations);
        assert_eq!(queued.live_bytes, before.live_bytes);
        assert_eq!(queued.stream_plans, 1);
        // One share and one completion for each call.
        let records = queued.pending_records - held.pending_records;
        assert!((100..=200).contains(&records), "{records} records");
        let bytes = queued.pending_bytes - held.pending_bytes;
        assert!((100..=100 << 10).contains(&bytes), "{bytes} bytes");

        gate.open();
        // A hundred is a multiple of four.
        close(&y.to_host(&mut gpu).unwrap(), &x);
        assert_eq!(plans(made), [0, 0, 0]);
        gpu.clear_caches();
        assert_eq!(plans(made), [0, 1, 0]);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn an_evicted_plan_lives_until_the_last_of_its_submissions_is_complete() {
    on_device(|mut gpu| {
        let x = tensor(&[16, 8]);
        let warm = Input::from(x.to_device(&mut gpu).unwrap());
        drop(apply(&ORTHO, &mut gpu, [warm]).unwrap());
        let mut y = x.to_device(&mut gpu).unwrap();
        inspect(&mut gpu, |e| e.wait().unwrap());
        let (made, idle) = (plan_stats(), stats(&mut gpu));
        assert_eq!((idle.pending_bytes, idle.pending_records), (0, 0));

        // Each half of the chain is behind a gate of its own.
        let mut halves = Vec::new();
        for _ in 0..2 {
            let gate = Gate::close(&mut gpu);
            for _ in 0..50 {
                y = apply(&ORTHO, &mut gpu, [Input::from(y)]).unwrap();
            }
            halves.push((gate, stats(&mut gpu).pending_bytes));
        }
        gpu.clear_caches();
        let [(first, half), (second, all)] = [&halves[0], &halves[1]];
        assert!(!first.gave_up());
        assert_eq!(plans(made), [0, 0, 0]);

        // This fits when all of the first half is retired, and not before. The
        // second half cannot be, so nothing but the first is seen complete.
        first.open();
        let limit = idle.pending_bytes_limit - idle.module_bytes;
        let bytes = limit - (all - half);
        inspect(&mut gpu, move |e| {
            let keep = vec![Keepalive::new((), bytes)];
            // SAFETY: nothing is enqueued.
            unsafe { e.with_raw(keep, |_| Ok(())) }.unwrap();
        });
        let between = stats(&mut gpu);
        println!("{between:?}");
        assert!(!second.gave_up(), "the second half was not held");
        assert_eq!(between.pending_bytes, limit, "the first half is retired");
        assert_eq!(between.barriers, idle.barriers);
        assert_eq!(between.stream_plans, 1);
        assert_eq!(plans(made), [0, 0, 0], "fifty submissions still use it");

        second.open();
        close(&y.to_host(&mut gpu).unwrap(), &x);
        assert_eq!(stats(&mut gpu).stream_plans, 0);
        assert_eq!(plans(made), [0, 1, 0]);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_full_cache_destroys_every_evicted_plan_once() {
    on_device(|gpu| {
        let mut gpu = gpu.with_lease_limit(1);
        let cases = [8, 12].map(|len| {
            let x = tensor(&[len, 3]);
            let cpu = apply(&ORTHO, &mut serial(), [&x]).unwrap();
            (x.to_device(&mut gpu).unwrap(), cpu)
        });
        // Loads the kernel of the scaling. The engine keeps the memory of the last
        // coefficients, which then counts as idle. The two lengths have others, so
        // every call below replaces it.
        drop(apply(&ORTHO, &mut gpu, [&cases[1].0]).unwrap());
        inspect(&mut gpu, |e| e.wait().unwrap());
        gpu.clear_caches();
        let (made, idle) = (plan_stats(), stats(&mut gpu));
        assert_eq!(idle.stream_plans, 0);
        let results: Vec<Tensor> = (0..100)
            .map(|call| apply(&ORTHO, &mut gpu, [&cases[call % 2].0]).unwrap())
            .collect();
        for (call, y) in results.into_iter().enumerate() {
            close(&y.to_host(&mut gpu).unwrap(), &cases[call % 2].1);
        }
        println!("plans {:?}, {:?}", plans(made), gpu.lease_stats());
        assert_eq!(plans(made), [100, 99, 0]);
        gpu.clear_caches();
        assert_eq!(plans(made), [100, 100, 0]);
        let after = stats(&mut gpu);
        assert_eq!(after.stream_plans, 0);
        assert_eq!(after.live_allocations, idle.live_allocations);
        assert_eq!(after.live_bytes, idle.live_bytes);
    });
}

/// Queues a transform behind a gate and evicts its plan. Returns the counters
/// of plans before, and the result with what it must be.
fn evicted(gpu: &mut Engine) -> (Arc<Gate>, PlanStats, [Tensor; 2]) {
    let x = tensor(&[8, 4]);
    let there = x.to_device(gpu).unwrap();
    drop(apply(&ORTHO, gpu, [&there]).unwrap());
    until_idle(gpu);
    let made = plan_stats();
    let gate = Gate::close(gpu);
    let y = apply(&ORTHO, gpu, [&there]).unwrap();
    gpu.clear_caches();
    assert_eq!(stats(gpu).stream_plans, 1);
    assert_eq!(plans(made), [0, 0, 0]);
    let expected = apply(&ORTHO, &mut serial(), [&x]).unwrap();
    (gate, made, [y, expected])
}

#[test]
#[ignore = "requires CUDA"]
fn the_last_owner_of_a_plan_goes_when_its_work_is_seen_complete() {
    on_device(|mut gpu| {
        // An upload may look too, so it comes first.
        let other = tensor(&[12]).to_device(&mut gpu).unwrap();
        let (gate, made, [y, expected]) = evicted(&mut gpu);
        let before = stats(&mut gpu).barriers;
        gate.open();
        until_idle(&mut gpu);
        assert_eq!(plans(made), [0, 0, 0], "nobody has looked");
        // Making another plan looks at the finished work, and does not wait.
        drop(apply(&ORTHO, &mut gpu, [&other]).unwrap());
        assert_eq!(stats(&mut gpu).barriers, before);
        assert_eq!(plans(made), [1, 1, 0]);
        close(&y.to_host(&mut gpu).unwrap(), &expected);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn the_last_owner_of_a_plan_goes_under_pressure() {
    on_device(|mut gpu| {
        let (gate, made, [y, expected]) = evicted(&mut gpu);
        let before = stats(&mut gpu);
        let limit = before.pending_bytes_limit - before.module_bytes;
        let opener = open_later(&gate);
        inspect(&mut gpu, move |e| {
            let keep = vec![Keepalive::new((), limit)];
            // SAFETY: nothing is enqueued.
            unsafe { e.with_raw(keep, |_| Ok(())) }.unwrap();
        });
        opener.join().unwrap();
        assert!(!gate.gave_up());
        let after = stats(&mut gpu);
        println!("{before:?}\n{after:?}");
        assert!(after.pressure_polls > before.pressure_polls);
        assert_eq!(after.barriers, before.barriers);
        assert_eq!(plans(made), [0, 1, 0]);
        close(&y.to_host(&mut gpu).unwrap(), &expected);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn the_last_owner_of_a_plan_goes_when_the_engine_synchronises() {
    on_device(|mut gpu| {
        let (gate, made, [y, expected]) = evicted(&mut gpu);
        let opener = open_later(&gate);
        inspect(&mut gpu, move |e| {
            e.wait().unwrap();
            // Destroyed before the wait reports that the stream is idle.
            assert_eq!(plans(made), [0, 1, 0]);
        });
        opener.join().unwrap();
        assert!(!gate.gave_up());
        close(&y.to_host(&mut gpu).unwrap(), &expected);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn the_last_owner_of_a_plan_goes_with_the_engine() {
    on_device(|mut gpu| {
        let (gate, made, y) = evicted(&mut gpu);
        let opener = open_later(&gate);
        drop(gpu);
        opener.join().unwrap();
        assert!(!gate.gave_up());
        assert_eq!(plans(made), [0, 1, 0]);
        // The tensors outlive the engine and its plans.
        drop(y);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_cached_plan_with_queued_work_goes_with_the_engine() {
    on_device(|mut gpu| {
        let made = plan_stats();
        let x = tensor(&[8, 4]).to_device(&mut gpu).unwrap();
        drop(apply(&ORTHO, &mut gpu, [&x]).unwrap());
        let gate = Gate::close(&mut gpu);
        let y = apply(&ORTHO, &mut gpu, [&x]).unwrap();
        let opener = open_later(&gate);
        drop(gpu);
        opener.join().unwrap();
        assert!(!gate.gave_up());
        assert_eq!(plans(made), [1, 1, 0]);
        drop((x, y));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_warm_transform_never_waits() {
    on_device(|mut gpu| {
        let there = tensor(&[8, 4]).to_device(&mut gpu).unwrap();
        drop(apply(&ORTHO, &mut gpu, [&there]).unwrap());
        inspect(&mut gpu, |e| e.wait().unwrap());
        let (made, warm) = (plan_stats(), stats(&mut gpu));
        for _ in 0..100 {
            drop(apply(&ORTHO, &mut gpu, [&there]).unwrap());
        }
        let after = stats(&mut gpu);
        println!("100 calls: {warm:?} -> {after:?}");
        assert_eq!(after.barriers, warm.barriers);
        assert_eq!(after.host_waits, warm.host_waits);
        assert_eq!(after.pressure_polls, warm.pressure_polls);
        assert_eq!((after.direct_copies, after.staged_copies), (0, 0));
        assert_eq!(after.live_bytes, warm.live_bytes);
        assert_eq!(plans(made), [0, 0, 0]);
    });
}

#[cfg(feature = "test-hooks")]
mod failures {
    use tenferro_core::op::Error;
    use tenferro_gpu::cuda::one_route::Cuda;
    use tenferro_one_route_fft::cuda::fail_launch;

    use super::*;

    /// Two launches of one plan for the extents `[3, 5, 2]`, and a scaling.
    const OP: C2c = C2c { axis: 1, ..ORTHO };

    #[test]
    #[ignore = "requires CUDA"]
    fn a_failed_launch_waits_once_and_the_plan_stays_usable() {
        on_device(|mut gpu| {
            let x = tensor(&[3, 5, 2]);
            let cpu = apply(&OP, &mut serial(), [&x]).unwrap();
            let there = x.to_device(&mut gpu).unwrap();
            drop(apply(&OP, &mut gpu, [&there]).unwrap());
            let (made, idle) = (plan_stats(), stats(&mut gpu));
            for nth in [1, 2] {
                let warm = stats(&mut gpu);
                fail_launch(nth);
                let failed = apply(&OP, &mut gpu, [&there]).unwrap_err();
                println!("launch {nth}: {failed}");
                assert!(matches!(&failed, Error::Device(text) if text.contains("EXEC_FAILED")));
                let after = stats(&mut gpu);
                assert_eq!(after.barriers, warm.barriers + 1);
                assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
                assert_eq!(after.live_allocations, idle.live_allocations);
                let y = apply(&OP, &mut gpu, [&there]).unwrap();
                close(&y.to_host(&mut gpu).unwrap(), &cpu);
            }
            assert_eq!(plans(made), [0, 0, 0]);
            assert_eq!(gpu.lease_stats().hits, 4);
            assert_eq!(stats(&mut gpu).stream_plans, 1);
        });
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn a_plan_with_unproven_work_is_replaced_and_destroyed_after_the_proof() {
        on_device(|mut gpu| {
            let x = tensor(&[3, 5, 2]);
            let cpu = apply(&OP, &mut serial(), [&x]).unwrap();
            let there = x.to_device(&mut gpu).unwrap();
            drop(apply(&OP, &mut gpu, [&there]).unwrap());
            let made = plan_stats();
            let gate = Gate::close(&mut gpu);
            let y = apply(&OP, &mut gpu, [&there]).unwrap();
            inspect(&mut gpu, |e| {
                let cuda = e.device_mut::<Cuda>().unwrap();
                cuda.fail_next_proofs(1, "event is lost");
            });
            let failed = y.to_host(&mut gpu).unwrap_err();
            println!("{failed}");
            assert!(matches!(&failed, Error::EngineBroken(_)));
            let refused = apply(&OP, &mut gpu, [&there]).unwrap_err();
            assert!(matches!(&refused, Error::EngineBroken(_)));
            assert_eq!(plans(made), [0, 0, 0]);

            let opener = open_later(&gate);
            gpu.recover().unwrap();
            opener.join().unwrap();
            assert!(!gate.gave_up());
            assert_eq!(plans(made), [0, 1, 0], "destroyed once, after the proof");
            let y = apply(&OP, &mut gpu, [&there]).unwrap();
            close(&y.to_host(&mut gpu).unwrap(), &cpu);
            assert_eq!(plans(made), [1, 1, 0], "the old plan is not found");
        });
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn a_plan_whose_work_is_never_proven_is_never_destroyed() {
        on_device(|mut gpu| {
            let there = tensor(&[3, 5, 2]).to_device(&mut gpu).unwrap();
            drop(apply(&OP, &mut gpu, [&there]).unwrap());
            let made = plan_stats();
            let gate = Gate::close(&mut gpu);
            let y = apply(&OP, &mut gpu, [&there]).unwrap();
            let watch = inspect(&mut gpu, |e| {
                let cuda = e.device_mut::<Cuda>().unwrap();
                let watch = cuda.quarantine_watch();
                cuda.break_runtime();
                watch
            });
            let failed = apply(&OP, &mut gpu, [&there]).unwrap_err();
            println!("{failed}");
            assert!(matches!(&failed, Error::EngineBroken(_)));
            assert!(gpu.recover().is_err());
            assert!(!gate.gave_up(), "the work was not held");
            // The engine looks for finished work for the last time here. The
            // gate is still closed, so it cannot see that of the plan complete.
            drop(gpu);
            drop((there, y));
            assert_eq!(watch.plans(), 1);
            assert_eq!(plans(made), [0, 0, 0]);
            // The work may go on: all that it uses is leaked.
            gate.open();
        });
    }

    /// Retirement still runs on a broken engine (E5). The event of a submission
    /// proves that one complete, also if nothing can prove the whole stream.
    #[test]
    #[ignore = "requires CUDA"]
    fn an_engine_broken_for_good_destroys_a_plan_whose_work_is_seen_complete() {
        on_device(|mut gpu| {
            let (gate, made, [y, _]) = evicted(&mut gpu);
            let watch = inspect(&mut gpu, |e| {
                let cuda = e.device_mut::<Cuda>().unwrap();
                let watch = cuda.quarantine_watch();
                cuda.break_runtime();
                watch
            });
            let failed = apply(&Combine, &mut gpu, [&y]).unwrap_err();
            assert!(matches!(&failed, Error::EngineBroken(_)));
            assert!(gpu.recover().is_err());
            assert!(!gate.gave_up(), "the work was not held");
            assert_eq!((watch.plans(), plans(made)), (1, [0, 0, 0]));
            let held = watch.read();

            gate.open();
            let start = Instant::now();
            while watch.plans() != 0 && start.elapsed() < Duration::from_secs(10) {
                assert!(gpu.recover().is_err(), "the runtime is broken for good");
                thread::sleep(Duration::from_millis(1));
            }
            assert_eq!((watch.plans(), plans(made)), (0, [0, 1, 0]));
            assert_eq!(watch.read(), held, "the work area stays in quarantine");
            drop(gpu);
            assert_eq!(plans(made), [0, 1, 0], "destroyed once");
        });
    }
}
