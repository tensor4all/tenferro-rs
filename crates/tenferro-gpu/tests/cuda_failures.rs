//! Admission, failures and recovery of the CUDA engine on a real device (S5,
//! S5a, E5, E5a).
//!
//! Run each allocator once:
//!
//! ```text
//! TENFERRO_CUDA_ALLOCATOR=<vmm|pool> cargo test --locked -j4 -p tenferro-gpu \
//!   --features cuda,test-hooks --test cuda_failures -- --ignored --nocapture --test-threads=1
//! ```
//!
//! A healthy device loses no completion, so the feature `test-hooks` makes the
//! engine fail where it proves one. A test fails without a device; it never
//! skips itself.

#![cfg(all(feature = "cuda", feature = "test-hooks"))]

mod one_route_device;

use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

use one_route_device::*;
use tenferro_core::{
    engine::{Engine, Execution},
    layout::Layout,
    op::{apply, run_into_with_modes, Combine, Error, NO_INPUTS},
    storage::DeviceMemory,
    target::{Coeff, TargetMode},
    tensor::{DType, Tensor},
};
use tenferro_gpu::cuda::{
    cudarc::driver::sys,
    one_route::{
        Context, Cuda, CudaExt, DeviceStats, ForeignOwner, Keepalive, Memory, QuarantineWatch,
        ReadyOn,
    },
};

fn send(values: &[f64], gpu: &mut Engine) -> Tensor {
    let x = Tensor::new([values.len()], values).unwrap().into_dyn();
    x.to_device(gpu).unwrap()
}

fn hook<T: Send + 'static>(
    gpu: &mut Engine,
    hook: impl Fn(&mut Cuda) -> T + Send + Sync + 'static,
) -> T {
    inspect(gpu, move |e| hook(e.device_mut::<Cuda>().unwrap()))
}

fn watch(gpu: &mut Engine) -> QuarantineWatch {
    hook(gpu, |cuda| cuda.quarantine_watch())
}

/// The cause for which the engine is broken.
fn broken<T>(result: Result<T, Error>) -> String {
    match result.err() {
        Some(Error::EngineBroken(cause)) => cause,
        other => panic!("unexpected {other:?}"),
    }
}

fn quarantine(x: &Tensor) -> Option<String> {
    x.device::<Memory>().unwrap().quarantine()
}

/// Opens the gate later, from another thread.
fn open_later(gate: Closed) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        thread::sleep(Duration::from_millis(300));
        gate.open();
    })
}

/// Counts its drop. It owns memory of the same engine, whose release takes
/// locks of the runtime.
struct Kept {
    drops: Arc<AtomicUsize>,
    _memory: Tensor,
}

impl Drop for Kept {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

/// The result of one submission that keeps values of so many bytes, and
/// whether it got as far as enqueueing.
fn submit_keeping(
    gpu: &mut Engine,
    bytes: &[usize],
    drops: &Arc<AtomicUsize>,
) -> (Result<Tensor, Error>, bool) {
    let memory = send(&[1.0], gpu);
    let keep = |&bytes: &usize| {
        let kept = Kept {
            drops: Arc::clone(drops),
            _memory: memory.view().to_tensor(),
        };
        Keepalive::new(kept, bytes)
    };
    let keep = Mutex::new(bytes.iter().map(keep).collect::<Vec<_>>());
    let ran = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&ran);
    let op = kernel(2, move |e, _, y| {
        let keep = std::mem::take(&mut *keep.lock().unwrap());
        // SAFETY: the fill covers `y` and needs no host memory.
        unsafe {
            submit(e, y, keep, |scope, to| {
                seen.store(true, Ordering::Relaxed);
                fill(scope, to, 3, 2)
            })
        }
    });
    let y = apply(&op, gpu, NO_INPUTS);
    (y, ran.load(Ordering::Relaxed))
}

/// Waits, so that uploads are no longer pending.
fn settle(gpu: &mut Engine) {
    inspect(gpu, |e| e.wait().unwrap());
}

fn count(drops: &AtomicUsize) -> usize {
    drops.load(Ordering::Relaxed)
}

/// What waits, copies and launches change.
fn activity(stats: &DeviceStats) -> [u64; 6] {
    [
        stats.barriers,
        stats.host_waits,
        stats.pressure_polls,
        stats.direct_copies,
        stats.staged_copies,
        stats.launches,
    ]
}

#[test]
#[ignore = "requires CUDA"]
fn a_call_refused_before_any_work_leaves_no_trace() {
    on_device(|gpu| {
        let x = send(&[1.0, 2.0], gpu);
        assert_eq!(values::<f64>(&x, gpu), [1.0, 2.0]);
        let before = stats(gpu);
        // One TiB, which the device does not have.
        let error = apply(&duplicate(1 << 37), gpu, [&x]).unwrap_err();
        println!("out of memory: {error}");
        assert!(matches!(error, Error::Device(_)));
        let mut target = [send(&[0.0; 3], gpu)];
        let modes = [TargetMode::Overwrite];
        let error = run_into_with_modes(&Combine, gpu, [&x], &mut target, &modes).unwrap_err();
        println!("validation: {error}");
        drop(target);
        settle(gpu);

        let after = stats(gpu);
        println!("{after:?}");
        assert_eq!(after.launches, before.launches);
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
        assert_eq!(after.live_allocations, before.live_allocations);
        assert_eq!(after.quarantined_allocations, 0);
        let y = apply(&duplicate(2), gpu, [&x]).unwrap();
        assert_eq!(values::<f64>(&y, gpu), [1.0, 2.0]);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn unproven_completion_quarantines_until_the_engine_recovers_in_place() {
    on_device(|gpu| {
        let len = 1 << 12;
        let x = send(&numbers(len), gpu);
        settle(gpu);
        let (place, domain) = (stream(gpu), gpu.target().domain());
        let watch = watch(gpu);
        let gate = Gate::close(gpu);
        hook(gpu, |cuda| cuda.fail_next_proofs(1, "event is lost"));
        let op = kernel(len, move |e, _, y| {
            // SAFETY: the fill stays inside `y`.
            unsafe {
                submit(e, y, Vec::new(), |scope, to| {
                    fill(scope, to, 1, len)?;
                    Err(Error::Device("the second call failed".into()))
                })
            }
        });
        let cause = broken(apply(&op, gpu, NO_INPUTS));
        println!("cause: {cause}");
        assert!(cause.starts_with("device error: the second call failed"));
        assert!(cause.ends_with("event is lost"));

        // The output is kept although nobody owns it, and nothing is reused:
        // every call is refused with the first cause.
        assert_eq!(watch.read(), (1, 8 * len));
        assert_eq!(broken(apply(&duplicate(len), gpu, [&x])), cause);
        assert_eq!(broken(x.to_host(gpu)), cause);
        assert_eq!(broken(x.to_device(gpu)), cause);
        assert!(quarantine(&x).is_none(), "its values were proven before");
        assert_eq!(watch.read(), (1, 8 * len));

        // The recovery waits for the work, which is still queued.
        let opener = open_later(gate);
        gpu.recover().unwrap();
        opener.join().unwrap();
        assert_eq!((stream(gpu), gpu.target().domain()), (place, domain));
        assert_eq!(watch.read(), (0, 0));
        let y = apply(&duplicate(len), gpu, [&x]).unwrap();
        assert!(values::<f64>(&y, gpu) == numbers(len));
        drop((x, y));
        let after = stats(gpu);
        println!("{after:?}");
        assert_eq!((after.live_allocations, after.live_bytes), (0, 0));
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_recovery_gives_up_the_staging_of_uploads_and_downloads() {
    on_device(|gpu| {
        let len = 1 << 12;
        assert_eq!(stats(gpu).staging_bytes, 0);
        let x = send(&numbers(len), gpu);
        settle(gpu);
        assert_eq!(stats(gpu).staging_bytes, 8 * len, "kept for an upload");
        assert!(values::<f64>(&x, gpu) == numbers(len));
        assert_eq!(stats(gpu).staging_bytes, 2 * 8 * len);
        let (place, domain) = (stream(gpu), gpu.target().domain());

        // The download that uses the buffer is the one whose proof fails, and
        // the first recovery has none either.
        hook(gpu, |cuda| cuda.fail_next_proofs(2, "event is lost"));
        let cause = broken(x.to_host(gpu));
        println!("cause: {cause}");
        assert!(matches!(gpu.recover(), Err(Error::RecoveryFailed { .. })));
        gpu.recover().unwrap();
        assert_eq!(stats(gpu).staging_bytes, 0);
        assert_eq!((stream(gpu), gpu.target().domain()), (place, domain));

        assert!(values::<f64>(&x, gpu) == numbers(len));
        assert_eq!(stats(gpu).staging_bytes, 8 * len);

        // An upload that is still queued at the recovery leaves nothing either.
        let gate = Gate::close(gpu);
        let y = send(&numbers(len), gpu);
        hook(gpu, |cuda| cuda.fail_next_proofs(1, "event is lost"));
        broken(x.to_host(gpu));
        let opener = open_later(gate);
        gpu.recover().unwrap();
        opener.join().unwrap();
        assert_eq!(stats(gpu).staging_bytes, 0);
        assert!(values::<f64>(&y, gpu) == numbers(len));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn uploads_reuse_their_staging_once_it_is_complete() {
    on_device(|gpu| {
        let len = 1 << 12;
        let gate = Gate::close(gpu);
        let held = [1.0, 2.0].map(|value| send(&vec![value; len], gpu));
        // Both are queued, so neither chunk may be written again.
        let queued = stats(gpu);
        assert_eq!(queued.staging_bytes, 0);
        assert!(queued.pending_bytes >= 2 * 8 * len);
        gate.open();
        settle(gpu);
        assert_eq!(stats(gpu).staging_bytes, 2 * 8 * len);
        for (x, value) in held.iter().zip([1.0, 2.0]) {
            assert!(values::<f64>(x, gpu) == vec![value; len]);
        }
        let warm = stats(gpu).staging_bytes;
        for _ in 0..20 {
            drop(send(&numbers(len), gpu));
            settle(gpu);
        }
        assert_eq!(stats(gpu).staging_bytes, warm);
    });
}

/// Memory of the driver, which the test frees after its imports are gone.
struct Lender(Context, u64);

/// Leaves the memory to its [`Lender`].
struct Borrowed;

impl ForeignOwner for Borrowed {
    fn release(self: Box<Self>) {}
}

impl Lender {
    fn new(gpu: &mut Engine, bytes: usize) -> Self {
        let context = hook(gpu, |cuda| cuda.context().unwrap());
        let mut base = 0;
        let made = context.enter(|| {
            // SAFETY: the driver writes one address, and the fill stays inside.
            unsafe {
                driver(sys::cuMemAlloc_v2(&mut base, bytes))?;
                driver(sys::cuMemsetD8_v2(base, 1, bytes))?;
                // The fill may still run when the call returns.
                driver(sys::cuCtxSynchronize())
            }
        });
        made.unwrap().unwrap();
        Self(context, base)
    }

    fn lend(&self, gpu: &mut Engine, len: usize) -> Tensor {
        let base = self.1;
        let import = move |e: &mut Execution<'_>| {
            // SAFETY: the fill is complete, and nobody writes again.
            unsafe { e.import(base, 8 * len, ReadyOn::synchronized(), Borrowed) }
                .map_err(|(error, _)| error)
        };
        let memory = inspect(gpu, import).unwrap();
        let layout = Layout::compact(&[len]).unwrap();
        // SAFETY: all numbers are initialised.
        let x = unsafe { Tensor::from_device(layout, DType::F64, Box::new(memory)) };
        x.map_err(|(error, _)| error).unwrap()
    }

    fn free(self) {
        // SAFETY: the engine has released every import.
        let freed = self
            .0
            .enter(|| driver(unsafe { sys::cuMemFree_v2(self.1) }));
        freed.unwrap().unwrap();
    }
}

#[test]
#[ignore = "requires CUDA"]
fn two_imports_of_one_allocation_are_one_in_the_quarantine() {
    on_device(|gpu| {
        let len = 1 << 12;
        let lender = Lender::new(gpu, 8 * len);
        let imports = [(); 2].map(|()| lender.lend(gpu, len));
        let live = stats(gpu);
        assert_eq!((live.live_imports, live.imported_allocations), (2, 1));
        assert!(live.imported_bytes >= 8 * len);
        let watch = watch(gpu);
        let gate = Gate::close(gpu);
        let results = [0, 1].map(|index| apply(&duplicate(len), gpu, [&imports[index]]).unwrap());
        hook(gpu, |cuda| cuda.fail_next_proofs(1, "event is lost"));
        broken(results[0].to_host(gpu));
        let (outputs, bytes) = watch.read();
        for import in imports {
            drop(import);
            let expected = (outputs + 1, bytes + live.imported_bytes);
            assert_eq!(watch.read(), expected);
        }
        let opener = open_later(gate);
        gpu.recover().unwrap();
        opener.join().unwrap();
        assert_eq!(watch.read(), (0, 0));
        for result in &results {
            assert_eq!(values::<f64>(result, gpu), vec![filled(1); len]);
        }
        settle(gpu);
        let after = stats(gpu);
        assert_eq!((after.live_imports, after.imported_allocations), (0, 0));
        assert_eq!(after.imported_bytes, 0);
        lender.free();
    });
}

#[test]
#[ignore = "requires CUDA"]
fn results_of_unproven_work_are_refused_until_a_recovery_proves_them() {
    on_device(|gpu| {
        let len = 1 << 12;
        let watch = watch(gpu);
        let [x, operand, unrelated, other] = [(); 4].map(|()| send(&numbers(len), gpu));
        settle(gpu);
        let idle = stats(gpu);
        assert_eq!(idle.live_allocations, 4);
        let gate = Gate::close(gpu);
        // An output, an alias of it, a result made from it, and two more.
        let y = apply(&duplicate(len), gpu, [&x]).unwrap();
        let alias = y.view().to_tensor();
        let z = apply(&duplicate(len), gpu, [&alias]).unwrap();
        let spare = apply(&duplicate(len), gpu, [&operand]).unwrap();
        assert_eq!(watch.read(), (0, 0));
        hook(gpu, |cuda| cuda.fail_next_proofs(2, "event is lost"));
        let wait = kernel(0, |e, _, _| e.wait());
        let cause = broken(apply(&wait, gpu, NO_INPUTS));
        assert!(cause.ends_with("event is lost"));

        // Before anything is dropped: the three outputs, and the alias is none.
        let size = 8 * len;
        assert_eq!(watch.read(), (3, 3 * size));
        let refused = |gpu: &mut Engine| {
            for tensor in [&y, &alias, &z] {
                assert_eq!(quarantine(tensor).as_ref(), Some(&cause));
            }
            for tensor in [&x, &unrelated] {
                assert_eq!(quarantine(tensor), None);
            }
            // The engine itself refuses every call.
            for tensor in [&x, &y, &alias, &z, &unrelated] {
                assert_eq!(broken(tensor.to_host(gpu)), cause);
                assert_eq!(broken(apply(&duplicate(len), gpu, [tensor])), cause);
            }
        };
        refused(gpu);
        // An output counts with an owner and without. Memory that the work does
        // not reach is released, and an operand of the work is kept.
        drop(spare);
        assert_eq!(watch.read(), (3, 3 * size));
        drop(other);
        assert_eq!(watch.read(), (3, 3 * size));
        assert_eq!(quarantine(&operand), None);
        drop(operand);
        assert_eq!(watch.read(), (4, 4 * size));

        // A recovery without a proof changes nothing.
        match gpu.recover().unwrap_err() {
            Error::RecoveryFailed { cause: first, .. } => assert_eq!(first, cause),
            other => panic!("unexpected {other:?}"),
        }
        refused(gpu);
        assert_eq!(watch.read(), (4, 4 * size));

        // A proof covers all work of the stream, so every result is valid.
        let opener = open_later(gate);
        gpu.recover().unwrap();
        opener.join().unwrap();
        assert_eq!(watch.read(), (0, 0));
        for tensor in [&x, &y, &alias, &z, &unrelated] {
            assert!(quarantine(tensor).is_none());
            assert!(values::<f64>(tensor, gpu) == numbers(len));
        }
        let after = stats(gpu);
        println!("{idle:?}\n{after:?}");
        assert_eq!(after.live_allocations, 4, "x, y, z and the unrelated one");
        assert_eq!(after.live_bytes, idle.live_bytes);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_terminal_failure_of_the_runtime_is_never_recovered() {
    on_device(|healthy| {
        let len = 1 << 12;
        let mut gpu = open();
        let watch = watch(&mut gpu);
        let x = send(&numbers(len), &mut gpu);
        let y = apply(&duplicate(len), &mut gpu, [&x]).unwrap();
        hook(&mut gpu, |cuda| cuda.break_runtime());
        let cause = broken(apply(&duplicate(len), &mut gpu, [&x]));
        println!("cause: {cause}");
        // The upload of `x` is as unproven as the work that reads it.
        let kept = watch.read();
        assert_eq!(kept, (2, 16 * len));
        drop(y);
        assert_eq!(watch.read(), kept);
        for _ in 0..2 {
            match gpu.recover().unwrap_err() {
                Error::RecoveryFailed {
                    cause: first,
                    reason,
                } => {
                    println!("no recovery: {reason}");
                    assert_eq!(first, cause);
                }
                other => panic!("unexpected {other:?}"),
            }
            assert_eq!(broken(x.to_host(&mut gpu)), cause);
            assert_eq!(broken(x.to_device(&mut gpu)), cause);
            assert_eq!(broken(apply(&duplicate(len), &mut gpu, [&x])), cause);
            assert!(quarantine(&x).is_some());
            assert_eq!(watch.read(), kept, "neither released nor reused");
        }
        drop(gpu);
        assert_eq!(watch.read(), kept, "kept without the engine too");
        drop(x);
        assert_eq!(watch.read(), kept);
        // Other engines of the process are not affected.
        let z = send(&numbers(len), healthy);
        assert!(values::<f64>(&z, healthy) == numbers(len));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_source_that_fails_for_good_never_gives_its_allocation_back() {
    on_device(|two| {
        let len = 1 << 12;
        let mut one = open();
        let (source, destination) = (watch(&mut one), watch(two));
        let x = send(&numbers(len), &mut one);
        let own = send(&numbers(len), two);
        hook(&mut one, |cuda| cuda.break_runtime());
        let cause = broken(x.to_engine(&mut one, two));
        println!("cause: {cause}");
        assert_eq!(broken(own.to_host(two)), cause);
        assert_eq!(broken(x.to_host(&mut one)), cause);

        // The destination proves its own stream. That says nothing about the
        // source, which stays broken with its first cause.
        two.recover().unwrap();
        assert!(values::<f64>(&own, two) == numbers(len));
        for _ in 0..2 {
            assert!(matches!(
                one.recover(),
                Err(Error::RecoveryFailed { cause: first, .. }) if first == cause
            ));
            assert_eq!(broken(x.to_engine(&mut one, two)), cause);
        }
        assert_eq!(source.read(), (1, 8 * len));
        drop(x);
        assert_eq!(source.read(), (1, 8 * len));
        assert_eq!(broken(own.to_device(&mut one)), cause);
        assert_eq!(source.read(), (1, 8 * len));
        assert_eq!(destination.read(), (0, 0));
        assert!(values::<f64>(&own, two) == numbers(len));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn host_bytes_are_admitted_up_to_the_exact_limit() {
    on_device(|gpu| {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut kept = 0;
        let mut check = |gpu: &mut Engine| {
            let idle = stats(gpu);
            assert_eq!((idle.pending_bytes, idle.pending_records), (0, 0));
            let limit = idle.pending_bytes_limit - idle.module_bytes;
            println!("limit {limit}, modules {}", idle.module_bytes);
            for bytes in [vec![limit], vec![limit - 1, 1]] {
                let (y, ran) = submit_keeping(gpu, &bytes, &drops);
                assert!(ran);
                assert_eq!(values::<f64>(&y.unwrap(), gpu), [filled(3); 2]);
                kept += bytes.len();
                assert_eq!(count(&drops), kept);
            }
            let before = activity(&stats(gpu));
            for bytes in [vec![limit + 1], vec![limit, 1], vec![1, usize::MAX]] {
                let (y, ran) = submit_keeping(gpu, &bytes, &drops);
                assert!(matches!(y, Err(Error::Device(_))), "{y:?}");
                assert!(!ran, "refused before the first enqueue");
                kept += bytes.len();
            }
            assert_eq!(activity(&stats(gpu)), before, "nobody waited");
            settle(gpu);
            let after = stats(gpu);
            assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
            assert_eq!(count(&drops), kept, "a refusal gives everything back");
        };
        check(gpu);
        // A loaded kernel takes its share of the same limit.
        let x = send(&numbers(6), gpu).slice(0, 0..6, 2).unwrap();
        assert_eq!(values::<f64>(&x, gpu), [0.25, 2.25, 4.25]);
        assert!(stats(gpu).module_bytes > 0);
        check(gpu);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn records_are_admitted_up_to_the_exact_limit() {
    on_device(|gpu| {
        let drops = Arc::new(AtomicUsize::new(0));
        let limit = stats(gpu).pending_records_limit;
        println!("limit {limit}");
        let (y, ran) = submit_keeping(gpu, &vec![0; limit], &drops);
        assert!(ran);
        assert_eq!(values::<f64>(&y.unwrap(), gpu), [filled(3); 2]);
        assert_eq!(count(&drops), limit);
        let before = activity(&stats(gpu));
        let (y, ran) = submit_keeping(gpu, &vec![0; limit + 1], &drops);
        assert!(matches!(y, Err(Error::Device(_))), "{y:?}");
        assert!(!ran);
        assert_eq!(activity(&stats(gpu)), before, "nobody waited");
        settle(gpu);
        let after = stats(gpu);
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
        assert_eq!(count(&drops), 2 * limit + 1);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_large_work_area_is_not_a_charge_on_host_bytes() {
    on_device(|gpu| {
        const GIB: usize = 1 << 30;
        let before = stats(gpu);
        assert!(before.pending_bytes_limit < GIB);
        let op = kernel(1, |e, _, y| {
            let area = e.device_mut::<Cuda>().unwrap().memory(GIB)?;
            // SAFETY: both fills stay inside memory that the kernel may write.
            unsafe {
                submit(e, y, Vec::new(), |scope, to| {
                    fill(scope, scope.write(&area)?, 1, GIB / 8)?;
                    fill(scope, to, 2, 1)
                })
            }?;
            let stats = e.cuda().unwrap().stats();
            println!("{stats:?}");
            assert!(stats.live_bytes >= GIB);
            assert_eq!(stats.pending_bytes, 0);
            Ok(())
        });
        let y = apply(&op, gpu, NO_INPUTS).unwrap();
        assert_eq!(values::<f64>(&y, gpu), [filled(2)]);
        drop(y);
        assert_eq!(stats(gpu).live_bytes, before.live_bytes);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_group_refused_after_another_one_leaves_that_one_to_retire_normally() {
    on_device(|gpu| {
        let drops = Arc::new(AtomicUsize::new(0));
        let kept = Kept {
            drops: Arc::clone(&drops),
            _memory: send(&[1.0], gpu),
        };
        let first = Mutex::new(Some(Keepalive::new(kept, 8)));
        let before = stats(gpu);
        let gate = Gate::close(gpu);
        let ran = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&ran);
        let op = kernel(2, move |e, _, y| {
            let limit = e.cuda().unwrap().stats().pending_bytes_limit;
            let keep = first.lock().unwrap().take().into_iter().collect();
            let memory = y.device::<Memory>().unwrap();
            // SAFETY: the fill stays inside `y`.
            unsafe { e.with_raw(keep, |scope| fill(scope, scope.write(memory)?, 1, 2)) }?;
            let keep = vec![Keepalive::new((), limit + 1)];
            // SAFETY: the group is refused.
            unsafe {
                submit(e, y, keep, |_, _| {
                    seen.store(true, Ordering::Relaxed);
                    Ok(())
                })
            }
        });
        let refused = apply(&op, gpu, NO_INPUTS).unwrap_err();
        assert!(matches!(refused, Error::Device(_)), "{refused}");
        assert!(!ran.load(Ordering::Relaxed));
        let queued = stats(gpu);
        assert_eq!(activity(&queued), activity(&before), "nobody waited");
        assert!(queued.pending_records >= 2);
        assert_eq!(count(&drops), 0, "the first group is queued");
        gate.open();
        settle(gpu);
        assert_eq!(count(&drops), 1);
        let after = stats(gpu);
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
        assert_eq!(after.live_allocations, 0);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn pressure_waits_for_older_work_and_destroys_what_it_kept() {
    on_device(|gpu| {
        let drops = Arc::new(AtomicUsize::new(0));
        let before = stats(gpu);
        let most = before.pending_bytes_limit / 4 * 3;
        let gate = Gate::close(gpu);
        let (first, ran) = submit_keeping(gpu, &[most], &drops);
        assert!(ran);
        assert_eq!(count(&drops), 0);
        assert_eq!(stats(gpu).pressure_polls, before.pressure_polls);
        // The next one fits only when the first one is complete.
        let opener = open_later(gate);
        let (second, ran) = submit_keeping(gpu, &[most], &drops);
        opener.join().unwrap();
        assert!(ran);
        let after = stats(gpu);
        println!("{after:?}");
        assert!(after.pressure_polls > before.pressure_polls);
        assert_eq!(after.barriers, before.barriers);
        assert_eq!(count(&drops), 1, "the last owner of the first value");
        assert_eq!(values::<f64>(&first.unwrap(), gpu), [filled(3); 2]);
        assert_eq!(values::<f64>(&second.unwrap(), gpu), [filled(3); 2]);
        assert_eq!(count(&drops), 2);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn warm_combines_neither_wait_nor_grow() {
    on_device(|gpu| {
        let len = 1 << 12;
        let x = send(&numbers(len), gpu);
        let mut y = [send(&vec![0.0; len], gpu)];
        let modes = [TargetMode::Combine {
            alpha: Coeff::real(1.0),
            beta: Coeff::real(1.0),
        }];
        let add = |gpu: &mut Engine, y: &mut [Tensor; 1]| {
            run_into_with_modes(&Combine, gpu, [&x], y, &modes).unwrap()
        };
        add(gpu, &mut y);
        let warm = stats(gpu);
        (0..100).for_each(|_| add(gpu, &mut y));
        let after = stats(gpu);
        println!("{after:?}");
        let mut expected = activity(&warm);
        expected[5] += 100;
        assert_eq!(activity(&after), expected);
        assert_eq!(after.live_bytes, warm.live_bytes);
        assert_eq!(after.reserved_bytes, warm.reserved_bytes);
        assert_eq!(after.module_bytes, warm.module_bytes);
        let sum: Vec<f64> = numbers(len).iter().map(|v| 101.0 * v).collect();
        assert!(values::<f64>(&y[0], gpu) == sum);
    });
}
