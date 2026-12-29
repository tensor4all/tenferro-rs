//! The CUDA engine of the validated route on a real device (S3, S5, T7, E5, E6).
//!
//! Run each allocator once:
//!
//! ```text
//! TENFERRO_CUDA_ALLOCATOR=<vmm|pool> cargo test --locked -j4 -p tenferro-gpu --features cuda \
//!   --test one_route_engine -- --ignored --nocapture --test-threads=1
//! ```
//!
//! A test fails without a device; it never skips itself.

#![cfg(feature = "cuda")]

use std::{
    ffi::c_void,
    fmt, ptr,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread,
    time::Duration,
};

use num_complex::{Complex32, Complex64};
use tenferro_core::{
    engine::{Engine, EngineTarget, Execution},
    op::{apply, Call, Dims, Error, Meta, Metas, Op, Operand, Shapes, Support, NO_INPUTS},
    storage::DeviceMemory,
    target::{Target, TargetMeta},
    tensor::{DType, Element, Tensor, TensorError, View},
};
use tenferro_gpu::cuda::{
    cuda_devices,
    cudarc::driver::sys,
    one_route::{self, CudaExt, DeviceStats, Keepalive, Memory, Scope},
    CudaDeviceId,
};

const LIMIT: Duration = Duration::from_secs(120);

/// Runs a test with a time limit, after logging what it runs on.
fn on_device(test: impl FnOnce(&mut Engine)) {
    let (done, finished) = mpsc::channel::<()>();
    let watchdog = thread::spawn(move || {
        if finished.recv_timeout(LIMIT) == Err(mpsc::RecvTimeoutError::Timeout) {
            eprintln!("the test exceeded its limit of {LIMIT:?}");
            std::process::abort();
        }
    });
    let mut gpu = open();
    let mut driver = 0;
    // SAFETY: the driver writes one integer.
    unsafe { sys::cuDriverGetVersion(&mut driver) }
        .result()
        .unwrap();
    println!(
        "device: {:?}; driver CUDA {driver}; allocator: {:?}",
        cuda_devices().unwrap()[0],
        stats(&mut gpu).allocator
    );
    test(&mut gpu);
    drop(gpu);
    drop(done);
    watchdog.join().unwrap();
}

fn open() -> Engine {
    one_route::open(CudaDeviceId::from_ordinal(0)).unwrap()
}

/// An op with a compact `f64` output of `len` elements, made by a closure that
/// finishes it.
struct Kernel {
    len: usize,
    run: Box<Shared>,
}
type Shared =
    dyn Fn(&mut Execution<'_>, &[View<'_>], &mut Target<'_>) -> Result<(), Error> + Send + Sync;

impl fmt::Debug for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernel").finish_non_exhaustive()
    }
}

impl Op for Kernel {
    fn infer(&self, _: &mut Shapes, _: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(Meta::new(DType::F64, Dims::new(&[self.len])));
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let views: Vec<View<'_>> = x
            .iter()
            .filter_map(|x| match x {
                Operand::Read { view, .. } => Some(*view),
                Operand::InTarget { .. } => None,
            })
            .collect();
        (self.run)(&mut e, &views, &mut y[0])
    }
}

fn kernel(
    len: usize,
    run: impl Fn(&mut Execution<'_>, &[View<'_>], &mut Target<'_>) -> Result<(), Error>
        + Send
        + Sync
        + 'static,
) -> Kernel {
    Kernel {
        len,
        run: Box::new(run),
    }
}

/// One submission that fills `y`, and what it keeps.
///
/// # Safety
/// As for `CudaExt::with_raw`, and `enqueue` writes all of `y`.
unsafe fn submit(
    e: &mut Execution<'_>,
    y: &mut Target<'_>,
    keep: Vec<Keepalive>,
    enqueue: impl FnOnce(&Scope<'_>, u64) -> Result<(), Error>,
) -> Result<(), Error> {
    let token = e.submission_token(y)?;
    let memory = y.device::<Memory>().ok_or(Error::Placement)?;
    // SAFETY: forwarded to the caller.
    unsafe { e.with_raw(keep, |scope| enqueue(scope, scope.write(memory)?)) }?;
    // SAFETY: as above.
    unsafe { y.finish_enqueued(token) }
}

fn driver(result: sys::CUresult) -> Result<(), Error> {
    result
        .result()
        .map_err(|error| Error::Device(error.to_string()))
}

fn copy(scope: &Scope<'_>, to: u64, from: u64, elements: usize) -> Result<(), Error> {
    // SAFETY: the callers pass memory of `elements` numbers.
    driver(unsafe { sys::cuMemcpyDtoDAsync_v2(to, from, 8 * elements, scope.stream()) })
}

/// Every byte of the elements becomes `byte`.
fn fill(scope: &Scope<'_>, to: u64, byte: u8, elements: usize) -> Result<(), Error> {
    // SAFETY: as in `copy`.
    driver(unsafe { sys::cuMemsetD8Async(to, byte, 8 * elements, scope.stream()) })
}

fn filled(byte: u8) -> f64 {
    f64::from_ne_bytes([byte; 8])
}

/// `y = x`, on the device.
fn duplicate(len: usize) -> Kernel {
    kernel(len, move |e, x, y| {
        let source = x[0].device::<Memory>().unwrap();
        // SAFETY: both hold `len` numbers, and all of `y` is written.
        unsafe {
            submit(e, y, Vec::new(), |scope, to| {
                copy(scope, to, scope.read(source)?, len)
            })
        }
    })
}

/// An output without elements, which needs no work.
fn nothing(e: &mut Execution<'_>, y: &mut Target<'_>) -> Result<(), Error> {
    let token = e.submission_token(y)?;
    // SAFETY: there is no element.
    unsafe { y.finish_enqueued(token) }
}

/// Looks at the engine inside a call.
fn inspect<T: Send + 'static>(
    gpu: &mut Engine,
    look: impl Fn(&mut Execution<'_>) -> T + Send + Sync + 'static,
) -> T {
    let seen = Arc::new(Mutex::new(None));
    let out = Arc::clone(&seen);
    let op = kernel(0, move |e, _, y| {
        *out.lock().unwrap() = Some(look(e));
        nothing(e, y)
    });
    drop(apply(&op, gpu, NO_INPUTS).unwrap());
    let value = seen.lock().unwrap().take();
    value.unwrap()
}

fn stats(gpu: &mut Engine) -> DeviceStats {
    inspect(gpu, |e| e.cuda().unwrap().stats())
}

/// Stream and context of the engine; the context is also the current one.
fn stream(gpu: &mut Engine) -> (usize, usize) {
    inspect(gpu, |e| {
        // SAFETY: this only asks the driver, and enqueues nothing.
        unsafe {
            e.with_raw(Vec::new(), |scope| {
                let (mut current, mut of_stream) = (ptr::null_mut(), ptr::null_mut());
                driver(sys::cuCtxGetCurrent(&mut current))?;
                driver(sys::cuStreamGetCtx(scope.stream(), &mut of_stream))?;
                assert_eq!(current, of_stream, "the context of the stream is current");
                Ok((scope.stream() as usize, current as usize))
            })
        }
        .unwrap()
    })
}

fn values<T: Element>(x: &Tensor, gpu: &mut Engine) -> Vec<T> {
    let host = x.to_host(gpu).unwrap();
    assert!(host.layout().is_compact());
    let values = host.map().unwrap().host::<T>().unwrap().data().to_vec();
    values
}

fn numbers(len: usize) -> Vec<f64> {
    (0..len).map(|index| index as f64 + 0.25).collect()
}

/// Holds the stream until it is opened, or for ten seconds.
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    changed: Condvar,
    late: AtomicBool,
}

impl Gate {
    unsafe extern "C" fn wait(gate: *mut c_void) {
        // SAFETY: `close` passes a gate that its submission keeps.
        let gate = unsafe { &*gate.cast_const().cast::<Gate>() };
        let open = gate.open.lock().unwrap();
        let limit = Duration::from_secs(10);
        let (_open, result) = gate
            .changed
            .wait_timeout_while(open, limit, |open| !*open)
            .unwrap();
        gate.late.store(result.timed_out(), Ordering::Relaxed);
    }

    /// Holds all work that `gpu` gets from now on.
    fn close(gpu: &mut Engine) -> Closed {
        let gate = Arc::new(Gate::default());
        let held = Arc::clone(&gate);
        inspect(gpu, move |e| {
            let data = Arc::as_ptr(&held).cast_mut().cast();
            let keep = vec![Keepalive::new(Arc::clone(&held), 1)];
            // SAFETY: the callback uses only the gate, which is kept.
            unsafe {
                e.with_raw(keep, |scope| {
                    driver(sys::cuLaunchHostFunc(
                        scope.stream(),
                        Some(Self::wait),
                        data,
                    ))
                })
            }
            .unwrap();
        });
        Closed(gate)
    }
}

/// A closed gate; a failing test opens it too.
struct Closed(Arc<Gate>);

impl Closed {
    /// Fails if the work was not held until now.
    fn open(self) {
        assert!(!self.0.late.load(Ordering::Relaxed), "the gate gave up");
    }
}

impl Drop for Closed {
    fn drop(&mut self) {
        *self
            .0
            .open
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = true;
        self.0.changed.notify_all();
    }
}

#[test]
fn raw_access_needs_a_cuda_engine() {
    let mut cpu = tenferro_cpu::one_route::serial();
    let op = kernel(1, |e, _, _| {
        assert!(e.cuda().is_none());
        // SAFETY: nothing runs.
        unsafe { e.with_raw(Vec::new(), |_| unreachable!("there is no stream")) }
    });
    let refused = apply(&op, &mut cpu, NO_INPUTS);
    assert!(matches!(refused, Err(Error::Placement)));
}

#[test]
#[ignore = "requires CUDA"]
fn every_dtype_survives_a_round_trip_with_offsets_and_gaps() {
    fn check<T: Element + PartialEq + fmt::Debug>(gpu: &mut Engine, v: [T; 6]) {
        let x = Tensor::new([2, 3], &v).unwrap().into_dyn();
        let there = x.to_device(gpu).unwrap();
        assert!(matches!(there.map().err(), Some(TensorError::NotHost)));
        assert_eq!(values::<T>(&there, gpu), v);
        // A contiguous part of host memory, and one of device memory.
        let part = x.slice(1, 1..3, 1).unwrap().to_device(gpu).unwrap();
        assert_eq!(values::<T>(&part, gpu), v[2..]);
        let part = there.slice(1, 1..2, 1).unwrap();
        assert_eq!(values::<T>(&part, gpu), v[2..4]);
        // Gaps in host memory are packed before the upload.
        let row = x.slice(0, 1..2, 1).unwrap().to_device(gpu).unwrap();
        assert_eq!(values::<T>(&row, gpu), [v[1], v[3], v[5]]);
        let turned = x.permute(&[1, 0]).unwrap().to_device(gpu).unwrap();
        let expected = [v[0], v[2], v[4], v[1], v[3], v[5]];
        assert_eq!(values::<T>(&turned, gpu), expected);
        // Gaps in device memory need the combine kernel.
        let row = there.slice(0, 1..2, 1).unwrap();
        assert!(matches!(row.to_host(gpu), Err(Error::Unsupported)));
    }
    on_device(|gpu| {
        check(gpu, [1.5_f32, -2.0, 3.0, 4.0, 5.0, 6.0]);
        check(gpu, [1.5_f64, -2.0, 3.0, 4.0, 5.0, 6.0]);
        check(gpu, [1_i32, -2, i32::MAX, 4, 5, 6]);
        check(gpu, [1_i64, -2, i64::MAX, 4, 5, 6]);
        check(gpu, [true, false, true, true, false, false]);
        let re = [1.0, -2.0, 3.0, 4.0, 5.0, 6.0];
        check(gpu, re.map(|re| Complex32::new(re as f32, -re as f32)));
        check(gpu, re.map(|re| Complex64::new(re, -re)));
        let empty = Tensor::new([0], &[0.0_f64; 0]).unwrap().into_dyn();
        let there = empty.to_device(gpu).unwrap();
        assert!(values::<f64>(&there, gpu).is_empty());
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_transfer_larger_than_a_staging_chunk_is_complete() {
    on_device(|gpu| {
        let len = (20 << 20) / 8 + 3;
        let expected = numbers(len);
        let x = Tensor::new([len], &expected).unwrap().into_dyn();
        let there = x.to_device(gpu).unwrap();
        assert!(values::<f64>(&there, gpu) == expected);
        let tail = there.slice(0, 5..len, 1).unwrap();
        assert!(values::<f64>(&tail, gpu) == expected[5..]);
        assert!(stats(gpu).staging_bytes <= 72 << 20);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn queued_work_does_not_read_memory_that_the_caller_changes_or_reuses() {
    on_device(|gpu| {
        let len = 1 << 16;
        let gate = Gate::close(gpu);
        let mut host = Tensor::new([len], &numbers(len)).unwrap();
        let x = host.to_device(gpu).unwrap().into_dyn();
        let mut guard = host.map_mut().unwrap();
        guard.host().unwrap().data_mut().fill(-1.0);
        guard.commit();

        // Another owner goes on another thread while the submission is open.
        let other = Mutex::new(Some(x.view().to_tensor()));
        let op = kernel(len, move |e, x, y| {
            let source = x[0].device::<Memory>().unwrap();
            let other = other.lock().unwrap().take();
            // SAFETY: both hold `len` numbers, and all of `y` is written.
            unsafe {
                submit(e, y, Vec::new(), |scope, to| {
                    let from = scope.read(source)?;
                    thread::scope(|threads| {
                        threads.spawn(move || drop(other)).join().unwrap();
                    });
                    copy(scope, to, from, len)
                })
            }
        });
        let y = apply(&op, gpu, [&x]).unwrap();
        // The last owner goes while the copy is queued, and the memory may be
        // used again by work that comes later on the stream.
        thread::spawn(move || drop(x)).join().unwrap();
        let noise: Vec<Tensor> = (0..4)
            .map(|_| {
                let noise = Tensor::new([len], &vec![-2.0; len]).unwrap().into_dyn();
                noise.to_device(gpu).unwrap()
            })
            .collect();
        gate.open();
        assert!(values::<f64>(&y, gpu) == numbers(len));
        assert!(values::<f64>(&noise[3], gpu) == vec![-2.0; len]);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn work_before_inside_and_after_a_raw_scope_runs_in_order() {
    on_device(|gpu| {
        let len = 1 << 16;
        let place = stream(gpu);
        let gate = Gate::close(gpu);
        let x = Tensor::new([len], &numbers(len)).unwrap().into_dyn();
        let x = x.to_device(gpu).unwrap();
        // The second write inside the scope covers half of the first one.
        let op = kernel(len, move |e, x, y| {
            let source = x[0].device::<Memory>().unwrap();
            // SAFETY: both hold `len` numbers, and all of `y` is written.
            unsafe {
                submit(e, y, Vec::new(), |scope, to| {
                    fill(scope, to, 7, len)?;
                    copy(scope, to, scope.read(source)?, len / 2)
                })
            }
        });
        let y = apply(&op, gpu, [&x]).unwrap();
        let z = apply(&duplicate(len), gpu, [&y]).unwrap();
        assert_eq!(stream(gpu), place);
        gate.open();
        let mut expected = numbers(len);
        expected[len / 2..].fill(filled(7));
        assert!(values::<f64>(&z, gpu) == expected);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_panic_inside_a_raw_scope_breaks_the_engine_until_it_recovers_in_place() {
    on_device(|gpu| {
        let x = Tensor::new([3], &[1.0, 2.0, 3.0]).unwrap().into_dyn();
        let there = x.to_device(gpu).unwrap();
        let (place, domain) = (stream(gpu), gpu.target().domain());
        let op = kernel(4, |e, _, y| {
            // SAFETY: the fill stays inside `y`.
            unsafe {
                submit(e, y, Vec::new(), |scope, to| {
                    fill(scope, to, 1, 4)?;
                    panic!("bug in the kernel")
                })
            }
        });
        let broken = |error: Error| match error {
            Error::EngineBroken(cause) => assert_eq!(cause, "bug in the kernel"),
            other => panic!("unexpected {other:?}"),
        };
        broken(apply(&op, gpu, NO_INPUTS).unwrap_err());
        broken(there.to_host(gpu).unwrap_err());
        gpu.recover().unwrap();
        assert_eq!((stream(gpu), gpu.target().domain()), (place, domain));
        assert_eq!(values::<f64>(&there, gpu), [1.0, 2.0, 3.0]);
        let copied = apply(&duplicate(3), gpu, [&there]).unwrap();
        assert_eq!(values::<f64>(&copied, gpu), [1.0, 2.0, 3.0]);
        assert_eq!(stats(gpu).quarantined_allocations, 0);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn an_error_after_the_first_enqueue_waits_once_and_leaves_the_engine_usable() {
    on_device(|gpu| {
        let before = stats(gpu);
        let op = kernel(4, |e, _, y| {
            // SAFETY: the fill stays inside `y`.
            unsafe {
                submit(e, y, Vec::new(), |scope, to| {
                    fill(scope, to, 1, 4)?;
                    Err(Error::Device("the second call failed".into()))
                })
            }
        });
        let failed = apply(&op, gpu, NO_INPUTS).unwrap_err();
        assert!(matches!(failed, Error::Device(text) if text == "the second call failed"));
        let after = stats(gpu);
        assert_eq!(after.barriers, before.barriers + 1);
        assert_eq!(after.live_bytes, before.live_bytes);
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
    });
}

/// Records its drop, and that it may take the lock of the runtime there.
struct Kept {
    drops: Arc<AtomicUsize>,
    _memory: Tensor,
}

impl Drop for Kept {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

/// Two numbers made by a submission that keeps `keep`; `ran` tells whether it
/// got as far as enqueueing.
fn keeping(keep: Keepalive, ran: &Arc<AtomicBool>) -> Kernel {
    let (keep, ran) = (Mutex::new(Some(keep)), Arc::clone(ran));
    kernel(2, move |e, _, y| {
        let keep = keep.lock().unwrap().take().into_iter().collect();
        // SAFETY: the fill covers `y` and needs no host memory.
        unsafe {
            submit(e, y, keep, |scope, to| {
                ran.store(true, Ordering::Relaxed);
                fill(scope, to, 3, 2)
            })
        }
    })
}

#[test]
#[ignore = "requires CUDA, and no other process on the device"]
fn a_shutdown_with_queued_work_destroys_what_it_kept_and_returns_its_memory() {
    on_device(|watcher| {
        const MIB: usize = 1 << 20;
        let mut gpu = open();
        let len = 64 * MIB / 8;
        let x = Tensor::new([len], &vec![1.0; len]).unwrap().into_dyn();
        let (drops, ran) = (Arc::new(AtomicUsize::new(0)), Arc::default());
        // The runtime of the engine keeps memory of the same engine.
        let kept = Kept {
            drops: Arc::clone(&drops),
            _memory: x.to_device(&mut gpu).unwrap(),
        };
        let gate = Gate::close(&mut gpu);
        let y = apply(&keeping(Keepalive::new(kept, 8), &ran), &mut gpu, NO_INPUTS);
        drop(y.unwrap());
        let with = free_device_bytes(watcher);
        // The shutdown waits for the stream, so another thread opens the gate.
        let seen = Arc::clone(&drops);
        let opener = thread::spawn(move || {
            thread::sleep(Duration::from_millis(300));
            let early = seen.load(Ordering::Relaxed);
            gate.open();
            early
        });
        drop(gpu);
        assert_eq!(opener.join().unwrap(), 0, "destroyed while work was queued");
        assert_eq!(drops.load(Ordering::Relaxed), 1);
        let without = free_device_bytes(watcher);
        println!("free: {with} bytes before the shutdown, {without} bytes after");
        assert!(without >= with + 60 * MIB);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_submission_keeps_its_resources_until_it_is_complete_or_is_refused_whole() {
    on_device(|gpu| {
        let drops = Arc::new(AtomicUsize::new(0));
        let small = Tensor::new([1], &[1.0]).unwrap().into_dyn();
        let run = |gpu: &mut Engine, bytes: usize| {
            let kept = Kept {
                drops: Arc::clone(&drops),
                _memory: small.to_device(gpu).unwrap(),
            };
            let ran = Arc::default();
            let op = keeping(Keepalive::new(kept, bytes), &ran);
            (apply(&op, gpu, NO_INPUTS), ran.load(Ordering::Relaxed))
        };
        let idle = stats(gpu);
        let gate = Gate::close(gpu);
        let (y, ran) = run(gpu, 1000);
        assert!(ran);
        let pending = stats(gpu);
        assert!(pending.pending_bytes >= 1000 && pending.pending_records >= 2);
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        gate.open();
        assert_eq!(values::<f64>(&y.unwrap(), gpu), [filled(3); 2]);
        assert_eq!(drops.load(Ordering::Relaxed), 1);

        // More than the runtime ever admits: nothing is enqueued.
        let (refused, ran) = run(gpu, usize::MAX / 2);
        assert!(matches!(refused, Err(Error::Device(_))), "{refused:?}");
        assert!(!ran);
        assert_eq!(values::<f64>(&small.to_device(gpu).unwrap(), gpu), [1.0]);
        assert_eq!(drops.load(Ordering::Relaxed), 2);
        let after = stats(gpu);
        assert_eq!(after.live_allocations, idle.live_allocations);
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn memory_of_another_engine_is_refused_inside_a_raw_scope() {
    on_device(|gpu| {
        let mut other = open();
        assert_ne!(stream(&mut other).0, stream(gpu).0);
        let x = Tensor::new([1], &[1.0]).unwrap().into_dyn();
        let foreign = Mutex::new(x.to_device(&mut other).unwrap());
        let op = kernel(1, move |e, _, y| {
            let foreign = foreign.lock().unwrap();
            let memory = foreign.device::<Memory>().unwrap();
            assert_eq!(memory.alignment() % 256, 0);
            // SAFETY: the address is refused, so nothing is enqueued.
            unsafe {
                submit(e, y, Vec::new(), |scope, _| {
                    scope.read(memory)?;
                    unreachable!("the address must be refused")
                })
            }
        });
        assert!(matches!(apply(&op, gpu, NO_INPUTS), Err(Error::Domain)));
    });
}

fn free_device_bytes(gpu: &mut Engine) -> usize {
    inspect(gpu, |e| {
        // SAFETY: this only asks the driver, and enqueues nothing.
        unsafe {
            e.with_raw(Vec::new(), |_| {
                let (mut free, mut total) = (0, 0);
                driver(sys::cuMemGetInfo_v2(&mut free, &mut total))?;
                Ok(free)
            })
        }
        .unwrap()
    })
}

#[test]
#[ignore = "requires CUDA, and no other process on the device"]
fn tensors_outlive_their_engine_and_then_return_their_memory() {
    on_device(|watcher| {
        const MIB: usize = 1 << 20;
        let mut gpu = open();
        let len = 256 * MIB / 8;
        let x = Tensor::new([len], &vec![1.0; len]).unwrap().into_dyn();
        let there = x.to_device(&mut gpu).unwrap();
        let y = apply(&duplicate(len), &mut gpu, [&there]).unwrap();
        drop(gpu);
        let with = free_device_bytes(watcher);
        thread::spawn(move || drop((there, y))).join().unwrap();
        let without = free_device_bytes(watcher);
        println!("free: {with} bytes with both tensors, {without} bytes without");
        assert!(without >= with + 500 * MIB);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn all_counters_return_to_the_warmed_baseline() {
    on_device(|gpu| {
        let len = 1 << 12;
        let round = |gpu: &mut Engine| {
            let x = Tensor::new([len], &numbers(len)).unwrap().into_dyn();
            let mut y = x.to_device(gpu).unwrap();
            for _ in 0..50 {
                y = apply(&duplicate(len), gpu, [&y]).unwrap();
            }
            assert!(values::<f64>(&y, gpu) == numbers(len));
        };
        round(gpu);
        let warm = stats(gpu);
        (0..20).for_each(|_| round(gpu));
        let after = stats(gpu);
        println!("{after:?}");
        assert_eq!((after.live_allocations, after.live_bytes), (0, 0));
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
        assert_eq!(
            (after.quarantined_allocations, after.quarantined_bytes),
            (0, 0)
        );
        assert_eq!(after.staging_bytes, warm.staging_bytes);
        assert_eq!(after.reserved_bytes, warm.reserved_bytes);
        assert_eq!(after.barriers, warm.barriers + 20);
    });
}
