//! Transfers between CUDA engines on one GPU, and imports of the memory of
//! another library, on a real device (S1, S4, T7).
//!
//! Run each allocator once:
//!
//! ```text
//! TENFERRO_CUDA_ALLOCATOR=<vmm|pool> cargo test --locked -j4 -p tenferro-gpu --features cuda \
//!   --test one_route_transfer -- --ignored --nocapture --test-threads=1
//! ```
//!
//! A test fails without a device; it never skips itself.

#![cfg(feature = "cuda")]

mod one_route_device;

use std::{
    fmt,
    ptr::{self, NonNull},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use num_complex::{Complex32, Complex64};
use one_route_device::*;
use tenferro_core::{
    engine::{Engine, EngineTarget},
    layout::Layout,
    op::{
        apply, run_into, Alias, AliasKind, Call, Combine, Error, Meta, Metas, Op, Operand, Shapes,
        Support, NO_INPUTS,
    },
    storage::{AllocationId, DeviceMemory},
    target::TargetMeta,
    tensor::{DType, Element, Tensor, TensorError},
};
use tenferro_gpu::cuda::{
    cudarc::driver::sys,
    one_route::{Context, CudaExt, DeviceStats, ForeignOwner, Memory, ReadyOn},
};

fn send(values: &[f64], gpu: &mut Engine) -> Tensor {
    let x = Tensor::new([values.len()], values).unwrap().into_dyn();
    x.to_device(gpu).unwrap()
}

fn allocation(x: &Tensor) -> AllocationId {
    x.device::<Memory>().unwrap().allocation()
}

/// What waits, submissions and copies change.
fn activity(stats: &DeviceStats) -> [u64; 7] {
    [
        stats.barriers,
        stats.host_waits,
        stats.pressure_polls,
        stats.direct_copies,
        stats.staged_copies,
        stats.launches,
        stats.pending_records as u64,
    ]
}

#[test]
#[ignore = "requires CUDA"]
fn an_operand_of_another_engine_is_refused_before_any_work() {
    on_device(|one| {
        let mut two = open();
        let x = send(&[1.0, 2.0], one);
        let mut own = [send(&[3.0, 4.0], &mut two)];
        assert_eq!(values::<f64>(&own[0], &mut two), [3.0, 4.0]);
        let before = activity(&stats(&mut two));

        let ran = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&ran);
        let op = kernel(2, move |_, _, _| {
            seen.store(true, Ordering::Relaxed);
            Err(Error::Unsupported)
        });
        let domain = |error: Error| assert!(matches!(error, Error::Domain), "{error}");
        domain(apply(&op, &mut two, [&x]).unwrap_err());
        domain(apply(&Combine, &mut two, [&x]).unwrap_err());
        domain(run_into(&Combine, &mut two, [&x], &mut own).unwrap_err());
        domain(x.to_device(&mut two).unwrap_err());
        domain(x.to_host(&mut two).unwrap_err());
        // An explicit transfer needs the engine that the tensor belongs to.
        let mut three = open();
        domain(x.to_engine(&mut two, &mut three).unwrap_err());
        domain(x.to_engine(&mut two, one).unwrap_err());

        assert!(!ran.load(Ordering::Relaxed));
        assert_eq!(activity(&stats(&mut two)), before);
        assert_eq!(values::<f64>(&own[0], &mut two), [3.0, 4.0]);
        assert_eq!(values::<f64>(&x, one), [1.0, 2.0]);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_transfer_goes_directly_and_does_not_wait_for_either_engine() {
    on_device(|one| {
        let mut two = open();
        let len = 1 << 16;
        let x = send(&numbers(len), one);
        let warm = [stats(one), stats(&mut two)];
        // A wait for the source would last until the gate gives up.
        let gate = Gate::close(one);
        let y = apply(&duplicate(len), one, [&x]).unwrap();
        let there = y.to_engine(one, &mut two).unwrap();
        drop((x, y));
        let z = apply(&duplicate(len), &mut two, [&there]).unwrap();
        drop(there);

        for (before, after) in warm.iter().zip([stats(one), stats(&mut two)]) {
            assert_eq!(after.barriers, before.barriers);
            assert_eq!(after.host_waits, before.host_waits);
            assert_eq!(after.pressure_polls, before.pressure_polls);
            assert_eq!(after.launches, before.launches, "nothing was packed");
        }
        let copies = stats(&mut two);
        assert_eq!((copies.direct_copies, copies.staged_copies), (1, 0));
        gate.open();
        assert!(values::<f64>(&z, &mut two) == numbers(len));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_dropped_source_is_not_reused_before_the_copy_has_read_it() {
    on_device(|one| {
        let mut two = open();
        let len = 1 << 16;
        let x = send(&numbers(len), one);
        // Only the destination is held. The source has to wait for the copy
        // before it overwrites the same memory.
        let gate = Gate::close(&mut two);
        let there = x.to_engine(one, &mut two).unwrap();
        drop(x);
        let noise: Vec<Tensor> = (0..8).map(|_| send(&vec![-1.0; len], one)).collect();
        gate.open();
        assert!(values::<f64>(&there, &mut two) == numbers(len));
        assert!(values::<f64>(&noise[7], one) == vec![-1.0; len]);
        // Everything is returned once the tensors are gone.
        drop((there, noise));
        for gpu in [one, &mut two] {
            gpu_is_idle(gpu);
        }
    });
}

/// Imports, the allocations that they reach into, and the bytes of those.
fn imports(stats: &DeviceStats) -> (usize, usize, usize) {
    (
        stats.live_imports,
        stats.imported_allocations,
        stats.imported_bytes,
    )
}

/// Waits for `gpu`, and checks that it holds nothing any more.
fn gpu_is_idle(gpu: &mut Engine) {
    inspect(gpu, |e| e.wait().unwrap());
    let stats = stats(gpu);
    assert_eq!((stats.live_allocations, stats.live_bytes), (0, 0));
    assert_eq!(imports(&stats), (0, 0, 0));
    assert_eq!((stats.pending_bytes, stats.pending_records), (0, 0));
    assert_eq!(stats.quarantined_allocations, 0);
}

#[test]
#[ignore = "requires CUDA"]
fn exactly_the_elements_of_a_view_arrive_for_every_dtype() {
    fn check<T: Element + PartialEq + fmt::Debug>(gpus: [&mut Engine; 2], v: [T; 6]) {
        let [one, two] = gpus;
        let x = Tensor::new([2, 3], &v).unwrap().into_dyn();
        let there = x.to_device(one).unwrap();
        let mut cross = |x: &Tensor, launches: u64, packed: u64| {
            let before = (stats(one).launches, one.usage().packed);
            let y = x.to_engine(one, two).unwrap();
            assert_eq!(stats(one).launches, before.0 + launches);
            assert_eq!(one.usage().packed, before.1 + packed);
            assert_eq!(y.layout(), &Layout::compact(x.layout().dims()).unwrap());
            // The memory holds these elements and nothing else.
            let bytes = y.device::<Memory>().unwrap().byte_len();
            assert_eq!(bytes, y.layout().span().len() * size_of::<T>());
            values::<T>(&y, two)
        };
        assert_eq!(cross(&there, 0, 0), v);
        // A contiguous part is copied out of its allocation first.
        assert_eq!(cross(&there.slice(1, 1..3, 1).unwrap(), 1, 0), v[2..]);
        let row = there.slice(0, 1..2, 1).unwrap();
        assert_eq!(cross(&row, 1, 3), [v[1], v[3], v[5]]);
        let turned = there.permute(&[1, 0]).unwrap();
        let expected = [v[0], v[2], v[4], v[1], v[3], v[5]];
        assert_eq!(cross(&turned, 1, 6), expected);
        let reversed = there.slice(1, 0..3, -1).unwrap();
        let expected = [v[4], v[5], v[2], v[3], v[0], v[1]];
        assert_eq!(cross(&reversed, 1, 6), expected);
        let none = there.slice(1, 1..1, 1).unwrap();
        assert!(cross(&none, 0, 0).is_empty());
    }
    on_device(|one| {
        let two = &mut open();
        check([one, two], [1.5_f32, -2.0, 3.0, 4.0, 5.0, 6.0]);
        check([one, two], [1.5_f64, -2.0, 3.0, 4.0, 5.0, 6.0]);
        check([one, two], [1_i32, -2, i32::MAX, 4, 5, 6]);
        check([one, two], [1_i64, -2, i64::MAX, 4, 5, 6]);
        check([one, two], [true, false, true, true, false, false]);
        let re = [1.0, -2.0, 3.0, 4.0, 5.0, 6.0];
        check(
            [one, two],
            re.map(|re| Complex32::new(re as f32, -re as f32)),
        );
        check([one, two], re.map(|re| Complex64::new(re, -re)));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_chain_over_three_engines_and_back_is_ordered_by_the_devices() {
    on_device(|one| {
        let (mut two, mut three) = (open(), open());
        let len = 1 << 16;
        let first = send(&numbers(len), one);
        let gate = Gate::close(one);
        // Each engine does work of its own between the transfers.
        let mut x = apply(&duplicate(len), one, [&first]).unwrap();
        drop(first);
        x = x.to_engine(one, &mut two).unwrap();
        x = apply(&duplicate(len), &mut two, [&x]).unwrap();
        x = x.to_engine(&mut two, &mut three).unwrap();
        x = apply(&duplicate(len), &mut three, [&x]).unwrap();
        x = x.to_engine(&mut three, one).unwrap();
        let noise = [
            send(&vec![-1.0; len], one),
            send(&vec![-1.0; len], &mut two),
            send(&vec![-1.0; len], &mut three),
        ];
        for gpu in [&mut *one, &mut two, &mut three] {
            let stats = stats(gpu);
            assert_eq!((stats.direct_copies, stats.staged_copies), (1, 0));
            assert_eq!((stats.host_waits, stats.pressure_polls), (0, 0));
        }
        gate.open();
        assert!(values::<f64>(&x, one) == numbers(len));
        drop((x, noise));
        for gpu in [one, &mut two, &mut three] {
            gpu_is_idle(gpu);
        }
    });
}

/// Another library: it has its own stream and its own memory, whose first half
/// it fills with ones and the second one with twos, byte by byte.
struct Producer {
    context: Context,
    stream: usize,
    base: u64,
}

const LEN: usize = 8;

impl Producer {
    fn new(gpu: &mut Engine) -> Self {
        let context = inspect(gpu, |e| e.cuda().unwrap().context().unwrap());
        let (mut stream, mut base) = (ptr::null_mut(), 0);
        let made = context.enter(|| {
            // SAFETY: the driver writes one handle and one address.
            unsafe {
                driver(sys::cuStreamCreate(&mut stream, 0))?;
                driver(sys::cuMemAlloc_v2(&mut base, 8 * LEN))
            }
        });
        made.unwrap().unwrap();
        Self {
            context,
            stream: stream as usize,
            base,
        }
    }

    fn stream(&self) -> sys::CUstream {
        self.stream as sys::CUstream
    }

    /// Enqueues the writes behind a gate.
    fn write(&self) -> Closed {
        let enqueue = || {
            // SAFETY: the stream is alive, and both writes stay inside the
            // allocation.
            unsafe {
                let gate = Gate::close_stream(self.stream());
                let half = 8 * LEN / 2;
                driver(sys::cuMemsetD8Async(self.base, 1, half, self.stream()))?;
                let second = self.base + half as u64;
                driver(sys::cuMemsetD8Async(second, 2, half, self.stream()))?;
                Ok::<_, Error>(gate)
            }
        };
        self.context.enter(enqueue).unwrap().unwrap()
    }

    /// The numbers `first..` that the writes leave.
    fn numbers(first: usize, len: usize) -> Vec<f64> {
        let number = |index| filled(if index < LEN / 2 { 1 } else { 2 });
        (first..first + len).map(number).collect()
    }

    /// Imports `len` numbers from the one at `first` on.
    fn lend(&self, gpu: &mut Engine, first: usize, len: usize, ready: ReadyOn) -> Lent {
        let released = Arc::new(AtomicUsize::new(0));
        let owner = Owner(Arc::clone(&released));
        let address = self.base + 8 * first as u64;
        let memory = import(gpu, address, 8 * len, ready, owner);
        let memory = memory.map_err(|(error, _)| error).unwrap();
        assert_eq!(memory.byte_offset(), 8 * first);
        assert!(!memory.is_writable());
        let layout = Layout::compact(&[len]).unwrap();
        // SAFETY: `ready` covers the writes of all numbers.
        let tensor = unsafe { Tensor::from_device(layout, DType::F64, Box::new(memory)) };
        Lent {
            tensor: tensor.map_err(|(error, _)| error).unwrap(),
            address,
            released,
        }
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        // SAFETY: the producer owns both. The tests end every import before.
        let freed = self.context.enter(|| unsafe {
            driver(sys::cuStreamSynchronize(self.stream()))
                .and(driver(sys::cuMemFree_v2(self.base)))
                .and(driver(sys::cuStreamDestroy_v2(self.stream())))
        });
        if !std::thread::panicking() {
            freed.unwrap().unwrap();
        }
    }
}

struct Owner(Arc<AtomicUsize>);

impl ForeignOwner for Owner {
    fn release(self: Box<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

struct Lent {
    tensor: Tensor,
    address: u64,
    released: Arc<AtomicUsize>,
}

fn import(
    gpu: &mut Engine,
    address: u64,
    bytes: usize,
    ready: ReadyOn,
    owner: Owner,
) -> Result<Memory, (Error, Owner)> {
    let owner = Mutex::new(Some(owner));
    inspect(gpu, move |e| {
        let owner = owner.lock().unwrap().take().unwrap();
        // SAFETY: the callers pass memory of a producer, which writes it only
        // before `ready`, or something that is refused.
        unsafe { e.import(address, bytes, ready, owner) }
    })
}

/// Copies its operand, or leaves it where it is if it may take it over.
#[derive(Debug)]
struct Keep;

impl Op for Keep {
    fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push_like(&x[0]);
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn aliases(&self) -> &[Alias] {
        &[Alias {
            input: 0,
            output: 0,
            kind: AliasKind::SameLayout,
        }]
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, x, y) = call.open(self)?;
        let len = y[0].layout().span().len();
        match &x[0] {
            Operand::InTarget { .. } => nothing(&mut e, &mut y[0]),
            Operand::Read { view, .. } => {
                let source = view.device::<Memory>().ok_or(Error::Placement)?;
                // SAFETY: both hold `len` numbers, and all of `y` is written.
                unsafe {
                    submit(&mut e, &mut y[0], Vec::new(), |scope, to| {
                        copy(scope, to, scope.read(source)?, len)
                    })
                }
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn overlapping_imports_share_one_read_only_allocation_until_their_last_use() {
    on_device(|gpu| {
        let producer = Producer::new(gpu);
        let before = stats(gpu);
        let gate = producer.write();
        // One of them waits for the stream of the producer, the other one for
        // an event on it.
        // SAFETY: the stream is alive and has all writes.
        let ready = unsafe { ReadyOn::from_raw_stream(producer.stream as u64) };
        let a = producer.lend(gpu, 0, 6, ready);
        // The driver reports the size of the allocation.
        let size = stats(gpu).imported_bytes;
        assert!(size >= 8 * LEN);
        assert_eq!(imports(&stats(gpu)), (1, 1, size));
        let mut event = ptr::null_mut();
        // SAFETY: the driver writes one handle; the stream is alive.
        let recorded = producer.context.enter(|| unsafe {
            driver(sys::cuEventCreate(&mut event, 0))?;
            driver(sys::cuEventRecord(event, producer.stream()))
        });
        recorded.unwrap().unwrap();
        // SAFETY: the event follows all writes.
        let ready = unsafe { ReadyOn::from_raw_event(event as u64) };
        let b = producer.lend(gpu, 2, 6, ready);
        // SAFETY: the driver destroys the event once it has occurred.
        let destroyed = producer
            .context
            .enter(|| driver(unsafe { sys::cuEventDestroy_v2(event) }));
        destroyed.unwrap().unwrap();

        // S1: one identity and no copy.
        assert_eq!(allocation(&a.tensor), allocation(&b.tensor));
        let after = stats(gpu);
        assert_eq!(after.live_allocations, before.live_allocations);
        assert_eq!(imports(&after), (2, 1, size), "one allocation counts once");
        let expected = a.address;
        let op = kernel(6, move |e, x, y| {
            let source = x[0].device::<Memory>().unwrap();
            // SAFETY: both hold 6 numbers, and all of `y` is written.
            unsafe {
                submit(e, y, Vec::new(), |scope, to| {
                    let from = scope.read(source)?;
                    assert_eq!(from, expected, "the kernel reads the import itself");
                    assert!(scope.write(source).is_err());
                    copy(scope, to, from, 6)
                })
            }
        });
        let from_a = apply(&op, gpu, [&a.tensor]).unwrap();

        // No write and no donation.
        let mut target = [a.tensor];
        let refused = run_into(&Combine, gpu, [&from_a], &mut target).unwrap_err();
        let read_only = matches!(refused, Error::Tensor(TensorError::ReadOnly));
        assert!(read_only, "{refused}");
        let [a_tensor] = target;
        assert!(matches!(a_tensor.map().err(), Some(TensorError::NotHost)));
        let from_b = apply(&Keep, gpu, [b.tensor]).unwrap();
        assert_ne!(allocation(&from_b), allocation(&a_tensor));
        // The control: memory of the engine is taken over.
        let own = allocation(&from_b);
        let from_b = apply(&Keep, gpu, [from_b]).unwrap();
        assert_eq!(allocation(&from_b), own);

        // `b` is gone, but its read is queued. `a` keeps the identity alive.
        let id = allocation(&a_tensor);
        let c = producer.lend(gpu, 1, 2, ReadyOn::synchronized());
        assert_eq!(allocation(&c.tensor), id);
        assert_eq!(imports(&stats(gpu)), (2, 1, size));
        drop((a_tensor, c.tensor));
        let counts = [&a.released, &b.released, &c.released];
        let released = || counts.map(|count| count.load(Ordering::Relaxed));
        assert_eq!(released(), [0; 3], "work that uses them is queued");
        assert_eq!(stats(gpu).host_waits, before.host_waits);
        gate.open();
        assert_eq!(values::<f64>(&from_a, gpu), Producer::numbers(0, 6));
        assert_eq!(values::<f64>(&from_b, gpu), Producer::numbers(2, 6));
        assert_eq!(released(), [1; 3]);

        // The same address, but another allocation as far as anyone can tell.
        let again = producer.lend(gpu, 0, LEN, ReadyOn::synchronized());
        assert_ne!(allocation(&again.tensor), id);
        // Alone it is refused as a destination because it is read-only.
        let x = send(&[0.0; LEN], gpu);
        let mut target = [again.tensor];
        let refused = run_into(&Combine, gpu, [&x], &mut target).unwrap_err();
        let read_only = matches!(refused, Error::Tensor(TensorError::ReadOnly));
        assert!(read_only, "{refused}");
        let kept = apply(&Keep, gpu, target).unwrap();
        assert_eq!(values::<f64>(&kept, gpu), Producer::numbers(0, LEN));
        assert_eq!(again.released.load(Ordering::Relaxed), 1);
        drop((from_a, from_b, x, kept));
        gpu_is_idle(gpu);
        assert_eq!(released(), [1; 3], "never twice");
    });
}

#[test]
#[ignore = "requires CUDA"]
fn an_import_crosses_to_another_engine_and_may_outlive_its_own() {
    on_device(|gpu| {
        let producer = Producer::new(gpu);
        // The first use of a kernel may wait for all work of the context (E6),
        // so it comes before the gate. The slice below has the same shape.
        let mut two = cold("open an engine", open);
        let own = send(&numbers(LEN), gpu).slice(0, 2..6, 1).unwrap();
        drop(cold("first update", || {
            own.to_engine(gpu, &mut two).unwrap()
        }));
        let gate = producer.write();
        // SAFETY: the stream is alive and has all writes.
        let ready = unsafe { ReadyOn::from_raw_stream(producer.stream as u64) };
        let x = producer.lend(gpu, 0, LEN, ready);
        let slice = x.tensor.slice(0, 2..6, 1).unwrap();
        let whole = x.tensor.to_engine(gpu, &mut two).unwrap();
        let part = slice.to_engine(gpu, &mut two).unwrap();
        // Both own the import.
        drop((x.tensor, slice));
        assert_eq!(x.released.load(Ordering::Relaxed), 0);
        gate.open();
        assert_eq!(values::<f64>(&whole, &mut two), Producer::numbers(0, LEN));
        assert_eq!(values::<f64>(&part, &mut two), Producer::numbers(2, 4));
        inspect(gpu, |e| e.wait().unwrap());
        assert_eq!(x.released.load(Ordering::Relaxed), 1);

        // An engine that is dropped before the import it accepted.
        let y = producer.lend(&mut two, 0, LEN, ReadyOn::synchronized());
        drop((whole, part));
        drop(two);
        assert_eq!(y.released.load(Ordering::Relaxed), 0);
        drop(y.tensor);
        assert_eq!(y.released.load(Ordering::Relaxed), 1);
    });
}

/// Runs `step` while no stream is held, and logs its time. The first use of a
/// kernel may compile and load a module and wait for queued work (E6).
fn cold<R>(name: &str, step: impl FnOnce() -> R) -> R {
    let start = Instant::now();
    let result = step();
    println!("{name}: {:?}, cold, no stream held", start.elapsed());
    result
}

/// Runs `step` while `gate` holds the stream of a producer, and tells whether
/// it lasted until the gate gave up.
fn waited<R>(name: &str, gate: Closed, step: impl FnOnce() -> R) -> (R, bool) {
    let start = Instant::now();
    let result = step();
    let time = start.elapsed();
    drop(gate);
    let waited = time > Duration::from_secs(5);
    println!("{name}: {time:?}, waited for the held stream: {waited}");
    (result, waited)
}

/// The driver may block in any call. Imports, transfers and updates with a
/// loaded kernel must not wait for work that is queued on a stream of somebody
/// else (E6). The cold steps come before the gates; only their times are logged.
#[test]
#[ignore = "requires CUDA"]
fn warm_calls_do_not_wait_for_a_stream_that_is_held() {
    on_device(|gpu| {
        let held = Producer::new(gpu);
        let x = send(&numbers(LEN), gpu);
        let part = x.slice(0, 2..6, 1).unwrap();

        let mut two = cold("open an engine", open);
        // The first update of an engine compiles and loads a module.
        let first = cold("first update", || part.to_engine(gpu, &mut two).unwrap());

        // The only step that depends on the held stream.
        let producer = Producer::new(gpu);
        let (there, import) = waited("import and transfer", producer.write(), || {
            // SAFETY: the stream is alive and has all writes.
            let ready = unsafe { ReadyOn::from_raw_stream(producer.stream as u64) };
            let lent = producer.lend(gpu, 0, LEN, ready);
            lent.tensor.to_engine(gpu, &mut two).unwrap()
        });
        let (again, update) = waited("the same update again", held.write(), || {
            part.to_engine(gpu, &mut two).unwrap()
        });

        assert_eq!(values::<f64>(&there, &mut two), Producer::numbers(0, LEN));
        for y in [first, again] {
            assert_eq!(values::<f64>(&y, &mut two), numbers(LEN)[2..6]);
        }
        // Ends the import before its producer goes.
        inspect(gpu, |e| e.wait().unwrap());
        assert!(!import, "an import or a transfer waited");
        assert!(!update, "a warm update waited");
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_refused_import_returns_its_owner_and_leaves_nothing_behind() {
    on_device(|gpu| {
        let producer = Producer::new(gpu);
        drop(producer.write());
        let host = [0.0_f64; LEN];
        let refused = [
            ("null", 0, 8),
            ("host memory", host.as_ptr() as u64, 8),
            ("beyond the allocation", producer.base, 1 << 40),
        ];
        for (name, address, bytes) in refused {
            let released = Arc::new(AtomicUsize::new(0));
            let owner = Owner(Arc::clone(&released));
            let result = import(gpu, address, bytes, ReadyOn::synchronized(), owner);
            let (error, owner) = result.err().unwrap();
            assert!(matches!(error, Error::Device(_)), "{name}: {error}");
            assert!(Arc::ptr_eq(&owner.0, &released), "{name}");
            assert_eq!(released.load(Ordering::Relaxed), 0, "{name}");
        }
        gpu_is_idle(gpu);

        // The import is accepted, but not as a tensor of such numbers.
        let released = Arc::new(AtomicUsize::new(0));
        let (address, owner) = (producer.base + 4, Owner(Arc::clone(&released)));
        let memory = import(gpu, address, 8, ReadyOn::synchronized(), owner);
        let memory = Box::new(memory.map_err(|(error, _)| error).unwrap());
        assert_eq!(memory.alignment(), 4);
        let layout = Layout::compact(&[1]).unwrap();
        // SAFETY: the tensor is refused.
        let refused = unsafe { Tensor::from_device(layout, DType::F64, memory) };
        let (error, memory) = refused.unwrap_err();
        assert!(matches!(error, TensorError::Alignment));
        assert_eq!(released.load(Ordering::Relaxed), 0);
        drop(memory);
        gpu_is_idle(gpu);
        assert_eq!(released.load(Ordering::Relaxed), 1);
    });
}

#[test]
fn an_import_needs_a_cuda_engine() {
    let mut cpu = tenferro_cpu::one_route::serial();
    let released = Arc::new(AtomicUsize::new(0));
    let address = NonNull::<f64>::dangling().as_ptr() as u64;
    let owner = Owner(Arc::clone(&released));
    let slot = Arc::new(Mutex::new((Some(owner), None)));
    let shared = Arc::clone(&slot);
    let op = kernel(1, move |e, _, _| {
        let mut slot = shared.lock().unwrap();
        let owner = slot.0.take().unwrap();
        // SAFETY: the import is refused without a look at the address.
        slot.1 = Some(unsafe { e.import(address, 8, ReadyOn::synchronized(), owner) });
        Err(Error::Unsupported)
    });
    assert!(apply(&op, &mut cpu, NO_INPUTS).is_err());
    let refused = slot.lock().unwrap().1.take().unwrap();
    let (error, owner) = refused.err().unwrap();
    assert!(matches!(error, Error::Placement));
    assert!(Arc::ptr_eq(&owner.0, &released));
    // Host engines have nothing to transfer either.
    let x = Tensor::new([1], &[1.0]).unwrap();
    let mut other = tenferro_cpu::one_route::serial();
    let refused = x.to_engine(&mut cpu, &mut other);
    assert!(matches!(refused, Err(Error::Placement)));
}
