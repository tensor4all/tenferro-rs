//! cuFFT plans on a real device: values, reuse, eviction and the wait before a
//! plan is given back (E3, E3a).
//!
//! Run each allocator once:
//!
//! ```text
//! TENFERRO_CUDA_ALLOCATOR=<vmm|pool> cargo test --locked -j4 -p tenferro-one-route-fft \
//!   --features cuda --test cuda_lifetime -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The counters of plans belong to the process, so the tests need one thread. A
//! test fails without a device; it never skips itself.

#![cfg(feature = "cuda")]

use std::{
    ffi::c_void,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use num_complex::{Complex, Complex32, Complex64};
use tenferro_core::{
    engine::{Engine, EngineTarget, Execution},
    layout::Layout,
    op::{apply, Call, Dims, Error, Input, Meta, Metas, Op, Shapes, Support, NO_INPUTS},
    storage::Domain,
    target::{TargetMeta, TargetMode},
    tensor::{DType, Element, Tensor},
};
use tenferro_cpu::one_route::serial;
use tenferro_gpu::cuda::{
    cuda_devices,
    cudarc::driver::sys,
    one_route::{self, CudaExt, DeviceStats, Keepalive},
    CudaDeviceId,
};
use tenferro_one_route_fft::{
    cuda::{cufft_version, plan_stats, PlanStats},
    C2c, Direction, Normalisation,
};

const LIMIT: Duration = Duration::from_secs(120);

/// Runs a test with a time limit, after logging what it runs on.
fn on_device(test: impl FnOnce(Engine)) {
    let (done, finished) = mpsc::channel::<()>();
    let watchdog = thread::spawn(move || {
        if finished.recv_timeout(LIMIT) == Err(mpsc::RecvTimeoutError::Timeout) {
            eprintln!("the test exceeded its limit of {LIMIT:?}");
            std::process::abort();
        }
    });
    let mut gpu = one_route::open(CudaDeviceId::from_ordinal(0)).unwrap();
    println!(
        "device: {:?}; cuFFT {}; allocator: {:?}",
        cuda_devices().unwrap()[0],
        cufft_version().unwrap(),
        stats(&mut gpu).allocator
    );
    test(gpu);
    drop(done);
    watchdog.join().unwrap();
}

/// Looks at the engine inside a call. Its output has no elements.
struct Inspect(Box<Look>);
type Look = dyn Fn(&mut Execution<'_>) + Send + Sync;

impl std::fmt::Debug for Inspect {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Inspect")
    }
}

impl Op for Inspect {
    fn infer(&self, _: &mut Shapes, _: &[Meta], y: &mut Metas) -> Result<(), Error> {
        y.push(Meta::new(DType::F64, Dims::new(&[0])));
        Ok(())
    }

    fn support(&self, _: &EngineTarget, _: &[Meta], _: &[TargetMeta<'_>]) -> Support {
        Support::Native
    }

    fn run(&self, call: Call<'_>) -> Result<(), Error> {
        let (mut e, _, y) = call.open(self)?;
        (self.0)(&mut e);
        let token = e.submission_token(&mut y[0])?;
        // SAFETY: there is no element.
        unsafe { y[0].finish_enqueued(token) }
    }
}

fn inspect(gpu: &mut Engine, look: impl Fn(&mut Execution<'_>) + Send + Sync + 'static) {
    drop(apply(&Inspect(Box::new(look)), gpu, NO_INPUTS).unwrap());
}

fn stats(gpu: &mut Engine) -> DeviceStats {
    let seen = Arc::new(Mutex::new(None));
    let out = Arc::clone(&seen);
    inspect(gpu, move |e| {
        *out.lock().unwrap() = e.cuda().map(|cuda| cuda.stats())
    });
    let stats = seen.lock().unwrap().take();
    stats.unwrap()
}

/// What happened to plans since `before`: created, destroyed, quarantined.
fn plans(before: PlanStats) -> [u64; 3] {
    let now = plan_stats();
    [
        now.created - before.created,
        now.destroyed - before.destroyed,
        now.quarantined - before.quarantined,
    ]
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
    fn close(gpu: &mut Engine) -> Arc<Self> {
        let gate = Arc::new(Self::default());
        let held = Arc::clone(&gate);
        inspect(gpu, move |e| {
            let data = Arc::as_ptr(&held).cast_mut().cast();
            let keep = vec![Keepalive::new(Arc::clone(&held), 1)];
            // SAFETY: the callback uses only the gate, which is kept.
            unsafe {
                e.with_raw(keep, |scope| {
                    sys::cuLaunchHostFunc(scope.stream(), Some(Self::wait), data)
                        .result()
                        .map_err(|error| Error::Device(error.to_string()))
                })
            }
            .unwrap();
        });
        gate
    }

    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.changed.notify_all();
    }
}

/// An unscaled transform.
fn fft(axis: isize, direction: Direction) -> C2c {
    let normalisation = match direction {
        Direction::Forward => Normalisation::Backward,
        Direction::Inverse => Normalisation::Forward,
    };
    C2c {
        axis,
        direction,
        normalisation,
    }
}

const BOTH: [Direction; 2] = [Direction::Forward, Direction::Inverse];

/// Distinct values for every element.
fn wave(count: usize) -> Vec<Complex64> {
    let part = |index: usize| (index as f64 * 0.7).sin() + 0.01 * index as f64;
    (0..count)
        .map(|index| Complex::new(part(index), part(3 * index + 1)))
        .collect()
}

fn compact<T: Element>(dims: &[usize], values: &[T]) -> Tensor {
    let buffer = hostbuf::Buffer::from(values.to_vec());
    let made = Tensor::from_host_buffer(Layout::compact(dims).unwrap(), buffer);
    made.ok().unwrap().into_dyn()
}

fn tensor(dims: &[usize]) -> Tensor {
    compact(dims, &wave(dims.iter().product()))
}

fn values<T: Element>(x: &Tensor) -> Vec<T> {
    assert!(x.layout().is_compact());
    let values = x.map().unwrap().host::<T>().unwrap().data().to_vec();
    values
}

/// The elements in double precision.
fn wide(x: &Tensor) -> Vec<Complex64> {
    match x.dtype() {
        DType::C32 => {
            let values = values::<Complex32>(x).into_iter();
            values
                .map(|v| Complex::new(v.re.into(), v.im.into()))
                .collect()
        }
        _ => values(x),
    }
}

/// Compares componentwise with the CPU, relative to the largest component.
fn close(gpu: &Tensor, cpu: &Tensor) {
    assert_eq!(gpu.layout().dims(), cpu.layout().dims());
    assert_eq!(gpu.dtype(), cpu.dtype());
    let single = gpu.dtype() == DType::C32;
    let tolerance = if single { 1e-5 } else { 1e-11 };
    let pairs: Vec<(Complex64, Complex64)> = wide(gpu).into_iter().zip(wide(cpu)).collect();
    let size = pairs
        .iter()
        .fold(1.0_f64, |size, (_, y)| size.max(y.re.abs()).max(y.im.abs()));
    for (index, (x, y)) in pairs.iter().enumerate() {
        let error = (x.re - y.re).abs().max((x.im - y.im).abs());
        assert!(error <= tolerance * size, "element {index}: {x} and {y}");
    }
}

#[test]
fn only_direct_unscaled_transforms_are_supported_on_a_device() {
    let device = EngineTarget::device(Domain::new());
    let meta = Meta::new(DType::C64, Dims::new(&[4, 3]));
    let compact = Layout::compact(&[4, 3]).unwrap();
    let padded = Layout::new(&[4, 3], &[1, 5], 0).unwrap();
    let support = |op: C2c, layout: &Layout| {
        let target = TargetMeta {
            placement: device.placement(),
            ..TargetMeta::host(&meta, layout, TargetMode::Overwrite)
        };
        op.support(&device, std::slice::from_ref(&meta), &[target])
    };
    for direction in BOTH {
        let op = fft(0, direction);
        assert_eq!(support(op, &compact), Support::Native);
        assert_eq!(support(op, &padded), Support::Unsupported);
        let normalisation = Normalisation::Ortho;
        let scaled = C2c {
            normalisation,
            ..op
        };
        assert_eq!(support(scaled, &compact), Support::Unsupported);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn transforms_agree_with_the_cpu_on_every_axis() {
    on_device(|mut gpu| {
        let shapes: [&[usize]; 8] = [
            &[8],
            &[12],
            &[31],
            &[3, 5, 1],
            &[3, 5, 2],
            &[3, 5, 4],
            &[1, 5, 1],
            &[2, 3, 4, 5],
        ];
        for dims in shapes {
            let x = tensor(dims);
            let single: Vec<Complex32> = values::<Complex64>(&x)
                .iter()
                .map(|v| Complex::new(v.re as f32, v.im as f32))
                .collect();
            let single = compact(dims, &single);
            for axis in 0..dims.len() as isize {
                for op in BOTH.map(|direction| fft(axis, direction)) {
                    let there = x.to_device(&mut gpu).unwrap();
                    let cpu = apply(&op, &mut serial(), [&x]).unwrap();
                    let y = apply(&op, &mut gpu, [&there]).unwrap();
                    close(&y.to_host(&mut gpu).unwrap(), &cpu);
                    // The operand is unchanged, and then transformed in place.
                    close(&there.to_host(&mut gpu).unwrap(), &x);
                    let y = apply(&op, &mut gpu, [Input::from(there)]).unwrap();
                    close(&y.to_host(&mut gpu).unwrap(), &cpu);

                    let cpu = apply(&op, &mut serial(), [&single]).unwrap();
                    let there = single.to_device(&mut gpu).unwrap();
                    let y = apply(&op, &mut gpu, [&there]).unwrap();
                    close(&y.to_host(&mut gpu).unwrap(), &cpu);
                }
            }
        }
    });
}

#[test]
#[ignore = "requires CUDA"]
fn an_operand_may_start_inside_its_memory_or_be_empty() {
    on_device(|mut gpu| {
        let op = fft(0, Direction::Forward);
        let x = tensor(&[6, 5]);
        let there = x.to_device(&mut gpu).unwrap();
        let part = apply(&op, &mut gpu, [&there.slice(1, 2..4, 1).unwrap()]).unwrap();
        let cpu = apply(&op, &mut serial(), [&x.slice(1, 2..4, 1).unwrap()]).unwrap();
        close(&part.to_host(&mut gpu).unwrap(), &cpu);

        let gaps = there.slice(0, 0..4, 1).unwrap();
        let refused = apply(&op, &mut gpu, [&gaps]);
        assert!(matches!(refused, Err(Error::Unsupported)));

        let (plans_before, before) = (plan_stats(), stats(&mut gpu).barriers);
        let empty = compact(&[6, 0], &[] as &[Complex64]);
        let empty = empty.to_device(&mut gpu).unwrap();
        let y = apply(&op, &mut gpu, [&empty]).unwrap();
        assert_eq!(y.layout().dims(), [6, 0]);
        assert_eq!(plans(plans_before), [0, 0, 0]);
        assert_eq!(stats(&mut gpu).barriers, before);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn extents_that_differ_only_in_blocks_share_one_plan() {
    on_device(|mut gpu| {
        let op = fft(1, Direction::Forward);
        let before = plan_stats();
        for _ in 0..10 {
            for dims in [[3, 5, 1], [3, 5, 2]] {
                let x = tensor(&dims);
                let cpu = apply(&op, &mut serial(), [&x]).unwrap();
                let there = x.to_device(&mut gpu).unwrap();
                let y = apply(&op, &mut gpu, [&there]).unwrap();
                close(&y.to_host(&mut gpu).unwrap(), &cpu);
            }
        }
        let leases = gpu.lease_stats();
        println!("plans {:?}, reused {}", plans(before), leases.hits);
        assert_eq!((plans(before), leases.hits), ([1, 0, 0], 19));
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_plan_is_given_back_only_after_the_stream_is_idle() {
    on_device(|mut gpu| {
        let op = fft(0, Direction::Forward);
        let x = tensor(&[8, 4]);
        let cpu = apply(&op, &mut serial(), [&x]).unwrap();
        let there = x.to_device(&mut gpu).unwrap();
        // Makes the plan, so that the held call does nothing but launch.
        drop(apply(&op, &mut gpu, [&there]).unwrap());
        let (before, idle) = (plan_stats(), stats(&mut gpu));

        let gate = Gate::close(&mut gpu);
        assert!(stats(&mut gpu).pending_records > 0, "nothing is queued");
        let held = Arc::clone(&gate);
        let opener = thread::spawn(move || {
            thread::sleep(Duration::from_millis(300));
            let opened = Instant::now();
            held.open();
            opened
        });
        let y = apply(&op, &mut gpu, [&there]).unwrap();
        let returned = Instant::now();
        assert!(returned >= opener.join().unwrap(), "the call did not wait");
        assert!(!gate.late.load(Ordering::Relaxed), "the gate gave up");

        let after = stats(&mut gpu);
        println!("plans {:?}; {after:?}", plans(before));
        assert_eq!(after.barriers, idle.barriers + 1);
        assert_eq!((after.pending_bytes, after.pending_records), (0, 0));
        assert_eq!(plans(before), [0, 0, 0]);
        close(&y.to_host(&mut gpu).unwrap(), &cpu);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_full_cache_destroys_every_evicted_plan_once() {
    on_device(|gpu| {
        let mut gpu = gpu.with_lease_limit(1);
        let op = fft(0, Direction::Forward);
        let cases = [8, 12].map(|len| {
            let x = tensor(&[len, 3]);
            let cpu = apply(&op, &mut serial(), [&x]).unwrap();
            (x.to_device(&mut gpu).unwrap(), cpu)
        });
        let (before, idle) = (plan_stats(), stats(&mut gpu));
        for call in 0..100 {
            let (x, cpu) = &cases[call % 2];
            let y = apply(&op, &mut gpu, [x]).unwrap();
            close(&y.to_host(&mut gpu).unwrap(), cpu);
        }
        println!("plans {:?}, {:?}", plans(before), gpu.lease_stats());
        assert_eq!(plans(before), [100, 99, 0]);
        gpu.clear_caches();
        assert_eq!(plans(before), [100, 100, 0]);
        // Their work areas are gone too.
        let after = stats(&mut gpu);
        assert_eq!(after.live_allocations, idle.live_allocations);
        assert_eq!(after.live_bytes, idle.live_bytes);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn a_chain_of_transforms_in_place_reuses_its_plans_and_allocates_nothing() {
    on_device(|mut gpu| {
        let len = 16;
        let x = tensor(&[len, 8]);
        let mut y = x.to_device(&mut gpu).unwrap();
        let before = plan_stats();
        let mut warm = None;
        for round in 0..10 {
            for direction in BOTH {
                y = apply(&fft(0, direction), &mut gpu, [Input::from(y)]).unwrap();
            }
            let now = stats(&mut gpu);
            let warm = warm.get_or_insert(now);
            assert_eq!(now.live_bytes, warm.live_bytes, "round {round}");
            assert_eq!(now.barriers, warm.barriers + 2 * round);
        }
        // Each round multiplied the values by the length. This is undone here,
        // because the device does not scale yet.
        let factor = (len as f64).powi(-10);
        let host = values::<Complex64>(&y.to_host(&mut gpu).unwrap());
        let host: Vec<Complex64> = host.iter().map(|v| v * factor).collect();
        close(&compact(&[len, 8], &host), &x);
        println!("plans {:?}, {:?}", plans(before), gpu.lease_stats());
        assert_eq!(plans(before), [2, 0, 0]);
        assert_eq!(gpu.lease_stats().hits, 18);
    });
}

#[test]
#[ignore = "requires CUDA"]
fn an_engine_destroys_its_plans_when_it_goes_without_a_current_context() {
    on_device(|mut gpu| {
        let before = plan_stats();
        let x = tensor(&[8]).to_device(&mut gpu).unwrap();
        let y = BOTH.map(|direction| apply(&fft(0, direction), &mut gpu, [&x]).unwrap());
        assert_eq!(plans(before), [2, 0, 0]);
        assert_eq!(current_context(), 0);
        drop(gpu);
        assert_eq!(plans(before), [2, 2, 0]);
        assert_eq!(current_context(), 0);
        // The tensors outlive the engine and its plans.
        drop((x, y));
    });
}

fn current_context() -> usize {
    let mut context = std::ptr::null_mut();
    // SAFETY: the driver writes one address.
    unsafe { sys::cuCtxGetCurrent(&mut context) }
        .result()
        .unwrap();
    context as usize
}
