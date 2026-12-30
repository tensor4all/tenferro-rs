//! What the device tests share.

// Each test binary uses another part.
#![allow(dead_code)]

use std::{
    ffi::c_void,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread,
    time::Duration,
};

use num_complex::{Complex, Complex32, Complex64};
use tenferro_core::{
    engine::{Engine, EngineTarget, Execution},
    layout::Layout,
    op::{apply, Call, Dims, Error, Meta, Metas, Op, Shapes, Support, NO_INPUTS},
    target::TargetMeta,
    tensor::{DType, Element, Tensor},
};
use tenferro_gpu::cuda::{
    cuda_devices,
    cudarc::driver::sys,
    one_route::{self, CudaExt, DeviceStats, Keepalive},
    CudaDeviceId,
};
use tenferro_one_route_fft::cuda::{cufft_version, plan_stats, PlanStats};

const LIMIT: Duration = Duration::from_secs(120);

/// Runs a test with a time limit, after logging what it runs on.
pub fn on_device(test: impl FnOnce(Engine)) {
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

/// Looks at the engine inside a call and returns what `look` does.
pub fn inspect<T: Send + 'static>(
    gpu: &mut Engine,
    look: impl Fn(&mut Execution<'_>) -> T + Send + Sync + 'static,
) -> T {
    let seen = Arc::new(Mutex::new(None));
    let out = Arc::clone(&seen);
    let look = Inspect(Box::new(move |e| *out.lock().unwrap() = Some(look(e))));
    drop(apply(&look, gpu, NO_INPUTS).unwrap());
    let value = seen.lock().unwrap().take();
    value.unwrap()
}

pub fn stats(gpu: &mut Engine) -> DeviceStats {
    inspect(gpu, |e| e.cuda().unwrap().stats())
}

/// Holds the stream until it is opened, or for ten seconds.
#[derive(Default)]
pub struct Gate {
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
    pub fn close(gpu: &mut Engine) -> Arc<Self> {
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

    /// Whether work went on before the gate was opened.
    pub fn gave_up(&self) -> bool {
        self.late.load(Ordering::Relaxed)
    }

    pub fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.changed.notify_all();
    }
}

/// What happened to plans since `before`: created, destroyed, quarantined.
pub fn plans(before: PlanStats) -> [u64; 3] {
    let now = plan_stats();
    [
        now.created - before.created,
        now.destroyed - before.destroyed,
        now.quarantined - before.quarantined,
    ]
}

/// Distinct values for every element.
pub fn wave(count: usize) -> Vec<Complex64> {
    let part = |index: usize| (index as f64 * 0.7).sin() + 0.01 * index as f64;
    (0..count)
        .map(|index| Complex::new(part(index), part(3 * index + 1)))
        .collect()
}

pub fn compact<T: Element>(dims: &[usize], values: &[T]) -> Tensor {
    let buffer = hostbuf::Buffer::from(values.to_vec());
    let made = Tensor::from_host_buffer(Layout::compact(dims).unwrap(), buffer);
    made.ok().unwrap().into_dyn()
}

pub fn tensor(dims: &[usize]) -> Tensor {
    compact(dims, &wave(dims.iter().product()))
}

pub fn values<T: Element>(x: &Tensor) -> Vec<T> {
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
pub fn close(gpu: &Tensor, cpu: &Tensor) {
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
