//! What the tests of the CUDA engine share: an engine with a time limit, ops
//! made of closures, and a gate that holds a stream.

// Each test binary uses another part.
#![allow(dead_code)]

use std::{
    ffi::c_void,
    fmt, ptr,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    thread,
    time::Duration,
};

use tenferro_core::{
    engine::{Engine, EngineTarget, Execution},
    op::{apply, Call, Dims, Error, Meta, Metas, Op, Operand, Shapes, Support, NO_INPUTS},
    target::{Target, TargetMeta},
    tensor::{DType, Element, Tensor, View},
};
use tenferro_gpu::cuda::{
    cuda_devices,
    cudarc::driver::sys,
    one_route::{self, CudaExt, DeviceStats, Keepalive, Memory, Scope},
    CudaDeviceId,
};

const LIMIT: Duration = Duration::from_secs(120);

/// Runs a test with a time limit, after logging what it runs on.
pub fn on_device(test: impl FnOnce(&mut Engine)) {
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

pub fn open() -> Engine {
    one_route::open(CudaDeviceId::from_ordinal(0)).unwrap()
}

/// An op with a compact `f64` output of `len` elements, made by a closure that
/// finishes it.
pub struct Kernel {
    len: usize,
    run: Box<Shared>,
}
pub type Shared =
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

pub fn kernel(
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
pub unsafe fn submit(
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

pub fn driver(result: sys::CUresult) -> Result<(), Error> {
    result
        .result()
        .map_err(|error| Error::Device(error.to_string()))
}

pub fn copy(scope: &Scope<'_>, to: u64, from: u64, elements: usize) -> Result<(), Error> {
    // SAFETY: the callers pass memory of `elements` numbers.
    driver(unsafe { sys::cuMemcpyDtoDAsync_v2(to, from, 8 * elements, scope.stream()) })
}

/// Every byte of the elements becomes `byte`.
pub fn fill(scope: &Scope<'_>, to: u64, byte: u8, elements: usize) -> Result<(), Error> {
    // SAFETY: as in `copy`.
    driver(unsafe { sys::cuMemsetD8Async(to, byte, 8 * elements, scope.stream()) })
}

pub fn filled(byte: u8) -> f64 {
    f64::from_ne_bytes([byte; 8])
}

/// `y = x`, on the device.
pub fn duplicate(len: usize) -> Kernel {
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
pub fn nothing(e: &mut Execution<'_>, y: &mut Target<'_>) -> Result<(), Error> {
    let token = e.submission_token(y)?;
    // SAFETY: there is no element.
    unsafe { y.finish_enqueued(token) }
}

/// Looks at the engine inside a call.
pub fn inspect<T: Send + 'static>(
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

pub fn stats(gpu: &mut Engine) -> DeviceStats {
    inspect(gpu, |e| e.cuda().unwrap().stats())
}

/// Stream and context of the engine; the context is also the current one.
pub fn stream(gpu: &mut Engine) -> (usize, usize) {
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

pub fn values<T: Element>(x: &Tensor, gpu: &mut Engine) -> Vec<T> {
    let host = x.to_host(gpu).unwrap();
    assert!(host.layout().is_compact());
    let values = host.map().unwrap().host::<T>().unwrap().data().to_vec();
    values
}

pub fn numbers(len: usize) -> Vec<f64> {
    (0..len).map(|index| index as f64 + 0.25).collect()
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

    /// Holds all work that a stream which is not of an engine gets from now on.
    ///
    /// # Safety
    /// `stream` is alive and its context is current.
    pub unsafe fn close_stream(stream: sys::CUstream) -> Closed {
        let gate = Arc::new(Gate::default());
        // Nobody can tell when the callback is done with it, so it is leaked.
        let data = Arc::into_raw(Arc::clone(&gate)).cast_mut().cast();
        // SAFETY: forwarded to the caller.
        driver(unsafe { sys::cuLaunchHostFunc(stream, Some(Self::wait), data) }).unwrap();
        Closed(gate)
    }

    /// Holds all work that `gpu` gets from now on.
    pub fn close(gpu: &mut Engine) -> Closed {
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
pub struct Closed(Arc<Gate>);

impl Closed {
    /// Fails if the work was not held until now.
    pub fn open(self) {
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
