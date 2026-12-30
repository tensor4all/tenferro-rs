//! A test device whose work stays queued until it is drained. Its memory is
//! made of `f64` cells: a `C64` takes two of them, other dtypes are kept as raw
//! words by the transfers.

// Each test binary uses another part of the device.
#![allow(dead_code)]

use std::{
    any::Any,
    cell::{Cell, RefCell},
    rc::Rc,
    sync::{Arc, Mutex},
};

use num_complex::Complex64;
use tenferro_core::{
    engine::{Capability, Device, Engine, EngineTarget, HostBytes},
    layout::Layout,
    op::Error,
    storage::{AllocationId, DeviceMemory, Domain},
    target::{Coeff, SubmissionToken, Target, TargetMode},
    tensor::{DType, Tensor, View},
};

pub type Cells = Arc<Mutex<Vec<f64>>>;

#[derive(Debug, Clone)]
pub struct Memory {
    pub domain: Domain,
    pub allocation: AllocationId,
    pub first: usize,
    /// Cells from `first` on, or all that follow.
    pub len: Option<usize>,
    pub cells: Cells,
    pub alignment: usize,
    pub writable: bool,
    pub lost: Arc<Mutex<Option<String>>>,
}

impl Memory {
    pub fn new(domain: Domain, values: &[f64]) -> Self {
        Self {
            domain,
            allocation: AllocationId::new(),
            first: 0,
            len: None,
            cells: Arc::new(Mutex::new(values.to_vec())),
            alignment: 16,
            writable: true,
            lost: Arc::default(),
        }
    }

    pub fn tensor(&self, layout: Layout) -> Tensor {
        // SAFETY: every cell holds an initialised `f64`.
        unsafe { Tensor::from_device(layout, DType::F64, Box::new(self.clone())) }.unwrap()
    }

    /// Another descriptor of `len` cells of the same allocation.
    pub fn part(&self, first: usize, len: usize) -> Self {
        Self {
            first,
            len: Some(len),
            ..self.clone()
        }
    }

    pub fn values(&self) -> Vec<f64> {
        self.cells.lock().unwrap().clone()
    }
}

impl DeviceMemory for Memory {
    fn domain(&self) -> Domain {
        self.domain
    }
    fn allocation(&self) -> AllocationId {
        self.allocation.clone()
    }
    fn byte_len(&self) -> usize {
        let rest = self.cells.lock().unwrap().len() - self.first;
        8 * self.len.unwrap_or(rest)
    }
    fn byte_offset(&self) -> usize {
        8 * self.first
    }
    fn alignment(&self) -> usize {
        self.alignment
    }
    fn is_writable(&self) -> bool {
        self.writable
    }
    fn quarantine(&self) -> Option<String> {
        self.lost.lock().unwrap().clone()
    }
}

pub type Job = Box<dyn FnOnce()>;
/// Changes what new device memory says about itself.
pub type Defect = fn(&mut Memory);
pub type DefectSlot = Rc<Cell<Option<Defect>>>;

/// How a hook of the device fails.
#[derive(Clone, Copy)]
pub enum Fault {
    /// An error with an idle stream.
    Refused,
    /// Work was issued whose completion nobody can prove.
    Unproven,
    Panic,
    /// A transfer that returns `Ok` too early, or with another layout.
    Incomplete,
}
pub type FaultSlot = Rc<Cell<Option<Fault>>>;

/// Work runs, in order, when the queue is drained.
#[derive(Clone, Default)]
pub struct Queue(pub Rc<RefCell<Vec<Job>>>);

impl Queue {
    pub fn push(&self, job: impl FnOnce() + 'static) {
        self.0.borrow_mut().push(Box::new(job));
    }

    pub fn drain(&self) {
        // The borrow ends before a job runs or anything it held is dropped.
        let jobs = std::mem::take(&mut *self.0.borrow_mut());
        jobs.into_iter().for_each(|job| job());
    }
}

pub struct Gpu {
    pub domain: Domain,
    pub queue: Queue,
    pub combines: bool,
    pub recovery: Rc<RefCell<Result<(), String>>>,
    /// Spoils new allocations.
    pub defect: DefectSlot,
    /// Makes the next hook that runs fail.
    pub fault: FaultSlot,
    /// Exclusive calls of kernels.
    pub launches: usize,
}

pub fn offsets(layout: &Layout) -> Vec<usize> {
    let count: usize = layout.dims().iter().product();
    let offset = |mut linear: usize| {
        let axes = layout.dims().iter().zip(layout.strides());
        axes.fold(layout.offset(), |offset, (&dim, &stride)| {
            let index = linear % dim;
            linear /= dim;
            offset + index as isize * stride
        }) as usize
    };
    (0..count).map(offset).collect()
}

/// Enqueues `y[i] = f(x[i], y[i])`.
pub fn enqueue(
    queue: &Queue,
    x: (Memory, Vec<usize>),
    y: &Target<'_>,
    f: impl Fn(f64, f64) -> f64 + 'static,
) {
    let (out, places) = (y.device::<Memory>().unwrap().clone(), offsets(y.layout()));
    queue.push(move || {
        for (from, to) in x.1.into_iter().zip(places) {
            let value = x.0.cells.lock().unwrap()[x.0.first + from];
            let slot = &mut out.cells.lock().unwrap()[out.first + to];
            *slot = f(value, *slot);
        }
    });
}

/// Enqueues `y[i] = f(x[i], y[i])` for complex elements of two cells.
fn enqueue_complex(
    queue: &Queue,
    x: (Memory, Vec<usize>),
    y: &Target<'_>,
    f: impl Fn(Complex64, Complex64) -> Complex64 + 'static,
) {
    let (out, places) = (y.device::<Memory>().unwrap().clone(), offsets(y.layout()));
    let load = |memory: &Memory, index: usize| {
        let cells = memory.cells.lock().unwrap();
        let first = memory.first + 2 * index;
        Complex64::new(cells[first], cells[first + 1])
    };
    queue.push(move || {
        for (from, to) in x.1.into_iter().zip(places) {
            let value = f(load(&x.0, from), load(&out, to));
            let first = out.first + 2 * to;
            out.cells.lock().unwrap()[first..first + 2].copy_from_slice(&[value.re, value.im]);
        }
    });
}

impl Gpu {
    /// Whether the hook should do its work badly instead of failing.
    fn fail(&self) -> Result<bool, Error> {
        match self.fault.take() {
            None => Ok(false),
            Some(Fault::Refused) => Err(Error::Device("out of memory".into())),
            Some(Fault::Unproven) => Err(Error::EngineBroken("event is lost".into())),
            Some(Fault::Panic) => panic!("bug in the device"),
            Some(Fault::Incomplete) => Ok(true),
        }
    }
}

impl Device for Gpu {
    fn target(&self) -> EngineTarget {
        let target = EngineTarget::device(self.domain);
        if self.combines {
            target.with(Capability::COMBINE)
        } else {
            target
        }
    }

    fn allocate(&mut self, bytes: usize) -> Result<Box<dyn DeviceMemory>, Error> {
        self.fail()?;
        let mut memory = Memory::new(self.domain, &vec![f64::NAN; bytes.div_ceil(8)]);
        if let Some(spoil) = self.defect.get() {
            spoil(&mut memory);
        }
        Ok(Box::new(memory))
    }

    fn combine(
        &mut self,
        x: View<'_>,
        conj: bool,
        y: &mut Target<'_>,
        mode: TargetMode,
        token: SubmissionToken,
    ) -> Result<(), Error> {
        self.fail()?;
        let source = (x.device::<Memory>().unwrap().clone(), offsets(x.layout()));
        match x.dtype() {
            DType::F64 => {
                assert!(!conj, "a real operand has no conjugate");
                let (alpha, beta) = match mode {
                    TargetMode::Overwrite => (1.0, 0.0),
                    TargetMode::Combine { alpha, beta } => (alpha.re, beta.re),
                };
                enqueue(&self.queue, source, y, move |x, old| {
                    alpha * x + if beta == 0.0 { 0.0 } else { beta * old }
                });
            }
            DType::C64 => {
                let complex = |c: Coeff| Complex64::new(c.re, c.im);
                let (alpha, beta) = match mode {
                    TargetMode::Overwrite => (Complex64::ONE, Complex64::ZERO),
                    TargetMode::Combine { alpha, beta } => (complex(alpha), complex(beta)),
                };
                enqueue_complex(&self.queue, source, y, move |x, old| {
                    let x = alpha * if conj { x.conj() } else { x };
                    x + if beta == Complex64::ZERO {
                        beta
                    } else {
                        beta * old
                    }
                });
            }
            _ => return Err(Error::Unsupported),
        }
        // SAFETY: the job writes every logical element.
        unsafe { y.finish_enqueued(token) }
    }

    fn upload(&mut self, bytes: &[u8], layout: Layout, dtype: DType) -> Result<Tensor, Error> {
        let incomplete = self.fail()?;
        let mut memory = Memory::new(self.domain, &vec![f64::NAN; bytes.len().div_ceil(8)]);
        if let Some(spoil) = self.defect.get() {
            spoil(&mut memory);
        }
        // The job reads this staging copy, never the caller's memory.
        let words = |word: &[u8]| {
            let mut padded = [0; 8];
            padded[..word.len()].copy_from_slice(word);
            f64::from_ne_bytes(padded)
        };
        let staged: Vec<f64> = bytes.chunks(8).map(words).collect();
        let cells = memory.cells.clone();
        self.queue
            .push(move || cells.lock().unwrap().copy_from_slice(&staged));
        let layout = if incomplete {
            Layout::compact(&[0]).unwrap()
        } else {
            layout
        };
        // SAFETY: the job writes every cell before later jobs of the queue.
        let tensor = unsafe { Tensor::from_device(layout, dtype, Box::new(memory)) };
        tensor.map_err(|(error, _)| error.into())
    }

    fn download(&mut self, x: View<'_>, mut y: HostBytes<'_>) -> Result<(), Error> {
        if self.fail()? {
            return Ok(());
        }
        self.queue.drain();
        let memory = x.device::<Memory>().unwrap();
        let cells = memory.cells.lock().unwrap();
        let bytes: Vec<u8> = cells[memory.first..]
            .iter()
            .flat_map(|cell| cell.to_ne_bytes())
            .collect();
        let y_len = y.as_mut_slice().len();
        let count: usize = x.layout().dims().iter().product();
        let start = x.layout().offset() as usize * (y_len / count);
        y.as_mut_slice()
            .write_copy_of_slice(&bytes[start..start + y_len]);
        // SAFETY: every byte is a copy of one that an upload or a job wrote.
        unsafe { y.finish() };
        Ok(())
    }

    fn copy_from(&mut self, source: &mut dyn Device, x: View<'_>) -> Result<Tensor, Error> {
        let source: &mut dyn Any = source;
        let source = source.downcast_mut::<Gpu>().ok_or(Error::Unsupported)?;
        let incomplete = self.fail()?;
        assert!(x.layout().is_contiguous());
        let count: usize = x.layout().dims().iter().product();
        let size = x.dtype().size().unwrap();
        let start = x.layout().offset() as usize * size;
        assert_eq!(start % 8, 0, "a cell is the smallest unit of a copy");
        let from = x.device::<Memory>().unwrap().clone();
        let first = from.first + start / 8;
        let mut memory = Memory::new(self.domain, &vec![f64::NAN; (count * size).div_ceil(8)]);
        if let Some(spoil) = self.defect.get() {
            spoil(&mut memory);
        }
        let cells = memory.cells.clone();
        // The copy runs after the earlier work of the source. It precedes the
        // later work of both devices, whichever of them is drained first.
        let earlier = std::mem::take(&mut *source.queue.0.borrow_mut());
        let copy: Rc<Cell<Option<Job>>> = Rc::new(Cell::new(Some(Box::new(move || {
            earlier.into_iter().for_each(|job| job());
            let mut cells = cells.lock().unwrap();
            let words = first..first + cells.len();
            cells.copy_from_slice(&from.cells.lock().unwrap()[words]);
        }))));
        for queue in [&source.queue, &self.queue] {
            let copy = Rc::clone(&copy);
            queue.push(move || {
                if let Some(copy) = copy.take() {
                    copy();
                }
            });
        }
        let dims: &[usize] = if incomplete { &[0] } else { x.layout().dims() };
        // SAFETY: the copy writes every cell before later jobs of the queue.
        let tensor = unsafe { Tensor::from_device(compact(dims), x.dtype(), Box::new(memory)) };
        tensor.map_err(|(error, _)| error.into())
    }

    fn recover(&mut self) -> Result<(), String> {
        self.queue.drain();
        self.recovery.borrow().clone()
    }
}

pub struct Fixture {
    pub engine: Engine,
    pub domain: Domain,
    pub queue: Queue,
    pub recovery: Rc<RefCell<Result<(), String>>>,
    pub defect: DefectSlot,
    pub fault: FaultSlot,
}

pub fn gpu(combines: bool) -> Fixture {
    gpu_in(Domain::new(), combines)
}

/// Another engine for the stream and the memory of `domain`.
pub fn gpu_in(domain: Domain, combines: bool) -> Fixture {
    let queue = Queue::default();
    let recovery = Rc::new(RefCell::new(Ok(())));
    let (defect, fault) = (Rc::default(), FaultSlot::default());
    let device = Gpu {
        domain,
        queue: queue.clone(),
        combines,
        recovery: recovery.clone(),
        defect: Rc::clone(&defect),
        fault: Rc::clone(&fault),
        launches: 0,
    };
    Fixture {
        engine: Engine::new(device),
        domain,
        queue,
        recovery,
        defect,
        fault,
    }
}

pub fn compact(dims: &[usize]) -> Layout {
    Layout::compact(dims).unwrap()
}

pub fn cells(tensor: &Tensor) -> Vec<f64> {
    tensor.device::<Memory>().unwrap().values()
}
