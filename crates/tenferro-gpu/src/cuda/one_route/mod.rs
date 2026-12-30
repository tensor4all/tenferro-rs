//! The CUDA backend of the validated execution route ([`tenferro_core`]).
//!
//! [`open`] makes an [`Engine`] that owns one stream. Tensors move with
//! [`Tensor::to_device`] and [`Tensor::to_host`]; a kernel reaches the stream
//! through [`CudaExt::with_raw`]. [`CudaExt::update`] scales and copies between
//! arbitrary layouts; the engine uses it too, for the targets of K4 and for
//! elements with gaps. [`Tensor::to_engine`] copies between two engines, and
//! [`CudaExt::import`] borrows memory of another library.
//!
//! The engine is independent of [`CudaEngine`](super::CudaEngine): it has a
//! stream and memory of its own and no submission lock.
//!
//! [`Tensor::to_device`]: tenferro_core::tensor::Tensor::to_device
//! [`Tensor::to_engine`]: tenferro_core::tensor::Tensor::to_engine
//! [`Tensor::to_host`]: tenferro_core::tensor::Tensor::to_host
//!
//! # Examples
//!
//! ```
//! use tenferro_core::tensor::Tensor;
//! use tenferro_gpu::cuda::{one_route, CudaDeviceId};
//!
//! fn round_trip() -> Result<(), Box<dyn std::error::Error>> {
//!     let mut gpu = one_route::open(CudaDeviceId::from_ordinal(0))?;
//!     let x = Tensor::new([2], &[1.0, 2.0])?;
//!     let y = x.to_device(&mut gpu)?.to_host(&mut gpu)?;
//!     assert_eq!(y.map()?.host()?.data(), [1.0, 2.0]);
//!     Ok(())
//! }
//! ```

mod combine;
mod context;
#[cfg(feature = "test-hooks")]
mod faults;
mod import;
mod memory;
mod raw;
mod retire;
mod staging;
mod stream_plan;
mod transfer;

use std::{
    any::Any,
    fmt,
    sync::{Arc, Mutex},
};

use t4a_cuda_runtime as rt;
use tenferro_core::{
    engine::{Capability, Device, Engine, EngineTarget, Execution, HostBytes},
    layout::Layout,
    op::Error,
    storage::{DeviceMemory, Domain},
    target::{SubmissionToken, Target, TargetMode},
    tensor::{DType, Tensor, View},
};

pub use context::Context;
#[cfg(feature = "test-hooks")]
pub use faults::QuarantineWatch;
pub use memory::Memory;
pub use raw::{Keepalive, Scope};
pub use stream_plan::StreamPlan;
pub use t4a_cuda_runtime::{ForeignOwner, ReadyOn};

use super::{runtime::open_configured, CudaDeviceError, CudaDeviceId};
use combine::Kernels;
use cudarc::driver::sys;
use import::Known;
use memory::{Buffer, ALIGNMENT};
use retire::{Imports, Retirement};
use staging::Idle;

/// Opens an engine with its own stream on `device`.
///
/// `TENFERRO_CUDA_ALLOCATOR` selects the allocator;
/// [`DeviceStats::allocator`] tells which one was chosen.
///
/// # Errors
/// Returns [`CudaDeviceError`] when the device does not exist, the driver
/// cannot open it, or the requested allocator is unknown or not supported.
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::Engine;
/// use tenferro_gpu::cuda::{cuda_devices, one_route, CudaDeviceError};
/// fn first() -> Result<Option<Engine>, CudaDeviceError> {
///     let devices = cuda_devices()?;
///     devices.first().map(|device| one_route::open(device.id())).transpose()
/// }
/// ```
pub fn open(device: CudaDeviceId) -> Result<Engine, CudaDeviceError> {
    let (runtime, caching, capability) = open_configured(device)?;
    let uploads = Idle::new(runtime.config().max_idle_pinned_bytes);
    Ok(Engine::new(Cuda {
        runtime,
        allocator: match caching {
            Some(_) => Allocator::Vmm,
            None => Allocator::Pool,
        },
        arch: format!("sm_{}{}", capability.major, capability.minor),
        domain: Domain::new(),
        kernels: Kernels::default(),
        known: Known::default(),
        imports: Arc::default(),
        retirement: Retirement::new(),
        uploads,
        staging: None,
        barriers: 0,
        direct_copies: 0,
        staged_copies: 0,
        #[cfg(feature = "test-hooks")]
        faults: faults::Faults::default(),
    }))
}

/// The CUDA part of an engine. Only [`open`] makes one, inside its engine
/// (K3a).
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::Execution;
/// use tenferro_gpu::cuda::one_route::{Cuda, CudaExt};
/// fn cuda<'e>(e: &'e Execution<'_>) -> Option<&'e Cuda> { e.cuda() }
/// ```
pub struct Cuda {
    runtime: rt::Runtime,
    allocator: Allocator,
    /// The architecture that the compiler targets.
    arch: String,
    domain: Domain,
    kernels: Kernels,
    known: Known,
    imports: Arc<Imports>,
    retirement: Arc<Retirement<Buffer>>,
    /// Pinned host memory of uploads that are complete, kept for the next ones.
    uploads: Arc<Idle<rt::PinnedHostBuffer>>,
    /// Pinned host memory of the last download, kept for the next one. The
    /// lock is never contended: it only makes the share of a submission `Send`.
    staging: Option<Arc<Mutex<rt::PinnedHostBuffer>>>,
    barriers: u64,
    direct_copies: u64,
    staged_copies: u64,
    #[cfg(feature = "test-hooks")]
    faults: faults::Faults,
}

/// Where device memory comes from.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::one_route::Allocator;
/// assert_ne!(Allocator::Vmm, Allocator::Pool);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Allocator {
    /// The caching allocator on virtual memory.
    Vmm,
    /// The stream-ordered memory pool of the driver.
    Pool,
}

/// What an engine holds now, by the categories of E3a, and what it did.
///
/// # Examples
///
/// ```
/// use tenferro_gpu::cuda::one_route::DeviceStats;
/// fn is_idle(stats: &DeviceStats) -> bool {
///     stats.pending_records == 0 && stats.quarantined_allocations == 0
/// }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceStats {
    /// The allocator that [`open`] chose.
    pub allocator: Allocator,
    /// Allocations that are not released, quarantined ones included.
    pub live_allocations: usize,
    /// Device bytes of those allocations.
    pub live_bytes: usize,
    /// Imports whose memory is not dropped. The other counts leave them out.
    pub live_imports: usize,
    /// Allocations of other libraries that those imports reach into. Imports of
    /// one allocation count it once.
    pub imported_allocations: usize,
    /// Device bytes of those allocations, as the driver reports them. This is
    /// all of an allocation, also what no import reaches.
    pub imported_bytes: usize,
    /// Host bytes that unfinished work holds.
    pub pending_bytes: usize,
    /// Host bytes of loaded kernel modules, which share the limit of the
    /// pending bytes.
    pub module_bytes: usize,
    /// The most that pending bytes and module bytes may be together (S5).
    pub pending_bytes_limit: usize,
    /// Records of unfinished work, as the runtime counts them.
    pub pending_records: usize,
    /// The most records that may be pending (S5).
    pub pending_records_limit: usize,
    /// Device bytes that the allocator keeps for reuse.
    pub cached_bytes: u64,
    /// Device bytes that the allocator took from the driver.
    pub reserved_bytes: u64,
    /// Pinned host bytes kept for the next transfer. A recovery frees those of
    /// the engine. Only copies between two GPUs leave some in the runtime.
    pub staging_bytes: usize,
    /// Allocations in quarantine, because the completion of some work is
    /// unknown: those that this work may have written, with an owner or without,
    /// and dropped ones that it may still read (S5). Views of one allocation
    /// count once.
    pub quarantined_allocations: usize,
    /// Device bytes of those allocations.
    pub quarantined_bytes: usize,
    /// Plans of [`Cuda::stream_plan`] that are not destroyed: cached, in use, or
    /// kept by unfinished work after their eviction.
    pub stream_plans: usize,
    /// How often the engine waited until its stream was idle.
    pub barriers: u64,
    /// How often the runtime waited on the host for work of its stream. The
    /// barriers are among them.
    pub host_waits: u64,
    /// How often the runtime looked whether older work is complete, because
    /// new work did not fit (S5).
    pub pressure_polls: u64,
    /// Copies from another engine on the same GPU.
    pub direct_copies: u64,
    /// Copies from an engine on another GPU, which go through the host.
    pub staged_copies: u64,
    /// Launches of catalogue kernels, which are those of
    /// [`CudaExt::update`] and of the engine itself.
    pub launches: u64,
}

impl Cuda {
    /// Counters of this engine and its runtime.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_gpu::cuda::one_route::Cuda;
    /// fn live_bytes(cuda: &Cuda) -> usize { cuda.stats().live_bytes }
    /// ```
    pub fn stats(&self) -> DeviceStats {
        let stats = self.runtime.stats();
        let (quarantined_allocations, quarantined_bytes) = self.retirement.quarantined();
        let (imported_allocations, imported_bytes) = self.imports.live();
        DeviceStats {
            allocator: self.allocator,
            live_allocations: stats.live_allocations,
            live_bytes: stats.live_bytes,
            live_imports: stats.foreign_live,
            imported_allocations,
            imported_bytes,
            pending_bytes: stats.pending_bytes,
            module_bytes: stats.retirement.module_bytes,
            pending_bytes_limit: self.runtime.config().pending_host_budget,
            pending_records: stats.pending_records,
            pending_records_limit: self.runtime.config().max_pending_records,
            cached_bytes: stats
                .pool_reserved_bytes
                .saturating_sub(stats.pool_used_bytes),
            reserved_bytes: stats.pool_reserved_bytes,
            staging_bytes: stats.idle_pinned_bytes + self.uploads.bytes() + self.staging_len(),
            quarantined_allocations,
            quarantined_bytes,
            stream_plans: self.retirement.plans(),
            barriers: self.barriers,
            host_waits: stats.retirement.host_waits,
            pressure_polls: stats.retirement.pressure_polls,
            direct_copies: self.direct_copies,
            staged_copies: self.staged_copies,
            launches: stats.retirement.launches,
        }
    }

    /// Allocates uninitialised device memory that a kernel owns, such as the
    /// work area of a vendor plan. It never becomes a tensor.
    ///
    /// Memory for one call only is
    /// [`Execution::device_scratch`](tenferro_core::engine::Execution::device_scratch).
    ///
    /// # Errors
    /// Returns [`Error::Device`] if the memory is not available, and
    /// [`Error::EngineBroken`] while the completion of earlier work is unproven.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::Error;
    /// use tenferro_gpu::cuda::one_route::{Cuda, Memory};
    /// fn work_area(cuda: &mut Cuda) -> Result<Memory, Error> { cuda.memory(1024) }
    /// ```
    pub fn memory(&mut self, bytes: usize) -> Result<Memory, Error> {
        self.prepare()?;
        match self.runtime.alloc_uninit(bytes, ALIGNMENT) {
            Ok(buffer) => Ok(self.wrap(Buffer::Fresh(buffer))),
            Err(error) => Err(self.refused(error)),
        }
    }

    /// The context in which all work of this engine runs.
    ///
    /// # Errors
    /// Returns [`Error::Device`] if the driver refuses it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::op::Error;
    /// use tenferro_gpu::cuda::one_route::Cuda;
    /// fn is_healthy(cuda: &Cuda) -> Result<(), Error> { cuda.context()?.enter(|| ()) }
    /// ```
    pub fn context(&self) -> Result<Context, Error> {
        Context::retain(self.runtime.ordinal())
    }

    fn wrap(&self, buffer: Buffer) -> Memory {
        Memory::new(buffer, self.domain, &self.retirement)
    }

    /// Memory that a copy of the runtime, which is enqueued, fills.
    fn filled(&self, buffer: rt::Buffer) -> Memory {
        let memory = self.wrap(Buffer::Filled(buffer));
        memory.wrote();
        memory
    }
}

impl Device for Cuda {
    fn target(&self) -> EngineTarget {
        EngineTarget::device(self.domain).with(Capability::COMBINE)
    }

    fn allocate(&mut self, bytes: usize) -> Result<Box<dyn DeviceMemory>, Error> {
        Ok(Box::new(Cuda::memory(self, bytes)?))
    }

    fn combine(
        &mut self,
        x: View<'_>,
        conj: bool,
        y: &mut Target<'_>,
        mode: TargetMode,
        token: SubmissionToken,
    ) -> Result<(), Error> {
        let from = x.device::<Memory>().ok_or(Error::Placement)?;
        let to = y.device::<Memory>().ok_or(Error::Placement)?;
        let (from, to) = ((from, x.layout()), (to, y.layout()));
        // SAFETY: the core checked that the elements of `x` are initialised,
        // and those of `y` too unless the mode overwrites them. It gives `y`
        // exclusively and with distinct elements.
        unsafe { self.update(y.dtype(), from, conj, to, mode) }?;
        // SAFETY: the update writes every element of `y`.
        unsafe { y.finish_enqueued(token) }
    }

    fn upload(&mut self, bytes: &[u8], layout: Layout, dtype: DType) -> Result<Tensor, Error> {
        self.send(bytes, layout, dtype)
    }

    fn download(&mut self, x: View<'_>, y: HostBytes<'_>) -> Result<(), Error> {
        self.receive(x, y)
    }

    fn copy_from(&mut self, source: &mut dyn Device, x: View<'_>) -> Result<Tensor, Error> {
        let source: &mut dyn Any = source;
        let source = source.downcast_mut::<Cuda>().ok_or(Error::Unsupported)?;
        self.fetch(source, x)
    }

    fn recover(&mut self) -> Result<(), String> {
        match self.synchronize() {
            // The stream is idle, and the driver reports no failed work.
            Ok(()) => {
                self.retirement.prove();
                // The core clears its own pools; these are ours (E5a). No work
                // reads or writes them any more.
                self.staging = None;
                self.uploads.clear();
                Ok(())
            }
            Err(error) => {
                let reason = error.to_string();
                self.retirement.lose(reason.clone());
                Err(reason)
            }
        }
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // Finishes and destroys what submissions kept. If completion cannot be
        // proven, the runtime and the quarantine leak it instead.
        drop(self.recover());
    }
}

impl fmt::Debug for Cuda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cuda")
            .field("ordinal", &self.runtime.ordinal())
            .field("domain", &self.domain)
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

/// Checked CUDA access for a validated execution borrow (E1).
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::Execution;
/// use tenferro_gpu::cuda::one_route::CudaExt;
/// fn is_cuda(e: &Execution<'_>) -> bool { e.cuda().is_some() }
/// ```
pub trait CudaExt {
    /// The CUDA part of the engine, if it has one.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::Execution;
    /// use tenferro_gpu::cuda::one_route::CudaExt;
    /// fn pending(e: &Execution<'_>) -> Option<usize> {
    ///     e.cuda().map(|cuda| cuda.stats().pending_records)
    /// }
    /// ```
    fn cuda(&self) -> Option<&Cuda>;

    /// Enqueues work on the stream of the engine as one submission (S5, E6).
    ///
    /// The runtime reserves all of `keep` before `enqueue` runs, and keeps it
    /// until the work is complete. If it does not fit, `enqueue` does not run.
    /// The context of the engine is current while `enqueue` runs. Memory whose
    /// address is taken through the [`Scope`] stays allocated at least until
    /// the submission is published; after that the stream orders its release.
    ///
    /// # Errors
    /// Returns the error of `enqueue` after waiting until the stream is idle,
    /// because part of the work may be enqueued. Returns [`Error::Device`] if
    /// `keep` exceeds the limits of the runtime, [`Error::Placement`] on an
    /// engine of another backend, and [`Error::EngineBroken`] if the completion
    /// of enqueued work cannot be proven, which also breaks the engine.
    ///
    /// # Panics
    /// Continues a panic of `enqueue` after closing the submission, so that
    /// [`Engine::recover`] works afterwards.
    ///
    /// # Safety
    /// - All work goes to [`Scope::stream`] and stays inside the memory whose
    ///   addresses `enqueue` took, writes only inside that taken with
    ///   [`Scope::write`]. That memory is an operand or a target of the running
    ///   call, or scratch that the kernel holds.
    /// - Every host resource that the work uses after `enqueue` returns is in
    ///   `keep`.
    /// - `enqueue` leaves the current context and the stream as they are, and
    ///   does not wait for the stream.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::Error};
    /// use tenferro_gpu::cuda::{cudarc::driver::sys, one_route::{CudaExt, Memory}};
    ///
    /// fn zero(e: &mut Execution<'_>, y: &Memory, bytes: usize) -> Result<(), Error> {
    ///     // SAFETY: the fill stays inside `y`, which this kernel may write,
    ///     // and uses no host memory.
    ///     unsafe {
    ///         e.with_raw(Vec::new(), |scope| {
    ///             sys::cuMemsetD8Async(scope.write(y)?, 0, bytes, scope.stream())
    ///                 .result()
    ///                 .map_err(|error| Error::Device(error.to_string()))
    ///         })
    ///     }
    /// }
    /// ```
    unsafe fn with_raw<R>(
        &mut self,
        keep: Vec<Keepalive>,
        enqueue: impl FnOnce(&Scope<'_>) -> Result<R, Error>,
    ) -> Result<R, Error>;

    /// Enqueues work that uses `plans` as one submission. It does not wait for
    /// earlier work of the plans, and they can be used again as soon as it
    /// returns (E3).
    ///
    /// The submission reserves a share of each plan before `enqueue` runs, and
    /// holds it until its work is complete. `enqueue` gets the plans in the same
    /// order.
    ///
    /// # Errors
    /// Returns [`Error::Domain`] for a plan of another engine, and
    /// [`Error::Device`] for one that was made before the engine lost the
    /// completion of some work. Nothing is enqueued then. Other errors are
    /// those of [`with_raw`](Self::with_raw).
    ///
    /// # Safety
    /// As for [`with_raw`](Self::with_raw), where the plans count as kept. In
    /// addition `enqueue` binds no plan to another stream or work area, and
    /// keeps no copy of a vendor handle.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::Error};
    /// use tenferro_gpu::cuda::one_route::{CudaExt, Memory, StreamPlan};
    ///
    /// struct Vendor;
    /// impl Vendor {
    ///     unsafe fn launch(&self, _in_place: u64) -> Result<(), Error> { Ok(()) }
    /// }
    ///
    /// fn run(e: &mut Execution<'_>, plan: &mut StreamPlan<Vendor>, y: &Memory) -> Result<(), Error> {
    ///     // SAFETY: the plan works inside `y`, which this kernel may write.
    ///     unsafe {
    ///         e.with_plans(&mut [plan], |scope, plans| plans[0].launch(scope.write(y)?))
    ///     }
    /// }
    /// ```
    unsafe fn with_plans<P: Send + Sync + 'static, R>(
        &mut self,
        plans: &mut [&mut StreamPlan<P>],
        enqueue: impl FnOnce(&Scope<'_>, &[&P]) -> Result<R, Error>,
    ) -> Result<R, Error>;

    /// Enqueues `y = alpha * x + beta * y`, or a copy for
    /// [`TargetMode::Overwrite`], for elements that may have gaps. It does not
    /// wait, except that the first use of a kernel may (E6). With `conj`, the
    /// complex conjugate of `x` takes the place of `x`.
    ///
    /// The old values of `y` are read only if `beta` is not zero (K4). This is
    /// how a kernel packs an operand or scales its result; it counts packed
    /// elements itself with [`Execution::count_packed`].
    ///
    /// # Errors
    /// Returns [`Error::Shape`] if the extents differ, [`Error::Layout`] if an
    /// element is outside its memory or the elements of `y` overlap in an
    /// evident way, and [`Error::Unsupported`] for coefficients of a dtype
    /// without arithmetic or for more than 25 axes that cannot be merged.
    /// Nothing is enqueued then. Other errors are those of
    /// [`with_raw`](Self::with_raw).
    ///
    /// # Safety
    /// - The elements of `x` are initialised, and those of `y` too if `beta` is
    ///   not zero.
    /// - The kernel may write `y`, which is a target of the running call or
    ///   scratch that the kernel holds, and the elements of `y` are distinct.
    /// - Both operands name the same elements in the same order, or no common
    ///   element.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, layout::Layout, op::Error};
    /// use tenferro_core::{target::{Coeff, TargetMode}, tensor::DType};
    /// use tenferro_gpu::cuda::one_route::{CudaExt, Memory};
    ///
    /// /// Halves initialised elements.
    /// fn halve(e: &mut Execution<'_>, y: (&Memory, &Layout)) -> Result<(), Error> {
    ///     let mode = TargetMode::Combine { alpha: Coeff::real(0.5), beta: Coeff::real(0.0) };
    ///     // SAFETY: this kernel may write `y`, and both operands are the same.
    ///     unsafe { e.update(DType::F64, y, false, y, mode) }
    /// }
    /// ```
    unsafe fn update(
        &mut self,
        dtype: DType,
        x: (&Memory, &Layout),
        conj: bool,
        y: (&Memory, &Layout),
        mode: TargetMode,
    ) -> Result<(), Error>;

    /// Borrows device memory of another library without a copy (S1).
    ///
    /// The memory is read-only: it is never a destination and never donated.
    /// All imports of this engine that reach into one allocation share its
    /// identity while any of them lives. `ready` orders the writes of the
    /// producer before the work of this engine.
    ///
    /// The engine calls [`ForeignOwner::release`] once, after the last work
    /// that uses the memory, from a later call or when it is dropped. If
    /// completion cannot be proven, it never does.
    ///
    /// # Errors
    /// Returns the owner, not released, with [`Error::Device`] if the address
    /// is not accessible memory of this GPU and context or too many imports are
    /// alive, [`Error::Placement`] on an engine of another backend, and
    /// [`Error::EngineBroken`] if the engine cannot be used any more.
    ///
    /// # Safety
    /// - All `bytes` from `address` on are initialised device memory, by writes
    ///   that `ready` covers, and stay allocated until `owner` is released.
    /// - Nobody writes them before that.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, layout::Layout, op::Error, tensor::{DType, Tensor}};
    /// use tenferro_gpu::cuda::one_route::{CudaExt, ForeignOwner, ReadyOn};
    ///
    /// /// Keeps an array of the producer alive.
    /// struct Producer(std::sync::Arc<[u8]>);
    /// impl ForeignOwner for Producer {
    ///     fn release(self: Box<Self>) {}
    /// }
    ///
    /// /// # Safety
    /// /// `address` holds `len` finished numbers that `owner` keeps unchanged.
    /// unsafe fn adopt(
    ///     e: &mut Execution<'_>, address: u64, len: usize, owner: Producer,
    /// ) -> Result<Tensor, Error> {
    ///     // SAFETY: forwarded to the caller.
    ///     let memory = unsafe { e.import(address, 8 * len, ReadyOn::synchronized(), owner) };
    ///     let memory = memory.map_err(|(error, _owner)| error)?;
    ///     let layout = Layout::compact(&[len]).map_err(|_| Error::Layout)?;
    ///     // SAFETY: all elements are initialised.
    ///     let x = unsafe { Tensor::from_device(layout, DType::F64, Box::new(memory)) };
    ///     x.map_err(|(error, _)| error.into())
    /// }
    /// ```
    unsafe fn import<O: ForeignOwner + 'static>(
        &mut self,
        address: sys::CUdeviceptr,
        bytes: usize,
        ready: ReadyOn,
        owner: O,
    ) -> Result<Memory, (Error, O)>;

    /// Waits until all work of the engine is complete, and destroys what it
    /// kept. [`DeviceStats::barriers`] counts the waits.
    ///
    /// # Errors
    /// Returns [`Error::EngineBroken`] if completion cannot be proven, which
    /// also breaks the engine, and [`Error::Placement`] on an engine of another
    /// backend.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Execution, Lease}, op::Error};
    /// use tenferro_gpu::cuda::one_route::CudaExt;
    /// fn finish<P>(e: &mut Execution<'_>, plan: Lease<P>) -> Result<(), Error> {
    ///     if let Err(error) = e.wait() {
    ///         // The device may still use the plan, so nobody else may.
    ///         std::mem::forget(plan);
    ///         return Err(error);
    ///     }
    ///     Ok(())
    /// }
    /// ```
    fn wait(&mut self) -> Result<(), Error>;
}

impl CudaExt for Execution<'_> {
    #[inline]
    fn cuda(&self) -> Option<&Cuda> {
        self.device()
    }

    unsafe fn with_raw<R>(
        &mut self,
        keep: Vec<Keepalive>,
        enqueue: impl FnOnce(&Scope<'_>) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let cuda = self.device_mut::<Cuda>().ok_or(Error::Placement)?;
        // SAFETY: forwarded to the caller.
        let result = unsafe { cuda.submit(keep, enqueue) };
        report(self, result)
    }

    unsafe fn with_plans<P: Send + Sync + 'static, R>(
        &mut self,
        plans: &mut [&mut StreamPlan<P>],
        enqueue: impl FnOnce(&Scope<'_>, &[&P]) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let cuda = self.device_mut::<Cuda>().ok_or(Error::Placement)?;
        // SAFETY: forwarded to the caller.
        let result = unsafe { cuda.submit_plans(plans, enqueue) };
        report(self, result)
    }

    unsafe fn update(
        &mut self,
        dtype: DType,
        x: (&Memory, &Layout),
        conj: bool,
        y: (&Memory, &Layout),
        mode: TargetMode,
    ) -> Result<(), Error> {
        let cuda = self.device_mut::<Cuda>().ok_or(Error::Placement)?;
        // SAFETY: forwarded to the caller.
        let result = unsafe { cuda.update(dtype, x, conj, y, mode) };
        report(self, result)
    }

    unsafe fn import<O: ForeignOwner + 'static>(
        &mut self,
        address: sys::CUdeviceptr,
        bytes: usize,
        ready: ReadyOn,
        owner: O,
    ) -> Result<Memory, (Error, O)> {
        let Some(cuda) = self.device_mut::<Cuda>() else {
            return Err((Error::Placement, owner));
        };
        // SAFETY: forwarded to the caller.
        match unsafe { cuda.import(address, bytes, ready, owner) } {
            Err((Error::EngineBroken(cause), owner)) => {
                Err((self.completion_unproven(cause), owner))
            }
            result => result,
        }
    }

    fn wait(&mut self) -> Result<(), Error> {
        let cuda = self.device_mut::<Cuda>().ok_or(Error::Placement)?;
        let result = cuda.finish();
        report(self, result)
    }
}

/// Tells the engine that it is broken, so that a kernel cannot hide it by
/// dropping the error.
fn report<R>(e: &mut Execution<'_>, result: Result<R, Error>) -> Result<R, Error> {
    match result {
        Err(Error::EngineBroken(cause)) => Err(e.completion_unproven(cause)),
        result => result,
    }
}
