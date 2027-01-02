//! Caller-owned execution resources (E1–E5a).

use std::{
    any::Any,
    cell::RefCell,
    fmt,
    mem::MaybeUninit,
    panic::{catch_unwind, AssertUnwindSafe},
    rc::Rc,
    sync::Arc,
};

use strided_basic::Exec;

use crate::{
    combine,
    erased::Erased,
    error::{panic_cause, Error},
    layout::Layout,
    op::{self, Input, Op},
    plan::{Leases, Plans},
    scratch::Scratch,
    storage::{DeviceBlock, DeviceMemory, Domain, HostPool, Native, Storage},
    target::{SubmissionToken, Target, TargetMode},
    tensor::{DType, Tensor, View},
};

pub use crate::{
    lane::Lane,
    plan::{CacheStats, Lease, PlanCache, PlanKey, PlanRef},
    transfer::HostBytes,
};

/// Idle host memory an engine keeps unless the caller supplies a pool.
const DEFAULT_POOL_BYTES: usize = 64 << 20;
const DEFAULT_PLANS: usize = 64;
const DEFAULT_LEASES: usize = 16;

/// Where memory lives and an engine executes.
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::{EngineTarget, Placement};
/// assert_eq!(EngineTarget::host().placement(), Placement::Host);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Host memory, executed on the calling thread or a CPU pool.
    Host,
    /// Device memory, ordered on the stream of one domain.
    Device,
}

/// Something that an engine can do beyond its placement. A crate that defines
/// one uses its own name as a prefix.
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::{Capability, EngineTarget};
/// const FFT: Capability = Capability::new("example.fft");
/// assert!(!EngineTarget::host().has(FFT));
/// assert!(EngineTarget::host().with(FFT).has(FFT));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Capability(&'static str);

impl Capability {
    /// The device implements [`Device::combine`], which K4 needs to stage a
    /// result. Every host engine can combine.
    pub const COMBINE: Self = Self("tenferro.combine");

    /// Names a capability.
    ///
    /// # Examples
    ///
    /// ```
    /// let _ = tenferro_core::engine::Capability::new("example.fft");
    /// ```
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }
}

/// Placement, domain and capabilities for support decisions. It holds no live
/// engine or stream (E1).
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::EngineTarget, storage::Domain};
/// let domain = Domain::new();
/// let target = EngineTarget::device(domain);
/// assert_eq!(target.domain(), Some(domain));
/// assert!(!target.is_host());
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineTarget {
    domain: Option<Domain>,
    capabilities: Vec<Capability>,
}

impl EngineTarget {
    /// A host target.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(tenferro_core::engine::EngineTarget::host().is_host());
    /// ```
    pub const fn host() -> Self {
        Self {
            domain: None,
            capabilities: Vec::new(),
        }
    }

    /// A device target whose stream orders `domain`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{EngineTarget, Placement}, storage::Domain};
    /// let target = EngineTarget::device(Domain::new());
    /// assert_eq!(target.placement(), Placement::Device);
    /// ```
    pub const fn device(domain: Domain) -> Self {
        Self {
            domain: Some(domain),
            capabilities: Vec::new(),
        }
    }

    /// Adds a capability.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Capability, EngineTarget};
    /// assert!(EngineTarget::host().with(Capability::COMBINE).has(Capability::COMBINE));
    /// ```
    #[must_use = "use the returned target: `let target = target.with(capability);`"]
    pub fn with(mut self, capability: Capability) -> Self {
        self.capabilities.push(capability);
        self
    }

    /// Whether the engine has a capability.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Capability, EngineTarget};
    /// assert!(!EngineTarget::host().has(Capability::new("example.fft")));
    /// ```
    #[inline]
    pub fn has(&self, capability: Capability) -> bool {
        self.capabilities.contains(&capability)
    }

    /// The placement of operands and outputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{EngineTarget, Placement};
    /// assert_eq!(EngineTarget::host().placement(), Placement::Host);
    /// ```
    #[inline]
    pub fn placement(&self) -> Placement {
        match self.domain {
            None => Placement::Host,
            Some(_) => Placement::Device,
        }
    }

    /// The device domain, or `None` for a host target.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_core::engine::EngineTarget::host().domain(), None);
    /// ```
    #[inline]
    pub fn domain(&self) -> Option<Domain> {
        self.domain
    }

    /// Whether this is a host target.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(tenferro_core::engine::EngineTarget::host().is_host());
    /// ```
    #[inline]
    pub fn is_host(&self) -> bool {
        self.domain.is_none()
    }

    #[inline]
    pub(crate) fn can_combine(&self) -> bool {
        self.is_host() || self.has(Capability::COMBINE)
    }
}

/// The backend part of an engine. The defaults describe a host backend.
///
/// An engine calls [`allocate`](Self::allocate), [`combine`](Self::combine),
/// [`upload`](Self::upload), [`download`](Self::download) and
/// [`copy_from`](Self::copy_from) only while it is usable. After an ordinary error it stays usable (E5). Two outcomes break it:
/// a panic, and [`Error::EngineBroken`], which a backend returns when it cannot
/// prove the completion of work that it issued.
///
/// Kernels borrow the backend exclusively through
/// [`Execution::device_mut`]. Its unsafe code may rely on being the backend
/// whose domain the entry validated only if safe code cannot put another value
/// in its place (K3a). Such a type therefore has no public constructor: its
/// crate builds the [`Engine`] itself and never hands out a value of the type.
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::{Device, Engine};
/// struct Host;
/// impl Device for Host {}
/// assert!(Engine::new(Host).target().is_host());
/// ```
pub trait Device: Any {
    /// Describes the backend. The engine asks once, when it is created.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::Device;
    /// struct Host;
    /// impl Device for Host {}
    /// assert!(Host.target().is_host());
    /// ```
    fn target(&self) -> EngineTarget {
        EngineTarget::host()
    }

    /// Allocates uninitialised memory in this device's domain: writable,
    /// aligned for every element type, and reachable through nothing else. The
    /// engine refuses memory that says otherwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Device, op::Error};
    /// struct Host;
    /// impl Device for Host {}
    /// assert!(matches!(Host.allocate(8), Err(Error::Unsupported)));
    /// ```
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] unless the backend has device memory,
    /// and the backend's error when it is exhausted.
    fn allocate(&mut self, bytes: usize) -> Result<Box<dyn DeviceMemory>, Error> {
        let _ = bytes;
        Err(Error::Unsupported)
    }

    /// Enqueues `y = alpha * x + beta * y`, or a copy for
    /// [`TargetMode::Overwrite`], and finishes `y` with `token` (K4). It is
    /// called only with [`Capability::COMBINE`]. With `conj`, the complex
    /// conjugate of `x` takes the place of `x`; it is set only for complex
    /// dtypes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{
    ///     engine::Device,
    ///     op::Error,
    ///     target::{SubmissionToken, Target, TargetMode},
    ///     tensor::View,
    /// };
    /// fn copy(
    ///     device: &mut impl Device,
    ///     x: View<'_>,
    ///     y: &mut Target<'_>,
    ///     token: SubmissionToken,
    /// ) -> Result<(), Error> {
    ///     device.combine(x, false, y, TargetMode::Overwrite, token)
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] unless the backend overrides it, and the
    /// backend's error if the update cannot be enqueued.
    fn combine(
        &mut self,
        x: View<'_>,
        conj: bool,
        y: &mut Target<'_>,
        mode: TargetMode,
        token: SubmissionToken,
    ) -> Result<(), Error> {
        let _ = (x, conj, y, mode, token);
        Err(Error::Unsupported)
    }

    /// Copies `bytes`, the elements of the compact `layout`, into new memory of
    /// this device's domain, for [`Tensor::to_device`]. The memory obeys the
    /// rules of [`allocate`](Self::allocate). `bytes` is never empty.
    ///
    /// The copy may still be queued on return. But `bytes` belongs to the
    /// caller, who may change it at once: queued work must read a staging copy
    /// (S4).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{
    ///     engine::Device, layout::Layout, op::Error, storage::DeviceMemory,
    ///     tensor::{DType, Tensor},
    /// };
    /// struct Gpu { /* stream */ }
    /// # fn enqueue_copy(_: &[u8]) -> Result<Box<dyn DeviceMemory>, Error> { Err(Error::Unsupported) }
    /// impl Device for Gpu {
    ///     fn upload(&mut self, bytes: &[u8], layout: Layout, dtype: DType) -> Result<Tensor, Error> {
    ///         let memory = enqueue_copy(bytes)?;
    ///         // SAFETY: the stream orders the copy, which fills the memory,
    ///         // before any later use.
    ///         let tensor = unsafe { Tensor::from_device(layout, dtype, memory) };
    ///         tensor.map_err(|(error, _)| error.into())
    ///     }
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] unless the backend overrides it, and the
    /// backend's error if the copy cannot be enqueued.
    fn upload(&mut self, bytes: &[u8], layout: Layout, dtype: DType) -> Result<Tensor, Error> {
        let _ = (bytes, layout, dtype);
        Err(Error::Unsupported)
    }

    /// Copies the elements of `x`, which are contiguous, to the host, for
    /// [`Tensor::to_host`]. On return all of them are there and `y` is
    /// finished, because a host tensor has no pending work (S4). `x` is never
    /// empty.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, HostBytes}, op::Error, tensor::View};
    /// struct Gpu { /* stream */ }
    /// # fn copy_and_wait(_: View<'_>, _: &mut [std::mem::MaybeUninit<u8>]) -> Result<(), Error> { Ok(()) }
    /// impl Device for Gpu {
    ///     fn download(&mut self, x: View<'_>, mut y: HostBytes<'_>) -> Result<(), Error> {
    ///         copy_and_wait(x, y.as_mut_slice())?;
    ///         // SAFETY: the copy is complete and wrote every byte.
    ///         unsafe { y.finish() };
    ///         Ok(())
    ///     }
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] unless the backend overrides it, and the
    /// backend's error if the copy fails.
    fn download(&mut self, x: View<'_>, y: HostBytes<'_>) -> Result<(), Error> {
        let _ = (x, y);
        Err(Error::Unsupported)
    }

    /// Copies the elements of `x`, which are contiguous, from the domain of
    /// `source` into new memory of this device's domain, for
    /// [`Tensor::to_engine`]. The result is compact, and its memory obeys the
    /// rules of [`allocate`](Self::allocate). `x` is never empty.
    ///
    /// The copy may still be queued on return. The backend orders it after all
    /// earlier work of `source` and before all later work of both devices, so
    /// that either allocation may be dropped at once (S4). If it cannot prove
    /// this, it returns [`Error::EngineBroken`], which breaks both engines.
    ///
    /// `source` may be any backend; one that this device cannot copy from is
    /// [`Error::Unsupported`].
    ///
    /// # Examples
    ///
    /// ```
    /// use std::any::Any;
    /// use tenferro_core::{engine::Device, op::Error, tensor::{Tensor, View}};
    /// struct Gpu { /* stream */ }
    /// # fn enqueue_copy(_: &mut Gpu, _: &mut Gpu, _: View<'_>) -> Result<Tensor, Error> { Err(Error::Unsupported) }
    /// impl Device for Gpu {
    ///     fn copy_from(&mut self, source: &mut dyn Device, x: View<'_>) -> Result<Tensor, Error> {
    ///         let source: &mut dyn Any = source;
    ///         let source = source.downcast_mut::<Gpu>().ok_or(Error::Unsupported)?;
    ///         enqueue_copy(self, source, x)
    ///     }
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] unless the backend overrides it, and the
    /// backend's error if the copy cannot be enqueued.
    fn copy_from(&mut self, source: &mut dyn Device, x: View<'_>) -> Result<Tensor, Error> {
        let _ = (source, x);
        Err(Error::Unsupported)
    }

    /// Runs the host combine kernel with this backend's execution token (E1, K4).
    ///
    /// The default lends the serial token, so a backend without a CPU pool runs
    /// on the calling thread. A backend that owns a pool lends its team here, as
    /// it does for kernels, with its own exec token (`Exec`).
    ///
    /// # Errors
    /// Returns the errors of the combine kernel, such as [`Error::Shape`] or a
    /// coefficient the output dtype cannot represent, and the backend's error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// let mut engine = Engine::new(Host);
    /// assert!(engine.recover().is_ok());
    /// ```
    fn host_combine(
        &mut self,
        x: View<'_>,
        conj: bool,
        y: &mut Target<'_>,
        mode: TargetMode,
    ) -> Result<(), Error> {
        combine::host(x, conj, y, mode, Exec::serial())
    }

    /// Lends this backend's host execution token to a core-side host helper.
    ///
    /// The default runs on the calling thread. A backend that owns a pool lends
    /// its team here, as it does for kernels.
    ///
    /// # Errors
    /// Returns the backend's error, such as [`Error::Lanes`] on an engine that
    /// was kept after its lane ended.
    #[doc(hidden)]
    fn with_host_exec(&mut self, f: &mut dyn FnMut(Exec<'_>)) -> Result<(), Error> {
        f(Exec::serial());
        Ok(())
    }

    /// Runs the shared host combine kernel with a caller-supplied execution
    /// token (K4), for a backend that lends its own.
    ///
    /// # Errors
    /// Returns the errors of the combine kernel, such as [`Error::Shape`] or a
    /// coefficient the output dtype cannot represent.
    ///
    /// # Examples
    ///
    /// ```
    /// use strided_basic::Exec;
    /// use tenferro_core::{
    ///     engine::{Device, Engine},
    ///     op::{apply, Call, Error, Meta, Metas, Op, Operand, Shapes},
    ///     target::TargetMode,
    ///     tensor::Tensor,
    /// };
    /// struct Host;
    /// impl Device for Host {}
    /// #[derive(Debug)]
    /// struct Copy;
    /// impl Op for Copy {
    ///     fn infer(&self, _: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<(), Error> {
    ///         y.push(x[0].clone());
    ///         Ok(())
    ///     }
    ///     fn run(&self, call: Call<'_>) -> Result<(), Error> {
    ///         let (_, x, y) = call.open(self)?;
    ///         let ([Operand::Read { view, conj }], [y]) = (x, y) else { return Err(Error::Shape) };
    ///         Host::combine_host(*view, *conj, y, TargetMode::Overwrite, Exec::serial())
    ///     }
    /// }
    /// let x = Tensor::new([2], &[1.0, 2.0])?;
    /// let y = apply(&Copy, &mut Engine::new(Host), [&x])?;
    /// assert_eq!(y.map()?.host::<f64>()?.data(), &[1.0, 2.0]);
    /// # Ok::<(), Error>(())
    /// ```
    fn combine_host(
        x: View<'_>,
        conj: bool,
        y: &mut Target<'_>,
        mode: TargetMode,
        exec: Exec<'_>,
    ) -> Result<(), Error>
    where
        Self: Sized,
    {
        combine::host(x, conj, y, mode, exec)
    }

    /// Proves the completion of all work that can reach quarantined memory and
    /// releases it, without replacing domain, stream or context (E5a).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::Device;
    /// struct Host;
    /// impl Device for Host {}
    /// assert!(Host.recover().is_ok());
    /// ```
    ///
    /// # Errors
    /// Returns the reason when completion cannot be proven or the backend no
    /// longer accepts submissions; it becomes part of
    /// [`Error::RecoveryFailed`].
    fn recover(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// What the entry and kernels moved besides the results themselves.
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::{Device, Engine, Usage};
/// struct Host;
/// impl Device for Host {}
/// assert_eq!(Engine::new(Host).usage(), Usage::default());
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    /// Input elements that kernels rearranged with
    /// [`Execution::count_packed`].
    pub packed: u64,
    /// Result elements staged for a later copy or combine (K4, O3).
    pub staged: u64,
    /// Largest scratch request in bytes.
    pub scratch_bytes: usize,
}

impl Usage {
    /// This together with what a lane did.
    pub(crate) fn and(self, lane: Self) -> Self {
        Self {
            packed: self.packed + lane.packed,
            staged: self.staged + lane.staged,
            scratch_bytes: self.scratch_bytes.max(lane.scratch_bytes),
        }
    }
}

/// What the caches of an engine keep for reuse now.
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::{CacheUsage, Device, Engine};
/// struct Host;
/// impl Device for Host {}
/// assert_eq!(Engine::new(Host).cache_usage(), CacheUsage::default());
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheUsage {
    /// Idle blocks of the host pool.
    pub pool_blocks: usize,
    /// Payload bytes of those blocks.
    pub pool_bytes: usize,
    /// Payload bytes of the scratch buffers, with those kept for lanes (E4).
    pub scratch_bytes: usize,
    /// Immutable plans. The cache cannot know the size of a plan.
    pub plans: usize,
    /// Leased plans, idle or in use.
    pub leases: usize,
}

/// The right to execute, with the resources it needs: one concrete type for
/// every backend. `&mut Engine` is the only lock (E2).
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::{Device, Engine};
/// struct Host;
/// impl Device for Host {}
/// let mut engine = Engine::new(Host);
/// assert!(engine.recover().is_ok());
/// ```
pub struct Engine {
    device: Erased<Box<dyn Device>>,
    target: EngineTarget,
    pool: HostPool,
    broken: Option<String>,
    /// Where the lane of this engine sees that it is broken (E5).
    lane: Option<LaneBroken>,
    plans: Plans,
    shared_plans: bool,
    leases: Leases,
    scratch: Scratch,
    usage: Usage,
}

/// Why the engine of a lane is broken, if it is. The lane reads it here and not
/// from the engine in its place, because `f` can exchange that one (E4).
pub(crate) type LaneBroken = Rc<RefCell<Option<String>>>;

/// The parts of a host engine that a split borrows side by side (E4).
pub(crate) struct LaneParts<'a> {
    pub(crate) device: &'a mut Erased<Box<dyn Device>>,
    pub(crate) pool: &'a HostPool,
    pub(crate) plans: &'a Plans,
    pub(crate) leases: &'a Leases,
    pub(crate) scratch: &'a mut Scratch,
    pub(crate) usage: &'a mut Usage,
}

impl Engine {
    /// Creates an engine with private caches.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// let _ = Engine::new(Host);
    /// ```
    pub fn new(device: impl Device) -> Self {
        Self {
            target: device.target(),
            device: Erased::device(device),
            pool: HostPool::new(DEFAULT_POOL_BYTES),
            broken: None,
            lane: None,
            plans: Plans::new(PlanCache::new(DEFAULT_PLANS)),
            shared_plans: false,
            leases: Leases::new(DEFAULT_LEASES),
            scratch: Scratch::default(),
            usage: Usage::default(),
        }
    }

    /// The engine of one lane (E4). Its plan cache belongs to the split
    /// engine, so a recovery of the lane keeps it.
    pub(crate) fn for_lane(
        device: impl Device,
        pool: HostPool,
        plans: Plans,
        leases: Leases,
        scratch: Scratch,
        lane: LaneBroken,
    ) -> Self {
        Self {
            target: device.target(),
            device: Erased::device(device),
            pool,
            broken: None,
            lane: Some(lane),
            plans,
            shared_plans: true,
            leases,
            scratch,
            usage: Usage::default(),
        }
    }

    /// What a lane leaves behind.
    pub(crate) fn into_lane(self) -> (Scratch, Usage, Option<String>) {
        (self.scratch, self.usage, self.broken)
    }

    pub(crate) fn lane_parts(&mut self) -> LaneParts<'_> {
        LaneParts {
            device: &mut self.device,
            pool: &self.pool,
            plans: &self.plans,
            leases: &self.leases,
            scratch: &mut self.scratch,
            usage: &mut self.usage,
        }
    }

    /// Uses the caller's pool for host outputs.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, Engine}, storage::HostPool};
    /// struct Host;
    /// impl Device for Host {}
    /// let _ = Engine::new(Host).with_host_pool(HostPool::new(1 << 30));
    /// ```
    #[must_use = "use the returned engine: `let engine = engine.with_host_pool(pool);`"]
    pub fn with_host_pool(mut self, pool: HostPool) -> Self {
        self.pool = pool;
        self
    }

    /// Shares a cache of immutable plans with other engines. Recovery keeps a
    /// shared cache.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine, PlanCache};
    /// struct Host;
    /// impl Device for Host {}
    /// let _ = Engine::new(Host).with_plan_cache(PlanCache::new(8));
    /// ```
    #[must_use = "use the returned engine: `let engine = engine.with_plan_cache(plans);`"]
    pub fn with_plan_cache(mut self, plans: PlanCache) -> Self {
        self.plans = Plans::new(plans);
        self.shared_plans = true;
        self
    }

    /// Keeps at most `limit` leased plans for reuse.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// let _ = Engine::new(Host).with_lease_limit(1);
    /// ```
    #[must_use = "use the returned engine: `let engine = engine.with_lease_limit(limit);`"]
    pub fn with_lease_limit(mut self, limit: usize) -> Self {
        self.leases = Leases::new(limit);
        self
    }

    /// Placement, domain and capabilities for support decisions.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// assert!(Engine::new(Host).target().is_host());
    /// ```
    #[inline]
    pub fn target(&self) -> &EngineTarget {
        &self.target
    }

    /// The backend of a host engine, if it is a `D`. That of a device is lent
    /// only to a running call, by [`Execution::device`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// assert!(Engine::new(Host).host_device::<Host>().is_some());
    /// ```
    pub fn host_device<D: Device>(&self) -> Option<&D> {
        self.device.downcast_ref().filter(|_| self.target.is_host())
    }

    /// The host pool of this engine.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// assert_eq!(Engine::new(Host).host_pool().stats().allocations, 0);
    /// ```
    pub fn host_pool(&self) -> &HostPool {
        &self.pool
    }

    /// The cache of immutable plans.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// assert_eq!(Engine::new(Host).plan_cache().stats().cached, 0);
    /// ```
    pub fn plan_cache(&self) -> &PlanCache {
        &self.plans.cache
    }

    /// Counters of the leased plans.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// assert_eq!(Engine::new(Host).lease_stats().misses, 0);
    /// ```
    pub fn lease_stats(&self) -> CacheStats {
        self.leases.stats()
    }

    /// Packing, staging and scratch since the engine was created.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// assert_eq!(Engine::new(Host).usage().staged, 0);
    /// ```
    pub fn usage(&self) -> Usage {
        self.usage
    }

    /// What the pool, the scratch and the plan caches keep now.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// assert_eq!(Engine::new(Host).cache_usage().pool_bytes, 0);
    /// ```
    pub fn cache_usage(&self) -> CacheUsage {
        let pool = self.pool.stats();
        CacheUsage {
            pool_blocks: pool.idle_blocks,
            pool_bytes: pool.idle_bytes,
            scratch_bytes: self.scratch.kept(),
            plans: self.plans.cache.stats().cached,
            leases: self.leases.stats().cached,
        }
    }

    /// Frees pooled buffers, scratch, leased plans and the private plan cache.
    /// A plan cache given with [`Self::with_plan_cache`] stays; its own
    /// [`PlanCache::clear`] empties it for every engine that shares it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{CacheUsage, Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// let mut engine = Engine::new(Host);
    /// engine.clear_caches();
    /// assert_eq!(engine.cache_usage(), CacheUsage::default());
    /// ```
    pub fn clear_caches(&mut self) {
        self.pool.clear();
        self.scratch = Scratch::default();
        self.leases.clear();
        self.plans.forget();
        if !self.shared_plans {
            self.plans.cache.clear();
        }
    }

    /// Makes a broken engine usable again (E5a). It discards scratch, pooled
    /// buffers, leased plans and the private plan cache, and keeps the device
    /// and a shared plan cache. On a usable engine it does nothing.
    ///
    /// # Errors
    /// Returns [`Error::RecoveryFailed`] if the backend cannot recover. The
    /// engine then stays broken with its original cause.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Engine};
    /// struct Host;
    /// impl Device for Host {}
    /// Engine::new(Host).recover()?;
    /// # Ok::<(), tenferro_core::op::Error>(())
    /// ```
    pub fn recover(&mut self) -> Result<(), Error> {
        let Some(cause) = &self.broken else {
            return Ok(());
        };
        if let Err(reason) = self.device.get_mut().recover() {
            return Err(Error::RecoveryFailed {
                cause: cause.clone(),
                reason,
            });
        }
        self.clear_caches();
        self.broken = None;
        if let Some(lane) = &self.lane {
            lane.replace(None);
        }
        Ok(())
    }

    /// Records the first cause and returns the error for it (E5).
    #[cold]
    pub(crate) fn break_with(&mut self, cause: String) -> Error {
        let cause = self.broken.get_or_insert(cause);
        if let Some(lane) = &self.lane {
            lane.replace(Some(cause.clone()));
        }
        Error::EngineBroken(cause.clone())
    }

    #[inline]
    pub(crate) fn check_usable(&self) -> Result<(), Error> {
        match &self.broken {
            None => Ok(()),
            Some(cause) => Err(Error::EngineBroken(cause.clone())),
        }
    }

    /// S4, S5: memory that this engine may use now, wherever it is an operand
    /// or a destination.
    #[inline]
    pub(crate) fn check_access(&self, tensor: &Tensor) -> Result<(), Error> {
        match (tensor.storage(), self.target.domain) {
            (Storage::Host(_), None) => {
                // S6: an operand must be readable before a kernel sees it.
                tensor.map()?;
                Ok(())
            }
            // Only an op that names the payload's type accepts it.
            (Storage::External(_), _) => Ok(()),
            (Storage::Device(block), Some(domain)) => block.check_usable(domain),
            _ => Err(Error::Placement),
        }
    }

    /// Uninitialised storage for `count` elements where this engine executes.
    ///
    /// `first_touch_depth` is the contraction reduction depth when the output
    /// belongs to a contraction op, and `None` for every other op.
    #[inline]
    pub(crate) fn allocate(
        &mut self,
        dtype: DType,
        count: usize,
        first_touch_depth: Option<usize>,
    ) -> Result<Storage, Error> {
        let Some(domain) = self.target.domain else {
            let mut block = Native::uninit_mut(dtype, count, &mut self.pool)?;
            if let Some(depth) = first_touch_depth {
                if let Some(bytes) = block.fresh_bytes_mut() {
                    if crate::storage::first_touch::eligible(bytes.len(), depth) {
                        self.on_device(|device| {
                            device.with_host_exec(&mut |mut exec| {
                                crate::storage::first_touch::touch(bytes, &mut exec, depth);
                            })
                        })?;
                    }
                }
            }
            return Ok(Storage::Host(block));
        };
        let size = dtype.size().ok_or(Error::Unsupported)?;
        let bytes = size.checked_mul(count).ok_or(Error::Unsupported)?;
        let memory = self.on_device(|device| device.allocate(bytes))?;
        let block = DeviceBlock::new(memory, count, size).map_err(|(error, _)| error)?;
        block.check_usable(domain)?;
        let storage = Storage::Device(block);
        // K3b: an output is written, so it obeys the rule for destinations.
        storage.check_writable()?;
        Ok(storage)
    }

    /// Calls the backend outside a kernel. A panic breaks the engine, and so
    /// does completion that the backend cannot prove (E5).
    pub(crate) fn on_device<T>(
        &mut self,
        call: impl FnOnce(&mut dyn Device) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let device = self.device.get_mut();
        match catch_unwind(AssertUnwindSafe(|| call(device))) {
            Ok(Err(Error::EngineBroken(cause))) => Err(self.break_with(cause)),
            Ok(result) => result,
            Err(panic) => Err(self.break_with(panic_cause(panic))),
        }
    }

    /// Calls the backends of two engines outside a kernel. What breaks one of
    /// them breaks both, because neither can tell whether the other one still
    /// reaches its memory (S5, E5).
    ///
    /// K3a: the callee sees one backend besides itself. It cannot exchange that
    /// for another one: ops and backends are `'static`, so safe code cannot
    /// carry this borrow to where a second backend is borrowed.
    pub(crate) fn on_devices<T>(
        source: &mut Self,
        destination: &mut Self,
        call: impl FnOnce(&mut dyn Device, &mut dyn Device) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let result = destination.on_device(|to| {
            // The panic of the callee breaks the destination here and the
            // source below.
            call(source.device.get_mut(), to)
        });
        if let Err(Error::EngineBroken(cause)) = &result {
            source.break_with(cause.clone());
        }
        result
    }

    /// Host memory of this engine's pool for a transfer.
    pub(crate) fn allocate_host(&mut self, dtype: DType, count: usize) -> Result<Storage, Error> {
        let block = Native::uninit_mut(dtype, count, &mut self.pool)?;
        Ok(Storage::Host(block))
    }

    pub(crate) fn count_packed(&mut self, elements: usize) {
        self.usage.packed += elements as u64;
    }

    /// K4: the one combine kernel, for the op and for staged results.
    pub(crate) fn combine(
        &mut self,
        x: View<'_>,
        conj: bool,
        y: &mut Target<'_>,
        mode: TargetMode,
    ) -> Result<(), Error> {
        if self.target.is_host() {
            return self.on_device(|device| device.host_combine(x, conj, y, mode));
        }
        let conj = conj && matches!(x.dtype(), DType::C32 | DType::C64);
        let token = self.token(y)?;
        self.on_device(|device| device.combine(x, conj, y, mode, token))
    }

    pub(crate) fn count_staged(&mut self, elements: usize) {
        self.usage.staged += elements as u64;
    }

    fn token(&mut self, target: &mut Target<'_>) -> Result<SubmissionToken, Error> {
        self.check_usable()?;
        let domain = self.target.domain.ok_or(Error::Placement)?;
        if target.domain() != Some(domain) {
            return Err(Error::Placement);
        }
        Ok(target.submit())
    }
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("target", &self.target)
            .field("broken", &self.broken)
            .field("pool", &self.pool)
            .field("plans", &self.plans.cache)
            .field("usage", &self.usage)
            .finish_non_exhaustive()
    }
}

/// The engine as a kernel sees it. It cannot be replaced, so the validated
/// engine stays the one that executes and publishes (K3a).
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::Execution;
/// fn uses_execution(_: Execution<'_>) {}
/// ```
///
/// ```compile_fail,E0616
/// use tenferro_core::engine::{Engine, Execution};
/// fn redirect<'a>(mut e: Execution<'a>, other: &'a mut Engine) { e.0 = other; }
/// ```
pub struct Execution<'a>(pub(crate) &'a mut Engine);

impl Execution<'_> {
    /// The backend, if it is a `D`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Execution};
    /// struct Host;
    /// impl Device for Host {}
    /// fn is_host(e: &Execution<'_>) -> bool { e.device::<Host>().is_some() }
    /// ```
    #[inline]
    pub fn device<D: Device>(&self) -> Option<&D> {
        self.0.device.downcast_ref()
    }

    /// The backend for exclusive use, if it is a `D`: the right to submit
    /// belongs to the call that runs (E2).
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::{Device, Execution};
    /// struct Gpu { launches: usize }
    /// impl Device for Gpu {}
    /// fn count_launch(e: &mut Execution<'_>) {
    ///     if let Some(gpu) = e.device_mut::<Gpu>() {
    ///         gpu.launches += 1;
    ///     }
    /// }
    /// ```
    #[inline]
    pub fn device_mut<D: Device>(&mut self) -> Option<&mut D> {
        self.0.device.downcast_mut()
    }

    /// The backend for exclusive use together with the plans of the engine, so
    /// that a plan can be made on the device.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, Execution, Lease}, op::Error};
    /// struct Gpu { plans: usize }
    /// impl Device for Gpu {}
    /// struct VendorPlan(usize);
    /// fn plan(e: &mut Execution<'_>, n: usize) -> Result<Lease<VendorPlan>, Error> {
    ///     let (gpu, mut plans) = e.device_and_plans::<Gpu>().ok_or(Error::Unsupported)?;
    ///     plans.lease(n, || {
    ///         gpu.plans += 1;
    ///         Ok(VendorPlan(gpu.plans))
    ///     })
    /// }
    /// ```
    pub fn device_and_plans<D: Device>(&mut self) -> Option<(&mut D, PlanAccess<'_>)> {
        let engine = &mut *self.0;
        let plans = PlanAccess {
            plans: &mut engine.plans,
            leases: &mut engine.leases,
        };
        Some((engine.device.downcast_mut()?, plans))
    }

    /// The backend for exclusive use together with the scratch of the engine,
    /// so that a kernel can use both at once.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Device, Execution}, op::Error};
    /// struct Host { calls: usize }
    /// impl Device for Host {}
    /// fn kernel(e: &mut Execution<'_>) -> Result<(), Error> {
    ///     let (host, mut work) = e.device_and_workspace::<Host>().ok_or(Error::Unsupported)?;
    ///     work.scratch(4, 0.0_f64)?.fill(1.0);
    ///     host.calls += 1;
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub fn device_and_workspace<D: Device>(&mut self) -> Option<(&mut D, Workspace<'_>)> {
        let engine = &mut *self.0;
        let workspace = Workspace {
            scratch: &mut engine.scratch,
            usage: &mut engine.usage,
        };
        Some((engine.device.downcast_mut()?, workspace))
    }

    /// Allocates uninitialised device memory for the kernel's own use, such as
    /// a packed operand.
    ///
    /// The kernel may drop it as soon as the work that uses it is submitted:
    /// the memory is released in the order of the stream (S3). It never becomes
    /// a tensor.
    ///
    /// # Errors
    /// Returns [`Error::Placement`] on a host engine, and the errors of
    /// [`Device::allocate`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{DeviceScratch, Execution}, op::Error};
    /// fn packed(e: &mut Execution<'_>, elements: usize) -> Result<DeviceScratch, Error> {
    ///     e.device_scratch(elements * size_of::<f64>())
    /// }
    /// ```
    pub fn device_scratch(&mut self, bytes: usize) -> Result<DeviceScratch, Error> {
        self.0.check_usable()?;
        if self.0.target.is_host() {
            return Err(Error::Placement);
        }
        // Whole elements of the largest alignment serve every element type.
        let count = bytes.div_ceil(16);
        let storage = self.0.allocate(DType::C64, count, None)?;
        let usage = &mut self.0.usage;
        usage.scratch_bytes = usage.scratch_bytes.max(bytes);
        Ok(DeviceScratch { storage, bytes })
    }

    /// Runs another op through the public entry (K3a). Operands of the
    /// current call are passed by their [`View`]s.
    ///
    /// # Errors
    /// Returns [`Error::EngineBroken`] if the nested kernel panics; the current
    /// call then fails with it as well. Otherwise as for [`op::apply`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::{Error, Op}, tensor::{Tensor, View}};
    /// fn nested(e: &mut Execution<'_>, op: &impl Op, x: View<'_>) -> Result<Tensor, Error> {
    ///     e.apply(op, [x])
    /// }
    /// ```
    pub fn apply<'x, I>(&mut self, op: &impl Op, inputs: I) -> Result<Tensor, Error>
    where
        I: IntoIterator<Item: Into<Input<'x>>>,
    {
        op::apply(op, self.0, inputs)
    }

    /// Gives a deferred output its extents and storage, once (O3).
    ///
    /// # Errors
    /// Returns [`Error::Extent`] unless the output is deferred and has no
    /// storage, [`Error::Shape`] if the extents contradict the known ones, and
    /// allocation errors.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::Error, target::Target};
    /// fn three(e: &mut Execution<'_>, y: &mut Target<'_>) -> Result<(), Error> {
    ///     e.allocate(y, &[3])?;
    ///     y.acquire_fresh::<f64>()?.fill(0.0)
    /// }
    /// ```
    pub fn allocate(&mut self, target: &mut Target<'_>, dims: &[usize]) -> Result<(), Error> {
        target.allocate(dims, |dtype, count| self.0.allocate(dtype, count, None))
    }

    /// Creates the token for work that will fill a device target (K2). It
    /// starts a new acquisition; an earlier token no longer finishes it.
    ///
    /// # Errors
    /// Returns [`Error::Placement`] unless the target is memory of this
    /// engine's device, and [`Error::EngineBroken`] on a broken engine.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::Error, target::{SubmissionToken, Target}};
    /// fn token(e: &mut Execution<'_>, y: &mut Target<'_>) -> Result<SubmissionToken, Error> {
    ///     e.submission_token(y)
    /// }
    /// ```
    pub fn submission_token(&mut self, target: &mut Target<'_>) -> Result<SubmissionToken, Error> {
        self.0.token(target)
    }

    /// Breaks the engine because the completion of issued device work cannot
    /// be proven (E5), and returns the error to propagate. The first cause is
    /// kept.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::Error};
    /// fn lost(e: &mut Execution<'_>) -> Result<(), Error> {
    ///     Err(e.completion_unproven("event query failed"))
    /// }
    /// ```
    pub fn completion_unproven(&mut self, cause: impl Into<String>) -> Error {
        self.0.break_with(cause.into())
    }

    /// Finds an immutable plan by key or makes it (E3). The cache is not
    /// locked while `make` or the kernel runs.
    ///
    /// # Errors
    /// Returns the error of `make`, such as [`Error::Unsupported`], when no plan
    /// is cached.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tenferro_core::{engine::Execution, op::Error};
    /// fn plan(e: &mut Execution<'_>, n: usize) -> Result<Arc<Vec<f64>>, Error> {
    ///     e.plan(("window", n), || Ok(Arc::new(vec![1.0; n])))
    /// }
    /// ```
    #[inline]
    pub fn plan<K: PlanKey, P: Any + Send + Sync>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<Arc<P>, Error>,
    ) -> Result<Arc<P>, Error> {
        self.0.plans.get(key, make)
    }

    /// Finds or makes a plan as [`plan`](Self::plan) does, and lends it
    /// together with the scratch of the engine.
    ///
    /// A plan that the engine used last is not even counted, so this is the
    /// cheaper call for a kernel that needs the plan only while it runs.
    ///
    /// # Errors
    /// Returns the error of `make`, such as [`Error::Unsupported`] for a length
    /// that the plan library cannot handle. A failed plan is not cached.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tenferro_core::{engine::Execution, op::Error};
    /// fn kernel(e: &mut Execution<'_>, n: usize) -> Result<(), Error> {
    ///     let make = || Ok(Arc::new(vec![0.5; n]));
    ///     let (window, mut work) = e.plan_with_workspace(("window", n), make)?;
    ///     work.scratch(n, 0.0)?.copy_from_slice(&window);
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub fn plan_with_workspace<K: PlanKey, P: Any + Send + Sync>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<Arc<P>, Error>,
    ) -> Result<(PlanRef<'_, P>, Workspace<'_>), Error> {
        let engine = &mut *self.0;
        let plan = engine.plans.lend(key, make)?;
        let workspace = Workspace {
            scratch: &mut engine.scratch,
            usage: &mut engine.usage,
        };
        Ok((plan, workspace))
    }

    /// Takes exclusive use of a mutable vendor plan, or makes another one if
    /// all with this key are in use (E3).
    ///
    /// # Errors
    /// Returns the error of `make`, such as [`Error::Unsupported`], when no idle
    /// plan is cached.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Execution, Lease}, op::Error};
    /// fn work_area(e: &mut Execution<'_>) -> Result<Lease<Vec<u8>>, Error> {
    ///     e.lease(1024_usize, || Ok(vec![0; 1024]))
    /// }
    /// ```
    pub fn lease<K: PlanKey, P: Send + 'static>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<P, Error>,
    ) -> Result<Lease<P>, Error> {
        self.0.leases.lease(key, make)
    }

    /// Adds input elements that the kernel rearranged to
    /// [`Usage::packed`].
    ///
    /// # Examples
    ///
    /// ```
    /// fn note(e: &mut tenferro_core::engine::Execution<'_>) { e.count_packed(16); }
    /// ```
    #[inline]
    pub fn count_packed(&mut self, elements: usize) {
        self.0.usage.packed += elements as u64;
    }

    /// Borrows reusable, initialised scratch. New elements are `value`, others
    /// keep what the last user left.
    ///
    /// # Errors
    /// Returns [`TensorError::HostAllocation`](crate::tensor::TensorError::HostAllocation)
    /// if the request is larger than
    /// the address space or memory is exhausted. The engine stays usable and
    /// keeps the scratch it has.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::Error};
    /// fn scratch(e: &mut Execution<'_>) -> Result<usize, Error> {
    ///     Ok(e.scratch(2, 0_u32)?.len())
    /// }
    /// ```
    #[inline]
    pub fn scratch<T: Copy + Send + 'static>(
        &mut self,
        len: usize,
        value: T,
    ) -> Result<&mut [T], Error> {
        let engine = &mut *self.0;
        engine.scratch.typed(&mut engine.usage, len, value)
    }

    /// Borrows reusable scratch of `len` bytes, aligned to 64 bytes, for a
    /// provider that takes raw memory. It holds no values: whoever uses it
    /// writes a byte before reading it (S6). It is separate from the buffers of
    /// [`scratch`](Self::scratch).
    ///
    /// # Errors
    /// Returns [`TensorError::HostAllocation`](crate::tensor::TensorError::HostAllocation)
    /// as [`scratch`](Self::scratch) does.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Execution, op::Error};
    /// fn sum(e: &mut Execution<'_>) -> Result<u8, Error> {
    ///     let bytes = e.byte_scratch(3)?;
    ///     Ok(bytes.iter_mut().map(|byte| *byte.write(2)).sum())
    /// }
    /// ```
    ///
    /// The borrow ends before the next use of the engine:
    ///
    /// ```compile_fail,E0499
    /// use tenferro_core::{engine::Execution, op::Error};
    /// fn two(e: &mut Execution<'_>) -> Result<(), Error> {
    ///     let first = e.byte_scratch(8)?;
    ///     let second = e.byte_scratch(8)?;
    ///     first[0] = second[0];
    ///     Ok(())
    /// }
    /// ```
    #[inline]
    pub fn byte_scratch(&mut self, len: usize) -> Result<&mut [MaybeUninit<u8>], Error> {
        let engine = &mut *self.0;
        engine.scratch.bytes(&mut engine.usage, len)
    }
}

impl fmt::Debug for Execution<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Execution").field(&self.0).finish()
    }
}

/// The plans of an engine while its backend is borrowed; see
/// [`Execution::device_and_plans`].
///
/// # Examples
///
/// ```
/// use tenferro_core::engine::PlanAccess;
/// fn uses_plans(_: PlanAccess<'_>) {}
/// ```
pub struct PlanAccess<'a> {
    plans: &'a mut Plans,
    leases: &'a mut Leases,
}

impl PlanAccess<'_> {
    /// As [`Execution::plan`].
    ///
    /// # Errors
    /// Returns the error of `make`, such as [`Error::Unsupported`], when no plan
    /// is cached.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use tenferro_core::{engine::PlanAccess, op::Error};
    /// fn table(plans: &mut PlanAccess<'_>, n: usize) -> Result<Arc<Vec<usize>>, Error> {
    ///     plans.plan(n, || Ok(Arc::new((0..n).collect())))
    /// }
    /// ```
    pub fn plan<K: PlanKey, P: Any + Send + Sync>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<Arc<P>, Error>,
    ) -> Result<Arc<P>, Error> {
        self.plans.get(key, make)
    }

    /// As [`Execution::lease`].
    ///
    /// # Errors
    /// Returns the error of `make`, such as [`Error::Unsupported`], when no idle
    /// plan is cached.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::{Lease, PlanAccess}, op::Error};
    /// fn work_area(plans: &mut PlanAccess<'_>) -> Result<Lease<Vec<u8>>, Error> {
    ///     plans.lease(1024_usize, || Ok(vec![0; 1024]))
    /// }
    /// ```
    pub fn lease<K: PlanKey, P: Send + 'static>(
        &mut self,
        key: K,
        make: impl FnOnce() -> Result<P, Error>,
    ) -> Result<Lease<P>, Error> {
        self.leases.lease(key, make)
    }
}

impl fmt::Debug for PlanAccess<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlanAccess")
            .field("plans", &self.plans.cache)
            .field("leases", &self.leases.stats())
            .finish()
    }
}

/// Uninitialised device memory of a kernel; see [`Execution::device_scratch`].
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::DeviceScratch, storage::DeviceMemory};
/// fn memory<M: DeviceMemory>(scratch: &DeviceScratch) -> Option<&M> { scratch.device() }
/// ```
#[must_use = "dropping the scratch releases its memory"]
pub struct DeviceScratch {
    storage: Storage,
    bytes: usize,
}

impl DeviceScratch {
    /// The device memory, if it is a backend's `M`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::DeviceScratch, storage::DeviceMemory};
    /// fn is_from<M: DeviceMemory>(scratch: &DeviceScratch) -> bool { scratch.device::<M>().is_some() }
    /// ```
    pub fn device<M: DeviceMemory>(&self) -> Option<&M> {
        self.storage.device()
    }

    /// The requested size in bytes. The memory may be larger.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::engine::DeviceScratch;
    /// fn holds(scratch: &DeviceScratch, elements: usize) -> bool {
    ///     scratch.byte_len() >= elements * size_of::<f64>()
    /// }
    /// ```
    pub fn byte_len(&self) -> usize {
        self.bytes
    }
}

impl fmt::Debug for DeviceScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceScratch")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// The scratch of an engine while one of its plans is lent; see
/// [`Execution::plan_with_workspace`] and
/// [`Execution::device_and_workspace`].
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::Workspace, op::Error};
/// fn zeros<'w>(work: &'w mut Workspace<'_>) -> Result<&'w mut [f64], Error> {
///     work.scratch(8, 0.0)
/// }
/// ```
pub struct Workspace<'a> {
    scratch: &'a mut Scratch,
    usage: &'a mut Usage,
}

impl Workspace<'_> {
    /// As [`Execution::scratch`].
    ///
    /// # Errors
    /// Returns [`TensorError::HostAllocation`](crate::tensor::TensorError::HostAllocation)
    /// if the request cannot be served.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Workspace, op::Error};
    /// fn length(work: &mut Workspace<'_>) -> Result<usize, Error> {
    ///     Ok(work.scratch(2, 0_u32)?.len())
    /// }
    /// ```
    #[inline]
    pub fn scratch<T: Copy + Send + 'static>(
        &mut self,
        len: usize,
        value: T,
    ) -> Result<&mut [T], Error> {
        self.scratch.typed(self.usage, len, value)
    }

    /// As [`Execution::byte_scratch`].
    ///
    /// # Errors
    /// Returns [`TensorError::HostAllocation`](crate::tensor::TensorError::HostAllocation)
    /// if the request cannot be served.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Workspace, op::Error};
    /// fn length(work: &mut Workspace<'_>) -> Result<usize, Error> {
    ///     Ok(work.byte_scratch(100)?.len())
    /// }
    /// ```
    #[inline]
    pub fn byte_scratch(&mut self, len: usize) -> Result<&mut [MaybeUninit<u8>], Error> {
        self.scratch.bytes(self.usage, len)
    }

    /// Borrows the kept byte scratch, growing it only when it holds fewer than
    /// `min_len` bytes.
    ///
    /// Unlike [`byte_scratch`](Self::byte_scratch), the returned slice exposes
    /// the whole kept buffer (a multiple of 64 bytes, at least `min_len`), so
    /// a provider that validates its own workspace can try the kept buffer
    /// first and grow only on `InsufficientWorkspace`.
    ///
    /// # Errors
    /// Returns [`TensorError::HostAllocation`](crate::tensor::TensorError::HostAllocation)
    /// if the request cannot be served.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_core::{engine::Workspace, op::Error};
    /// fn kept(work: &mut Workspace<'_>) -> Result<usize, Error> {
    ///     Ok(work.byte_scratch_at_least(0)?.len())
    /// }
    /// ```
    #[inline]
    pub fn byte_scratch_at_least(
        &mut self,
        min_len: usize,
    ) -> Result<&mut [MaybeUninit<u8>], Error> {
        self.scratch.bytes_at_least(self.usage, min_len)
    }

    /// As [`Execution::count_packed`].
    ///
    /// # Examples
    ///
    /// ```
    /// fn note(work: &mut tenferro_core::engine::Workspace<'_>) { work.count_packed(16); }
    /// ```
    #[inline]
    pub fn count_packed(&mut self, elements: usize) {
        self.usage.packed += elements as u64;
    }
}

impl fmt::Debug for Workspace<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Workspace")
            .field("scratch_bytes", &self.scratch.kept())
            .field("usage", &self.usage)
            .finish()
    }
}
