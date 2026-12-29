//! Caller-owned execution resources (E1–E5a).

use std::{any::Any, fmt, sync::Arc};

use crate::{
    combine,
    erased::Erased,
    error::Error,
    op::{self, Input, Op},
    plan::{Leases, Plans},
    storage::{DeviceBlock, DeviceMemory, Domain, HostPool, Native, Storage},
    target::{SubmissionToken, Target, TargetMode},
    tensor::{DType, Tensor, TensorError, View},
};

pub use crate::plan::{CacheStats, Lease, PlanCache, PlanKey, PlanRef};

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
    /// called only with [`Capability::COMBINE`].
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
    ///     device.combine(x, y, TargetMode::Overwrite, token)
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns [`Error::Unsupported`] unless the backend overrides it, and the
    /// backend's error if the update cannot be enqueued.
    fn combine(
        &mut self,
        x: View<'_>,
        y: &mut Target<'_>,
        mode: TargetMode,
        token: SubmissionToken,
    ) -> Result<(), Error> {
        let _ = (x, y, mode, token);
        Err(Error::Unsupported)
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
    /// Payload bytes of the scratch buffers.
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
    submission: u64,
    pool: HostPool,
    broken: Option<String>,
    plans: Plans,
    shared_plans: bool,
    leases: Leases,
    scratch: Vec<Scratch>,
    usage: Usage,
}

/// One scratch buffer, a `Vec` of its element type.
#[derive(Debug)]
struct Scratch {
    bytes: usize,
    buffer: Erased<Box<dyn Any>>,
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
            submission: 0,
            pool: HostPool::new(DEFAULT_POOL_BYTES),
            broken: None,
            plans: Plans::new(PlanCache::new(DEFAULT_PLANS)),
            shared_plans: false,
            leases: Leases::new(DEFAULT_LEASES),
            scratch: Vec::new(),
            usage: Usage::default(),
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
            scratch_bytes: self.scratch.iter().map(|scratch| scratch.bytes).sum(),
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
        self.scratch.clear();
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
        Ok(())
    }

    /// Records the first cause and returns the error for it (E5).
    #[cold]
    pub(crate) fn break_with(&mut self, cause: String) -> Error {
        Error::EngineBroken(self.broken.get_or_insert(cause).clone())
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
    #[inline]
    pub(crate) fn allocate(&mut self, dtype: DType, count: usize) -> Result<Storage, Error> {
        let Some(domain) = self.target.domain else {
            let block = Native::uninit_mut(dtype, count, &mut self.pool)?;
            return Ok(Storage::Host(block));
        };
        let size = dtype.size().ok_or(Error::Unsupported)?;
        let bytes = size.checked_mul(count).ok_or(Error::Unsupported)?;
        let memory = self.device.get_mut().allocate(bytes)?;
        let block = DeviceBlock::new(memory, count, size).map_err(|(error, _)| error)?;
        block.check_usable(domain)?;
        let storage = Storage::Device(block);
        // K3b: an output is written, so it obeys the rule for destinations.
        storage.check_writable()?;
        Ok(storage)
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
            return combine::host(x, conj, y, mode);
        }
        if conj {
            return Err(Error::Unsupported);
        }
        let token = self.token(y)?;
        self.device.get_mut().combine(x, y, mode, token)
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
        self.submission += 1;
        Ok(target.submit(domain, self.submission))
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
        target.allocate(dims, |dtype, count| self.0.allocate(dtype, count))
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
    /// Returns [`TensorError::HostAllocation`] if the request is larger than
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
    pub fn scratch<T: Copy + 'static>(&mut self, len: usize, value: T) -> Result<&mut [T], Error> {
        let engine = &mut *self.0;
        scratch(&mut engine.scratch, &mut engine.usage, len, value)
    }
}

impl fmt::Debug for Execution<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Execution").field(&self.0).finish()
    }
}

/// The scratch of an engine while one of its plans is lent; see
/// [`Execution::plan_with_workspace`].
///
/// # Examples
///
/// ```
/// use tenferro_core::{engine::Workspace, op::Error};
/// fn zeros<'w>(work: &'w mut Workspace<'_>) -> Result<&'w mut [f64], Error> {
///     work.scratch(8, 0.0)
/// }
/// ```
#[derive(Debug)]
pub struct Workspace<'a> {
    scratch: &'a mut Vec<Scratch>,
    usage: &'a mut Usage,
}

impl Workspace<'_> {
    /// As [`Execution::scratch`].
    ///
    /// # Errors
    /// Returns [`TensorError::HostAllocation`] if the request cannot be
    /// served.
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
    pub fn scratch<T: Copy + 'static>(&mut self, len: usize, value: T) -> Result<&mut [T], Error> {
        scratch(self.scratch, self.usage, len, value)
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

#[inline]
fn scratch<'a, T: Copy + 'static>(
    buffers: &'a mut Vec<Scratch>,
    usage: &mut Usage,
    len: usize,
    value: T,
) -> Result<&'a mut [T], Error> {
    let of_type = |scratch: &Scratch| scratch.buffer.is::<Vec<T>>();
    let index = match buffers.iter().position(of_type) {
        Some(index) => index,
        None => {
            buffers.push(Scratch {
                bytes: 0,
                buffer: Erased::empty_vec::<T>(),
            });
            buffers.len() - 1
        }
    };
    let scratch = &mut buffers[index];
    match scratch.buffer.downcast_mut::<Vec<T>>() {
        Some(buffer) => {
            if buffer.len() < len {
                buffer
                    .try_reserve_exact(len - buffer.len())
                    .map_err(|_| TensorError::HostAllocation)?;
                buffer.resize(len, value);
                scratch.bytes = len * size_of::<T>();
            }
            let scratch = &mut buffer[..len];
            usage.scratch_bytes = size_of_val(scratch).max(usage.scratch_bytes);
            Ok(scratch)
        }
        None => unreachable!("scratch is stored under its own type"),
    }
}
