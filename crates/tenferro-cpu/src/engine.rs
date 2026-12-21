//! The CPU execution engine: a caller-held value that owns one
//! [`threadteam::Pool`] (or none) and the workspace every operation on it
//! writes.
//!
//! tenferro never builds threads. The caller builds the pool with
//! [`Pool::builder`](crate::Pool::builder) and hands it to [`CpuEngine::new`]; a
//! [`CpuEngine::serial`] engine has no pool at all. Every operation takes the
//! engine through `&mut`, so one computation uses it at a time without run-time
//! locks. An operation starts on the calling thread with one placement token
//! minted from the engine's pool; the kernels split that token and enter the pool
//! only after a provider has chosen more than one task for it.

use std::num::NonZeroUsize;
use std::sync::Arc;

use tenferro_tensor::{AllocationDomainId, SharedTensorAllocationDomain};

use crate::buffer_pool::{BufferPool, BufferPoolStats};
use crate::contraction::ExecutionResources;
use crate::{CacheStats, CpuPlanCache, PreparedDot};

mod numa;
pub use numa::{PerNumaNodeError, PerNumaNodeOptions};

/// Typed refusals reported by a [`CpuEngine`] before an operation runs.
///
/// They reach callers as the source of a [`crate::Error::RuntimeState`].
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngineError;
///
/// assert!(CpuEngineError::Broken.to_string().contains("panic"));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CpuEngineError {
    /// An earlier operation panicked while it was using the engine.
    ///
    /// The engine's workspace may be half updated, so later operations are
    /// refused; replace the engine with a new one.
    #[error("the CPU engine is broken by an earlier panic; build a new engine")]
    Broken,
}

/// Failure returned by [`CpuEngine::try_new`] when a multi-worker [`crate::Pool`]
/// could not be reserved as a [`threadteam::Team`] within the ten-second retry
/// budget.
///
/// The error carries the pool back intact through [`Self::into_pool`] so the
/// caller can retry, reuse the pool directly, or fall back explicitly.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::{CpuEngine, Pool, TeamReservationError};
///
/// fn build_engine(pool: Pool) -> Result<CpuEngine, TeamReservationError> {
///     CpuEngine::try_new(pool)
/// }
///
/// let pool = Pool::builder().threads(2).build()?;
/// let engine = build_engine(pool)?;
/// assert!(engine.has_team());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct TeamReservationError {
    pool: crate::Pool,
    requested_width: usize,
    elapsed: std::time::Duration,
    reason: threadteam::Refused,
}

impl TeamReservationError {
    pub(crate) fn new(
        pool: crate::Pool,
        requested_width: usize,
        elapsed: std::time::Duration,
        reason: threadteam::Refused,
    ) -> Self {
        Self {
            pool,
            requested_width,
            elapsed,
            reason,
        }
    }

    pub(crate) fn pool_dispatch_costs(&self) -> threadteam::DispatchCosts {
        self.pool.dispatch_costs()
    }

    /// Worker count of the pool that [`CpuEngine::try_new`] attempted to reserve.
    ///
    /// # Examples
    ///
    /// ```
    /// fn inspect(err: &tenferro_cpu::TeamReservationError) -> usize {
    ///     err.requested_width()
    /// }
    /// ```
    #[must_use]
    pub fn requested_width(&self) -> usize {
        self.requested_width
    }

    /// Time spent retrying team reservation before giving up (about ten seconds
    /// in production).
    ///
    /// # Examples
    ///
    /// ```
    /// fn inspect(err: &tenferro_cpu::TeamReservationError) -> std::time::Duration {
    ///     err.elapsed()
    /// }
    /// ```
    #[must_use]
    pub fn elapsed(&self) -> std::time::Duration {
        self.elapsed
    }

    /// Underlying [`threadteam::Refused`] reason reported by the final
    /// `Pool::into_team` attempt.
    ///
    /// # Examples
    ///
    /// ```
    /// fn inspect(err: &tenferro_cpu::TeamReservationError) -> tenferro_cpu::threadteam::Refused {
    ///     err.reason()
    /// }
    /// ```
    #[must_use]
    pub fn reason(&self) -> threadteam::Refused {
        self.reason
    }

    /// Recover the [`crate::Pool`] unchanged.
    ///
    /// # Examples
    ///
    /// ```
    /// fn recover(err: tenferro_cpu::TeamReservationError) -> tenferro_cpu::Pool {
    ///     err.into_pool()
    /// }
    /// ```
    #[must_use]
    pub fn into_pool(self) -> crate::Pool {
        self.pool
    }
}

impl std::fmt::Debug for TeamReservationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TeamReservationError")
            .field("requested_width", &self.requested_width)
            .field("elapsed", &self.elapsed)
            .field("reason", &self.reason)
            .finish_non_exhaustive()
    }
}

impl std::fmt::Display for TeamReservationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "failed to reserve a team of {} workers within {:.2?}: {}",
            self.requested_width, self.elapsed, self.reason
        )
    }
}

impl std::error::Error for TeamReservationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.reason)
    }
}

/// The serial context [`CpuEngine::with_guard`] lends: the engine's workspace
/// and batch policy, without a placement token.
///
/// It is not a provider bundle and cannot fork. A caller that hands serial work
/// to a provider builds a budget-one bundle from it with
/// `cpueinsum::Exec::serial_with_workspace`, which takes no token from the
/// engine's pool.
///
/// # Examples
///
/// ```
/// let mut engine = tenferro_cpu::CpuEngine::serial();
/// let budget = engine.with_guard(|ctx| {
///     cpueinsum::Exec::serial_with_workspace(ctx.workspace())
///         .with_batch_policy(ctx.batch_policy())
///         .budget()
/// })?;
/// assert_eq!(budget, 1);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub struct SerialCtx<'a> {
    workspace: &'a cpueinsum::ArenaProvider,
    policy: crate::CpuBatchPolicy,
}

impl std::fmt::Debug for SerialCtx<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SerialCtx")
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

impl<'a> SerialCtx<'a> {
    /// The engine's scratch provider, the one its tokens' bundles use.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let has_workspace = engine.with_guard(|ctx| {
    ///     cpueinsum::Exec::serial_with_workspace(ctx.workspace())
    ///         .workspace()
    ///         .is_some()
    /// })?;
    /// assert!(has_workspace);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn workspace(&self) -> &'a dyn cpueinsum::WorkspaceProvider {
        self.workspace
    }

    /// The engine's batch policy (see [`CpuEngine::batch_policy`]).
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let policy = engine.with_guard(|ctx| ctx.batch_policy())?;
    /// assert_eq!(policy, engine.batch_policy());
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn batch_policy(&self) -> crate::CpuBatchPolicy {
        self.policy
    }
}

/// A caller-held CPU execution engine.
///
/// The engine owns one [`threadteam::Pool`] (or none for [`CpuEngine::serial`], and
/// for a caller-built pool of one worker, which it releases at construction) and the
/// workspace operations write: the buffer pool that recycles outputs, the
/// contraction scratch, and a handle to a [`CpuPlanCache`]. It implements
/// [`tenferro_tensor::Engine`], so every operation takes it as `&mut`.
///
/// # Examples
///
/// ```
/// use tenferro_cpu::CpuEngine;
/// use tenferro_tensor::{Tensor, TensorElementwise, TensorRead};
///
/// let mut engine = CpuEngine::serial();
/// let a = Tensor::from_vec_col_major(vec![2], vec![1.0_f64, 2.0])?;
/// let b = Tensor::from_vec_col_major(vec![2], vec![3.0_f64, 4.0])?;
/// let c = engine.add_read(TensorRead::from_tensor(&a), TensorRead::from_tensor(&b))?;
/// assert_eq!(c.as_slice::<f64>()?, &[4.0, 6.0]);
/// # Ok::<(), tenferro_tensor::Error>(())
/// ```
pub struct CpuEngine {
    pub(crate) resources: ExecutionResources,
    pub(crate) buffers: BufferPool,
    pub(crate) plans: CpuPlanCache,
    /// Lock-free plan slots for compact rank-2 `f64`/`c64` contractions (#2769).
    pub(crate) dot_l1: crate::contraction::DotL1,
    pub(crate) batch_policy: crate::CpuBatchPolicy,
    pub(crate) allocation_domain: Option<Arc<dyn SharedTensorAllocationDomain>>,
    fft_provider: Option<Arc<dyn std::any::Any + Send + Sync>>,
    runtime_clears: u64,
    pub(crate) broken: bool,
    /// Runtime engine id this engine runs prepared programs as.
    pub(crate) runtime_engine_id: tenferro_runtime::EngineId,
    /// Extension caches the runtime lends to extension executors during a run.
    ///
    /// `None` only while the store is lent out, so a take moves it instead of
    /// building a placeholder store (#2587).
    pub(crate) extension_caches: Option<tenferro_runtime::ExtensionCacheStore>,
    /// Active limits recorded while the extension store is lent out.
    pub(crate) lent_extension_cache_limits: Option<tenferro_runtime::ExtensionCacheLimits>,
    /// Limits set while the extension store is lent out, applied on restore.
    pub(crate) pending_extension_cache_limits: Option<tenferro_runtime::ExtensionCacheLimits>,
    /// The engine's event-domain driver, built once; a run takes a clone (#2834).
    pub(crate) event_driver: Arc<tenferro_runtime::ImmediateEventDomainDriver>,
}

pub(crate) const CPU_ENGINE_ID: &str = "tenferro-cpu.default.v1";

/// The built-in CPU engine id, which is a valid identifier by construction.
pub(crate) fn default_runtime_engine_id() -> tenferro_runtime::EngineId {
    match tenferro_runtime::EngineId::new(CPU_ENGINE_ID) {
        Ok(id) => id,
        Err(_) => unreachable!("the built-in CPU engine id is a valid identifier"),
    }
}

impl std::fmt::Debug for CpuEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuEngine")
            .field("num_threads", &self.num_threads())
            .field("has_team", &self.has_team())
            .field("batch_policy", &self.batch_policy)
            .field("allocation_domain", &self.allocation_domain())
            .field("broken", &self.broken)
            .finish_non_exhaustive()
    }
}

impl CpuEngine {
    /// Store the FFT extension's selected implementation on this engine.
    ///
    /// # Examples
    /// ```
    /// # use std::sync::Arc;
    /// # use tenferro_cpu::CpuEngine;
    /// let mut engine = CpuEngine::serial();
    /// engine.set_fft_provider(Arc::new(7_u32));
    /// assert_eq!(engine.fft_provider().unwrap().downcast_ref::<u32>(), Some(&7));
    /// ```
    #[doc(hidden)]
    pub fn set_fft_provider(&mut self, provider: Arc<dyn std::any::Any + Send + Sync>) {
        self.fft_provider = Some(provider);
    }

    /// Retrieve the FFT extension's selected implementation, if one is installed.
    ///
    /// The value is untyped so that the FFT extension can reject a provider of
    /// a type it does not recognize instead of ignoring it.
    ///
    /// # Examples
    /// ```
    /// # use tenferro_cpu::CpuEngine;
    /// assert!(CpuEngine::serial().fft_provider().is_none());
    /// ```
    #[doc(hidden)]
    pub fn fft_provider(&self) -> Option<&Arc<dyn std::any::Any + Send + Sync>> {
        self.fft_provider.as_ref()
    }

    fn with_resources(resources: ExecutionResources) -> Self {
        Self {
            resources,
            buffers: BufferPool::new(),
            plans: CpuPlanCache::new(),
            dot_l1: crate::contraction::DotL1::default(),
            batch_policy: crate::CpuBatchPolicy::default(),
            allocation_domain: None,
            fft_provider: None,
            runtime_clears: 0,
            broken: false,
            runtime_engine_id: default_runtime_engine_id(),
            extension_caches: Some(tenferro_runtime::ExtensionCacheStore::default()),
            lent_extension_cache_limits: None,
            pending_extension_cache_limits: None,
            event_driver: Arc::new(tenferro_runtime::ImmediateEventDomainDriver::new()),
        }
    }

    /// An engine that computes on `pool`, which it takes over (best-effort).
    ///
    /// Every operation may use all workers of the pool; a caller that wants
    /// fewer threads builds a smaller pool. [`Pool::builder`](crate::Pool::builder)
    /// reserves the worker stack the providers need by default.
    ///
    /// A pool of two or more workers is moved into a reserved
    /// [`threadteam::Team`]. Because a pool's default per-attempt acquisition
    /// timeout is 2 ms, construction retries `Pool::into_team` every 5 ms for
    /// up to **10 seconds** (matching the acquisition timeout used by the
    /// provider test suites) to absorb worker startup and transient host load.
    ///
    /// If the workers still cannot be reserved when the 10-second retry budget
    /// expires, `CpuEngine::new` emits one diagnostic warning to `stderr` on
    /// every fallback (naming the requested width, the elapsed retry duration,
    /// the refusal reason, `has_team() == false`, and `num_threads() == 1`),
    /// drops the pool, and returns a usable serial engine (never running on
    /// Rayon). Callers that want a typed error and pool recovery instead of a
    /// serial fallback should use [`CpuEngine::try_new`].
    ///
    /// A one-worker pool needs no team; it is dropped immediately and the engine
    /// runs serially (`has_team() == false`, `num_threads() == 1`) with no
    /// warning.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = tenferro_cpu::Pool::builder().threads(4).build()?;
    /// let engine = tenferro_cpu::CpuEngine::new(pool);
    /// assert_eq!(engine.num_threads(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(pool: crate::Pool) -> Self {
        Self::with_resources(ExecutionResources::new(Some(pool)))
    }

    /// An engine that computes on `pool`, returning an error instead of falling
    /// back to serial execution if a multi-worker pool cannot be reserved.
    ///
    /// For a pool of two or more workers, this retries reserving all workers as
    /// a [`threadteam::Team`] every 5 ms for up to **10 seconds** (to absorb
    /// worker startup and transient host load around the pool's 2 ms
    /// acquisition timeout). Unlike [`CpuEngine::new`], if reservation still
    /// fails when the retry budget expires, `try_new` writes nothing to
    /// `stderr` and returns `Err(TeamReservationError)` with the pool intact
    /// ([`TeamReservationError::into_pool`]).
    ///
    /// A one-worker pool needs no team and succeeds immediately as a serial
    /// engine (`has_team() == false`, `num_threads() == 1`).
    ///
    /// # Errors
    ///
    /// Returns [`TeamReservationError`] when a pool of two or more workers
    /// could not be reserved as a [`threadteam::Team`] within the ten-second
    /// retry budget; the error hands the pool back via
    /// [`TeamReservationError::into_pool`] and carries the final
    /// [`threadteam::Refused`] reason.
    ///
    /// # Examples
    ///
    /// ```
    /// let pool = tenferro_cpu::Pool::builder().threads(2).build()?;
    /// let engine = tenferro_cpu::CpuEngine::try_new(pool)?;
    /// assert!(engine.has_team());
    /// assert_eq!(engine.num_threads(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn try_new(pool: crate::Pool) -> std::result::Result<Self, TeamReservationError> {
        ExecutionResources::try_new(Some(pool)).map(Self::with_resources)
    }

    /// An engine that keeps `pool`'s CPU pinning, or `None` when a multi-worker
    /// pool could not reserve its team (see `ExecutionResources::new_pinned`).
    pub(crate) fn from_pinned_pool(pool: crate::Pool) -> Option<Self> {
        ExecutionResources::new_pinned(pool).map(Self::with_resources)
    }

    /// An engine with no pool: every operation runs on the calling thread.
    ///
    /// A serial engine never starts or enters a pool, so it is safe to use from
    /// inside any other pool.
    ///
    /// # Examples
    ///
    /// ```
    /// let engine = tenferro_cpu::CpuEngine::serial();
    /// assert_eq!(engine.num_threads(), 1);
    /// ```
    pub fn serial() -> Self {
        Self::with_resources(ExecutionResources::new(None))
    }

    /// Use `plans` as this engine's plan cache, shared with every other engine
    /// that holds a clone of it.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, CpuPlanCache};
    ///
    /// let plans = CpuPlanCache::new();
    /// let engine = CpuEngine::serial().with_plan_cache(plans.clone());
    /// assert!(engine.plan_cache().shares_with(&plans));
    /// ```
    #[must_use]
    pub fn with_plan_cache(mut self, plans: CpuPlanCache) -> Self {
        self.plans = plans;
        self.dot_l1.clear();
        self
    }

    /// The plan cache this engine reads plans from.
    ///
    /// # Examples
    ///
    /// ```
    /// let engine = tenferro_cpu::CpuEngine::serial();
    /// assert_eq!(engine.plan_cache().stats().entries, 0);
    /// ```
    pub fn plan_cache(&self) -> &CpuPlanCache {
        &self.plans
    }

    /// Run prepared programs under a runtime engine id other than the default
    /// [`crate::runtime_engine_id`]; it must match the id this engine kind was
    /// registered under.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_runtime::EngineId;
    /// let id = EngineId::new("example.cpu.v1")?;
    /// let engine = tenferro_cpu::CpuEngine::serial().with_runtime_engine_id(id.clone());
    /// assert_eq!(tenferro_runtime::ExecutionEngine::target(&engine).engine_id(), &id);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn with_runtime_engine_id(mut self, id: tenferro_runtime::EngineId) -> Self {
        self.runtime_engine_id = id;
        self
    }

    /// Bind outputs and managed inputs to a shared allocation domain.
    ///
    /// # Examples
    ///
    /// ```
    /// let engine = tenferro_cpu::CpuEngine::serial();
    /// assert!(engine.allocation_domain().is_none());
    /// ```
    #[must_use]
    pub fn with_allocation_domain(mut self, domain: Arc<dyn SharedTensorAllocationDomain>) -> Self {
        self.allocation_domain = Some(domain);
        self
    }

    /// The shared allocation domain this engine is bound to, if any.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_cpu::CpuEngine::serial().allocation_domain(), None);
    /// ```
    pub fn allocation_domain(&self) -> Option<AllocationDomainId> {
        self.allocation_domain.as_ref().map(|domain| domain.id())
    }

    /// The shared allocator this engine is bound to, if any.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(tenferro_cpu::CpuEngine::serial().shared_allocation_domain().is_none());
    /// ```
    pub fn shared_allocation_domain(&self) -> Option<&Arc<dyn SharedTensorAllocationDomain>> {
        self.allocation_domain.as_ref()
    }

    /// This engine with a different default batch policy.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy, CpuEngine};
    ///
    /// let engine = CpuEngine::serial()
    ///     .with_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Sequential));
    /// assert_eq!(engine.batch_policy().strategy, CpuBatchStrategy::Sequential);
    /// ```
    #[must_use]
    pub fn with_batch_policy(mut self, policy: crate::CpuBatchPolicy) -> Self {
        self.batch_policy = policy;
        self
    }

    /// Replace the default batch policy, returning the previous one.
    ///
    /// For a one-operation override use [`crate::with_batch_policy`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy, CpuEngine};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let previous = engine.set_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Outer));
    /// assert_eq!(previous.strategy, CpuBatchStrategy::Auto);
    /// ```
    pub fn set_batch_policy(&mut self, policy: crate::CpuBatchPolicy) -> crate::CpuBatchPolicy {
        std::mem::replace(&mut self.batch_policy, policy)
    }

    /// The default batch policy of this engine.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuBatchStrategy, CpuEngine};
    /// assert_eq!(CpuEngine::serial().batch_policy().strategy, CpuBatchStrategy::Auto);
    /// ```
    #[must_use]
    pub fn batch_policy(&self) -> crate::CpuBatchPolicy {
        self.batch_policy
    }

    /// The number of workers operations may use: the reserved team's size, or
    /// one.
    ///
    /// Returns `1` for [`CpuEngine::serial`], for a one-worker pool, and for an
    /// engine built with [`CpuEngine::new`] whose pool could not be reserved
    /// within the ten-second retry budget (which also emits a `stderr` warning
    /// and sets [`CpuEngine::has_team`] to `false`).
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_cpu::CpuEngine::serial().num_threads(), 1);
    /// ```
    pub fn num_threads(&self) -> usize {
        self.thread_budget().get()
    }

    /// Whether the engine runs its parallel work on a reserved
    /// `threadteam::Team`.
    ///
    /// `true` for an engine built from a pool of two or more workers whose
    /// members were reserved. `false` for [`CpuEngine::serial`], for a
    /// one-worker pool, and for an engine built with [`CpuEngine::new`] whose
    /// pool members could not be reserved within the ten-second retry budget
    /// (in that fallback case `CpuEngine::new` emits a warning to `stderr`,
    /// drops the pool, runs serially, and [`CpuEngine::num_threads`] reports
    /// one). Benchmarks and strict callers can either assert `has_team()` or
    /// construct the engine with [`CpuEngine::try_new`] to receive a
    /// [`TeamReservationError`] instead of falling back.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(!tenferro_cpu::CpuEngine::serial().has_team());
    /// let pool = tenferro_cpu::Pool::builder().threads(2).build()?;
    /// assert!(tenferro_cpu::CpuEngine::new(pool).has_team());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn has_team(&self) -> bool {
        self.resources.has_team()
    }

    /// The topology of this engine's pool, or `None` when the engine owns no
    /// pool (for example [`CpuEngine::serial`]).
    ///
    /// For an engine built by [`CpuEngine::per_numa_node`], this returns the
    /// topology restricted to that engine's NUMA node, so `nodes()` reports
    /// that engine's exact CPU set.
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(tenferro_cpu::CpuEngine::serial().topology().is_none());
    /// let pool = tenferro_cpu::Pool::builder().threads(2).build()?;
    /// let engine = tenferro_cpu::CpuEngine::new(pool);
    /// assert!(engine.topology().is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn topology(&self) -> Option<&threadteam::Topology> {
        self.resources.topology()
    }

    pub(crate) fn thread_budget(&self) -> NonZeroUsize {
        self.resources.thread_budget()
    }

    /// The dispatch costs the engine's tokens use: those of its pool, or
    /// [`threadteam::DispatchCosts::host_default`] for [`CpuEngine::serial`].
    ///
    /// Use them with [`CpuEngine::num_threads`] to decide, before taking a token
    /// with [`CpuEngine::exec`], whether an operation would fork and at what
    /// width. A token of an engine with a team ([`CpuEngine::has_team`]) charges
    /// [`threadteam::DispatchCosts::cost`] of [`threadteam::DispatchKind::Team`]
    /// for a section of two or more participants, so
    /// [`threadteam::width_for_by`] and [`threadteam::pays_at`] over that cost
    /// give the answer its `width_for` and `pays` would. A budget of one never
    /// forks.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use std::time::Duration;
    /// use tenferro_cpu::threadteam::{width_for_by, DispatchKind};
    ///
    /// let pool = tenferro_cpu::Pool::builder().threads(2).build()?;
    /// let engine = tenferro_cpu::CpuEngine::new(pool);
    /// let budget = NonZeroUsize::new(engine.num_threads()).unwrap();
    /// let cost = |width| engine.dispatch_costs().cost(DispatchKind::Team, width);
    ///
    /// // A nanosecond of work stays serial; a second of work uses the budget.
    /// assert_eq!(width_for_by(Duration::from_nanos(1), 1, budget, cost).get(), 1);
    /// assert_eq!(
    ///     width_for_by(Duration::from_secs(1), 1, budget, cost).get(),
    ///     engine.num_threads(),
    /// );
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn dispatch_costs(&self) -> &threadteam::DispatchCosts {
        self.resources.dispatch_costs()
    }

    /// Whether an earlier operation broke this engine (see
    /// [`CpuEngineError::Broken`]).
    ///
    /// # Examples
    ///
    /// ```
    /// assert!(!tenferro_cpu::CpuEngine::serial().is_broken());
    /// ```
    pub fn is_broken(&self) -> bool {
        self.broken
    }

    /// The provider execution bundle for this engine: a placement token over
    /// every worker of its pool, its workspace and its batch policy.
    ///
    /// A downstream kernel that calls a provider (cpueinsum, tcontract,
    /// tlinalg) directly passes this bundle by `&mut`, so it uses the same
    /// threads, budget and batch policy as tenferro. The bundle is not `Clone`:
    /// it is the engine's whole thread budget for that one call, and the provider
    /// splits it. Getting it applies the same checks as an operation.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] with a [`CpuEngineError`] source
    /// when the engine is broken.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let exec = engine.exec()?;
    /// assert_eq!(exec.budget(), 1);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// A reserved team is entered through its exclusive token, so a second
    /// token cannot exist while the first is alive (the borrow excludes it):
    ///
    /// ```compile_fail,E0499
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let first = engine.exec()?;
    /// let second = engine.exec()?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn exec(&mut self) -> crate::Result<cpueinsum::Exec<'_>> {
        self.check_entry("CpuEngine::exec")?;
        Ok(self.resources.exec(self.batch_policy))
    }

    /// Run `op` on the engine's provider bundle, keeping the engine's guarantees.
    ///
    /// `op` receives the same bundle an operation mints (a placement token over
    /// every worker of the pool, the workspace and the batch policy; see
    /// [`CpuEngine::exec`]) and runs on the calling thread. Unlike
    /// [`CpuEngine::exec`], the call is an engine operation: a panic inside `op`
    /// marks the engine broken, and contraction scratch retained above
    /// [`CpuEngine::buffer_pool_limit_bytes`] is released when `op` returns.
    ///
    /// The bundle is borrowed for the call only, and the engine stays mutably
    /// borrowed while `op` runs, so neither can be stored or re-entered from
    /// inside `op`; the compiler rejects both:
    ///
    /// ```compile_fail,E0501
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let engine_ref = &mut engine;
    /// engine_ref.with_exec(|_| engine_ref.with_exec(|exec| exec.budget()))?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// ```compile_fail,E0521
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let mut kept = None;
    /// engine.with_exec(|exec| kept = Some(exec))?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] with a [`CpuEngineError::Broken`]
    /// source, without calling `op`, when an earlier operation panicked.
    ///
    /// # Panics
    ///
    /// Resumes a panic raised by `op` after marking the engine broken.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let budget = engine.with_exec(|exec| exec.budget())?;
    /// assert_eq!(budget, 1);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// A panic inside `op` breaks the engine, and a broken engine refuses later
    /// calls with an error:
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, CpuEngineError};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    ///     engine.with_exec(|_| panic!("a failing block"))
    /// }));
    /// assert!(unwind.is_err());
    /// assert!(engine.is_broken());
    ///
    /// let refused = engine.with_exec(|exec| exec.budget()).unwrap_err();
    /// let source = std::error::Error::source(&refused).and_then(|s| s.downcast_ref());
    /// assert_eq!(source, Some(&CpuEngineError::Broken));
    /// ```
    pub fn with_exec<R>(
        &mut self,
        op: impl FnOnce(&mut cpueinsum::Exec<'_>) -> R,
    ) -> crate::Result<R> {
        self.enter("CpuEngine::with_exec", true, |exec, _, _| Ok(op(exec)))
    }

    /// Borrow the provider bundle, the buffer pool and the N-ary contraction
    /// scratch for one downstream call.
    ///
    /// # Errors
    ///
    /// Returns the entry refusals of [`CpuEngine::exec`], or `op`'s own error.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let len = engine.with_contraction_exec(|_, buffers, workspaces| {
    ///     workspaces.with_scratch::<f64, _>(4, buffers.max_retained_capacity_bytes(), |scratch| {
    ///         Ok(scratch.len())
    ///     })
    /// })?;
    /// assert_eq!(len, 4);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[doc(hidden)]
    pub fn with_contraction_exec<R>(
        &mut self,
        op: impl FnOnce(
            &mut cpueinsum::Exec<'_>,
            &mut BufferPool,
            &crate::ContractionWorkspaces,
        ) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.enter("CpuEngine::with_contraction_exec", true, op)
    }

    /// Borrow the provider bundle and buffer pool for a linalg provider call.
    ///
    /// The provider chooses its own execution through the bundle; this
    /// callback itself runs on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns the entry refusals of [`CpuEngine::exec`], or `op`'s own error.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuBatchStrategy, CpuEngine};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let strategy = engine.with_linalg_pool(|exec, _| Ok(exec.batch_policy().strategy))?;
    /// assert_eq!(strategy, CpuBatchStrategy::Auto);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    #[doc(hidden)]
    pub fn with_linalg_pool<R>(
        &mut self,
        op: impl FnOnce(&mut cpueinsum::Exec<'_>, &mut BufferPool) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.enter("CpuEngine::with_linalg_pool", false, |exec, buffers, _| {
            op(exec, buffers)
        })
    }

    /// Run `op` on the calling thread with the engine's guarantees, but without
    /// taking a placement token: the guarded entry of [`CpuEngine::with_exec`]
    /// at width one.
    ///
    /// `op` receives a [`SerialCtx`] with the engine's workspace and batch
    /// policy. It is not a provider bundle: it carries no token, so nothing in
    /// it can fork, and getting it reserves none of the pool's workers. Apart
    /// from the token, the call is the same engine operation as
    /// [`CpuEngine::with_exec`]: a broken engine is refused, a panic inside `op`
    /// marks the engine broken (buffers `op` had taken from the buffer pool are
    /// not returned to it, since a broken engine runs nothing again), and
    /// contraction scratch retained above [`CpuEngine::buffer_pool_limit_bytes`]
    /// is released when `op` returns or unwinds.
    ///
    /// The context is borrowed for the call only, and the engine stays mutably
    /// borrowed while `op` runs, so neither can be stored or re-entered from
    /// inside `op`; the compiler rejects both:
    ///
    /// ```compile_fail,E0501
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let engine_ref = &mut engine;
    /// engine_ref.with_guard(|_| engine_ref.with_guard(|ctx| ctx.batch_policy()))?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// ```compile_fail,E0521
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// let mut kept = None;
    /// engine.with_guard(|ctx| kept = Some(ctx))?;
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::RuntimeState`] with a [`CpuEngineError::Broken`]
    /// source, without calling `op`, when an earlier operation panicked.
    ///
    /// # Panics
    ///
    /// Resumes a panic raised by `op` after marking the engine broken.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy, CpuEngine};
    ///
    /// let mut engine = CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build()?)
    ///     .with_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Outer));
    /// let strategy = engine.with_guard(|ctx| ctx.batch_policy().strategy)?;
    /// assert_eq!(strategy, CpuBatchStrategy::Outer);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// A panic inside `op` breaks the engine, and a broken engine refuses later
    /// calls with an error:
    ///
    /// ```
    /// use tenferro_cpu::{CpuEngine, CpuEngineError};
    ///
    /// let mut engine = CpuEngine::serial();
    /// let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    ///     engine.with_guard(|_| panic!("a failing serial phase"))
    /// }));
    /// assert!(unwind.is_err());
    /// assert!(engine.is_broken());
    ///
    /// let refused = engine.with_guard(|_| ()).unwrap_err();
    /// let source = std::error::Error::source(&refused).and_then(|s| s.downcast_ref());
    /// assert_eq!(source, Some(&CpuEngineError::Broken));
    /// ```
    pub fn with_guard<R>(&mut self, op: impl FnOnce(SerialCtx<'_>) -> R) -> crate::Result<R> {
        self.guarded("CpuEngine::with_guard", true, |resources, policy, _| {
            Ok(op(SerialCtx {
                workspace: resources.workspace(),
                policy,
            }))
        })
    }

    /// The token-minting entry behind the closure-scoped entries: [`Self::guarded`]
    /// with the bundle and the N-ary scratch lent to `op`.
    fn enter<R>(
        &mut self,
        name: &'static str,
        bound_retention: bool,
        op: impl FnOnce(
            &mut cpueinsum::Exec<'_>,
            &mut BufferPool,
            &crate::ContractionWorkspaces,
        ) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.guarded(name, bound_retention, |resources, policy, buffers| {
            let nary = resources.nary();
            let mut exec = resources.exec(policy);
            op(&mut exec, buffers, nary)
        })
    }

    /// The one guarded entry: refuse a broken engine, lend the resources, the
    /// batch policy and the buffer pool, mark the engine broken if `op`
    /// unwinds, and with `bound_retention` release workspace retained above the
    /// buffer limit afterwards.
    fn guarded<R>(
        &mut self,
        name: &'static str,
        bound_retention: bool,
        op: impl FnOnce(
            &mut crate::contraction::ResourceLens<'_>,
            crate::CpuBatchPolicy,
            &mut BufferPool,
        ) -> crate::Result<R>,
    ) -> crate::Result<R> {
        self.check_entry(name)?;
        let max_retained = self.buffers.max_retained_capacity_bytes();
        let (_retention, mut resources) = self
            .resources
            .lens_with_optional_retention(bound_retention.then_some(max_retained));
        let policy = self.batch_policy;
        guard_unwind(&mut self.buffers, &mut self.broken, |buffers| {
            op(&mut resources, policy, buffers)
        })
    }

    /// Refuse an operation that cannot run on this engine now.
    pub(crate) fn check_entry(&self, op: &'static str) -> crate::Result<()> {
        if self.broken {
            return Err(crate::Error::runtime_state_source(
                op,
                CpuEngineError::Broken,
            ));
        }
        Ok(())
    }

    /// Ledger roots of every placement token the engine minted since the last
    /// call, so a test can read `threadteam::ledger` for the operation it just
    /// ran (`max_live`, `installs`).
    ///
    /// Available with the `ledger` cargo feature, which is test support.
    #[cfg(feature = "ledger")]
    #[doc(hidden)]
    pub fn take_ledger_roots(&self) -> Vec<u64> {
        self.resources.take_ledger_roots()
    }

    /// Pool entries (installs from a plain thread or a foreign pool) made by
    /// the tokens minted since the last `take_ledger_*` call, which it consumes.
    ///
    /// Zero means every operation since then stayed on the calling thread.
    /// Available with the `ledger` cargo feature, which is test support.
    #[cfg(feature = "ledger")]
    #[doc(hidden)]
    pub fn take_ledger_installs(&self) -> usize {
        self.take_ledger_roots()
            .into_iter()
            .map(threadteam::ledger::installs)
            .sum()
    }

    /// Largest number of tasks live at once under any token minted since the
    /// last `take_ledger_*` call, which it consumes. It never exceeds
    /// [`CpuEngine::num_threads`].
    ///
    /// Available with the `ledger` cargo feature, which is test support.
    #[cfg(feature = "ledger")]
    #[doc(hidden)]
    pub fn take_ledger_max_live(&self) -> usize {
        self.take_ledger_roots()
            .into_iter()
            .map(threadteam::ledger::max_live)
            .max()
            .unwrap_or(0)
    }

    /// Number of retained buffers in the engine's buffer pool.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_cpu::CpuEngine::serial().buffer_pool_len(), 0);
    /// ```
    pub fn buffer_pool_len(&self) -> usize {
        self.buffers.len()
    }

    /// Retained-buffer statistics of the engine's buffer pool.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_cpu::CpuEngine::serial().buffer_pool_stats().buffers, 0);
    /// ```
    pub fn buffer_pool_stats(&self) -> BufferPoolStats {
        self.buffers.stats()
    }

    /// The buffer pool as cache statistics (entries, retained bytes and the
    /// pool's cumulative hit/miss/eviction/clear counters).
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_cpu::CpuEngine::serial().buffer_pool_cache_stats().entries, 0);
    /// ```
    pub fn buffer_pool_cache_stats(&self) -> CacheStats {
        self.buffers.cache_stats()
    }

    /// The retention limit of recycled buffers, in retained capacity bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// engine.set_buffer_pool_limit_bytes(0);
    /// assert_eq!(engine.buffer_pool_limit_bytes(), 0);
    /// ```
    pub fn buffer_pool_limit_bytes(&self) -> usize {
        self.buffers.max_retained_capacity_bytes()
    }

    /// Bound the bytes of recycled buffers and contraction scratch retained
    /// between operations; zero disables retention.
    ///
    /// Destinations larger than the retention limit cannot be recycled, so
    /// repeated calls allocate again and may pay first-touch costs. The default
    /// is 100 MiB; raise it when a run keeps producing outputs above that size.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// engine.set_buffer_pool_limit_bytes(1 << 20);
    /// assert_eq!(engine.buffer_pool_limit_bytes(), 1 << 20);
    /// ```
    pub fn set_buffer_pool_limit_bytes(&mut self, max_retained_capacity_bytes: usize) {
        self.buffers
            .set_max_retained_capacity_bytes(max_retained_capacity_bytes);
        self.resources.nary.trim_to(max_retained_capacity_bytes);
        if self.resources.retained_bytes() > max_retained_capacity_bytes {
            self.resources.trim();
        }
    }

    /// Retention limits of this engine's extension cache store.
    ///
    /// The default is [`tenferro_runtime::ExtensionCacheLimits::default()`]:
    /// 256 entries and `DEFAULT_EXTENSION_CACHE_RETAINED_BYTES` (64 MiB) of
    /// host-side logical retained bytes. The byte bound counts the logical
    /// bytes entries report to the store, not allocator overhead or RSS.
    ///
    /// Set the limit with [`CpuEngine::set_extension_cache_limits`]; taking the
    /// store with `take_extension_caches`, calling `set_limits`, and restoring
    /// it is no longer needed to change the limit.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_runtime::ExtensionCacheLimits;
    ///
    /// let mut engine = CpuEngine::serial();
    /// let limits = ExtensionCacheLimits::default()
    ///     .with_max_retained_bytes(NonZeroUsize::new(1 << 20).unwrap());
    /// engine.set_extension_cache_limits(limits);
    /// assert_eq!(engine.extension_cache_limits(), limits);
    /// ```
    pub fn extension_cache_limits(&self) -> tenferro_runtime::ExtensionCacheLimits {
        match self.extension_caches.as_ref() {
            Some(store) => store.limits(),
            None => self
                .pending_extension_cache_limits
                .or(self.lent_extension_cache_limits)
                .unwrap_or_default(),
        }
    }

    /// Set the entry-count and retained-byte limits of this engine's extension
    /// cache store.
    ///
    /// Shrinking either limit evicts least-recently-used entries immediately.
    /// If the store is currently lent out, the limit is recorded and applied
    /// when it is restored. An entry inserted later that alone exceeds the byte
    /// limit is dropped at
    /// insertion and reported by the store's `put` return value and
    /// `over_limit_insertions` counter. The default is
    /// [`CpuEngine::extension_cache_limits`]'s default (256 entries and 64 MiB);
    /// raise the byte bound when retained extension state above 64 MiB is
    /// reused across calls.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_runtime::ExtensionCacheLimits;
    ///
    /// let mut engine = CpuEngine::serial();
    /// let limits = ExtensionCacheLimits::default()
    ///     .with_max_retained_bytes(NonZeroUsize::new(256 << 20).unwrap());
    /// engine.set_extension_cache_limits(limits);
    /// assert_eq!(engine.extension_cache_limits().max_retained_bytes(), Some(NonZeroUsize::new(256 << 20).unwrap()));
    /// ```
    pub fn set_extension_cache_limits(&mut self, limits: tenferro_runtime::ExtensionCacheLimits) {
        if let Some(store) = self.extension_caches.as_mut() {
            store.set_limits(limits);
        } else {
            self.pending_extension_cache_limits = Some(limits);
        }
    }

    /// Drop every retained buffer and contraction scratch.
    ///
    /// This does not release the engine's cached plans, which own their
    /// metadata and scatter maps. Those are counted in
    /// [`CpuEngine::runtime_cache_stats`], bounded by
    /// [`CpuPlanCache::set_contraction_limit_bytes`](crate::CpuPlanCache::set_contraction_limit_bytes),
    /// and released by `plan_cache().clear()`.
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// engine.reset_buffer_pool();
    /// assert_eq!(engine.buffer_pool_len(), 0);
    /// ```
    pub fn reset_buffer_pool(&mut self) {
        self.buffers.clear();
        self.resources.nary.clear_all();
        self.resources.trim();
    }

    /// Takes a compact, uninitialized output of `shape` from this engine's buffer pool.
    ///
    /// This is the public way for an extension kernel that overwrites every element of its
    /// result to get pooled storage: reach the engine with [`crate::with_cpu_engine`] (or hold
    /// it directly), take the output here, fill it through
    /// [`UninitOutput::as_uninit_slice_mut`](crate::UninitOutput::as_uninit_slice_mut), and
    /// finish it with [`UninitOutput::assume_init`](crate::UninitOutput::assume_init). The
    /// storage returns to this engine's pool when the finished tensor is dropped.
    ///
    /// # Errors
    ///
    /// Returns [`tenferro_tensor::Error::RuntimeStateSource`] when the engine is broken (an
    /// earlier operation unwound), and otherwise the errors of
    /// [`UninitOutput::new`](crate::UninitOutput::new): a `ValidationError::InvalidArgument`
    /// when the shape arithmetic overflows, or [`tenferro_tensor::Error::BackendSource`] when the
    /// pool cannot reserve the bytes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tenferro_cpu::CpuEngine;
    ///
    /// let mut engine = CpuEngine::serial();
    /// let mut out = engine.uninit_output::<f64>(vec![3])?;
    /// for (index, slot) in out.as_uninit_slice_mut().iter_mut().enumerate() {
    ///     slot.write(index as f64);
    /// }
    /// // SAFETY: the loop wrote every element.
    /// let tensor = unsafe { out.assume_init() }?;
    /// assert_eq!(tensor.as_slice()?, &[0.0, 1.0, 2.0]);
    /// drop(tensor);
    /// // The storage went back to this engine's pool.
    /// assert_eq!(engine.buffer_pool_len(), 1);
    /// # Ok::<(), tenferro_tensor::Error>(())
    /// ```
    pub fn uninit_output<T: crate::PoolScalar>(
        &self,
        shape: impl tenferro_tensor::IntoShapeVec,
    ) -> crate::Result<crate::UninitOutput<T>> {
        self.check_entry("CpuEngine::uninit_output")?;
        crate::UninitOutput::new(&self.buffers, shape)
    }

    /// Aggregate statistics of everything this engine retains between
    /// operations: buffers, contraction scratch, its plan cache and its
    /// extension cache store.
    ///
    /// `entries` and `retained_bytes` cover all of them. `hits`, `misses` and
    /// `evictions` are the plan cache's alone; the extension store reports its
    /// own through [`ExtensionCacheStore::stats`](tenferro_runtime::ExtensionCacheStore::stats).
    /// While a run has the extension store lent out, it is not counted.
    ///
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tenferro_cpu::CpuEngine::serial().runtime_cache_stats().entries, 0);
    /// ```
    #[doc(hidden)]
    pub fn runtime_cache_stats(&self) -> CacheStats {
        let (workspace_entries, nary_bytes) = self.resources.nary.total_stats();
        let workspace_bytes = nary_bytes.saturating_add(self.resources.retained_bytes());
        let buffers = self.buffers.cache_stats();
        let plans = self.plans.stats();
        let (extension_entries, extension_bytes) =
            self.extension_caches.as_ref().map_or((0, 0), |store| {
                let stats = store.stats(tenferro_runtime::ExtensionCacheSelector::All);
                (stats.entries, stats.retained_bytes)
            });
        CacheStats {
            entries: buffers
                .entries
                .saturating_add(plans.entries)
                .saturating_add(workspace_entries)
                .saturating_add(extension_entries),
            retained_bytes: buffers
                .retained_bytes
                .saturating_add(plans.retained_bytes)
                .saturating_add(workspace_bytes)
                .saturating_add(extension_bytes),
            hits: plans.hits,
            misses: plans.misses,
            evictions: plans.evictions,
            clears: self.runtime_clears,
        }
    }

    /// Drop everything this engine retains between operations: buffers,
    /// contraction scratch, its extension cache store and its plan cache (and
    /// therefore the plans of every engine sharing it).
    ///
    /// # Examples
    ///
    /// ```
    /// let mut engine = tenferro_cpu::CpuEngine::serial();
    /// engine.clear_runtime_caches();
    /// assert_eq!(engine.runtime_cache_stats().clears, 1);
    /// ```
    #[doc(hidden)]
    pub fn clear_runtime_caches(&mut self) {
        self.reset_buffer_pool();
        self.plans.clear();
        if let Some(store) = self.extension_caches.as_mut() {
            store.clear();
        }
        self.runtime_clears = self.runtime_clears.saturating_add(1);
    }
}

/// Run one operation's use of the buffer pool, recovering the pool's
/// accounting and marking the engine broken if it unwinds.
///
/// Buffers checked out during the operation are counted as in flight. A normal
/// exit forgets that accounting (the buffers left as outputs); an unwind
/// replenishes the pool with replacements for the buffers it lost and marks the
/// engine broken, since other workspace may be half updated.
pub(crate) fn guard_unwind<R>(
    buffers: &mut BufferPool,
    broken: &mut bool,
    op: impl FnOnce(&mut BufferPool) -> R,
) -> R {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| op(&mut *buffers))) {
        Ok(value) => value,
        Err(payload) => {
            // The engine is never used again after a panic, so the buffers the
            // operation had checked out need no accounting repair.
            *broken = true;
            std::panic::resume_unwind(payload)
        }
    }
}

impl CpuEngine {
    /// Split borrows for the operation helpers: the provider bundle minted for
    /// this operation (it borrows only the pool resources), the buffer pool, the
    /// plan cache and the broken flag.
    pub(crate) fn parts(
        &mut self,
    ) -> (
        cpueinsum::Exec<'_>,
        &mut BufferPool,
        &CpuPlanCache,
        &mut bool,
    ) {
        (
            self.resources.exec(self.batch_policy),
            &mut self.buffers,
            &self.plans,
            &mut self.broken,
        )
    }
}

impl<T: cpueinsum::Scalar> PreparedDot<T> {
    /// One replay through the engine's own session entry.
    ///
    /// # Errors
    ///
    /// Returns the [`tenferro_tensor::Error::RuntimeState`] failures of
    /// [`PreparedDot::execute_in`], and the engine's entry refusal when the
    /// engine is broken or already entered (see [`crate::CpuEngine::with_exec`]).
    pub fn execute(
        &self,
        engine: &mut crate::CpuEngine,
        alpha: T,
        lhs: &[T],
        rhs: &[T],
        beta: T,
        out: &mut [T],
    ) -> crate::Result<()> {
        engine.with_exec(|exec| self.execute_in(exec, alpha, lhs, rhs, beta, out))?
    }
}

#[cfg(test)]
mod tests;
